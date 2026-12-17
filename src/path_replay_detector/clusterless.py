"""A clusterless decoder: spike waveform features (marks) per recording channel group, no spike sorting.

Use it when you have tetrode (or other channel-group) spikes with their amplitudes and a linearized position.
Each channel group (``source``) is one decoding source, as each sorted unit is in ``decoder``; the detector sees
the same (C maps, S sources, T bins, X positions) log-likelihoods either way.

Per source s and running direction c (marked point process, Kloosterman et al. 2014; Deng et al. 2015):

    lambda_s(m, x) = (1 - w) [G_x * sum_j K_m(m - m_j) delta(x - x_j)] / [G_x * occupancy](x)
                     + w rate_s N(m; mean_s, sd_s)

with K_m a Gaussian kernel in mark space (``mark_bw_uv``, truncated at ``truncation_sd``), G_x a Gaussian in
position (``spatial_bw_cm``), the training spikes j fired while running in direction c, and a small background
(``background_fraction``) so no spike has zero intensity anywhere. The log-likelihood of a time bin is

* ``likelihood="poisson"``: sum over its spikes of log lambda_s(m_i, x) - dt Lambda_s(x), with Lambda_s(x) the
  source's total rate at x (the standard form);
* ``likelihood="conditional"``: sum of log [lambda_s(m_i, x) / Lambda_s(x)] = log p(marks | x, spike counts):
  which waveforms fire, not how many spikes. Use it when the total rate differs along the track (e.g. lower at the
  reward ends), which otherwise pulls quiet bins (most of sleep) to the low-rate places.

Spikes enter only if their largest mark reaches ``min_peak_uv`` (small spikes carry little position information).

This is the encoder of the lab pipeline the preprint used (replay_v3 encoder.TetrodeEncoder), written without the
lab's loading code; ``tests/test_regression.py`` checks it against that code where it is installed. Check that it
decodes held-out running well (``heldout_error``) and choose the bandwidths on held-out running
(``select_bandwidths``), never on the replay results.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.special import logsumexp
from scipy.stats import chi2

from .decoder import running_direction
from .events import EventData, position_edges, time_edges

SIGN = {"outbound": 1, "inbound": -1}


@dataclass(frozen=True)
class MarkParams:
    mark_bw_uv: float = 40.0             # mark kernel SD (uV); choose on held-out running (select_bandwidths)
    spatial_bw_cm: float = 10.0          # position kernel SD (cm); idem
    likelihood: str = "conditional"      # "poisson" or "conditional" (see module docstring)
    background_fraction: float = 0.01    # share of the intensity spread over all positions
    truncation_sd: float = 3.0           # mark kernel truncated at this many SDs
    occupancy_reg_s: float = 0.1         # seconds added to every position bin's occupancy
    min_peak_uv: float = 0.0             # spikes with a smaller largest mark are left out
    min_encoding_spikes: int = 100       # a source needs this many training spikes in each direction
    min_speed: float = 4.0               # running: speed (cm/s) above this

    def to_dict(self):
        return asdict(self)


def mark_columns(spikes):
    return [c for c in spikes.columns if str(c).startswith("mark")]


def peak_filter(spikes, params, cols=None):
    """Spikes whose largest mark reaches ``params.min_peak_uv``."""
    if not params.min_peak_uv:
        return spikes
    cols = cols or mark_columns(spikes)
    return spikes.loc[np.nanmax(spikes[cols].to_numpy(float), axis=1) >= params.min_peak_uv]


class MarkEncoder:
    """Intensity lambda(m, x) of one source in one running direction (see module docstring)."""

    def __init__(self, marks, positions, occupancy_s, track, params):
        self.params, self.bin_cm = params, track.position_bin_cm
        self.marks = np.asarray(marks, float)
        self.d = self.marks.shape[1]
        edges = position_edges(track)
        self.n_bins = len(edges) - 1
        self.bins = np.clip(np.searchsorted(edges, positions, side="right") - 1, 0, self.n_bins - 1)
        self.occupancy = np.asarray(occupancy_s, float)
        self.counts = np.bincount(self.bins, minlength=self.n_bins).astype(float)
        self.global_rate = len(self.marks) / self.occupancy.sum()
        self.bg_mean = self.marks.mean(axis=0)
        self.bg_std = np.maximum(self.marks.std(axis=0), 10.0)
        self.tree = cKDTree(self.marks)

    def kernel_hist(self, query, mark_bw=None, chunk=512):
        """sum_j K_m(q - m_j) per training position bin, shape (n queries, X)."""
        mark_bw = mark_bw or self.params.mark_bw_uv
        query = np.asarray(query, float)
        n_sd = self.params.truncation_sd
        norm = (np.sqrt(2 * np.pi) * mark_bw) ** -self.d / chi2.cdf(n_sd ** 2, self.d)
        out = np.zeros((len(query), self.n_bins))
        for a in range(0, len(query), chunk):
            q = query[a:a + chunk]
            pairs = cKDTree(q).sparse_distance_matrix(self.tree, n_sd * mark_bw, output_type="ndarray")
            if len(pairs) == 0:
                continue
            w = norm * np.exp(-0.5 * (pairs["v"] / mark_bw) ** 2)
            flat = pairs["i"].astype(np.int64) * self.n_bins + self.bins[pairs["j"]]
            out[a:a + len(q)] = np.bincount(flat, weights=w, minlength=len(q) * self.n_bins).reshape(len(q), self.n_bins)
        return out

    def _sigma(self, spatial_bw):
        return (spatial_bw or self.params.spatial_bw_cm) / self.bin_cm

    def exposure(self, spatial_bw=None):
        return gaussian_filter1d(self.occupancy, self._sigma(spatial_bw), mode="reflect")

    def ground_rate(self, spatial_bw=None):
        """Lambda(x): total rate of the source at x (Hz)."""
        w = self.params.background_fraction
        sm = gaussian_filter1d(self.counts, self._sigma(spatial_bw), mode="reflect")
        return (1 - w) * sm / self.exposure(spatial_bw) + w * self.global_rate

    def log_intensity(self, query, mark_bw=None, spatial_bw=None, hist=None):
        """log lambda(m_i, x) (minus log Lambda(x) for the conditional likelihood), shape (n queries, X)."""
        query = np.asarray(query, float)
        if hist is None:
            hist = self.kernel_hist(query, mark_bw)
        w = self.params.background_fraction
        sm = gaussian_filter1d(hist, self._sigma(spatial_bw), axis=1, mode="reflect")
        bg = np.exp((-0.5 * ((query - self.bg_mean) / self.bg_std) ** 2 - np.log(np.sqrt(2 * np.pi) * self.bg_std)).sum(1))
        lam = (1 - w) * sm / self.exposure(spatial_bw)[None, :] + w * self.global_rate * bg[:, None]
        out = np.log(np.maximum(lam, 1e-300))
        if self.params.likelihood == "conditional":
            out -= np.log(self.ground_rate(spatial_bw))[None, :]
        return out

    def no_spike_rate(self, spatial_bw=None):
        """Rate in the -dt Lambda(x) term (zero for the conditional likelihood)."""
        return np.zeros(self.n_bins) if self.params.likelihood == "conditional" else self.ground_rate(spatial_bw)


@dataclass
class MarkFields:
    """Encoders {context: {source: MarkEncoder}} of the sources ``sources`` (those with enough training spikes in
    every direction), the mark columns used, and the settings."""
    encoders: dict
    sources: tuple
    contexts: tuple
    columns: tuple
    params: MarkParams
    track: object


def _running_frames(position, track, params, intervals=None):
    pos = position.sort_values("time_s").reset_index(drop=True)
    if intervals is not None:
        keep = np.zeros(len(pos), bool)
        for r in intervals.itertuples():
            keep |= (pos.time_s >= r.start_s).to_numpy() & (pos.time_s < r.end_s).to_numpy()
        pos = pos.loc[keep].reset_index(drop=True)
    _, d = running_direction(pos, params.min_speed)
    t = pos.time_s.to_numpy(float)
    dt = np.r_[np.diff(t), np.median(np.diff(t))]
    dt = np.minimum(dt, 5 * np.median(np.diff(t)))                 # gaps between sessions do not count
    x = pos.x_cm.to_numpy(float)
    return t, x, dt, d


def fit_mark_fields(spikes, position, track, params=None, intervals=None, columns=None):
    """Encoders per running direction from running spikes.

    spikes: DataFrame time_s, source (channel group), mark columns (default: every column whose name starts with
    'mark', in uV); position: DataFrame time_s, x_cm (0..track_length_cm); intervals: optional DataFrame start_s,
    end_s of the running sessions to use (default: all of ``position``)."""
    params = params or MarkParams()
    columns = tuple(columns or mark_columns(spikes))
    t, x, dt, d = _running_frames(position, track, params, intervals)
    e = position_edges(track)
    xb = np.clip(np.searchsorted(e, x, side="right") - 1, 0, len(e) - 2)
    sp = peak_filter(spikes, params, list(columns)).sort_values("time_s")
    st = sp.time_s.to_numpy(float)
    k = np.searchsorted(t, st, side="right") - 1
    ok = k >= 0
    ok[ok] &= (st[ok] - t[k[ok]]) <= dt[k[ok]]
    marks = sp[list(columns)].to_numpy(float)
    ok &= np.isfinite(marks).all(1)
    src = sp.source.astype(str).to_numpy()
    encoders = {}
    for name in track.contexts:
        m = d == SIGN[name]
        occ = np.bincount(xb[m], weights=dt[m], minlength=len(e) - 1) + params.occupancy_reg_s
        sel = ok.copy()
        sel[ok] &= d[k[ok]] == SIGN[name]
        encoders[name] = {}
        for s in np.unique(src[sel]):
            j = sel & (src == s)
            if j.sum() >= params.min_encoding_spikes:
                encoders[name][s] = MarkEncoder(marks[j], x[k[j]], occ, track, params)
    sources = tuple(sorted(set.intersection(*[set(encoders[c]) for c in track.contexts])))
    return MarkFields(encoders, sources, tuple(track.contexts), columns, params, track)


def _log_likelihood(fields, sp, n_bins, bin_of_spike, widths, n_jobs=1):
    """(C, S, n_bins) x X log-likelihoods and (S, n_bins) counts of spikes ``sp`` already assigned to bins."""
    C, S, X = len(fields.contexts), len(fields.sources), fields.track.n_position_bins
    ll = np.zeros((C, S, n_bins, X), np.float32)
    counts = np.zeros((S, n_bins), np.int32)
    src = sp.source.astype(str).to_numpy()
    marks = sp[list(fields.columns)].to_numpy(float)
    jobs, onehots = [], {}
    for s, name in enumerate(fields.sources):
        sel = (src == name) & np.isfinite(marks).all(1)
        b = bin_of_spike[sel]
        counts[s] = np.bincount(b, minlength=n_bins)
        if len(b):
            onehots[s] = sparse.csr_matrix((np.ones(len(b)), (b, np.arange(len(b)))), shape=(n_bins, len(b)))
            jobs += [(s, c, marks[sel]) for c in range(C)]
    f = lambda s, c, q: fields.encoders[fields.contexts[c]][fields.sources[s]].log_intensity(q).astype(np.float32)  # noqa: E731
    if n_jobs == 1:
        logs = [f(*j) for j in jobs]
    else:
        from joblib import Parallel, delayed

        logs = Parallel(n_jobs=n_jobs)(delayed(f)(*j) for j in jobs)
    for (s, c, _), lg in zip(jobs, logs):
        ll[c, s] = onehots[s] @ lg
    for s, name in enumerate(fields.sources):
        for c, ctx in enumerate(fields.contexts):
            ll[c, s] -= (widths[:, None] * fields.encoders[ctx][name].no_spike_rate()[None, :]).astype(np.float32)
    return ll, counts


def decode_events(fields, spikes, candidates, bin_s=0.005, n_jobs=1):
    """EventData (list) of the candidate events (DataFrame candidate_id, start_s, end_s) in ``bin_s`` bins."""
    sp = peak_filter(spikes, fields.params, list(fields.columns)).sort_values("time_s")
    sp = sp.loc[sp.source.astype(str).isin(fields.sources)]
    st = sp.time_s.to_numpy(float)
    edges = [time_edges(r.start_s, r.end_s, bin_s) for r in candidates.itertuples()]
    n = np.array([len(e) - 1 for e in edges])
    off = np.r_[0, np.cumsum(n)]
    idx, gbin = [], []
    for j, e in enumerate(edges):                                  # events may overlap: spikes may repeat
        a, b = np.searchsorted(st, [e[0], e[-1]])
        kk = np.arange(a, b)
        idx.append(kk)
        gbin.append(off[j] + np.clip(np.searchsorted(e, st[kk], side="right") - 1, 0, n[j] - 1))
    idx = np.concatenate(idx) if idx else np.empty(0, int)
    gbin = np.concatenate(gbin) if gbin else np.empty(0, int)
    widths = np.concatenate([np.diff(e) for e in edges])
    ll, counts = _log_likelihood(fields, sp.iloc[idx], int(off[-1]), gbin, widths, n_jobs)
    return [EventData(str(r.candidate_id), edges[j], fields.contexts, fields.sources,
                      ll[:, :, off[j]:off[j + 1]].copy(), counts[:, off[j]:off[j + 1]].copy())
            for j, r in enumerate(candidates.itertuples())]


def decode_running(fields, spikes, position, track, bin_s=0.02):
    """Decoded vs true position of running in ``bin_s`` bins (posterior summed over the direction maps).
    DataFrame time_s, x_true, x_decoded, error_cm, hpd90 (true position inside the 90% highest-posterior set),
    n_spikes. For a fair check fit ``fields`` on other laps (``heldout_error``)."""
    t, x, dt, d = _running_frames(position, track, fields.params)
    run = d != 0
    e = time_edges(t[0], t[-1], bin_s)
    tc = (e[:-1] + e[1:]) / 2
    keep = np.interp(tc, t, run.astype(float)) > 0.99
    sp = peak_filter(spikes, fields.params, list(fields.columns)).sort_values("time_s")
    sp = sp.loc[sp.source.astype(str).isin(fields.sources)]
    b = np.searchsorted(e, sp.time_s.to_numpy(float), side="right") - 1
    ok = (b >= 0) & (b < len(tc))
    ok[ok] &= keep[b[ok]]
    new = np.cumsum(keep) - 1                                      # bin index among kept bins
    nb = int(keep.sum())
    ll, counts = _log_likelihood(fields, sp.loc[ok], nb, new[b[ok]], np.full(nb, bin_s))
    L = ll.sum(1)                                                  # (C, T, X)
    post = np.exp(L - logsumexp(L, axis=(0, 2), keepdims=True)).sum(0)
    xc = (position_edges(track)[:-1] + position_edges(track)[1:]) / 2
    x_true = np.interp(tc[keep], t, x)
    tb = np.clip(np.searchsorted(position_edges(track), x_true, side="right") - 1, 0, len(xc) - 1)
    order = np.argsort(-post, axis=1)
    sp_ = np.take_along_axis(post, order, axis=1)
    inside = (np.cumsum(sp_, axis=1) - sp_) < 0.9
    hpd = np.zeros_like(inside)
    np.put_along_axis(hpd, order, inside, axis=1)
    out = pd.DataFrame(dict(time_s=tc[keep], x_true=x_true, x_decoded=xc[post.argmax(1)],
                            hpd90=hpd[np.arange(len(tb)), tb], n_spikes=counts.sum(0),
                            log_score=np.log(np.maximum(post[np.arange(len(tb)), tb], 1e-300)) + np.log(len(xc))))
    out["error_cm"] = (out.x_decoded - out.x_true).abs()
    return out


def heldout_error(spikes, position, track, params=None, n_folds=5, bin_s=0.02, columns=None):
    """``decode_running`` of each of ``n_folds`` time blocks with encoders fitted on the others (column fold)."""
    params = params or MarkParams()
    pos = position.sort_values("time_s").reset_index(drop=True)
    blocks = np.array_split(np.arange(len(pos)), n_folds)
    out = []
    for f, idx in enumerate(blocks):
        test = pos.iloc[idx]
        lo, hi = test.time_s.min(), test.time_s.max()
        train = pos.loc[(pos.time_s < lo) | (pos.time_s > hi)]
        fields = fit_mark_fields(spikes, train, track, params, columns=columns)
        out.append(decode_running(fields, spikes, test, track, bin_s).assign(fold=f))
    return pd.concat(out, ignore_index=True)


def select_bandwidths(spikes, position, track, params=None, mark_grid=(30.0, 40.0, 50.0),
                      spatial_grid=(6.0, 8.0, 10.0, 12.0, 16.0), n_folds=5, bin_s=0.02, columns=None):
    """Held-out decoding of running for every (mark, spatial) bandwidth pair: mean log score (log posterior of the
    true position + log X: 0 = chance; the criterion, a proper scoring rule), median error and 90% HPD coverage.
    Returns the table sorted by log score (best first); use its first row in MarkParams."""
    from dataclasses import replace

    params = params or MarkParams()
    rows = []
    for m in mark_grid:
        for s in spatial_grid:
            p = replace(params, mark_bw_uv=m, spatial_bw_cm=s)
            h = heldout_error(spikes, position, track, p, n_folds, bin_s, columns)
            rows.append(dict(mark_bw_uv=m, spatial_bw_cm=s, log_score=h.log_score.mean(),
                             median_error_cm=h.error_cm.median(), hpd90_coverage=h.hpd90.mean(), n_bins=len(h)))
    return pd.DataFrame(rows).sort_values("log_score", ascending=False).reset_index(drop=True)
