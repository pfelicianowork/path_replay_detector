"""A simple decoder for sorted units: place fields per running direction, Poisson likelihood per unit.

Use it when you have spike-sorted units and a linearized position. If you have your own decoder (clusterless,
state-space, ...), build ``events.EventData`` from your own per-source log-likelihoods instead.

* ``fit_place_fields``: occupancy and spike counts per position bin during running (speed above ``min_speed``),
  split by running direction (outbound = increasing position), both smoothed with a Gaussian of ``smooth_cm``;
  rate = counts / occupancy, with a floor of ``min_rate_hz``.
* ``decode_events``: every unit's spikes in 5 ms bins of every candidate event, and its log-likelihood
  n log(rate(x)) - dt rate(x) per direction map and position (``PoissonEvents``, built lazily: a session with 100
  units and thousands of events would not fit in memory as full arrays).

This decoder is deliberately plain (it is the one used for the public rat data in the preprint, without the
lab-specific loading). Check that it decodes held-out running well (``heldout_error``) before detecting.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from .events import EventData, position_edges, time_edges


@dataclass
class PlaceFields:
    """Rate maps (C, S, X) in Hz of the units ``units`` in each direction map ``contexts``, and the occupancy
    (C, X) in seconds."""
    rates: np.ndarray
    occupancy: np.ndarray
    units: tuple
    contexts: tuple


def running_direction(position, min_speed=4.0, smooth_s=0.25):
    """Per position sample: speed (cm/s) and direction (+1 increasing position, -1 decreasing, 0 below
    ``min_speed``). ``position``: DataFrame with time_s, x_cm (linearized)."""
    t, x = position.time_s.to_numpy(float), position.x_cm.to_numpy(float)
    dt = np.median(np.diff(t))
    xs = gaussian_filter1d(x, max(smooth_s / dt, 1e-9) / 2.355)
    v = np.gradient(xs, t)
    d = np.where(np.abs(v) >= min_speed, np.sign(v), 0).astype(int)
    return np.abs(v), d


def fit_place_fields(spikes, position, track, min_speed=4.0, smooth_cm=5.0, min_rate_hz=0.01, intervals=None):
    """Place fields per running direction.

    spikes: DataFrame with time_s, unit; position: DataFrame with time_s, x_cm (0..track_length_cm); intervals:
    optional DataFrame start_s, end_s of the running sessions to use (default: all of ``position``)."""
    pos = position.sort_values("time_s").reset_index(drop=True)
    if intervals is not None:
        keep = np.zeros(len(pos), bool)
        for r in intervals.itertuples():
            keep |= (pos.time_s >= r.start_s).to_numpy() & (pos.time_s < r.end_s).to_numpy()
        pos = pos.loc[keep].reset_index(drop=True)
    _, d = running_direction(pos, min_speed)
    t = pos.time_s.to_numpy(float)
    dt = np.r_[np.diff(t), np.median(np.diff(t))]
    dt = np.minimum(dt, 5 * np.median(np.diff(t)))                 # gaps between sessions do not count
    e = position_edges(track)
    xb = np.clip(np.searchsorted(e, pos.x_cm.to_numpy(float), side="right") - 1, 0, len(e) - 2)
    units = tuple(sorted(spikes.unit.unique(), key=str))
    s_index = {u: i for i, u in enumerate(units)}
    st = spikes.time_s.to_numpy(float)
    su = np.array([s_index[u] for u in spikes.unit])
    # each spike takes the position sample before it (and its direction)
    k = np.searchsorted(t, st, side="right") - 1
    ok = (k >= 0) & (k < len(t))
    ok[ok] &= (st[ok] - t[k[ok]]) <= dt[k[ok]]
    contexts = track.contexts
    sign = {"outbound": 1, "inbound": -1}
    sigma = smooth_cm / track.position_bin_cm
    C, S, X = len(contexts), len(units), len(e) - 1
    occ, rates = np.zeros((C, X)), np.zeros((C, S, X))
    for c, name in enumerate(contexts):
        m = d == sign[name]
        o = np.bincount(xb[m], weights=dt[m], minlength=X)
        sk = ok.copy()
        sk[ok] &= d[k[ok]] == sign[name]
        n = np.zeros((S, X))
        np.add.at(n, (su[sk], xb[k[sk]]), 1)
        o_s = gaussian_filter1d(o, sigma, mode="nearest")
        n_s = gaussian_filter1d(n, sigma, axis=1, mode="nearest")
        occ[c] = o
        rates[c] = np.maximum(np.where(o_s[None] > 0, n_s / np.maximum(o_s[None], 1e-12), 0.0), min_rate_hz)
    return PlaceFields(rates, occ, units, tuple(contexts))


class PoissonEvents:
    """Candidate events decoded with ``PlaceFields``: indexing or iterating gives EventData (built on demand),
    slicing gives a smaller PoissonEvents. Behaves as a read-only list of EventData."""

    def __init__(self, ids, edges, counts, fields):
        self.ids, self.edges, self.counts, self.fields = list(ids), list(edges), list(counts), fields
        self._lr = np.log(fields.rates)

    def __len__(self):
        return len(self.ids)

    @property
    def candidate_ids(self):
        return list(self.ids)

    def _event(self, i):
        n, w = self.counts[i].astype(np.float64), np.diff(self.edges[i])
        r = self.fields.rates
        sll = n[None, :, :, None] * self._lr[:, :, None, :] - w[None, None, :, None] * r[:, :, None, :]
        return EventData(self.ids[i], self.edges[i], self.fields.contexts, tuple(map(str, self.fields.units)),
                         sll.astype(np.float32), self.counts[i])

    def __getitem__(self, k):
        if isinstance(k, slice):
            idx = range(len(self))[k]
            return PoissonEvents([self.ids[i] for i in idx], [self.edges[i] for i in idx],
                                 [self.counts[i] for i in idx], self.fields)
        if isinstance(k, (list, np.ndarray)):
            return [self._event(int(i)) for i in k]
        k = int(k)
        return self._event(k if k >= 0 else len(self) + k)

    def __iter__(self):
        for i in range(len(self)):
            yield self._event(i)


def decode_events(fields, spikes, candidates, bin_s=0.005):
    """PoissonEvents of the candidate events (DataFrame candidate_id, start_s, end_s) in ``bin_s`` bins."""
    sp = spikes.sort_values("time_s")
    st = sp.time_s.to_numpy(float)
    s_index = {u: i for i, u in enumerate(fields.units)}
    sid = np.array([s_index.get(u, -1) for u in sp.unit])
    ids, edges, counts = [], [], []
    for r in candidates.itertuples():
        e = time_edges(r.start_s, r.end_s, bin_s)
        a, b = np.searchsorted(st, [e[0], e[-1]])
        k = np.arange(a, b)
        k = k[sid[k] >= 0]
        bins = np.clip(np.searchsorted(e, st[k], side="right") - 1, 0, len(e) - 2)
        c = np.zeros((len(fields.units), len(e) - 1), np.int32)
        np.add.at(c, (sid[k], bins), 1)
        ids.append(str(r.candidate_id))
        edges.append(e)
        counts.append(c)
    return PoissonEvents(ids, edges, counts, fields)


def decode_running(fields, spikes, position, track, bin_s=0.2, min_speed=4.0):
    """Decoded vs true position of running ``position`` samples in ``bin_s`` bins (posterior summed over the
    direction maps). DataFrame time_s, x_true, x_decoded, error_cm. For a fair check, fit ``fields`` on other
    laps (``heldout_error``)."""
    t0, t1 = position.time_s.min(), position.time_s.max()
    e = time_edges(t0, t1, bin_s)
    sp = spikes.sort_values("time_s")
    s_index = {u: i for i, u in enumerate(fields.units)}
    sid = np.array([s_index.get(u, -1) for u in sp.unit])
    ok = sid >= 0
    b = np.searchsorted(e, sp.time_s.to_numpy(float)[ok], side="right") - 1
    inside = (b >= 0) & (b < len(e) - 1)
    n = np.zeros((len(fields.units), len(e) - 1))
    np.add.at(n, (sid[ok][inside], b[inside]), 1)
    lr, r = np.log(fields.rates), fields.rates
    ll = np.einsum("st,csx->ctx", n, lr) - bin_s * r.sum(1)[:, None, :]
    post = np.exp(ll - ll.max(axis=(0, 2), keepdims=True)).sum(0)
    xc = (position_edges(track)[:-1] + position_edges(track)[1:]) / 2
    tc = (e[:-1] + e[1:]) / 2
    speed, _ = running_direction(position, min_speed)
    x_true = np.interp(tc, position.time_s, position.x_cm)
    v = np.interp(tc, position.time_s, speed)
    out = pd.DataFrame(dict(time_s=tc, x_true=x_true, x_decoded=xc[post.argmax(1)], speed=v))
    out["error_cm"] = (out.x_decoded - out.x_true).abs()
    return out.loc[out.speed >= min_speed].reset_index(drop=True)


def heldout_error(spikes, position, track, n_folds=5, bin_s=0.2, **fit_kw):
    """Decoding error of running with fields fitted on the other ``n_folds`` - 1 time blocks. DataFrame as
    ``decode_running`` with the fold of each bin."""
    t = position.time_s.to_numpy(float)
    blocks = np.array_split(np.arange(len(t)), n_folds)
    out = []
    for f, idx in enumerate(blocks):
        test = position.iloc[idx]
        lo, hi = test.time_s.min(), test.time_s.max()
        train = position.loc[(position.time_s < lo) | (position.time_s > hi)]
        fields = fit_place_fields(spikes, train, track, **fit_kw)
        out.append(decode_running(fields, spikes, test, track, bin_s, fit_kw.get("min_speed", 4.0)).assign(fold=f))
    return pd.concat(out, ignore_index=True)
