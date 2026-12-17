"""Synthetic replay events with a known trajectory, for understanding the path detector (``path``).

A toy place-cell population (one Gaussian field per cell and direction map; part of the cells change field between
the outbound and inbound maps) fires Poisson spikes along a trajectory compressed into a replay-length event. Each
cell is one decoding source: its log-likelihood per 5 ms bin is n log(lambda(x) dt) - lambda(x) dt, the same
quantity the clusterless decoder gives per tetrode (decode.EventData), so the events go through the real detector
code unchanged: path.score_events, calibration on randomized datasets made with the same per-source
transforms as the real data (events.end_preserving_offsets), classify.

Event kinds (``kind``):

* ``sequence``: constant-speed movement from ``start_cm`` to ``end_cm`` over ``duration_s``;
* ``stationary``: the same spikes, position fixed at ``start_cm`` (local content, no movement);
* ``random``: a new random position every 20 ms (content without order);
* ``two_pieces``: two short sequences in different places, back to back (a jump in the middle).

Every event has ``pad_s`` of background firing before and after, so the detector must find where the sequence is.
``sweep`` scores grids of length / speed / spike rate with the calibrated thresholds and returns, per event, the
truth next to the detector's output (detected, start, end, recovered extent).
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import path as rpath
from .events import CONTEXTS, EventData, Track, WindowParams, end_preserving_offsets, position_edges



@dataclass(frozen=True)
class ToyPopulation:
    """Field centres and widths (cells x maps), peak rate and background of a toy place-cell population."""
    centres: np.ndarray        # (N, 2) cm
    widths: np.ndarray         # (N, 2) cm (Gaussian SD)
    peak_hz: float
    background_hz: float
    track_length_cm: float

    def rates(self, x):
        """(2, N, len(x)) firing rate (Hz) of every cell in each map at positions ``x`` (cm)."""
        d = (np.asarray(x)[None, None, :] - self.centres.T[:, :, None]) / self.widths.T[:, :, None]
        return self.background_hz + self.peak_hz * np.exp(-0.5 * d ** 2)


def toy_population(track_length_cm=194.0, n_cells=60, width_cm=(8.0, 16.0), remap=0.5, peak_hz=15.0,
                   background_hz=0.5, seed=0):
    """``n_cells`` cells with fields spread evenly (jittered) along the track; ``remap`` of them take a new random
    field in the inbound map (direction-selective cells), the rest keep it."""
    rng = np.random.default_rng(seed)
    L = track_length_cm
    c0 = (np.arange(n_cells) + rng.uniform(0, 1, n_cells)) * L / n_cells
    c1 = np.where(rng.random(n_cells) < remap, rng.uniform(0, L, n_cells), c0)
    w = rng.uniform(*width_cm, size=(n_cells, 2))
    return ToyPopulation(np.c_[c0, c1], w, peak_hz, background_hz, L)


# Kinds of synthetic event and what a detector should do with them (benchmark): 'yes' = a sequence to find,
# 'no' = content without a continuous trajectory, 'part' = contains a sequence piece (finding one piece is right).
KINDS = {
    "sequence": "yes",        # constant speed from start to end
    "paused": "yes",          # the same, stopping for ~40 ms halfway (still firing)
    "two_ripples": "yes",     # the same, silent for ~50 ms halfway while the trajectory moves on (across two ripples)
    "map_switch": "yes",      # the same, first half in one direction map, second half in the other
    "accelerating": "yes",    # speed rising 4x from start to end
    "reversing": "part",      # out to the end point and back
    "reversing_map": "part",  # out to the end point in one direction map, back in the other
    "two_pieces": "part",     # two short sequences in different places, back to back (a jump between them)
    "stationary": "no",       # one position
    "random": "no",           # a new random position every 20 ms
    "ordered_blobs": "no",    # three positions in order, each held a third of the time (order without movement)
    "reward_flicker": "no",   # alternating between the two reward ends every 20-40 ms
}


def kinematics(kind, n_bins, bin_s, start_cm, end_cm, L, rng, context=0, piece_cm=50.0):
    """(position cm, direction map index, firing gain) of every bin of the content part of an event."""
    t = np.arange(n_bins) / max(n_bins - 1, 1)
    ctx = np.full(n_bins, int(context))
    gain = np.ones(n_bins)
    line = lambda u: start_cm + (end_cm - start_cm) * u  # noqa: E731
    if kind in ("sequence", "map_switch"):
        x = line(t)
        if kind == "map_switch":
            ctx[n_bins // 2:] = 1 - int(context)
    elif kind == "paused":
        p = min(n_bins // 2, int(round(0.04 / bin_s)))
        u = np.r_[np.linspace(0, 0.5, (n_bins - p) // 2), np.full(p, 0.5),
                  np.linspace(0.5, 1, n_bins - p - (n_bins - p) // 2)]
        x = line(u)
    elif kind == "two_ripples":
        x = line(t)
        g = min(n_bins // 3, int(round(0.05 / bin_s)))
        a = (n_bins - g) // 2
        gain[a:a + g] = 0.0
    elif kind == "accelerating":
        x = line(t ** 2 * 0.6 + t * 0.4)               # speed 0.4 -> 1.6 x the mean
    elif kind in ("reversing", "reversing_map"):
        x = line(1 - np.abs(1 - 2 * t))
        if kind == "reversing_map":
            ctx[n_bins // 2:] = 1 - int(context)
    elif kind == "stationary":
        x = np.full(n_bins, float(start_cm))
    elif kind == "random":
        k = max(1, int(round(0.02 / bin_s)))
        x = np.repeat(rng.uniform(0, L, int(np.ceil(n_bins / k))), k)[:n_bins]
    elif kind == "two_pieces":
        h = n_bins // 2
        a = rng.uniform(0, L - piece_cm)
        b = (a + L / 2 + rng.uniform(-L / 8, L / 8)) % (L - piece_cm)
        x = np.r_[a + piece_cm * np.linspace(0, 1, h), b + piece_cm * np.linspace(0, 1, n_bins - h)]
    elif kind == "ordered_blobs":
        x = line(np.minimum(np.floor(t * 3), 2) / 2)
    elif kind == "reward_flicker":
        k = max(1, int(round(rng.uniform(0.02, 0.04) / bin_s)))
        x = np.where((np.arange(n_bins) // k) % 2 == 0, 0.04 * L, 0.96 * L)
    else:
        raise ValueError(f"kind '{kind}': one of {list(KINDS)}")
    return x, ctx, gain


def trajectory(kind, n_bins, bin_s, start_cm, end_cm, L, rng, piece_cm=50.0):
    """Position (cm) of every bin of the content part of an event (``kinematics``)."""
    return kinematics(kind, n_bins, bin_s, start_cm, end_cm, L, rng, piece_cm=piece_cm)[0]


def synthetic_event(pop, cfg, kind="sequence", start_cm=20.0, end_cm=170.0, duration_s=0.15, spikes_per_s=1500.0,
                    context=0, pad_s=0.03, bin_s=0.005, candidate_id="sim", rng=None, flank_s=0.0, flank="random",
                    flank_rate=0.6):
    """(EventData decoded in ``bin_s`` bins, truth dict). ``spikes_per_s``: population firing during the
    sequence (real mouse tetrode candidates: ~1000-2000 spikes/s on the decoding tetrodes); the pads fire at the
    background rate only. ``flank_s`` > 0 adds that much activity without a sequence before and after the
    sequence (inside the pads), at ``flank_rate`` x ``spikes_per_s``: ``flank='random'`` a new random position and
    map every 20 ms, ``'stationary'`` one random position and map held (like real events, where a sequence sits
    among other activity)."""
    rng = rng or np.random.default_rng()
    L = cfg.track_length_cm
    xs = (lambda e: (e[:-1] + e[1:]) / 2)(position_edges(cfg))
    n_seq, n_pad = max(2, int(round(duration_s / bin_s))), int(round(pad_s / bin_s))
    x_seq, ctx, gain = kinematics(kind, n_seq, bin_s, start_cm, end_cm, L, rng, context)
    n_core = n_seq
    n_fl = int(round(flank_s / bin_s))
    if n_fl > 0:
        def side():
            if flank == "stationary":
                return np.full(n_fl, rng.uniform(0, L)), np.full(n_fl, int(rng.integers(2)))
            kb = max(1, int(round(0.02 / bin_s)))
            nb = int(np.ceil(n_fl / kb))
            return (np.repeat(rng.uniform(0, L, nb), kb)[:n_fl], np.repeat(rng.integers(0, 2, nb), kb)[:n_fl])
        (xa, ca), (xb, cb) = side(), side()
        x_seq = np.r_[xa, x_seq, xb]
        ctx = np.r_[ca, ctx, cb]
        gain = np.r_[np.full(n_fl, flank_rate), gain, np.full(n_fl, flank_rate)]
        n_seq = len(x_seq)
    x_seq = np.clip(x_seq, 0, L - 1e-6)
    r = pop.rates(x_seq)                                                 # (2, N, T) Hz
    lam_seq = r[ctx, :, np.arange(n_seq)].T                              # (N, T): each bin's map
    lam_seq *= spikes_per_s / lam_seq.sum(0, keepdims=True)              # population rate fixed, content from fields
    lam_seq = np.where(gain[None, :] > 0, lam_seq * gain[None, :], pop.background_hz)
    lam = np.c_[np.full((len(lam_seq), n_pad), pop.background_hz), lam_seq,
                np.full((len(lam_seq), n_pad), pop.background_hz)]
    counts = rng.poisson(lam * bin_s)                                    # (N, T)
    enc = pop.rates(xs) * bin_s                                          # (2, N, X) expected count per bin
    sll = (counts[None, :, :, None] * np.log(enc[:, :, None, :]) - enc[:, :, None, :]).astype(np.float32)
    T = counts.shape[1]
    edges = np.arange(T + 1) * bin_s
    ev = EventData(candidate_id=candidate_id, edges=edges, contexts=CONTEXTS,
                   source_names=tuple(f"cell{i:03d}" for i in range(len(counts))), source_ll=sll,
                   counts=counts.astype(np.int32))
    moving = KINDS.get(kind) == "yes"
    truth = dict(candidate_id=candidate_id, kind=kind, expected=KINDS.get(kind), true_map=CONTEXTS[context],
                 true_start_cm=float(x_seq[n_fl]), true_end_cm=float(x_seq[n_fl + n_core - 1]),
                 true_duration_s=n_core * bin_s,
                 true_extent_cm=float(np.ptp(x_seq[n_fl:n_fl + n_core])) if moving else 0.0,
                 true_speed_m_s=float(abs(x_seq[n_fl + n_core - 1] - x_seq[n_fl]) / (n_core * bin_s) / 100) if moving else 0.0,
                 spikes_per_s=spikes_per_s, seq_t0=(n_pad + n_fl) * bin_s, seq_t1=(n_pad + n_fl + n_core) * bin_s,
                 flank_s=n_fl * bin_s, flank=flank if n_fl else "none")
    return ev, truth


def make_events(pop, cfg, design, rng):
    """Synthetic events from ``design`` (DataFrame, one row per event: kind, start_cm, end_cm, duration_s,
    spikes_per_s, context). Returns (events, truth DataFrame)."""
    events, truth = [], []
    for i, r in enumerate(design.itertuples(index=False)):
        ev, t = synthetic_event(pop, cfg, r.kind, r.start_cm, r.end_cm, r.duration_s, r.spikes_per_s,
                                int(r.context), candidate_id=f"sim{i:05d}", rng=rng,
                                flank_s=float(getattr(r, "flank_s", 0.0)), flank=str(getattr(r, "flank", "random")))
        events.append(ev)
        truth.append({**t, **{k: v for k, v in r._asdict().items() if k not in t and k not in ("start_cm", "end_cm")}})
    return events, pd.DataFrame(truth)


def random_design(n, L, rng, kinds=("sequence", "stationary", "random", "two_pieces"),
                  extent=(0.15, 0.9), speed_m_s=(2.0, 12.0), spikes_per_s=(500.0, 2500.0)):
    """``n`` events with kinds, lengths (fraction of the track), speeds and rates drawn uniformly."""
    kind = rng.choice(list(kinds), n)
    ext = rng.uniform(*extent, n) * L
    start = rng.uniform(0, L - ext)
    fwd = rng.random(n) < 0.5
    s, e = np.where(fwd, start, start + ext), np.where(fwd, start + ext, start)
    dur = np.clip(ext / (100 * rng.uniform(*speed_m_s, n)), 0.04, 0.75)
    return pd.DataFrame(dict(kind=kind, start_cm=s, end_cm=e, duration_s=dur,
                             spikes_per_s=rng.uniform(*spikes_per_s, n), context=rng.integers(0, 2, n)))


def calibrate(events, cfg, params=None, seg_params=None, n_datasets=10, end_cm=30.0, n_groups=4, seed=0):
    """Thresholds from randomized datasets of ``events`` (each source's map flipped end-for-end at random and its
    middle circularly shifted, as ``null_kind: end_preserving``). Returns (threshold table, randomized scores)."""
    params, seg_params = params or rpath.PathParams(), seg_params or WindowParams()
    rng = np.random.default_rng(seed)
    names = events[0].source_names
    n_x = events[0].source_ll.shape[-1]
    end_bins = int(round(end_cm / cfg.position_bin_cm))
    null = pd.concat([rpath.score_events(events, cfg, seg_params, params, end_preserving_offsets(names, n_x, rng, end_bins),
                                         d, continuation=False) for d in range(n_datasets)], ignore_index=True)
    return rpath.calibrate(null, params, n_groups), null


def score(events, truth, cfg, table, params=None, seg_params=None):
    """Detector output next to the truth: detected, start / end / extent of the best path, and whether the path
    lies inside the true sequence (``in_sequence``: its time span overlaps the sequence part of the event)."""
    params, seg_params = params or rpath.PathParams(), seg_params or WindowParams()
    sc = rpath.score_events(events, cfg, seg_params, params, continuation=False)
    sc["detected"] = rpath.classify(sc, table, params)
    out = truth.merge(sc, on="candidate_id")
    out["found_extent_cm"] = (out.end_cm - out.start_cm).abs()
    out["recovered"] = np.where(out.true_extent_cm > 0, out.found_extent_cm / out.true_extent_cm, np.nan)
    out["recovered_sup"] = np.where(out.true_extent_cm > 0, out.sup_extent_cm / out.true_extent_cm, np.nan)
    out["right_direction"] = np.sign(out.end_cm - out.start_cm) == np.sign(out.true_end_cm - out.true_start_cm)
    out["right_map"] = out.map == out.true_map
    return out


def sweep(pop, cfg, factor, values, n_per=40, base=None, params=None, seg_params=None, table=None, seed=1):
    """Detection of ``sequence`` events while one factor varies: 'extent' (fraction of the track), 'speed_m_s',
    'spikes_per_s' or 'duration_s'; the others stay at ``base`` (extent 0.5, speed 5 m/s, 1500 spikes/s).
    Returns one row per event (``score``) with the factor's value in ``value``."""
    base = {**dict(extent=0.5, speed_m_s=5.0, spikes_per_s=1500.0), **(base or {})}
    rng = np.random.default_rng(seed)
    L = cfg.track_length_cm
    rows = []
    for v in values:
        b = {**base, factor: v}
        ext = b["extent"] * L
        dur = b.get("duration_s") if factor == "duration_s" else ext / (100 * b["speed_m_s"])
        if factor == "duration_s":
            ext = min(L, b["speed_m_s"] * 100 * v)
        start = rng.uniform(0, L - ext, n_per)
        fwd = rng.random(n_per) < 0.5
        d = pd.DataFrame(dict(kind="sequence", start_cm=np.where(fwd, start, start + ext),
                              end_cm=np.where(fwd, start + ext, start), duration_s=dur,
                              spikes_per_s=b["spikes_per_s"], context=rng.integers(0, 2, n_per)))
        ev, tr = make_events(pop, cfg, d, rng)
        tr["candidate_id"] = tr.candidate_id + f"_{factor}{v:g}"
        ev = [replace(e, candidate_id=c) for e, c in zip(ev, tr.candidate_id)]
        rows.append(score(ev, tr, cfg, table, params, seg_params).assign(factor=factor, value=v))
    return pd.concat(rows, ignore_index=True)


def summary(scored, by=("factor", "value")):
    """Detection rate (with the Wilson 95% interval) and, among detections, median recovered extent per group."""
    from .calibration import wilson

    rows = []
    for k, g in scored.groupby(list(by), sort=False):
        n, h = len(g), int(g.detected.sum())
        lo, hi = wilson(h, n)
        d = g.loc[g.detected]
        rows.append(dict(zip(by, k if isinstance(k, tuple) else (k,)), n=n, detected=h / n, lo=lo, hi=hi,
                         recovered=d.recovered.median() if len(d) else np.nan,
                         recovered_sup=d.recovered_sup.median() if len(d) else np.nan,
                         right_direction=d.right_direction.mean() if len(d) else np.nan))
    return pd.DataFrame(rows)


def default_config(track_length_cm=194.0):
    """Track (2.5 cm position bins, as the real decoding)."""
    return Track(track_length_cm=track_length_cm)
