"""Does the decoding change from one directional map to the other during a detected sequence?

Detection is the path detector's (calibrated on randomized data). This module only measures, inside a detected
event, the map evidence over time and how strongly it changes sides, and gives the measure a reference with known
truth: held-out running compressed into replay-length events and decoded with encoders that never saw it (one
direction, so one map, all along). The share of those reference events that look like a map change is the
decoder's own confusion rate at that event length and spike count; spliced reference events (one map, then the
other) give the sensitivity.

Map evidence of a 20 ms window: l_t = log sum_x L(outbound, x) - log sum_x L(inbound, x) (position marginalized, flat
prior), from the summed source log-likelihoods. Change score of a span: the best single split into two segments of
at least ``min_windows`` windows (8 = 55 ms) whose summed evidence has opposite signs, neither segment's evidence
held mostly by one 5 ms bin (a burst); score = the smaller of the two segments' |summed evidence| (nats), i.e. how
strongly the weaker side supports its own map. 0 when no such split exists.
"""
import dataclasses

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .events import WindowParams, stepped


def map_evidence(ev, window=None):
    """(window centres in s, absolute; l_t per window; spikes per window)."""
    window = window or WindowParams()
    Lg, cnt, tc = stepped(ev, window)                       # Lg (C, T, X)
    if Lg.shape[0] != 2:
        raise ValueError("map evidence needs two maps")
    l = logsumexp(Lg[0], axis=-1) - logsumexp(Lg[1], axis=-1)
    return tc + ev.edges[0], l, cnt.sum(0)


def _top_bin_share(v, bin_windows):
    """Largest share of the (positive) evidence ``v`` held by ``bin_windows`` consecutive windows (= one 5 ms bin
    with 20 ms windows stepped by 5 ms)."""
    v = np.clip(v, 0, None)
    tot = v.sum()
    if tot <= 0:
        return 1.0
    if len(v) <= bin_windows:
        return 1.0
    return float(np.convolve(v, np.ones(bin_windows), "valid").max() / tot)


def change_score(l, min_windows=8, max_bin_share=0.5, bin_windows=4):
    """dict(change, split, first_map_sign, n_windows, major_share, minority_run, total): see module docstring.
    A split counts only if both segments have >= ``min_windows`` windows and neither segment's evidence is
    held mostly (> ``max_bin_share``) by one 5 ms bin (``bin_windows`` overlapping windows): a spike burst on one
    source must not make a map change."""
    l = np.asarray(l, float)
    T = len(l)
    out = dict(change=0.0, split=-1, n_windows=T, major_share=np.nan, minority_run=0, total=float(l.sum()))
    if T == 0:
        return out
    side = np.sign(l.sum()) or 1.0
    out["major_share"] = float((np.sign(l) == side).mean())
    run = best = 0
    for v in l:                                            # longest run of windows on the minority side
        run = run + 1 if np.sign(v) == -side else 0
        best = max(best, run)
    out["minority_run"] = int(best)
    if T < 2 * min_windows:
        return out
    c = np.cumsum(l)
    k = np.arange(min_windows, T - min_windows + 1)
    A, B = c[k - 1], c[-1] - c[k - 1]
    s = np.where(np.sign(A) * np.sign(B) < 0, np.minimum(np.abs(A), np.abs(B)), 0.0)
    for i in np.argsort(-s):
        if s[i] <= 0:
            break
        kk = int(k[i])
        if all(_top_bin_share(seg * np.sign(seg.sum()), bin_windows) <= max_bin_share for seg in (l[:kk], l[kk:])):
            out.update(change=float(s[i]), split=kk, first_map_sign=float(np.sign(A[i])))
            break
    return out


def measure(ev, window=None, t0=None, t1=None, min_windows=8):
    """Change score of the windows of ``ev`` whose centres fall in [t0, t1] (whole event if None), with the span's
    spikes and duration."""
    window = window or WindowParams()
    t, l, n = map_evidence(ev, window)
    keep = np.ones(len(t), bool)
    if t0 is not None:
        keep &= t >= t0
    if t1 is not None:
        keep &= t <= t1
    r = change_score(l[keep], min_windows)
    r.update(span_ms=1000 * (t[keep][-1] - t[keep][0]) if keep.any() else 0.0,
             spikes_per_window=float(n[keep].mean()) if keep.any() else 0.0,
             span_spikes=float(n[keep].sum()) if keep.any() else 0.0)
    if r["split"] >= 0:
        r["split_s"] = float(t[keep][r["split"]])
    return r


def splice(a, b, reverse_a=False, reverse_b=False, candidate_id=None):
    """One event: ``a`` then ``b`` (each optionally played backwards in time), on ``a``'s time base."""
    def bins(e, rev):
        ll, c = np.asarray(e.source_ll), np.asarray(e.counts)
        return (ll[:, :, ::-1], c[:, ::-1]) if rev else (ll, c)
    la, ca = bins(a, reverse_a)
    lb, cb = bins(b, reverse_b)
    w = np.diff(a.edges).mean()
    n = la.shape[2] + lb.shape[2]
    return dataclasses.replace(a, source_ll=np.concatenate([la, lb], axis=2), counts=np.concatenate([ca, cb], axis=1),
                               edges=a.edges[0] + w * np.arange(n + 1),
                               candidate_id=candidate_id or f"{a.candidate_id}+{b.candidate_id}")


def reference_thresholds(ref, alpha=0.05, by="span_spikes", n_groups=3):
    """Change score above which only ``alpha`` of the reference (one-map) events fall, per tertile of ``by`` (the score grows with the spikes in the span).
    Returns a DataFrame (lo, hi, threshold, n)."""
    q = np.quantile(ref[by], np.linspace(0, 1, n_groups + 1))
    q[0], q[-1] = -np.inf, np.inf
    rows = []
    for lo, hi in zip(q[:-1], q[1:]):
        g = ref[(ref[by] > lo) & (ref[by] <= hi)]
        rows.append(dict(lo=lo, hi=hi, threshold=float(np.quantile(g.change, 1 - alpha)) if len(g) else np.nan,
                         n=len(g)))
    return pd.DataFrame(rows)


def apply_thresholds(df, thr, by="span_spikes"):
    """Boolean Series: change score above the reference threshold of the row's group."""
    t = np.full(len(df), np.nan)
    for r in thr.itertuples():
        m = (df[by] > r.lo) & (df[by] <= r.hi)
        t[m.to_numpy()] = r.threshold
    return pd.Series(df.change.to_numpy() > t, index=df.index)


def path_evidence(ev, track, window=None, params=None, halfwidth_bins=2):
    """Map evidence along the event's trajectory, the trajectory found without map labels (best monotone path
    through the posterior with both maps summed, ``PathParams.combine_maps``): for each window on the path,
    l_t = log sum_{|x - x_t| <= h} P(outbound, x) - log sum_{|x - x_t| <= h} P(inbound, x).
    Returns (window centres in s, absolute; l_t; spikes per window; position bins), empty if no path."""
    from .path import PathParams, fit_path

    window = window or WindowParams()
    params = dataclasses.replace(params or PathParams(), combine_maps=True)
    f = fit_path(ev, track, window, params)
    if f is None or not f["path"]:
        return np.array([]), np.array([]), np.array([]), np.array([], int)
    w = np.array([p[0] for p in f["path"]])
    x = np.array([p[1] for p in f["path"]])
    J = f["J_maps"]                                          # (2, W, X) joint posterior
    X = J.shape[2]
    l = np.empty(len(w))
    for i, (wi, xi) in enumerate(zip(w, x)):
        a, b = max(0, xi - halfwidth_bins), min(X, xi + halfwidth_bins + 1)
        l[i] = np.log(J[0, wi, a:b].sum() + 1e-300) - np.log(J[1, wi, a:b].sum() + 1e-300)
    return f["t"][w] + ev.edges[0], l, f["spikes"][w], x


def measure_path(ev, track, window=None, t0=None, t1=None, min_windows=8, params=None):
    """``measure`` along the map-free trajectory (``path_evidence``), windows with centres in [t0, t1]."""
    t, l, n, x = path_evidence(ev, track, window, params)
    keep = np.ones(len(t), bool)
    if t0 is not None:
        keep &= t >= t0
    if t1 is not None:
        keep &= t <= t1
    r = change_score(l[keep], min_windows)
    r.update(span_ms=1000 * (t[keep][-1] - t[keep][0]) if keep.sum() > 1 else 0.0,
             spikes_per_window=float(n[keep].mean()) if keep.any() else 0.0,
             span_spikes=float(n[keep].sum()) if keep.any() else 0.0)
    return r
