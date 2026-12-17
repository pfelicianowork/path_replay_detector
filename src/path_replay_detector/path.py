"""Constrained-trajectory replay detection on the 20 ms / 5 ms decoding (path detector).

The decoding is 20 ms windows stepped by 5 ms (``events.stepped``), posterior joint over (direction map,
position). ``cfg`` in this module is an ``events.Track`` (any object with ``track_length_cm`` and
``n_position_bins``), ``seg_params`` an ``events.WindowParams``. For each map and each direction along the track, dynamic
programming finds the best path through the event's windows that

* moves one way only: each 5 ms step goes 0..``max_step_cm`` forward (no jumps, no turning back);
* does not stand still for long: at most ``max_pause_windows`` steps in a row without moving;
* may start and end anywhere in the event (the best stretch, so a pause before or after a sweep is left out).

A window's evidence for position x is l = log(P(map, x) + eps / (C X)) - log(1 / (C X)): 0 for a flat posterior,
negative where the posterior is low (a path in the weaker map, or away from the decoded position, scores badly).
The best path over maps and directions is kept, and on its windows:

* ``move_gain`` = path evidence - evidence of the best single position (moving vs standing still);
* ``smooth`` = path evidence / evidence of the best position of every window (free jumping);
* ``sup_disp_cm`` / ``sup_disp_frac`` = distance moved between windows that are both confident (peak > ``peak_factor``
  x uniform) and decoded within ``near_cm`` of the path, absolute and as a share of the distance moved: the
  movement itself must be seen in the decoding, not crossed in silence;
* ``net_cm`` = net displacement with ``end_cm`` clipped at each reward end, ``duration``, ``speed``, map ``share``;
* ``start_cm`` / ``end_cm``: the path's first and last position. A window with a flat posterior adds a little
  positive evidence (log(1 + eps)), so the path can run on into near-silent flanks of the event and overstate its
  length. ``sup_start_cm`` / ``sup_end_cm`` / ``sup_extent_cm`` measure it between the first and last *supported*
  windows (confident and within ``near_cm`` of the path): the length to report (descriptor, not used to detect).

An event is a replay when it passes the hard criteria (net, smoothness, supported movement, duration) and its
``move_gain`` is above a threshold set per spike-count group so that ``target_fpr`` of the randomized events
pass (as for the other detectors).

With ``combine_maps`` the path is fitted on the posterior summed over the two direction maps (as Mallory et al.
decode a joint posterior), so a sequence may continue when the decoding switches map; ``map_switches`` and
``outbound_share`` describe the maps along the path.

Descriptors that do not take part in detection: ``forward`` (the path runs the way the animal ran in that map),
``n_gaps`` / ``gap_ms`` (dips in activity of >= ``gap_min_s`` that the path crosses, e.g. between two ripples:
windows with fewer than ``gap_fraction`` x the path's median spike count) and ``unsupported_cm`` (distance moved
without decoded support).

``shuffle_test`` gives, per event, the three within-event shuffles of the line test (time, position, spike train)
applied to the path fit, as a description of each detection; detection itself is calibrated on the randomized
datasets.

``VERSION`` names the method; it is written with every result so outputs from different versions are not mixed.
"""

VERSION = "path-1.6 (2026-11-19)"     # 1.6: supported length (sup_start_cm / sup_end_cm / sup_extent_cm, and cont_*):
                                      #      the path between its first and last supported windows; the full path
                                      #      can run on into near-silent flanks (detection unchanged).
                                      # 1.5: p vs chance from (randomized hits + 1) / (randomized events + 1), so an
                                      #      epoch with no randomized hit gets a p (detection unchanged).
                                      # 1.4: refined segment detector out of the protocol (deprecated);
                                      #      any_sequence = path or continuation. 1.3: segment jumps in cm

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .calibration import spike_group, spike_group_edges
from .events import position_edges, stepped


@dataclass(frozen=True)
class PathParams:
    max_step_cm: float = 10.0          # largest move per 5 ms step (~20 m/s)
    max_pause_windows: int = 6         # most 5 ms steps in a row without moving (30 ms)
    end_cm: float = 20.0               # reward-end zone clipped from the displacement
    near_cm: float = 10.0              # decoded position this close to the path supports it
    peak_factor: float = 5.0           # confident window: peak posterior > peak_factor x uniform
    eps: float = 0.1                   # posterior floor (x uniform) in the evidence
    min_net_cm: float = 30.0
    min_smooth: float = 0.8
    min_support_frac: float = 0.5
    min_support_cm: float = 20.0
    min_duration_s: float = 0.04
    target_fpr: float = 0.001          # randomized events allowed per spike-count group
    gap_min_s: float = 0.02            # descriptors only: an activity dip crossed by the path lasts at least this
    gap_fraction: float = 0.25         # ... with spikes per window below this fraction of the path's median
    combine_maps: bool = False         # fit the path on the posterior summed over direction maps (a path may
    #                                    continue when the decoding switches map); False: one map at a time
    # cross-map continuation: a path in one map continued by a path in the other map (``continuation``)
    cont_max_gap_s: float = 0.1        # time from the end of the first piece to the start of the second
    cont_overlap_s: float = 0.03       # ... or the second may start this long before the first ends (map switch)
    cont_back_cm: float = 40.0         # second piece may start this far behind where the first stopped ...
    cont_ahead_cm: float = 30.0        # ... or this far ahead (along the direction of travel)
    cont_piece_net_cm: float = 20.0    # each piece on its own: net displacement ...
    cont_piece_support_cm: float = 15.0  # ... and supported movement

    def to_dict(self):
        return asdict(self)


def best_path(l, max_step, max_pause, direction):
    """Best monotone path through the evidence ``l`` (W windows, X positions): each step moves 0..``max_step``
    bins in ``direction`` (+1 or -1), with at most ``max_pause`` zero steps in a row; it may start at any
    window. Returns (summed evidence, [(window, position bin), ...])."""
    W, X = l.shape
    neg = -1e18
    V = np.full((X, max_pause + 1), neg)                    # best score ending at x after k pauses in a row
    back = np.zeros((W, X, max_pause + 1, 2), np.int32)     # predecessor (x, k); x = -1: the path starts here
    best, best_at = neg, None
    for w in range(W):
        new = np.full((X, max_pause + 1), neg)
        prev_best, prev_k = V.max(1), V.argmax(1)
        cand, src = np.zeros(X), np.full(X, -1)               # start fresh (score 0)
        for s in range(1, max_step + 1):
            if direction > 0:
                shifted, origin = np.r_[np.full(s, neg), prev_best[:-s]], np.arange(X) - s
            else:
                shifted, origin = np.r_[prev_best[s:], np.full(s, neg)], np.arange(X) + s
            better = shifted > cand
            cand, src = np.where(better, shifted, cand), np.where(better, origin, src)
        new[:, 0] = l[w] + cand
        back[w, :, 0, 0] = src
        back[w, :, 0, 1] = np.where(src >= 0, prev_k[np.clip(src, 0, X - 1)], 0)
        new[:, 1:] = l[w][:, None] + V[:, :-1]               # pause: stay at x
        back[w, :, 1:, 0] = np.arange(X)[:, None]
        back[w, :, 1:, 1] = np.arange(max_pause)[None, :]
        V = new
        i = np.unravel_index(np.argmax(V), V.shape)
        if V[i] > best:
            best, best_at = V[i], (w, i[0], i[1])
    if best_at is None:
        return 0.0, []
    w, x, k = best_at
    path = []
    while True:
        path.append((w, x))
        px, pk = back[w, x, k]
        if px < 0 or w == 0:
            break
        w, x, k = w - 1, px, pk
    return float(best), path[::-1]


def fit_path(ev, cfg, seg_params, params, offsets=None):
    """Best path of one event decoded in ``seg_params.step_s`` bins (``offsets``: a randomized dataset).
    Returns dict(J (C, W, X) joint posterior, t window centres (s from the event start), x position centres,
    path [(window, bin)], map index, direction, score), or None when the event is too short."""
    xs = (lambda e: (e[:-1] + e[1:]) / 2)(position_edges(cfg))
    X = len(xs)
    k = int(round(seg_params.window_s / seg_params.step_s))
    if ev.source_ll.shape[2] < k + 2:
        return None
    Lg, counts, tc = stepped(ev, seg_params, offsets)
    J = J_maps = np.exp(Lg - logsumexp(Lg, axis=(0, 2), keepdims=True))
    if params.combine_maps:                                  # posterior over position, both maps summed
        J = J_maps.sum(0, keepdims=True)
    C = J.shape[0]
    step = max(1, int(round(params.max_step_cm / (cfg.track_length_cm / X))))
    best = None
    for c in range(C):
        lc = np.log(J[c] + params.eps / (C * X)) - np.log(1.0 / (C * X))
        for d in (1, -1):
            sc, path = best_path(lc, step, params.max_pause_windows, d)
            if len(path) >= 2 and (best is None or sc > best["score"]):
                best = dict(score=sc, path=path, map=c, direction=d, evidence=lc)
    if best is None:
        return None
    best.update(J=J, J_maps=J_maps, t=tc, x=xs, spikes=counts.sum(0))
    return best


def path_maps(J_maps, w, x, min_windows=4):
    """Map that holds more posterior at the path, window by window (index into the contexts), and the number of
    switches between maps, counting only stretches of >= ``min_windows`` windows (20 ms) so flicker is ignored."""
    dom = J_maps[:, w, x].argmax(0)
    runs, start = [], 0
    for i in range(1, len(dom) + 1):
        if i == len(dom) or dom[i] != dom[start]:
            runs.append((int(dom[start]), i - start))
            start = i
    kept = [m for m, n in runs if n >= min_windows]
    return dom, int(sum(a != b for a, b in zip(kept[:-1], kept[1:])))


def score_event(ev, cfg, seg_params, params, offsets=None):
    """Path metrics of one event (dict; only candidate_id and n_spikes when no path could be fitted)."""
    out = dict(candidate_id=ev.candidate_id, n_spikes=int(ev.counts.sum()))
    f = fit_path(ev, cfg, seg_params, params, offsets)
    if f is None:
        return out
    J, tc, xs, lc, c = f["J"], f["t"], f["x"], f["evidence"], f["map"]
    C, X, L = J.shape[0], len(xs), cfg.track_length_cm
    w = np.array([p[0] for p in f["path"]])
    x = np.array([p[1] for p in f["path"]])
    span = slice(w[0], w[-1] + 1)
    e_stat, e_free = float(lc[span].sum(0).max()), float(lc[span].max(1).sum())
    conf = J[c][w].max(1) > params.peak_factor / (C * X)
    ok = conf & (np.abs(xs[J[c][w].argmax(1)] - xs[x]) <= params.near_cm)
    cx = np.clip(xs[x], params.end_cm, L - params.end_cm)
    steps = np.abs(np.diff(cx))
    moved, sup = float(steps.sum()), float(steps[ok[1:] & ok[:-1]].sum())
    dur = float(tc[w[-1]] - tc[w[0]])
    net = float(abs(cx[-1] - cx[0]))
    # a gap is a dip in activity crossed by the path: windows with < gap_fraction of the path's median spike count;
    # n such windows in a row = a dip of about n x step + (window - step)
    cnt = f["spikes"][w]
    pad = seg_params.window_s - seg_params.step_s
    gaps = [n * seg_params.step_s + pad for n in _run_lengths(cnt < params.gap_fraction * np.median(cnt))]
    gaps = [g for g in gaps if g >= params.gap_min_s - 1e-9]
    dom, switches = path_maps(f["J_maps"], w, x)
    run_dir = np.array([1 if k == "outbound" else -1 for k in ev.contexts])   # running direction of each map
    fwd = run_dir[dom] * f["direction"] > 0                  # window by window: along its map's running direction
    out.update(detector_version=VERSION, n_gaps=len(gaps), gap_ms=1000.0 * sum(gaps),
               unsupported_cm=moved - sup, forward=bool(fwd.mean() >= 0.5), forward_share=float(fwd.mean()),
               map_switches=switches, outbound_share=float((run_dir[dom] > 0).mean()))
    out.update(map="both" if params.combine_maps else ev.contexts[c], direction=int(f["direction"]),
               e_path=f["score"], e_stat=e_stat, e_free=e_free,
               move_gain=f["score"] - e_stat, smooth=f["score"] / e_free if e_free > 0 else np.nan,
               support=float(ok.mean()), sup_disp_cm=sup, sup_disp_frac=sup / moved if moved > 0 else 0.0,
               net_cm=net, duration=dur, n_win=len(w), speed=net / max(dur, 1e-9) / 100.0,
               share=float(J[c][span].sum() / J[:, span].sum()), start_cm=float(xs[x[0]]), end_cm=float(xs[x[-1]]),
               **_supported_span(xs[x], ok, "sup_"),
               t_start=float(ev.edges[0] + tc[w[0]] - seg_params.window_s / 2),
               t_end=float(ev.edges[0] + tc[w[-1]] + seg_params.window_s / 2))
    return out


def _piece(J, c, path, lc, xs, params, L):
    """Metrics of one path ``[(window, bin)]`` in map ``c`` (evidence ``lc``): evidence along it, standing still
    and free jumping over its windows, net / moved / supported distance (reward ends clipped)."""
    C, X = J.shape[0], len(xs)
    w = np.array([p[0] for p in path])
    x = np.array([p[1] for p in path])
    span = slice(w[0], w[-1] + 1)
    e_path = float(lc[w, x].sum())
    conf = J[c][w].max(1) > params.peak_factor / (C * X)
    ok = conf & (np.abs(xs[J[c][w].argmax(1)] - xs[x]) <= params.near_cm)
    cx = np.clip(xs[x], params.end_cm, L - params.end_cm)
    steps = np.abs(np.diff(cx))
    return dict(map=c, w=w, x=x, e_path=e_path, e_stat=float(lc[span].sum(0).max()), e_free=float(lc[span].max(1).sum()),
                net=float(abs(cx[-1] - cx[0])), moved=float(steps.sum()), sup=float(steps[ok[1:] & ok[:-1]].sum()),
                ok=ok)


def _supported_span(pos, ok, prefix):
    """Path position (cm) at its first and last supported window and the distance between them (0 with one
    supported window, NaN with none)."""
    if not ok.any():
        return {f"{prefix}start_cm": np.nan, f"{prefix}end_cm": np.nan, f"{prefix}extent_cm": np.nan}
    p = pos[ok]
    return {f"{prefix}start_cm": float(p[0]), f"{prefix}end_cm": float(p[-1]), f"{prefix}extent_cm": float(abs(p[-1] - p[0]))}


def fit_continuation(ev, cfg, seg_params, params, offsets=None):
    """Best cross-map continuation of one event: a one-way path in one direction map (A) followed, within
    ``cont_max_gap_s`` (or starting up to ``cont_overlap_s`` before A ends: the decoding is split between the maps
    for a few windows at a switch), by a path in the other map (B) going the same way along the track and starting
    near where A stopped (``cont_back_cm`` behind to ``cont_ahead_cm`` ahead); each piece with >= ``cont_piece_net_cm`` net and
    >= ``cont_piece_support_cm`` supported movement. Candidates: each map's best path with the other map's best
    path after it (or before it). Returns dict(pieces [A, B] (_piece), direction, J, t, x, spikes) or None."""
    xs = (lambda e: (e[:-1] + e[1:]) / 2)(position_edges(cfg))
    X, L = len(xs), cfg.track_length_cm
    k = int(round(seg_params.window_s / seg_params.step_s))
    if ev.source_ll.shape[2] < k + 2:
        return None
    Lg, counts, tc = stepped(ev, seg_params, offsets)
    J = np.exp(Lg - logsumexp(Lg, axis=(0, 2), keepdims=True))
    C, W = J.shape[:2]
    if C < 2:                                                # one-way track: no other map to continue in
        return None
    step = max(1, int(round(params.max_step_cm / (cfg.track_length_cm / X))))
    lcs =[np.log(J[c] + params.eps / (C * X)) - np.log(1.0 / (C * X)) for c in range(C)]
    max_gap = int(round(params.cont_max_gap_s / seg_params.step_s))
    overlap = int(round(params.cont_overlap_s / seg_params.step_s))

    def fit(c, d, a, b):
        if b - a < 2:
            return None
        _, path = best_path(lcs[c][a:b], step, params.max_pause_windows, d)
        return [(w + a, x) for w, x in path] if len(path) >= 2 else None

    def ok_piece(pc):
        return pc["net"] >= params.cont_piece_net_cm and pc["sup"] >= params.cont_piece_support_cm

    best = None
    for d in (1, -1):
        for c1 in range(C):
            for c2 in range(C):
                if c1 == c2:
                    continue
                pairs = []
                pa = fit(c1, d, 0, W)                         # A = best path of map c1, B after it in map c2
                if pa is not None:
                    pb = fit(c2, d, max(0, pa[-1][0] + 1 - overlap), W)
                    if pb is not None:
                        pairs.append((pa, pb))
                pb = fit(c2, d, 0, W)                         # B = best path of map c2, A before it in map c1
                if pb is not None:
                    pa = fit(c1, d, 0, min(W, pb[0][0] + overlap))
                    if pa is not None:
                        pairs.append((pa, pb))
                for pa, pb in pairs:
                    gap = pb[0][0] - pa[-1][0]                # windows from the end of A to the start of B
                    ahead = (xs[pb[0][1]] - xs[pa[-1][1]]) * d
                    if not (pb[0][0] > pa[0][0] and pb[-1][0] > pa[-1][0] and -overlap <= gap <= max_gap
                            and -params.cont_back_cm <= ahead <= params.cont_ahead_cm):
                        continue
                    A, B = _piece(J, c1, pa, lcs[c1], xs, params, L), _piece(J, c2, pb, lcs[c2], xs, params, L)
                    if not (ok_piece(A) and ok_piece(B)):
                        continue
                    gain = (A["e_path"] - A["e_stat"]) + (B["e_path"] - B["e_stat"])
                    if best is None or gain > best["gain"]:
                        best = dict(pieces=[A, B], direction=d, gain=gain)
    if best is None:
        return None
    best.update(J=J, t=tc, x=xs, spikes=counts.sum(0))
    return best


def score_continuation(ev, cfg, seg_params, params, offsets=None):
    """Cross-map continuation metrics of one event (columns ``cont_*``; cont_found False when there is none).
    The joined path: net displacement from the start of A to the end of B (ends clipped), movement gain = sum of
    the pieces' gains, smoothness = summed path evidence / summed free-jumping evidence, supported movement."""
    out = dict(cont_found=False)
    f = fit_continuation(ev, cfg, seg_params, params, offsets)
    if f is None:
        return out
    A, B = f["pieces"]
    xs, tc, L = f["x"], f["t"], cfg.track_length_cm
    cx = np.clip(xs[[A["x"][0], B["x"][-1]]], params.end_cm, L - params.end_cm)
    moved, sup = A["moved"] + B["moved"], A["sup"] + B["sup"]
    free = A["e_free"] + B["e_free"]
    out.update(cont_found=True, cont_maps=f"{ev.contexts[A['map']]}>{ev.contexts[B['map']]}", cont_direction=f["direction"],
               cont_move_gain=f["gain"], cont_smooth=(A["e_path"] + B["e_path"]) / free if free > 0 else np.nan,
               cont_net_cm=float(abs(cx[1] - cx[0])), cont_sup_disp_cm=sup,
               cont_sup_disp_frac=sup / moved if moved > 0 else 0.0,
               cont_duration=float(tc[B["w"][-1]] - tc[A["w"][0]]),
               cont_start_cm=float(xs[A["x"][0]]), cont_switch_from_cm=float(xs[A["x"][-1]]),
               cont_switch_to_cm=float(xs[B["x"][0]]), cont_end_cm=float(xs[B["x"][-1]]),
               **_supported_span(np.r_[xs[A["x"]], xs[B["x"]]], np.r_[A["ok"], B["ok"]], "cont_sup_"),
               cont_gap_ms=1000.0 * float(tc[B["w"][0]] - tc[A["w"][-1]]),
               cont_t_start=float(ev.edges[0] + tc[A["w"][0]] - seg_params.window_s / 2),
               cont_t_end=float(ev.edges[0] + tc[B["w"][-1]] + seg_params.window_s / 2))
    return out


def cont_hard_ok(df, params):
    """Criteria of the joined continuation path (each piece already stands on its own)."""
    g = lambda c: df.get(c, pd.Series(np.nan, index=df.index))  # noqa: E731
    return (g("cont_found").fillna(False).astype(bool) & (g("cont_net_cm") >= params.min_net_cm)
            & (g("cont_smooth") >= params.min_smooth) & (g("cont_sup_disp_frac") >= params.min_support_frac)
            & (g("cont_sup_disp_cm") >= params.min_support_cm) & (g("cont_duration") >= params.min_duration_s))


def calibrate_continuation(null, params, n_groups=4):
    """``calibrate`` for the cross-map continuation (cont_move_gain with cont_hard_ok)."""
    df = null.assign(move_gain=null.get("cont_move_gain"))
    edges = spike_group_edges(df, n_groups, column="n_spikes")
    g = spike_group(df, edges, column="n_spikes").to_numpy()
    s = np.where(cont_hard_ok(df, params), df.move_gain.astype(float).fillna(-np.inf), -np.inf)
    rows = []
    for k in range(len(edges) - 1):
        sn = np.sort(s[g == k])[::-1]
        j = int(np.floor(params.target_fpr * len(sn)))
        thr = float(sn[j]) if j < len(sn) and np.isfinite(sn[j]) else -np.inf
        hit = s[g == k] > thr
        rows.append(dict(spike_group=k, lo=edges[k], hi=edges[k + 1], n_null=int((g == k).sum()),
                         gain_threshold=thr, fpr=float(hit.mean()) if len(hit) else np.nan))
    return pd.DataFrame(rows)


def classify_continuation(scores, table, params):
    edges = np.r_[table.lo.to_numpy(), table.hi.to_numpy()[-1]]
    g = spike_group(scores, edges, column="n_spikes")
    thr = g.map(table.set_index("spike_group").gain_threshold)
    gain = scores.get("cont_move_gain", pd.Series(np.nan, index=scores.index)).astype(float).fillna(-np.inf)
    return pd.Series(cont_hard_ok(scores, params) & (gain > thr), index=scores.index)


def _run_lengths(mask):
    """Lengths of the runs of True in a boolean array."""
    out, n = [], 0
    for v in mask:
        if v:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def score_events(events, cfg, seg_params, params, offsets=None, dataset=-1, continuation=True):
    out = pd.DataFrame([score_event(ev, cfg, seg_params, params, offsets)
                        | (score_continuation(ev, cfg, seg_params, params, offsets) if continuation else {})
                        for ev in events])
    out["dataset"] = dataset
    return out


SHUFFLES = ("time", "position", "spiketrain")


def shuffled_event(ev, kind, rng, block=4):
    """One within-event shuffle of an EventData decoded in 5 ms bins (as the line test's nulls, scoring.py):
    time - blocks of ``block`` bins (one 20 ms window) permuted, all tetrodes together; position - each tetrode's
    likelihood circularly shifted along the track by its own offset; spiketrain - each tetrode's bins circularly
    shifted in time by its own offset."""
    import dataclasses

    sll, cnt = ev.source_ll, ev.counts
    C, S, T, X = sll.shape
    if kind == "time":
        order = rng.permutation(int(np.ceil(T / block)))
        idx = np.concatenate([np.arange(b * block, min((b + 1) * block, T)) for b in order])
        sll, cnt = sll[:, :, idx], cnt[:, idx]
    elif kind == "position":
        off = rng.integers(X, size=S)
        sll = np.stack([np.roll(sll[:, s], off[s], axis=-1) for s in range(S)], axis=1)
    elif kind == "spiketrain":
        off = rng.integers(T, size=S)
        sll = np.stack([np.roll(sll[:, s], off[s], axis=1) for s in range(S)], axis=1)
        cnt = np.stack([np.roll(cnt[s], off[s]) for s in range(S)])
    else:
        raise ValueError(kind)
    return dataclasses.replace(ev, source_ll=sll, counts=cnt)


def shuffle_test(ev, cfg, seg_params, params, n=500, seed=0, observed=None):
    """The path fit of ``n`` shuffles of each kind (SHUFFLES) of one event.

    Returns {kind: dict(gain (n,), passes (n,) hard criteria, p_gain, p_path)}: ``p_gain`` = share of shuffles
    with a movement gain >= the event's; ``p_path`` = share that also pass the hard criteria (the detector's rule),
    both with the +1 correction."""
    observed = observed or score_event(ev, cfg, seg_params, params)
    g0 = observed.get("move_gain", np.nan)
    rng = np.random.default_rng(seed)
    block = int(round(seg_params.window_s / seg_params.step_s))
    out = {}
    for kind in SHUFFLES:
        df = pd.DataFrame([score_event(shuffled_event(ev, kind, rng, block), cfg, seg_params, params)
                           for _ in range(n)])
        gain = df.get("move_gain", pd.Series(np.nan, index=df.index)).fillna(-np.inf).to_numpy()
        passes = hard_ok(df, params).to_numpy()
        hit = gain >= g0 - 1e-12 if np.isfinite(g0) else np.ones(n, bool)
        out[kind] = dict(gain=gain, passes=passes, p_gain=float((1 + hit.sum()) / (n + 1)),
                         p_path=float((1 + (hit & passes).sum()) / (n + 1)))
    return out


def hard_ok(df, params):
    """Criteria other than the movement-gain threshold."""
    g = lambda c: df.get(c, pd.Series(np.nan, index=df.index))  # noqa: E731
    return ((g("net_cm") >= params.min_net_cm) & (g("smooth") >= params.min_smooth)
            & (g("sup_disp_frac") >= params.min_support_frac) & (g("sup_disp_cm") >= params.min_support_cm)
            & (g("duration") >= params.min_duration_s))


def calibrate(null, params, n_groups=4):
    """Per spike-count group of the randomized events, the movement-gain threshold above which at most
    ``params.target_fpr`` of them pass (with the hard criteria). DataFrame (spike_group, lo, hi, n_null,
    gain_threshold, fpr)."""
    edges = spike_group_edges(null, n_groups, column="n_spikes")
    g = spike_group(null, edges, column="n_spikes").to_numpy()
    s = np.where(hard_ok(null, params), null.move_gain.fillna(-np.inf), -np.inf)
    rows = []
    for k in range(len(edges) - 1):
        sn = np.sort(s[g == k])[::-1]
        j = int(np.floor(params.target_fpr * len(sn)))
        thr = float(sn[j]) if j < len(sn) and np.isfinite(sn[j]) else -np.inf
        hit = s[g == k] > thr
        rows.append(dict(spike_group=k, lo=edges[k], hi=edges[k + 1], n_null=int((g == k).sum()),
                         gain_threshold=thr, fpr=float(hit.mean()) if len(hit) else np.nan))
    return pd.DataFrame(rows)


def classify(scores, table, params):
    """``is_replay`` of each row under the calibrated thresholds."""
    edges = np.r_[table.lo.to_numpy(), table.hi.to_numpy()[-1]]
    g = spike_group(scores, edges, column="n_spikes")
    thr = g.map(table.set_index("spike_group").gain_threshold)
    return pd.Series(hard_ok(scores, params) & (scores.move_gain.fillna(-np.inf) > thr), index=scores.index)
