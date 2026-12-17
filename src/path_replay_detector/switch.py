"""Switching path: a one-way path that may change direction map and/or travel direction up to ``max_switches`` times.

The path detector (``path``) fits one monotone path in one map. A replay can also run on in the other direction
map (map switch) or turn back (reversal), or both. The switching path is the best path through the event's windows
made of up to ``max_switches`` + 1 pieces, where

* each piece is a path of the path detector (one map, one travel direction, 0..``max_step_cm`` per 5 ms step,
  at most ``max_pause_windows`` steps in a row without moving);
* the next piece is in another (map, travel direction): another map, the opposite direction, or both;
* it starts within ``jump_cm`` of where the previous piece stopped, either in the next window or after a gap of
  up to ``gap_s`` (the windows of the gap add no evidence; e.g. a silence between two ripples).

One dynamic program over the states (pieces so far, map, direction, position, pauses in a row) gives, for every
number of switches k = 0 .. ``max_switches``, the best path with exactly k switches. The k = 0 path is the path
detector's path. For each k the pieces are measured as in ``path._piece``, and the candidate is kept when every
piece is a sequence on its own (the path detector's hard criteria: net >= 30 cm, supported movement >= 20 cm and
>= 50%, smoothness >= 0.8; and a positive movement gain), so a snake of short pieces cannot pass, and the whole
path passes the hard criteria, with

* net displacement = sum of the pieces' net displacements (a path out and back covers the track twice);
* smoothness = summed path evidence / summed free-jumping evidence over the pieces;
* supported movement (cm and share) summed over the pieces; duration from the first to the last window.

Score of candidate k: ``gain_k`` = sum over pieces of (path evidence - evidence of the best single position over
the piece's windows), the path detector's movement gain applied piece by piece (k = 0: the path's move_gain).
``scores`` stores every candidate (columns ``swK_*``), so the cost of a switch is chosen afterwards without
fitting again: the event's switching score is

    switch_gain = max over passing candidates of (gain_k - switch_cost * k)

and it is calibrated on the randomized datasets like the path (one threshold per spike-count group at
``target_fpr``). So the share of randomized events detected stays at ``target_fpr`` however many switches are
allowed: the flexibility is paid for by a higher threshold, not by more false detections. Loose pieces let
randomized events form snakes that raise the threshold; strict pieces keep it near the plain path's.
``switch_cost`` (default 0) can penalize switches; with an infinite cost the switching path is the path detector
(same detections).

Failing end pieces: when a piece of the best k-switch path fails, consecutive passing pieces of it (dropping
pieces at its start or end) are candidates with fewer switches (``end_trimmed``). A k-switch path with a lower
evidence whose pieces would all pass is otherwise not searched for.
"""

VERSION = "switch-0.3 (2026-12-16)"   # 0.3: failing pieces at the start or end of a candidate are dropped
                                     #      (end_trimmed); per-piece criteria now apply at scoring.
                                     # 0.2: every piece must pass the path detector's hard criteria on its
                                     #      own and beat standing still; no switch cost (0.1: pieces >= 20 cm,
                                     #      cost 8)

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from . import path as rpath
from .calibration import spike_group, spike_group_edges
from .events import position_edges, stepped


@dataclass(frozen=True)
class SwitchParams:
    max_switches: int = 2              # pieces = max_switches + 1
    switch_cost: float = 0.0           # evidence a switch must add (log units); with strict pieces the cost
    #                                    changed nothing (simulations and two sessions, 2026-12-16), so none
    jump_cm: float = 30.0              # next piece starts within this distance of where the previous stopped
    gap_s: float = 0.1                 # ... in the next window or after a gap of up to this long
    # every piece on its own is a sequence by the path detector's hard criteria (PathParams defaults) and moves
    # better than it stands still: no snake of short pieces (with 20 cm / 15 cm pieces, 6-8 of ~80 randomized
    # detections per session were such snakes; with these, 0-3)
    piece_net_cm: float = 30.0         # net displacement (cm, reward ends clipped)
    piece_support_cm: float = 20.0     # supported movement (cm)
    piece_support_frac: float = 0.5    # share of its movement supported
    piece_smooth: float = 0.8          # smoothness
    piece_min_gain: float = 0.0        # movement gain (path vs standing still over the piece's windows)

    @classmethod
    def loose(cls, **kw):
        """switch-0.1 pieces: >= 20 cm net and >= 15 cm supported only, cost 8 per switch (for comparison)."""
        return cls(**{**dict(switch_cost=8.0, piece_net_cm=20.0, piece_support_cm=15.0, piece_support_frac=0.0,
                             piece_smooth=0.0, piece_min_gain=-np.inf), **kw})

    def to_dict(self):
        return asdict(self)


def best_switching_paths(lcs, step, max_pause, max_switches, jump, gap):
    """Best path with exactly k switches, k = 0..``max_switches``, through the evidence ``lcs`` (C maps, W windows,
    X positions). Within a piece: as ``path.best_path`` (0..``step`` bins per window along the piece's direction,
    at most ``max_pause`` zero steps in a row). A switch goes to another (map, direction), to a position within
    ``jump`` bins of the last one, in the next window or after up to ``gap`` windows without evidence.

    Returns a list (index k) of (score, [(window, piece, map, direction (+1/-1), position bin), ...]) or None
    when no path with k switches exists."""
    C, W, X = lcs.shape
    K, D, P1 = max_switches + 1, 2, max_pause + 1
    Kg, Gw = K - 1, max(int(gap), 0)
    neg = -1e18
    nV, nG = K * C * D * X * P1, Kg * C * D * X * Gw
    idxV = np.arange(nV).reshape(K, C, D, X, P1)
    idxG = nV + np.arange(nG).reshape(Kg, C, D, X, Gw)
    V = np.full((K, C, D, X, P1), neg)
    G = np.full((Kg, C, D, X, Gw), neg)
    back = np.empty((W, nV + nG), np.int32)
    best = [(neg, None)] * K
    CD = C * D
    others = [[u for u in range(CD) if u != t] for t in range(CD)]
    for w in range(W):
        lw = lcs[:, w, :]                                                  # (C, X)
        pk = V.argmax(-1)
        pb = np.take_along_axis(V, pk[..., None], -1)[..., 0]              # (K, C, D, X) best over pauses
        ps = np.take_along_axis(idxV, pk[..., None], -1)[..., 0]
        cand = np.full((K, C, D, X), neg)
        src = np.full((K, C, D, X), -1, np.int64)
        cand[0] = 0.0                                                      # the path starts here (piece 0 only)
        for s in range(1, step + 1):                                       # move s bins along the direction
            sh, ss = np.full_like(cand, neg), np.full_like(src, -1)
            sh[:, :, 0, s:], ss[:, :, 0, s:] = pb[:, :, 0, :-s], ps[:, :, 0, :-s]       # direction +1
            sh[:, :, 1, :-s], ss[:, :, 1, :-s] = pb[:, :, 1, s:], ps[:, :, 1, s:]       # direction -1
            better = sh > cand
            cand, src = np.where(better, sh, cand), np.where(better, ss, src)
        if K > 1:
            gk = G.argmax(-1) if Gw else np.zeros((Kg, C, D, X), int)
            gb = np.take_along_axis(G, gk[..., None], -1)[..., 0] if Gw else np.full((Kg, C, D, X), neg)
            gs = np.take_along_axis(idxG, gk[..., None], -1)[..., 0] if Gw else np.full((Kg, C, D, X), -1)
            useg = gb > pb[:-1]
            E, Es = np.where(useg, gb, pb[:-1]), np.where(useg, gs, ps[:-1])  # piece k ended at x (window w-1)
            M, Ms = np.full_like(E, neg), np.full_like(Es, -1)
            for j in range(-jump, jump + 1):                               # new piece at x' from x' + j
                sh, ss = np.full_like(E, neg), np.full_like(Es, -1)
                if j >= 0:
                    sh[..., :X - j], ss[..., :X - j] = E[..., j:], Es[..., j:]
                else:
                    sh[..., -j:], ss[..., -j:] = E[..., :j], Es[..., :j]
                better = sh > M
                M, Ms = np.where(better, sh, M), np.where(better, ss, Ms)
            Mf, Msf = M.reshape(Kg, CD, X), Ms.reshape(Kg, CD, X)
            for t in range(CD):                                            # into (map, direction) t from another
                o = others[t]
                a = Mf[:, o].argmax(1)
                v = np.take_along_axis(Mf[:, o], a[:, None], 1)[:, 0]
                vs = np.take_along_axis(Msf[:, o], a[:, None], 1)[:, 0]
                c, d = divmod(t, D)
                better = v > cand[1:, c, d]
                cand[1:, c, d] = np.where(better, v, cand[1:, c, d])
                src[1:, c, d] = np.where(better, vs, src[1:, c, d])
        newV = np.empty_like(V)
        bV = np.empty(V.shape, np.int64)
        newV[..., 0] = lw[None, :, None, :] + cand
        bV[..., 0] = src
        newV[..., 1:] = lw[None, :, None, :, None] + V[..., :-1]            # pause: stay at x
        bV[..., 1:] = idxV[..., :-1]
        if Gw and K > 1:
            newG = np.empty_like(G)
            bG = np.empty(G.shape, np.int64)
            newG[..., 0], bG[..., 0] = pb[:-1], ps[:-1]                      # gap after piece k (no evidence)
            newG[..., 1:], bG[..., 1:] = G[..., :-1], idxG[..., :-1]
            G = newG
            back[w, nV:] = bG.ravel()
        back[w, :nV] = bV.ravel()
        V = newV
        for k in range(K):
            i = int(np.argmax(V[k]))
            v = V[k].ravel()[i]
            if v > best[k][0] and v > neg / 2:
                best[k] = (float(v), (w, int(idxV[k].ravel()[i])))
    out = []
    for k in range(K):
        sc, at = best[k]
        if at is None:
            out.append(None)
            continue
        w, i = at
        path = []
        while True:
            if i < nV:
                kk, c, d, x, _ = np.unravel_index(i, V.shape)
                path.append((w, int(kk), int(c), 1 if d == 0 else -1, int(x)))
            prev = int(back[w, i])
            if prev < 0 or w == 0:
                break
            w, i = w - 1, prev
        out.append((sc, path[::-1]))
    return out


def fit_switching(ev, cfg, seg_params, params, sparams, offsets=None):
    """Candidates k = 0..max_switches of one event: list of dict(k, pieces [path._piece + direction], score) or
    None, plus the decoding (J, t, x, spikes); None when the event is too short."""
    xs = (lambda e: (e[:-1] + e[1:]) / 2)(position_edges(cfg))
    X, L = len(xs), cfg.track_length_cm
    k = int(round(seg_params.window_s / seg_params.step_s))
    if ev.source_ll.shape[2] < k + 2:
        return None
    Lg, counts, tc = stepped(ev, seg_params, offsets)
    J = np.exp(Lg - logsumexp(Lg, axis=(0, 2), keepdims=True))
    C = J.shape[0]
    bin_cm = cfg.track_length_cm / X
    step = max(1, int(round(params.max_step_cm / bin_cm)))
    lcs = np.stack([np.log(J[c] + params.eps / (C * X)) - np.log(1.0 / (C * X)) for c in range(C)])
    res = best_switching_paths(lcs, step, params.max_pause_windows, sparams.max_switches,
                               int(round(sparams.jump_cm / bin_cm)), int(round(sparams.gap_s / seg_params.step_s)))
    cands = []
    for kk, r in enumerate(res):
        if r is None:
            cands.append(None)
            continue
        sc, path = r
        pieces = []
        for p in range(kk + 1):
            pts = [(w, x) for w, q, c, d, x in path if q == p]
            if len(pts) < 2:
                pieces = None
                break
            c = next(c for w, q, c, d, x in path if q == p)
            d = next(d for w, q, c, d, x in path if q == p)
            pieces.append({**rpath._piece(J, c, pts, lcs[c], xs, params, L), "direction": d})
        cands.append(None if pieces is None else dict(k=kk, pieces=pieces, score=sc))
    return dict(candidates=cands, J=J, t=tc, x=xs, spikes=counts.sum(0))


RUN_SIGN = {"outbound": 1, "inbound": -1}


def _fr(ev, p):
    """'F' (forward: the piece runs the way the animal ran in its map), 'R' (reverse) or '?' (map without a
    running direction)."""
    r = RUN_SIGN.get(ev.contexts[p["map"]])
    return "?" if r is None else ("F" if r * p["direction"] > 0 else "R")


def piece_ok(p, sparams):
    """One piece passes the per-piece criteria of ``sparams``."""
    return (p["net"] >= sparams.piece_net_cm and p["sup"] >= sparams.piece_support_cm
            and (p["sup"] / p["moved"] if p["moved"] > 0 else 0.0) >= sparams.piece_support_frac
            and (p["e_path"] / p["e_free"] if p["e_free"] > 0 else -np.inf) >= sparams.piece_smooth
            and (p["e_path"] - p["e_stat"]) > sparams.piece_min_gain)


def end_trimmed(candidates, sparams):
    """Pieces of the candidate with k switches, k = 0..max_switches (list; None where there is none).

    k = 0: the path detector's path. k >= 1: the dynamic program's best path with k switches, or, if one of its
    pieces fails the per-piece criteria, the best (by summed piece gain) run of consecutive pieces with k switches
    whose pieces all pass, taken from a candidate with more switches by dropping failing pieces at its start or end.
    E.g. a first piece that glues a stationary blob to a sweep across a silent gap fails; the sweep and the piece
    after it then form the 1-switch candidate. Done the same way for real and randomized events."""
    K = len(candidates)
    out = [None] * K
    if candidates[0] is not None:
        out[0] = candidates[0]["pieces"]
    best = {}
    for c in candidates[1:]:
        if c is None:
            continue
        P = c["pieces"]
        ok = [piece_ok(p, sparams) for p in P]
        for a in range(len(P)):
            for b in range(a + 2, len(P) + 1):                       # >= 2 pieces: k = b - a - 1 >= 1
                if not all(ok[a:b]):
                    continue
                g = sum(p["e_path"] - p["e_stat"] for p in P[a:b])
                k = b - a - 1
                if k not in best or g > best[k][0]:
                    best[k] = (g, P[a:b])
    for k in range(1, K):
        if k in best:
            out[k] = best[k][1]
        elif candidates[k] is not None:
            out[k] = candidates[k]["pieces"]                          # failing: kept so its metrics are seen
    return out


def score_switching(ev, cfg, seg_params, params, sparams, offsets=None):
    """Per-candidate metrics of one event (columns ``sw{k}_*``, k = 0..max_switches):

    sw{k}_found, _gain (sum of the pieces' movement gains), _piece_net_cm / _piece_sup_cm / _piece_sup_frac /
    _piece_smooth / _piece_gain (the weakest piece's value of each; checked against SwitchParams), _net_cm
    (sum of the pieces' net displacements), _smooth, _sup_disp_cm, _sup_disp_frac, _duration, _t_start, _t_end,
    _route (e.g. 'outbound+1 F 20>110 | inbound-1 F 115>40': map, travel direction along the track, forward /
    reverse, start>end cm of each piece), _replay (forward / reverse of each piece, e.g. 'F>R'), _n_forward,
    _n_reverse, _piece_map_share (the smallest share of the posterior in its own map over a piece's windows: how
    clearly the decoding tells the map, so how much a piece's forward / reverse label can be trusted), _maps (number
    of map changes), _reversals (number of changes of travel direction along the track), _gap_ms (time without
    evidence at switches).

    Forward / reverse is relative to the piece's map: a map switch that keeps going the same way along the track
    changes the label (e.g. reverse in the inbound map, then forward in the outbound map), a turn back within one
    map changes it too.
    """
    out = {}
    f = fit_switching(ev, cfg, seg_params, params, sparams, offsets)
    K = sparams.max_switches + 1
    for kk in range(K):
        out[f"sw{kk}_found"] = False
    if f is None:
        return out
    xs, tc = f["x"], f["t"]
    for kk, P in enumerate(end_trimmed(f["candidates"], sparams)):
        if P is None:
            continue
        gain = sum(p["e_path"] - p["e_stat"] for p in P)
        free, epath = sum(p["e_free"] for p in P), sum(p["e_path"] for p in P)
        moved, sup = sum(p["moved"] for p in P), sum(p["sup"] for p in P)
        w0, w1 = P[0]["w"][0], P[-1]["w"][-1]
        gaps = sum(max(0.0, float(tc[b["w"][0]] - tc[a["w"][-1]]) - seg_params.step_s) for a, b in zip(P[:-1], P[1:]))
        out.update({
            f"sw{kk}_found": True,
            f"sw{kk}_gain": float(gain),
            f"sw{kk}_piece_net_cm": float(min(p["net"] for p in P)),
            f"sw{kk}_piece_sup_cm": float(min(p["sup"] for p in P)),
            f"sw{kk}_piece_sup_frac": float(min(p["sup"] / p["moved"] if p["moved"] > 0 else 0.0 for p in P)),
            f"sw{kk}_piece_smooth": float(min(p["e_path"] / p["e_free"] if p["e_free"] > 0 else -np.inf for p in P)),
            f"sw{kk}_piece_gain": float(min(p["e_path"] - p["e_stat"] for p in P)),
            f"sw{kk}_net_cm": float(sum(p["net"] for p in P)),
            f"sw{kk}_smooth": epath / free if free > 0 else np.nan,
            f"sw{kk}_sup_disp_cm": float(sup),
            f"sw{kk}_sup_disp_frac": sup / moved if moved > 0 else 0.0,
            f"sw{kk}_duration": float(tc[w1] - tc[w0]),
            f"sw{kk}_t_start": float(ev.edges[0] + tc[w0] - seg_params.window_s / 2),
            f"sw{kk}_t_end": float(ev.edges[0] + tc[w1] + seg_params.window_s / 2),
            f"sw{kk}_route": " | ".join(f"{ev.contexts[p['map']]}{p['direction']:+d} {_fr(ev, p)} "
                                        f"{xs[p['x'][0]]:.0f}>{xs[p['x'][-1]]:.0f}" for p in P),
            f"sw{kk}_replay": ">".join(_fr(ev, p) for p in P),
            f"sw{kk}_n_forward": int(sum(_fr(ev, p) == "F" for p in P)),
            f"sw{kk}_n_reverse": int(sum(_fr(ev, p) == "R" for p in P)),
            f"sw{kk}_piece_map_share": float(min(f["J"][p["map"]][p["w"]].sum() / f["J"][:, p["w"]].sum() for p in P)),
            f"sw{kk}_maps": int(sum(a["map"] != b["map"] for a, b in zip(P[:-1], P[1:]))),
            f"sw{kk}_reversals": int(sum(a["direction"] != b["direction"] for a, b in zip(P[:-1], P[1:]))),
            f"sw{kk}_gap_ms": 1000.0 * gaps,
        })
    return out


def candidate_ok(df, k, params, sparams=None):
    """Candidate k found, its pieces each moving on their own, and the whole path passing the path detector's hard
    criteria (net, smoothness, supported movement, duration)."""
    g = lambda c: df.get(f"sw{k}_{c}", pd.Series(np.nan, index=df.index))  # noqa: E731
    pieces = pd.Series(True, index=df.index)
    if k > 0 and sparams is not None:                       # the weakest piece passes the per-piece criteria
        pieces = ((g("piece_net_cm") >= sparams.piece_net_cm) & (g("piece_sup_cm") >= sparams.piece_support_cm)
                  & (g("piece_sup_frac") >= sparams.piece_support_frac) & (g("piece_smooth") >= sparams.piece_smooth)
                  & (g("piece_gain") > sparams.piece_min_gain))
    return (g("found").astype(object).eq(True) & pieces
            & (g("net_cm") >= params.min_net_cm) & (g("smooth") >= params.min_smooth)
            & (g("sup_disp_frac") >= params.min_support_frac) & (g("sup_disp_cm") >= params.min_support_cm)
            & (g("duration") >= params.min_duration_s))


def switch_gain(df, params, sparams):
    """(score, chosen k) per row: max over passing candidates of gain_k - switch_cost * k (-inf, -1 if none)."""
    K = sparams.max_switches + 1
    s = np.full((len(df), K), -np.inf)
    for k in range(K):
        if f"sw{k}_gain" not in df:
            continue
        cost = 0.0 if k == 0 else (np.inf if not np.isfinite(sparams.switch_cost) else sparams.switch_cost * k)
        val = df[f"sw{k}_gain"].astype(float).to_numpy() - cost
        s[:, k] = np.where(candidate_ok(df, k, params, sparams).to_numpy() & np.isfinite(val), val, -np.inf)
    best = s.max(1)
    return pd.Series(best, index=df.index), pd.Series(np.where(np.isfinite(best), s.argmax(1), -1), index=df.index)


def calibrate_switching(null, params, sparams, n_groups=4):
    """Per spike-count group of the randomized events, the switch_gain threshold that at most ``target_fpr`` of
    them pass (as ``path.calibrate``)."""
    s_all, _ = switch_gain(null, params, sparams)
    edges = spike_group_edges(null, n_groups, column="n_spikes")
    g = spike_group(null, edges, column="n_spikes").to_numpy()
    s = s_all.to_numpy()
    rows = []
    for k in range(len(edges) - 1):
        sn = np.sort(s[g == k])[::-1]
        j = int(np.floor(params.target_fpr * len(sn)))
        thr = float(sn[j]) if j < len(sn) and np.isfinite(sn[j]) else -np.inf
        hit = s[g == k] > thr
        rows.append(dict(spike_group=k, lo=edges[k], hi=edges[k + 1], n_null=int((g == k).sum()),
                         gain_threshold=thr, fpr=float(hit.mean()) if len(hit) else np.nan))
    return pd.DataFrame(rows)


def classify_switching(scores, table, params, sparams):
    """(detected, chosen k: 0 = plain path, 1-2 = switches; -1 when no candidate passes) per row."""
    edges = np.r_[table.lo.to_numpy(), table.hi.to_numpy()[-1]]
    g = spike_group(scores, edges, column="n_spikes")
    thr = g.map(table.set_index("spike_group").gain_threshold).astype(float)
    s, k = switch_gain(scores, params, sparams)
    return pd.Series(s > thr, index=scores.index), k


def score_events(events, cfg, seg_params, params, sparams, offsets=None, dataset=-1):
    """Path, continuation and switching-path metrics of every event (one row per event)."""
    out = pd.DataFrame([rpath.score_event(ev, cfg, seg_params, params, offsets)
                        | rpath.score_continuation(ev, cfg, seg_params, params, offsets)
                        | score_switching(ev, cfg, seg_params, params, sparams, offsets) for ev in events])
    out["dataset"] = dataset
    return out
