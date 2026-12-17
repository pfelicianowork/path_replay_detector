"""Stage 2: describing detected events, with a chance level for each switch.

Stage 1 (``detect``) decides which events are replays, with a known randomized rate; stage 2 never changes that.
Stage 2 takes the detected events and describes their content: the full route of the switching path (pieces, map
changes, turns back, forward / reverse) and, for an event whose route has a switch, how likely a switch of that
strength is next to a real sequence by chance.

Per-event chance level of a switch (``switch_test``):

1. the event's route: the best switching candidate with >= 1 switch whose pieces all pass (``switch.end_trimmed``);
   its main piece = the piece with the largest movement gain; the statistic
   ``extra_gain`` = route gain - gain of the best plain path (k = 0): what the switch adds;
2. ``n`` surrogate events; the 5 ms bins under the main piece (its windows' full 20 ms span) are kept as they are,
   the other bins are replaced (``kind``):
   * transplant (recommended): by contiguous stretches of activity from candidate events that were not detected
     (``Donors``), at a matched activity level: ordinary activity of the same recording without a sequence, with
     its own coherence and timing, placed next to this sequence;
   * sources: each source's likelihood transformed as in the randomized datasets (place information scrambled,
     spike counts and timing unchanged);
   * blocks: the same bins in 10-40 ms blocks put back in random order, all sources together.
   Simulations (2026-12-16; sequences among 150 ms of random-position activity, 211 events without a switch):
   false switches at p < 0.05 were 19.7% with sources (it destroys the coherent but unordered activity around a
   sequence, which can line up by chance), 4.7-8.3% with blocks at a large loss of power (19-54% of true
   switches), and 5.7% with transplant when the donors' activity is like the activity around the sequences (7.6%
   when half of the donors were of another kind), finding 69-73% of true switches. The transplant test assumes
   the activity around detected sequences is like that of undetected candidates: check it on each dataset;
3. each surrogate goes through the same fit; its ``extra_gain`` (0 when no switch route passes or the plain path
   is better);
4. per kind, p = (1 + surrogates with extra_gain >= the event's) / (n + 1); ``p_switch`` = the larger.

So ``p_switch`` asks: given this real sequence, would the activity around it, with its place information
scrambled, give a switch as strong as this one? A surrogate switch route need not use the kept piece (it may lie
wholly in the scrambled part), which makes the test conservative.

"""

import dataclasses

import numpy as np
import pandas as pd

from . import path as rpath
from . import switch as rswitch
from .events import WindowParams, end_preserving_offsets, roll_sources


def _route(ev, track, window, params, sparams):
    """(plain-path gain, best passing switch route (list of pieces) or None, its gain)."""
    f = rswitch.fit_switching(ev, track, window, params, sparams)
    if f is None:
        return None, None, np.nan, None
    trimmed = rswitch.end_trimmed(f["candidates"], sparams)
    g0 = np.nan
    if trimmed[0] is not None:
        p0 = trimmed[0][0]
        g0 = p0["e_path"] - p0["e_stat"] if _plain_ok(p0, params) else np.nan
    best, bg = None, -np.inf
    for P in trimmed[1:]:
        if P is None or not all(rswitch.piece_ok(p, sparams) for p in P) or not _whole_ok(P, f["t"], params):
            continue
        g = sum(p["e_path"] - p["e_stat"] for p in P) - sparams.switch_cost * (len(P) - 1)
        if g > bg:
            best, bg = P, g
    return g0, best, bg, f


def _plain_ok(p, params):
    return (p["net"] >= params.min_net_cm and p["sup"] >= params.min_support_cm
            and (p["sup"] / p["moved"] if p["moved"] > 0 else 0) >= params.min_support_frac
            and (p["e_path"] / p["e_free"] if p["e_free"] > 0 else -np.inf) >= params.min_smooth)


def _whole_ok(P, tc, params):
    moved, sup = sum(p["moved"] for p in P), sum(p["sup"] for p in P)
    free, ep = sum(p["e_free"] for p in P), sum(p["e_path"] for p in P)
    return (sum(p["net"] for p in P) >= params.min_net_cm and (ep / free if free > 0 else -np.inf) >= params.min_smooth
            and (sup / moved if moved > 0 else 0) >= params.min_support_frac and sup >= params.min_support_cm
            and float(tc[P[-1]["w"][-1]] - tc[P[0]["w"][0]]) >= params.min_duration_s)


def _extra(g0, gr):
    if not np.isfinite(gr):
        return 0.0
    return float(max(0.0, gr - (g0 if np.isfinite(g0) else 0.0)))


def _describe(ev, P, f):
    xs = f["x"]
    fr = [rswitch._fr(ev, p) for p in P]
    return dict(route=" | ".join(f"{ev.contexts[p['map']]}{p['direction']:+d} {r} {xs[p['x'][0]]:.0f}>{xs[p['x'][-1]]:.0f}"
                                 for p, r in zip(P, fr)),
                pattern=">".join(fr), switches=len(P) - 1,
                map_changes=int(sum(a["map"] != b["map"] for a, b in zip(P[:-1], P[1:]))),
                turns=int(sum(a["direction"] != b["direction"] for a, b in zip(P[:-1], P[1:]))),
                piece_map_share=float(min(f["J"][p["map"]][p["w"]].sum() / f["J"][:, p["w"]].sum() for p in P)),
                piece_net_cm=";".join(f"{p['net']:.0f}" for p in P),
                piece_gain=";".join(f"{p['e_path'] - p['e_stat']:.1f}" for p in P),
                piece_ms=";".join(f"{1000 * f['t'][p['w'][0]]:.0f}-{1000 * f['t'][p['w'][-1]]:.0f}" for p in P))


def _block_shuffle(sll, counts, keep, block, rng):
    """The bins outside ``keep`` cut into blocks of ``block`` bins (all sources together) and put back in random
    order: coherent content (which position all sources point to) is kept, its order in time is lost."""
    free = np.flatnonzero(~keep)
    phase = int(rng.integers(block))                         # where the first block ends (random alignment)
    cuts = list(range(phase if phase else block, len(free), block))
    blocks = [b for b in np.split(free, cuts) if len(b)]
    order = rng.permutation(len(blocks))
    src = np.concatenate([blocks[j] for j in order]) if blocks else free
    s, c = sll.copy(), counts.copy()
    s[:, :, free], c[:, free] = sll[:, :, src], counts[:, src]
    return s, c


class Donors:
    """Activity without a detected sequence, to put around a sequence in the ``transplant`` surrogates: candidate
    events that were not detected (same sources and maps as the events tested). ``events``: a list of EventData or
    a lazy container (decoder.PoissonEvents, or the lab's) indexed by ``idx``; only the chosen events are kept,
    and a lazy container stays lazy (its likelihoods are built when a donor is used). ``rate`` = spikes per 5 ms
    bin of each donor, to match the activity level."""

    def __init__(self, events, idx=None, max_events=None, seed=0):
        import copy

        n_all = len(events)
        idx = list(range(n_all)) if idx is None else [int(i) for i in idx]
        if max_events is not None and len(idx) > max_events:
            idx = sorted(np.random.default_rng(seed).choice(idx, max_events, replace=False).tolist())
        if isinstance(events, list):
            self.events = [events[i] for i in idx]
        else:                                                # lazy container: keep the chosen events' lists only
            sub = copy.copy(events)
            for k, v in vars(events).items():
                if isinstance(v, list) and len(v) == n_all:
                    setattr(sub, k, [v[i] for i in idx])
            self.events = sub
        first = self.events[0]
        self.names = tuple(first.source_names)
        cnt = getattr(self.events, "counts", None)
        cnt = cnt if isinstance(cnt, list) and len(cnt) == len(idx) else [e.counts for e in self.events]
        self.rate = np.array([c.sum() / max(c.shape[1], 1) for c in cnt])
        self.ids = [getattr(e, "candidate_id", None) for e in ([] if not isinstance(self.events, list) else self.events)]

    def __len__(self):
        return len(self.rate)

    def matched(self, rate, k=40):
        """Indices of the ``k`` donors whose activity level is closest to ``rate`` (spikes per bin)."""
        d = np.abs(np.log((self.rate + 0.05) / (rate + 0.05)))
        return np.argsort(d, kind="stable")[:min(k, len(d))]

    def fill(self, n_bins, pool, rng):
        """(likelihoods (C, S, n_bins, X), counts (S, n_bins)) from contiguous stretches of donors in ``pool``."""
        parts_l, parts_c, need = [], [], n_bins
        while need > 0:
            e = self.events[int(rng.choice(pool))]
            T = e.source_ll.shape[2]
            take = min(need, T)
            a = int(rng.integers(T - take + 1))
            parts_l.append(np.asarray(e.source_ll[:, :, a:a + take], np.float64))
            parts_c.append(np.asarray(e.counts[:, a:a + take]))
            need -= take
        return np.concatenate(parts_l, axis=2), np.concatenate(parts_c, axis=1)


def _transplant(sll, counts, keep, donors, pool, rng):
    """The bins outside ``keep`` replaced by donor activity (before and after the kept span separately)."""
    s, c = sll.copy(), counts.copy()
    idx = np.flatnonzero(keep)
    for lo, hi in ((0, idx[0]), (idx[-1] + 1, sll.shape[2])):
        if hi > lo:
            dl, dc = donors.fill(hi - lo, pool, rng)
            s[:, :, lo:hi], c[:, lo:hi] = dl, dc
    return s, c


def switch_test(ev, track, params=None, sparams=None, window=None, n=200, seed=0, end_cm=30.0, offsets=None,
                kind="both", block_bins=(4, 8), donors=None, n_matched=40, always=False):
    """Per-event chance level of the event's switch (module docstring). ``kind``: 'sources' (each source's place
    information scrambled outside the main piece), 'blocks' (20 ms blocks outside the main piece shuffled in time,
    all sources together) or 'both' (p_switch = the larger of the two p: the switch must beat both). ``offsets``:
    test the event as it is in a randomized dataset (to check the test on randomized events). Returns a dict:
    has_switch, extra_gain, p_switch (and p_sources / p_blocks), n_surrogates, the route description."""
    params, sparams, window = params or rpath.PathParams(), sparams or rswitch.SwitchParams(), window or WindowParams()
    if offsets is not None:
        ev = dataclasses.replace(ev, source_ll=roll_sources(ev.source_ll.astype(np.float64), ev.source_names,
                                                            offsets).astype(np.float32))
    out = dict(candidate_id=ev.candidate_id, has_switch=False, extra_gain=0.0, p_switch=np.nan, n_surrogates=0)
    g0, P, gr, f = _route(ev, track, window, params, sparams)
    e = _extra(g0, gr)
    has = P is not None and e > 0
    if has:
        gains = [p["e_path"] - p["e_stat"] for p in P]
        main = int(np.argmax(gains))
        mp = P[main]
    else:                                     # no switch: with always, the chance of one next to the plain path
        if not always or f is None or f["candidates"][0] is None:
            return out
        main, mp = 0, f["candidates"][0]["pieces"][0]
    k = int(round(window.window_s / window.step_s))
    b0, b1 = int(mp["w"][0]), int(mp["w"][-1]) + k                         # bins under the main piece
    keep = np.zeros(ev.source_ll.shape[2], bool)
    keep[b0:b1] = True
    rng = np.random.default_rng(seed)
    end_bins = int(round(end_cm / track.position_bin_cm))
    sll = ev.source_ll.astype(np.float64)
    res = {}
    sizes = (block_bins,) if np.isscalar(block_bins) else tuple(block_bins)
    if kind == "transplant":
        if donors is None:
            raise ValueError("kind='transplant' needs donors (stage2.Donors of undetected candidates)")
        if tuple(donors.names) != tuple(ev.source_names):
            raise ValueError("donors must have the same sources as the event")
        free = ~keep
        pool = donors.matched(ev.counts[:, free].sum() / max(free.sum(), 1), n_matched)
        kinds = ["transplant"]
    else:
        kinds = (["sources"] if kind in ("both", "sources") else []) + \
                ([f"blocks{b}" for b in sizes] if kind in ("both", "blocks") else [])
    for kd in kinds:
        stats = np.empty(n)
        for i in range(n):
            if kd == "sources":
                off = end_preserving_offsets(ev.source_names, sll.shape[-1], rng, end_bins)
                s = roll_sources(sll, ev.source_names, off)
                s[:, :, keep] = sll[:, :, keep]
                c = ev.counts
            elif kd == "transplant":
                s, c = _transplant(sll, ev.counts, keep, donors, pool, rng)
            else:
                s, c = _block_shuffle(sll, ev.counts, keep, int(kd[6:]), rng)
            sur = dataclasses.replace(ev, source_ll=s.astype(np.float32), counts=c)
            sg0, _, sgr, _ = _route(sur, track, window, params, sparams)
            stats[i] = _extra(sg0, sgr)
        hits = int((stats >= e - 1e-9).sum()) if has else 0
        res[kd] = (1 + hits) / (n + 1) if has else np.nan
        out[f"p_{kd}"] = res[kd]
        out[f"surrogate_share_any_{kd}"] = float((stats > 0).mean())
    out["chance_switch"] = max(out[f"surrogate_share_any_{kd}"] for kd in kinds)   # P(any switch) by chance
    out["n_surrogates"] = n
    if has:
        out.update(has_switch=True, extra_gain=e, p_switch=max(res.values()), main_piece=main, **_describe(ev, P, f))
    return out


def describe_detected(events, detection, track, params=None, sparams=None, window=None, n=200, seed=0,
                      labels=("any_sequence",), n_jobs=1, end_cm=30.0, kind="transplant", block_bins=(4, 8),
                      donors=None):
    """``switch_test`` of every event detected by any of ``labels`` in ``detection.events`` (one row per event;
    events without a switch route have has_switch False). ``events``: the list given to ``detect``."""
    det = detection.events
    sel = np.zeros(len(det), bool)
    for lab in labels:
        sel |= det[lab].astype(bool).to_numpy()
    ids = set(det.loc[sel, "candidate_id"])
    todo = [(i, e) for i, e in enumerate(events) if e.candidate_id in ids]
    args = [(e, track, params, sparams, window, n, seed + i, end_cm, None, kind, block_bins, donors) for i, e in todo]
    if n_jobs == 1:
        rows = [switch_test(*a) for a in args]
    else:
        from joblib import Parallel, delayed

        rows = Parallel(n_jobs=n_jobs)(delayed(switch_test)(*a) for a in args)
    return pd.DataFrame(rows)


def switch_rates(tests, by="epoch"):
    """Per group: detected events tested, events with a switch, the number expected by chance (sum over events of
    ``chance_switch``, the share of an event's surrogates with any switch; needs ``switch_test(always=True)``) and
    the one-sided p of the observed count (Poisson-binomial)."""
    rows = []
    for g, d in tests.groupby(by, sort=False):
        q = d.chance_switch.dropna().to_numpy()
        obs = int(d.has_switch.astype(bool).sum())
        pmf = np.array([1.0])                                   # Poisson-binomial distribution of the count
        for qi in q:
            pmf = np.convolve(pmf, [1 - qi, qi])
        rows.append({by: g, "tested": len(q), "with_switch": obs, "expected": float(q.sum()),
                     "x_chance": obs / q.sum() if q.sum() > 0 else np.nan, "p": float(pmf[obs:].sum()) if obs < len(pmf) else 0.0})
    return pd.DataFrame(rows)
