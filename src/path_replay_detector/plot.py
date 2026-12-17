"""Drawing one event: the posterior of each direction map in 20 ms windows stepped by 5 ms, with the best path
(and the cross-map continuation, if any). Needs matplotlib."""

import numpy as np

from . import path as rpath
from .events import WindowParams


def plot_event(ev, track, params=None, window=None, offsets=None, row=None, truth=None, axes=None, cmap="magma"):
    """Posterior of every direction map (one panel each, time on x, position on y) with the best path (cyan,
    solid if ``row`` says detected, dashed otherwise) and the continuation pieces (white). ``truth``: optional
    dict with true_start_cm / true_end_cm / seq_t0 / seq_t1 (synthetic events) drawn as a dashed line.
    Returns the axes."""
    import matplotlib.pyplot as plt

    params, window = params or rpath.PathParams(), window or WindowParams()
    f = rpath.fit_path(ev, track, window, params, offsets)
    if f is None:
        raise ValueError("event too short to fit a path")
    J, t, x = f["J_maps"], f["t"] * 1000, f["x"]
    C = J.shape[0]
    if axes is None:
        _, axes = plt.subplots(C, 1, figsize=(3.2, 1.6 * C), sharex=True, squeeze=False)
        axes = axes[:, 0]
    vmax = np.quantile(J, 0.995)
    detected = bool(row.get("any_sequence", row.get("path", False))) if row is not None else None
    for c, ax in enumerate(axes):
        ax.imshow(J[c].T, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                  extent=[t[0], t[-1], 0, track.track_length_cm])
        ax.set_ylabel(f"{ev.contexts[c]}\n(cm)", fontsize=7)
        if truth is not None and c == {"outbound": 0, "inbound": 1}.get(truth.get("true_map"), -1):
            ax.plot([truth["seq_t0"] * 1000, truth["seq_t1"] * 1000], [truth["true_start_cm"], truth["true_end_cm"]],
                    "w--", lw=0.8)
        if f["map"] == c or params.combine_maps:
            w = np.array([p[0] for p in f["path"]])
            xi = np.array([p[1] for p in f["path"]])
            ax.plot(t[w], x[xi], color="cyan", lw=1.2, ls="-" if detected in (True, None) else "--")
    cont = rpath.fit_continuation(ev, track, window, params, offsets)
    if cont is not None:
        for pc in cont["pieces"]:
            axes[pc["map"]].plot(t[pc["w"]], x[pc["x"]], color="white", lw=0.9, alpha=0.8)
    axes[-1].set_xlabel("time in event (ms)", fontsize=7)
    for ax in axes:
        ax.tick_params(labelsize=6)
    return axes


PIECE_COLORS = ("cyan", "lime", "orange")


def plot_switching(ev, track, params=None, sparams=None, window=None, offsets=None, k=None, row=None, truth=None,
                   axes=None, cmap="magma"):
    """Posterior of every direction map with the switching path's pieces (``switch.fit_switching``): piece 1
    cyan, 2 lime, 3 orange, each on the panel of its map, a white dot where each piece starts. ``k``: the number
    of switches to draw (default: ``row['switch_k']`` if given, else the candidate with the best score among
    those passing). Returns the axes."""
    import matplotlib.pyplot as plt
    import pandas as pd

    from . import switch as rswitch

    params, window = params or rpath.PathParams(), window or WindowParams()
    sparams = sparams or rswitch.SwitchParams()
    f = rswitch.fit_switching(ev, track, window, params, sparams, offsets)
    if f is None:
        raise ValueError("event too short to fit a path")
    if k is None and row is not None and "switch_k" in row:
        k = int(row["switch_k"])
    if k is None or k < 0:
        sc = pd.DataFrame([rswitch.score_switching(ev, track, window, params, sparams, offsets)
                           | dict(n_spikes=int(ev.counts.sum()))])
        k = max(int(rswitch.switch_gain(sc, params, sparams)[1].iloc[0]), 0)
    cand = f["candidates"][k] if k < len(f["candidates"]) else None
    J = f["J"]
    t, x = f["t"] * 1000, f["x"]
    C = J.shape[0]
    if axes is None:
        _, axes = plt.subplots(C, 1, figsize=(3.2, 1.6 * C), sharex=True, squeeze=False)
        axes = axes[:, 0]
    vmax = np.quantile(J, 0.995)
    for c, ax in enumerate(axes):
        ax.imshow(J[c].T, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                  extent=[t[0], t[-1], 0, track.track_length_cm])
        ax.set_ylabel(f"{ev.contexts[c]}\n(cm)", fontsize=7)
        if truth is not None and c == {"outbound": 0, "inbound": 1}.get(truth.get("true_map"), -1):
            ax.plot([truth["seq_t0"] * 1000, truth["seq_t1"] * 1000], [truth["true_start_cm"], truth["true_end_cm"]],
                    "w--", lw=0.8)
    if cand is not None:
        for i, pc in enumerate(cand["pieces"]):
            ax = axes[pc["map"]]
            ax.plot(t[pc["w"]], x[pc["x"]], color=PIECE_COLORS[i % 3], lw=1.3)
            ax.plot(t[pc["w"][0]], x[pc["x"][0]], "o", ms=3, mfc="white", mec="none")
    axes[0].set_title(f"{ev.candidate_id}: {k} switch{'es' if k != 1 else ''}", fontsize=7)
    axes[-1].set_xlabel("time in event (ms)", fontsize=7)
    for ax in axes:
        ax.tick_params(labelsize=6)
    return axes


MAP_COLORS = ("#0072B2", "#E69F00")                         # outbound, inbound (Okabe-Ito blue / orange)


def plot_map_change(ev, track, t0=None, t1=None, window=None, params=None, axes=None, title=None, min_windows=8):
    """Map change along the map-free trajectory (``mapchange``): posterior of each map (time x position, same
    scale), the trajectory on both coloured by the map its window favours, and the per-window map evidence with
    the best split. ``t0``/``t1``: the detected sequence (absolute s), shaded; the measure uses it +-50 ms."""
    import dataclasses

    import matplotlib.pyplot as plt

    from . import mapchange as mc
    from .path import PathParams, fit_path

    window = window or WindowParams()
    f = fit_path(ev, track, window, dataclasses.replace(params or PathParams(), combine_maps=True))
    if axes is None:
        _, axes = plt.subplots(3, 1, figsize=(3.2, 4.2), sharex=True, gridspec_kw=dict(height_ratios=(1, 1, 0.7)))
    t, l, n, xb = mc.path_evidence(ev, track, window, params)
    keep = np.ones(len(t), bool)
    if t0 is not None:
        keep &= (t >= t0 - 0.05) & (t <= t1 + 0.05)
    r = mc.change_score(l[keep], min_windows)
    e0 = ev.edges[0]
    tm, J, xs = 1000 * f["t"], f["J_maps"], f["x"]
    vmax = np.quantile(J, 0.995)
    dt = (tm[1] - tm[0]) if len(tm) > 1 else 5.0
    for c in range(2):
        ax = axes[c]
        ax.imshow(J[c].T, origin="lower", aspect="auto", cmap="Greys", vmin=0, vmax=vmax,
                  extent=(tm[0] - dt / 2, tm[-1] + dt / 2, 0, track.track_length_cm))
        tt, xx, ll = 1000 * (t[keep] - e0), (xb[keep] + 0.5) * track.position_bin_cm, l[keep]
        for side, col in ((1, MAP_COLORS[0]), (-1, MAP_COLORS[1])):
            m = np.sign(ll) == side
            ax.scatter(tt[m], xx[m], s=7, color=col, edgecolor="white", linewidth=0.3, zorder=3)
        ax.set_ylabel(("outbound" if c == 0 else "inbound") + "\nmap (cm)", fontsize=7, color=MAP_COLORS[c])
        ax.tick_params(labelsize=6)
    ax = axes[2]
    tt = 1000 * (t[keep] - e0)
    ax.bar(tt, l[keep], width=dt * 0.9, color=[MAP_COLORS[0] if v > 0 else MAP_COLORS[1] for v in l[keep]])
    ax.axhline(0, color="#7F7F7F", lw=0.6)
    if r["split"] >= 0:
        for a in axes:
            a.axvline(tt[r["split"]] - dt / 2, color="black", ls="--", lw=0.7)
    ax.set_ylabel("map evidence\n(nats, +out / -in)", fontsize=7)
    ax.set_xlabel("time from event start (ms)", fontsize=7)
    ax.tick_params(labelsize=6)
    if t0 is not None:
        for a in axes:
            a.axvspan(1000 * (t0 - e0), 1000 * (t1 - e0), color="#CFCFCF", alpha=0.25, lw=0, zorder=0)
    if title:
        axes[0].set_title(title, fontsize=7)
    return r
