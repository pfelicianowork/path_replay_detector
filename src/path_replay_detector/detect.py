"""One call from decoded events to detections with a known chance rate.

``detect(events, track)``:

1. scores every event with the path detector and the cross-map continuation (``path.score_events``);
2. builds ``n_datasets`` randomized datasets (each source's map flipped end-for-end at random and the middle of the
   track circularly shifted, ``end_cm`` kept at each end) and scores every event in each of them;
3. sets, per spike-count group, the movement-gain threshold that ``params.target_fpr`` of the randomized events pass
   (path and continuation separately), and classifies real and randomized events;
4. if ``epochs`` is given, counts per epoch the detections against the number expected from the randomized rate
   of the same epoch, with a one-sided binomial p.

``any_sequence`` = path or continuation; its randomized rate is measured, not set (it is a little above
``target_fpr``, since the two classes are calibrated separately).

With ``switching`` (a ``switch.SwitchParams``, on by default) the switching path is scored too: a path that may
change direction map and/or turn back up to ``max_switches`` times, one score and one threshold per spike-count
group, so its randomized rate is ``target_fpr`` on its own (``switching``; ``switch_k`` = switches used, 0 = a
plain path). ``any_or_switching`` = any_sequence or switching (randomized rate measured).
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import path as rpath
from . import switch as rswitch
from .calibration import rate_table
from .events import WindowParams, end_preserving_offsets

LABELS = ("path", "path_continuation", "any_sequence")
SWITCH_LABELS = ("switching", "any_or_switching")
DEFAULT_SEED = 20261015       # the seed of the lab pipeline (replay_v3 ReplayConfig.seed)


def randomized_offsets(events, track, n_datasets=10, end_cm=30.0, seed=DEFAULT_SEED):
    """Per-source transforms of ``n_datasets`` randomized datasets (list of {source: transform}).

    The random stream is the one of the lab pipeline (replay_v3 calibration.null_design, kind 'end_preserving',
    every event), so the same events and seed give the same randomized datasets."""
    rng = np.random.default_rng(seed + 7)
    n = len(events)
    pick = np.sort(rng.choice(n, n, replace=False))
    if hasattr(events, "fields"):                     # decoder.PoissonEvents: no events built
        names, n_x = set(map(str, events.fields.units)), events.fields.rates.shape[-1]
    else:
        names = set().union(*[events[i].source_names for i in pick])
        n_x = events[pick[0]].source_ll.shape[-1]
    end_bins = int(round(end_cm / track.position_bin_cm))
    return [end_preserving_offsets(names, n_x, rng, end_bins) for _ in range(n_datasets)]


@dataclass
class Detection:
    """Output of ``detect``: one row per real event (``events``) and per randomized event (``null``, column
    ``dataset``), the threshold tables, the rates per epoch (None without epochs) and the settings used."""
    events: pd.DataFrame
    null: pd.DataFrame
    thresholds: pd.DataFrame
    rates: pd.DataFrame = None
    settings: dict = field(default_factory=dict)

    @property
    def labels(self):
        return [k for k in LABELS + SWITCH_LABELS if k in self.events]

    def randomized_rate(self):
        """Share of randomized events detected, per detector."""
        return {k: float(self.null[k].mean()) for k in self.labels}


def _score(chunk, track, window, params, switching, offsets, dataset):
    if switching is None:
        return rpath.score_events(chunk, track, window, params, offsets, dataset)
    return rswitch.score_events(chunk, track, window, params, switching, offsets, dataset)


def score_all(events, track, params=None, window=None, n_datasets=10, end_cm=30.0, seed=DEFAULT_SEED, n_jobs=1,
              chunk=100, switching=rswitch.SwitchParams()):
    """(real scores, randomized scores) of ``events`` (list of EventData). ``n_jobs`` > 1 needs joblib.
    ``switching``: SwitchParams to score the switching path too (None: path and continuation only)."""
    params, window = params or rpath.PathParams(), window or WindowParams()
    offsets = randomized_offsets(events, track, n_datasets, end_cm, seed)
    chunks = [events[a:a + chunk] for a in range(0, len(events), chunk)]
    jobs = [(c, None, -1) for c in chunks] + [(c, off, d) for d, off in enumerate(offsets) for c in chunks]
    if n_jobs == 1:
        parts = [_score(c, track, window, params, switching, off, d) for c, off, d in jobs]
    else:
        from joblib import Parallel, delayed

        parts = Parallel(n_jobs=n_jobs)(delayed(_score)(c, track, window, params, switching, off, d)
                                        for c, off, d in jobs)
    real = pd.concat(parts[:len(chunks)], ignore_index=True)
    null = pd.concat(parts[len(chunks):], ignore_index=True)
    return real, null


def classify_all(real, null, params=None, n_groups=4, switching=rswitch.SwitchParams()):
    """Thresholds from ``null`` and the flags ``path``, ``path_continuation``, ``any_sequence`` on both tables
    (copies); with ``switching`` and switching-path columns (``sw0_gain``) also ``switching``, ``switch_k``,
    ``any_or_switching``. Returns (real, null, thresholds)."""
    params = params or rpath.PathParams()
    real, null = real.copy(), null.copy()
    tab = rpath.calibrate(null, params, n_groups)
    real["path"], null["path"] = rpath.classify(real, tab, params), rpath.classify(null, tab, params)
    ctab = rpath.calibrate_continuation(null, params, n_groups)
    for d in (real, null):
        d["path_continuation"] = rpath.classify_continuation(d, ctab, params)
        d["any_sequence"] = d.path.astype(bool) | d.path_continuation.astype(bool)
    tabs = [tab.assign(detector="path"), ctab.assign(detector="path_continuation")]
    if switching is not None and "sw0_gain" in null:
        stab = rswitch.calibrate_switching(null, params, switching, n_groups)
        for d in (real, null):
            d["switching"], d["switch_k"] = rswitch.classify_switching(d, stab, params, switching)
            d["any_or_switching"] = d.any_sequence | d.switching
        tabs.append(stab.assign(detector="switching"))
    thresholds = pd.concat(tabs, ignore_index=True).assign(target=params.target_fpr)
    return real, null, thresholds


def detect(events, track, epochs=None, params=None, window=None, n_datasets=10, end_cm=30.0, seed=DEFAULT_SEED,
           n_groups=4, n_jobs=1, epoch_groups=None, switching=rswitch.SwitchParams()):
    """Path detector with thresholds calibrated on randomized datasets (see module docstring).

    events: list of EventData (5 ms bins); track: events.Track; epochs: optional {candidate_id: epoch name} (or a
    Series), to count detections vs chance per epoch; epoch_groups: optional {name: [epochs]} pooled rows."""
    params, window = params or rpath.PathParams(), window or WindowParams()
    real, null = score_all(events, track, params, window, n_datasets, end_cm, seed, n_jobs, switching=switching)
    real, null, thresholds = classify_all(real, null, params, n_groups, switching)
    labels = [k for k in LABELS + SWITCH_LABELS if k in real]
    rates = None
    if epochs is not None:
        epoch_of = pd.Series(epochs)
        real["epoch"] = real.candidate_id.map(epoch_of)
        order = list(pd.unique(real.epoch.dropna()))
        rates = rate_table(real, null, order, epoch_of, labels, groups=epoch_groups)
    settings = dict(detector_version=rpath.VERSION, params=params.to_dict(), window=window.to_dict(),
                    switch_version=rswitch.VERSION if switching is not None else None,
                    switching=switching.to_dict() if switching is not None else None,
                    track=track.to_dict(), n_datasets=n_datasets, end_cm=end_cm, seed=seed, n_groups=n_groups)
    return Detection(real, null, thresholds, rates, settings)
