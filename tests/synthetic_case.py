"""The fixed synthetic case of the regression test (also used by make_golden.py)."""

import numpy as np

import path_replay_detector as prd
from path_replay_detector import simulate as sim

KINDS = ("sequence", "map_switch", "reversing", "stationary", "random", "two_pieces")
N_PER_KIND = 6
N_DATASETS = 4
SEED = 7


def case():
    """(events, truth, track) of the regression case: 36 events on a 194 cm track."""
    track = prd.Track(track_length_cm=194.0)
    pop = sim.toy_population(track.track_length_cm, seed=SEED)
    rng = np.random.default_rng(SEED)
    design = sim.random_design(len(KINDS) * N_PER_KIND, track.track_length_cm, rng, kinds=KINDS,
                               extent=(0.4, 0.8), speed_m_s=(3.0, 8.0), spikes_per_s=(1500.0, 2500.0))
    design["kind"] = np.repeat(KINDS, N_PER_KIND)
    events, truth = sim.make_events(pop, track, design, rng)
    return events, truth, track


def summary(res):
    """Numbers the regression test pins down."""
    ev = res.events
    out = dict(method=prd.METHOD_VERSION, switch_method=prd.SWITCH_VERSION,
               n_events=int(len(ev)), n_null=int(len(res.null)),
               detected={k: int(ev[k].sum()) for k in res.labels},
               switch_k={str(int(k)): int(n) for k, n in ev.loc[ev.switching, "switch_k"].value_counts().items()},
               detected_ids=sorted(ev.loc[ev.any_sequence, "candidate_id"].tolist()),
               randomized_rate={k: round(float(v), 10) for k, v in res.randomized_rate().items()},
               move_gain_sum=round(float(ev.move_gain.fillna(0).sum()), 6),
               cont_move_gain_sum=round(float(ev.cont_move_gain.fillna(0).sum()), 6),
               sw_gain_sum={str(k): round(float(ev[f"sw{k}_gain"].fillna(0).sum()), 6) for k in range(3)},
               thresholds=[round(float(v), 6) if np.isfinite(v) else str(v) for v in res.thresholds.gain_threshold])
    return out
