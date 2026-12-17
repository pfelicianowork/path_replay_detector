"""The method must give the same results until it is deliberately changed (then bump path.VERSION and rewrite the
golden file with tests/make_golden.py)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import path_replay_detector as prd

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_case import N_DATASETS, case, summary  # noqa: E402

GOLDEN = Path(__file__).with_name("golden_synthetic.json")


@pytest.fixture(scope="module")
def result():
    events, truth, track = case()
    return prd.detect(events, track, n_datasets=N_DATASETS, seed=0), truth


def test_golden(result):
    res, _ = result
    golden = json.loads(GOLDEN.read_text())
    assert golden["method"] == prd.METHOD_VERSION, "method version changed: rewrite the golden file deliberately"
    assert golden["switch_method"] == prd.SWITCH_VERSION, "switch version changed: rewrite the golden file deliberately"
    got = summary(res)
    for k in golden:
        assert got[k] == golden[k], k


def test_detects_sequences_not_stationary(result):
    res, truth = result
    d = truth.merge(res.events[["candidate_id", "any_sequence"]], on="candidate_id")
    by_kind = d.groupby("kind").any_sequence.mean()
    assert by_kind["sequence"] >= 0.8
    assert by_kind["stationary"] == 0.0


def test_randomized_rate_is_bounded(result):
    res, _ = result
    # path and continuation are each calibrated at target_fpr; with few randomized events per group the threshold
    # sits at the top randomized score, so at most a handful pass
    assert res.null.path.mean() <= 0.05


def test_switching_randomized_rate_and_infinite_cost(result):
    """The switching path is calibrated on its own (randomized rate <= target-like bound), its no-switch candidate
    is the path detector's path, and with an infinite switch cost it detects exactly what the path detector does."""
    from path_replay_detector import switch as sw

    res, truth = result
    real, null = res.events, res.null
    assert null.switching.mean() <= 0.05
    assert np.allclose(real.sw0_gain, real.move_gain, equal_nan=True)
    assert (sw.candidate_ok(real, 0, prd.PathParams()) == (real.move_gain.notna() & prd.path.hard_ok(real, prd.PathParams()))).all()
    r2, _, _ = prd.classify_all(real, null, switching=sw.SwitchParams(switch_cost=np.inf))
    assert (r2.switching == r2.path).all()
    d = truth.merge(real[["candidate_id", "switching", "switch_k"]], on="candidate_id")
    hit = d.groupby("kind").switching.mean()
    assert hit["reversing"] >= 0.8 and hit["map_switch"] >= 0.8 and hit["stationary"] == 0.0
    assert (d.loc[d.switching & d.kind.isin(["reversing", "map_switch"]), "switch_k"] >= 1).mean() >= 0.8


def _same(a, b):
    for c in a.columns:
        x, y = a[c], b[c]
        if x.dtype.kind in "fcb" and y.dtype.kind in "fcb":
            assert np.allclose(x.astype(float), y.astype(float), equal_nan=True, rtol=1e-9, atol=1e-9), c
        else:
            assert (x.fillna("nan").astype(str) == y.fillna("nan").astype(str)).all(), c


def test_same_as_lab_library():
    """Against the lab library it was taken from (skipped where that library is not installed)."""
    lib = pytest.importorskip("sequence_analysis.replay_v3.path_detect")
    from sequence_analysis.replay_v3.config import ReplayConfig
    from sequence_analysis.replay_v3.segment_detect import SegmentParams

    events, _, track = case()
    off = prd.randomized_offsets(events, track, 1, 30.0, seed=1)[0]
    cfg = ReplayConfig(track_length_cm=track.track_length_cm)
    for o in (None, off):
        a = prd.path.score_events(events, track, prd.WindowParams(), prd.PathParams(), o)
        b = lib.score_events(events, cfg, SegmentParams(), lib.PathParams(), o)
        _same(a, b[a.columns])


def test_poisson_decoder_roundtrip():
    """Fields fitted from simulated running decode held-out running and build events of the right shape."""
    from path_replay_detector import decoder

    rng = np.random.default_rng(0)
    track = prd.Track(track_length_cm=100.0, position_bin_cm=2.0)
    t = np.arange(0, 600, 1 / 30)
    x = 50 + 49 * np.sin(2 * np.pi * t / 20)                 # back-and-forth laps, 20 s each
    pos = pd.DataFrame(dict(time_s=t, x_cm=x))
    centres = np.linspace(2, 98, 40)
    rows = []
    for u, c in enumerate(centres):
        lam = 0.2 + 12 * np.exp(-0.5 * ((x - c) / 6) ** 2)
        n = rng.poisson(lam / 30)
        st = np.repeat(t, n) + rng.uniform(0, 1 / 30, n.sum())
        rows.append(pd.DataFrame(dict(time_s=st, unit=f"u{u}")))
    spikes = pd.concat(rows).sort_values("time_s").reset_index(drop=True)
    err = decoder.heldout_error(spikes, pos, track, n_folds=4, bin_s=0.25)
    assert err.error_cm.median() < 8
    cand = pd.DataFrame(dict(candidate_id=["a", "b"], start_s=[10.0, 30.0], end_s=[10.2, 30.15]))
    fields = decoder.fit_place_fields(spikes, pos, track)
    evs = decoder.decode_events(fields, spikes, cand)
    e = evs[0]
    assert e.source_ll.shape == (2, 40, 40, 50) and e.counts.shape == (40, 40)
    assert len(evs[0:1]) == 1 and evs[1].candidate_id == "b"


def _toy_tetrodes(rng, track, n_tet=4, units_per_tet=6, minutes=10):
    """Running back and forth with tetrodes of place cells, each unit with its own 4-channel amplitude."""
    t = np.arange(0, minutes * 60, 1 / 30)
    L = track.track_length_cm
    x = L / 2 + (L / 2 - 1) * np.sin(2 * np.pi * t / 20)
    pos = pd.DataFrame(dict(time_s=t, x_cm=x))
    rows = []
    for k in range(n_tet):
        for u in range(units_per_tet):
            c = rng.uniform(0, L)
            amp = rng.uniform(60, 250, 4)
            lam = 0.3 + 15 * np.exp(-0.5 * ((x - c) / 7) ** 2)
            n = rng.poisson(lam / 30)
            st = np.repeat(t, n) + rng.uniform(0, 1 / 30, n.sum())
            m = amp[None, :] + rng.normal(0, 12, (len(st), 4))
            rows.append(pd.DataFrame(dict(time_s=st, source=f"tt{k}", **{f"mark_{i}": m[:, i] for i in range(4)})))
    return pos, pd.concat(rows).sort_values("time_s").reset_index(drop=True)


def test_clusterless_roundtrip():
    """Mark encoders fitted on simulated running decode held-out running and build events of the right shape."""
    from path_replay_detector import clusterless as cl

    rng = np.random.default_rng(1)
    track = prd.Track(track_length_cm=100.0, position_bin_cm=2.0)
    pos, spikes = _toy_tetrodes(rng, track)
    for lik in ("poisson", "conditional"):
        p = cl.MarkParams(mark_bw_uv=20.0, spatial_bw_cm=4.0, likelihood=lik)
        h = cl.heldout_error(spikes, pos, track, p, n_folds=4, bin_s=0.25)
        assert h.error_cm.median() < 8, lik
    fields = cl.fit_mark_fields(spikes, pos, track, p)
    assert fields.sources == ("tt0", "tt1", "tt2", "tt3")
    cand = pd.DataFrame(dict(candidate_id=["a", "b"], start_s=[10.0, 30.0], end_s=[10.2, 30.15]))
    evs = cl.decode_events(fields, spikes, cand)
    assert evs[0].source_ll.shape == (2, 4, 40, 50) and evs[1].counts.shape == (4, 30)
    n_in = ((spikes.time_s >= 10.0) & (spikes.time_s < 10.2)).sum()
    assert evs[0].counts.sum() == n_in


def test_clusterless_same_as_lab_library():
    """MarkEncoder gives the lab encoder's intensities (skipped where that library is not installed)."""
    lib = pytest.importorskip("sequence_analysis.replay_v3.encoder")
    from sequence_analysis.replay_v3.config import ReplayConfig
    from path_replay_detector import clusterless as cl

    rng = np.random.default_rng(2)
    track = prd.Track(track_length_cm=194.0)
    marks = rng.normal(120, 40, (3000, 4))
    xpos = rng.uniform(0, 194, 3000)
    occ = rng.uniform(0.5, 3.0, track.n_position_bins)
    q = rng.normal(120, 40, (200, 4))
    for lik in ("poisson", "conditional"):
        cfg = ReplayConfig(track_length_cm=194.0, likelihood=lik)
        a = lib.TetrodeEncoder(marks, xpos, occ, cfg, ["mark_0", "mark_1", "mark_2", "mark_3"])
        b = cl.MarkEncoder(marks, xpos, occ, track, cl.MarkParams(likelihood=lik))
        for mb, sb in ((20.0, 5.0), (40.0, 10.0)):
            assert np.allclose(a.log_intensity(q, mb, sb), b.log_intensity(q, mb, sb), rtol=1e-10, atol=1e-10)
            assert np.allclose(a.no_spike_rate(sb), b.no_spike_rate(sb))
