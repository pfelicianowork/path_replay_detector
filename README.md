# path_replay_detector

> **Development version.** The method and its defaults may still change before the accompanying preprint
> is posted; cite a tagged release once one exists.

Detects hippocampal replay sequences as **constrained paths through a decoded posterior**, with detection
thresholds **calibrated on randomized datasets**, so every result comes with the number of detections expected by
chance.

* **Path:** each candidate event is decoded in 20 ms windows stepped by 5 ms, with each running-direction map.
  Dynamic programming finds the best one-way path: it moves 0–10 cm per 5 ms step, pauses at most 30 ms, and may
  start and end anywhere in the event. Hard criteria: net displacement ≥ 30 cm (reward-end zones clipped),
  smoothness ≥ 0.8, supported movement ≥ 50% and ≥ 20 cm, duration ≥ 40 ms. Score: the movement gain (path
  evidence minus that of the best single position).
* **Cross-map continuation:** a path in one direction map continued by a path in the other within 100 ms.
* **Switching path:** a path that may change direction map and/or turn back up to twice. Each piece must be a
  sequence on its own by the same hard criteria, and the next starts within 30 cm of where the previous stopped. One score and one threshold, so its chance rate is
  the same 0.1% as the plain path: the extra flexibility raises the threshold instead of adding false detections.
* **Chance:** each decoding source (tetrode or unit) has its map flipped end-for-end at random and the middle of
  the track circularly shifted by its own offset. The movement-gain threshold is set per spike-count group so that
  0.1% of randomized events pass. Per epoch: detected vs expected, one-sided binomial p.

Method versions: `path-1.6 (2026-11-19)` and `switch-0.2 (2026-12-16)`, the detectors of the preprint *[title and link when posted]*. Every result
table records the method version and its settings (`Detection.settings`).

## Install

Python ≥ 3.10.

```bash
pip install "path_replay_detector[plot] @ git+https://github.com/<account>/path_replay_detector@v0.1.0"
```

Or from a local copy:

```bash
git clone https://github.com/<account>/path_replay_detector
cd path_replay_detector
pip install -e ".[plot,dev]"
pytest
```

Always install a tagged version (`@v0.1.0`) for an analysis you will report, and note it in your methods.

## Use

```python
import path_replay_detector as prd

track = prd.Track(track_length_cm=194.0, position_bin_cm=2.5)
res = prd.detect(events, track, epochs=epoch_of_candidate)   # events: list of prd.EventData
res.events      # one row per candidate: path metrics, flags path / path_continuation / any_sequence
res.rates       # per epoch: detected, expected by chance, x chance, p
res.settings    # method version and every parameter used
```

`events` holds, per candidate, the **log-likelihood of each source's spikes** per direction map, 5 ms bin and
position bin (`EventData.source_ll`, shape (maps, sources, bins, positions)). The randomized datasets transform
each source separately, so a posterior alone is not enough. Two decoders are included:

* **sorted units** (`path_replay_detector.decoder`): place fields per running direction, Poisson likelihood per
  unit;
* **clusterless** (`path_replay_detector.clusterless`): spike amplitudes per tetrode, marked point-process
  likelihood per tetrode, no spike sorting; bandwidths chosen on held-out running (`select_bandwidths`).

For another decoder, fill `EventData` from its per-source likelihoods.

Start with [`notebooks/01_synthetic_tutorial.ipynb`](notebooks/01_synthetic_tutorial.ipynb): it runs with no data.

## Before trusting a result

* Held-out decoding of running: median error ≤ 15% of the track (`decoder.heldout_error`).
* At least ~1000 randomized events per spike-count group at the 0.1% target (candidates × `n_datasets` / 4).
* A baseline epoch (e.g. presleep) at chance.

## Known limits

Paths shorter than ~30–40 cm are not detected; three held positions less than ~40 cm apart can pass; sensitivity
falls above ~10 m/s; the plain path finds an out-and-back event as its longer one-way piece (the switching
path finds both); sparse events cannot be told from chance at a low chance rate.

## Versions

The method's results are pinned by `tests/test_regression.py` (a fixed synthetic case). A change that moves any
result must bump `path.VERSION`, rewrite the golden file (`python tests/make_golden.py`) and be described in
`CHANGELOG.md`. Releases are tagged and archived on Zenodo *[DOI when released]*.

## Feedback

Please open an issue with what you ran (package version, `res.settings`), your data type (sorted / clusterless,
track) and what you expected.

## License

MIT (see `LICENSE`).
