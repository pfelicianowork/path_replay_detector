# Changelog

## 0.2.0 (unreleased)

* `switch`: the switching path (method version `switch-0.2 (2026-12-16)`): a path that may change direction map
  and/or turn back up to twice. Every piece is a sequence on its own by the path detector's hard criteria (net
  >= 30 cm, supported >= 20 cm and >= 50%, smoothness >= 0.8) and moves better than it stands still; the next
  piece starts within 30 cm of where the previous stopped (directly or after up to 100 ms without evidence).
  One score (sum of the pieces' movement gains) and one threshold per spike-count group from the randomized
  datasets, so its randomized rate is the target on its own. With an infinite switch cost it detects exactly what
  the path detector does (tested). switch-0.1 (pieces >= 20 cm / 15 cm supported, cost 8 per switch; kept as
  `SwitchParams.loose()`) let randomized events pass as snakes of short pieces (6-8 of ~80 randomized detections
  in one mouse session and one public rat session (CRCNS hc-11, Achilles 10/25); 0-3 with strict pieces) and raised the threshold; with strict pieces the
  switch cost changed nothing, so there is none.
* `detect()` scores the switching path by default (`switching=None` to skip): flags `switching`, `switch_k`
  (switches used) and `any_or_switching`.
* `clusterless`: the lab's clusterless (marked point-process) encoder without the lab's loading code: mark
  encoders per running direction, event decoding, held-out decoding of running, bandwidth selection on held-out
  log score. Same intensities as the lab encoder (tested).
* `simulate`: new kind `reversing_map` (out in one direction map, back in the other).
* `plot.plot_switching`.
* The path detector (`path-1.6`) is unchanged: every number of the 0.1.0 golden case is the same.

## 0.1.0 (2026-12-16)

* First standalone version of the path detector, taken from the lab pipeline (`sequence_analysis/replay_v3`,
  `path_detect.py` at method version `path-1.6 (2026-11-19)`).
* Same results as the pipeline: on one real mouse session (about 7,500 candidates) the randomized datasets,
  the scores of 300 real and 300 randomized events, and every detection flag were identical.
* `detect()`: scoring, randomized datasets, calibration and per-epoch rates in one call.
* `decoder`: place fields and Poisson likelihoods for sorted units, held-out decoding error.
* `simulate`: toy place-cell population and synthetic events of 11 kinds.
* Regression test on a fixed synthetic case; tutorial notebook on synthetic data.
