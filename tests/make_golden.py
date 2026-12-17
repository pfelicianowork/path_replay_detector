"""Write tests/golden_synthetic.json: the expected output of the regression case.

Run this only when a change of the method's results is intended; then bump ``path.VERSION`` and note the change
in CHANGELOG.md, so outputs of different versions are never mixed.

    python tests/make_golden.py
"""

import json
from pathlib import Path

import path_replay_detector as prd
from synthetic_case import N_DATASETS, case, summary

if __name__ == "__main__":
    events, truth, track = case()
    res = prd.detect(events, track, n_datasets=N_DATASETS, seed=0)
    out = Path(__file__).with_name("golden_synthetic.json")
    out.write_text(json.dumps(summary(res), indent=1))
    print(f"wrote {out}: {summary(res)['detected']}")
