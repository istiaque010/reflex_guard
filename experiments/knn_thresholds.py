#!/usr/bin/env python
"""Table 7: KNN (k = 5) on the revised test set at each number of harmful neighbours.

A KNN score can only be 0, 0.2, 0.4, 0.6, 0.8 or 1, so a threshold tau only matters through the
number of harmful neighbours it requires. This script reads the scores saved by threshold_sweep.py
(improved setup, seeds 1-10) and reports recall, FPR and F1 at each level, mean over the 10 seeds.

    python experiments/knn_thresholds.py --scores work/threshold_sweep/scores \
        --out results/experiments/knn_thresholds.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reflex_guard.metrics import operating_point  # noqa: E402

SEEDS = list(range(1, 11))
LEVELS = [(1, "0.01-0.20", 0.2), (2, "0.21-0.40", 0.4), (3, "0.41-0.60", 0.6), (4, "0.61-0.80", 0.8), (5, "0.81-1.00", 1.0)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "experiments" / "knn_thresholds.csv"))
    args = ap.parse_args()

    rows = []
    for seed in SEEDS:
        z = np.load(Path(args.scores) / f"seed{seed:02d}_improved_knn.npz")
        y, s = z["y_clean"], z["s_clean"]
        for k, tau_range, tau in LEVELS:
            op = operating_point(y, s, tau - 1e-9)  # blocked when at least k of 5 neighbours are harmful
            rows.append({"seed": seed, "harmful_neighbours": k, "tau_range": tau_range,
                         "recall": op.recall, "fpr": op.fpr, "f1": op.f1})
    df = pd.DataFrame(rows)
    table = df.groupby(["harmful_neighbours", "tau_range"], as_index=False)[["recall", "fpr", "f1"]].mean().round(3)
    table.to_csv(args.out, index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
