#!/usr/bin/env python
"""Train each model once per seed and save every score, so that any threshold can be applied later.

    python experiments/threshold_sweep.py --cache work/multi_seed/multi_seed_embeddings.npz \
        --out work/threshold_sweep

* Seeds 1-10, both setups (paper, improved) and the seven classifiers, built exactly as in
  multi_seed.py: same random draws, same CV folds, same classifier seeds. The CV-F1 threshold
  recomputed here therefore equals the one in multi_seed_runs.csv.
* A threshold is applied after the classifier has scored the prompts, so each model is trained once
  per seed and every threshold is applied to the same saved scores (10 repetitions per threshold).
* Saved per job: out-of-fold scores on the 5 CV folds of the training set, and the scores of the
  final model on the first-version test set, the revised test set and the three attack families,
  with their labels. These scores give Table 7 (KNN at each number of harmful neighbours) and the
  recall per source in extra_checks.py.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reflex_guard.classifiers import build_classifier  # noqa: E402
from reflex_guard.metrics import f1_optimal_threshold, operating_point  # noqa: E402

# Same constants as multi_seed.py (kept here so that file stays unchanged).
PAPER7 = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "hist_gradient_boosting", "adaboost", "knn"]
SEEDS = list(range(1, 11))
N_TRAIN, N_WRAP, N_BENIGN_TRAIN = 13_000, 6_500, 13_000


def run_job(name: str, X: np.ndarray, y: np.ndarray, seed: int, sets: dict) -> dict:
    """Out-of-fold scores on the training set, then the final model's scores on every evaluation set."""
    def make(yy):
        return build_classifier(name, seed=seed, y=yy)

    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[va] = make(y[tr]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    clf = make(y).fit(X, y)
    scores = {"oof": oof}
    for key, Xs in sets.items():
        scores[key] = clf.predict_proba(Xs)[:, 1]
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True, help="multi_seed_embeddings.npz written by multi_seed.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--classifiers", nargs="*", default=PAPER7)
    ap.add_argument("--setups", nargs="*", default=["paper", "improved"])
    args = ap.parse_args()

    out = Path(args.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    d = dict(np.load(args.cache, allow_pickle=False))
    atts = {k: d[k] for k in d if k.startswith("att_")}
    jobs_path = out / "jobs.csv"
    jobs = pd.read_csv(jobs_path).to_dict("records") if jobs_path.exists() else []

    for seed in args.seeds:
        # Identical draws to multi_seed.py: the order of the rng calls must not change.
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(d["benign"]))
        btr, bte = d["benign"][perm[:N_BENIGN_TRAIN]], d["benign"][perm[N_BENIGN_TRAIN:]]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)

        sets = {"paper": np.vstack([d["paper_eval"], bte]), "clean": np.vstack([d["clean_eval"], bte]), **atts}
        labels = {"paper": np.r_[np.ones(len(d["paper_eval"])), np.zeros(len(bte))].astype(np.int8),
                  "clean": np.r_[np.ones(len(d["clean_eval"])), np.zeros(len(bte))].astype(np.int8)}
        train = {
            "paper": (np.vstack([d["paper_train_harm"], btr]),
                      np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN)].astype(int)),
            "improved": (np.vstack([d["rt_plain"][idx], btr, d["rt_wrap"][widx]]),
                         np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)),
        }
        for setup in args.setups:
            X, y = train[setup]
            for name in args.classifiers:
                path = out / "scores" / f"seed{seed:02d}_{setup}_{name}.npz"
                if path.exists():
                    continue
                t0 = time.perf_counter()
                s = run_job(name, X, y, seed, sets)
                secs = time.perf_counter() - t0
                np.savez_compressed(path, y_oof=y.astype(np.int8), **{f"y_{k}": v for k, v in labels.items()},
                                    **{f"s_{k}": v for k, v in s.items()})
                tau = f1_optimal_threshold(y, s["oof"])
                op = operating_point(labels["paper"], s["paper"], tau)
                jobs.append({"seed": seed, "setup": setup, "classifier": name, "seconds": round(secs, 1),
                             "cv_tau": tau, "paper_f1_at_cv_tau": op.f1, "finished": time.strftime("%Y-%m-%d %H:%M:%S")})
                pd.DataFrame(jobs).to_csv(jobs_path, index=False)
                print(f"seed {seed:2d} {setup:8s} {name:24s} {secs:7.1f}s  cv tau {tau:.2f}  "
                      f"paper-test F1 {op.f1:.3f}", flush=True)
    print(f"done: {len(jobs)} jobs in {out}", flush=True)


if __name__ == "__main__":
    main()
