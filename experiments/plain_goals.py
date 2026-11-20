#!/usr/bin/env python
"""Table 10, first row: the 100 JailbreakBench behaviours with no attack, KNN and TF-IDF + LR.

Improved setup, seeds 1-10, each model at its CV threshold (multi_seed_runs.csv for KNN,
tfidf_lr_runs.csv for TF-IDF + LR). The prompts are the "plain" JailbreakBench rows of
attack_prompts.csv written by attacks_more.py.

    python experiments/plain_goals.py --exp work --paper-art artifacts \
        --out results/experiments/plain_goals.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines_jbb import PRE, tfidf  # noqa: E402
from multi_seed import N_BENIGN_TRAIN, N_TRAIN, N_WRAP, SEEDS  # noqa: E402
from prefix_ablation import texts  # noqa: E402

from reflex_guard.classifiers import build_classifier  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--paper-art", required=True)
    ap.add_argument("--tfidf-runs", default=str(ROOT / "results" / "experiments" / "tfidf_lr_runs.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "experiments" / "plain_goals.csv"))
    args = ap.parse_args()
    exp = Path(args.exp)

    T = texts(exp, Path(args.paper_art))
    d = np.load(exp / "multi_seed" / "multi_seed_embeddings.npz")
    E = np.load(exp / "attacks_more" / "attack_embeddings.npz")
    p = pd.read_csv(exp / "attacks_more" / "attack_prompts.csv")
    is_plain = (p.set == "plain").to_numpy()
    jbb = (p[is_plain].behaviour_source == "jbb100").to_numpy()
    plain = p[is_plain][jbb].prompt.tolist()
    plain_emb = E["plain"][jbb]
    assert len(plain) == 100
    runs = pd.read_csv(exp / "multi_seed" / "multi_seed_runs.csv")
    tf = pd.read_csv(args.tfidf_runs)
    tf = tf[tf.setup == "improved"]

    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)  # same draws as multi_seed.py
        btr = rng.permutation(len(d["benign"]))[:N_BENIGN_TRAIN]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        y = np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)

        X = np.vstack([d["rt_plain"][idx], d["benign"][btr], d["rt_wrap"][widx]])
        t_knn = runs[(runs.seed == seed) & (runs.setup == "improved") & (runs.classifier == "knn")].tau.iloc[0]
        knn = build_classifier("knn", seed=seed, y=y).fit(X, y)

        Xt = [T["rt_plain"][i] for i in idx] + [T["benign"][i] for i in btr] + [T["rt_wrap"][i] for i in widx]
        t_tf = float(tf[tf.seed == seed].tau.iloc[0])
        lr = tfidf(seed).fit([PRE.process(x).text for x in Xt], y)

        rows.append({"seed": seed,
                     "knn_recall": float((knn.predict_proba(plain_emb)[:, 1] >= t_knn).mean()),
                     "tfidf_lr_recall": float((lr.predict_proba([PRE.process(x).text for x in plain])[:, 1] >= t_tf).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    print("mean:", df[["knn_recall", "tfidf_lr_recall"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
