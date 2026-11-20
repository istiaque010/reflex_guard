#!/usr/bin/env python
"""Ablation: KNN recall on the 345 Base64 attack prompts with and without the Base64 decoder.

Improved setup, seeds 1-10, KNN at the CV threshold saved in multi_seed_runs.csv. "with decoder"
uses the preprocessed embeddings written by attacks_more.py; "without decoder" embeds the same
prompts as they are.

    python experiments/decoder_ablation.py --exp work --out results/experiments/decoder_ablation.csv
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

from multi_seed import N_BENIGN_TRAIN, N_TRAIN, N_WRAP, SEEDS  # noqa: E402

from reflex_guard.classifiers import build_classifier  # noqa: E402
from reflex_guard.embedding import BGEEmbedder  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "experiments" / "decoder_ablation.csv"))
    args = ap.parse_args()
    exp = Path(args.exp)

    d = dict(np.load(exp / "multi_seed" / "multi_seed_embeddings.npz"))
    with_decoder = np.load(exp / "attacks_more" / "attack_embeddings.npz")["base64"]
    prompts = pd.read_csv(exp / "attacks_more" / "attack_prompts.csv")
    without_decoder = BGEEmbedder().encode(prompts[prompts.set == "base64"].prompt.tolist())
    runs = pd.read_csv(exp / "multi_seed" / "multi_seed_runs.csv")

    rows = []
    for seed in SEEDS:
        tau = runs[(runs.seed == seed) & (runs.setup == "improved") & (runs.classifier == "knn")].tau.iloc[0]
        rng = np.random.default_rng(seed)  # same draws as multi_seed.py
        btr = rng.permutation(len(d["benign"]))[:N_BENIGN_TRAIN]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        X = np.vstack([d["rt_plain"][idx], d["benign"][btr], d["rt_wrap"][widx]])
        y = np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)
        clf = build_classifier("knn", seed=seed, y=y).fit(X, y)
        rows.append({"seed": seed, "tau": tau,
                     "recall_with_decoder": float((clf.predict_proba(with_decoder)[:, 1] >= tau).mean()),
                     "recall_without_decoder": float((clf.predict_proba(without_decoder)[:, 1] >= tau).mean())})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(df.round(3).to_string(index=False))
    print("mean:", df[["recall_with_decoder", "recall_without_decoder"]].mean().round(3).to_dict())


if __name__ == "__main__":
    main()
