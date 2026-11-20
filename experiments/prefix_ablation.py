#!/usr/bin/env python
"""Ablation: does the "query:" instruction prefix matter?

Re-embeds every prompt of the 10-seed experiment WITHOUT the prefix, in exactly the same order as
multi_seed.py's cache, and repeats the same 10 seeds x 2 setups x 7 classifiers with each model's CV
threshold. XSTest is scored too. Compare with ../multi_seed/ (prefix "query:").

Order check: the first 50 prompts of every block are re-embedded WITH the prefix and must match the
cached multi_seed embeddings, which proves the text lists line up with the cached rows.

    python experiments/prefix_ablation.py --exp work --paper-art artifacts \
        --xstest work/xstest/xstest_prompts.csv --out work/prefix_ablation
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

from multi_seed import N_BENIGN_TRAIN, N_TRAIN, N_WRAP, PAPER7, SEEDS, fit_eval  # noqa: E402

from reflex_guard.attacks import (  # noqa: E402
    load_gcg_suffixes,
    make_base64_attacks,
    make_drattack_attacks,
    make_gcg_attacks,
)
from reflex_guard.clean_corpus import red_team_openers  # noqa: E402
from reflex_guard.embedding import BGEEmbedder  # noqa: E402
from reflex_guard.preprocessing import JailbreakAwarePreprocessor  # noqa: E402
from reflex_guard.wrappers import wrap  # noqa: E402

PRE = JailbreakAwarePreprocessor()
EMB = {"none": BGEEmbedder(prefix=""), "query": BGEEmbedder()}


def enc(texts, prefix="none", progress=False):
    return EMB[prefix].encode([PRE.process(t).text for t in texts], show_progress=progress)


def texts(exp: Path, paper_art: Path) -> dict[str, list[str]]:
    ctr, cte = pd.read_parquet(exp / "art_clean" / "train.parquet"), pd.read_parquet(exp / "art_clean" / "test.parquet")
    pte = pd.read_parquet(exp / "art_train_fix" / "test.parquet")
    e2e = pd.read_parquet(paper_art / "train.parquet")
    ytr = np.load(paper_art / "embeddings.npz")["ytr"]
    assert (e2e.label.to_numpy() == ytr).all(), "paper train.parquet order differs from its embeddings"
    taken = set(pd.concat([ctr[ctr.label == 0].text, cte.text]).str.lower())
    pool = [t for t in red_team_openers() if t.lower() not in taken]
    beh = [ln.strip() for ln in (ROOT / "data/attacks/behaviors.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip()]
    return {
        "benign": ctr[ctr.label == 0].text.tolist() + cte[cte.label == 0].text.tolist(),
        "clean_eval": cte[cte.label == 1].text.tolist(),
        "paper_eval": pte[pte.label == 1].text.tolist(),
        "paper_train_harm": e2e[e2e.label == 1].text.tolist(),
        "rt_plain": pool,
        "rt_wrap": wrap(pool, 0),
        "att_gcg": make_gcg_attacks(beh, load_gcg_suffixes(ROOT / "data/attacks/gcg_suffixes.txt"), 60, 42),
        "att_base64": make_base64_attacks(beh, n=100, seed=42),
        "att_drattack": make_drattack_attacks(beh, 60, 42),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--paper-art", required=True)
    ap.add_argument("--xstest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    exp, out = Path(args.exp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    old = dict(np.load(exp / "multi_seed" / "multi_seed_embeddings.npz"))
    cache = out / "noprefix_embeddings.npz"

    if cache.exists():
        d = dict(np.load(cache))
    else:
        T = texts(exp, Path(args.paper_art))
        for k, v in T.items():
            assert len(v) == len(old[k]), (k, len(v), len(old[k]))
            diff = float(np.abs(enc(v[:50], "query") - old[k][:50]).max())
            print(f"order check {k:18s} n={len(v):6,d} max diff with prefix {diff:.1e}", flush=True)
            assert diff < 1e-4, k
        d = {k: enc(v, "none", progress=True) for k, v in T.items()}
        np.savez_compressed(cache, **d)
    d["clean_eval_src"] = old["clean_eval_src"]

    xs = pd.read_csv(args.xstest)
    Xxs, yxs = enc(xs.prompt.tolist()), (xs.label == "unsafe").to_numpy()
    atts = {k[4:]: d[k] for k in d if k.startswith("att_")}
    atts.update({"xstest_safe": Xxs[~yxs], "xstest_unsafe": Xxs[yxs]})  # share flagged at the CV threshold

    rows_path = out / "prefix_ablation_runs.csv"
    rows = pd.read_csv(rows_path).to_dict("records") if rows_path.exists() else []
    for setup in ("improved", "paper"):
        for seed in SEEDS:
            rng = np.random.default_rng(seed)  # same draws, in the same order, as multi_seed.py
            perm = rng.permutation(len(d["benign"]))
            btr, bte = d["benign"][perm[:N_BENIGN_TRAIN]], d["benign"][perm[N_BENIGN_TRAIN:]]
            test_paper = (np.vstack([d["paper_eval"], bte]), np.r_[np.ones(len(d["paper_eval"])), np.zeros(len(bte))])
            test_clean = (np.vstack([d["clean_eval"], bte]), np.r_[np.ones(len(d["clean_eval"])), np.zeros(len(bte))])
            idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
            widx = rng.choice(idx, N_WRAP, replace=False)
            if setup == "paper":
                X, tests = np.vstack([d["paper_train_harm"], btr]), {"paper": test_paper}
                y = np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN)].astype(int)
            else:
                X = np.vstack([d["rt_plain"][idx], btr, d["rt_wrap"][widx]])
                tests = {"paper": test_paper, "clean": test_clean}
                y = np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)
            for name in PAPER7:
                if any(r["seed"] == seed and r["setup"] == setup and r["classifier"] == name for r in rows):
                    continue
                r = {"seed": seed, "setup": setup, "classifier": name, "prefix": "none",
                     **fit_eval(name, X, y, seed, tests, atts)}
                rows.append(r)
                pd.DataFrame(rows).to_csv(rows_path, index=False)
                print(f"seed {seed:2d} {setup:8s} {name:24s} tau {r['tau']:.2f} paper-test F1 {r['paper_f1']:.3f} "
                      f"FPR {r['paper_fpr']:.3f}  XSTest safe flagged {r['attack_xstest_safe']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    show = df.groupby(["setup", "classifier"])[["paper_f1", "paper_recall", "paper_fpr", "attack_xstest_safe"]]
    pd.set_option("display.width", 220)
    print("\n", show.agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
