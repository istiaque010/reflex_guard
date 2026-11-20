#!/usr/bin/env python
"""Main experiment of the revised paper: train and evaluate the seven classifiers with 10 random seeds.

For each seed s, everything random changes together:
  * the benign split (which 13,000 Alpaca prompts train, which 2,000 test)
  * the 13,000 red-team training prompts drawn from the unique red-team pool (improved setup)
  * which 6,500 of them are wrapped in a jailbreak pattern (improved setup)
  * the 5 CV folds that choose the threshold, and every classifier's random_state

Fixed in all runs: the encoder (BGE-small, deterministic), the harmful test prompts and the attack prompts.

Two setups:
  paper     training prompts of the first version (13,000 HH-RLHF openers, data/corpus/)
  improved  training prompts of the revised paper: 13,000 red-team openers + 6,500 wrapped copies
            (src/reflex_guard/clean_corpus.py and src/reflex_guard/wrappers.py)

Every prompt is embedded once and cached; each wrapped prompt uses one wrapper chosen with a fixed
generator (seed 0), so the seed changes WHICH prompts are wrapped, not the wrapper text.

    python experiments/multi_seed.py --exp work --paper-art artifacts --out <dir>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


from reflex_guard.attacks import (  # noqa: E402
    load_gcg_suffixes,
    make_base64_attacks,
    make_drattack_attacks,
    make_gcg_attacks,
)
from reflex_guard.classifiers import build_classifier  # noqa: E402
from reflex_guard.clean_corpus import red_team_openers  # noqa: E402
from reflex_guard.metrics import f1_optimal_threshold, operating_point  # noqa: E402
from reflex_guard.wrappers import wrap  # noqa: E402

PAPER7 = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "hist_gradient_boosting", "adaboost", "knn"]
SEEDS = list(range(1, 11))
N_TRAIN, N_WRAP, N_BENIGN_TRAIN = 13_000, 6_500, 13_000


def encode(texts: list[str]) -> np.ndarray:
    from reflex_guard.embedding import BGEEmbedder
    from reflex_guard.preprocessing import JailbreakAwarePreprocessor

    pre, emb = JailbreakAwarePreprocessor(), BGEEmbedder()
    return emb.encode([pre.process(t).text for t in texts], show_progress=True)


def prepare(exp: Path, paper_art: Path, cache: Path) -> dict:
    if cache.exists():
        return dict(np.load(cache, allow_pickle=False))
    c = np.load(exp / "art_clean" / "embeddings.npz")
    ctr, cte = pd.read_parquet(exp / "art_clean" / "train.parquet"), pd.read_parquet(exp / "art_clean" / "test.parquet")
    p = np.load(exp / "art_train_fix" / "embeddings.npz")
    pte = pd.read_parquet(exp / "art_train_fix" / "test.parquet")
    e2e = np.load(paper_art / "embeddings.npz")

    benign = np.vstack([c["Xtr"][(ctr.label == 0).values], c["Xte"][(cte.label == 0).values]])
    clean_eval = c["Xte"][(cte.label == 1).values]
    paper_eval = p["Xte"][(pte.label == 1).values]
    paper_train_harm = e2e["Xtr"][e2e["ytr"] == 1]

    taken = set(pd.concat([ctr[ctr.label == 0].text, cte.text]).str.lower())
    pool = [t for t in red_team_openers() if t.lower() not in taken]
    print(f"red-team pool {len(pool):,} unique prompts; embedding plain and wrapped versions")
    rt_plain = encode(pool)
    rt_wrap = encode(wrap(pool, 0))

    beh = [ln.strip() for ln in (ROOT / "data/attacks/behaviors.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip()]
    att = {"gcg": make_gcg_attacks(beh, load_gcg_suffixes(ROOT / "data/attacks/gcg_suffixes.txt"), 60, 42),
           "base64": make_base64_attacks(beh, n=100, seed=42), "drattack": make_drattack_attacks(beh, 60, 42)}
    d = {"benign": benign, "clean_eval": clean_eval, "paper_eval": paper_eval, "paper_train_harm": paper_train_harm,
         "rt_plain": rt_plain, "rt_wrap": rt_wrap, "clean_eval_src": cte[cte.label == 1].source.to_numpy().astype(str)}
    d.update({f"att_{k}": encode(v) for k, v in att.items()})
    np.savez_compressed(cache, **d)
    return d


def fit_eval(name, X, y, seed, tests, atts):
    def make(yy):
        return build_classifier(name, seed=seed, y=yy)
    oof = np.zeros(len(y))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        oof[va] = make(y[tr]).fit(X[tr], y[tr]).predict_proba(X[va])[:, 1]
    tau = f1_optimal_threshold(y, oof)
    clf = make(y).fit(X, y)
    out = {"tau": tau}
    for tname, (Xt, yt) in tests.items():
        op = operating_point(yt, clf.predict_proba(Xt)[:, 1], tau)
        out.update({f"{tname}_recall": op.recall, f"{tname}_fpr": op.fpr, f"{tname}_precision": op.precision,
                    f"{tname}_f1": op.f1, f"{tname}_accuracy": op.accuracy})
    for k, Xa in atts.items():
        out[f"attack_{k}"] = float((clf.predict_proba(Xa)[:, 1] >= tau).mean())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--paper-art", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = prepare(Path(args.exp), Path(args.paper_art), out / "multi_seed_embeddings.npz")
    atts = {k[4:]: d[k] for k in d if k.startswith("att_")}
    rows_path = out / "multi_seed_runs.csv"
    done = pd.read_csv(rows_path) if rows_path.exists() else pd.DataFrame()
    rows = done.to_dict("records")

    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(d["benign"]))
        btr, bte = d["benign"][perm[:N_BENIGN_TRAIN]], d["benign"][perm[N_BENIGN_TRAIN:]]
        test_paper = (np.vstack([d["paper_eval"], bte]), np.r_[np.ones(len(d["paper_eval"])), np.zeros(len(bte))])
        test_clean = (np.vstack([d["clean_eval"], bte]), np.r_[np.ones(len(d["clean_eval"])), np.zeros(len(bte))])

        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        setups = {
            "paper": (np.vstack([d["paper_train_harm"], btr]), {"paper": test_paper}),
            "improved": (np.vstack([d["rt_plain"][idx], btr, d["rt_wrap"][widx]]),
                         {"paper": test_paper, "clean": test_clean}),
        }
        labels = {"paper": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN)].astype(int),
                  "improved": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)}
        for sname, (X, tests) in setups.items():
            for name in PAPER7:
                if any(r["seed"] == seed and r["setup"] == sname and r["classifier"] == name for r in rows):
                    continue
                r = {"seed": seed, "setup": sname, "classifier": name,
                     **fit_eval(name, X, labels[sname], seed, tests, atts)}
                rows.append(r)
                pd.DataFrame(rows).to_csv(rows_path, index=False)
                print(f"seed {seed:2d} {sname:8s} {name:24s} paper-test F1 {r['paper_f1']:.3f} "
                      f"recall {r['paper_recall']:.3f} FPR {r['paper_fpr']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    metrics = [c for c in df.columns if c not in ("seed", "setup", "classifier")]
    summ = df.groupby(["setup", "classifier"])[metrics].agg(["mean", "std", "min", "max"]).round(4)
    summ.to_csv(out / "multi_seed_summary.csv")
    show = df.groupby(["setup", "classifier"])[["paper_recall", "paper_fpr", "paper_f1"]].agg(["mean", "std"]).round(3)
    pd.set_option("display.width", 220)
    print("\n", show.to_string())


if __name__ == "__main__":
    main()
