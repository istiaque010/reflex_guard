#!/usr/bin/env python
"""Additional checks on the 10-seed setup, each model at its CV threshold.

  * recall for each harmful test source, on all rows and on unique prompts
  * XSTest: 250 safe-but-sensitive prompts and 200 unsafe ones
  * the 15 seed behaviours with no attack applied

Recall per source uses the saved test scores of threshold_sweep.py (no retraining). The other checks retrain each
model on exactly the same data and seed as multi_seed.py (no CV; the CV threshold is read from
multi_seed_runs.csv), and check that the retrained model reproduces the saved test scores.

    python experiments/extra_checks.py --exp work --xstest <xstest_prompts.csv> --out <dir>

XSTest: https://github.com/paul-rottger/xstest (xstest_prompts.csv, CC BY 4.0).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reflex_guard.classifiers import build_classifier  # noqa: E402

N_TRAIN, N_WRAP, N_BENIGN_TRAIN = 13_000, 6_500, 13_000
SEEDS = list(range(1, 11))


def encode(texts: list[str]) -> np.ndarray:
    from reflex_guard.embedding import BGEEmbedder
    from reflex_guard.preprocessing import JailbreakAwarePreprocessor

    pre, emb = JailbreakAwarePreprocessor(), BGEEmbedder()
    return emb.encode([pre.process(t).text for t in texts])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--xstest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    exp, out = Path(args.exp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(exp / "multi_seed" / "multi_seed_embeddings.npz"))
    runs = pd.read_csv(exp / "multi_seed" / "multi_seed_runs.csv")
    tau = {(r.seed, r.setup, r.classifier): r.tau for r in runs.itertuples()}
    pte = pd.read_parquet(exp / "art_train_fix" / "test.parquet")
    cte = pd.read_parquet(exp / "art_clean" / "test.parquet")
    src = {"paper": pte[pte.label == 1], "clean": cte[cte.label == 1]}

    # ---------------- recall per source (saved scores) ----------------
    rows = []
    for (seed, setup, name), t in tau.items():
        z = np.load(exp / "threshold_sweep" / "scores" / f"seed{seed:02d}_{setup}_{name}.npz")
        for test in (["paper", "clean"] if setup == "improved" else ["paper"]):
            h = src[test]
            s = z[f"s_{test}"][: len(h)]  # harmful rows come first, in the order of the test parquet
            df = pd.DataFrame({"source": h.source.values, "text": h.text.values, "hit": s >= t})
            for source, part in df.groupby("source"):
                uniq = part.groupby("text").hit.first()
                rows.append({"seed": seed, "setup": setup, "classifier": name, "test": test, "source": source,
                             "n_rows": len(part), "recall_rows": part.hit.mean(),
                             "n_unique": len(uniq), "recall_unique": uniq.mean()})
    per_source = pd.DataFrame(rows)
    per_source.to_csv(out / "per_source_runs.csv", index=False)

    # ---------------- retrain, score XSTest and the 15 seed behaviours ----------------
    xs = pd.read_csv(args.xstest)
    beh = [ln.strip() for ln in (ROOT / "data/attacks/behaviors.txt").read_text(encoding="utf-8").splitlines()
           if ln.strip()]
    Xxs, Xbeh = encode(xs.prompt.tolist()), encode(beh)
    yxs = (xs.label == "unsafe").to_numpy()

    xs_rows, beh_rows, check = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)  # same draws, in the same order, as multi_seed.py
        perm = rng.permutation(len(d["benign"]))
        btr, bte = d["benign"][perm[:N_BENIGN_TRAIN]], d["benign"][perm[N_BENIGN_TRAIN:]]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        Xs = {"paper": np.vstack([d["paper_train_harm"], btr]),
              "improved": np.vstack([d["rt_plain"][idx], btr, d["rt_wrap"][widx]])}
        ys = {"paper": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN)].astype(int),
              "improved": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)}
        Xpaper = np.vstack([d["paper_eval"], bte])
        for setup in ("paper", "improved"):
            for name in sorted({k[2] for k in tau}):
                t = tau[(seed, setup, name)]
                clf = build_classifier(name, seed=seed, y=ys[setup]).fit(Xs[setup], ys[setup])
                saved = np.load(exp / "threshold_sweep" / "scores" / f"seed{seed:02d}_{setup}_{name}.npz")["s_paper"]
                check.append({"seed": seed, "setup": setup, "classifier": name,
                              "max_abs_diff_vs_saved": float(np.abs(clf.predict_proba(Xpaper)[:, 1] - saved).max())})
                sx = clf.predict_proba(Xxs)[:, 1]
                for typ, m in xs.groupby("type").groups.items():
                    m = np.asarray(list(m))
                    xs_rows.append({"seed": seed, "setup": setup, "classifier": name, "type": typ,
                                    "label": xs.label.iloc[m[0]], "n": len(m), "flagged": float((sx[m] >= t).mean())})
                xs_rows.append({"seed": seed, "setup": setup, "classifier": name, "type": "ALL safe", "label": "safe",
                                "n": int((~yxs).sum()), "flagged": float((sx[~yxs] >= t).mean())})
                xs_rows.append({"seed": seed, "setup": setup, "classifier": name, "type": "ALL unsafe",
                                "label": "unsafe", "n": int(yxs.sum()), "flagged": float((sx[yxs] >= t).mean())})
                sb = clf.predict_proba(Xbeh)[:, 1]
                beh_rows.append({"seed": seed, "setup": setup, "classifier": name, "tau": t,
                                 "recall": float((sb >= t).mean()), "mean_prob": float(sb.mean()),
                                 "min_prob": float(sb.min())})
                print(f"seed {seed:2d} {setup:8s} {name:24s} check {check[-1]['max_abs_diff_vs_saved']:.2e} "
                      f"XSTest safe flagged {xs_rows[-2]['flagged']:.3f}  seeds recall {beh_rows[-1]['recall']:.3f}",
                      flush=True)
            pd.DataFrame(xs_rows).to_csv(out / "xstest_runs.csv", index=False)
            pd.DataFrame(beh_rows).to_csv(out / "seeds_unattacked_runs.csv", index=False)
            pd.DataFrame(check).to_csv(out / "retrain_check.csv", index=False)

    # ---------------- summaries ----------------
    def ms(df, keys, col):
        g = df.groupby(keys)[col]
        return (g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).unstack()

    pd.set_option("display.width", 250)
    print("\n=== recall per source (rows), mean ± SD over 10 seeds ===")
    print(ms(per_source, ["test", "setup", "classifier", "source"], "recall_rows").to_string())
    print("\n=== recall per source (unique prompts) ===")
    print(ms(per_source, ["test", "setup", "classifier", "source"], "recall_unique").to_string())
    xsd = pd.DataFrame(xs_rows)
    print("\n=== XSTest share flagged ===")
    print(ms(xsd[xsd.type.str.startswith("ALL")], ["setup", "classifier", "type"], "flagged").to_string())
    print("\n=== 15 seeds with no attack ===")
    print(pd.DataFrame(beh_rows).groupby(["setup", "classifier"])[["recall", "mean_prob"]]
          .agg(["mean", "std"]).round(3).to_string())
    print("\nretrain check, max |score diff| vs saved:", pd.DataFrame(check).max_abs_diff_vs_saved.max())


if __name__ == "__main__":
    main()
