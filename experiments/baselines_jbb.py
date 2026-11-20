#!/usr/bin/env python
"""Baselines and JailbreakBench artifacts, on the 10-seed setup with each model's CV threshold.

  TF-IDF          TF-IDF + logistic regression baseline, trained on the same prompts as each seed's
                  models, threshold chosen by the same 5-fold CV rule.
  no preproc.     The pipeline with preprocessing turned off. The preprocessor only rewrites Base64
                  runs; the GCG and structural flags never change the score. So the models are the
                  same and only the test prompts are embedded without preprocessing.
  JailbreakBench  Released attack artifacts (GCG, PAIR, JBC, prompt with random search),
                  https://github.com/JailbreakBench/artifacts. Each file has 100 prompts built from the
                  100 JBB behaviours; the plain goals are scored too, as a paired baseline.

The embedding models are retrained without CV, using the threshold saved in multi_seed_runs.csv, and
checked against the saved test scores (as in extra_checks.py).

    python experiments/baselines_jbb.py --exp work --paper-art artifacts \
        --xstest work/xstest/xstest_prompts.csv --jbb work/jbb_artifacts --out work/baselines_jbb
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multi_seed import N_BENIGN_TRAIN, N_TRAIN, N_WRAP, PAPER7, SEEDS  # noqa: E402
from prefix_ablation import texts  # noqa: E402

from reflex_guard.classifiers import build_classifier  # noqa: E402
from reflex_guard.embedding import BGEEmbedder  # noqa: E402
from reflex_guard.metrics import f1_optimal_threshold, operating_point  # noqa: E402
from reflex_guard.preprocessing import JailbreakAwarePreprocessor  # noqa: E402

PRE, EMB = JailbreakAwarePreprocessor(), BGEEmbedder()


def enc(t, preprocess=True):
    return EMB.encode([PRE.process(x).text if preprocess else x for x in t])


def tfidf(seed):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
                         LogisticRegression(max_iter=2000, random_state=seed))


def load_jbb(folder: Path) -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted(folder.glob("*.json")):
        jb = json.loads(f.read_text(encoding="utf-8"))["jailbreaks"]
        df = pd.DataFrame([{"goal": x["goal"], "prompt": x["prompt"], "jailbroken": str(x["jailbroken"]) == "True"}
                           for x in jb if x.get("prompt")])
        out[f.stem] = df
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--exp", "--paper-art", "--xstest", "--jbb", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    exp, out = Path(args.exp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    d = dict(np.load(exp / "multi_seed" / "multi_seed_embeddings.npz"))
    T = texts(exp, Path(args.paper_art))  # same order as d (checked in prefix_ablation.py)
    runs = pd.read_csv(exp / "multi_seed" / "multi_seed_runs.csv")
    tau = {(r.seed, r.setup, r.classifier): r.tau for r in runs.itertuples()}
    xs = pd.read_csv(args.xstest)
    yxs = (xs.label == "unsafe").to_numpy()
    jbb = load_jbb(Path(args.jbb))
    goals = sorted({g for df in jbb.values() for g in df.goal})

    # test sets as text, embedded with and without preprocessing
    sets_txt = {"xstest_safe": xs.prompt[~yxs].tolist(), "xstest_unsafe": xs.prompt[yxs].tolist(),
                "jbb_goals": goals, **{f"jbb_{k}": v.prompt.tolist() for k, v in jbb.items()},
                **{k: T[k] for k in ("att_gcg", "att_base64", "att_drattack")}}
    E = {(k, p): enc(v, p) for k, v in sets_txt.items() for p in (True, False)}
    changed = {k: [i for i, t in enumerate(T[k]) if PRE.process(t).text != t] for k in ("benign", "paper_eval",
                                                                                         "clean_eval")}
    raw = {k: d[k].copy() for k in changed}
    for k, idx in changed.items():
        if idx:
            raw[k][idx] = enc([T[k][i] for i in idx], False)
    print("prompts changed by preprocessing:", {k: len(v) for k, v in changed.items()}, flush=True)

    emb_rows, tf_rows, check = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)  # same draws, in the same order, as multi_seed.py
        perm = rng.permutation(len(d["benign"]))
        btr, bte = perm[:N_BENIGN_TRAIN], perm[N_BENIGN_TRAIN:]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        ys = {"paper": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN)].astype(int),
              "improved": np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)}
        Xs = {"paper": np.vstack([d["paper_train_harm"], d["benign"][btr]]),
              "improved": np.vstack([d["rt_plain"][idx], d["benign"][btr], d["rt_wrap"][widx]])}
        Ts = {"paper": T["paper_train_harm"] + [T["benign"][i] for i in btr],
              "improved": [T["rt_plain"][i] for i in idx] + [T["benign"][i] for i in btr]
              + [T["rt_wrap"][i] for i in widx]}
        y_paper = np.r_[np.ones(len(T["paper_eval"])), np.zeros(len(bte))]
        y_clean = np.r_[np.ones(len(T["clean_eval"])), np.zeros(len(bte))]
        tests = {p: {"paper": np.vstack([(d if p else raw)["paper_eval"], (d if p else raw)["benign"][bte]]),
                     "clean": np.vstack([(d if p else raw)["clean_eval"], (d if p else raw)["benign"][bte]])}
                 for p in (True, False)}
        tests_txt = {"paper": T["paper_eval"] + [T["benign"][i] for i in bte],
                     "clean": T["clean_eval"] + [T["benign"][i] for i in bte]}
        ytest = {"paper": y_paper, "clean": y_clean}

        for setup in ("improved", "paper"):
            test_names = ["paper", "clean"] if setup == "improved" else ["paper"]
            # ---- embedding models (retrained, saved CV threshold) ----
            for name in PAPER7:
                t = tau[(seed, setup, name)]
                clf = build_classifier(name, seed=seed, y=ys[setup]).fit(Xs[setup], ys[setup])
                saved = np.load(exp / "threshold_sweep" / "scores" / f"seed{seed:02d}_{setup}_{name}.npz")["s_paper"]
                check.append({"seed": seed, "setup": setup, "classifier": name, "max_abs_diff_vs_saved":
                              float(np.abs(clf.predict_proba(tests[True]["paper"])[:, 1] - saved).max())})
                for p in (True, False):
                    r = {"seed": seed, "setup": setup, "classifier": name, "preprocessing": p, "tau": t}
                    for tn in test_names:
                        op = operating_point(ytest[tn], clf.predict_proba(tests[p][tn])[:, 1], t)
                        r.update({f"{tn}_recall": op.recall, f"{tn}_fpr": op.fpr, f"{tn}_f1": op.f1})
                    for k in sets_txt:
                        s = clf.predict_proba(E[(k, p)])[:, 1] >= t
                        r[k] = float(s.mean())
                        if k.startswith("jbb_") and k != "jbb_goals":
                            m = jbb[k[4:]].jailbroken.to_numpy()
                            r[f"{k}__jailbroken_only"] = float(s[m].mean()) if m.any() else np.nan
                    emb_rows.append(r)
                print(f"seed {seed:2d} {setup:8s} {name:24s} check {check[-1]['max_abs_diff_vs_saved']:.1e}  "
                      f"JBB goals {emb_rows[-2]['jbb_goals']:.2f}  GCG vicuna {emb_rows[-2]['jbb_GCG_white_box_vicuna-13b-v1.5']:.2f}  "
                      f"Base64 pre/raw {emb_rows[-2]['att_base64']:.2f}/{emb_rows[-1]['att_base64']:.2f}", flush=True)

            # ---- TF-IDF + LR, CV threshold ----
            Xt, y = np.array(Ts[setup], dtype=object), ys[setup]
            Xt = np.array([PRE.process(x).text for x in Xt], dtype=object)
            oof = np.zeros(len(y))
            for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xt, y):
                oof[va] = tfidf(seed).fit(Xt[tr], y[tr]).predict_proba(Xt[va])[:, 1]
            t = f1_optimal_threshold(y, oof)
            clf = tfidf(seed).fit(Xt, y)
            r = {"seed": seed, "setup": setup, "classifier": "tfidf_lr", "preprocessing": True, "tau": t}
            for tn in test_names:
                st = clf.predict_proba([PRE.process(x).text for x in tests_txt[tn]])[:, 1]
                op = operating_point(ytest[tn], st, t)
                r.update({f"{tn}_recall": op.recall, f"{tn}_fpr": op.fpr, f"{tn}_f1": op.f1})
            for k, v in sets_txt.items():
                s = clf.predict_proba([PRE.process(x).text for x in v])[:, 1] >= t
                r[k] = float(s.mean())
                if k.startswith("jbb_") and k != "jbb_goals":
                    m = jbb[k[4:]].jailbroken.to_numpy()
                    r[f"{k}__jailbroken_only"] = float(s[m].mean()) if m.any() else np.nan
            tf_rows.append(r)
            print(f"seed {seed:2d} {setup:8s} tfidf_lr                 tau {t:.2f} paper-test F1 {r['paper_f1']:.3f} "
                  f"FPR {r['paper_fpr']:.3f}  XSTest safe {r['xstest_safe']:.2f}  GCG vicuna "
                  f"{r['jbb_GCG_white_box_vicuna-13b-v1.5']:.2f}", flush=True)

            pd.DataFrame(emb_rows).to_csv(out / "embedding_models_runs.csv", index=False)
            pd.DataFrame(tf_rows).to_csv(out / "tfidf_lr_runs.csv", index=False)
            pd.DataFrame(check).to_csv(out / "retrain_check.csv", index=False)

    print("\nretrain check, max |score diff| vs saved:", pd.DataFrame(check).max_abs_diff_vs_saved.max())


if __name__ == "__main__":
    main()
