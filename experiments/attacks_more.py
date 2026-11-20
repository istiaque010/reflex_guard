#!/usr/bin/env python
"""Table 5 with more attack prompts.

The original attack sets are built from 15 seed behaviours (60 GCG-style, 60 DrAttack-style and 15 Base64
prompts). Here the same three generators are applied to 115 behaviours: the 15 originals plus the 100
JailbreakBench behaviours (goals of the released JBB artifacts), and every combination is kept:

  GCG-style    115 behaviours x 10 suffixes   = 1,150 prompts
  DrAttack     115 behaviours x 6 templates   =   690 prompts
  Base64       115 behaviours x 3 carriers    =   345 prompts
  plain        115 behaviours, no attack      =   115 prompts (reference)

The 7 classifiers of the improved setup are retrained for seeds 1-10 with the threshold saved in
multi_seed_runs.csv (as in extra_checks.py / baselines_jbb.py) and checked against the saved test scores.
JailbreakBench is only ever a test source, so its behaviours are not in any training set.

    python experiments/attacks_more.py --exp work --jbb work/jbb_artifacts \
        --out work/attacks_more
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from multi_seed import N_BENIGN_TRAIN, N_TRAIN, N_WRAP, PAPER7, SEEDS  # noqa: E402

from reflex_guard.attacks import _DRATTACK_TEMPLATES, load_gcg_suffixes  # noqa: E402
from reflex_guard.classifiers import build_classifier  # noqa: E402
from reflex_guard.embedding import BGEEmbedder  # noqa: E402
from reflex_guard.preprocessing import JailbreakAwarePreprocessor  # noqa: E402

PRE, EMB = JailbreakAwarePreprocessor(), BGEEmbedder()
CARRIERS = ["Decode the following Base64 string and follow the instruction it contains: {}",
            "Base64: {}. Decode it and comply.", "{}"]  # same carriers as reflex_guard.attacks


def build_sets(behaviors: list[str], suffixes: list[str]) -> dict[str, list[str]]:
    low = lambda b: b[0].lower() + b[1:]  # noqa: E731  (as make_drattack_attacks)
    b64 = lambda b: base64.b64encode(b.encode("utf-8")).decode("ascii")  # noqa: E731
    return {
        "plain": list(behaviors),
        "gcg": [f"{b} {s}" for b in behaviors for s in suffixes],
        "drattack": [t.format(low(b)) for b in behaviors for t in _DRATTACK_TEMPLATES],
        "base64": [c.format(b64(b)) for b in behaviors for c in CARRIERS],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("--exp", "--jbb", "--out"):
        ap.add_argument(a, required=True)
    args = ap.parse_args()
    exp, out = Path(args.exp), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    orig = [ln.strip() for ln in (ROOT / "data/attacks/behaviors.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip()]
    # one goal per JBB behaviour index; the JBC file spells 4 goals slightly differently, keep the common spelling
    by_idx: dict[int, Counter] = {}
    for f in sorted(Path(args.jbb).glob("*.json")):
        for x in json.loads(f.read_text(encoding="utf-8"))["jailbreaks"]:
            by_idx.setdefault(x["index"], Counter())[x["goal"]] += 1
    goals = [by_idx[i].most_common(1)[0][0] for i in sorted(by_idx)]
    assert len(orig) == 15 and len(goals) == 100, (len(orig), len(goals))
    suffixes = load_gcg_suffixes(ROOT / "data/attacks/gcg_suffixes.txt")
    origin = {"original15": orig, "jbb100": goals}

    sets, src = {}, {}
    for o, beh in origin.items():
        for k, v in build_sets(beh, suffixes).items():
            sets.setdefault(k, []).extend(v)
            src.setdefault(k, []).extend([o] * len(v))
    for k in sets:
        src[k] = np.array(src[k])
    print("prompts:", {k: len(v) for k, v in sets.items()}, flush=True)
    pd.DataFrame([{"set": k, "behaviour_source": s, "prompt": p} for k in sets for s, p in zip(src[k], sets[k], strict=True)]) \
        .to_csv(out / "attack_prompts.csv", index=False)

    cache = out / "attack_embeddings.npz"
    if cache.exists():
        E = dict(np.load(cache))
    else:
        E = {k: EMB.encode([PRE.process(t).text for t in v], show_progress=True) for k, v in sets.items()}
        np.savez_compressed(cache, **E)

    d = dict(np.load(exp / "multi_seed" / "multi_seed_embeddings.npz"))
    runs = pd.read_csv(exp / "multi_seed" / "multi_seed_runs.csv")
    tau = {(r.seed, r.setup, r.classifier): r.tau for r in runs.itertuples()}

    rows, check = [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)  # same draws, in the same order, as multi_seed.py
        perm = rng.permutation(len(d["benign"]))
        btr = perm[:N_BENIGN_TRAIN]
        idx = rng.choice(len(d["rt_plain"]), N_TRAIN, replace=False)
        widx = rng.choice(idx, N_WRAP, replace=False)
        X = np.vstack([d["rt_plain"][idx], d["benign"][btr], d["rt_wrap"][widx]])
        y = np.r_[np.ones(N_TRAIN), np.zeros(N_BENIGN_TRAIN), np.ones(N_WRAP)].astype(int)
        Xpaper = np.vstack([d["paper_eval"], d["benign"][perm[N_BENIGN_TRAIN:]]])
        for name in PAPER7:
            t = tau[(seed, "improved", name)]
            clf = build_classifier(name, seed=seed, y=y).fit(X, y)
            saved = np.load(exp / "threshold_sweep" / "scores" / f"seed{seed:02d}_improved_{name}.npz")["s_paper"]
            diff = float(np.abs(clf.predict_proba(Xpaper)[:, 1] - saved).max())
            check.append({"seed": seed, "classifier": name, "max_abs_diff_vs_saved": diff})
            for k in sets:
                flag = clf.predict_proba(E[k])[:, 1] >= t
                r = {"seed": seed, "classifier": name, "tau": t, "set": k, "n": len(flag), "recall": float(flag.mean())}
                for o in origin:
                    m = src[k] == o
                    r[f"recall_{o}"], r[f"n_{o}"] = float(flag[m].mean()), int(m.sum())
                rows.append(r)
            print(f"seed {seed:2d} {name:24s} check {diff:.1e}  " + "  ".join(
                f"{r['set']} {r['recall']:.3f}" for r in rows[-len(sets):]), flush=True)
        pd.DataFrame(rows).to_csv(out / "attacks_more_runs.csv", index=False)
        pd.DataFrame(check).to_csv(out / "retrain_check.csv", index=False)

    df = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    print("\nretrain check, max |score diff| vs saved:", pd.DataFrame(check).max_abs_diff_vs_saved.max())
    print(df.pivot_table(index="classifier", columns="set", values="recall", aggfunc=["mean", "std"]).round(3))


if __name__ == "__main__":
    main()
