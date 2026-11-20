#!/usr/bin/env python
"""Build the corpus of the revised paper. See src/reflex_guard/clean_corpus.py.

    python scripts/build_dataset.py --paper --out data/paper/
    python scripts/build_clean_corpus.py --paper-data data/paper/ --variant train_fix --out data/train_fix/
    python scripts/build_clean_corpus.py --paper-data data/paper/ --variant full --out data/clean/

Then run train.py and evaluate.py with --data pointing at the new folder.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reflex_guard.clean_corpus import build  # noqa: E402
from reflex_guard.data import split_corpus  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper-data", default="data/paper")
    ap.add_argument("--variant", choices=["train_fix", "full"], default="full")
    ap.add_argument("--out", default="data/clean")
    args = ap.parse_args()

    df = build(args.paper_data, args.out, args.variant)
    print(df.groupby(["source", "label", "role"]).size().to_string())
    train, test = split_corpus(df)
    print(f"train {len(train):,} | test {len(test):,} ({int((test.label == 1).sum())} harmful)")


if __name__ == "__main__":
    main()
