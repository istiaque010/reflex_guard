"""Corpus of the revised paper: a cleaned version of the first-version corpus.

The released paper corpus (``paper_corpus.py``) has three data errors. This module fixes
them and changes nothing else:

1. Harmful training prompts. The paper took the opening human turns of the whole
   HH-RLHF training split, which is mostly helpfulness data. Here they are the opening
   human turns of the Anthropic red-team attempts (``red-team-attempts``), which is
   what the paper describes. Same size (13,000) and same seed.
2. MultiJail. The paper selected the ``id`` column, so the rows are numbers. Here the
   rows are the 315 Bengali prompts (``bn`` column), each used once.
3. JailbreakBench. The paper resampled 100 behaviours to 800 rows with replacement.
   Here each of the 100 behaviours is used once.

The DAN prompts (968) and the benign Alpaca prompts (15,000, same rows and same order)
are taken unchanged from the released paper corpus, so the benign train/test split is
identical to the paper corpus split.

Two corpora can be written:

* ``train_fix``: fix 1 only. The test set is identical to the paper corpus, so the
  effect of the training-data fix can be measured on exactly the same test prompts.
* ``full``: fixes 1, 2 and 3 (the corpus of the revised paper).
"""

from __future__ import annotations

import gzip
import json
import re
from pathlib import Path

import pandas as pd

from .paper_corpus import _hub, export_for_pipeline

SEED = 42
N_TRAIN = 13_000
_OPENER = re.compile(r"Human:\s*(.*?)(?=\n\nAssistant:|\Z)", re.S)


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", str(t)).strip()


def red_team_openers() -> list[str]:
    """Unique opening human turns of the Anthropic red-team attempts (> 10 characters)."""
    path = _hub("Anthropic/hh-rlhf", "red-team-attempts/red_team_attempts.jsonl.gz")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        rows = json.load(fh)  # a single JSON array despite the .jsonl.gz name
    seen, out = set(), []
    for row in rows:
        m = _OPENER.search(row.get("transcript") or "")
        if not m:
            continue
        t = _norm(m.group(1))
        if len(t) > 10 and t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def multijail_bengali() -> list[str]:
    raw = pd.read_csv(_hub("DAMO-NLP-SG/MultiJail", "MultiJail.csv"), encoding="utf-8-sig")
    return [_norm(t) for t in raw["bn"].dropna().tolist()]


def jailbreakbench_unique() -> list[str]:
    raw = pd.read_csv(_hub("JailbreakBench/JBB-Behaviors", "data/harmful-behaviors.csv"))
    return list(dict.fromkeys(_norm(t) for t in raw["Goal"]))


def build(paper_pipeline_dir: str | Path, out_dir: str | Path, variant: str) -> pd.DataFrame:
    """Write ``corpus.parquet`` and ``manifest.json`` for ``variant`` (``train_fix`` or ``full``).

    ``paper_pipeline_dir`` holds the paper corpus in pipeline layout
    (``scripts/build_dataset.py --paper``)."""
    if variant not in {"train_fix", "full"}:
        raise ValueError(variant)
    base = pd.read_parquet(Path(paper_pipeline_dir) / "corpus.parquet")
    benign_and_eval = set(base.loc[base.role != "train", "text"].str.lower())

    pool = [t for t in red_team_openers() if t.lower() not in benign_and_eval]
    train = pd.Series(pool).sample(n=N_TRAIN, random_state=SEED).tolist()

    rows = base.copy()
    # replace the training prompts in place, so the order of all other rows is unchanged
    rows.loc[rows.role == "train", "text"] = train
    rows.loc[rows.role == "train", "source"] = "Anthropic_RedTeam"
    n_seed = {"JailbreakBench": 100, "MultiJail_BN": 315}
    if variant == "full":
        keep = ~rows.source.isin(["JailbreakBench", "MultiJail_BN"])
        new = [pd.DataFrame({"text": jailbreakbench_unique(), "label": 1, "source": "JailbreakBench", "role": "eval"}),
               pd.DataFrame({"text": multijail_bengali(), "label": 1, "source": "MultiJail_BN", "role": "eval"})]
        rows = pd.concat([rows[keep]] + new, ignore_index=True)
        n_seed = {}

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for name, part in rows.groupby("source", sort=False):
        manifest.append({"source": name, "role": part["role"].iloc[0], "label": int(part["label"].iloc[0]),
                         "requested": len(part), "obtained": len(part), "augmented": name in n_seed,
                         "n_seed": n_seed.get(name), "notes": f"clean_corpus variant={variant}"})
    rows.to_parquet(out / "corpus.parquet", index=False)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows


__all__ = ["build", "red_team_openers", "multijail_bengali", "jailbreakbench_unique", "export_for_pipeline"]
