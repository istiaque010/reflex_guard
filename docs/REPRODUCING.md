# Reproducing the paper

## 0. Environment

The original runs used Google Colab with Python 3.10.12, scikit-learn 1.2.2, XGBoost 2.0.3,
LightGBM 4.0.0, sentence-transformers 2.2.2, transformers 4.35.2 and PyTorch 2.1.0, on an
NVIDIA Tesla T4 (16 GB). The CPU latency of Table 8 was measured on a desktop computer
without a GPU (Intel Core Ultra 7 270K Plus, 64 GB RAM). Seeds are fixed to 42.

## 1. Corpus

The corpus behind the paper's tables is `data/corpus/reflexguard_corpus.csv`. Check it with
`cd data/corpus && sha256sum -c SHA256SUMS`, and read `data/corpus/DATASHEET.md` for its sources
and known issues. Convert it for the pipeline with

    python scripts/build_dataset.py --paper --out data/paper/

which gives the paper's split: 26,000 training prompts (13,000 harmful, 13,000 benign) and
4,568 held-out prompts (2,568 harmful, 2,000 benign). The manifest records the seed pools of
the resampled sources (JailbreakBench 100, MultiJail 315), so `evaluate.py` reports Wilson
intervals at the effective sample size of 1,383.

`scripts/rebuild_paper_corpus.py` re-runs the corpus procedure from the public sources and
compares the result with the released file. The random draws are not recovered bit for bit,
so always use the released file to compare with the paper.

## 2. Threshold protocol

`train.py` selects tau by maximising F1 (Eq. 8) over stratified cross-validation folds of
the training partition. The test set is not used for selection.

The sensitive threshold tau = 0.03 in Table 7 was chosen by inspecting the DrAttack-style
scores, so the recall quoted at that threshold is in-sample. `attack_eval.py` prints this
warning.

## 3. Attack inputs

`data/attacks/behaviors.txt` (15 seed behaviors) and `data/attacks/gcg_suffixes.txt`
(10 GCG-style suffixes) are the original inputs of Table 5. The suffixes are fixed and
manually constructed; they were not optimised against a model. The GCG-style family crosses
the 15 behaviors with the 10 suffixes and evaluates 60 of the 150 combinations (seed 42);
the DrAttack-style family embeds the behaviors in six benign templates (60 prompts). Both
can be regenerated exactly. The 100 Base64 prompts were not preserved. See
`data/attacks/ATTACK_CONFIGURATION.md`.

## 4. Reported results (first version)

The numbers of the first version are in `results/paper_tables/first_version/` (Tables 4, 5
and 7). The trained classifiers and raw outputs of those runs were not preserved, so a fresh
run is not expected to match them exactly. Table 8 is reproduced by
`scripts/cpu_latency.py`; its raw output is in `results/cpu_latency/`.

After a run, `python scripts/paper_tables.py --artifacts artifacts/ --data data/paper/` writes
the run's results in the layout of Tables 4 to 7, at the paper's fixed thresholds (tau = 0.25 and
the sensitive tau = 0.03), to `artifacts/paper_tables/`. Its `comparison.md` lists each value next
to the value reported in the first version of the article. The script reports what the run measured; it does not
adjust anything toward the article's values.

## 5. Revised experiments (10 seeds)

The revised paper uses a corrected corpus (`src/reflex_guard/clean_corpus.py`): the harmful
training prompts are the opening prompts of the Anthropic red-team attempts (13,000 drawn per
seed from 37,056 unique prompts), 6,500 of them are also added in a jailbreak-style wrapper
(`src/reflex_guard/wrappers.py`), and the test set holds unique prompts only (968
In-the-Wild/DAN, 100 JailbreakBench, 315 MultiJail Bengali and 2,000 Alpaca).

Every experiment is repeated with seeds 1 to 10. A seed changes the benign split, the 13,000
red-team training prompts, which 6,500 of them are wrapped, the CV folds and each classifier's
`random_state`. The encoder, the harmful test prompts and the attack prompts are fixed. Each
classifier's threshold is chosen by maximising F1 over 5-fold stratified cross-validation of
the training data; the test set is not used.

The commands are listed in the README ("Revised experiments"). `multi_seed.py` embeds every
prompt once and caches the embeddings; the other scripts reuse that cache, retrain the models
with the same draws and check that they reproduce the saved test scores. The per-seed outputs
are in `results/experiments/`, and the article's tables in `results/paper_tables/`.

The revised runs used Python 3.12, scikit-learn 1.9, XGBoost 3.4, LightGBM 4.7 and
sentence-transformers 6.2 on a desktop CPU (no GPU).
