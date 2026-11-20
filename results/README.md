# Results

## `paper_tables/`: results as reported in the revised article

These files hold the numbers printed in the revised manuscript, converted from its tables.
Unless noted, values are the mean (and SD) over seeds 1 to 10, with each classifier at the
threshold chosen by 5-fold cross-validation on the training data.

| File | Article | Content | Backed by |
|---|---|---|---|
| `table4_heldout.csv` | Table 4 | Held-out performance of the seven classifiers and the TF-IDF baseline on the 3,383 test prompts, with RES and RES_J from the GPU latency of Table 6 | `experiments/multi_seed_runs.csv`, `experiments/tfidf_lr_runs.csv` |
| `table5_attacks.csv` | Table 5 | KNN recall on the 2,185 attack prompts built from 115 behaviors, and the range of the other six classifiers | `experiments/attack_runs.csv` |
| `table6_latency_t4_gpu.csv` | Table 6 | End-to-end latency over 100 prompts on an NVIDIA Tesla T4 GPU, batch size 1 | first-version run |
| `table7_knn_neighbours.csv` | Table 7 | KNN at each number of harmful neighbours (threshold range) | `experiments/knn_thresholds.csv` |
| `table8_latency_cpu.csv` | Table 8 | End-to-end CPU latency over 3,000 requests (all threads and two threads), with a 95% bootstrap interval for P99 | `cpu_latency/` |
| `table9_recall_per_source.csv` | Table 9 | KNN recall for each harmful test source | `experiments/per_source_runs.csv` |
| `table10_jailbreakbench.csv` | Table 10 | Recall on the attack prompts released by JailbreakBench, KNN and TF-IDF + LR | `experiments/jbb_artifacts_knn_runs.csv`, `experiments/tfidf_lr_runs.csv`, `experiments/plain_goals.csv` |
| `table11_ablation.csv` | Table 11 | Effect of the training data, the `query:` prefix and the Base64 decoder (KNN) | `experiments/multi_seed_runs.csv`, `experiments/prefix_ablation_runs.csv`, `experiments/decoder_ablation.csv` |

`first_version/` keeps Tables 4, 5 and 7 of the first version of the paper (HistGradientBoosting
at tau = 0.25). Those runs used the first-version corpus on Google Colab; their trained classifiers
and raw outputs were not preserved.

The latency tables (6 and 8) were measured with the classifiers of the first version. The
embedding step dominates the latency and is the same in both versions.

## `experiments/`: per-seed results of the revised paper

One row per seed (and classifier) unless noted. Written by the scripts in `experiments/`.

| File | Content |
|---|---|
| `multi_seed_runs.csv` | Threshold and test metrics of the seven classifiers (improved setup) and of KNN with the first-version training prompts (paper setup). `clean_*` columns: revised test set (3,383 prompts). `paper_*` columns: first-version test set (2,568 harmful, 2,000 benign) |
| `tfidf_lr_runs.csv` | TF-IDF + logistic regression baseline: revised test set and JailbreakBench artifacts |
| `attack_prompts.csv` | The 2,300 prompts of Table 5 (2,185 attacks and the 115 plain behaviors) |
| `attack_runs.csv` | Recall of each classifier on each attack family |
| `knn_thresholds.csv` | Table 7 |
| `per_source_runs.csv` | Recall per harmful test source |
| `jbb_artifacts_knn_runs.csv` | KNN recall on each JailbreakBench artifact file |
| `plain_goals.csv` | KNN and TF-IDF + LR on the 100 JailbreakBench behaviors with no attack |
| `prefix_ablation_runs.csv` | The seven classifiers without the `query:` prefix (first-version test set); the values with the prefix are in `multi_seed_runs.csv` |
| `decoder_ablation.csv` | KNN recall on the 345 Base64 attacks with and without the decoder |
| `xstest_unsafe_runs.csv` | KNN on the 200 unsafe XSTest prompts |

## `figures/`: figures of the revised article

| File | Article | Content |
|---|---|---|
| `precision_prevalence_10seed.pdf` / `.png` | Fig. 5 | Precision of blocked prompts versus harmful-prompt prevalence, from each classifier's mean recall and FPR |
| `knn_votes_10seed.pdf` / `.png` | Fig. 6 | Number of harmful neighbours among KNN's 5 nearest training prompts, for benign, harmful and attack prompts |

## `cpu_latency/`: raw output behind Table 8

`latency_cpu_local.json` is the unedited output of `scripts/cpu_latency.py` on the machine
named in its `_hardware` entry (Intel Core Ultra 7 270K Plus, 64 GB RAM, no GPU). It
contains per-run means and P99 values, the pooled statistics, the P99 bootstrap interval,
the breakdown by input length, and the embedding-only cost. Latency depends on hardware,
so a rerun on another machine will give different numbers.
