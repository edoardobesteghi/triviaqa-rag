# Main 5k QLoRA comparison: completed and audited

Completed 9 November 2026. Edoardo Besteghi and Luka Sagolj, ATNLP.

The 5k adapter reaches **84.91 EM / 88.00 F1** under RAG on the 318 course-test
questions. The base model scores **78.93 / 84.92**; the historical 1k adapter
scores **84.91 / 88.27**. The 5k run improves over the base on this comparison,
but provides no measured RAG advantage over the 1k adapter. Its closed-book
scores are lower than both comparison versions.

## Protocol and completed execution

The fixed model is `Qwen/Qwen3-4B-Instruct-2507`, revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, with NF4 double quantization,
FP16 compute and LoRA rank 16 / alpha 32 / dropout 0.05 on the attention and MLP
projection layers. The main run uses 5,000 unique original-training questions,
seed 42, one epoch, microbatch 1 and accumulation 8. All **625 attempted updates
succeeded; zero were skipped**.

Each main training context contains one lexical-alias support passage and one
to four distinct BM25 alias-negative distractors, with deterministic support
placement after tokenizer fitting. This is a training-only lexical construction.
The historical 1k adapter used natural top-five BM25 contexts. See the
[main protocol](COLAB_MAIN_5K.md) and [Kaggle continuation](KAGGLE_RESUME_590.md).

The three versions use exactly the same 318 frozen question IDs and prompts in
closed-book, query-only BM25 RAG and gold-guided oracle conditions. Greedy
decoding allows at most 24 new tokens. The final matrix contains **2,862 unique
prediction rows**, with zero recorded evaluation error events. Retrieval is
over the question-associated supplied documents, rather than a global corpus.
The oracle uses gold answer aliases to choose evidence and is an analysis
condition, not a deployable retrieval method.

## Full course-test results

| Version | Condition | EM (%) | F1 (%) |
|---|---|---:|---:|
| base | closed_book | 41.51 | 47.86 |
| base | rag | 78.93 | 84.92 |
| base | oracle | 83.96 | 89.58 |
| pilot_1k | closed_book | 44.34 | 49.43 |
| pilot_1k | rag | 84.91 | 88.27 |
| pilot_1k | oracle | 88.68 | 91.73 |
| main_5k | closed_book | 39.31 | 44.22 |
| main_5k | rag | 84.91 | 88.00 |
| main_5k | oracle | 87.11 | 91.00 |

Scores use the frozen answer-independent cleaner and official TriviaQA scorer.
The [machine-readable metrics](../../../results/colab-main-2026-11-08/main-audit/metrics.csv)
and [audit](../../../results/colab-main-2026-11-08/main-audit/audit.md)
retain the unrounded values and per-question evidence.

## Paired comparisons

| RAG comparison (later minus earlier) | EM delta (pp) | Paired 95% CI | F1 delta (pp) | Paired 95% CI |
|---|---:|---:|---:|---:|
| 1k minus base | +5.97 | [+2.20, +10.06] | +3.35 | [+0.64, +6.23] |
| 5k minus base | +5.97 | [+1.57, +10.39] | +3.08 | [+0.04, +6.43] |
| 5k minus 1k | +0.00 | [-3.14, +3.14] | -0.27 | [-2.82, +2.17] |


Intervals use 2,000 paired question bootstrap resamples, seed 20261108. The
primary endpoint is RAG EM. For 5k versus base, 35 questions become exact matches
and 16 lose exact-match correctness; 235 are correct under both and 32 under
neither. For 5k versus 1k, 13 are gained and 13 lost. These counts explain why the
two trained versions tie in aggregate EM while changing individual answers.

The RAG EM interval for 5k versus 1k spans zero, and the F1 point difference is
-0.27pp. This run supplies no evidence that the larger recipe is better than the
1k recipe. The recipes also differ in context construction, so this comparison
cannot isolate a training-set-size effect.

## Retrieval and context-conditioned QA

Using only the dataset's `NormalizedAliases`, as specified for retrieval in the course brief, Recall@1/5/10 is **67.92% / 91.19% / 94.03%** (216, 290 and 299 of 318). The archived Qwen3 diagnostic also accepts normalized human answers and yields **68.87% / 91.51% / 94.34%** (219, 291 and 300). The reader received the same BM25 texts under both calculations. One supplied RAG context changes subgroup.

| RAG version | Normalized alias present (290), EM / F1 (%) | Normalized alias absent (28), EM / F1 (%) |
|---|---:|---:|
| base | 84.14 / 89.66 | 25.00 / 35.84 |
| pilot_1k | 88.97 / 92.66 | 42.86 / 42.86 |
| main_5k | 90.00 / 93.04 | 32.14 / 35.79 |

Reproduce the strict grouping and rescore all three sets of RAG answers with `python3 scripts/audit_course_alias_recall.py`. The command reads the published bundle and saved predictions. The table below reproduces the historical diagnostic under its broader definition.

| RAG version | Accepted string present (291), EM / F1 (%) | Accepted string absent (27), EM / F1 (%) |
|---|---:|---:|
| base | 83.85 / 89.40 | 25.93 / 36.64 |
| pilot_1k | 89.00 / 92.68 | 40.74 / 40.74 |
| main_5k | 90.03 / 93.06 | 29.63 / 33.42 |


Alias occurrence is a weak lexical screen, not a human judgment of evidence
sufficiency. An alias-absent answer can still be correct through model knowledge,
and an alias-present passage can still be unhelpful. These are descriptive
subgroups, not evidence that a causal reasoning mechanism has been identified.

## Runtime and measured cost

Colab produced the native checkpoint 590. Kaggle resumed that same run and
completed the final 35 updates on one visible Tesla T4. The migration records
original Colab `torch 2.14.1+cu130` and actual Kaggle `torch 2.11.0+cu130`,
CUDA 13.0, Python 3.13.16. The remaining 35-step Trainer segment took about
**1,272 seconds (21.2 minutes)**. This is not the total cost of training on 5,000
examples across the earlier Colab sessions.

| Version | Generation seconds (all 954 rows) | Input tokens | Generated tokens | Maximum recorded evaluation GiB |
|---|---:|---:|---:|---:|
| base | 1091.27 | 748771 | 5091 | 4.76 |
| pilot_1k | 1267.73 | 748771 | 3954 | 4.76 |
| main_5k | 1271.97 | 748771 | 4032 | 4.76 |


Times sum the recorded generation calls. They omit model loading, checkpoint
transfer and other wall-clock overhead. Evaluation peak memory is reported
above; it is not a measurement of peak training memory. Full per-condition
cost fields are in the metrics CSV.

## Verification and artifacts

The independent compact audit passed with `--migration-mode`: complete 9 x 318
coverage, frozen identity, checkpoint/completion metadata, official rescoring,
paired transitions, bootstrap intervals, retrieval and recorded costs were
recomputed from raw evidence. Its 23 focused regression tests also passed after
correcting a mode-specific export-scope label: Colab expects binary state on
Drive, while Kaggle stores that state separately. The original result ZIP was
not edited or recompressed.

A separate local verification rehashed all 62 native-archive manifest files,
checked retained checkpoints 620/625 and matched all 43 shared compact files.
[Native verification metadata](../../../results/colab-main-2026-11-08/native-recovery-verification.json)
contains the hashes. This verifies stored bytes and metadata; it does not claim
local optimizer/scaler tensor deserialization, a fresh-VM resume from the final
archive or bitwise equivalence across Colab and Kaggle. The 991 MB binary archive
is kept locally and excluded from GitHub.

- [Original compact ZIP](../../../results/colab-main-2026-11-08/exports/triviaqa-main-compact-results.zip):
  502,266 bytes, SHA256
  `78ef31fd86a3be4c866da5c3a03a7b642c5f9e83605d0e8cabd4fe7d1a261ee6`.
- Frozen input SHA256:
  `aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b`.
- Run fingerprint:
  `d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0`.
- Official scorer SHA256:
  `51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682`.

## Interpretation limits and remaining deliverables

The 318-question course test was historically inspected and is reused. The
intervals describe question-level evaluation uncertainty for one saved model
per version; they do not measure training-seed variability or provide untouched
confirmation. The pilot/main context-recipe confound, one training seed,
question-associated corpus and lexical evidence proxy limit generalization.
No SOTA claim or test-driven retuning follows from these results.

The [project report](../../report/project-report.pdf) presents the matched comparison alongside the historical local baseline. The [Kev study](../04-kev-development/README.md) uses a different reader and 30 development questions and has its own accuracy and cost comparisons.
