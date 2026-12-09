# Kev semantic evidence tests

Completed on 11 November 2026. After the three option-order tests, this phase
tested three different uses of Kev rather than additional permutations of the
same action question. All methods, instructions and the 0.5 routing threshold
were fixed before inference. Every result is reported.

The same already exposed 30 development questions, frozen BM25 top-five pool,
Qwen2.5-1.5B 4-bit generator, short-answer prompt and greedy decoding were used.
Both fixed baselines were generated again and exactly reproduced their earlier
answers and prompts. The 318-question test was not loaded. No model was trained.

## Methods

1. **Binary evidence sufficiency.** Ask whether the passages explicitly contain
   enough information to answer the exact question. Use the official Kev `noul`
   binary probability. At p(yes) >= 0.5, generate; otherwise expand from two to
   at most five passages once. Reject again after expansion means abstain.
2. **Candidate verification.** First generate an answer from two passages. Ask
   Kev whether that candidate directly answers the precise question and is
   supported by the passages. Reject means expand and generate/check again once;
   a second rejection means abstain. All rejected candidate generation is counted.
3. **Passage ranking.** Ask the binary support question independently for each
   passage in the frozen top-five pool. Select the two highest probabilities,
   break ties using BM25 rank, and retain their original relative order in the
   final prompt. This reads all five passages in the controller and generates
   from two. It is a reranker, not cheaper retrieval.

Controller requests contain only the question, passage text/IDs/titles and, for
verification, the model-generated candidate. No gold answer, alias, correctness,
oracle selection or diagnostic label is supplied. The 0.5 threshold is a preset
binary decision rule; these experiments do not establish RAG-domain calibration.

The same released Kev-0.8B checkpoint and pinned official MLX serving code are
used throughout. The `noul` API returns p(true); full requests/responses and
token usage are saved. The deterministic application enforces action budgets.
No hosted service, paid setup, dependency upgrade or new weight download was used.

## QA results

Official TriviaQA scores, all 30 questions in every denominator:

| Method | Exact matches | EM (%) | F1 (%) | Abstentions | Expansions | Seconds/question |
|---|---:|---:|---:|---:|---:|---:|
| Fixed BM25 top-2 | 11/30 | 36.67 | 46.67 | 0 | 0 | 0.335 |
| Fixed BM25 top-5 | 15/30 | 50.00 | 59.44 | 0 | 0 | 0.630 |
| Binary sufficiency | 10/30 | 33.33 | 41.67 | 9 | 13 | 0.561 |
| Candidate verification | 12/30 | 40.00 | 50.00 | 4 | 8 | 0.731 |
| Kev-ranked top-2 | 14/30 | 46.67 | 54.44 | 0 | 0 | 0.797 |

All 150 QA rows completed with zero execution errors. There were 149 generator
calls and 226 Kev calls on these QA questions. The distinct variants caused
different behavior: unlike the earlier three-action controller, binary
sufficiency and candidate verification actually requested more evidence.

The reranker gained three exact matches over fixed top-2 and lost none. It
corrected Angola's independence answer from “Cuba” to “Portugal” (`tc_8`),
David Soul's city from “Minneapolis” to “Chicago” (`tc_9`), and the Puget
Sound/Lake Washington port from “Port Townsend” to “Seattle” (`tc_53`), using
the same fixed five-passage pool. Against fixed top-5 it gained two questions
and lost three, leaving one fewer correct answer overall.

Candidate verification gained one exact match over fixed top-2 without losing
any. Its four abstentions were all on incorrect fixed answers. Nevertheless,
it remained three exact matches behind top-5 and incurred extra generation work.
For example, it accepted “Minneapolis” for David Soul's city, showing that its
grounding judgment is not reliable for every question.

Binary sufficiency was too conservative in some cases and too permissive in
others. Against top-2 it gained one correct answer but lost two through
abstention. Against top-5 it gained two and lost seven. More retrieval alone
therefore did not establish better answer quality.

## Separate synthetic support diagnostic

Twelve hand-authored fictional records checked six explicit facts and six matched
missing-relation/distractor versions. These were frozen before inference and
were **not** used to adjust the classifier or threshold. Expected labels stayed
outside the request; neutral passage IDs avoided leaking the label.

Kev classified all twelve correctly: six true positives, six true negatives,
zero false positives and zero false negatives. For example, “The Orin laboratory
was founded in 1984” supports a founding-year question, while a passage reporting
only its renovation in 1984 does not.

This shows the binary interface can express a simple support distinction. Twelve
easy fictional controls do not measure TriviaQA accuracy, resolve ambiguity in
real Wikipedia passages or demonstrate calibrated evidence sufficiency.

## Costs and limits

| Method | Mean generator calls | Mean Kev calls | Mean generator input tokens | Mean Kev input tokens |
|---|---:|---:|---:|---:|
| Fixed top-2 | 1.00 | 0.00 | 550.37 | 0.00 |
| Fixed top-5 | 1.00 | 0.00 | 1,140.47 | 0.00 |
| Binary sufficiency | 0.70 | 1.43 | 470.00 | 1,085.53 |
| Candidate verification | 1.27 | 1.27 | 860.13 | 893.90 |
| Kev-ranked top-2 | 1.00 | 4.83 | 554.23 | 1,598.53 |

The reranker sends less context to the generator but additionally evaluates all
available passages with Kev. It was slower than fixed top-5 on this Mac/session.
Candidate verification counts all generated candidates, including those later
rejected. Controller and generator tokenizers differ, so token counts are not a
single interchangeable compute measure. Timings exclude startup, shared frozen
pool preparation and persistence; they are descriptive, not a throughput study.
Arm execution order rotates by question to reduce fixed-order dependence.

These are repeated explorations on the same small, already exposed development
sample. The 150 rows are not 150 independent questions. The ranking result is an
interesting mechanism to investigate, not a confirmed improvement over the
stronger top-five baseline. No variant has demonstrated both higher accuracy
and lower latency than that baseline here. Any later method selection or training
needs a declared development/confirmation protocol on additional questions;
continuing to tune these 30 would not supply that evidence.

## Run, resume and verify

First complete the [initial controller and top-2 studies](README.md#run-or-resume).
The semantic runner reads both local runs from `output/kev-reproduction/` and
writes its traces and server log to `output/kev-reproduction/semantic/`.

```bash
.venv/bin/python scripts/run_kev_evidence_tests.py
```

The runner uses the existing pinned model cache offline, starts its own local
server on port 8011 and stops it in `finally`. All 12 diagnostic and 150 QA rows
are saved immediately. The same command resumes only unfinished rows and
rejects protocol/model/source mismatches. No cross-arm generation cache is used.

To audit a completed local run on CPU, use the command below. For an original
archive, set `--original-dir`, `--top2-dir` and `--run-dir` to its full run
directories. The same options apply when resuming inference.

```bash
.venv/bin/python scripts/run_kev_evidence_tests.py --audit-only
```

The audit recomputes official aggregate/per-question scores, verifies raw `noul`
responses and thresholds, checks inference-only fields and exact frozen passages,
enforces selection/expansion/generation budgets, includes rejected candidate work,
and compares both controls with the earlier runs. It also checks the separate
synthetic labels and diagnostics. This is an artifact audit of saved inference. The public result directory
contains the aggregate summary, recorded audit and compact metrics table.

See [all result artifacts](../../../results/kev-evidence-tests-2026-11-11/README.md),
[the initial controller](README.md) and [the top-2 ablation](TOP2_THREE_TESTS.md).
