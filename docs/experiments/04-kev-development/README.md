# Kev as a local RAG controller

Three development studies were completed on 11 November 2026 to evaluate whether
a small decision model can improve evidence use in retrieval-augmented generation.
All studies used the same 30 previously exposed TriviaQA validation questions and
the same local Qwen2.5-1.5B generator. The completed Qwen3 QLoRA comparison on
318 course test questions is documented separately in
[Experiment 3](../03-main-5000/COLAB_MAIN_RESULTS.md).

## Summary of the three studies

| Study | Comparison | Main outcome |
|---|---|---|
| Original controller | Fixed top-5, lexical rule and Kev | Fixed top-5 achieved 15/30 exact matches. Kev achieved 11/30 and requested no expansion. |
| [Three option-order tests](TOP2_THREE_TESTS.md) | Fixed top-2 versus Kev | Each arm achieved the same 11/30 exact matches in every trial. Kev abstained on 3–4 incorrect outputs and made no expansions. |
| [Semantic evidence tests](SEMANTIC_TESTS.md) | Fixed top-2/top-5, support gate, verifier and reranker | The Kev reranker achieved 14/30 exact matches, versus 11/30 for fixed top-2 and 15/30 for fixed top-5. |

The studies produced 90, 180 and 150 QA rows respectively, for 420 evaluations
of 30 unique questions, plus 12 separately reported synthetic support checks.
All QA rows completed with zero execution errors. The original controller
and the option-order trials did not establish an accuracy advantage.
The strongest Kev result remained one exact match behind fixed top-5 and
increased measured latency from 0.630 to 0.797 seconds per question.
The experiments address adaptive evidence selection and preliminary reranking.
Their evidence pool was limited to five pre-ranked passages. A full reranker
study would require a larger candidate pool and Recall@k before and after ranking.

Published result summaries, audit reports and cost tables:

- [Original controller](../../../results/kev-development-2026-11-11/README.md)
- [Three option-order tests](../../../results/kev-top2-three-tests-2026-11-11/README.md)
- [Semantic evidence tests](../../../results/kev-evidence-tests-2026-11-11/README.md)

The [per-question score table](qa_scores.csv) contains all 420 QA rows. It
records only question IDs, methods, trials, official per-question EM/F1 (in
[0, 1]), abstentions, expansions, call counts, input token counts and elapsed
seconds. Each row was rescored with the official scorer from the original
prediction and validation aliases on 3 December 2026. For the initial
controller and option-order trials, generator calls are inferred from the
terminal answer/abstention status and Kev calls are counted from the decision
trace. The lexical rule makes zero Kev model calls. The semantic experiments
record the actual generator and controller call counts, including rejected
candidates.

Verify all 14 published aggregate rows from this compact file with Python 3,
without the dataset, external services or model weights:

```bash
python3 docs/experiments/04-kev-development/audit_public_scores.py
```

This verifies the fixed question coverage, stored score aggregation,
abstentions, expansions, timings and token costs against the published result
summaries, plus call counts where the original summaries report them.
Independent official rescoring and inference-input verification require the
original prediction traces and dataset labels, as described below.

Kev makes a typed decision. It does not generate the answer:

```text
question -> BM25 ranked pool -> first 2 passages -> controller
                                                   | answer -> generator
                                                   | retrieve_more -> up to 5 passages -> controller
                                                   | abstain -> empty answer
```

Retrieval, control and generation are independent components. `run_policy` accepts
ranked `ScoredChunk` objects, a generator implementing the existing generator
protocol and any controller implementing `decide(Observation) -> Decision`.
`controller=None` selects the fixed top-5 baseline. `RuleController` and
`KevController` implement the same interface. Query reformulation and controller
fine-tuning are future work.

## What ran

- Questions: exactly `validation[0:30]`, selected in source order before inference
  from the already exposed first 100 development questions. All 30 are scored in
  every condition, including abstentions. The 318-question test was not loaded.
- Generator: `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, revision
  `8b403126fc14f14cfc99bb4cfa72ecbc129ea677`, greedy, 24 maximum new tokens,
  3,072 maximum input tokens, common `triviaqa-short-answer-v1` prompt.
- Controller: `jaredpalmer/kev-0.8b`, resolved `v1.0` revision
  `bf75a6a8848ea6960ff2ed108d9ed44c2941174f`;
  base `Qwen/Qwen3.5-0.8B-Base` revision
  `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`.
- Serving code: official Kev release commit
  `6b719c3c3f367295f6ef336f4f751cf5ff970abc`, isolated Python 3.12 environment,
  upstream frozen dependency lock, MLX bf16 backend on Apple Silicon.
- Evidence: existing question-associated Wikipedia documents, BM25 with
  140-word chunks and 40-word overlap. This is not global Wikipedia search.
  The pool and scores are shared across policies.
- Fixed: use up to five chunks. Adaptive: start with two, add up to three once,
  at most two decisions. Duplicates are removed. The generator and controller
  receive the same fitted evidence; discarded context is not shown to Kev.
- Rule: answer when at least two non-stopword question terms occur in the
  evidence and lexical question-term coverage is at least 0.6; otherwise expand
  when allowed, then answer. No evidence means abstain. These thresholds were
  preset, not fitted to outcomes.
- Kev: `answer`, `retrieve_more`, `abstain`, with unavailable actions removed.
  It receives question, evidence text/IDs/scores, action history and remaining
  budgets. No gold answers, aliases, correctness or oracle features are provided.
  Model errors stop the run explicitly; there is no heuristic fallback.

The local generator here is deliberately held fixed across policies. Its scores
cannot be compared directly with the Qwen3-4B 318-question training experiment.

## Measured result

Official TriviaQA EM/F1, percentages, full 30-question denominator:

| Policy | EM | F1 | Answered | Chunks inspected / question | Generator input tokens / question | Seconds / question |
|---|---:|---:|---:|---:|---:|---:|
| Fixed top-5 RAG | 50.00 | 59.44 | 30/30 | 4.83 | 1,140.47 | 0.685 |
| Lexical rule | 36.67 | 46.67 | 30/30 | 2.50 | 656.70 | 0.404 |
| Kev-0.8B | 36.67 | 46.67 | 27/30 | 2.00 | 495.87 | 0.553 |

All 90 prediction rows completed with zero execution errors. Kev chose `answer`
27 times, `abstain` three times and **never chose `retrieve_more`**. Relative to
fixed RAG it lost six exact matches and gained two, for four fewer correct
answers (11/30 versus 15/30). Its three abstentions correspond to questions where
fixed RAG was also wrong. Both adaptive policies have the same aggregate scores,
but their individual outputs and coverage differ.

For example, on `tc_8` (Angola's independence), Kev answered after two passages
and the generator returned “Cuba”; fixed top-5 returned the correct “Portugal”.
On `tc_15` (ISDN adoption), the two-passage Kev route returned the correct “Japan”
while fixed top-5 returned “France”. The current results exhibit both early
stopping failures and cases where adding context hurts; they do not establish
which policy generalizes better.

**Interpretation:** the zero-shot 0.8B controller saves generator context but
does not improve QA accuracy in this run. Its failure to request more evidence
is the main behavior to investigate. Fewer generator tokens are not a claim of
lower total compute: Kev additionally processed 20,325 controller input tokens,
using a different tokenizer and backbone. One shared BM25 ranking is performed
per question; revealing more pre-ranked chunks does not save ranking computation.
Measured latency includes local HTTP/controller/generation but excludes model
startup and shared ranking. Fixed policy order and no repeated timing trials
make it descriptive, not a throughput benchmark. Memory observations are
per-process snapshots/cumulative peaks, not a combined machine peak.

This is a small, already exposed development set, one generator and one controller
prompt. The checkpoint's published calibration does not establish confidence
calibration for this RAG task. No threshold was selected on these outcomes and
no claim of statistical superiority is made.

## Run or resume

The repository publishes the aggregate summaries, recorded audit findings and
implementation. The archived original evidence pools, protocol manifests and
full prediction traces contain dataset passages and machine-specific paths.
They are retained locally with their original fingerprints. The published
summaries can be inspected directly.

To reproduce the studies on another Apple Silicon Mac, first follow the
[repository setup instructions](../../reproduction-guide.md#fresh-checkout).
Prepare the first 100 validation questions and their evidence, and download the
pinned Qwen2.5 generator. With Python 3.12 and the project environment ready,
keep the Kev server in one terminal:

```bash
.venv/bin/python scripts/setup_kev_local.py --serve
```

The first run downloads the public adapter at commit `bf75a6a8848ea6960ff2ed108d9ed44c2941174f` and verifies that it declares the original Qwen3.5 base at commit `dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68`. Existing caches are checked against the same revisions and stored file hashes.
The environment, package cache and model cache stay under ignored
`output/kev-runtime/`; the main project environment is not upgraded. No Modal,
hosted inference, training or paid services are used. The upstream dependency
lock is installed with `--frozen --no-dev`.

In a second terminal:

```bash
.venv/bin/python -m triviaqa_rag.cli decision-study \
  --limit 30 --run-dir output/kev-reproduction/original
```

Use the exact same command to resume that interrupted reproduction. Completed question/policy
rows are retained and failed rows are retried. Configuration, implementation,
evidence, labels, model and environment fingerprints must agree; changes require
a new run directory. A process lock prevents duplicate jobs. Stop the server with
Ctrl+C when finished.

To change the budgets or extend the development subset, use a **new** directory:

```bash
.venv/bin/python -m triviaqa_rag.cli decision-study \
  --limit 100 --initial-k 2 --max-k 5 --increment 3 --max-decisions 2 \
  --run-dir output/kev-reproduction/custom
```

This is an example command, not another completed experiment. The CLI rejects
limits above 100 and exposes no test-split switch. Do not tune on the previously
inspected 318-question test.

Run the two follow-up studies against the original 30-question reproduction:

```bash
.venv/bin/python scripts/run_kev_top2_tests.py \
  --original-dir output/kev-reproduction/original \
  --run-dir output/kev-reproduction/top2
.venv/bin/python scripts/run_kev_evidence_tests.py \
  --original-dir output/kev-reproduction/original \
  --top2-dir output/kev-reproduction/top2 \
  --run-dir output/kev-reproduction/semantic
```

A reproduction on another machine has its own environment and path fingerprints.
Use the same local configuration for all three studies. The follow-up runners
require exact lineage within that reproduction. The original full-run directories
can be resumed on the original machine with their archived inputs and matching
configuration.

Audit newly generated rows without loading models or requiring a GPU:

```bash
.venv/bin/python scripts/audit_kev_development.py \
  --run-dir output/kev-reproduction/original
```

The audit recomputes official scores and checks the protocol/evidence hashes,
question IDs, row uniqueness, inference-state schema and budgets. It is an
artifact audit, not an independent inference replication. Full inputs, traces, probabilities, predictions and measured costs are saved in
the generated run directory. The archived audits were verified again on
3 December 2026 using the complete local artifacts.

## Research implications

The initial three-action controller never requested expansion. The follow-up
option-order test isolated its behavior from the context-length difference.
The semantic tests showed that binary sufficiency and candidate verification
could trigger expansions, but both remained behind the fixed top-5 baseline.
Further adaptive retrieval research would require new question retrieval rounds,
training-only evidence-sufficiency targets and confirmation on additional
questions. The current experiments also leave full candidate-pool reranking
and RAG-domain calibration open.

Sources: [official Kev release](https://github.com/jaredpalmer/kev/tree/6b719c3c3f367295f6ef336f4f751cf5ff970abc),
[Kev-0.8B model](https://huggingface.co/jaredpalmer/kev-0.8b),
[original project idea](https://github.com/edoardobesteghi/triviaqa-rag/issues/1).
