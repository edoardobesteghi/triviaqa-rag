# Project status: baseline complete, Colab comparison still exploratory

Updated 8 November 2026. Authors: Edoardo Besteghi and Luka Sagolj. Course:
ATNLP. The user confirms that the professor approved the two-person team.
Affiliation remains unspecified.

## Experiment 1: local baseline and completed analyses

[Experiment 1](experiments/01-local-baseline.md) compares Qwen2.5-1.5B and
SmolLM2-1.7B under closed-book, BM25 RAG and lexical-oracle conditions. The
318-question evaluation has 1,908 outputs and zero execution errors. The
baseline includes bounded validation studies of prompts and retrieval.

The 7 November [analysis completion](analysis/report-analysis-completion.md)
adds Recall@1/5/10 for all recorded retrieval comparisons and QA counts,
conditional EM/F1 and error rates by alias occurrence in actually supplied RAG
context. Development and holdout remain separate. All six historical score
groups and raw results are unchanged. The current full regression suite passed
99 tests; the analysis replay and PDF checks also passed.

The [six-page report](../output/pdf/triviaqa-two-model-final-report.pdf) is an
Experiment 1 draft, not the final project report. The
[poster](../output/pdf/triviaqa-two-model-final-poster-A1.pdf) remains the earlier
baseline snapshot. The known ACL-layout issue still needs correction.

## Experiment 2: Colab Qwen3 QLoRA pilot

An imported 2 November T4 smoke run established Qwen2.5-1.5B FP16 inference on
five already-exposed development questions (ten outputs). It is an execution
check, not an accuracy or training experiment.

The current
[Qwen3 QLoRA notebook](../notebooks/02_colab_qlora_resumable.ipynb) uses
Qwen/Qwen3-4B-Instruct-2507 at the pinned revision, NF4 and LoRA, with 1,000
original training questions and matched base/adapted evaluation on
validation[0:100]. Its
[guide](experiments/02-evidence-pilot/COLAB_FINETUNING.md) documents native
Trainer checkpoints, mandatory Drive persistence, the first recovery test,
separate smoke/pilot fingerprints, and current T4 validation limits.

A real Tesla T4 smoke completed on 8 November 2026. The audited compact export
contains the original step 0-to-1 and fresh-process step 1-to-2 receipts, two
successful updates, zero skipped updates, and final checkpoint step 2. The
five-question base/adapted EM/F1 was 60.0/70.0 in both conditions, with one
changed prediction. This is software-integration evidence only. The
[smoke audit](../results/colab-2026-11-08/smoke/audit.md) also records that
checkpoint binaries stayed on Drive and were not independently rehashed.

The separate natural-noisy pilot completed 1,000 training rows, 125 attempted
boundaries and accumulation 8. The final checkpoint is step 125, with 125
successful updates and zero AMP skips. On the same 100 already-exposed
development prompts, official EM/F1 changed from 57.00/66.4655 to 63.00/71.00:
delta +6.00 EM and +4.5345 F1. Forty-two predictions changed, with 9 gained,
3 lost, 54 both-correct and 34 both-incorrect. The
[pilot audit](../results/colab-2026-11-08/pilot/audit.md) preserves predictions,
official-score recomputation, paired transitions and the original compact ZIP.

This is one completed seed on a frozen natural-noisy setting and exposed
development data. It is not a hyperparameter comparison, held-out confirmation,
or a controlled comparison with the separate 318-question baseline models.
Checkpoint binaries remained on Drive, so recorded optimizer and scaler hashes
were not independently rehashed.

The user reported an interrupted development pilot restored to a 20-step
checkpoint. Its summary gives base EM/F1 57.0/66.4655 and adapted
59.0/67.5714 on 100 exposed development questions, with 47 changed predictions.
The full training export, predictions and checkpoint have not been independently
audited. These are preliminary user-reported results, not held-out confirmation
or proof that the corrected notebook has completed end to end.

## Remaining work, in order

1. Decide the final experimental comparison using the audited development
   result. Audit the
   exposure of proposed confirmation IDs before calling any subset untouched.
2. Align reproduction instructions and experiment versions, retaining historical
   runs rather than weakening fingerprint checks or overwriting their files.
3. Condense the baseline and integrate verified Colab findings into the final
   4-6-page ACL report. Correct the existing layout. Update the poster, including
   the oracle diagram, and prepare the two-person presentation.

The earlier [Experiment 2 plan](experiments/02-evidence-pilot/PLAN.md) and
24-case evidence-review queue are design/diagnostic records; they do not establish
a completed paired-training method. Decision-model/Kev work is deferred until
the core project is ready. No automation is created by this status document.

## Evaluation and delivery boundaries

Preserve the prescribed train/validation/test split. The first 400 validation
questions have been used in development, and the 318-question test has already
been inspected. Do not tune on that test or describe it as a fresh confirmation
set for subsequent methods. Alias occurrence is a lexical proxy, not verified
evidence sufficiency. Backend/model/data differences prevent direct comparison
of the Colab pilot with the local baseline as a training effect.

The assignment lists the poster session on 10 December 2026 and code/report
submission on 18 December 2026. Final submission and publication require their
own explicit user instruction.
