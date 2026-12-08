# Project status: main Qwen3 comparison completed and audited

Updated 3 December 2026. Authors: Edoardo Besteghi and Luka Sagolj. Course:
ATNLP. The user confirms that the professor approved the two-person team.
Affiliation remains unspecified.

The 5k run completed 625 successful updates with zero skips, and the matched
base / 1k / 5k evaluation produced all 2,862 predictions on 318 course-test
questions. RAG EM/F1 is **78.93/84.92** for base, **84.91/88.27** for the 1k
adapter and **84.91/88.00** for the 5k adapter. The larger recipe provides no
measured RAG advantage over the 1k checkpoint. The 318 questions were previously
inspected; this is a reused one-seed evaluation.

The [project report](report/project-report.pdf) covers the local baselines, the matched Qwen3 comparison and the exploratory Kev results. The [A1 poster](poster/project-poster.pdf) and [speaking notes with Q&A](presentation/project-talk.md) accompany it. Both PDFs have editable LaTeX sources. The [normalized-alias replay](analysis/alias-only-oracle.md) gives the official course criterion alongside the original local oracle. The [Qwen3 result note](experiments/03-main-5000/COLAB_MAIN_RESULTS.md#retrieval-and-context-conditioned-qa) gives retrieval coverage under both definitions.

Read the [full result note](experiments/03-main-5000/COLAB_MAIN_RESULTS.md) and
[audited artifacts](../results/colab-main-2026-11-08/README.md).

## Experiment 1: local baseline and completed analyses

[Experiment 1](experiments/01-local-baseline.md) compares Qwen2.5-1.5B and
SmolLM2-1.7B under closed-book, BM25 RAG and lexical-oracle conditions. The
318-question evaluation has 1,908 outputs and zero execution errors. The
baseline includes bounded validation studies of prompts and retrieval.

The 7 November [analysis completion](analysis/report-analysis-completion.md)
adds Recall@1/5/10 for all recorded retrieval comparisons and QA counts,
conditional EM/F1 and error rates by alias occurrence in actually supplied RAG
context. Development and holdout remain separate. All six historical score
groups and raw results are unchanged. The accepted main/Kaggle implementation
passed 212 regression tests. After a mode-specific export-label correction,
all 23 main-auditor tests and the genuine compact-export audit passed. Historical
smoke/pilot audit and PDF checks remain recorded with their own artifacts.

The [six-page report](../output/pdf/triviaqa-two-model-final-report.pdf) is an
Experiment 1 draft, not the final project report. The
[poster](../output/pdf/triviaqa-two-model-final-poster-A1.pdf) remains the earlier
baseline snapshot.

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

## Experiment 3: completed main 5k run and matched comparison

The current main experiment uses 5,000 unique original-training questions,
stable seed-42 ordering, one epoch, accumulation 8 and 625 optimizer-step
boundaries. Within each fitted training prompt it retains one highest-ranked
lexical-alias support passage and one to four distinct BM25 alias-negative
distractors from the question's original supplied documents. Support position
is deterministic after token fitting. This training-only construction is a
lexical proxy, not human evidence judgment or RAFT rationale training.

The [main notebook](../notebooks/03_colab_qlora_main.ipynb),
[run guide](experiments/03-main-5000/COLAB_MAIN_5K.md) and actual
[5k input bundle](../output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip)
are available. The notebook mounts Drive, verifies the historical 1k adapter
hashes before writing, trains through native Trainer checkpoints, resumes from
the latest complete checkpoint and retains full optimizer/scaler/RNG state. The
final frozen comparison covers all 318 course-test questions under three
conditions and three versions: base, historical 1k adapter, main 5k adapter.
The completed output is 2,862 predictions.

The completed T4 main run has fingerprint
`d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0`.
Colab produced checkpoint 590; the
[Kaggle continuation](../notebooks/04_kaggle_qlora_resume_590.ipynb) completed the
remaining 35 updates and all three evaluation versions. All 625 updates
succeeded and zero were skipped. The original compact ZIP passed independent
official-score, coverage, paired-bootstrap, retrieval and cost validation. The
[results directory](../results/colab-main-2026-11-08/README.md) and
[result note](experiments/03-main-5000/COLAB_MAIN_RESULTS.md) are
complete. The 318 questions were inspected in earlier work and remain a reused
evaluation set. The historical 1k adapter used natural top-five BM25 contexts,
while the 5k adapter uses support-plus-distractor construction; their comparison
does not isolate training-set size. Bootstrap intervals describe evaluation
uncertainty for one saved model per version, not training-seed variability.

The 5k-versus-base RAG EM difference is +5.97pp, paired 95% CI [+1.57,+10.39].
The 5k-versus-1k EM difference is 0.00pp, CI [-3.14,+3.14], with F1 -0.27pp.
Closed-book scores fall from base 41.51/47.86 to 5k 39.31/44.22. The larger
recipe therefore does not improve the existing 1k result. These observations
should be reported rather than used to tune another method on the same test.

The native backup was independently downloaded and all 62 manifest files were
rehashed, including checkpoints 620 and 625. All 43 shared compact files match.
The [verification record](../results/colab-main-2026-11-08/native-recovery-verification.json)
describes stored-byte verification; no local tensor-state equality, fresh-VM
resume from the final archive or cross-environment bitwise equivalence is claimed.

## Remaining work, in order

1. Review the integrated report and confirm the authors' affiliation.
2. Rehearse the two-speaker presentation with the integrated poster before the 10 December poster session.
3. Check the submission package against the course requirements.

The earlier [Experiment 2 plan](experiments/02-evidence-pilot/PLAN.md) and
24-case evidence-review queue are design/diagnostic records; they do not establish
a completed paired-training method.

## Kev controller and reranking studies

The local Qwen2.5 reader answered the same 30 previously inspected validation questions in all three studies. The initial controller scored 11/30 exact versus 15/30 for fixed top-5. In three option-order tests, Kev matched fixed top-2 on the same 11 questions, abstained three or four times and never expanded the evidence. In the semantic tests, binary sufficiency scored 10/30, candidate verification 12/30 and passage ranking 14/30. Ranking recovered three answers over fixed top-2. It also took 0.797 seconds per question on this Mac, versus 0.335 for top-2 and 0.630 for top-5. These comparisons share one BM25 search per question and use the same local reader throughout.

Read the [initial comparison](experiments/04-kev-development/README.md), [three option-order tests](experiments/04-kev-development/TOP2_THREE_TESTS.md) and [semantic tests with call counts](experiments/04-kev-development/SEMANTIC_TESTS.md).

## Evaluation and delivery boundaries

Preserve the prescribed train/validation/test split. The first 400 validation
questions have been used in development, and the 318-question test has already
been inspected. Do not tune on that test or describe it as a fresh confirmation
set for subsequent methods. Alias occurrence is a lexical proxy, not verified
evidence sufficiency. Backend/model/data differences prevent direct comparison
of the Colab pilot with the local baseline as a training effect.

The assignment lists the poster session on 10 December 2026 and code/report
submission on 18 December 2026.
