# Experiment 2 — Evidence use in small RAG models

Planning checkpoint: 2 November 2026. Status: diagnostic preparation complete; method candidate, not a confirmed novel contribution. No training, cloud session, or new model inference has started.

## Objective and scope

Investigate whether paired evidence training improves resistance to irrelevant passages without reducing responsiveness to meaningful evidence changes. Preserve Experiment 1 as a reproducible local baseline. The user has approximately one month available: target a reviewable experimental package by 29 November, leaving a buffer for revision rather than declaring the project finished now.

Work remains in English. The original course specification lists a 10 December poster and 18 December code/report deadline; the earlier internal target accommodates the user's current timeline. Confirm the exact personal submission date before scheduling delivery. This document creates no scheduled automation or background execution.

## Four-week roadmap

| Window | Work | Evidence required before proceeding |
|---|---|---|
| 2–8 November | Review actual validation errors; read closest prior work in depth; audit data exposure; design a small paired dataset | Evidence-supported error categories; explicit novelty limits; split and data-quality contract |
| 9–15 November | Check available Colab/Kaggle GPU and backend; inference parity check; bounded 1,000–2,000-question training pilot on one backbone | Model fits measured hardware; reproducible training; comparison with clean/noisy fine-tuning at comparable budget |
| 16–22 November | Select one defensible method on development data; run necessary ablations and repeat seeds when affordable | Improvement beyond format changes; robustness and evidence sensitivity assessed separately; frozen evaluation settings |
| 23–29 November | Evaluate frozen candidates on reserved validation data; document uncertainty and historical test reuse; revise report/poster | Reproducible results, limitations, figures, and reviewable draft |

After 29 November: prioritize reviewer feedback, reproducibility and presentation. Stop expanding experiments unless a specific unresolved issue warrants it. Dates are work targets, not claims that jobs have been scheduled.

## What the existing evidence says

The first 100 validation questions already inspected in Experiment 1 contain 38 exact RAG answers and 62 non-exact answers. Of the 62 non-exact outputs, 22 contain a complete normalized accepted alias. This is an automatic screening flag, not proof that all 22 are factually correct or only formatting failures. Another 18 have an alias in the supplied context but not in the answer; another 22 have neither flag. Two of the 22 alias-in-answer cases lack a context alias, explaining why this partition differs from the earlier 38 alias-hit / 24 alias-miss partition of errors.

These counts are from an old, already-inspected development run and do not establish the error distribution of the full dataset or newer configurations. They also do not demonstrate a causal distracting effect.

A deterministic, balanced 24-question review queue selects six questions from each screening group. It includes exact-answer controls. See `review-queue.csv` and `triage-manifest.json`. Full supplied evidence is preserved locally at `outputs/diagnostics/evidence-pilot-v1/review-evidence.jsonl`. All review fields remain pending; no automated group label is presented as a human judgment. Because selection is balanced across groups, pooled review proportions must not be interpreted as population rates.

## Review procedure and first decision gate

Read all supplied chunks for each selected question, not just alias-containing chunks. Label evidence sufficiency as sufficient / insufficient / ambiguous; identify supporting chunk IDs and quote the decisive evidence in notes. Assess the answer separately as exact / correct-but-nonexact / unsupported-or-wrong / ambiguous. Flag granularity mismatches, contradiction, truncation and format separately. An assistant review must identify itself as such; it is not human annotation or inter-annotator agreement. Have a teammate adjudicate ambiguous cases before using them as supervision.

A wrong answer beside adequate evidence is a candidate for a controlled intervention, not evidence that a distractor caused the failure. For candidate failures, compare supporting evidence alone with the same evidence plus naturally retrieved distractors, keeping prompt, token budget and generation settings fixed. Counterbalance support position. Use the same support chunk in each pair; reject cases whose support is truncated. First diagnose format effects with the existing formatting study and raw predictions; do not change official scoring or use gold answers to clean predictions.

Proceed with the paired-training hypothesis only if reviewed examples and controlled interventions identify a meaningful evidence-use problem. Otherwise narrow the experiment to answer formatting, evidence selection or a clean noisy-context baseline. A negative pilot is a valid result; do not repeatedly redefine the hypothesis against held-out outcomes.

## Data boundaries — provisional until exposure audit

Keep the prescribed original train/validation/test split. Use only original training questions for fine-tuning, negative mining and synthetic pair construction. Never train on these 24 diagnostic validation examples.

Validation [0:400] has already been used for development/holdout studies and is now development-only. Proposed allocations: [400:1400] for further development and [1400:2400] for a final confirmation set. These ranges are NOT yet certified unexposed. Before consuming either, inventory question IDs in every existing run, resolve them to absolute validation positions, and exclude previously exposed questions from confirmation. Save the accepted ID lists and hashes before any selection. Leave the remaining validation data unused unless a documented need arises.

The 318-question course test has already been evaluated and inspected. It cannot become a fresh test again. Any later reuse must be disclosed and must not guide method selection. The reserved validation confirmation is a separate check, not a replacement for the professor's required test. Check duplicate questions and document overlap across splits; report overlap rather than silently changing the assignment split.

## Candidate method and comparisons

Primary backbone candidate: Qwen2.5-1.5B-Instruct, to connect to Experiment 1; hardware and compatible weights are not selected yet. Quantization/backend differences between MLX and a GPU training stack can change results. Establish a frozen GPU baseline on development data before attributing gains to training. Do not assume converted MLX weights are a suitable training checkpoint.

A. Frozen pretrained RAG.
B. Supervised fine-tuning with clean supporting context.
C. Supervised fine-tuning with support plus natural distractors.
D. Candidate paired training: clean and distracted contexts preserve the answer; coherently changed synthetic facts require a different context-conditioned answer.

Use the same underlying training questions and report both unique questions and expanded examples. Match effective training-token/update budgets as closely as practical, recording differences rather than calling unequal conditions matched. Keep retrieval and natural-question evaluation prompts fixed across trained arms. Freeze learning rate, data mixture and stopping rule on development data before confirmation.

For the first implementation, ordinary answer supervision on paired examples is sufficient as a baseline. A special consistency objective is not approved or specified here; its value would require an explicit design and ablation. LoRA/QLoRA is an implementation choice, not the novelty claim.

Synthetic changes must be coherent across all repeated mentions and overlapping chunks, preserve answer type, have valid new labels, and avoid obvious editing artifacts. Reject ambiguous multi-hop or conflicting cases. Treat synthetic tasks as reading a stipulated scenario, not asserting altered facts about the real world. Do not mix synthetic labels into official TriviaQA accuracy. Do not add abstention as an extra objective without revising scope and evaluation.

## Measures and acceptance

Report official natural-question EM/F1, retrieval alias Recall@1/5/10, and compute costs. For benign additions, report prediction stability AND accuracy: stable wrong answers do not count as successful robustness. Report the fraction of clean-correct answers becoming wrong after distraction, with denominator. For edited evidence, report accuracy against edited targets and the fraction answering both original and edited versions correctly. Stratify by evidence sufficiency and support position where sample sizes allow.

Compare D primarily against C; otherwise a gain may simply come from ordinary noisy-context fine-tuning. Use paired uncertainty intervals at the underlying-question level, keeping all variants together. Distinguish evaluation uncertainty from training-seed variability. Pilot on one seed, then repeat the selected comparison with additional seeds if feasible. Do not promise statistical significance with a small sample.

Accept a pilot only after data provenance, absence of split leakage, controlled budgets and valid outputs are checked. A promising method should improve a stated robustness measure without a material natural-QA regression; specify tolerances before evaluating confirmation data. If it fails, retain the negative result and prefer the simpler baseline. Keep a reranker or smaller fixed-k comparison as an optional cheap control, not an expanding parallel project.

## Closest prior work and novelty limits

- [RAFT (2024)](https://arxiv.org/abs/2403.10131): useful evidence plus distractor training already exists.
- [Why So Gullible? (Findings NAACL 2024)](https://aclanthology.org/2024.findings-naacl.159/): counterfactual noise and conflicting evidence already studied; following a stipulated synthetic fact is distinct from rejecting false real-world evidence.
- [The Distracting Effect (ACL 2025)](https://aclanthology.org/2025.acl-long.892/): mining hard distracting passages and fine-tuning on them is a close baseline, not our invention.
- [RoseRAG (Findings ACL 2025)](https://aclanthology.org/2025.findings-acl.676/): preference-based robust small-model RAG is established related work.
- [RINSE (September 2026 preprint)](https://arxiv.org/abs/2609.37469): relevance versus sufficient evidence, and pitfalls in paired insufficient-evidence evaluation. Preprint status must remain explicit.

These sources were checked in the preceding online research. A full-method comparison remains necessary before a novelty claim. Current contribution candidate: a controlled small-model study of stability to distractions and sensitivity to evidence changes, with paired training under a limited budget. Do not claim a new global state of the art or compare incompatible leaderboard settings.

## Next executable phase

Complete the 24-case evidence review and data-exposure inventory; perform a focused full-paper comparison of the closest methods; then freeze a small diagnostic intervention and data contract. Implementation of a substantial experiment should follow the repository's Astra/Flash workflow. Do not launch paid resources, publish commits, or submit work as a side effect of this plan.
