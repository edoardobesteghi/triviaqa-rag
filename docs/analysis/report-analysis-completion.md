# Completed Report Analyses

This note reports two post-hoc derivations from existing artifacts. It
does not load a model, perform inference, change a frozen protocol, or
replace historical raw rows.

## Controlled retrieval

The derivation covers 200 development questions and 200 disjoint holdout questions.
These form two disjoint slices and five slice-method combinations.
It verified 9,514 top-10 rank positions against the recorded per-question hit positions and summary.

| Slice | Method | Questions | R@1 | R@5 | R@10 | Holdout RAG EM | Holdout RAG F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| development_[0:200] | BM25 | 200 | 49.0 | 78.0 | 88.5 | -- | -- |
| development_[0:200] | Title BM25 | 200 | 48.5 | 77.0 | 88.0 | -- | -- |
| development_[0:200] | TF-IDF cosine | 200 | 53.5 | 79.0 | 90.0 | -- | -- |
| holdout_[200:400] | BM25 | 200 | 46.5 | 78.5 | 85.5 | 42.5 | 51.9215 |
| holdout_[200:400] | TF-IDF cosine | 200 | 49.0 | 80.0 | 86.5 | 42.5 | 51.7314 |

Title BM25 has no holdout result. The historical holdout rows retain
relative indices 0 to 199; the correction table maps them to absolute
validation positions 200 to 399 by question ID without rewriting the raw
files. The frozen TF-IDF condition improved lexical coverage but tied
RAG EM and slightly reduced F1, so the baseline remains the default.

## QA conditional on supplied alias coverage

The analysis joins 318 frozen test questions to
1908 existing model-condition rows by explicit
model, condition, and question ID. Every result row is checked against
its model-specific plan for ordered context IDs, shared-context hash,
message and user-context hashes, prompt hash, recorded prompt-token count,
and run fingerprint. Alias presence is then recomputed from the chunks
actually supplied for RAG, using the official normalized aliases.

| Model | Alias | N | EM correct | EM wrong | Conditional EM (%) | Mean official F1 (%) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5 1.5B | Present | 290 | 177 | 113 | 61.0 | 72.1 |
| Qwen2.5 1.5B | Absent | 28 | 5 | 23 | 17.9 | 26.7 |
| SmolLM2 1.7B | Present | 290 | 156 | 134 | 53.8 | 62.4 |
| SmolLM2 1.7B | Absent | 28 | 7 | 21 | 25.0 | 30.1 |

For every model these groups partition all questions. The aggregate
EM/F1 values were independently recomputed with the unchanged official
scorer and reconciled to the published six-group summary.
Plan/result alignment compares stored prompt metadata; this derivation
does not load tokenizers or recompute rendered prompt token counts.

Alias presence is a lexical proxy and does not establish semantic
sufficiency or causality. Success without an alias is not evidence that a
model used parametric knowledge, and failure with an alias is not evidence
that distractors caused the error.

Closed-book and RAG rows with the same EM category can still differ in
their prediction strings or F1. The stored counts are:

| Model | Same-EM rows | Different predictions | Different F1 |
| --- | ---: | ---: | ---: |
| Qwen2.5 1.5B | 161 | 118 | 73 |
| SmolLM2 1.7B | 185 | 125 | 46 |

## Reproduction

```bash
.venv/bin/python scripts/analyze_report_completion.py
.venv/bin/python -m pytest tests/test_report_analysis_completion.py -q
```

## Source hashes

| Source | SHA-256 |
| --- | --- |
| `data/processed/splits/validation.jsonl` | `9d9e63242229c05ede0e9442f5abd63f14da43740eac4064ec2ebba8f35e4486` |
| `data/processed/splits/test.jsonl` | `d1dd9213a1f2713fba85a1e6ea949df6213e9ad7b56718decee27e4060ce9182` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/development/retrieval.jsonl` | `43ece4f9a961ffd6a72843312c2d0478d3bed9653fe3e1a2e69d8487b113008e` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/results/baseline_bm25.jsonl` | `09d1a492f9d0ee63ae90e238c77a4eb6022df47067f101d5310616a91d73e364` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/results/tfidf_cosine.jsonl` | `d67d0134fc14564e8654ce069c7f3059614f5ba6cbca4cb6d71073eee03bf24c` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/summary.json` | `71990ec6ad8fdc8050399ade0f03c0cc60b88b6c80d41bef1ff21d57fe1a294a` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/selection_frozen.json` | `851196e872d5536bb2d4f2bf45fb4113c9688a822c72bcfb2a8a8270df895342` |
| `outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/run_manifest.json` | `f2e0731c88f4f2409cf5e1d80a9f1aefa2b186b5a6fac148390375e20dc6d4aa` |
| `outputs/runs/final-evaluation-test-318-two-models/context_plan.jsonl` | `a5bc16edd21287c00e898e3a8146b1246803606e2c4b7a7de9bfc4cb37a983cb` |
| `outputs/runs/final-evaluation-test-318-two-models/run_manifest.json` | `8a34e8e2120e1d03a63147dd16d081463b7baf0042b52671e43c80791948e2db` |
| `outputs/runs/final-evaluation-test-318-two-models/summary.csv` | `a1b7ccfe33505c3beb7a898eaa2cae831a0686294a942930b5738e53588f5355` |
| `docs/analysis/final-test-318/six-group-summary.csv` | `277c66d0dba5cd3ef7e4fea26750521dea8a78fdf4564ad57db2eb3b9aa57bc0` |
| `triviaqa_rag/vendor/triviaqa/evaluation/triviaqa_evaluation.py` | `51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682` |
| `outputs/runs/final-evaluation-test-318-two-models/results/qwen2.5_1.5b_instruct_4bit/closed_book.jsonl` | `2b7d60f9ea6e1c8aea4a986e46046623ff504facd4979570ee13ebc1763c2417` |
| `outputs/runs/final-evaluation-test-318-two-models/results/qwen2.5_1.5b_instruct_4bit/rag.jsonl` | `20dc6cfb94faa9b20fc607aa63a6e5cf8ed92174f6b35a6c1f7a072f8fd33dd3` |
| `outputs/runs/final-evaluation-test-318-two-models/results/qwen2.5_1.5b_instruct_4bit/oracle.jsonl` | `d42ef2d463900dc30977dabf97504f7c135c5c93367f4a84b1260115a0a2cbf9` |
| `outputs/runs/final-evaluation-test-318-two-models/results/smollm2_1.7b_instruct_mlx_4bit/closed_book.jsonl` | `e6ffa97a8a949ab612f96a34fccf9c9f86ca819502601bcb0fc63f0c500e288e` |
| `outputs/runs/final-evaluation-test-318-two-models/results/smollm2_1.7b_instruct_mlx_4bit/rag.jsonl` | `6d714fb08e5f2d041bad70cbc3d6e9caff70a22e0fc15f32c863da0ecf0188fa` |
| `outputs/runs/final-evaluation-test-318-two-models/results/smollm2_1.7b_instruct_mlx_4bit/oracle.jsonl` | `8438a9317bd89687b28073caa18ba32b3b4686da219d8800daf5268692b3ebfd` |
