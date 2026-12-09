# Frozen two-model evaluation

The evaluation produced 1,908 outputs across 318 questions, with zero
generation errors. The six model–condition groups passed the score audit.

The frozen protocol is
[`docs/protocols/final-evaluation.frozen.json`](protocols/final-evaluation.frozen.json)
with fingerprint
`4471a1ce5e52907a83fc59fcd21c075906f6b996651c0cf7628f594220bb0e89`.
The frozen test run fingerprint is
`e7871a5af18383a05c1dd885ea2def86233db13162524f0f6a008fa9abd6e8ab`.
See
[`docs/analysis/final-test-318.md`](analysis/final-test-318.md)
for results, paired transitions, retrieval replay, and limitations.

## Fixed design

- Dataset: all 318 questions in `verified-wikipedia-dev`, with only each
  question's supplied Wikipedia evidence.
- Models: the pinned Qwen MLX 4-bit artifact and a local MLX 4-bit conversion
  of the original publisher's SmolLM2 checkpoint.
- Conditions: `closed_book`, `rag`, and `oracle`, for both models.
- Retrieval: baseline BM25 with `k1=1.5`, `b=0.75`, 140-word chunks, 40-word
  overlap, top 10 retrieved, and top 5 supplied to RAG.
- Prompt: the unchanged legacy system prompt only.
- Generation: greedy decoding, 24 new tokens, and a maximum planned input of
  3,072 tokens.
- Outputs: 318 questions x 2 models x 3 conditions = 1,908 logical results.
  Every row preserves raw generated text and the answer-independent cleaned
  prediction, including errors.
- Context: one shared system/user message prefix per question and condition is
  selected to fit both native tokenizers and chat templates. The two models
  consume their own precomputed rendered prompt. Every prompt hash and token
  count is checked at runtime.
- The runner releases each model and clears the MLX cache before constructing
  the next model; teardown runs through `finally` on failures.
- The audit requires exactly six unique model-condition summary groups,
  recomputes every row's official score, and then recomputes every group
  aggregate.
- The frozen oracle selected chunks in document order when they contained
  a normalized alias or a normalized human answer accepted by the official scorer.
  Retrieval Recall@5 used normalized aliases only. A later alias-only oracle
  replay changed the supplied context for 13 questions. Qwen scored 65.41% EM
  and 75.35% F1 under that rule, and SmolLM2 scored 27.99% EM and 44.49% F1.
  [Oracle replay and per-model comparison](analysis/alias-only-oracle.md)

## Prepared models

| Item | Value |
|---|---|
| Qwen repo | `mlx-community/Qwen2.5-1.5B-Instruct-4bit` |
| Qwen artifact revision | `8b403126fc14f14cfc99bb4cfa72ecbc129ea677` |
| Qwen source family | `Qwen/Qwen2.5-1.5B-Instruct` |
| Qwen license | Apache-2.0 |
| Qwen artifact tree SHA-256 | `73873b3fcef9aea2b01ed766524a722c6420e28bb8f8b05e7eb50ea72034a03c` |
| SmolLM2 source repo | `HuggingFaceTB/SmolLM2-1.7B-Instruct` |
| SmolLM2 source revision | `31b70e2e869a7173562077fd711b654946d38674` |
| SmolLM2 license | Apache-2.0 |
| SmolLM2 source safetensors SHA-256 | `f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8` |
| SmolLM2 source tree SHA-256 | `6ad6ae683826b99a413c12fadb3692b704fa9c081a8c2e82f15aa8207c0dc059` |
| Converter | `mlx-lm 0.32.2`, `mlx_lm.convert.convert` |
| Conversion | affine, 4-bit, group size 64, `trust_remote_code=False` |
| SmolLM2 output safetensors SHA-256 | `945389a38f6d556f1d051dbef86066a1992b2d00ae0b60c7097f779309dca45b` |
| SmolLM2 output tree SHA-256 | `0115219c9d0e7232db0cdba7d09a95e0b7495b4cf43e5783fc065fbf0733c266` |

Only README/card, config, generation config, safetensors, and tokenizer files
were downloaded from the official SmolLM2 repository. No pickle weights,
remote model code, API inference, login, or paid service was used. Qwen was
left in its existing path and unchanged.

Native chat-template SHA-256 values observed during the smoke were:

- Qwen: `d5495a1e5db0611132a97e46a65dbb64a642a499421228b9c8b93229097fa9a4`
- SmolLM2: `872be49dbb638044ad01b60388f48d469ff2980e5f0dccdc22ec907db54d0788`

The fixed test inputs are also prepared without inference:

- `test.jsonl` SHA-256:
  `d1dd9213a1f2713fba85a1e6ea949df6213e9ad7b56718decee27e4060ce9182`
- Extracted test evidence: 621 of 621 referenced files, none missing.
- Extracted evidence tree SHA-256:
  `a3766bc9e7080b830e63c8ac73bc70057a8b36c559b2c016fcc5e540a3ffb9e1`
- Evidence manifest SHA-256:
  `0ca40058e24cf707e54436c3f9d408b76869e4206af40604007a7e837cd8d893`

## Readiness smoke

The smoke used only the first 20 previously inspected validation questions:
`tc_3` through `tc_39` in split order. It produced exactly 120 logical outputs
for 2 models x 3 conditions. The independent audit passed with:

- 20 questions and 120/120 logical outputs;
- 120 nonempty raw outputs and 120 nonempty cleaned predictions;
- zero generation errors and zero missing evidence files;
- maximum planned input 2,982 tokens;
- 74.78 seconds of model execution and 2.13 GiB peak MLX GPU allocation;
- 8 active MLX bytes and approximately 515 MB process RSS after both models
  were released;
- run fingerprint
  `61a6d787e4238851e42083ad4bff832e5a643512deec57248a13b50bd01eb717`;
- context-plan SHA-256
  `923e299581c331c5e91d9ff53f24a255f09a6eab5568d3cbd9a63d29bd7a878c`.

Smoke scores are recorded only as execution diagnostics. They were not used to
change a prompt, retriever, model, or decoding setting:

| Model | Condition | EM | F1 | Mean input tokens |
|---|---|---:|---:|---:|
| Qwen 4-bit | closed_book | 5.00 | 14.17 | 58.85 |
| Qwen 4-bit | rag | 30.00 | 46.61 | 1064.35 |
| Qwen 4-bit | oracle | 40.00 | 54.94 | 1379.95 |
| SmolLM2 4-bit | closed_book | 10.00 | 18.33 | 60.95 |
| SmolLM2 4-bit | rag | 45.00 | 57.38 | 1110.80 |
| SmolLM2 4-bit | oracle | 40.00 | 55.20 | 1431.35 |

These diagnostics come from the archived
`outputs/runs/final-evaluation-smoke-validation-0-20-v3/` run.

The package implementation hash changed from the prior readiness smoke's
`b85d611d90b781f8d44c40b6e321173f2c1c37954130a6259fa50c81bfb21c63`
to
`81f3bc0978ae172f3dc2022831863e923a34ba596937760327d2ee5e5ef152c9`
because of the reviewed audit and model-release corrections. Model artifact
hashes did not change.

## Reproduction commands

For a fresh checkout, follow the [reproduction guide](reproduction-guide.md).
It includes the CPU checks on published results and the commands for generating a
local draft, freeze and run on Apple Silicon. The commands below apply to the
original source revision and environment with the full archived splits, evidence,
models and run traces.

```bash
.venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \
  --phase test \
  --frozen docs/protocols/final-evaluation.frozen.json \
  --run-dir outputs/runs/final-evaluation-test-318-two-models

.venv/bin/python scripts/analyze_final_evaluation.py
```

The run command requires a frozen protocol, exactly test offset zero and limit
318, both pinned model identities, the complete context plan, and matching
data/evidence/code hashes. Resume is row-safe, and stale model, protocol, or
context fingerprints are rejected. Freeze refuses to overwrite a different
frozen contract; an identical freeze is a byte-preserving no-op that retains
the original timestamp.
