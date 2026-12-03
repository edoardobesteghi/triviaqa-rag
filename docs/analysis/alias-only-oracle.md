# Normalized-alias-only oracle replay

Completed on 3 December 2026. The course specification asks for normalized
answer aliases in the retrieval-coverage measurement and oracle selection.
The original baseline selected candidates using normalized aliases together with
normalized human answers accepted by the official TriviaQA scorer. This replay
uses only the `NormalizedAliases` field for oracle candidate selection and
retains the official scorer for evaluating generated predictions.

## Protocol

The replay covers all 318 course-test questions and the original two frozen
local MLX models. The frozen protocol, original context plan, evidence tree,
test split, scorer and model artifact hashes were verified. We reconstructed
candidate sequences from the question-associated evidence in document order,
using the original 140-word windows and 40-word overlap. The historical
selected context and rendered prompt were verified against both tokenizers for
all 636 model-question pairs.

For candidate lists changed by the narrower rule, the original joint
tokenizer-fitting procedure was repeated with the same 3,072-token input budget.
For identical candidate sequences the original fitting result applies. We
generated an answer with the corresponding local model only when its rendered
prompt differed byte-for-byte from the archived one, using greedy decoding
with at most 24 new tokens and the original legacy prompt, followed by the
same answer-independent cleaner. We reused archived predictions for 610
identical prompts and performed 26 new generation calls. Official EM and F1
were computed for every question, including the example with empty oracle
evidence. The closed-book and BM25 RAG measurements are independent of this
oracle selection change.

A second replay reproduced all 636 prompt hashes, token counts and
per-question scores, and retained the cleaned predictions in the compact
score table. The first replay retained only numeric scores.

## Measured results

| Local model | Historical oracle EM / F1 (%) | Alias-only oracle EM / F1 (%) | New generations |
|---|---:|---:|---:|
| Qwen2.5-1.5B 4-bit | 65.72 / 75.74 | 65.41 / 75.35 | 13 |
| SmolLM2-1.7B 4-bit | 27.67 / 44.55 | 27.99 / 44.49 | 13 |

Candidate lists differ on 14 questions and supplied contexts differ on 13.
The historical oracle has candidate coverage and fitted context coverage of
318/318. The alias-only oracle has 317/318 (99.69%) for both. For `bt_1839`,
the original normalized alias is “henry gondorf,” while a separate human
answer is normalized to “henry shaw gondorff.” Two historical candidates
match the latter answer. The narrower policy has no candidates in this case.

Qwen loses one exact match (209 to 208) and SmolLM2 gains one (88 to 89).
Both readers maintain the same qualitative comparison with their original
RAG scores. This deterministic, post-hoc sensitivity analysis uses a
previously evaluated test set. It illustrates the effect of the oracle
matching rule for these two saved model versions. The original frozen results
remain valid measurements of their documented policy.

## Reproduction and audit

From the repository root, using the original verified local data, model files
and complete frozen baseline archive, run:

```bash
.venv/bin/python scripts/audit_alias_oracle.py \
  --archive outputs/runs/final-evaluation-test-318-two-models \
  --output results/alias-only-reproduction
```

For a checkout with the original data and models in a different directory,
specify its path with `--assets-root`. Use a new output directory for every
replay. Add `--plan-only` to verify the candidate and prompt changes without
running model inference. A compatible MLX Apple Silicon runtime is required
for the generation phase. The complete historical archive is local.

Published compact verification needs only Python and the included main
experiment bundle containing the 318 frozen course-test answer objects:

```bash
python3 scripts/audit_alias_oracle.py --audit-saved \
  --output results/alias-only-oracle
```

- [Summary](../../results/alias-only-oracle/summary.json) contains full-precision
  metrics, input hashes and generation counts.
- [Context comparisons](../../results/alias-only-oracle/context-comparison.json)
  record the 14 changed candidate lists and which fitted prompts changed.
- [Per-question scores](../../results/alias-only-oracle/scores.csv) contain
  636 rows, before/after prompt hashes, cleaned predictions, old/new official
  scores and reuse status. The published audit checks the bundle hash,
  independently recomputes all 1,272 prediction scores using the official
  scorer, and verifies aggregation, coverage, hash consistency and
  changed-prompt accounting.

The primary Qwen3 adaptation experiment and its matched RAG comparisons are
unaffected by this local-reader sensitivity check.
