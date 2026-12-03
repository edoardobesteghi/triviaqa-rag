# Local Kev development comparison

Completed on 11 November 2026: 30 development questions × three policies,
90 saved prediction rows, zero execution errors. Generator: local Qwen2.5-1.5B
MLX 4-bit. Controller: official Kev-0.8B, zero-shot, local MLX bf16.

| Policy | EM (%) | F1 (%) | Answered |
|---|---:|---:|---:|
| Fixed top-5 RAG | 50.00 | 59.44 | 30/30 |
| Lexical rule | 36.67 | 46.67 | 30/30 |
| Kev-0.8B | 36.67 | 46.67 | 27/30 |

Kev chose answer 27 times and abstain three times; it never requested more
evidence. This configuration does not improve QA accuracy. It reduces generator
context, while adding controller inference. These small development results
are separate from the Qwen3 QLoRA results on 318 questions.

## Result files

The published files include the aggregate summary and recorded offline audit.
The [per-question score table](../../docs/experiments/04-kev-development/qa_scores.csv)
contains all 420 QA evaluations across the three studies. The complete original local archive contains the files listed below. It retains
the original fingerprints for the protocol, prediction and evidence artifacts.
To generate complete traces on another machine, see the
[fresh reproduction commands](../../docs/experiments/04-kev-development/README.md#run-or-resume).

- `protocol.json`: selection, immutable model/code revisions, settings, hashes.
- `run_manifest.json`: frozen identity used to reject incompatible resumes.
- `evidence_pool.json`: common BM25 passages and scores, no oracle selection.
- `predictions.jsonl`: predictions, decision probabilities, inference-only state,
  evidence IDs, timings, memory observations and official per-question scores.
- `summary.json`: full-denominator EM/F1, coverage and measured costs.
- `analysis.json`: offline audit, paired outcomes, failure cases, artifact hashes.
- `runtime_observation.json`: observed generator/server RSS, not total peak memory.

No weights, checkpoints or dependency environment are included in this directory.
The first 30 already exposed validation questions were fixed before inference;
the 318-question test was not loaded.

See the [full experiment note](../../docs/experiments/04-kev-development/README.md)
for interpretation, limitations and run/resume commands. Audit the full local archive without a GPU:

```bash
.venv/bin/python scripts/audit_kev_development.py
```
