# Fixed top-2 versus Kev: all three tests

Completed on 11 November 2026, development only: 30 unique questions, two arms,
three predeclared option-order tests, **180 new prediction rows, zero errors**.
Local Qwen2.5-1.5B MLX 4-bit generator; official Kev-0.8B MLX bf16 controller.

| Test | RAG top-2 EM / F1 (%) | Kev EM / F1 (%) | Kev abstentions | Expansions |
|---|---:|---:|---:|---:|
| Original option order | 36.67 / 46.67 | 36.67 / 46.67 | 3 | 0 |
| Retrieve-first rotation | 36.67 / 46.67 | 36.67 / 46.67 | 4 | 0 |
| Abstain-first rotation | 36.67 / 46.67 | 36.67 / 46.67 | 4 | 0 |

Exactly the same 11 questions are correct in both arms in every test. Fixed
answers are stable across all three runs. Original-order Kev exactly reproduces
its earlier predictions/actions. Rotations change only one answer to abstention;
every abstention replaces an incorrect fixed top-2 answer. No accuracy gain is
established. Kev has descriptive mean latency 0.478 s/question versus 0.336 for
fixed top-2 and supplies an additional inference step.

These repeated measurements remain **30 development questions**, not 180
independent evaluation examples. All test orders were fixed before inference;
no best-permutation selection, training or 318-question test access took place.

## Result files

The published files include the aggregate summary and recorded offline audit.
The [per-question score table](../../docs/experiments/04-kev-development/qa_scores.csv)
contains all 420 QA evaluations across the three studies. The complete original local archive contains the files listed below. It retains
the original fingerprints for the protocol, prediction and evidence artifacts.
To generate complete traces on another machine, see the
[fresh reproduction commands](../../docs/experiments/04-kev-development/README.md#run-or-resume).

- `protocol.json`: frozen original source, IDs, model identities and three orders.
- `run_manifest.json`: identity used to reject incompatible resumes.
- `predictions.jsonl`: 180 predictions, full inference-only traces/probabilities,
  explicit option order, prompts, costs and official per-question scores.
- `summary.json`: all three comparisons, full-denominator scores and coverage.
- `analysis.json`: offline audit, paired transitions, matching prompt checks,
  cross-test stability, original replication check and artifact hashes.

Run/resume using the original local archive (starts and stops its own server):

```bash
.venv/bin/python scripts/run_kev_top2_tests.py
```

Audit the full local archive without a GPU:

```bash
.venv/bin/python scripts/run_kev_top2_tests.py --audit-only
```

See the [full protocol and interpretation](../../docs/experiments/04-kev-development/TOP2_THREE_TESTS.md).
Original result files remain unchanged. No weights or dependency environment
are included here.
