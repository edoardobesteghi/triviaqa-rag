# Three semantic Kev experiments

Completed on 11 November 2026, development only. Same 30 exposed TriviaQA
questions and frozen pool as earlier runs; Qwen2.5-1.5B MLX 4-bit generator and
official Kev-0.8B MLX bf16 checkpoint. No training or 318-question test access.

| Method | Correct / 30 | EM (%) | F1 (%) |
|---|---:|---:|---:|
| Fixed top-2 | 11 | 36.67 | 46.67 |
| Fixed top-5 | 15 | 50.00 | 59.44 |
| Binary support gate | 10 | 33.33 | 41.67 |
| Candidate verifier | 12 | 40.00 | 50.00 |
| Kev-ranked top-2 | 14 | 46.67 | 54.44 |

150 complete QA rows, zero errors. All three variants were declared before
inference. Ranking gains three exact matches over top-2 without losses, but
remains one below top-5 and is slower. Binary/candidate methods expand retrieval
13/8 times. A separate twelve-record synthetic support diagnostic scored 12/12;
it is not TriviaQA test accuracy or an independent confirmation sample.

## Result files

The published files include the aggregate summary and recorded offline audit
and the compact metrics CSV.
The [per-question score table](../../docs/experiments/04-kev-development/qa_scores.csv)
contains all 420 QA evaluations across the three studies. The complete original local archive contains the files listed below. It retains
the original fingerprints for the protocol, prediction and evidence artifacts.
To generate complete traces on another machine, see the
[fresh reproduction commands](../../docs/experiments/04-kev-development/README.md#run-or-resume).

- `protocol.json`: frozen methods, threshold, synthetic controls, source and model
  identities, same question IDs and environment lineage.
- `run_manifest.json`: exact identity for safe resume.
- `predictions.jsonl`: 150 QA rows, generated candidates, requests/responses,
  support probabilities, selected passages, costs and official scores.
- `diagnostics.jsonl`: twelve hand-authored fictional support/missing-fact cases;
  expected labels are evaluation-only and absent from requests.
- `summary.json`: all five methods, full-denominator scores, coverage and costs.
- `analysis.json`: offline audit, paired changes against both controls, failure
  cases, control replication checks, diagnostic confusion matrix and hashes.
- `metrics.csv`: compact table derived from the complete summary.

The rows represent repeated evaluations on **30 unique QA questions**. All prior
result files and inference modules are preserved. No binary model/checkpoint or
dependency environment is included here.

Run/resume using the original local archive:

```bash
.venv/bin/python scripts/run_kev_evidence_tests.py
```

Audit the full local archive without a GPU:

```bash
.venv/bin/python scripts/run_kev_evidence_tests.py --audit-only
```

See the [full method, interpretation and costs](../../docs/experiments/04-kev-development/SEMANTIC_TESTS.md).
