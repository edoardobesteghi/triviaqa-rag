# Colab Qwen3 results, 8 November 2026

## Audited smoke

The [smoke audit](smoke/audit.md) passed against the compact T4 export:

- source ZIP SHA-256:
  `58135cc33c8556fc27bb2c2fba05b54aa0bb42ecb2d4ade557972e11013f2de5`;
- run fingerprint:
  `65b8671278344ad64e28b8d41296467584a338f7b23fa9a004b509762d92eea0`;
- original process receipts: step 0 to 1, then fresh process step 1 to 2;
- two successful updates, zero skipped, final checkpoint step 2;
- five already-exposed development prompts;
- base and adapted EM/F1 both `60.00 / 70.00`;
- one changed prediction, with paired transitions 3 both-correct,
  0 gained, 0 lost, and 2 both-incorrect.

This is a software integration and recovery test. It is not model-quality,
held-out confirmation, or evidence that the full pilot will improve.

The compact export contains JSON/JSONL evidence only. Adapter weights,
optimizer, scheduler, RNG, FP16 scaler, training arguments, and the input bundle
remain on Drive. Their recorded hashes are runtime attestations; they were not
independently downloaded or rehashed. The smoke also does not prove independent
scaler-state equality or a deleted-VM/browser/Drive reconnection. The model
config hash is internally consistent but the config file itself was not part of
the compact export.

The importer derives the full expected profile from the shared runner and
cross-checks seed, optimizer, LoRA, quantization, sequence/decoding and save
settings. Required JSON/JSONL/native evidence must be present; only the
explicitly omitted checkpoint/bundle binaries are recorded as absent.

## Audited pilot

The [pilot audit](pilot/audit.md) passed against the original compact ZIP:

- source ZIP, 35,624 bytes, SHA-256
  `2fc59180b25bf56829b20be5f9a2d338ac8d5700b2474571c4996518ee3b5735`;
- run fingerprint
  `d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f`;
- 1,000 original training rows, accumulation 8;
- 125 attempted boundaries, 125 successful updates, zero skipped;
- final checkpoint step 125;
- 100 already-exposed development prompts, one seed.

| Stage | EM | F1 |
|---|---:|---:|
| Base | 57.00 | 66.465512 |
| Adapted | 63.00 | 71.000000 |
| Delta | +6.00 | +4.534488 |

Forty-two of 100 predictions changed. Paired exact-match transitions are
54 both-correct, 9 gained, 3 lost, and 34 both-incorrect. These are measured
development results for one training seed and one frozen natural-noisy setting,
not held-out confirmation or a controlled comparison against the separate
318-question baseline models.

Use the replay commands below to audit the tracked archive into a new temporary
directory without overwriting the published results.

The audit script validates manifest hashes, config/prediction/metric
fingerprints, all 100 matched development prompts, checkpoint accounting, and
official-scorer recomputation. It reports successful and skipped updates
separately from the 125 attempted boundaries.

Checkpoint binaries remain on Drive. The compact ZIP contains their recorded
hashes but not adapter, optimizer, scheduler, RNG, scaler, training-argument or
input-bundle bytes. This audit therefore does not establish independent
optimizer/scaler equality or deleted-VM/browser/Drive reconnection.

## Evidence layout

```text
results/colab-2026-11-08/smoke/
  audit.json
  audit.md
  metrics.csv
  paired_transitions.csv
  raw/
    export_manifest.json
    original JSON and JSONL evidence
results/colab-2026-11-08/pilot/
  audit.json
  audit.md
  metrics.csv
  paired_transitions.csv
  raw/
    export_manifest.json
    original JSON and JSONL evidence
results/colab-2026-11-08/exports/
  original smoke and pilot ZIPs
```

The original `smoke-first-process.json` and `smoke-resume-process.json` remain
unchanged under `raw/receipts/`.

## Replay the published smoke audit

The [original compact export](exports/qwen3-4b-instruct-2507-nf4-fp16-smoke-v1-results.zip)
is included unchanged. With the project environment installed, the following
commands use the tracked input ZIP and exported evidence, without model weights
or raw dataset downloads:

```bash
audit_workspace=$(mktemp -d)
.venv/bin/python -c 'from pathlib import Path; import sys; from triviaqa_rag.colab_finetuning import safe_extract_zip; safe_extract_zip(Path(sys.argv[1]), Path(sys.argv[2]))' \
  output/colab/triviaqa_colab_bundle.zip "$audit_workspace/bundle"
.venv/bin/python scripts/audit_colab_results.py \
  --archive results/colab-2026-11-08/exports/qwen3-4b-instruct-2507-nf4-fp16-smoke-v1-results.zip \
  --bundle-dir "$audit_workspace/bundle" \
  --bundle-zip output/colab/triviaqa_colab_bundle.zip \
  --output-dir "$audit_workspace/smoke-audit" \
  --profile smoke
```

The audit creates a new output directory and preserves the published evidence.

Reproduce the pilot audit with the same extracted bundle:

```bash
.venv/bin/python scripts/audit_colab_results.py \
  --archive results/colab-2026-11-08/exports/qwen3-4b-instruct-2507-nf4-fp16-pilot-v1-results.zip \
  --bundle-dir "$audit_workspace/bundle" \
  --bundle-zip output/colab/triviaqa_colab_bundle.zip \
  --output-dir "$audit_workspace/pilot-audit" \
  --profile pilot
```
