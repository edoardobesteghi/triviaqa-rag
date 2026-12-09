# Colab Qwen3 results, 8 November 2026

The [evidence review sample](evidence-review.md) records how questions were screened during development.

## Scope

This note records the audited Tesla T4 integration smoke and completed
natural-noisy pilot from the resumable QLoRA workflow.

The original compact ZIPs are stored unchanged under
[`results/colab-2026-11-08/exports/`](../../../results/colab-2026-11-08/exports/):

- smoke SHA-256:
  `58135cc33c8556fc27bb2c2fba05b54aa0bb42ecb2d4ade557972e11013f2de5`;
- pilot, 35,624 bytes, SHA-256:
  `2fc59180b25bf56829b20be5f9a2d338ac8d5700b2474571c4996518ee3b5735`.

## Audited smoke

| Field | Verified value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Revision | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Runtime | Tesla T4, compute 7.5, torch 2.14.1+cu130, CUDA 13.0 |
| Bundle | `c0e58388878d3e846d23d554c25ddefadd33a8d54a9cb9171259e49c34b918e9` |
| Run fingerprint | `65b8671278344ad64e28b8d41296467584a338f7b23fa9a004b509762d92eea0` |
| Attempted boundaries | 2 |
| Successful updates | 2 |
| Skipped updates | 0 |
| Final checkpoint | step 2 |
| Development prompts | 5, already exposed |
| Base EM / F1 | 60.0 / 70.0 |
| Adapted EM / F1 | 60.0 / 70.0 |
| Changed predictions | 1 / 5 |

The original `smoke-first-process.json` records step 0 to 1 and stops with a
verified checkpoint. The original `smoke-resume-process.json` records step 1 to
2, completion and evaluation. Both retain the same run fingerprint. The
aggregate receipt was not substituted for either original receipt. The resume
receipt explicitly identifies `checkpoints/checkpoint-1` as its
`resumed_from` source.

Paired exact-match transitions were 3 both-correct, 0 gained, 0 lost and 2
both-incorrect. The only changed prediction, `Belarus` to `Unknown`, was
incorrect in both conditions. Five questions cannot establish an accuracy
effect.

## Audited pilot

| Field | Verified value |
|---|---|
| Model | `Qwen/Qwen3-4B-Instruct-2507` |
| Revision | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Runtime | Tesla T4, compute 7.5, torch 2.14.1+cu130, CUDA 13.0 |
| Profile | natural-noisy, accumulation 8, one seed |
| Run fingerprint | `d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f` |
| Training rows | 1,000 original training rows |
| Attempted boundaries | 125 |
| Successful updates | 125 |
| Skipped updates | 0 |
| Final checkpoint | step 125 |
| Development prompts | 100, already exposed |
| Base EM / F1 | 57.00 / 66.465512 |
| Adapted EM / F1 | 63.00 / 71.000000 |
| Delta | +6.00 EM / +4.534488 F1 |
| Changed predictions | 42 / 100 |

Paired exact-match transitions were:

- both correct: 54;
- gained by the adapted model: 9;
- lost by the adapted model: 3;
- both incorrect: 34.

The net change is six additional correct development questions. The result is
measured for one trained seed and one frozen natural-noisy retrieval setting.
The 100 prompts were already exposed during development. This is not an
untouched validation set, a hyperparameter comparison, a multi-seed estimate,
or a controlled comparison with the separate 318-question baseline models.

## Audit contract

The importer derives the complete expected profile from the shared runner. It
checks seed, learning rate, LoRA rank/alpha/dropout and target modules,
NF4/FP16, sequence and generation budgets, accumulation, scheduler, optimizer,
save policy and selected counts. Run, training, comparison, export-manifest and
adapter source identities must agree across files.

Missing JSON/JSONL/native checkpoint evidence fails the audit. Only files
explicitly excluded as checkpoint/bundle binaries are reported as absent from
the compact exports.

Runtime attestation only:

- checkpoint manifests record hashes for adapter weights, optimizer, scheduler,
  RNG state, FP16 scaler, training arguments and the input bundle;
- those binary files stayed on Drive and were not downloaded into the compact
  exports, so this machine did not independently rehash them;
- model-config hashes are internally consistent in the run fingerprints, but
  the config files were not included in the compact exports.

Not established:

- equality of optimizer or scaler values immediately after restore;
- deletion of a VM followed by browser and Drive reconnection;
- multi-seed stability, parameter sensitivity or causal attribution of the gain;
- held-out confirmation or test performance.

## Evidence and replay

- [`smoke/audit.json`](../../../results/colab-2026-11-08/smoke/audit.json)
- [`smoke/audit.md`](../../../results/colab-2026-11-08/smoke/audit.md)
- [`smoke/metrics.csv`](../../../results/colab-2026-11-08/smoke/metrics.csv)
- [`smoke/paired_transitions.csv`](../../../results/colab-2026-11-08/smoke/paired_transitions.csv)
- [`pilot/audit.json`](../../../results/colab-2026-11-08/pilot/audit.json)
- [`pilot/audit.md`](../../../results/colab-2026-11-08/pilot/audit.md)
- [`pilot/metrics.csv`](../../../results/colab-2026-11-08/pilot/metrics.csv)
- [`pilot/paired_transitions.csv`](../../../results/colab-2026-11-08/pilot/paired_transitions.csv)

Replay either result from its tracked ZIP:

```bash
audit_workspace=$(mktemp -d)
.venv/bin/python -c 'from pathlib import Path; import sys; from triviaqa_rag.colab_finetuning import safe_extract_zip; safe_extract_zip(Path(sys.argv[1]), Path(sys.argv[2]))' \
  output/colab/triviaqa_colab_bundle.zip "$audit_workspace/bundle"
.venv/bin/python scripts/audit_colab_results.py \
  --archive results/colab-2026-11-08/exports/qwen3-4b-instruct-2507-nf4-fp16-pilot-v1-results.zip \
  --bundle-dir "$audit_workspace/bundle" \
  --bundle-zip output/colab/triviaqa_colab_bundle.zip \
  --output-dir "$audit_workspace/pilot-audit" \
  --profile pilot
```
