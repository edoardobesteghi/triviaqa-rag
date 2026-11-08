# Colab Qwen3 results checkpoint, 8 November 2026

## Scope

This note records the audited Tesla T4 integration smoke from the current
resumable QLoRA workflow. It does not record a pilot outcome. The started
natural-noisy pilot has 1,000 training rows, 125 attempted optimizer-step
boundaries, accumulation 8, and the same 100 exposed development prompts before
and after adaptation.

The compact source ZIP has SHA-256
`58135cc33c8556fc27bb2c2fba05b54aa0bb42ecb2d4ade557972e11013f2de5`.
Its 25 manifest-listed JSON/JSONL files were copied unchanged into
[`results/colab-2026-11-08/smoke/raw/`](../../../results/colab-2026-11-08/smoke/raw/).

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

The import audit derives the complete expected smoke/pilot profile from the
shared runner rather than trusting a self-consistent copied config. It checks
seed, learning rate, LoRA rank/alpha/dropout and target modules, NF4/FP16,
sequence and generation budgets, accumulation, scheduler, optimizer, save
policy and selected counts. Run, training, comparison, export-manifest and
adapter source identities must agree across files.

Paired exact-match transitions were:

- both correct: 3;
- gained by the adapted model: 0;
- lost by the adapted model: 0;
- both incorrect: 2.

The only changed prediction, `Belarus` to `Unknown`, was incorrect in both
conditions. Five questions cannot establish an accuracy effect.

## Claims and limits

Verified:

- real T4 model loading, NF4 execution, training and generation;
- two consecutive successful optimizer updates with no AMP skip;
- a fresh runner process resumed checkpoint step 1 and completed step 2;
- JSON evidence matched the export manifest and compact bundle contract;
- base/adapted prompts matched, and official TriviaQA scoring recomputed exactly.

Runtime attestation only:

- the checkpoint manifests record hashes for adapter weights, optimizer,
  scheduler, RNG state, FP16 scaler, training arguments and the input bundle;
- those binary files stayed on Drive and were not downloaded into the compact
  export, so this machine did not independently rehash them;
- the model-config hash is internally consistent in the run fingerprint, but the
  model config itself was not included in the compact export.

Missing JSON/JSONL/native checkpoint evidence fails the audit. Only the files
explicitly excluded as checkpoint/bundle binaries are reported as absent from
the compact export.

Not established:

- equality of optimizer or scaler values immediately after restore;
- deletion of a VM followed by browser and Drive reconnection;
- pilot training health or development accuracy;
- held-out confirmation or test performance.

The exact audit, metric table and per-question paired table are:

- [`audit.json`](../../../results/colab-2026-11-08/smoke/audit.json)
- [`audit.md`](../../../results/colab-2026-11-08/smoke/audit.md)
- [`metrics.csv`](../../../results/colab-2026-11-08/smoke/metrics.csv)
- [`paired_transitions.csv`](../../../results/colab-2026-11-08/smoke/paired_transitions.csv)

## Pending pilot

The same audit route is ready for the pending export. It will report the 125
attempted boundaries separately from successful and skipped updates, recompute
official metrics from all 100 exposed development labels, and preserve the raw
JSON/JSONL evidence. No pilot number is assumed here.
