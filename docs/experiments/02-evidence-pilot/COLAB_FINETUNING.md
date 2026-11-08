# Resumable Colab Qwen3 QLoRA

## Current entry point

The current notebook is
[`notebooks/02_colab_qlora_resumable.ipynb`](../../../notebooks/02_colab_qlora_resumable.ipynb).
It replaces the earlier custom-loop notebook. The old local GPU smoke notebook
was also retired into the pre-edit backup; its imported result remains historical
evidence.

The workflow uses the native Transformers `Trainer` and PEFT checkpoint format.
An earlier custom `checkpoint.pt` is a different format and is not resumed by
this workflow. Keep old runs for history; start the new smoke or pilot with its
own run name.

Status at the 8 November 2026 audit checkpoint: the real Tesla T4 two-process
smoke completed and passed local import. The original receipts retain
step 0-to-1 followed by fresh-process step 1-to-2, with two successful updates
and zero skipped updates. The compact JSON export passed manifest, fingerprint,
prediction, official-scorer and checkpoint-accounting checks. See the
[audited smoke](../../../results/colab-2026-11-08/smoke/audit.md).

The natural-noisy pilot completed 1,000 rows and 125 attempted boundaries with
accumulation 8. It recorded 125 successful updates, zero skips, and final
checkpoint step 125. On the same 100 already-exposed development prompts,
official EM/F1 changed from 57.00/66.4655 to 63.00/71.00, with 42 changed
predictions, 9 gains and 3 losses. The
[pilot audit](../../../results/colab-2026-11-08/pilot/audit.md) preserves the
complete predictions and official-score recomputation.

The user-reported earlier 20-step development result remains preliminary:
base EM/F1 57.0/66.4655 and adapted 59.0/67.5714 on 100 already-exposed
development questions, with 47 changed predictions. Its complete export has not
been audited. It neither validates this workflow nor establishes held-out
improvement.

## Fixed protocol

- Model: `Qwen/Qwen3-4B-Instruct-2507`.
- Revision: `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Compute: bitsandbytes NF4 4-bit with double quantization and FP16 on T4.
- LoRA: rank 16, alpha 32, dropout 0.05, attention and MLP projections.
- Supervision: bundled Qwen chat template, prompt and padding labels `-100`,
  answer tokens plus EOS supervised, no answer/prompt truncation.
- Data: the same original 1,000 training IDs; development prompts are
  validation `[0:100]`. Test and confirmation reserve are not read.
- Retrieval: frozen natural-noisy or lexical-clean contexts from the compact
  bundle. The lexical arm is a weak automatic screen, not verified evidence.
- Evaluation: identical saved prompts, greedy decoding, 24 new tokens, official
  TriviaQA scorer.
- Package anchors: Transformers 5.22.1, PEFT 0.20.0, Accelerate 1.15.0,
  bitsandbytes 0.50.2, safetensors 0.8.0.

The trainer uses `save_only_model=False`, `ignore_data_skip=False`,
`optim="adamw_torch"`, constant scheduling, seed 42, microbatch 1, and fixed
`max_steps` on initial and resumed processes. It retains Trainer adapter,
optimizer, scheduler, RNG, Trainer state, and FP16 scaler files.

The small private trainer subclass appends
`accelerate.utils.GradScalerKwargs(init_scale=1024)` to
`Trainer._build_accelerator_args`. This is guarded by the exact package pins and
is called out as an internal API dependency, not a stable public API. The saved
scaler is loaded by Trainer on resume and is not reset afterward.

Transformers increments `global_step` even when AMP skips an update. The
callback records successful and skipped updates separately across resume. The
smoke passes only after two successful updates, not merely two step boundaries.

## Profiles

`smoke` is the default first test:

- two training examples, accumulation 1, two optimizer-step boundaries;
- five development questions;
- checkpoint every boundary;
- process one deliberately stops after verified step 1;
- a fresh process resumes to step 2 and completes base/adapted evaluation;
- rerunning a completed smoke is idempotent;
- no accuracy claim is made.

`pilot` uses a separate run name and fingerprint:

- 1,000 training examples, accumulation 8, one epoch, 125 step boundaries;
- all 100 development prompts;
- checkpoint at step 1 and then at most every five boundaries;
- base and adapted evaluation reuse completed per-question predictions after a
  disconnect.

The two profiles never share adapter weights or checkpoints. Old custom-loop
checkpoints also cannot enter either profile.

## Persistent Drive state

The notebook requires a mounted
`/content/drive/MyDrive/ATNLP/triviaqa-rag/<run-name>` directory. Each run stores:

```text
run_config.json
run_state.json
input/triviaqa_colab_bundle.zip
checkpoints/checkpoint-N/
adapter/
predictions/{base,adapted}.jsonl
metrics/{training,base,adapted}.json
comparison.json
RUN_COMPLETE.json
```

The bundle, config, predictions, metrics and checkpoints stay on Drive. Base
model weights may stay in Colab's transient Hugging Face cache. Dataset and
tokenization objects remain in RAM.

Every native save is verified after Trainer writes it. The callback checks
adapter config and safetensors, optimizer, scheduler, RNG, Trainer state, and
FP16 scaler; writes a per-file hash manifest; and writes `COMPLETE.json` last.
Native `save_total_limit` is `None` because Trainer rotates before the callback.
The callback prunes only after the new checkpoint verifies and keeps the latest
two completed checkpoints.

On reconnect, the runner scans native checkpoint directories, verifies manifest
hashes, fingerprint and Trainer-state step, and selects the highest complete
valid step. An incomplete or corrupt latest save is quarantined and the latest
valid checkpoint is resumed. A changed model, bundle, selected data, arm,
supervision, LoRA or training/evaluation setting fails before model training or
evaluation modifies the run.

Evaluation appends one question per fsynced physical JSONL line. On resume, only
an unterminated final write is discarded; parsing is by physical LF only, so
Unicode line separators inside JSON strings remain data. Malformed completed
lines fail before the incomplete tail is truncated. This avoids repeating
completed baseline or adapted questions.

Drive is enforced twice: the notebook requires `/content/drive` itself to be a
mount and the run path to resolve inside mounted `MyDrive`; the production
runner repeats that check before writing run configuration or training state.
A locally created directory named `MyDrive` is rejected. The CPU proof does not
use this production path.

The smoke launcher receives the exact configured `--run-dir`, including its
profile-derived run name; it no longer reconstructs a path from the parent
directory. If process one committed step 1 but died before writing its receipt,
a retry recognizes the reached stop boundary before model loading or training
and records `stop_boundary_already_reached`. A completed smoke receipt is
accepted only after re-verifying run config, artifact hashes and the final
checkpoint; stale process claims are replaced with the verified state.

Checkpoint verification requires every native file to be present in the hash
inventory, including `scaler.pt` for FP16 runs. It checks integer step and
progress counters, requires
`successful_updates + skipped_updates == trainer global_step`, and records
selected/rejected checkpoint diagnostics instead of silently restarting.

Persistence has limits: progress after the last completed checkpoint can be
lost, and Colab/Drive can fail. A completion hash detects changed or incomplete
bytes, not future server-side loss.

## Bundle

Build deterministically from the existing frozen data:

```bash
.venv/bin/python scripts/prepare_colab_finetuning.py --overwrite
```

The bundle preserves the current training examples, validation prompts and
answers, retrieval records, tokenizer, and official scorer bytes. It adds:

```text
colab_qlora_resume.py
colab_checkpoint_smoke.py
```

Current ZIP SHA-256:

```text
c0e58388878d3e846d23d554c25ddefadd33a8d54a9cb9171259e49c34b918e9
```

The notebook embeds this hash, verifies the uploaded ZIP, reuses
`safe_extract_zip`, and verifies every manifest file before importing training
code. No private repository clone or access token is used.

## Run on Colab

1. Open
   `notebooks/02_colab_qlora_resumable.ipynb` in Colab.
2. Select a T4 GPU runtime.
3. Run configuration and dependency cells. The notebook preserves Colab's CUDA
   PyTorch and performs an actual NF4 CUDA round trip before loading weights.
4. Mount Drive and grant the requested access.
5. Upload `output/colab/triviaqa_colab_bundle.zip`.
6. Run the default smoke cell. It launches two fresh runner processes, verifies
   step-1 recovery and step-2 completion, and evaluates five development items.
7. Inspect `smoke_receipt.json`, `comparison.json`, metrics, predictions and both
   checkpoint markers.
8. For the pilot, change only `TRAIN_PROFILE = "pilot"` and run the configuration
   through the runner cell. The pilot run directory is separate.

After a disconnect, use the same notebook, bundle, model revision, arm, profile
and run name. Re-run setup and the runner cell. The same run directory resumes
automatically; there is no separate fragile `RESUME=True` manual path.

## Local verification

The required isolated CPU proof is:

```bash
/private/tmp/triviaqa-colab-cpu-check/bin/python \
  scripts/colab_checkpoint_smoke.py --cpu-proof-dir /private/tmp/cpu-proof
```

It trains a randomly initialized tiny GPT-2 LoRA model on fixed synthetic
tensors with dropout. It compares uninterrupted step 2 against a fresh-process
stop-at-step-1/resume-to-step-2 run. Adapter tensors, recursive Adam state,
scheduler state, and progress must match. It then reruns the resume leg to check
idempotence. This is CPU Trainer/PEFT evidence only.

Repository checks:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m py_compile \
  scripts/colab_qlora_resume.py scripts/colab_checkpoint_smoke.py
```

Tests cover answer-only masks, padding masks, exact Qwen tokenizer fit, official
scorer provenance, actual-bundle dataclass bootstrap, comparable Torch identity,
checkpoint corruption and fallback, missing scaler/hash inventory, malformed
progress, pruning safety, config mismatch, physical-LF JSONL recovery, real
Drive containment, exact run-dir routing, completed-run artifact reentry,
stale-receipt rejection, stop-boundary retry, notebook syntax/output-free status,
and portable bundle consistency.

Not independently repeated on this local workstation:

- Qwen3-4B NF4 weights, T4 memory fit, and real forward/backward;
- FP16 GradScaler creation and native scaler restoration on CUDA;
- live Drive mount and durability;
- real five- or 100-question generation;
- checkpoint binary contents, restored optimizer values and restored scaler
  values, which stayed on Drive.

The compact T4 smoke verifies the real integration path and original two-process
receipts. Its checkpoint binaries stayed on Drive, so their recorded hashes were
not rehashed locally. It did not independently compare restored scaler values or
delete and reconnect a VM. Do not describe the five-question smoke as accuracy
evidence. The 100-question result is one-seed development evidence on a frozen
natural-noisy setting; it is not held-out confirmation.

## Verified references

Ponytail guidance was read at
`dietrichgebert/ponytail@96608e078b2d5ea607c5c3b8b5a54d1c1fba6846`,
`skills/ponytail/SKILL.md`. It informed the small native-Trainer design; it is
not installed globally.

- [Transformers 5.22.1 Trainer](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/trainer.py)
- [Transformers 5.22.1 training arguments](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/training_args.py)
- [Accelerate 1.15 GradScaler arguments](https://github.com/huggingface/accelerate/blob/v1.15.0/src/accelerate/utils/dataclasses.py)
- [Accelerate 1.15 optimizer wrapper](https://github.com/huggingface/accelerate/blob/v1.15.0/src/accelerate/optimizer.py)
- [PEFT 0.20 checkpoint guide](https://github.com/huggingface/peft/blob/v0.20.0/docs/source/developer_guides/checkpoint.md)
- [Google Colab runtime FAQ](https://research.google.com/colaboratory/faq.html)
