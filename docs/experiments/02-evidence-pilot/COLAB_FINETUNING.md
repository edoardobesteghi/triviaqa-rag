# Colab Qwen3 QLoRA pilot

## Current status — 7 November 2026

The corrected notebook is published without outputs and with a fresh-run TODO.
The user reported an earlier interrupted session restored to a 20-step checkpoint:
on 100 already-exposed development questions, base EM/F1 was 57.0/66.4655 and
adapted EM/F1 was 59.0/67.5714, with 47 changed predictions. Full exported
predictions, checkpoint and logs have not been independently audited. This
summary does not validate the corrected notebook end to end or establish a
held-out improvement. Recover the export or perform a bounded documented rerun
before selecting the final training comparison. See
[project status](../../PROJECT_STATUS.md).

The dated implementation records below describe what was verified at each stage;
their original pending checks are historical, not a claim that no user run
subsequently occurred.

Status: correction cycle implementation and CPU-side validation complete,
2 November 2026.
No Colab training run, paid GPU job, model download on this machine, commit,
publication, or production change was performed.

The entry point is
[`notebooks/03_colab_qwen3_qlora.ipynb`](../../../notebooks/03_colab_qwen3_qlora.ipynb).
It loads the verified
[`triviaqa_colab_bundle.zip`](../../../output/colab/triviaqa_colab_bundle.zip),
runs a quantized base evaluation, trains one LoRA adapter with real
forward/backward/optimizer steps, saves resumable checkpoints, and evaluates the
adapted model with the original saved prompts and the official TriviaQA scorer.

## Protocol

- Backbone: `Qwen/Qwen3-4B-Instruct-2507`; resolve the public model repository
  commit SHA once and record it before loading weights.
- Quantization: bitsandbytes NF4, 4-bit double quantization, FP16 compute. The
  target hardware class is Tesla T4; BF16 and FlashAttention2 are not forced.
- Adapter defaults: rank 16, alpha 32, dropout 0.05; q/k/v/o and MLP projection
  modules. Microbatch 1, gradient accumulation 8, sequence budget 1536.
- Profile: `full_pilot` is the default and consumes the accepted training set
  once. With 1,000 accepted examples and accumulation 8, that is 125 optimizer
  steps. `pilot20` is an explicit 20-step execution check. Both are exploratory
  settings, not tuned stopping rules or claims of an accuracy improvement.
- Supervision: the native Qwen chat template is rendered with and without the
  assistant answer. The completion must preserve the prompt prefix. Prompt and
  padding labels are `-100`; answer tokens and EOS are supervised.
- Inference: greedy decoding, at most 24 new tokens, identical rendered prompts
  and budget before and after adaptation.
- Scoring: the vendored official TriviaQA v1.0 scorer at upstream revision
  `51b53595131828a00a1fed09cca9c87f512090e2`. The scorer SHA-256 is
  `51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682`.

The tokenizer-only Qwen snapshot is pinned at repository revision
`cdbee75f17c01a7cc42f958dc650907174af0554` and bundled locally. All 100
validation prompts and both versions of all 1,000 training examples were fitted
with this exact tokenizer. Validation inputs range from 458 to 1,358 tokens.
Exact fitting required dropping one trailing chunk in five natural-noisy and
three lexical-clean training examples. Final training sequences range from 308
to 1,530 tokens for noisy and 136 to 1,530 for clean. No answer or prompt was
truncated; dropped full chunks and final lengths are recorded.

The package anchors are `transformers==5.22.1`, `peft==0.20.0`,
`accelerate==1.15.0`, `bitsandbytes==0.50.2`, and
`safetensors==0.8.0`. The notebook preserves Colab's CUDA-enabled PyTorch,
checks the same loaded Torch object, version, CUDA version, and distribution
metadata before and after installation, and fails with a restart instruction if
the package step changes Torch. The exact runtime is included in the run
manifest and checkpoint fingerprint.

Primary references checked:

- [Qwen3-4B-Instruct-2507 model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507)
- [Transformers bitsandbytes integration](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)
- [PEFT quantization guide](https://huggingface.co/docs/peft/main/en/developer_guides/quantization)
- [bitsandbytes installation guide](https://huggingface.co/docs/bitsandbytes/main/installation)
- [Transformers 5.22.1 on PyPI](https://pypi.org/project/transformers/5.22.1/)
- [PEFT on PyPI](https://pypi.org/project/peft/)
- [Accelerate on PyPI](https://pypi.org/project/accelerate/)
- [bitsandbytes on PyPI](https://pypi.org/project/bitsandbytes/)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

## Data contract

The source remains the prescribed original archive and split manifest:

- Training source: original `wikipedia-train.json[7900:]`.
- Development evaluation: original validation `[0:100]`.
- Test: the 318-question test is not read or included in the bundle.
- Confirmation reserve: not read.

Training IDs are selected without replacement by a stable seed and question-ID
hash. The same 1,000 underlying questions exist in both training arms:

- `natural_noisy`: top five BM25 chunks from the question-associated Wikipedia
  documents, ranked from question text only.
- `lexical_clean`: up to five BM25-ranked chunks whose normalized text contains
  an accepted alias for the same question.

The clean arm is still weak automatic supervision. Alias occurrence does not
prove that the passage is sufficient, necessary, unambiguous, or human-verified.
The natural noisy bundle has a lexical alias hit for 869/1,000 questions; the
clean arm has at least one context for 994/1,000. Six clean-arm rows retain the
same ID and use `(none available)` rather than silently changing the sample.
No synthetic counterfactual examples are generated.

Validation retrieval and prompt construction are query-only. Gold labels are in
`validation_answers.jsonl`; `validation_prompts.jsonl` has no answer, target, or
accepted-answer field. The notebook reads labels only after generation.

The first 100 validation questions were inspected in earlier work. Their use here
is development evaluation. Results cannot be described as held-out confirmation.

## Bundle

The compact bundle is generated with:

```bash
.venv/bin/python scripts/prepare_colab_finetuning.py --overwrite
```

It contains:

```text
output/colab/
  preparation_summary.json
  triviaqa_colab_bundle.zip
  triviaqa_colab_bundle/
    colab_finetuning.py
    manifest.json
    protocol.json
    source_summary.json
    data_summary.json
    train_examples.jsonl
    validation_prompts.jsonl
    validation_answers.jsonl
    validation_retrieval.jsonl
    scorer/
    tokenizer/
```

Current ZIP SHA-256:

```text
1d4b9d6d842479519af6bac55ec33e23b73fc39998524b0b9718bdc8bf26eae2
```

The notebook embeds this exact hash. Rebuilding the bundle therefore requires
updating `EXPECTED_BUNDLE_ZIP_SHA256` in the configuration cell. ZIP members must
be relative, non-duplicate, non-symlink regular files; extraction has bounded
member and uncompressed-size limits. The manifest then verifies every extracted
file before the bundled Python helper is imported.

Current content hashes:

```text
train_examples.jsonl
dcabc2c9e4620791735d521f86c4239a0ace87f4de953429cc848572109c83e3

validation_prompts.jsonl
839bda53df997ee37307097f028c615a9c64384f2e79c51c7d57ae3e532f742d

validation_answers.jsonl
5fd747bbe99d93b2ffc5d03e84828ac964ed3f4c2ba0f3bbbf681645c345cf70
```

## Run on Colab

1. Upload `notebooks/03_colab_qwen3_qlora.ipynb` to Colab.
2. Select **Runtime > Change runtime type > GPU**. The observed target is a
   Tesla T4 with 14.56 GiB total memory.
3. Run the cells in order. Upload
   `output/colab/triviaqa_colab_bundle.zip` when requested.
4. Retain the exported run ZIP and receipt before disconnecting.

For an interrupted session, use the same notebook, bundle, `RUN_NAME`, model
revision, arm, and training settings. Set `RESUME=True` before rerunning. The
checkpoint contains the adapter, optimizer, scheduler, scaler, RNG states, and
the current example order, as well as a fingerprint of the bundle, model
revision, model config, package/runtime versions, selected training IDs, prompt
protocol, arm, seed, and training settings. The saved run manifest is restored
instead of being replaced by a blank skeleton. If training crashed before the
first checkpoint, the compatible manifest and completed baseline evaluations
are reused and training restarts from step 0 with that explicitly reported.

Colab-local files disappear with the runtime. In a new session, either mount
Drive and set `RESTORE_RUN_DIR` to the saved run directory, or upload/extract the
exported run ZIP and set `RESTORE_RUN_DIR` to that extracted directory.
`RESUME=True` with no recoverable manifest stops with these instructions.

PEFT adapter checkpoints use `get_peft_model_state_dict` and
`set_peft_model_state_dict`. Saved, checkpointed, and loaded key sets must match
exactly, contain no `.default` adapter-name suffix, and round-trip every tensor
byte-for-byte before optimization continues.

To train the clean arm, change both `TRAIN_ARM="lexical_clean"` and `RUN_NAME`.
The model, seed, evaluation prompts, and decoding settings should remain fixed
for a matched comparison.

To run the short execution check, set `TRAIN_PROFILE="pilot20"` and use a new
`RUN_NAME`. The full-pilot profile consumes 1,000 examples in 125 steps; the
20-step profile consumes 160 examples. The last accumulation segment uses its
actual microbatch count for loss normalization and reporting.

Drive use is opt-in through `SAVE_TO_DRIVE=True`, which explicitly mounts Drive
and stores the run in a dedicated folder. The default is Colab-local output plus
an explicit download. There is no automatic Hub, GitHub, or cloud publication.

## Local verification and remaining GPU checks

The following checks passed locally on the real 2.5 GB archive and compact
bundle:

```bash
.venv/bin/python scripts/prepare_colab_finetuning.py --overwrite
.venv/bin/python -m pytest
```

A separate `nbformat` schema validation compiles all ten code cells. Local
checks cover deterministic selection, split disjointness, validation origin
`0:100`, training origin in the original train remainder, prompt independence
from gold labels, no evaluation answer fields, answer-only label masking,
padding masks, EOS/newline trimming, archive traversal, ZIP traversal, portable
helper imports, canonical PEFT state round trips, actual notebook fingerprint
construction, saved-manifest restoration, and epoch-tail accumulation counts.

The real Qwen tokenizer audit reads every shipped example and verifies its stored
token count and answer-label count. An isolated CPU PEFT 0.20.0 test on a
randomly initialized tiny GPT-2 LoRA model confirmed canonical keys and
byte-exact `get_peft_model_state_dict`/`set_peft_model_state_dict` round trips.
The notebook tests also execute its own fingerprint builder, manifest restore
merge, Torch identity guard, manifest verifier, and full/tail accumulation-count
functions.

Detailed local logs are stored under `output/colab/`, including:

- `tokenizer_audit.log`
- `peft_state_roundtrip.log`
- `pytest.log`
- `notebook_validation.log`
- `bundle_audit.log`
- `preservation_report.json`

Not verified locally:

- Model revision resolution and package installation in the current Colab image.
- CUDA bitsandbytes kernels and the Torch-preservation check in the real Colab
  package environment.
- T4 memory fit at sequence budget 1536 for Qwen3-4B NF4 with gradient
  checkpointing.
- One actual LoRA forward/backward/optimizer step.
- Generation parity, adapted EM/F1, adapter reload after a fresh runtime, and
  resume after an interrupted Colab session.

Those checks require the notebook to execute on Colab and must be reported from
the exported run, not inferred from local tests.

## Colab dependency-check fix — 3 November 2026

A user run stopped at global `pip check` with exit code 1; the traceback alone did not identify the conflicting packages. The installation cell now prints global diagnostics and independently validates the transitive, marker-aware dependency graph rooted at the training packages, Torch and NumPy. Relevant missing/incompatible dependencies still stop execution; unrelated Colab package conflicts no longer stop it by themselves. Torch identity and NF4 CUDA checks remain mandatory. Updated targeted suite: 25 passed; notebook schema/syntax passed. Real Colab rerun remains pending.

For an existing Colab copy, replace the entire installation cell with `output/colab/02_install_dependencies.py`, then rerun that cell. The data ZIP is unchanged.

## FP16 overflow recovery — 3 November 2026

The first user training step completed with loss 2.1571 and peak allocated memory 7.433 GiB; the next attempt stopped at a non-finite gradient norm. This establishes one real optimizer step on T4, not successful full training. Overflow is a candidate explanation; no completed before/after evaluation is available.

The notebook now starts GradScaler at 1024 and checks unscaled gradients before clipping. AMP-detected inf/nan skips the update, reduces scale and retries the same examples (at most eight retries). Optimizer-step/example counters and the scheduler advance only after success. Non-finite loss or persistent overflow still fails explicitly. Retry events are saved in amp_events.jsonl. AMP settings are fingerprinted; default run name is now qwen3-4b-instruct-2507-qlora-full-pilot-amp-v3. Start a fresh runtime/run for this policy; do not rerun adapter construction on the already-wrapped in-memory model.

Root executed the actual notebook finish_amp_step function using a real CPU Torch GradScaler: an injected infinite gradient left weights unchanged and halved scale; a finite retry updated weights. Targeted tests: 25 passed, notebook schema passed. Corrected T4 execution is still pending. Bundle unchanged.
