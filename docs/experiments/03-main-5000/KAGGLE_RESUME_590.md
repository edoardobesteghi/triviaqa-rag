# Kaggle continuation from checkpoint 590

This guide covers the private transfer artifacts and notebook for continuing the
existing 5k TriviaQA run on Kaggle. It does not claim that the native checkpoint
has loaded on Kaggle or that the remaining training/evaluation has executed.

The prepared private draft is [TriviaQA - resume checkpoint 590](https://www.kaggle.com/code/edoardobesteghi/triviaqa-resume-checkpoint-590/edit).
Its inputs are the private [native recovery dataset](https://www.kaggle.com/datasets/edoardobesteghi/triviaqa-native-recovery-590-binary)
and [launcher support dataset](https://www.kaggle.com/datasets/edoardobesteghi/triviaqa-kaggle-resume-support-590).

## Fixed experiment

- Main run:
  `qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1`.
- Run fingerprint:
  `d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0`.
- Source checkpoint: step 590, 590 successful updates, zero skipped updates.
- Checkpoint manifest SHA-256:
  `16f4b61a17e576a6708bb9852702584645f050027e5db92be1dcb6c87c665874`.
- Model: `Qwen/Qwen3-4B-Instruct-2507` at revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Training continues to the fixed 625-boundary budget with the original
  microbatch 1, accumulation 8, NF4/FP16 and LoRA settings.
- The runner resumes native optimizer, scheduler, scaler, RNG and Trainer state.
  It never falls back to step 0 from the Kaggle path.
- Trainer timing after a resumed process measures only that resumed segment; it
  is not presented as the total wall-clock time of the original 5,000-example
  training.
- After step 625 succeeds, the frozen base, historical 1k adapter and main 5k
  adapter are evaluated on 318 questions under closed-book, query-only RAG and
  oracle: `318 x 3 x 3 = 2,862` rows.

The course test was inspected in earlier work and is reused. The historical 1k
adapter used a different context recipe, so the 1k-versus-5k comparison does not
isolate training-set size. Bootstrap intervals describe evaluation uncertainty
for one saved model per version, not training-seed variation.

## Private inputs

The fixed input bundle is:

```text
output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip
17,623,782 bytes
SHA-256 aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b
```

The small support archive is:

```text
output/kaggle-resume-590/triviaqa-kaggle-support-590.zip
SHA-256 fb974fe0f468c7ac6ef79ffb1caae8c26f89ec97f4882dd2c3c9b11a5df0c6c2
```

The private native recovery archive is:

```text
output/kaggle-resume-590/triviaqa-main-590-native-recovery.zip.bin
504,204,758 bytes
SHA-256 5fb1612bf40062634a3564519b99c1ca351141a3f4215e3e13c7ed887150ef7b
```

The `.zip.bin` upload preserves the ZIP bytes and prevents Kaggle from recursively
unpacking the inner original input ZIP. The ordinary `.zip` remains the local
preparer output; copy it to `.zip.bin` before uploading.

It contains the exact input bundle, native step-590 checkpoint and historical
pilot adapter. It contains model and optimizer state and must remain private.
Its preparation rehashes every file against the checkpoint manifest and the
separate transfer manifest. The audit of the recovered source is
[`RECOVERED_INPUT_AUDIT.json`](../../agent-work/kaggle-resume-20261109/RECOVERED_INPUT_AUDIT.json).

To rebuild the artifacts from the recovered source directories:

Use a fresh output directory when rebuilding the native archive; the preparer
preserves existing recovery archives.

```bash
.venv/bin/python scripts/prepare_kaggle_resume_590.py \
  --output-root output/kaggle-resume-590 \
  --source-run-dir /private/tmp/triviaqa-kaggle-recovery-20261109/main/qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1 \
  --pilot-adapter-dir /private/tmp/triviaqa-kaggle-recovery-20261109/pilot/qwen3-4b-instruct-2507-nf4-fp16-pilot-v1/adapter \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip
```

## Kaggle setup

1. Create a private Kaggle notebook with a Tesla T4 accelerator and Internet
   enabled.
2. Upload the support ZIP and initial native `.zip.bin` recovery file as private Kaggle
   inputs. Kaggle may either attach the ZIP files or unpack them into
   directories; the notebook accepts exactly one verified form of each.
3. Import `notebooks/04_kaggle_qlora_resume_590.ipynb`. It has no saved outputs
   or execution counts.
4. Run the cells in order. The first GPU cell selects one visible T4 before
   importing PyTorch, installs only the five pinned training packages and checks
   the imported CUDA PyTorch record before and after the package step.
5. The validation cell stages mutable files under `/kaggle/working`; it does not
   modify `/kaggle/input`. It exits before model loading and reports the selected
   checkpoint plus any rejected checkpoint diagnostics.
6. Run the training/evaluation cell. Child output is streamed to the notebook.
   Interrupting the cell sends `SIGINT` to the child process group and uses
   bounded terminate/kill fallbacks.
7. Keep the generated native and compact ZIPs as notebook outputs or download
   them before ending the session.

Kaggle's observed runtime for this setup is Python 3.13.16 and
`torch 2.11.0+cu130`; the original Colab process recorded `torch 2.14.1+cu130`.
The migration record preserves both environments, the original checkpoint
anchor and the actual Kaggle packages. It does not claim bitwise equivalence.

## Reconnecting

`/kaggle/working` alone is not durable across an abrupt reset. On a clean stop,
save a notebook version containing `triviaqa-main-native-recovery.zip.bin`, or
download that archive. In the next session attach the same support ZIP and the
saved native output instead of only the original step-590 archive, then rerun all
cells.

If `/kaggle/working` still exists, the launcher uses the highest complete
same-run checkpoint at or above step 590. If it was lost, the launcher restores
the complete checkpoint in the attached native archive. A missing, partial,
incompatible or symlinked working tree stops before training. The runner cannot
guarantee retaining progress after the latest completed checkpoint.

When a later native export is created, it preserves the latest two verified
checkpoints, including checkpoints 620 and 625 for a completed run. The original
step-590 transfer remains unchanged and contains only the required 590 state.
The native export is produced before completion verification so an interrupted
run remains recoverable. A final compact result is created only after the
original complete-run verifier accepts the 625 checkpoint, completion marker,
adapter and frozen evidence inventory.

Evaluation JSONL append is row-safe. A resumed evaluation rejects stale
question/condition fingerprints and does not duplicate completed rows. Training
and test labels are consumed only after the fixed final checkpoint and adapter
hashes are verified.

## Validation

Focused checks:

```bash
.venv/bin/python -m pytest -q tests/test_kaggle_resume.py
.venv/bin/python -m py_compile \
  triviaqa_rag/kaggle_resume.py \
  scripts/kaggle_qlora_resume_590.py \
  scripts/prepare_kaggle_resume_590.py \
  tests/test_kaggle_resume.py
```

The focused tests cover the real 25-file input bundle bootstrap, empty-output
notebook syntax, support-manifest and individual support-source hashes for ZIP
or unpacked input, unsafe ZIP paths and symlinks, exact
step-590/missing-state failures, wrong fingerprints, no step-0 fallback, higher
verified continuation, single-GPU migration provenance and non-destructive
working-tree conflicts.

After a compact result export is available on Kaggle, use explicit migration mode
for its audit:

```bash
.venv/bin/python scripts/audit_colab_main_results.py \
  --archive triviaqa-main-compact-results.zip \
  --bundle-zip output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip \
  --output-dir results/colab-main-2026-11-08/kaggle \
  --migration-mode
```

Still unverified until a real Kaggle execution: Python 3.13 native loading by
PyTorch 2.11, checkpoint optimizer/scaler/RNG restore, NF4 forward/backward and
generation, remaining time/memory, abrupt-session persistence and final 5k
metrics.
