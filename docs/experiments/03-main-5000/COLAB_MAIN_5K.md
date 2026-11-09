# Main 5,000-example Qwen3 QLoRA comparison

Status: data preparation, portable bundle and output-free notebook are complete.
The T4 main run is active. Its compact export has not yet been audited, so no 5k
result is claimed. The [result note](COLAB_MAIN_RESULTS.md) remains pending.

## Entry point

Open
[`notebooks/03_colab_qlora_main.ipynb`](../../../notebooks/03_colab_qlora_main.ipynb).
The default run is:

```text
qwen3-4b-instruct-2507-nf4-fp16-main-5k-balanced-evidence-v1
```

The notebook uses one uploaded portable ZIP, a mounted
`MyDrive/ATNLP/triviaqa-rag/` directory, and no private Git clone, GitHub token,
Hugging Face token, Hub push or paid setup.

## Frozen experiment

- Model: `Qwen/Qwen3-4B-Instruct-2507`, revision
  `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Runtime: bitsandbytes NF4 double quantization and FP16; the notebook preserves
  Colab's CUDA PyTorch module and performs the NF4 preflight in the runner.
- LoRA: rank 16, alpha 32, dropout 0.05, attention and MLP projections.
- Training: 5,000 unique questions from the original training split, stable
  seed-42 order, one epoch, microbatch 1, accumulation 8, 625 attempted
  optimizer-step boundaries, learning rate `2e-4`, constant schedule and
  `adamw_torch`.
- Supervision: exact bundled Qwen chat template, prompt/padding labels `-100`,
  answer tokens and EOS supervised, 1,536-token sequence cap.
- Evidence: training-only alias-guided support plus one to four distinct,
  deduplicated BM25 alias-negative distractors. Every accepted row was fitted
  with its support and at least one distractor. The support position is
  deterministic from question ID and seed after fitting.
- Evaluation: all 318 course-test questions in original order, greedy 24-token
  generation, official TriviaQA scorer, closed-book, query-only BM25 RAG and
  explicitly gold-guided oracle.
- Versions: frozen base, historical 1k pilot adapter and new 5k adapter.
  Expected complete output: `318 x 3 conditions x 3 versions = 2,862` rows.

Alias presence and absence are lexical screens, not human evidence labels.
The historical pilot used natural top-five BM25 contexts. The new recipe uses
gold-selected support plus BM25 distractors, so comparing the 1k and 5k adapters
describes two configurations and does not isolate training-set size. The
318-question test was inspected historically and is reused, not untouched
confirmation. Bootstrap intervals describe evaluation uncertainty for one saved
model per version, not training-seed variability.

## Built artifacts

The deterministic bundle was generated from the local official archive, frozen
splits, exact bundled tokenizer and official scorer:

```text
output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip
output/colab-main-5000/triviaqa_colab_main_5000_bundle/
output/colab-main-5000/preparation_summary.json
output/colab-main-5000/protocol.json
output/colab-main-5000/frozen_selection.json
```

Current ZIP SHA-256:

```text
aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b
```

The bundle has 5,000 training rows, 954 course-test prompt rows, 318 label rows
and 318 retrieval diagnostics. The safe ZIP/manifest helpers verify every
member before the notebook imports the runner.

Build and register a new hash after any tracked source change:

```bash
.venv/bin/python scripts/prepare_colab_main.py --overwrite
```

The notebook must contain the resulting `bundle_zip_sha256` before upload.

## Colab launch and reconnect

1. Open notebook 03 in Colab and select a Tesla T4 GPU runtime.
2. Run configuration and the pinned dependency cell.
3. Mount Google Drive and grant access.
4. Upload
   `output/colab-main-5000/triviaqa_colab_main_5000_bundle.zip` with its exact
   filename.
5. Run the bundle preflight and inspect `run_dir`, pilot-adapter path, row counts
   and ZIP hash.
6. Run the main training/evaluation cell. The runner verifies the mounted Drive,
   the historical adapter at
   `MyDrive/ATNLP/triviaqa-rag/qwen3-4b-instruct-2507-nf4-fp16-pilot-v1/adapter`
   and its pinned hashes before writing the new run.
7. After completion, inspect the 318-question three-version comparison and
   download the compact JSON/JSONL/CSV export. Binary model and optimizer files
   remain on Drive.
8. After a disconnect, rerun all cells with the same bundle hash and run name.
   The highest complete compatible checkpoint is selected automatically.

A coarse T4 budget expectation comes from the historical pilot:
125 boundaries plus 200 recorded generations took about 62 minutes end to end.
Those 200 generation rows averaged 1.35 seconds, so 2,862 rows alone imply about
one hour at the same generation speed. Scaling the remaining pilot time by five
for 625 training boundaries gives an order-of-magnitude estimate of roughly
5-7 hours, excluding substantial variation from prompt lengths, model loading,
Drive I/O and session recovery. It is planning evidence, not a measured main-run
duration.

The known historical adapter pins are:

```text
adapter_model.safetensors
a78ea5a8eb1d67ca29df65fae0c41910c97e26212e45b79b72a5466ef7e4b503

adapter_config.json
41579ad71d6a8f3e8084ca6147db14ee5294005802b665a33488b44dfe98d33b
```

Missing or changed pilot evidence stops the run before training.

## Persistence and resume

Each run stores `run_config.json`, the input ZIP, native `checkpoint-N`
directories, adapters, predictions, metrics, recovery diagnostics and completion
markers under Drive. The callback saves step 1 and then every five attempted
boundaries. It completes the per-file manifest last, verifies the checkpoint,
and only then prunes older saves, retaining the latest two complete checkpoints.

Native Trainer state includes adapter, optimizer, scheduler, RNG, Trainer state
and the FP16 scaler. `save_only_model=False`, `ignore_data_skip=False`,
`save_total_limit=None`, accumulation 8 and fixed `max_steps=625` apply to
initial and resumed processes. Successful and AMP-skipped updates are stored
separately; `successful + skipped = 625` is required.

Prediction files append one fsynced physical JSON object per line. Resume skips
completed question/condition rows and drops only an unterminated final write.
Malformed complete lines fail closed. Evaluation and test labels are read only
after the final 625-step checkpoint and main adapter hashes have been verified,
and after progress confirms `successful + skipped = 625` with at least one
successful update. Resume rejects missing or stale prediction fingerprints.
Adapter switches verify PEFT keys and tensors after assignment. The notebook
stops an interrupted child with SIGINT and bounded terminate/kill fallbacks so a
re-run cannot leave an earlier trainer writing the same run.

Limits: progress since the last completed checkpoint can be lost, and a Drive
outage can defeat persistence. This workflow cannot guarantee zero loss after
the last save.

## Verification

Focused checks:

```bash
.venv/bin/python -m pytest -q tests/test_colab_main.py
.venv/bin/python -m py_compile \
  scripts/prepare_colab_main.py scripts/colab_qlora_main.py \
  triviaqa_rag/colab_main_5000.py triviaqa_rag/colab_main_analysis.py
```

The focused suite covers insertion/refill, missing support/distractors,
token-fitting rejection, deterministic support placement, label-independent test
RAG, original BM25 ranks, exact bundle counts, all three pairwise CSV paths,
stale prediction identities, canonical PEFT state assignment, per-version peak
reset, single-read condition resume, child cleanup, the successful-update gate,
completion hash linkage, protected pilot identity and clean notebook structure.

These checks establish preparation and executable integration only. They do not
establish T4 completion, memory fit, restored scaler values, live Drive
durability or any 5k scientific result.
