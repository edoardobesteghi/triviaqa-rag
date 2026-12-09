# Qwen3 QLoRA development pilot on Colab

We fine-tuned `Qwen/Qwen3-4B-Instruct-2507` on 1,000 TriviaQA training questions and evaluated the base and adapted model on the same 100 previously inspected validation questions. With the original BM25 passages, exact match rose from 57.00% to 63.00% and token F1 from 66.47% to 71.00%. Nine answers became exact matches and three lost exact match. These results describe one training seed on a development slice. The [pilot audit](../../../results/colab-2026-11-08/pilot/audit.md) records the configuration and counts. The [main comparison](../03-main-5000/COLAB_MAIN_RESULTS.md) evaluates the saved adapter on the 318-question course test.

## Run the notebook

1. Open the [resumable QLoRA notebook](../../../notebooks/02_colab_qlora_resumable.ipynb) in Google Colab and select a T4 GPU runtime. Download the [input bundle](../../../output/colab/triviaqa_colab_bundle.zip) with the filename `triviaqa_colab_bundle.zip`.
2. Start with `TRAIN_PROFILE = "smoke"` and `TRAIN_ARM = "natural_noisy"`. Run the configuration and dependency cells, then mount Google Drive. The notebook keeps Colab's CUDA build of PyTorch and checks that NF4 quantization works on the GPU.
3. Run the upload cell and select the ZIP when prompted. The notebook verifies its SHA-256 digest and checks the contents against the bundled manifest.
4. Run the recovery and evaluation cell. The smoke profile trains on two examples, stops after one update, then resumes in a fresh process for a second update. It evaluates five development prompts to exercise the inference and scoring path. The [smoke audit](../../../results/colab-2026-11-08/smoke/audit.md) records both successful updates on a T4.
5. For the reported experiment, change `TRAIN_PROFILE` to `"pilot"`, keep `TRAIN_ARM = "natural_noisy"`, and rerun the configuration through the evaluation cell. The pilot has its own run directory and starts from the base model. The final inspection cell displays the paired development scores. Set `EXPORT_RUN = True` to download a ZIP of the completed run directory.

## Training and evaluation

| Setting | Published pilot |
|---|---|
| Base revision | `cdbee75f17c01a7cc42f958dc650907174af0554` |
| Quantization | bitsandbytes NF4 with double quantization and FP16 compute |
| Adaptation | LoRA rank 16, alpha 32, dropout 0.05 on attention and MLP projections |
| Training | One epoch, seed 42, batch size 1, gradient accumulation 8, 125 successful updates |
| Supervision | Native Qwen chat template with loss on the answer and EOS, masking prompt and padding tokens |
| Context | Natural top-five BM25 retrieval over each question's associated Wikipedia documents |
| Evaluation | Identical saved prompts for both versions, greedy decoding, up to 24 new tokens, official TriviaQA scoring |

The bundle includes the original training selection, the first 100 validation questions and their prepared prompts, tokenizer files and the official scorer. Its SHA-256 is `c0e58388878d3e846d23d554c25ddefadd33a8d54a9cb9171259e49c34b918e9`. The notebook also supports a `lexical_clean` training arm. The published pilot used `natural_noisy` throughout.

## Resume after a disconnect

In a new T4 session, select the same profile, arm, model revision, bundle and run name. Run the setup, mount the same Drive and rerun the recovery cell. Under `MyDrive/ATNLP/triviaqa-rag/<run-name>`, the pilot saves a native Transformers checkpoint at step 1 and every five steps thereafter. It retains the latest two verified checkpoints. The runner resumes from the highest compatible checkpoint and reuses completed predictions for each model. Work since the last complete save may need to run again.

Each complete checkpoint includes the adapter, optimizer, scheduler, random-number state, trainer state and FP16 loss scaler. The run records successful and skipped updates separately because the trainer can advance its step counter even when mixed precision skips an update. The 125-step pilot recorded zero skips. The published compact audit checks the predictions, official scores and checkpoint metadata. The native checkpoint binaries were retained on Drive.

## Software and credits

The notebook pins Transformers 5.22.1, PEFT 0.20.0, Accelerate 1.15.0, bitsandbytes 0.50.2 and safetensors 0.8.0. It uses the native checkpoint format with a small trainer subclass that sets the initial FP16 loss scale to 1,024 through Accelerate. The subclass depends on the pinned version of `Trainer._build_accelerator_args`. [Transformers Trainer](https://github.com/huggingface/transformers/blob/v5.22.1/src/transformers/trainer.py) · [Accelerate scaler configuration](https://github.com/huggingface/accelerate/blob/v1.15.0/src/accelerate/utils/dataclasses.py) · [PEFT checkpoint format](https://github.com/huggingface/peft/blob/v0.20.0/docs/source/developer_guides/checkpoint.md)

The Ponytail guidance from `dietrichgebert/ponytail` informed the choice to build on the native Transformers trainer. [Ponytail guidance at the revision consulted](https://github.com/dietrichgebert/ponytail/blob/96608e078b2d5ea607c5c3b8b5a54d1c1fba6846/skills/ponytail/SKILL.md) · [TriviaQA scorer attribution and license](../../../triviaqa_rag/vendor/TRIVIAQA_NOTICE.md)
