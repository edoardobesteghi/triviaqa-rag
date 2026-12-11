# Inkling 2 Mini on the 318 course-test questions

**Status:** protocol frozen on 16 December 2026; GPU run pending. To run it, follow the [runbook](RUNBOOK.md).

## The question

How does a much larger model with a built-in "thinking" mechanism compare with Qwen3-4B on our task, in accuracy and in compute per question? Is it more accurate but slower?

[Inkling 2 Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (Thinking Machines, released 20 November 2026, Apache 2.0) spends extra compute in two separate ways:

- **Looping (fixed).** The model stores 24 layers but runs the middle 12 three times for every token. This adds no words: each token costs about as much compute as a 5.4B-parameter model, though one pass uses 3.4B parameters. It can't be switched off.
- **Reasoning tokens (adjustable).** The model writes a hidden chain of thought before answering. A *reasoning effort* setting controls how much: `none`, `low`, `high` and others, with `high` the default. The model card says even the minimum doesn't switch reasoning off completely.

The model is a mixture of experts with 26.4B parameters in total, against 4B for Qwen3-4B. Each token uses 8 of 128 expert blocks.

## Design

Every setting is in [`docs/protocols/inkling-2-mini-course-test.json`](../../protocols/inkling-2-mini-course-test.json). It was committed before any course-test prompt was sent.

- **Same prompts, same evidence.** The 954 prompts (318 questions × closed book, RAG, oracle) are the frozen chat messages from the 5k bundle that the archived Qwen3 runs used. They are sent unchanged, and each server applies its model's own chat template. No retrieval is rerun.
- **Models.**

  | Run | Model | Settings |
  |---|---|---|
  | `inkling-none`, `inkling-low`, `inkling-high` | Inkling 2 Mini, revision `5703cc2`, published NVFP4/MXFP8 weights | reasoning effort none / low / high, up to 8,192 generated tokens |
  | `qwen3` | Qwen3-4B-Instruct-2507, revision `cdbee75` (the archived model), BF16 | at most 24 new tokens, as archived |

  The `qwen3` run is the **same-GPU control**. It gives a fair speed comparison and checks the new setup against the archived numbers. It is a new row, not a reproduction: it runs in BF16 on vLLM, while the archived run used 4-bit weights on a T4.
- **Hardware and software.** One H100 80GB rented on vast.ai, with one vLLM build serving both models. Speculative decoding is off.
- **Decoding.** Greedy, as in the archived runs. Reasoning models can loop under greedy decoding, so the protocol fixes one fallback rule in advance. For each effort level, a smoke test on 30 *training* questions decides: if 10% or more of them stop at the token limit, that effort level uses the model's own sampling defaults (temperature 1.0, fixed seed). The decision is written to `decoding_decision.json` before any course-test prompt is sent.
- **Safety gates.** The run stops before touching the test set if answers can't be parsed, or if the reasoning effort can't be confirmed. Confirmation comes from reading it back from the rendered prompt, or failing that from longer answers at higher effort.
- **Timing.** Accuracy runs send 32 requests at a time, which is fast but makes per-request seconds meaningless. A separate timed run sends 150 prompts one at a time per setting: 50 questions picked with a fixed seed, × 3 conditions. Each timed request gets its own cache salt, so no request reuses prompt work cached by another.
- **Scoring.** The same `clean_prediction` and official TriviaQA scorer as the archived runs, applied to the final answer only. The reasoning text is excluded. A request that stops at the token limit before answering scores 0.
- **Statistics.** Paired bootstrap (2,000 resamples, seed 20261216) and exact McNemar tests on the same 318 questions. The primary comparison is RAG exact match, Inkling at effort `none` against archived Qwen3-4B base. Every effort level is reported; none is chosen after seeing the scores.

### Expectations, written before the run

These are predictions, not results.

1. **Closed book: clearly above Qwen3-4B base (41.5% EM).** Stored knowledge grows with total size, 26.4B against 4B parameters. Thinking Machines report that closed-book factual QA barely changes with the number of loop passes, so any gain should come from size, not looping.
2. **RAG and oracle: within a few points of the fine-tuned Qwen3 adapters (84.9% RAG EM).** The answer is usually in the passages, so there is little headroom, and exact match punishes wordy answers.
3. **Higher reasoning effort: many more generated tokens, little extra accuracy on single-fact questions.**
4. **At effort none: one to two times Qwen3-4B's time per question on the same GPU.** With reasoning on, time grows with the number of reasoning tokens.

## How to read the results

`scripts/analyze_inkling_course_test.py` writes `analysis/summary.md`; start there.

- **Exact match (EM)** counts answers equal to an accepted answer after normalization. **F1** gives partial credit for overlapping words. They split when a model is right but wordy.
- **Is a difference real?** Look at the 95% interval of the paired difference. If it includes zero, these 318 questions can't separate the two models, whatever the point estimate. With 318 questions the interval is about ±4 points wide, so differences of 2–3 points are out of reach. McNemar's p-value tells the same story using only the questions where exactly one model is right.
- **Closed book vs RAG vs oracle.** Closed book measures what the model remembers. RAG measures reading the BM25 passages. Oracle measures reading passages that contain an accepted answer string. A big closed-book gain with a small RAG gain means the extra size buys knowledge but not much better reading.
- **Answer string absent from the passages.** In `alias_subgroups.csv`, the RAG questions whose passages lack an accepted answer string can only be answered from memory. That is where a bigger model should help most.
- **Compute.** *Generated tokens* (reasoning included) are the hardware-independent cost: they show how much more work each effort level does. *Seconds* hold only for this H100 and vLLM build. Compare seconds only between the new rows, never with the archived T4 rows.
- **Harness check.** The same-GPU Qwen3 should land within a few points of the archived 78.9% RAG EM. A bigger gap means something in the setup differs, and the summary says so.
- **Token-limit stops and verbose misses.** `metrics.csv` counts answers that stopped at the token limit, which score 0. It also counts wrong answers that still contain an accepted answer, i.e. the right answer in too many words. Many of those point to formatting, not knowledge.

## What to write in the report

One table (`analysis/report_table.tex`) and one paragraph usually suffice. The paragraph should state:
- the model and what looping and reasoning effort mean;
- the primary difference with its interval;
- the closed-book difference;
- the accuracy and token or second cost of each effort level;
- the caveats below.

Keep these caveats:

- The 318 course-test questions were inspected and reused in earlier experiments; this is not fresh confirmation.
- One run per setting.
- Inkling may have seen TriviaQA during training. Contamination is unknown for every model here.
- Inkling always loops its middle layers three times, so this design can't separate the effect of looping from the effect of size. Isolating looping would need the research model `thinkingmachines/TML-d24-varloop-research`, which allows 1–5 passes.
- The archived Qwen3 rows and the new rows ran on different hardware and software. Accuracy is comparable because the prompts and scorer are identical; speed is comparable only within the new rows.

## Files

| Path | Contents |
|---|---|
| `docs/protocols/inkling-2-mini-course-test.json` | The frozen protocol |
| `scripts/run_vllm_course_test.py` | Runs on the GPU machine: starts vLLM, smoke-tests, runs, times, packs |
| `scripts/analyze_inkling_course_test.py` | Runs on a laptop: scores, compares and writes the tables |
| `tests/test_vllm_course_test.py`, `tests/fake_vllm.py` | Tests against a stand-in vLLM server, including a full session |
| `results/inkling-2-mini-<date>/` | The raw run and its analysis, after the run |
