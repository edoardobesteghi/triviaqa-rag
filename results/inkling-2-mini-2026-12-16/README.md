# Inkling 2 Mini on the 318 course-test questions

Run on 16 December 2026 on one rented NVIDIA H100 80GB (vast.ai) with vLLM 0.36.0rc1.dev97, following the frozen [protocol](../../docs/protocols/inkling-2-mini-course-test.json).

Each setting answered all 954 prompts (318 questions × closed book, RAG and oracle) with zero failed requests. The prompts are the frozen chat messages the archived Qwen3 runs used, so instruction and evidence are identical across models. A further 150 prompts per setting were timed one at a time.

| Model | Closed book EM | RAG EM | Oracle EM | RAG F1 | RAG generated tokens (median) | RAG s/question (median) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B base, archived (T4, 4-bit) | 41.51 | 78.93 | 83.96 | 84.92 | – | – |
| Qwen3-4B + 1k QLoRA, archived | 44.34 | 84.91 | 88.68 | 88.27 | – | – |
| Qwen3-4B + 5k QLoRA, archived | 39.31 | 84.91 | 87.11 | 88.00 | – | – |
| Qwen3-4B base, same H100 (BF16) | 45.28 | 80.19 | 84.28 | 85.18 | 4 | 0.035 |
| Inkling 2 Mini, effort none | 65.72 | 85.53 | 88.99 | 90.63 | 101 | 0.71 |
| Inkling 2 Mini, effort low | 69.50 | 85.85 | 88.99 | 90.74 | 98 | 0.70 |
| Inkling 2 Mini, effort high | 64.15 | 84.91 | 88.05 | 89.47 | 129 | 0.77 |

## Findings

Each difference is paired over the same 318 questions; brackets give 95% bootstrap intervals.

- **Closed book.** Inkling at effort none answers 24.21 points more questions than archived Qwen3-4B base [+17.92, +30.19]. That is the largest effect in the run, and it fits the size difference: 26.4B parameters in total against 4B.
- **RAG, the primary comparison.** Inkling at effort none is ahead of archived Qwen3-4B base by 6.60 points [+2.83, +10.38]. It gains 32 questions and loses 11 (McNemar p = 0.002).
- **Against fine-tuning.** With RAG, Inkling at effort none and the 5k adapter can't be separated: +0.63 points [−3.77, +5.03]. The noisy-context fine-tuned 4B model matches the much larger model on reading.
- **When retrieval misses.** On the 27 RAG questions whose passages lack an accepted answer string, Inkling scores 40.7% against 25.9% for Qwen3 base. Memory helps where retrieval fails; the group is small.
- **Reasoning effort.** RAG exact match stays within a point across none, low and high, and high scores lowest in all three conditions. More reasoning didn't help on these single-fact questions.
- **Unfinished answers.** Under greedy decoding, some answers kept reasoning until the 8,192-token limit and produced no answer, which scores 0. By effort level, closed book / RAG / oracle:

  | Effort | Unfinished answers |
  |---|---|
  | none | 29 / 8 / 5 |
  | low | 16 / 4 / 3 |
  | high | 67 / 18 / 11 |

  They concentrate in closed book, where the model has no evidence to stop on.
- **Wordy answers.** 21 of Inkling's 46 RAG misses at effort none still contain an accepted answer: the right answer in too many words.
- **Speed.** On the same H100, one request at a time, Inkling takes about 20 times longer per RAG question than Qwen3-4B: median 0.71 s against 0.035 s.
  - Inkling generated 167–169 tokens per second at every effort level. The gap therefore comes from how much it writes: a median of about 100 reasoning-and-answer tokens even at effort none, against 4 for Qwen3.
  - With 32 requests in flight, the 954 prompts took 5m31s (none), 4m03s (low) and 9m32s (high), against 9 s for Qwen3-4B.
- **Harness check.** Qwen3-4B on the H100 scores 80.19% RAG exact match against 78.93% archived: +1.26 points [−0.63, +3.14]. That fits the change from 4-bit weights on a T4 to BF16 on vLLM.

## Verification

- Before scoring the new runs, the analysis rescored the archived Qwen3 answers and reproduced their published metrics exactly.
- Every answer's prompt hash matches the frozen bundle. Each run manifest records the hash of the committed protocol, and the analysis checked it.
- The requested reasoning effort was read back from the prompt token IDs of real chat completions, for all three levels.
- Decoding was decided from 30 training questions before any course-test prompt was sent. The 10% fallback threshold was not reached (1, 0 and 1 of 30 smoke prompts hit the limit at none, low and high), so every level stayed greedy.
- The downloaded archive `inkling-run.tar.gz` (1,401,114 bytes) has sha256 `501ace3ce02395a8b39c121d31c3745008497347866fcc70018033fd5ded48de`.

## Caveats

- The 318 course-test questions were inspected and reused in earlier experiments; this is not fresh confirmation.
- There was one run per setting.
- Decoding was greedy throughout. Sampling might leave fewer answers unfinished; that was not tried, to avoid tuning on the test set.
- Inkling may have seen TriviaQA during training. Contamination is unknown for every model here.
- Inkling always loops its middle layers three times, so this run can't separate the effect of looping from the effect of size.
- Accuracy compares across all rows because prompts and scorer are identical. Speed compares only within the H100 rows, and holds for this GPU and vLLM build.

## Files

- **`raw/inkling-run/`**, the session as it came off the GPU machine:
  - the log, the machine record (`environment.json`), a copy of the protocol, and the decoding decision;
  - the render and smoke checks, and the vLLM server logs and startup records;
  - for every setting, `runs/<setting>/` with the manifest, `accuracy.jsonl` (all 954 answers), `latency.jsonl` (150 timed answers) and the warm-up requests.
- **`analysis/`**:
  - `summary.md` (start here);
  - `metrics.csv`, `latency.csv`, `paired.csv`, `alias_subgroups.csv`, `per_question.csv` and `summary.json`;
  - `report_table.tex` for the report.

Recompute the analysis on CPU, writing outside the repository:

```bash
.venv/bin/python scripts/analyze_inkling_course_test.py \
  --raw results/inkling-2-mini-2026-12-16/raw/inkling-run \
  --out /tmp/inkling-analysis-replay
```
