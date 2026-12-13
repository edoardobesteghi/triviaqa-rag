# Inkling 2 Mini against Qwen3-4B: findings for the final report

Edoardo Besteghi and Luka Sagolj, ATNLP. Run on 16 December 2026 on one rented NVIDIA H100.

This note collects everything the report needs from the Inkling 2 Mini experiment: the question, the models, the test set, the method, the results and the conclusions. Every number comes from [`results/inkling-2-mini-2026-12-16/analysis/`](../../../results/inkling-2-mini-2026-12-16/analysis/summary.md), which `scripts/analyze_inkling_course_test.py` generates from the raw run. EM and F1 are percentages of the 318 course-test questions.

## 1. The answer in brief

Out of the box, Inkling 2 Mini, a 26.4B-parameter looped mixture-of-experts model, is **more accurate than Qwen3-4B base and about 20 times slower per question.**

1. **Memory.** Without evidence, Inkling answers 65.7% of questions exactly, against 41.5% for Qwen3-4B base: **+24.2 points** (95% CI +17.9 to +30.2). This is the largest effect in the experiment and matches the gap in total model size.
2. **Reading.** With BM25 passages, Inkling reaches 85.5% EM against 78.9%: **+6.6 points** (95% CI +2.8 to +10.4; McNemar p = 0.002).
3. **Fine-tuning closes the reading gap.** With RAG, Inkling and our 5k noisy-context QLoRA adapter **cannot be told apart**: +0.6 points (95% CI −3.8 to +5.0). A fine-tuned 4B model reads the passages as well as the much larger model.
4. **More reasoning does not help.**
   - Effort low and effort none score the same with RAG, and effort high is never better than none.
   - At high effort, **21% of closed-book answers (67 of 318) ran out of the 8,192-token budget while still reasoning** and gave no answer.
5. **The cost is the reasoning text.** On the same H100, one question at a time, Inkling needs a median **0.71 s per RAG question against 0.035 s** for Qwen3-4B. Both models generate about 170 tokens per second, but Inkling writes a median of about 100 tokens of hidden reasoning per answer, even at effort none.

## 2. The question

Does a much larger model with built-in "thinking" answer our TriviaQA questions more accurately than the Qwen3-4B reader used in the rest of the project, and what does it cost in compute per question?

## 3. Models

| Model | Size and type | How it ran here | Revision |
|---|---|---|---|
| Inkling 2 Mini (Thinking Machines, 20 Nov 2026, Apache 2.0) | 26.4B total parameters, mixture of experts (8 of 128 experts per token) | Published weights (NVFP4 experts, MXFP8 last four layers, BF16 elsewhere; about 20 GB), vLLM, reasoning effort none / low / high | `5703cc2` |
| Qwen3-4B-Instruct-2507, same-GPU control | 4B dense, no thinking mode | BF16, vLLM, same H100 | `cdbee75` |
| Qwen3-4B-Instruct-2507, archived | 4B dense | NF4 4-bit on a Tesla T4 with Transformers (November runs) | `cdbee75` |
| Qwen3-4B + 1k QLoRA and + 5k QLoRA, archived | 4B dense, noisy-context fine-tuning | As in the archived main run | `cdbee75` |

Inkling spends extra compute in two separate ways. The paper should keep them apart:

- **Looping, which is fixed.** The model stores 24 decoder layers but runs the middle 12 three times for every token: 48 layer applications per token. This adds no words. Each token costs as much compute as about 5.4B active parameters, against 3.4B for a single pass. It can't be turned off or changed in this model.
- **Reasoning tokens, which are adjustable.** Before answering, the model writes a hidden chain of thought. Its length is steered by a *reasoning effort* setting: `none`, `low` and `high` map to the template values 0, 0.2 and 0.9, and the default is high. The model card warns that even the minimum does not switch reasoning off, and the run confirms it.

The local Qwen2.5-1.5B and SmolLM2-1.7B baselines (MLX, 4-bit) used an older prompt and different context fitting, so they are not part of these paired comparisons. For context, their RAG EM was 57.2% and 51.3%.

## 4. Test set and conditions

- **Questions.** All 318 questions of the project's course-test set: the TriviaQA verified Wikipedia dev questions (`verified-wikipedia-dev.json`), the same set every model in the project was scored on. Each question comes with its own Wikipedia evidence documents. The set was inspected and reused in earlier experiments.
- **Conditions.** Every question is asked three ways (the poster names are in brackets):

  | Condition | What the model receives |
  |---|---|
  | Closed book (`closed_book`) | the question only |
  | Open book (`rag`) | the question and the top 5 BM25 passages (140-word windows, 40-word overlap) retrieved from that question's own documents |
  | Cheat sheet (`oracle`) | the question and passages that contain a normalized accepted answer. It uses the answer to pick evidence, so it is a lexical proxy, not a strict upper bound |
- **Identical prompts.** All models received the **same 954 frozen chat prompts** (318 × 3), the exact system and user messages the archived Qwen3 runs used, taken from the committed 5k bundle (sha256 `aa968a7a…`). Evidence was fitted to 1,512 Qwen tokens when the bundle was built; each server applies only its own chat template.
- **Coverage.** An accepted answer string appears in the RAG passages for 291 questions and is missing for 27. That uses the broader matching of the archived Qwen3 diagnostic, which also accepts normalized human answers. Under the strict normalized-alias rule the course uses for Recall@5, the count is 290 of 318.
- **Answers.** The new runs produced 4 × 954 = 3,816 answers, each paired question by question with the 2,862 archived Qwen3 answers.

## 5. How we reached the conclusion

**Settings fixed in advance.** Every setting below was written into [`docs/protocols/inkling-2-mini-course-test.json`](../../protocols/inkling-2-mini-course-test.json) and committed before any course-test prompt was sent:
- the models and revisions, the prompts, the effort levels and the decoding rule;
- the timing design, the scoring and the statistics;
- the primary comparison: RAG EM, Inkling at effort none against archived Qwen3-4B base.

Every effort level is reported; none was picked after seeing scores. Each run manifest records the protocol's hash, and the analysis checks it.

**Hardware and software.** One NVIDIA H100 80GB HBM3 rented on vast.ai (driver 610.57.04), with vLLM 0.36.0rc1 (torch 2.14.0+cu132, Transformers 5.27.1). The same vLLM build served both models, with speculative decoding off.

**Generation settings.**
- Inkling: up to 8,192 generated tokens, reasoning included. Qwen3-4B: at most 24 new tokens, as in the archived runs.
- Decoding was greedy, as in the archived runs.
- One fallback rule was fixed in advance. For each effort level, if at least 10% of 30 *training* questions stopped at the token limit under greedy decoding, that level would switch to the model's sampling defaults. The smoke test hit the limit 1, 0 and 1 times out of 30 at none, low and high, so every level stayed greedy. This decision was recorded before any course-test prompt was sent.

**Safety gates before the test set.**
- *Effort check.* The requested effort was read back from the prompt that actually reached the model: the prompt token IDs of a real chat completion, decoded. It showed 0, 0.2 and 0.9 as requested.
- *Smoke test.* On the 30 training questions, which include a passage containing the answer, Inkling scored 87%, 87% and 83% EM with no failed requests. That confirmed the answers were parsed correctly.

**Accuracy runs.** Every setting answered all 954 prompts, 32 requests at a time, with **zero failed requests**.

**Timing runs.**
- 50 questions picked with a fixed seed × 3 conditions = 150 prompts per setting, sent **one at a time** after 5 warm-up requests.
- Every timed request carried a unique cache salt, so no request reused prompt work cached for another.
- Seconds from the concurrent accuracy runs are not used for latency claims.

**Scoring.** The same answer cleaner (`clean_prediction`: first non-empty line, special tokens and "Answer:" prefixes removed) and the official TriviaQA scorer as the archived runs. Scoring uses the final answer only; reasoning text is excluded. An answer that ran out of tokens before answering scores 0.

**Statistics.** Paired bootstrap over questions (2,000 resamples, seed 20261216) for the EM and F1 differences, and an exact two-sided McNemar test on the questions that only one model answered exactly.

**Verification.**
- Before scoring the new runs, the analysis rescored the archived Qwen3 answers and **reproduced their published metrics exactly**. The new rows are therefore scored the same way as the old ones.
- Every answer's prompt hash matches the frozen bundle.

## 6. Expectations before the run and what happened

The experiment README wrote these down before the run.

| Expectation | Outcome |
|---|---|
| Closed book clearly above Qwen3-4B base (41.5%), because knowledge grows with size, not looping | **Confirmed**: 65.7%, +24.2 points |
| RAG and oracle within a few points of the fine-tuned adapters (84.9% RAG) | **Confirmed**: RAG 85.5% (+0.6 against 5k); oracle 89.0% against 87.1–88.7% |
| Higher effort: many more tokens, little extra accuracy | **Confirmed, and stronger**: no accuracy gain, and high effort left more answers unfinished |
| At effort none, one to two times Qwen3-4B's time per question | **Wrong**: about 20 times, because effort none still writes about 100 reasoning tokens |

## 7. Results

### 7.1 Accuracy

| Model | Closed book EM | F1 | RAG EM | F1 | Oracle EM | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-4B base, archived (T4, 4-bit) | 41.51 | 47.86 | 78.93 | 84.92 | 83.96 | 89.58 |
| Qwen3-4B + 1k QLoRA, archived | 44.34 | 49.43 | 84.91 | 88.27 | 88.68 | 91.73 |
| Qwen3-4B + 5k QLoRA, archived | 39.31 | 44.22 | 84.91 | 88.00 | 87.11 | 91.00 |
| Qwen3-4B base, same H100 (BF16) | 45.28 | 52.87 | 80.19 | 85.18 | 84.28 | 89.98 |
| **Inkling 2 Mini, effort none** | **65.72** | 70.08 | **85.53** | 90.63 | **88.99** | 93.78 |
| Inkling 2 Mini, effort low | 69.50 | 73.18 | 85.85 | 90.74 | 88.99 | 94.26 |
| Inkling 2 Mini, effort high | 64.15 | 67.14 | 84.91 | 89.47 | 88.05 | 92.53 |

### 7.2 Paired comparisons for Inkling at effort none

Same 318 questions; the difference is Inkling minus the reference, in EM points.

| Against | Condition | EM difference (95% CI) | Gained / lost | McNemar p |
|---|---|---|---|---:|
| Qwen3-4B base, archived | closed book | **+24.21** (+17.92 to +30.19) | 95 / 18 | < 0.001 |
| Qwen3-4B base, archived | RAG (primary) | **+6.60** (+2.83 to +10.38) | 32 / 11 | 0.002 |
| Qwen3-4B base, archived | oracle | +5.03 (+1.57 to +8.49) | 25 / 9 | 0.009 |
| Qwen3-4B + 5k QLoRA, archived | closed book | +26.42 (+20.44 to +32.70) | 104 / 20 | < 0.001 |
| Qwen3-4B + 5k QLoRA, archived | RAG | +0.63 (−3.77 to +5.03) | 27 / 25 | 0.890 |
| Qwen3-4B + 5k QLoRA, archived | oracle | +1.89 (−2.20 to +5.97) | 26 / 20 | 0.461 |
| Qwen3-4B base, same H100 | closed book | +20.44 (+14.15 to +26.73) | 85 / 20 | < 0.001 |
| Qwen3-4B base, same H100 | RAG | +5.35 (+1.57 to +9.12) | 29 / 12 | 0.012 |
| Qwen3-4B base, same H100 | oracle | +4.72 (+1.57 to +8.18) | 22 / 7 | 0.008 |

Against archived Qwen3 base with RAG, effort low gives +6.92 (+3.46 to +10.69) and effort high gives +5.97 (+2.20 to +9.75).

### 7.3 Reasoning effort

| Effort | EM: closed / RAG / oracle | Generated tokens, median (mean): closed / RAG / oracle | Ran out of tokens, no answer: closed / RAG / oracle |
|---|---|---|---|
| none | 65.7 / 85.5 / 89.0 | 134 (1,013) / 101 (409) / 89 (298) | 29 / 8 / 5 |
| low | 69.5 / 85.8 / 89.0 | 146 (666) / 98 (275) / 86 (231) | 16 / 4 / 3 |
| high | 64.2 / 84.9 / 88.1 | 252 (2,079) / 129 (685) / 114 (550) | 67 / 18 / 11 |

Each effort level against effort none (EM points, 95% CI):

| Effort against none | Closed book | RAG | Oracle |
|---|---|---|---|
| low | +3.77 (+1.26 to +6.60), p = 0.017 | +0.31 (−1.26 to +1.89) | 0.00 (−1.57 to +1.58) |
| high | −1.57 (−5.03 to +1.89) | −0.63 (−2.52 to +1.26) | −0.94 (−3.14 to +0.94) |

What these tables show:
- **Means vs medians.** The means sit far above the medians because the answers that never finished each consumed the full 8,192 tokens.
- **Low effort's closed-book gain.** The +3.8 points come with 13 fewer unfinished answers. With six effort comparisons, p = 0.017 is suggestive, not conclusive.
- **What high effort loses.** High effort answers 5 fewer closed-book questions correctly than none, while leaving 38 more unfinished. So its loss comes from answers that never finished, not from worse answers.
  - Among the answers that did finish, it was right 81% of the time (204 of 251), against 72% for none (209 of 289).
  - That comparison is not fair, though: the unfinished ones are probably the harder questions.
  - A larger budget or sampling might change the picture. Neither was tested, to avoid tuning on the test set.

### 7.4 Speed and compute

Timed runs: 50 questions per condition, one request at a time, on the same H100.

| Model | Median s/question: closed / RAG / oracle | Mean s, RAG | 90th percentile s, closed / RAG | Generated tokens per second |
|---|---|---:|---|---:|
| Qwen3-4B base, same H100 | 0.024 / 0.035 / 0.035 | 0.04 | 0.04 / 0.05 | 116–171* |
| Inkling, effort none | 0.73 / 0.71 / 0.57 | 2.31 | 15.0 / 1.7 | 168 |
| Inkling, effort low | 0.69 / 0.71 / 0.55 | 1.85 | 4.9 / 2.2 | 167 |
| Inkling, effort high | 1.04 / 0.77 / 0.72 | 2.39 | 47.9 / 3.6 | 169 |

\*Qwen3 writes about 4 tokens per answer, so its figure is dominated by reading the prompt and is not a decoding speed.

- **Whole test set**, 954 prompts with 32 requests in flight: 5 min 31 s (none), 4 min 03 s (low) and 9 min 32 s (high), against 9 s for Qwen3-4B.
- **Server start-up**, not included above: Inkling 12 min 18 s, including the 20 GB download and compilation; Qwen3-4B 6 min 09 s. The whole session took 1 h 05 min.
- **Per generated token**, Inkling and Qwen3-4B run at similar speeds. The roughly 20 times longer time per question comes from the number of tokens Inkling writes: a median of about 100 against about 4. Looping did not make it noticeably slower per token on this GPU.
- **Tails.** Answers that never finished drive the 90th percentile; at high effort in closed book it is 48 s, roughly 8,192 tokens at 170 tokens per second.

### 7.5 When retrieval misses the answer

RAG EM split by whether an accepted answer string appears in the five supplied passages:

| Model | String present (291 questions) | String absent (27 questions) |
|---|---:|---:|
| Qwen3-4B base, archived | 83.8 | 25.9 |
| Qwen3-4B + 1k QLoRA, archived | 89.0 | 40.7 |
| Qwen3-4B + 5k QLoRA, archived | 90.0 | 29.6 |
| Qwen3-4B base, same H100 | 85.2 | 25.9 |
| Inkling, effort none | 89.7 | 40.7 |

When the passages contain the answer, Inkling reads as well as the fine-tuned adapters. When they don't, it answers 11 of 27 from memory, against 7 for Qwen3 base. The absent group is small.

### 7.6 Wordy answers

Some RAG misses still contain an accepted answer: right answer, too many words.

| Model | Wordy misses / all RAG misses |
|---|---|
| Inkling, effort none | 21 / 46 |
| Qwen3-4B base, archived | 26 / 67 |
| Qwen3-4B + 5k QLoRA, archived | 5 / 48 |

Almost half of Inkling's RAG misses are formatting rather than knowledge. The fine-tuned adapters learned the short-answer format; Inkling did not.

### 7.7 Harness check

Qwen3-4B on the H100 (BF16, vLLM) against its archived run (4-bit, T4, Transformers):
- RAG: +1.26 points (−0.63 to +3.14).
- Closed book: +3.77 (0.00 to +7.86).
- Oracle: +0.31 (−1.57 to +2.52).

The new setup reproduces the old reader closely, so the gains above come from the model, not from the setup.

## 8. Conclusions

1. **A larger model mostly buys memory.**
   - The closed-book gain (+24 points) dwarfs the RAG gain (+6.6), and Inkling's advantage is largest exactly where the passages lack the answer.
   - The design cannot separate looping from model size. Thinking Machines report that closed-book factual QA barely changes with the number of loop passes, so size is the likelier explanation.
2. **For reading retrieved passages, fine-tuning a small model matches a much larger one.** Our 5k adapter ties Inkling with RAG, and partly for a cheap reason: it learned to answer briefly, whereas almost half of Inkling's misses are wordy answers.
3. **Test-time reasoning does not pay off on single-fact trivia.**
   - With evidence, effort barely changes the median answer length (98–129 tokens with RAG, 86–114 with the cheat sheet), and it never improves RAG accuracy.
   - Greedy decoding with high effort makes the model loop without answering, mostly when it has no evidence.
4. **Accuracy costs time, and the cost is the reasoning text.**
   - Inkling is about 20 times slower per question than Qwen3-4B on the same GPU.
   - The cause is the number of tokens it writes, not the per-token speed.
   - For this task, Qwen3-4B with our fine-tuning gives the same RAG accuracy at a twentieth of the latency.

## 9. Limitations

- The 318 course-test questions were inspected and reused in earlier experiments. This comparison is not fresh confirmation, and with 318 questions differences of 2–3 points can't be resolved.
- There was one run per setting. Greedy decoding with concurrent requests is not bit-for-bit reproducible.
- Decoding was greedy throughout, as fixed in advance. The model's own sampling defaults might leave fewer answers unfinished; this was not tried, to avoid tuning on the test set.
- Inkling's training data may include TriviaQA (published 2017). Contamination is unknown for every model here.
- Inkling always loops its middle layers three times, so this run cannot attribute anything to looping. The research model `thinkingmachines/TML-d24-varloop-research`, which allows 1–5 passes, would be needed for that.
- Latency holds only for this GPU, vLLM build and one request at a time. The archived Qwen3 rows ran on different hardware, so only their accuracy is comparable.
- Answer-string presence in passages is a lexical proxy for whether the evidence suffices.

## 10. Putting it into the report

The report is at its six-page limit, so this needs to replace text, not add it. A compact version is one paragraph plus one table.

**Table.** `results/inkling-2-mini-2026-12-16/analysis/report_table.tex` has, for each model, EM per condition, median RAG generated tokens and median RAG seconds per question. Regenerate it with the analysis script; don't edit it by hand.

**Paragraph, about 150 words:**

> To test whether a much larger reader with built-in test-time compute changes these conclusions, we evaluated Inkling 2 Mini (Thinking Machines, 2026). It is a 26.4B-parameter mixture-of-experts model that applies its middle 12 of 24 layers three times per token and writes a hidden chain of thought whose length is set by a reasoning-effort parameter. On one H100 with vLLM, under a protocol fixed before the run, it received the same 954 frozen prompts as Qwen3-4B. At effort none it improved over Qwen3-4B base by 24.2 EM points closed-book (95% CI 17.9 to 30.2) and by 6.6 points with RAG (2.8 to 10.4). It did not differ from our 5k QLoRA reader with RAG (+0.6, −3.8 to 5.0). Higher effort did not improve accuracy. Because Inkling wrote a median of about 100 reasoning tokens even at effort none, it needed about 20 times as long per question as Qwen3-4B on the same GPU.

**Claims to avoid:**
- that looping caused any gain;
- that Inkling beats the fine-tuned reader;
- that higher effort hurts, since the effort differences are not significant except through unfinished answers;
- that the test set is fresh;
- any speed comparison with the archived T4 runs.

**References to add:**

```bibtex
@misc{thinkingmachines2026inkling,
  author       = {{Thinking Machines Lab}},
  title        = {Inkling 2 Mini},
  year         = {2026},
  howpublished = {\url{https://huggingface.co/thinkingmachines/Inkling-2-Mini}},
  note         = {Model card. Revision 5703cc202c340ac1bfcaa761345d5fd4cfc1d21c}
}

@inproceedings{kwon2023vllm,
  title     = {Efficient Memory Management for Large Language Model Serving with {PagedAttention}},
  author    = {Kwon, Woosuk and Li, Zhuohan and Zhuang, Siyuan and Sheng, Ying and Zheng, Lianmin and Yu, Cody Hao and Gonzalez, Joseph E. and Zhang, Hao and Stoica, Ion},
  booktitle = {Proceedings of the 29th Symposium on Operating Systems Principles},
  year      = {2023}
}

@article{mcnemar1947note,
  title   = {Note on the Sampling Error of the Difference Between Correlated Proportions or Percentages},
  author  = {McNemar, Quinn},
  journal = {Psychometrika},
  volume  = {12},
  number  = {2},
  pages   = {153--157},
  year    = {1947}
}
```

## 11. Files and reproduction

| What | Where |
|---|---|
| Frozen settings | `docs/protocols/inkling-2-mini-course-test.json` |
| Experiment design and the pre-run expectations | `docs/experiments/05-inkling-2-mini/README.md` |
| Raw run: answers, timings, logs, checks | `results/inkling-2-mini-2026-12-16/raw/inkling-run/` |
| Scored tables and plain-language summary | `results/inkling-2-mini-2026-12-16/analysis/` |
| Run record | `results/inkling-2-mini-2026-12-16/README.md` |
| GPU-side runner and offline scoring | `scripts/run_vllm_course_test.py`, `scripts/analyze_inkling_course_test.py` |

Recompute every number on CPU, writing outside the repository:

```bash
.venv/bin/python scripts/analyze_inkling_course_test.py \
  --raw results/inkling-2-mini-2026-12-16/raw/inkling-run \
  --out /tmp/inkling-analysis-replay
```

**Sources for the model description:**
- [Inkling 2 Mini model card](https://www.thinkingmachines.ai/model-card/inkling-2-mini/)
- [Thinking Machines announcement](https://thinkingmachines.ai/news/inkling-2-mini/)
- [variable-loop research model card](https://www.thinkingmachines.ai/model-card/tml-d24-varloop-research/)
- [vLLM recipe](https://recipes.vllm.ai/thinkingmachines/Inkling-2-Mini)
