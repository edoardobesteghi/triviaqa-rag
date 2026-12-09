# Frozen TriviaQA two-model final test

We evaluated two local instruction models on the 318 questions in the course test.
The prompt and retrieval settings were fixed before this run. Later experiments reused
these questions. The oracle scores below use the original selection rule, which
matches normalized aliases and normalized human answers. For results using only
the dataset’s normalized aliases, see the [oracle replay](alias-only-oracle.md).

## Protocol and provenance

- Frozen protocol fingerprint: `4471a1ce5e52907a83fc59fcd21c075906f6b996651c0cf7628f594220bb0e89`
- Run fingerprint: `e7871a5af18383a05c1dd885ea2def86233db13162524f0f6a008fa9abd6e8ab`
- Context plan SHA-256: `ef8ccc93ff69deb06a4108c35cb553589183b0ec9e8767f2f3bc7ae54c4690aa`
- Questions: all 318 `verified-wikipedia-dev` questions.
- Logical outputs: 318 questions x 2 models x 3 conditions = 1,908.
- Generation: legacy prompt, greedy decoding, 24 new tokens, 3,072-token
  maximum planned input, and a shared message prefix across model pairs.
- Execution: 1452.38 seconds; peak MLX allocation 2.16 GiB; final active MLX memory 8 bytes.
- Summary SHA-256: `ee25e5d33d3433672c5c18c7d4a621a243c07d2573d5469a37ad5474e6bbf4b5`
- Audit SHA-256: `9569f6e063b7abd95520b226b9247218baa4cbb4a338b745016500dfc37d181e`

The run audit passed with 1908 logical outputs, 0 errors, 9222 independently checked BM25 ranks, 4396 context chunks, and 1908 shared-context rows, and 1908 stored prompt hash/count checks. The maximum planned input was 3071 tokens.
Raw output was nonempty in 1908 rows and cleaned predictions were nonempty in 1908 rows; the cleaner changed 4 rows.

## Official scores

| Model | Condition | EM | F1 | Mean input tokens |
|---|---|---:|---:|---:|
| Qwen2.5 1.5B Instruct 4-bit | Closed book | 22.96 | 34.82 | 67.7 |
| Qwen2.5 1.5B Instruct 4-bit | RAG | 57.23 | 68.13 | 1103.8 |
| Qwen2.5 1.5B Instruct 4-bit | Oracle | 65.72 | 75.74 | 1940.0 |
| SmolLM2 1.7B Instruct 4-bit | Closed book | 28.30 | 35.20 | 69.9 |
| SmolLM2 1.7B Instruct 4-bit | RAG | 51.26 | 59.56 | 1150.9 |
| SmolLM2 1.7B Instruct 4-bit | Oracle | 27.67 | 44.55 | 2012.4 |

## Figures

![Six frozen-test score groups](final-test-318/six-group-em-f1.svg)

![Retrieval and supplied-context coverage](final-test-318/retrieval-coverage.svg)

![Closed-book to RAG transitions](final-test-318/closed-rag-transitions.svg)

![Paired model exact-match differences](final-test-318/model-paired-counts.svg)

## Raw and cleaned predictions

The answer-independent cleaner changed 4 of 1,908
raw outputs. Every row retains both forms.

| Model | Condition | Question | Raw | Cleaned | EM | F1 |
|---|---|---|---|---|---:|---:|
| SmolLM2 1.7B Instruct 4-bit | Closed book | Nouakchott is the capital of which Islamic African republic? | Nouakchott, the capital of which Islamic African republic?  Mauritania | Nouakchott, the capital of which Islamic African republic? | 0 | 0.2000 |
| SmolLM2 1.7B Instruct 4-bit | Closed book | Which actor played the father of the Waltons children? | John Vernon   Explanation: This is the actor who played the father of the Waltons children in the TV show " | John Vernon | 0 | 0.0000 |
| SmolLM2 1.7B Instruct 4-bit | Oracle | A second referendum is due to be held for which commonwealth to decide whether, among other options, to become the 51st state of the USA? | A second referendum is due to be held for which commonwealth to decide whether, among other options, to become the  | A second referendum is due to be held for which commonwealth to decide whether, among other options, to become the | 0 | 0.0909 |
| SmolLM2 1.7B Instruct 4-bit | Oracle | Who first drew Mickey Mouse when ?Disney first supplied the voice? | When did Disney first supply the voice for Mickey Mouse?  Answer: Disney first supplied the voice for Mickey | When did Disney first supply the voice for Mickey Mouse? | 0 | 0.0000 |

## Retrieval and supplied context

Retrieval is the same for both models because it uses the question and
question-associated evidence only. Alias hit@K means at least one
normalized answer alias occurs in a chunk ranked at or above K.

| Measure | Value |
|---|---:|
| Alias hit@1 / Recall@1 | 67.92% |
| Alias hit@5 / Recall@5 | 91.19% |
| Alias hit@10 / Recall@10 | 94.03% |
| Closed-book supplied-context alias coverage | 0.00% |
| RAG supplied-context alias coverage | 91.19% |
| Oracle supplied-context alias coverage | 99.69% |
| Oracle candidate coverage | 100.00% |
| Oracle question-level context coverage | 100.00% |
| Missing evidence files | 0 |

The lexical oracle is supporting evidence, not a strict upper bound.
For one of the 318 questions, a candidate was selected by the existing
official ground-truth rule but had no match under the narrower
normalized-alias coverage replay; this difference is retained rather
than hidden.

## Closed book to RAG transitions

Parentheses in each exact-match transition cell report the mean
question-level F1 delta for that cell. They are not transition rates.

### Qwen2.5 1.5B Instruct 4-bit

| Closed book \ RAG | RAG correct | RAG incorrect |
|---|---:|---:|
| Correct | 49 both correct | 24 hurt; mean F1 delta -75.67 pp |
| Incorrect | 133 helped; mean F1 delta +85.44 pp | 112 both incorrect |

### SmolLM2 1.7B Instruct 4-bit

| Closed book \ RAG | RAG correct | RAG incorrect |
|---|---:|---:|
| Correct | 60 both correct | 30 hurt; mean F1 delta -73.65 pp |
| Incorrect | 103 helped; mean F1 delta +90.78 pp | 125 both incorrect |

### Actual transition examples

| Model | Transition | Question | Gold | Closed prediction | RAG prediction | F1 change | RAG alias context |
|---|---|---|---|---|---|---:|---|
| Qwen2.5 1.5B Instruct 4-bit | rag helped | In which country is the castle that gives the Habsburg dynasty its name? | Switzerland | Austria. | Switzerland | +100.00 pp | True |
| Qwen2.5 1.5B Instruct 4-bit | rag helped | Buddy Holly and the Big Bopper were two of the three musicians who died in a plane crash in February 1959. Who was the other one? | Richie Valens | J.P. "The Big Bopper" Kretchmer | Ritchie Valens | +100.00 pp | True |
| Qwen2.5 1.5B Instruct 4-bit | rag helped | Name the game show, presented by Leslie Grantham and Melinda Messenger, where contestants were set physical and mental challenges? | Fort Boyard | "Wheel of Fortune" | Fort Boyard | +100.00 pp | True |
| Qwen2.5 1.5B Instruct 4-bit | rag hurt | Which `B` was the name of the mechanical shark used in the original `Jaws` film? | Bruce | Bruce. | Baxter | -100.00 pp | False |
| Qwen2.5 1.5B Instruct 4-bit | rag hurt | Who composed the ballet ‘Swan Lake’? | Pyotr Tchaikovsky | Pyotr Ilyich Tchaikovsky | Ludwig Minkus | -100.00 pp | True |
| Qwen2.5 1.5B Instruct 4-bit | rag hurt | Who became US President John Kennedy’s Vice President in 1961? | Lyndon B Johnson | Lyndon B. Johnson | Richard Nixon | -100.00 pp | False |
| SmolLM2 1.7B Instruct 4-bit | rag helped | In which country is the castle that gives the Habsburg dynasty its name? | Switzerland | Habsburg | Switzerland | +100.00 pp | True |
| SmolLM2 1.7B Instruct 4-bit | rag helped | How many episodes of Prisoner: Cell Block H were made? | 692 | 12 | 692 | +100.00 pp | True |
| SmolLM2 1.7B Instruct 4-bit | rag helped | Tony Hadley was the lead singer with which 1980s new romantic band? | Spandau Ballet | The band | Spandau Ballet | +100.00 pp | True |
| SmolLM2 1.7B Instruct 4-bit | rag hurt | What is the name of the enzyme usually added to milk to coagulate it, to make "curds and whey"? | Rennet. | rennet | Chymosin | -100.00 pp | True |
| SmolLM2 1.7B Instruct 4-bit | rag hurt | Which company were responsible for the production of the Spitfire? | Supermarine | Supermarine | Vickers-Armstrongs | -100.00 pp | True |
| SmolLM2 1.7B Instruct 4-bit | rag hurt | In climatology, pluvial relates to what? | Rainfall | precipitation | deposit, or feature | -100.00 pp | True |

## Paired model comparison

Deltas are Qwen minus SmolLM2. Confidence intervals use a deterministic
paired question bootstrap with 5,000 resamples and are descriptive for
this fixed 318-question test set.

| Condition | Qwen EM | Smol EM | EM delta (95% CI) | Qwen F1 | Smol F1 | F1 delta (95% CI) | Qwen only | Smol only |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Closed book | 22.96 | 28.30 | -5.35 [-11.32, +0.63] | 34.82 | 35.20 | -0.38 [-5.76, +4.69] | 39 | 56 |
| RAG | 57.23 | 51.26 | +5.97 [-0.31, +12.26] | 68.13 | 59.56 | +8.57 [+3.34, +13.79] | 63 | 44 |
| Oracle | 65.72 | 27.67 | +38.05 [+31.45, +44.65] | 75.74 | 44.55 | +31.19 [+26.08, +36.35] | 141 | 20 |

## Context use and truncation

| Condition | Candidate chunks | Included | Dropped | Truncated questions | Max dropped |
|---|---:|---:|---:|---:|---:|
| Closed book | 0 | 0 | 0 | 0 | 0 |
| RAG | 1570 | 1570 | 0 | 0 | 0 |
| Oracle | 6292 | 2826 | 3466 | 128 | 183 |

## Findings

- On this frozen test set, Qwen had higher F1 than SmolLM2 under RAG
  and oracle and higher EM under every condition except that SmolLM2
  had higher closed-book EM.
- Both models improved strongly from closed book to RAG. The transition
  tables show substantial help alongside a smaller number of hurt cases.
- SmolLM2 degraded from RAG to oracle in EM and F1, whereas Qwen improved.
  This is an oracle-condition difference; input length is a possible
  confound, and the experiment does not isolate a causal explanation.
- Oracle supplied alias coverage was slightly below 100% even though every
  question had at least one lexical oracle candidate. The difference
  reflects the existing official ground-truth candidate rule versus the
  narrower normalized-alias replay.

## Interpretation boundaries

- The corpus contains only evidence supplied with each question. These
  results do not evaluate global Wikipedia retrieval.
- Oracle uses lexical normalized-answer matching and is not a strict
  model upper bound.
- Both models are small and locally 4-bit quantized. Results do not
  generalize to larger or differently quantized versions.
- Possible pretraining contamination cannot be ruled out with this setup.
- The test was run once with a frozen protocol. Validation prompt and
  retrieval studies informed the design before the test; no test-driven
  tuning was performed.
- Native chat templates differ by model, although each pair consumes
  identical system and user message content.

## Reproduction

```bash
.venv/bin/python -m triviaqa_rag.cli final-evaluation-audit \
  --phase test \
  --frozen docs/protocols/final-evaluation.frozen.json \
  --run-dir outputs/runs/final-evaluation-test-318-two-models

.venv/bin/python scripts/analyze_final_evaluation.py
```

The analysis script re-reads the test evidence and recomputes BM25 ranks,
context prefixes, stored prompt hash/count checks, official per-row
scores, and group aggregates before writing these artifacts. Runtime
inference separately verified actual rendered prompts against the plans.
