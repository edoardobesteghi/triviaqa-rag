# Experiment 1 presentation notes

For the December poster session, use the [two-speaker presentation and Q&A](presentation/project-talk.md). The notes below describe the historical local inference baseline.

## Purpose

These notes support a short English course presentation based on the frozen
TriviaQA evaluation. They deliberately use the test scores as descriptive
evidence, not as proof of a general advantage or a causal explanation.

Suggested allocation: the two speakers can alternate sections. The notes do
not assign research credit.

## Opening

Our project asks how two small local instruction models use Wikipedia evidence
when answering trivia questions. We run all 318 questions in the prescribed
TriviaQA verified-Wikipedia-dev split under three conditions: closed book,
BM25 retrieval-augmented generation, and a lexical oracle.

The main design choice is control. Both models answer the same questions. RAG
and oracle use the same question-associated evidence source. We select one
evidence prefix that fits both native chat templates inside a 3,072-token
input budget, and both models use greedy decoding for at most 24 new tokens.
We do not train or fine-tune either model.

## Protocol

Question text is paired only with that question's supplied EntityPages and
SearchResults. Documents are split into 140-word chunks with 40-word overlap.
BM25 uses k1 equal to 1.5 and b equal to 0.75. We retrieve the top 10 chunks
and give the top 5 to RAG.

Closed book receives no evidence. RAG receives that top-5 BM25 prefix. Oracle
collects chunks containing an official normalized answer alias or normalized
human answer. It is a lexical supporting condition, not a strict upper bound.

The frozen test has 318 questions multiplied by two models and three
conditions, for 1,908 results. The audit reproduces every row score and all
six model-condition groups. The analysis replays 9,222 BM25 ranks, 4,396
supplied context chunks, and 1,908 stored prompt hashes and counts from the
evidence and plan. Runtime inference separately checked the actual rendered
prompts against those planned prompts.

## Main results

Qwen improves from 22.96 exact match and 34.82 F1 closed book, to 57.23 and
68.13 with RAG, and 65.72 and 75.74 with oracle evidence.

SmolLM2 improves from 28.30 exact match and 35.20 F1 closed book, to 51.26 and
59.56 with RAG. Its oracle result is lower: 27.67 exact match and 44.55 F1.

The safest summary is that both models benefit strongly from BM25 RAG. Qwen
performs best in the expanded oracle condition. SmolLM2 has a modest
closed-book exact-match advantage, while Qwen has higher RAG F1 and much
higher oracle scores.

## Retrieval and transitions

Alias hit is 67.92 percent at rank 1, 91.19 percent at rank 5, and 94.03
percent at rank 10. RAG's supplied context retains the 91.19 percent top-5
coverage because no RAG prefix is truncated. Oracle candidates cover all
questions; supplied-context alias coverage is 99.69 percent under the narrower
normalized-alias replay.

For Qwen, closed-book to RAG exact-match transitions are 49 both correct, 133
RAG helped, 24 RAG hurt, and 112 both incorrect. For SmolLM2, the counts are
60, 103, 30, and 125. The important point is that aggregate gains coexist with
real regressions.

One Qwen success changes the Habsburg-name answer from Austria to Switzerland
when RAG evidence is added. One Qwen regression changes the accepted Bruce to
Baxter for the mechanical shark question. SmolLM2 similarly changes Habsburg
to Switzerland correctly, but changes Supermarine to Vickers-Armstrongs for
the Spitfire producer question.

## Model comparison and oracle pattern

The paired Qwen-minus-Smol F1 difference is plus 8.57 points with RAG and plus
31.19 points with oracle evidence. The intervals use 5,000 bootstrap resamples
of the 318 paired questions, sampled with replacement. They are descriptive for
this fixed test set, not a population guarantee.

SmolLM2's oracle score falls below its RAG score even though lexical coverage
is higher. Oracle questions have much longer mean input, and 128 of 318 oracle
contexts are truncated by the shared budget. This is an oracle-condition
difference with input length as a possible confound. We do not claim that
context length alone causes the degradation.

## Close

The frozen experiment supports a practical conclusion: question-associated
sparse evidence is effective for these small models. It also shows that more
evidence is not automatically better and that model selection matters.

The study is bounded by question-scoped evidence rather than global Wikipedia,
lexical oracle construction, 4-bit quantized models, one 318-question frozen
run, and possible pretraining contamination. The report and poster keep these
limits visible.

## Likely questions

**Did you train the models?** No. The experiment uses local inference only.

**Is oracle an upper bound?** No. It is a lexical evidence condition and can
miss usable paraphrases or include imperfect matches.

**Why use the same evidence prefix?** It prevents tokenizer and template
differences from independently changing the evidence supplied to each model.

**Why is SmolLM2 worse with oracle?** The measured result includes longer
inputs and many budget truncations, but this experiment does not isolate the
cause.

**Are the confidence intervals population guarantees?** No. They describe
paired resampling uncertainty for this fixed 318-question test set.
