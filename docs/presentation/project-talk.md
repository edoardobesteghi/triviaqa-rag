# Closed book, open book, cheat sheet — poster presentation

Edoardo Besteghi and Luka Sagolj · University of the Basque Country (UPV/EHU) · ATNLP · 10 December 2026

The two speakers share about six minutes. The tables give the full figures for questions after the talk. [Official poster](../poster/project-poster.pdf)

## Speaker 1 — Retrieval and the local readers

### How we tested (45 seconds)

*Start at the three colored labels at the top, then point to the method column on the left.*

What happens when you let the same model look up an answer? In **closed book**, it sees only the question. In **open book**, BM25 ranks passages from the question’s own Wikipedia documents and the reader sees up to five. In **cheat sheet**, we use accepted reference answers to choose passages. This last condition is an oracle that lets us study what the reader does with a lexical clue.

We split documents into 140-word passages with 40 words of overlap. The course test contains 318 questions. For each reader we use a short-answer prompt, greedy decoding and at most 24 new tokens. We score each answer with official TriviaQA exact match and token F1.

### Q1 · How much does reading help? (45 seconds)

*Trace a row from the hollow closed-book marker to the blue open-book marker. The yellow diamond shows the oracle.*

All five model versions improved on exact match when given BM25 evidence, with gains from 23.0 to 45.6 percentage points. Qwen2.5 rose from 23.0% to 57.2%. SmolLM2 rose from 28.3% to 51.3%, yet its oracle EM fell to 27.7%. The oracle changed which evidence was shown as well as its length. We cannot tell which change explains that drop. Compare conditions within each row. The laptop and GPU groups use different models and hardware.

| Condition | Qwen2.5 EM (%) | Qwen2.5 F1 (%) | SmolLM2 EM (%) | SmolLM2 F1 (%) |
|---|---:|---:|---:|---:|
| Closed book | 22.96 | 34.82 | 28.30 | 35.20 |
| RAG | 57.23 | 68.13 | 51.26 | 59.56 |
| Oracle | 65.72 | 75.74 | 27.67 | 44.55 |

### Q2 · Does BM25 find it? (45 seconds)

*Point to the blue top-five bar, then the two rows immediately below it.*

For 290 of the 318 questions, the top five contained a normalized reference alias. That is 91.2% retrieval coverage. Qwen2.5 answered 177 of those 290 exactly, leaving 113 misses even with an alias present. It still answered 5 of the other 28 correctly. The 5k Qwen3 adapter answered 261 of 290 and 9 of 28. Finding the string is measurable. Establishing that the passage explains the answer requires a different test.

### Q3 · Can reading hurt? (45 seconds)

*Point to the blue gains and red losses in the grid, then the two questions below it.*

For Qwen2.5, 133 answers became exact matches after retrieval and 24 stopped matching. The Habsburg castle question went from “Austria” to “Switzerland”, which appears among the retrieved passages. The mechanical shark in *Jaws* went from “Bruce” to “Baxter”. None of the ten top-ranked passages contained the alias “Bruce”. The pairs show how providing context changed the model’s output. They cannot tell us why it chose a particular word.

*Hand over at the lower-left panel.* We then asked what changes when the reader itself is trained to answer with noisy evidence.

## Speaker 2 — Fine-tuning and passage selection

### Q4 · Does practicing with distractors help? (90 seconds)

*Point to the passage icons, then the three large counts in the lower-left panel.*

We trained a QLoRA adapter for Qwen3-4B on 5,000 questions. Each training context had one passage containing an accepted answer string and one to four other BM25 passages without a match. Those labels describe the words we found. We did not have human judgments of whether each passage answered the question. The run completed 625 optimizer updates. At evaluation the base and both adapted versions received identical inputs for each question and condition.

Under open book, the base model answered 251 of 318 questions exactly and the 5k adapter answered 270. There were 35 gains and 16 losses. The increase was 5.97 percentage points with a paired 95% bootstrap interval of +1.57 to +10.39. The 1k adapter, trained on natural BM25 contexts, also got 270. We changed both the training-set size and the context recipe, so this experiment does not isolate a benefit from distractors alone.

*Use the Lent, Cluedo and atoll examples under the counts.* Responses of five or more words fell from 35 to 6 when counted after official answer normalization. On 19 of the 35 gains, the base output already contained a normalized reference alias within a longer answer. “40 days” became the accepted “40”. Other answers changed substance, like “Dr Orchid” to “Colonel Mustard”. Shortening could also lose a point, as “Bikini Atoll” became “Bikini”. These examples explain how exact match treats wording. The experiment did not separate the effect of answer length from changes in factual content.

| Qwen3 version | Closed book EM | Closed book F1 | RAG EM | RAG F1 | Oracle EM | Oracle F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 41.51 | 47.86 | 78.93 | 84.92 | 83.96 | 89.58 |
| 1k | 44.34 | 49.43 | 84.91 | 88.27 | 88.68 | 91.73 |
| 5k | 39.31 | 44.22 | 84.91 | 88.00 | 87.11 | 91.00 |

### Q5 · Pick passages smarter? (60 seconds)

*Move to the scatterplot on the lower right. Left is faster and up means more exact answers.*

Kev-0.8B steers the local Qwen2.5 reader on the same 30 previously inspected validation questions throughout. The blue fixed top-five point reached 15 correct at 0.630 seconds per question. Kev’s best variant selected two passages from the available top five and reached 14 at 0.797 seconds. It improved on fixed top-two, which got 11. On this slice the simple top-five policy gave the best accuracy and took less time than the Kev reranker. The test set for the reader comparison is separate from these 30 questions.

| Method | Correct / 30 | EM (%) | F1 (%) | Seconds / question |
|---|---:|---:|---:|---:|
| Fixed top-2 | 11 | 36.67 | 46.67 | 0.335 |
| Fixed top-5 | 15 | 50.00 | 59.44 | 0.630 |
| Binary sufficiency | 10 | 33.33 | 41.67 | 0.561 |
| Candidate verification | 12 | 40.00 | 50.00 | 0.731 |
| Kev-ranked top-2 | 14 | 46.67 | 54.44 | 0.797 |

### Closing (30 seconds)

*Finish at the four conclusions across the bottom.* Retrieving evidence improved every reader here, but the paired answers show how often it also hurt. The 5k adapter gained 19 exact answers overall. Some reflect changes in wording, and the 1k adapter reached the same score. We evaluated one saved model per version on a previously inspected test set. Fixed top-five BM25 is the baseline a more elaborate passage selector needs to beat on fresh questions.

## Likely questions

**What is RAG and why does it help?**

Retrieval-Augmented Generation retrieves relevant information before asking the
language model to answer. The retrieved passages provide specific facts that
may be missing from parametric memory. Wrong or ambiguous context can also
redirect a correct answer, as our paired transitions show.

**What exactly is the dataset split?**

The required first 7,900 Wikipedia training-file questions are validation, the
other 53,988 are training, and the 318 verified-Wikipedia-dev questions are the
course test. Prompt and retrieval comparisons use declared validation slices.
Our adapted Qwen3 evaluation reuses the already inspected course test. The
training examples originate in the separate training partition.

**Why question-associated documents instead of a global Wikipedia index?**

The assignment supplies documents linked to each question. Our evaluation
controls that evidence source. The resulting accuracy applies to that scope.

**How does BM25 work, and why retain it over TF-IDF?**

BM25 gives query terms higher weight when rare in the corpus, saturates repeated
term frequency, and corrects for document length. Our settings are k1 = 1.5
and b = 0.75. TF-IDF marginally improves recall in validation but ties
holdout EM and has slightly lower holdout F1. BM25 is our frozen baseline.

**Did you try dense retrieval?**

The main retrieval comparison covers BM25, title BM25, and TF-IDF cosine.
Dense retrieval remains an extension. The assignment permits sparse retrieval
and gives extra credit for more explored approaches.

**What is the difference between Recall@k, EM and F1?**

Recall@k asks whether any retrieved top-k passage contains a normalized
answer alias. Our Qwen3 run additionally admits normalized human answers in
its lexical matching rule. EM checks exact agreement between a normalized prediction and a gold
answer or alias. F1 measures normalized-token overlap. The official scorer
chooses the best score over the accepted ground truths.

**Does Recall@5 guarantee the same level of QA accuracy?**

Recall@5 is a lexical coverage proxy. An alias can appear in a misleading passage,
and a correct answer can be produced from paraphrased context or knowledge
without that precise string. We measure QA outcomes separately for these groups.

**How is oracle evidence constructed? Is it an upper bound?**

The oracle considers all supplied evidence chunks for lexical gold matches.
The local baseline selects in document order. Qwen3 selects in BM25 order
after filtering the entire ranked pool, retaining up to five. Our historical
local oracle uses the official accepted ground-truth rule, which includes
normalized human answers. In the course-rule replay, 317 of 318 questions had
a normalized-alias oracle passage. Thirteen questions had different fitted
context. Regenerating both readers on those questions gave oracle EM/F1 of
65.41/75.35 for Qwen2.5 and 27.99/44.49 for SmolLM2. The table above gives
the original frozen experiment. The oracle approximates ideal retrieval,
but generation can still fail or suffer from longer inputs. SmolLM2's results
illustrate that limitation.

**Why didn't you simply keep increasing the context size?**

Longer input can contain redundant or misleading information, can increase
cost, and may require truncation. We observed that oracle inputs are longer
and 128 cases are truncated, with lower SmolLM2 oracle accuracy. A controlled
long-context experiment would be needed to isolate the effect of length.

**What does LoRA do? What makes it QLoRA?**

LoRA learns small low-rank matrices whose product represents an update to
a linear layer. QLoRA combines those trainable adapters with a quantized,
frozen base model. This reduces trainable state and helps us fit the 4B model
on a T4. We kept the same base checkpoint and identical frozen evaluation
inputs for the Qwen3 adapter comparisons.

**Why use noisy contexts during training?**

Our goal was to train a reader that could answer when useful evidence appeared alongside other passages. The 5k recipe places one accepted-string-matching passage among one to four BM25 passages without a matching string. A passage without a matching string can still help a person answer the question. Isolating the effect of this recipe would require a comparison with the same 5,000 training questions and a different context construction.

**Does the 5k result show that more training data is useless?**

No. The two adapters tie here on RAG EM and differ in context recipe. The
paired EM interval for 5k minus 1k spans -3.14 to +3.14 points. A matched
experiment changing only training-set size, ideally across seeds, would be
needed to identify a causal size effect.

**What does the confidence interval mean?**

We resample the same 318 question IDs with replacement, preserving the paired
model predictions. For the Qwen3 comparisons we use 2,000 bootstrap replicates.
The interval quantifies question-level evaluation uncertainty for the saved
versions. It does not estimate training-seed variability.

**How does Kev decide to expand?**

The initial controller receives the question, selected passages and its
remaining action budget. It can answer, request more passages from the
existing BM25 ranking, or abstain. The semantic variants use a sufficiency
or candidate-support probability with a threshold of 0.5. It never receives
the gold answer. Expansion reveals previously ranked evidence, so these
tests do not implement new retrieval rounds or query reformulation.

**Did the decision model help?**

The three original option-order trials show identical 11/30 EM for Kev and
fixed top-two. New semantic variants have some positive effects, particularly
Kev passage ranking at 14/30, but the stronger fixed top-five reference reaches
15/30 with lower local latency. We kept these studies as exploratory evidence.

**How much did Kev cost?**

The semantic reranker averages 4.83 controller calls and one generator call
per question. Its measured time is 0.797 seconds per question, compared with
0.630 for fixed top-five. Timing excludes startup and shared ranking.
The two model tokenizers differ, so their token counts should be interpreted
separately.

**What is the strongest limitation of the project?**

The Qwen3 fine-tuning comparison reuses the course test after earlier inspection,
and evaluates one saved model per version. Lexical aliases are an imperfect
grounding proxy, and the results are specific to supplied documents. Kev uses
a small exposed development subset. A new, frozen evaluation and multiple
training seeds would strengthen generalization claims.

**Where are the reproducibility materials?**

The repository includes the integrated report, notebooks, exact model revisions,
frozen protocols, official scorer, result artifacts and offline audit
commands. It retains separate results for local baseline, QLoRA and Kev.
The large binary training state is stored separately from the GitHub source.

## Results and materials

- [Project report](../report/project-report.pdf) and [official poster](../poster/project-poster.pdf)
- [Per-question local results](../analysis/final-test-318/paired-results.csv) and [strict alias-only oracle replay](../analysis/alias-only-oracle.md)
- [Qwen3 training and evaluation results](../experiments/03-main-5000/COLAB_MAIN_RESULTS.md) and [Kev development results](../experiments/04-kev-development/README.md)
