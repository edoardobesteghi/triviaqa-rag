# TriviaQA RAG — poster presentation

Edoardo Besteghi and Luka Sagolj · ATNLP · 10 December 2026

This is a proposed speaking plan for the two presenters. Adapt the duration to
the lecturer's instructions. A rehearsal of about six minutes gives each speaker
roughly three minutes, followed by questions.

## Speaker 1 — Problem, evidence retrieval, and local baselines

### Opening (30 seconds)

Our question is how compact language models use retrieved evidence to answer
factoid questions, and whether fine-tuning makes them more effective when that
evidence includes distractors.

We use the Wikipedia subset of TriviaQA. The first 7,900 questions from the
original training file make up validation, the remaining 53,988 form training,
and all 318 verified Wikipedia development questions form the course test.
For each question we retrieve passages from its supplied documents.

### Pipeline (60 seconds)

Point to the three branches in the poster.

We split the evidence documents into 140-word chunks with 40-word overlap.
BM25 ranks chunks by lexical relevance to the question. We retrieve ten and
supply the top five to the generator.

Closed book supplies the question without evidence. Our RAG method supplies
BM25 evidence. The lexical oracle selects gold-matching chunks directly from
the original evidence pool. In the local baseline, oracle context follows
document order. For Qwen3, all BM25-ranked chunks are filtered by gold
matches before retaining up to five, then fitting the prompt. Gold answers are used for
this diagnostic oracle and the evaluation, and excluded from the query-only
RAG inference path.

We compare different evidence conditions with the same generator and short-answer
prompt format. The baseline models share a fitted evidence prefix under their
native chat templates. We use greedy decoding with a maximum of 24 new tokens.

The official TriviaQA scorer measures Exact Match (EM) and token-level F1.
Recall@k measures the proportion of questions whose top-k passages contain
an accepted normalized answer alias.

### Retrieval and baseline results (90 seconds)

Mention that we explored BM25, title-augmented BM25 and TF-IDF cosine.
TF-IDF improved validation Recall@5 slightly. On a separate 200-question
validation holdout, TF-IDF and BM25 produced the same 42.5 EM, with F1 of
51.73 and 51.92 respectively. We retained BM25.

The first experiment uses two local quantized readers, Qwen2.5-1.5B-Instruct
and SmolLM2-1.7B-Instruct, without training them.

| Condition | Qwen2.5 EM (%) | Qwen2.5 F1 (%) | SmolLM2 EM (%) | SmolLM2 F1 (%) |
|---|---:|---:|---:|---:|
| Closed book | 22.96 | 34.82 | 28.30 | 35.20 |
| RAG | 57.23 | 68.13 | 51.26 | 59.56 |
| Oracle | 65.72 | 75.74 | 27.67 | 44.55 |

Both improve strongly with RAG. Retrieval helps and can also hurt individual
answers. Qwen gains 133 exact matches versus closed book, loses 24, and has
161 unchanged exact-match outcomes. SmolLM2 gains 103, loses 30, and has
185 unchanged exact-match outcomes.

An illustrative gain is the Habsburg-name question. With retrieval Qwen switches
from Austria to the accepted answer Switzerland. An example of harm is the
mechanical-shark question, where Qwen switches from Bruce to Baxter.

The oracle has better Qwen scores but worse SmolLM2 scores. The oracle contexts
are longer and 128 are truncated within our shared input budget. This suggests
a question about how models handle longer evidence. We did not isolate the
cause experimentally.

Transition to speaker 2: Both model selection and evidence selection matter,
so the next experiment focuses on improving the generator under noisy retrieval.

## Speaker 2 — Fine-tuning, Kev, and conclusions

### Fine-tuning design (60 seconds)

The main extension uses Qwen3-4B-Instruct-2507 with QLoRA, updating low-rank
adapter weights while the quantized base weights remain frozen. We use NF4
double quantization, FP16 compute, rank 16, alpha 32, dropout 0.05, and LoRA
on attention and MLP projections.

The 5k run uses 5,000 distinct original-training questions, one epoch, batch
size one with eight accumulated microbatches, and 625 successful optimizer
updates. Each context includes one lexical gold-matching passage and one to
four other BM25 passages without a matching accepted string. This creates controlled
lexical distractors.

We checkpointed the run on Colab. When GPU access became unavailable,
we resumed from checkpoint 590 on Kaggle and finished the final 35 updates
on a Tesla T4.

We compare the base Qwen3, the completed historical 1k adapter (natural
top-five BM25 training contexts), and the 5k adapter under identical evaluation
prompts, question IDs and evidence per condition.

### Matched results (60 seconds)

All scores are official TriviaQA scores, 318 questions per condition.

| Qwen3 version | Closed book EM | Closed book F1 | RAG EM | RAG F1 | Oracle EM | Oracle F1 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 41.51 | 47.86 | 78.93 | 84.92 | 83.96 | 89.58 |
| 1k | 44.34 | 49.43 | 84.91 | 88.27 | 88.68 | 91.73 |
| 5k | 39.31 | 44.22 | 84.91 | 88.00 | 87.11 | 91.00 |

Point to the main result: RAG exact-match accuracy increases from 251/318
to 270/318.

For the 5k model, this is 35 gains and 16 losses, for a net gain of 19.
The paired EM difference is +5.97 percentage points, with a 95% question-bootstrap
interval of +1.57 to +10.39. The 5k F1 improvement is +3.08 percentage points.

Both trained adapters give 270 exact matches. Their RAG EM difference is
0.00 points, and their F1 difference (5k minus 1k) is -0.27. The recipes differ
in training context construction as well as the number of examples, so we
cannot attribute that tie to dataset size alone. The 5k closed-book performance
also declines, which underlines the value of reporting all three conditions.

Frozen Qwen3 strict normalized-alias Recall@1/5/10 is 67.92/91.19/94.03%.
The broader accepted-string recall is 68.87/91.51/94.34%. Qwen3 accepts both normalized aliases and human answers.
Of 291 RAG contexts with an accepted-string match, the 5k model answers
90.03% exactly. Of 27 without a matching accepted string, it answers 29.63%
exactly. Lexical occurrence is an imperfect proxy for
genuine support.

### Kev and practical conclusion (60 seconds)

We explored a small decision model called Kev-0.8B with the original local
Qwen2.5 reader, on the same 30 exposed validation questions. In three tests
that rotate the action option order, fixed top-two and Kev have the same 11
exact answers. Kev sometimes abstains and never chooses expansion in these
three tests.

Additional variants make binary decisions about passage sufficiency, candidate
support, or individual passage relevance. The results of the semantic tests:

| Method | Correct / 30 | EM (%) | F1 (%) | Seconds / question |
|---|---:|---:|---:|---:|
| Fixed top-2 | 11 | 36.67 | 46.67 | 0.335 |
| Fixed top-5 | 15 | 50.00 | 59.44 | 0.630 |
| Binary sufficiency | 10 | 33.33 | 41.67 | 0.561 |
| Candidate verification | 12 | 40.00 | 50.00 | 0.731 |
| Kev-ranked top-2 | 14 | 46.67 | 54.44 | 0.797 |

Kev's reranker improves on the fixed two-passage baseline, but fixed top-five
answers more questions correctly and is faster in this local comparison.

Our practical recommendation is fixed BM25 top-five RAG with an adapted Qwen3
reader. The experiments are limited by a question-associated corpus, lexical
evidence matching, one training seed, historic test reuse for the extension
and 30 exposed development questions for Kev. The project repository includes
protocols, prediction or score artifacts and audits.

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

A useful retriever is imperfect. We teach the generator to pick relevant
information from a context that includes irrelevant candidates. A support
chunk matches an accepted answer string, while 1–4 BM25 distractors have no
matching accepted string. The lexical construction scales automatically. Human inspection
would be needed to establish that every distractor is genuinely irrelevant.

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

## Rehearsal checklist

- Both presenters should be able to draw the three evidence paths independently.
- Explain the difference between 30 unique development questions for Kev and the
  318 course-test questions for reader evaluation.
- Memorize the matched Qwen3 RAG comparison and distinguish it from the different
  local baseline models.
- Be prepared to explain why the oracle is diagnostic and why 5k and 1k tie.
- Show the strongest empirical finding together with the corresponding limitation.
- Use the [project report](../report/project-report.pdf), [poster](../poster/project-poster.pdf),
  [main QLoRA results](../experiments/03-main-5000/COLAB_MAIN_RESULTS.md),
  and [Kev results](../experiments/04-kev-development/README.md) as references.
