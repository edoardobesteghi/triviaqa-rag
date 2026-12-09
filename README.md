# Answering TriviaQA with retrieved evidence

**Edoardo Besteghi and Luka Sagolj** · ATNLP · University of the Basque Country (UPV/EHU)

When a reader gives a wrong answer, did retrieval miss the evidence, or did the reader fail to use it? On 318 TriviaQA questions, BM25 put an accepted answer alias in the top five passages 290 times. Qwen2.5 still missed 113 of those answers. We investigated whether training a reader on noisy passages could help and whether a small model could choose better passages to show it.

[Read the report (PDF)](docs/report/project-report.pdf?raw=1) · [Course brief (PDF)](docs/task.pdf?raw=1) · [Reproduce the experiments](docs/reproduction-guide.md)

**Poster · *Closed book, open book, cheat sheet.*** [View the A2 poster (selectable text)](docs/poster/poster.pdf?raw=1) · [Download the A2 print edition](docs/poster/poster-print.pdf?raw=1) · [Preview](docs/poster/poster-preview.png) · [Source and build instructions](docs/poster/README.md)

## How we chose the pipeline

| Decision | Evidence behind it |
|---|---|
| Keep BM25 and the original local prompt | On 200 held-out validation questions, TF-IDF found an alias in the top five more often (80.0% versus 78.5%), but both retrievers produced 42.5% RAG exact match. A stricter prompt improved EM by two points on a separate 100-question holdout while F1 stayed almost flat. [Retriever comparison](docs/analysis/retrieval-study-validation-400.md) · [Prompt comparison](docs/analysis/prompt-study-validation-200.md) |
| Compare memory, retrieval and an oracle | The same two readers answered the same questions with no passages, up to five BM25 passages, or passages selected using reference answers. Retrieval helped both readers. The alias-only oracle improved on RAG for Qwen2.5 and scored lower for SmolLM2. [Local baselines](docs/experiments/01-local-baseline.md) · [Alias-only oracle](docs/analysis/alias-only-oracle.md) |
| Train the reader with the retriever fixed | A Qwen3 pilot used 1,000 natural BM25 contexts. For 5,000 examples we deliberately mixed one answer-bearing passage with up to four distractors. Both adapters answered 270 test questions exactly, up from 251 for their common base. [Pilot](docs/experiments/02-evidence-pilot/COLAB_RESULTS_2026-11-08.md) · [5k training recipe](docs/experiments/03-main-5000/COLAB_MAIN_5K.md) |
| Keep fixed top five as the reference | On the same 30 development questions with a fixed Qwen2.5 reader, Kev's reranker got 14 exact answers at 0.797 s/question. Passing all five passages directly got 15 at 0.630 s/question. [Kev policies, calls and timings](docs/experiments/04-kev-development/README.md) |

We followed the course split. The first 7,900 Wikipedia training questions formed validation, the remaining 53,988 formed the training pool, and all 318 verified Wikipedia development questions served as the course test. BM25 searched only the Wikipedia documents supplied for each question. We used 140-word passages with 40 words of overlap, measured retrieval through rank ten, and passed up to five passages to the generator in standard RAG. [Frozen baseline settings](docs/FINAL_EVALUATION_PROTOCOL.md)

## What changed after fine-tuning?

![Of 318 questions, the 5k adapter alone got 35 right and the base model alone got 16 right. Both got 235 right and both missed 32.](docs/figures/rag-exact-matches.png)

The three versions of Qwen3 saw the same questions and retrieved passages. Exact Match (EM) counts answers matching an accepted answer after normalization. F1 measures token overlap, so a partially matching answer can earn credit.

| Qwen3-4B with BM25 | Exact answers | EM | F1 |
|---|---:|---:|---:|
| Base model | 251 / 318 | 78.93% | 84.92% |
| QLoRA · 1,000 training examples | 270 / 318 | 84.91% | 88.27% |
| QLoRA · 5,000 training examples | 270 / 318 | 84.91% | 88.00% |

For the 5k adapter, the gain over base was **5.97 percentage points** in EM (paired 95% bootstrap interval **+1.57 to +10.39**). On the question about the length of Lent, the base answered *40 days* and the adapter answered *40*. The accepted forms were *40* and *forty*. In 19 of the 35 newly exact answers, the base had already produced a gold alias inside a longer answer. The wording explains part of the change in score. [Paired predictions](results/colab-main-2026-11-08/main-audit/paired_transitions.csv) · [Poster analysis](docs/poster/README.md#what-changed-in-the-answers)

The 1k and 5k recipes changed both the training size and the way passages were chosen. Each used one seed, and the team had already inspected the course test during the local baseline. The tie in EM leaves the effect of training size alone unresolved. [All nine scores, uncertainty and runtime](docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md) · [Result tables](results/README.md)

## Reproduce a result

From the repository root, recompute retrieval coverage and verify the Kev score tables using Python 3.12. Both commands read the saved artifacts and run on CPU.

```bash
python3 scripts/audit_course_alias_recall.py
python3 docs/experiments/04-kev-development/audit_public_scores.py
```

To run new experiments, the [local notebook](notebooks/01_triviaqa_rag_it.ipynb) walks through retrieval and inference on Apple Silicon. The [Colab notebook](notebooks/03_colab_qlora_main.ipynb) runs QLoRA on a GPU with resumable checkpoints. The [reproduction guide](docs/reproduction-guide.md) covers setup, score verification, report compilation and poster verification.

The project uses TriviaQA by Joshi, Choi, Weld and Zettlemoyer. The [sources and data notes](docs/references/source-notes.md) describe the dataset, models and official scoring code.
