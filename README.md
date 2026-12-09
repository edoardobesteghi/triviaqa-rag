# Answering TriviaQA with retrieved evidence

**Edoardo Besteghi and Luka Sagolj** · ATNLP · University of the Basque Country (UPV/EHU)

Can a small language model learn to pick an answer out of noisy Wikipedia passages? On 318 TriviaQA questions, Qwen3-4B answered 251 exactly with BM25 retrieval. After fine-tuning on 5,000 examples containing a supporting passage and distractors, it answered 270 exactly. A smaller training run reached the same total.

[Read the report (PDF)](docs/report/project-report.pdf?raw=1) · [Poster: Closed book, open book, cheat sheet (A2 PDF)](docs/poster/project-poster.pdf?raw=1) · [Reproduce the experiments](docs/reproduction-guide.md)

## What changed after fine-tuning?

![Of 318 questions, the 5k adapter alone got 35 right and the base model alone got 16 right. Both got 235 right and both missed 32.](docs/figures/rag-exact-matches.png)

The three versions of Qwen3 saw the same questions and retrieved passages. Exact Match (EM) counts answers matching an accepted answer after normalization. F1 measures token overlap, so a partially matching answer can earn credit.

| Qwen3-4B with BM25 | Exact answers | EM | F1 |
|---|---:|---:|---:|
| Base model | 251 / 318 | 78.93% | 84.92% |
| QLoRA · 1,000 training examples | 270 / 318 | 84.91% | 88.27% |
| QLoRA · 5,000 training examples | 270 / 318 | 84.91% | 88.00% |

For the 5k adapter, the gain over base was **5.97 percentage points** in EM (paired 95% bootstrap interval **+1.57 to +10.39**). The 1k run used the top five BM25 passages as retrieved. The 5k run explicitly paired support with distractors. Training size and passage selection therefore changed together. Each recipe was trained once, and the course test set had been inspected in earlier experiments. [All nine scores, uncertainty and runtime](docs/experiments/03-main-5000/COLAB_MAIN_RESULTS.md) · [Download the result tables](results/README.md)

## The experiments

| Study | Question | Read more |
|---|---|---|
| Local baselines | How do Qwen2.5 and SmolLM2 answer from memory, with BM25 passages, or with passages selected using the gold aliases? | [Methods and results](docs/experiments/01-local-baseline.md) · [Alias-only oracle](docs/analysis/alias-only-oracle.md) |
| QLoRA with noisy evidence | Does tuning the generator improve answers under the same retrieval conditions? | [Development pilot](docs/experiments/02-evidence-pilot/COLAB_RESULTS_2026-11-08.md) · [5k training recipe](docs/experiments/03-main-5000/COLAB_MAIN_5K.md) |
| Kev passage selection | Can a small decision model choose useful evidence for a fixed Qwen2.5 reader? On 30 development questions the reranker answered 14 exactly, compared with 15 for fixed top-five retrieval. | [Study and costs](docs/experiments/04-kev-development/README.md) |

In every RAG comparison, BM25 searches only the Wikipedia documents supplied for that question. A passage contained a normalized answer alias in the top five for **290 of 318 questions**. An alias can appear in a passage that gives too little context to answer. [Retrieval and examples](docs/analysis/final-test-318.md)

## Reproduce a result

From the repository root, recompute retrieval coverage and verify the Kev score tables using Python 3.12. Both commands read the saved artifacts and run on CPU.

```bash
python3 scripts/audit_course_alias_recall.py
python3 docs/experiments/04-kev-development/audit_public_scores.py
```

To run new experiments, the [local notebook](notebooks/01_triviaqa_rag_it.ipynb) walks through retrieval and inference on Apple Silicon. The [Colab notebook](notebooks/03_colab_qlora_main.ipynb) runs QLoRA on a GPU with resumable checkpoints. The [reproduction guide](docs/reproduction-guide.md) covers setup, score verification, report compilation and poster verification.

The project uses TriviaQA by Joshi, Choi, Weld and Zettlemoyer. The [sources and data notes](docs/references/source-notes.md) describe the dataset, models and official scoring code.
