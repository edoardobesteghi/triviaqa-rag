# Local inference baseline

How much does providing Wikipedia evidence change the answers of a small instruction model? We compared Qwen2.5-1.5B and SmolLM2-1.7B on the same 318 TriviaQA questions. Both models gave more exact answers with BM25 retrieval than they did from memory. Giving them passages selected using the reference answers helped Qwen further, while SmolLM2 performed worse with those passages.

## Design

The course split reserves the first 7,900 questions of the Wikipedia training file for validation. The other 53,988 form the training set. This inference-only experiment ran on all 318 questions from the verified Wikipedia development file, which serves as the course test. We chose the prompt and retrieval settings on validation before running the test.

For each question, BM25 ranked 140-word chunks from its associated Wikipedia documents, with 40 words of overlap, `k1 = 1.5` and `b = 0.75`. We measured retrieval coverage through rank 10 and supplied up to five chunks in the RAG condition. Closed-book generation used the question alone. The lexical oracle selected chunks in document order using the reference answers.

Both models ran locally on Apple Silicon using MLX and 4-bit quantization. They used their native chat templates with the same evidence prefix, a 3,072-token input budget and greedy decoding with at most 24 new tokens.

## Results

Official TriviaQA exact match (EM) and token F1 are percentages. The first three columns come from the frozen baseline run. The last column comes from a later replay on the same questions.

| Model | Closed-book EM / F1 | BM25 RAG EM / F1 | Original oracle EM / F1 | Alias-only oracle EM / F1 |
|---|---:|---:|---:|---:|
| Qwen2.5-1.5B | 22.96 / 34.82 | 57.23 / 68.13 | 65.72 / 75.74 | 65.41 / 75.35 |
| SmolLM2-1.7B | 28.30 / 35.20 | 51.26 / 59.56 | 27.67 / 44.55 | 27.99 / 44.49 |

The original oracle matched normalized aliases and normalized human answers. Restricting the oracle to the dataset's `NormalizedAliases` field changed the supplied passages for 13 questions. We regenerated both models' answers for those questions and reused the saved answers for identical prompts. [Alias-only replay and per-question results](../analysis/alias-only-oracle.md)

BM25 returned at least one normalized alias for 216 questions at rank 1 (67.92%), 290 within the top five (91.19%) and 299 within the top ten (94.03%). An alias can appear in a passage that does little to answer the question. Moving from closed book to RAG gave Qwen 133 new exact matches and cost it 24. SmolLM2 gained 103 and lost 30. The original run produced all 1,908 predictions with zero execution errors. The experiment did not isolate the effect of passage length or composition on SmolLM2's oracle scores.

## Data and reproduction

- [Frozen protocol](../protocols/final-evaluation.frozen.json) and [reproduction guide](../reproduction-guide.md)
- [Detailed test analysis and examples](../analysis/final-test-318.md) and [paired results for every question](../analysis/final-test-318/paired-results.csv)
- [Prompt comparison on validation](../analysis/prompt-study-validation-200.md) and [retrieval comparison on validation](../analysis/retrieval-study-validation-400.md)
- [Qwen3 development pilot](02-evidence-pilot/COLAB_FINETUNING.md) and [matched Qwen3 results on the same course test](03-main-5000/COLAB_MAIN_RESULTS.md)
