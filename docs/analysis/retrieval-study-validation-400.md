# Controlled Retrieval Comparison

## Scope

This study compares the existing question-associated BM25 retriever with two
retrievers fixed in advance: BM25 over title-prefixed scoring text and per-question
TF-IDF cosine. Candidate selection used validation questions `[0:200]`. The
selected TF-IDF policy was frozen in
`outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/selection_frozen.json`
before the disjoint validation holdout `[200:400]` was evaluated.

The holdout comparison uses only the baseline and frozen selected policy. The
TF-IDF results below therefore do not combine development and holdout metrics.
The title condition is not evaluated on holdout and is reported only as a
development candidate, as required by the study contract.

This is a bounded validation experiment, not a full-validation, global-corpus, or
test-set result.

## Fixed design

| Item | Setting |
| --- | --- |
| Split | TriviaQA Wikipedia validation |
| Development | `validation[0:200]` |
| Holdout | `validation[200:400]` |
| Corpus | Each question's supplied `EntityPages`/`SearchResults` documents |
| Chunking | 140 words, overlap 40 |
| Ranking depth | Top 10 |
| RAG context depth | Top 5 |
| Relevance label | Official normalized answer aliases |
| RAG prompt | Unchanged `triviaqa-local-v1` legacy prompt |
| Generator | Local Qwen2.5-1.5B-Instruct-4bit at pinned revision |
| Decoding | Greedy, at most 24 new tokens |
| Input budget | 3,072 tokens |

BM25 keeps the existing `k1=1.5`, `b=0.75`, tokenizer, and stable tie break.
`title_bm25` prepends the evidence title once to the scoring text only. Its
returned chunks and RAG text remain unchanged. `tfidf_cosine` uses
`tf = 1 + ln(count)` and `idf = ln((N + 1) / (df + 1)) + 1`. Query terms outside
the per-question corpus vocabulary are ignored. Empty query or document norms
produce score zero. Both alternatives use the same `(doc_index, chunk_index,
filename)` tie break as BM25.

## Development result and frozen choice

Values are percentages over 200 development questions.

| Policy | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Baseline BM25 | 49.0 | 78.0 | 88.5 |
| Title BM25 | 48.5 | 77.0 | 88.0 |
| TF-IDF cosine | **53.5** | **79.0** | **90.0** |

The declared lexicographic rule sorts candidates by Recall@5, Recall@1, then
Recall@10, with title BM25 preferred on an exact tie. TF-IDF cosine had the
highest Recall@5 and was selected. It also improved the baseline by 1.0 Recall@5
percentage point, 4.5 Recall@1 points, and 1.5 Recall@10 points on development.
No holdout output existed when this selection was written.

## Holdout retrieval

Values are percentages over the 200 holdout questions.

| Policy | Recall@1 | Recall@5 | Recall@10 |
| --- | ---: | ---: | ---: |
| Baseline BM25 | 46.5 | 78.5 | 85.5 |
| Frozen TF-IDF | **49.0** | **80.0** | **86.5** |

The retrieval-direction result reproduced on the holdout: TF-IDF improved
Recall@1 by 2.5 points, Recall@5 by 1.5 points, and Recall@10 by 1.0 point.

## Holdout RAG

The official TriviaQA scorer reports EM and F1 as percentages. The baseline and
selected retriever each supplied their own top-five prefix under the same prompt
and generator settings.

| Policy | Exact match | F1 | Top-5 alias recall | Actually supplied alias recall |
| --- | ---: | ---: | ---: | ---: |
| Baseline BM25 | 42.5 | 51.9215 | 78.5 | 78.5 |
| Frozen TF-IDF | 42.5 | 51.7314 | 80.0 | 80.0 |
| Selected minus baseline | 0.0 | -0.1901 | +1.5 | +1.5 |

The alias recalls for retrieved top five and actually supplied context are equal
because no candidate was removed by the 3,072-token budget. The mean number of
supplied chunks was 4.96 for both policies: some question-associated corpora
contained fewer than five nonempty chunks, which is different from a budget
truncation. Mean prompt-token counts were 1,124.340 for BM25 and 1,115.875 for
TF-IDF.

Across paired questions, EM was unchanged overall: nine questions changed from
baseline-only correct to TF-IDF-only correct, and nine changed in the opposite
direction. F1 improved on 13 questions, worsened on 17, and was unchanged on
170. The mean F1 difference was -0.001901 in proportion units, or -0.1901
percentage points.

## Prompt and generation accounting

| Quantity | Count |
| --- | ---: |
| Holdout questions per policy | 200 |
| Logical RAG outputs | 400 |
| Successful logical outputs | 400 |
| Final generation failures | 0 |
| Actual model-generation calls | 376 |
| Exact-prompt cache reuses | 24 |
| Paired questions with identical rendered prompts | 24 |
| Paired questions with identical top-five chunk IDs | 24 |
| Paired questions with identical top-ten chunk IDs | 8 |

An output was reused only when the complete rendered prompt SHA-256 matched a
previously generated prompt. Every reused row records the source question and
source policy. Different prompts were never substituted.

## Historical index metadata correction

The original completed run saved holdout `validation_index` values as `0..199`,
relative to `validation[200:400]`. Those raw rows were not rewritten after
inference. Each row's actual absolute validation position was resolved from its
`QuestionId` against the validation split:

| Question ID | Holdout position | Absolute validation index |
| --- | ---: | ---: |
| `tc_493` | 0 | 200 |
| `tc_921` | 199 | 399 |

The full 200-row correction is in
`outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/corrected_holdout_index_by_question.csv`
and the corresponding JSON map. The auditor verifies every question ID's
absolute position and reports
`passed_with_documented_historical_index_defect`; it does not claim a fully clean
metadata pass. Future runs now record absolute validation indices directly.

The raw run fingerprint remains
`c2af54a7165c5f44109e94d3541a4cbe933cbdf2be7348b5a0bc533a042c0821`.
The run manifest records implementation fingerprint
`45d690fb5f437fc860422654acc88434d88b578f021918b6ae625d919332f77f`;
the corrected future-row implementation fingerprint is
`06e470e66e09eff78a501468ff065ef753258c6924816f0d4baef7069df35df6`.
This expected mismatch documents code drift after the raw inference run. The
stored IDs, rankings, prompts, predictions, scores, and generation accounting
remain valid and were replay-audited without another inference run.

## Examples

`tc_870`, "Who became leader of the Bosnian Serbs in 1992?", illustrates a
retrieval-driven exact-match gain. BM25 placed the first alias-bearing chunk at
rank 6 and produced `Ratko Mladić`; TF-IDF moved the first hit to rank 5 and
produced the accepted `Radovan Karadžić`.

`tc_921`, "What was the first sitcom to reach No 1 in the Nielsen ratings?",
changed from `Seinfeld` to the accepted `I Love Lucy` while moving the first
alias-bearing chunk from rank 3 to rank 2.

Resolution was not consistently beneficial. For `tc_591`, both retrievers placed
an alias-bearing chunk at rank 1, but BM25 produced the accepted `Vicki
Lawrence` and TF-IDF produced `Reba McEntire`. For `tc_536`, the selected policy
produced a complete factual sentence where the baseline produced the accepted
`Flint, Michigan`, lowering F1 despite correct facts in the longer answer.
These regressions show that evidence ordering and model answer form affect the
RAG outcome independently of whether any alias appears in the top five.

## Interpretation

The frozen TF-IDF policy improved retrieval coverage on both development and
holdout in this bounded slice. That improvement did not translate into a
reliable answer-level gain: EM was tied, aggregate F1 was slightly lower, and
the paired wins and regressions were symmetric on EM. The result is therefore
inconclusive at the RAG level for this slice.

The baseline remains the project default. TF-IDF is not adopted as the main
retriever. No significance claim is made, and the study does not establish
performance on the full validation set, global-corpus retrieval, or test data.

## Provenance

| Artifact | SHA-256 |
| --- | --- |
| Dataset archive | `ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9` |
| Validation split | `9d9e63242229c05ede0e9442f5abd63f14da43740eac4064ec2ebba8f35e4486` |
| Evidence manifest | `2b52bdad2942ef35dd20527706b281ddd1b30c6fd26229b279f4accaa913afee` |
| Model tree | `73873b3fcef9aea2b01ed766524a722c6420e28bb8f8b05e7eb50ea72034a03c` |
| Legacy prompt contract | `5c5f892f58d2347dcd5c7c6255acf539f2596a2dac9b125a3cce0e4f395b15fa` |
| Development retrieval rows | `43ece4f9a961ffd6a72843312c2d0478d3bed9653fe3e1a2e69d8487b113008e` |
| Frozen selection file | `851196e872d5536bb2d4f2bf45fb4113c9688a822c72bcfb2a8a8270df895342` |
| Baseline holdout rows | `09d1a492f9d0ee63ae90e238c77a4eb6022df47067f101d5310616a91d73e364` |
| TF-IDF holdout rows | `d67d0134fc14564e8654ce069c7f3059614f5ba6cbca4cb6d71073eee03bf24c` |
| Original run manifest | `f2e0731c88f4f2409cf5e1d80a9f1aefa2b186b5a6fac148390375e20dc6d4aa` |
| Corrected holdout index map | `49ed1414f6e2178c0db8cd38b93e53373b5cea9fa20789c81eaf9f6c538b9275` |

The run fingerprint is
`c2af54a7165c5f44109e94d3541a4cbe933cbdf2be7348b5a0bc533a042c0821`.
The frozen selection fingerprint is
`8743f6cb3f7b8f1442aa20075d523ae8aa09ebd4e2d1496795cde0af8af981fb`.

The audit at
`outputs/runs/retrieval-study-validation-400-qwen2.5-1.5b-instruct-4bit/audit.json`
replays all 1,000 stored rankings from question text and supplied chunks, checks
the exact question and policy keys, verifies supplied-context alias coverage and
prompt hashes, resolves holdout IDs to absolute validation positions, and
reproduces the official metrics. Its status deliberately retains the historical
index exception.

## Reproduction

```bash
.venv/bin/python -m triviaqa_rag.cli prepare-retrieval-study-evidence
.venv/bin/python -m triviaqa_rag.cli retrieval-study-development
.venv/bin/python -m triviaqa_rag.cli retrieval-study-holdout
.venv/bin/python scripts/audit_retrieval_study.py
```
