# Error analysis: first 100 validation questions

This is a diagnostic analysis of an existing run, not a new experiment or a test-set evaluation. No model was run and no benchmark predictions, gold answers, prompts, or scorer rules were changed.

## Scope and method

Model: Qwen2.5-1.5B-Instruct, MLX 4-bit. BM25 ranks 140-word chunks with 40-word overlap within each question's associated Wikipedia documents. RAG supplies up to five chunks. Results do not describe retrieval over a global Wikipedia corpus.

All 300 predictions were re-scored with the existing official scorer wrapper. Question IDs were checked across conditions and all top-five alias-hit flags were recomputed from saved text. No execution errors were present. The CSV contains one row per question, including all three predictions and their scores.

## Results

| Condition | EM (%) | F1 (%) |
|---|---:|---:|
| closed_book | 19 | 27.11 |
| rag | 38 | 52.16 |
| oracle | 47 | 61.81 |

| Accepted alias in top five | RAG exact | RAG non-exact | Total |
|---|---:|---:|---:|
| Yes | 38 | 38 | 76 |
| No | 0 | 24 | 24 |

Thus 24/62 non-exact RAG outputs coincide with a top-five alias miss, while 38/62 occur despite an alias hit. These are diagnostic groups, not mutually proven causal explanations. Alias presence does not establish that a chunk answers the question, and EM failure does not necessarily establish factual incorrectness.

Closed-book to RAG transitions: 27 non-exact to exact, 8 exact to non-exact, 11 exact in both, 54 non-exact in both. Net gain: 19 percentage points of EM. These changes include formatting effects.

Accepted aliases are present in the actually supplied RAG chunks for 76/100 questions. RAG context was shortened for 0/100 questions. Among non-exact RAG outputs, 22 contain a full normalized gold alias as a token-boundary phrase. This is a screening flag, not a corrected accuracy score: additional text can introduce wrong claims.

## Reviewed examples

### tc_9: Retrieval helps

Question: Which city does David Soul come from?

Dataset gold value: **Chicago**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "New York City" — EM 0, F1 0.400.
- rag: "Chicago, Illinois" — EM 1, F1 1.000.
- oracle: "Chicago, Illinois" — EM 1, F1 1.000.

The supplied David_Soul.txt#0 explicitly places his birth in Chicago, Illinois. RAG corrects the closed-book answer New York City.

### tc_134: Retrieval miss

Question: What was Hitchcock's first sound movie?

Dataset gold value: **Blackmail**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "\"Shadow of a Doubt\" (1943)" — EM 0, F1 0.000.
- rag: "Suspicion" — EM 0, F1 0.000.
- oracle: "Blackmail" — EM 1, F1 1.000.

No accepted alias occurs in the top five retrieved chunks. RAG answers Suspicion; oracle answers Blackmail correctly. This is a useful retrieval-improvement candidate, not proof that retrieval is the sole cause.

### tc_16: Generation error despite useful evidence

Question: What is Bruce Willis' real first name?

Dataset gold value: **Walter**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "Bruce" — EM 0, F1 0.000.
- rag: "Bruce" — EM 0, F1 0.000.
- oracle: "Bruce" — EM 0, F1 0.000.

Bruce_Willis.txt#0 starts with Walter Bruce Willis. The model answers Bruce in all three conditions despite Walter being present in the supplied RAG context.

### tc_10: Answer-format failure

Question: Who won Super Bowl XX?

Dataset gold value: **Chicago Bears**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "The Dallas Cowboys won Super Bowl XX, defeating the Tampa Bay Buccaneers 45-10." — EM 0, F1 0.000.
- rag: "The Chicago Bears won Super Bowl XX against the New England Patriots." — EM 0, F1 0.333.
- oracle: "The Chicago Bears won Super Bowl XX." — EM 0, F1 0.500.

The supplied Super_Bowl_XX.txt#0 states that the Bears defeated the Patriots. RAG names the correct winner but adds a sentence; the official scorer assigns EM=0. This is not a wrong-winner example.

### tc_8: Apparent gain caused by formatting

Question: From which country did Angola achieve independence in 1975?

Dataset gold value: **Portugal**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "Angola achieved independence from Portugal in 1975." — EM 0, F1 0.250.
- rag: "Portugal" — EM 1, F1 1.000.
- oracle: "Portugal" — EM 1, F1 1.000.

Both predictions name Portugal. Closed-book wraps it in a sentence (EM=0); RAG returns Portugal alone (EM=1). Therefore the 27 EM improvements are not all newly acquired factual knowledge.

### tc_3: Alias hits are not sufficient evidence

Question: Where in England was Dame Judi Dench born?

Dataset gold value: **York**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "Dame Judi Dench was born in Bristol, England." — EM 0, F1 0.200.
- rag: "Heworth, North Riding of Yorkshire" — EM 0, F1 0.500.
- oracle: "Heworth, North Riding of Yorkshire" — EM 0, F1 0.500.

The gold value is York. Some oracle passages mention York in unrelated historical or cultural contexts. RAG and oracle answer Heworth, North Riding of Yorkshire, matching the birthplace wording in the supplied biography but not an accepted exact answer. Flag this as an evidence/answer-granularity mismatch rather than automatically treating it as hallucination.

### tc_228: Apparent regression caused by formatting

Question: Which actor won an Academy Award for his performance in The African Queen?

Dataset gold value: **Humphrey Bogart**. Scoring uses the full accepted answer set, not only this display value.

- closed_book: "Humphrey Bogart" — EM 1, F1 1.000.
- rag: "Humphrey Bogart won an Academy Award for Best Actor for his performance in The African Queen." — EM 0, F1 0.250.
- oracle: "Humphrey Bogart won an Academy Award for Best Actor for his performance in The African Queen." — EM 0, F1 0.250.

Closed-book returns Humphrey Bogart alone; RAG returns a full sentence naming him. EM drops even though the named actor remains the same.

## Oracle limitation

The existing oracle selects alias-containing chunks in document order, then removes trailing chunks to fit the token budget. It does not guarantee question-relevant evidence: the Judi Dench example includes unrelated York mentions. Its 97% coverage is lexical coverage, not a human-verified supporting-evidence rate, and its 47% EM is not a theoretical upper bound. Do not attribute every oracle error solely to the generator.

## Proposed next step (not executed)

Run a controlled answer-format prompt comparison using a concise instruction and fixed, unrelated formatting examples across all three conditions. Keep the same questions, model, retrieval and official scorer, and preserve this baseline. Do not use each question's gold answer to clean its prediction. Compare exact/non-exact transitions and F1, then validate the choice on a separate, previously uninspected validation subset. Treat prompt gains on these inspected 100 questions as development results. Audit oracle selection separately before interpreting it as evidence quality.

## Reproducibility

Source run: `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/`.

Source file SHA-256 checksums:

- `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/summary.json`: `3e39e479f47d76bc04888c1ba1d3470b68ba105024d39c4124ddf45a5b2e5ea7`
- `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/run_manifest.json`: `88934352e45db5d1e5018becf622b36f5a95428078f907746badd9d4655e5fce`
- `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/results/closed_book.jsonl`: `03876639c2a5de6b377953027f557093855f8bb7c9b13168b83729efaff299ba`
- `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/results/rag.jsonl`: `130d4c63de2f196758e7d0c8f947c8f087a9697e8cfc889bd08b5f82ea3a1f08`
- `outputs/runs/validation-100-qwen2.5-1.5b-instruct-4bit/results/oracle.jsonl`: `00bfe16860a487db40a5521604344f5b6b0e1fba0fed90a7ea364485c4cff3c4`
