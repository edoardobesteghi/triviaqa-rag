# Controlled short-answer prompt study on TriviaQA

## Scope

This report compares the unchanged legacy prompt with one prompt candidate
fixed before inference. The evaluation uses the first two disjoint
100-question slices of the prescribed TriviaQA validation split:

- development slice: validation `[0:100]`
- holdout diagnostic: validation `[100:200]`

The candidate was not changed after results from the development slice. It then
ran unchanged on the holdout. No train or test question was used, and no answer
aware output cleanup was applied. Retrieval uses only each question's associated
Wikipedia evidence, so these results do not represent a global-corpus setting.

The comparison covers two prompts and three conditions on each question:

1. legacy system prompt, `triviaqa-local-v1`
2. concise-answer candidate, `triviaqa-short-answer-v1`
3. closed-book, BM25 RAG, and gold-alias oracle

Both prompt variants receive the same question/evidence user structure. For
each question and condition, the study chooses the longest chunk prefix that
fits both prompts under the shared 3,072-token budget. This avoids a hidden
condition in which the longer prompt independently changes returned evidence.

## Scores

Values are official TriviaQA EM and F1 percentages. “Delta” is candidate minus
legacy on the same questions and condition.

### Development: validation `[0:100]`

| Condition | Legacy EM | Candidate EM | EM delta | Legacy F1 | Candidate F1 | F1 delta |
|---|---:|---:|---:|---:|---:|---:|
| Closed-book | 19.00 | 22.00 | +3.00 | 27.11 | 25.48 | -1.63 |
| RAG | 38.00 | 50.00 | +12.00 | 52.16 | 58.17 | +6.01 |
| Oracle | 48.00 | 57.00 | +9.00 | 62.40 | 67.61 | +5.22 |

Across the 300 condition-question pairs, macro EM rose from 35.00% to 43.00%
(`+8.00` percentage points). Macro F1 rose from 47.22% to 50.42% (`+3.20`
points).

| Condition | Legacy-only EM | Candidate-only EM | Both correct | Both wrong | F1 improved | F1 worsened |
|---|---:|---:|---:|---:|---:|---:|
| Closed-book | 4 | 7 | 15 | 74 | 10 | 17 |
| RAG | 3 | 15 | 35 | 47 | 19 | 8 |
| Oracle | 1 | 10 | 47 | 42 | 16 | 8 |

The development result is mixed within the closed-book condition: candidate EM
increased by three points, while F1 decreased by 1.63 points. RAG and oracle
improved under both metrics.

### Holdout: validation `[100:200]`

| Condition | Legacy EM | Candidate EM | EM delta | Legacy F1 | Candidate F1 | F1 delta |
|---|---:|---:|---:|---:|---:|---:|
| Closed-book | 15.00 | 22.00 | +7.00 | 25.10 | 27.97 | +2.87 |
| RAG | 50.00 | 52.00 | +2.00 | 58.55 | 58.50 | -0.05 |
| Oracle | 58.00 | 66.00 | +8.00 | 69.44 | 73.73 | +4.30 |

Across the 300 holdout pairs, macro EM rose from 41.00% to 46.67% (`+5.67`
points). Macro F1 rose from 51.03% to 53.40% (`+2.37` points).

| Condition | Legacy-only EM | Candidate-only EM | Both correct | Both wrong | F1 improved | F1 worsened |
|---|---:|---:|---:|---:|---:|---:|
| Closed-book | 1 | 8 | 14 | 77 | 16 | 15 |
| RAG | 4 | 6 | 46 | 44 | 9 | 9 |
| Oracle | 6 | 14 | 52 | 28 | 17 | 10 |

The holdout confirms a positive aggregate direction, but it does not show a
uniform improvement. In RAG, EM moved from 50 to 52 while F1 moved from 58.55 to
58.50. That holdout RAG result is a modest, inconclusive benefit rather than a
robust improvement. The candidate also has material oracle regressions on six
questions despite a higher net oracle score.

### Pooled descriptive view

| Condition | Legacy EM | Candidate EM | EM delta | Legacy F1 | Candidate F1 | F1 delta |
|---|---:|---:|---:|---:|---:|---:|
| Closed-book | 17.00 | 22.00 | +5.00 | 26.11 | 26.73 | +0.62 |
| RAG | 44.00 | 51.00 | +7.00 | 55.35 | 58.33 | +2.98 |
| Oracle | 53.00 | 61.50 | +8.50 | 65.92 | 70.67 | +4.76 |

Across all 600 paired condition-question rows, EM had 60 candidate-only wins,
19 legacy-only wins, 209 joint wins, and 312 joint failures. F1 improved on 87
rows, worsened on 67, and was unchanged on 446. These are descriptive counts for
two fixed slices, not an uncertainty estimate.

## Retrieval

Prompt wording does not affect BM25 input or ranking. Both prompt variants
therefore share the same lexical metrics:

| Slice | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Development `[0:100]` | 0.49 | 0.76 | 0.87 |
| Holdout `[100:200]` | 0.49 | 0.80 | 0.90 |
| Combined | 0.49 | 0.78 | 0.885 |

Oracle candidate/context coverage was 0.97 on development and 0.99 on holdout.
Within each question, legacy and candidate supplied identical chunk IDs,
evidence hashes, and user context hashes. All 1,200 raw rows passed that parity
check; there were no missing-evidence rows or generation errors.

## Paired examples

The following are actual outputs, not edited predictions. All listed pairs used
identical supplied evidence.

| Slice | Condition | Question | Legacy | Candidate | Outcome |
|---|---|---|---|---|---|
| Development | RAG | What is Bruce Willis' real first name? | Bruce | Walter | `0 -> 1` EM, `0 -> 1` F1 |
| Development | RAG | In which country did widespread use of ISDN begin in 1988? | Japan | France | `1 -> 0` EM, `1 -> 0` F1 |
| Holdout | Oracle | Which African country is sandwiched between Ghana and Benin? | Burkina Faso | Togo | `0 -> 1` EM, `0 -> 1` F1 |
| Holdout | RAG | What was the maiden name of Blondie Bumstead? | Boopadoop | Kane | `1 -> 0` EM, `1 -> 0` F1 |

The examples illustrate why the aggregate score is not sufficient on its own.
The candidate often removes long explanations, but it can also over-shorten or
replace a supported answer with a nearby but incorrect entity.

## Historical oracle context

The paired study applies one evidence prefix to both prompts. Because the
candidate instruction is longer, seven development oracle questions contain one
fewer historical chunk than the original 100-question baseline:

| Metric | Historical legacy | Paired legacy |
|---|---:|---:|
| Oracle EM | 47.00 | 48.00 |
| Oracle F1 | 61.81 | 62.40 |
| Mean oracle input tokens | 1545.27 | 1531.44 |
| Questions with changed context | n/a | 7 |
| Questions with changed prediction | n/a | 4 |

The historical baseline remains descriptive. Closed-book and RAG legacy contexts
and predictions reproduced it exactly; the oracle difference comes from the
required shared dual-prompt budget.

## Provenance

| Item | SHA-256 or revision |
|---|---|
| Legacy prompt spec | `5c5f892f58d2347dcd5c7c6255acf539f2596a2dac9b125a3cce0e4f395b15fa` |
| Candidate prompt spec | `5166ceef8ac618ec32f0b84cfa5d7ec38f7b81193d2232f495f7f6a965a16403` |
| Combined prompt contract | `f07c0cba1226c98a1bb379b8efc382541b7ecb1293ef0cf5221da2199c3c9818` |
| Dataset archive | `ef94fac6db0541e5bb5b27020d067a8b13b1c1ffc52717e836832e02aaed87b9` |
| Validation split | `9d9e63242229c05ede0e9442f5abd63f14da43740eac4064ec2ebba8f35e4486` |
| Model tree | `73873b3fcef9aea2b01ed766524a722c6420e28bb8f8b05e7eb50ea72034a03c` |
| Official scorer | `51785a3bc2e02a8f1ebf9db3aa18834c6a5daa5089ee5d435c99e0babf4be682` |
| Study evidence manifest | `d065eef6f46f072d4bd4d7143876d64ec461944ab0dbae5872295b5f6963688a` |
| Study evidence tree | `b0a7a701f2689abba47abfdf7535f0923085128f426d384e6d72c98fbc714246` |
| Development run | `889eca82c8db0a77873992c3d3830e4c296615c2065b49eaf68a5dd897a605db` |
| Holdout run | `50d627ef6cc234707c20503681b57bd54dde23fc3c8c1cd8964bccf000574a78` |

The model is `mlx-community/Qwen2.5-1.5B-Instruct-4bit` at revision
`8b403126fc14f14cfc99bb4cfa72ecbc129ea677`, decoded greedily with at most 24
new tokens. The study used BM25 top 10, RAG top 5, and unchanged 140-word chunks
with 40-word overlap.

### Source fingerprint drift after review

The two protected runs were generated with package implementation hash
`cf6d2a893ec4c76fcfd0bf9f9118a510d8fdb051cc662dbb21b2d76f858706c9`.
A review correction restored the `BenchmarkConfig` import in the CLI and added
an inference-free settings regression test. The current package implementation
hash is
`608d0d886e39fb114c6481e7f9c9ee20cd075b1d243bc0add8104917e1e6b2f9`.

The old run manifests and raw outputs were not rewritten. They remain valid for
the old implementation fingerprint and protected by resume rejection. Any new
study execution under the corrected source must use new run names and will have
a different fingerprint.

The notebook remains byte-for-byte at
`e4e55e5e2f7e2679e27676fe8ba948c7eba8872e7f43b00fff7de32a75880f37`.
The original baseline-run aggregate hash remains
`4d16437bd4d21305ba79eccdc4bee446ff258b53be2c0c1015e0dd80d1a1ca76`.

## Interpretation and limitations

The fixed candidate shows a consistent positive aggregate direction on the
development and holdout slices, with the clearest improvement in oracle and
closed-book EM. The result is not robust across every condition and metric:
closed-book F1 regressed on development, and holdout RAG had higher EM with
essentially unchanged F1. Individual answers still show substantial wins and
regressions in all conditions.

These results support further validation of the candidate, not adoption based
on this study alone. They are limited to one small local model, question-scoped
Wikipedia evidence, two 100-question validation slices, and no confidence
intervals. The holdout is a diagnostic check after development, not an external
test set or evidence of causality from prompt wording alone.

Machine-readable details are in
[`prompt-study-validation-200-paired.csv`](prompt-study-validation-200-paired.csv).
The protected run directories contain per-row prompts, contexts, chunk
provenance, predictions, official per-row scores, summary transitions, and run
manifests.
