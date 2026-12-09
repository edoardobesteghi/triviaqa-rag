# Fixed top-2 RAG versus Kev: three development tests

The follow-up isolates whether Kev adds value beyond simply using two passages.
It uses the exact same 30 questions, frozen passage pool, local Qwen2.5 generator,
greedy decoding and prompt as the [initial experiment](README.md). It does not
train either model or access the 318-question test.

## Predeclared protocol

| Test | Kev option order | Question traversal | Execution order |
|---|---|---|---|
| 1 | answer → retrieve more → abstain | Original | Fixed, Kev |
| 2 | retrieve more → abstain → answer | Reversed | Kev, fixed |
| 3 | abstain → answer → retrieve more | Original | Fixed, Kev |

The three orders rotate every action through every position. The instructions
and option descriptions are identical; there is no prompt improvement or
threshold search between tests. All three tests were declared before inference
and all are reported. Traversal and execution orders vary to expose instability
and reduce dependence on a single execution sequence. This is not an isolated
causal estimate of option-order bias or a repeated throughput benchmark.

Fixed RAG always uses the first two chunks. Kev starts with those exact same
chunks and retains its original budget: it may ask once for up to three more
chunks, then answer or abstain. Changing its maximum budget to two would also
remove an action and change its observation, so that would not reproduce the
original controller. Actual expansions and used context are recorded per row.
Whenever Kev answers without expansion, the rendered generator prompt must be
byte-identical to fixed top-2 for that question.

Each test independently generates 30 fixed-RAG and 30 Kev outputs. There is no
cross-arm answer cache: a completed experiment has 180 prediction rows. Those
are repeated measurements on **30 unique development questions**, not 180
independent examples. Greedy decoding is deterministic by design; these are
not three training seeds.

## Results

All three tests completed on 11 November 2026: 180 new prediction rows,
zero errors, official EM/F1 recomputed by the offline auditor.

| Test | Fixed top-2 EM / F1 (%) | Kev EM / F1 (%) | Kev abstentions | Kev expansions | Fixed / Kev seconds per question |
|---|---:|---:|---:|---:|---:|
| 1: original order | 36.67 / 46.67 | 36.67 / 46.67 | 3 | 0 | 0.337 / 0.490 |
| 2: retrieve first | 36.67 / 46.67 | 36.67 / 46.67 | 4 | 0 | 0.333 / 0.469 |
| 3: abstain first | 36.67 / 46.67 | 36.67 / 46.67 | 4 | 0 | 0.337 / 0.476 |

Both methods got exactly the same 11 questions correct in every test. Each
paired comparison has 11 both-correct and 19 both-incorrect questions, with no
question correct for only one method. The three fixed top-2 runs produced
identical predictions for every question. Test 1 exactly reproduced the earlier
Kev action sequences and predictions on all 30 questions.

For all 27/26/26 questions Kev answered, its rendered generator prompt was
byte-identical to fixed top-2. It never requested more evidence. Thus the loss
relative to the earlier top-5 result (50.00 EM / 59.44 F1) coincides with using
less context: the simple fixed top-2 baseline already produces Kev's full-set
EM/F1. This controller provides no additional answer-quality gain in this sample.

### Abstention and stability

Kev abstained only on questions where fixed top-2 gave an incorrect answer.
It suppressed 3/4/4 incorrect outputs while retaining all 11 exact matches.
Coverage was 90.00% / 86.67% / 86.67%; exact-match accuracy **among answered
questions only** was 40.74% / 42.31% / 42.31%, compared with 36.67% at 100%
coverage for fixed top-2. These conditional figures use different denominators
and do not improve the full-set EM/F1 shown above. They suggest a possible role
as an abstention filter, requiring separate validation.

Only `tc_53` changed across the three controller tests: “Which port lies between
Puget Sound and Lake Washington?” Fixed top-2 and original-order Kev returned
“Port Townsend” (dataset answer: “Seattle”); the two rotated orders abstained.
No new retrieval was triggered. The setup therefore exhibits limited option-order
sensitivity without recovering any missing correct answers. Traversal also varies,
so this is an observed association, not a causal attribution to option order alone.

Mean wall time across the three tests was 0.336 seconds per question for fixed
top-2 and 0.478 seconds for Kev. Kev processed an additional 677.5 controller
input tokens per question. Generator input averaged 550.37 tokens for fixed,
495.87/477.60/477.60 for Kev because it skipped generation on abstentions.
The two tokenizers/backbones differ: these counts must not be summed into a
claim of lower overall compute. Measured timing excludes startup, shared pool
preparation and per-row persistence. It is descriptive for this Mac/session.

**Decision:** retain all three results. The current zero-shot Kev-0.8B setup
does not justify an answer-accuracy or latency advantage over fixed top-2.
It is not yet functioning as an adaptive retrieval controller on these questions.
Further work, if requested, should first define training-only evidence-sufficiency
labels and an explicit quality/coverage/cost objective, rather than select whichever
permutation looks best on these 30 exposed questions. None of these observations
establish performance on a new held-out sample or justify training longer by itself.

The published summary and recorded audit are in
[`results/kev-top2-three-tests-2026-11-11/`](../../../results/kev-top2-three-tests-2026-11-11/README.md).

## Reproduce, resume and audit

After the [initial controller run](README.md#run-or-resume) has created
`output/kev-reproduction/original`, run the top-2 study from the repository root.

```bash
.venv/bin/python scripts/run_kev_top2_tests.py
```

The runner uses the already installed, pinned Kev environment and model cache in
offline mode. It starts its own loopback server on port 8010, verifies the original
model/backend/generator identities, and stops that server in `finally`. No hosted
inference or downloads are required after the original setup. An occupied port
causes an explicit failure rather than using an unknown server.

The same command resumes an interrupted run, retains completed
test/question/arm rows and retries errors. Configuration and source fingerprints
must match; a process lock prevents duplicate generation for the same run.
Each completed row and the server log are saved under `output/kev-reproduction/top2`.
For a historical archive, pass `--original-dir` and `--run-dir` pointing to its
complete original and top-2 run directories. These options also apply to the audit.

Audit the completed results without loading models or using a GPU:

```bash
.venv/bin/python scripts/run_kev_top2_tests.py --audit-only
```

The auditor recomputes official EM/F1 on all 30 questions in every test, including
abstentions. It checks the 180 unique row keys, source/protocol/evidence hashes,
applied option order, budgets, inference-state fields, matching two-passage
generator prompts, fixed-answer stability across tests and replication of the
original Kev decisions. This verifies saved artifacts. It does not rerun inference. The public result
directory includes the summary and audit report. To generate and audit complete
new traces, follow the [fresh reproduction commands](README.md#run-or-resume).

Implementation: `triviaqa_rag/decision_ablation.py`; original inference modules
and result artifacts are preserved so the first experiment remains reproducible.
