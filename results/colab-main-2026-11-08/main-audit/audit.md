# Main 5k Kaggle continuation audit

- Status: **passed**
- Run fingerprint: `d4340ea940683dcde8a39ae7492db3882c451aa6ec7b69f72a40db1c02b676c0`
- Input ZIP: `aa968a7adabe9f60e0d26aa14a92e096eabc23a4001536bdade2351ca6d1716b`
- Model: `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`
- Training: **5000 rows / 625 attempted boundaries**
- Successful updates: **625**
- Skipped updates: **0**
- Evaluation rows: **2862**
- Questions: **318**

The compact export was replayed against the tracked input ZIP. Official
TriviaQA metrics, pairwise transitions and bootstrap intervals were
recomputed from raw predictions. The 318-question course test was
historically inspected and is reused, not untouched confirmation.

Checkpoint binaries are stored separately from the compact export. Their
manifest hashes are runtime attestations and were not independently
rehashed by this compact-export audit. This audit does not establish
independent scaler/optimizer equality or native runtime recovery.

The historical 1k adapter used natural top-five BM25 contexts while the
5k adapter used gold-selected support plus BM25 distractors. Their
comparison does not isolate training-set size.
