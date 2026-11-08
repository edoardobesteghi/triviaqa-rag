# Colab smoke audit

- Status: **passed**
- Run fingerprint: `65b8671278344ad64e28b8d41296467584a338f7b23fa9a004b509762d92eea0`
- Bundle: `c0e58388878d3e846d23d554c25ddefadd33a8d54a9cb9171259e49c34b918e9`
- Model: `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`
- Attempted boundaries: **2**
- Successful updates: **2**
- Skipped updates: **0**
- Base EM/F1: **60.00 / 70.00**
- Adapted EM/F1: **60.00 / 70.00**
- Changed predictions: **1 / 5**

Five-question software integration test only; not accuracy evidence.

The compact export contains no adapter, optimizer, scheduler, RNG, scaler,
training-arguments, or bundle binary. Their recorded hashes are runtime
attestations and were not independently rehashed here. This audit does not
establish independent scaler equality or a deleted-VM/Drive reconnection.
