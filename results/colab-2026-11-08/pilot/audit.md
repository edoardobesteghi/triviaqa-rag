# Colab pilot audit

- Status: **passed**
- Run fingerprint: `d8da302fe29fee5db17835dc4f68195662ca06960b51f16378e249af015bf17f`
- Bundle: `c0e58388878d3e846d23d554c25ddefadd33a8d54a9cb9171259e49c34b918e9`
- Model: `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`
- Attempted boundaries: **125**
- Successful updates: **125**
- Skipped updates: **0**
- Base EM/F1: **57.00 / 66.47**
- Adapted EM/F1: **63.00 / 71.00**
- Changed predictions: **42 / 100**

One-hundred-question exposed development evaluation; not held-out confirmation.

The compact export contains no adapter, optimizer, scheduler, RNG, scaler,
training-arguments, or bundle binary. Their recorded hashes are runtime
attestations and were not independently rehashed here. This audit does not
establish independent scaler equality or a deleted-VM/Drive reconnection.
