# H13 resident FP8 and composed scale indices

These changes assume the single-request H12 runner, static layout, pinned
Humming banks, one model per worker, TP2 and the checked Seppia table ABI.
The optional compiled planner specializes the 6,912-slot geometry. Neither
the CUDA audit nor the C++ planner is needed by the basic timed path.

## Integration

Build the optional companions with `./build.sh` (audit, sm_75) and
`./build_plan.sh` (host planner). Place `resident13.py`, `libresident13.so`
and, if selected, `plan13.py` and `libplan13.so` in the engine's Python path.
Do not name the library resident13.so, because that shadows the Python file.

In each worker install the optional CPU accelerator using

```python
import resident13, plan13
plan13.install(resident13)
```

Replace the sequential restore / borrow.enter / hot.enter in k7_routes.begin
with `reused = resident13.begin(pool, borrow, mode, verify, mark)`. Replace
hot.end with `resident13.end(pool)` and pool.seed with `resident13.seed(pool)`.
Keep HC handling, the normal borrow.end_chunk, and finish/cancellation cleanup.
If a control request entirely bypasses this module, call
`resident13.invalidate(pool)` before that request to discard stale eligibility.

Mode 0 executes the original restore and seed. Mode 1 retains live weight rows.
Modes 2 and higher also gather scale rows directly from the prefill layout.
The first request is cold. Every request clears the eligibility flag before
modifying weights. Another request can reuse rows only after a successful seed.
Metadata is read from the previous request's final state, before reset.
An invalid inverse map, a missing slot or a wrong FP8 expert falls back to a
full restore. A failed CUDA operation aborts the request.

## Movement and accuracy

Each rank holds 6,912 rows at 1.5 MiB each. To recover the 7,168-row prefill
layout, first save 248 layer-zero rows to their final positions in the borrowed
LM head. Reorder the remaining resident rows without an extra bank by following
disjoint chains and cycles. Fill only 256 holes from host RAM (384 MiB per
rank versus 10,752 MiB); the normal prefill scale upload remains 240 MiB.
The decode handoff in mode 2 avoids one further 240 MiB host upload per rank.
The index selects all 256 scale rows per layer, reproducing the canonical
inactive rows and the exact seed offsets used by Humming.

Enable `verify=True` separately from timing. It reads all valid previous LRU
weights and scales, every packed prefill and decode weight, every active and
inactive scale row, and checks both directions of the post-seed lookup. Device
audit compares raw 16-byte groups with immutable pinned source banks. It must
synchronize and causes several GiB of extra host reads. The ordinary path
still synchronizes once to read an 80 KiB LRU snapshot before prefill.

## CPU checks

Use a Python environment containing torch and numpy. Point ENGINE to a
reference H12 engine with state/layout{0,1}.json, state/prelayout{0,1}.json,
warm.py and a valid runtime path. The mock runner uses CPU integer labels
for each row and simulates cancellation, invalidation and corruptions.

```sh
python test_resident13_cpu.py "$ENGINE"
python test_plan13_cpu.py "$ENGINE"
python -c 'import plan13, resident13, runpy; plan13.install(resident13); runpy.run_path("test_resident13_cpu.py")' "$ENGINE"
```

The Python and C++ chain plans are compared exactly over both real seed
layouts and 256 synthetic LRU permutations. CPU results cover bookkeeping
and movement logic only. A complete validation also requires the GPU bitwise
audits and an identical-request comparison on the serving GPUs.
