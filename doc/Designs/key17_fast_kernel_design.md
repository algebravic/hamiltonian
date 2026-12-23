# Fast key primitives for the 17-slot build (key17)

Status: implemented 2026-12-22. The results are in §8. This is phase 5 of `fast_transition_design.md` (§2.7 there).

## 1. Why

When an ordering of width 16 needs 17 slots during a step, the DP switches to the `key17` build. Two cases matter now:
- G_77, and G_78, whose pathwidth is also 16 (kobayashi-pw, edge-count cost, 61 s in the VM);
- the 8×8 knight graph, pathwidth 16.

In that build the fast primitives were never used: `canon`, `dangling_ends`, `label_count` and `label_rename` are the original slot loops, on a 128-bit working key. The log still said `kernel=fast`, which was wrong.

Measured on the 64-core Linux machine, CPU time per candidate output summed over workers:

| run | build | CPU per candidate |
|---|---|---|
| n = 75, 76 (14 Dec) | key16, fast | 446–449 ns |
| n = 77 (22 Dec, `linux_new77.txt`) | key17, reference loops | 1104 ns |

Compute is 80% of the n = 77 DP time (2523 of 3149 s).

## 2. What is slow in key17

1. **The reference loops.** Each slot is read with `(key >> (4*i)) & 0xF`. On a 128-bit key a variable shift is several instructions (a two-word shift with a select on whether the amount is at least 64). The loops are also as branchy as in key16, which was the main cost there (`fast_transition_design.md` §1).
2. **`label_max`**, used when an edge creates a new chain, is also a slot loop.
3. **Pack and unpack** between the 128-bit working key and the 64-bit stored key: one unpack per input state, one pack per output, each five table lookups. This is small next to (1), and unchanged here.

## 3. Change

Write the bit-parallel primitives once, over the working-key type `wkey_t` (u64 in key16, u128 in key17), with width-dependent helpers:

| helper | key16 (u64) | key17 (u128) |
|---|---|---|
| `KF_ONES`, `KF_L7`, `KF_H8`, `KF_5` | 64-bit constants | the same pattern repeated over 128 bits |
| `kf_slots(fs)` | low 4·fs bits | the same in u128 (fs ≤ 17) |
| `kf_ctz(x)` | `ctzll` | `ctzll` of the low word, else 64 + that of the high word |
| `kf_popcount(x)` | `popcountll` | sum over the two words |

The identities of `fast_transition_design.md` §2.1 hold nibble by nibble, so they hold in u128 unchanged:
- `kf_zero`: `(x & L7) + L7` never carries out of a nibble;
- `kf_label`: low three bits + 5 ≤ 12;
- `kf_spread(h) = (h >> 3) · 0xF`: each nibble of `h >> 3` is 0 or 1.

Multiplication of a u128 by a small constant is a few instructions.

New: **`label_max_fast`**. Scan v = MAX_LABEL, MAX_LABEL−1, …, 1 and return the first v present among the first fs slots (`kf_zero(key ^ enc_v(v)·ONES) & slots`). At most MAX_LABEL tests (9 in key17, 13 in key16), with no assumption that the key is canonical. It replaces the loop in both builds when the fast kernel is selected.

`canon_fast` keeps its abort on label overflow, at `MAX_LABEL` (9 in key17), exactly as `canon_ref` does.

Dispatch is unchanged: `sm_set_kernel(0)` (`--sm-kernel ref`) selects the reference loops in both builds.

## 4. Not changed

- **Pack and unpack** (§2.3).
- **Slot reads and writes in `apply_edge` and `eliminate_slot`:** two or three per call, each a single variable shift. Making them bit-parallel would mean restructuring `apply_edge`, which is phase 2 of the fast-transition design ("canonicalise once per output").
- **The EH and PEH backends:** they exist only in key16.

## 5. Verification

- **Self-test** `sm_kernel_selftest`, now compiled in both builds. It compares fast and ref for `canon`, `dangling_ends`, `label_count`, `label_rename` and `label_max`:
  - exhaustive over every key of up to 7 slots, over {interior, bare, labels 1–5};
  - exhaustive over every key of up to 5 slots, over all labels of the build (9 in key17);
  - random keys of 9 up to the build's maximum slot count (16 or 17), with arbitrary valid nibbles and junk above slot fs. In key17 the nibbles stay ≤ `enc_v(9)`, so `canon_ref` never aborts.
- **`tests/test_fast_kernel.py`** runs the self-test in both builds. It also compares per-step checksums (`HAM_SM_CKSUM`), fast against ref, with `--dp-variant key17` for n = 34 and 45, with and without pruning.
- **Existing tests:** `test_key17.py` (pack round-trip, key17 against key16, width-17 random graphs against Held–Karp), `test_dp_correctness`, `test_sm_merge`.

## 6. Expected effect

An estimate, not a measurement. The goal is CPU per candidate in key17 close to key16's 446 ns. If that holds, computing at n = 77 would fall from about 2500 s to about 1000 s, and the DP from 3149 s to roughly 1600–1700 s on the same machine. The VM measurement is in §7.

## 7. Notes on n ≥ 78

- **n = 78:** pathwidth 16, so key17 suffices. The largest table can be estimated from the trend 0.9·10⁹ (n = 75), 1.3·10⁹ (76), 3.6·10⁹ (77): it is likely several billion states, i.e. 100 GB or more in its table, before the runs. With 300 GB available, expect some steps to spill.
- **Pathwidth 17** (some larger n) would need 18 slots. Packed as now (base-12 per slot), 12¹⁸ > 2⁶⁴, so canonical keys would no longer fit in the 64-bit stored key. That needs a 128-bit stored key (24 or 32 B entries) or a tighter encoding: a separate design.

## 8. Results (2026-12-22)

Implemented in `ham_dp_c.c`:
- the helpers `kf_ctz`, `kf_popcount` and `kf_slots` for both widths;
- `kf_bcast(v)`, v in every nibble: a 64-bit multiply, then repeated in key17;
- `kf_spread` as (x << 4) − x, which avoids 128-bit multiplies;
- one generic set of fast primitives, with `label_max_fast` new;
- `sm_kernel_selftest` in both builds.

**Checks**
- **Self-test:** 0 disagreements in key16 and key17, over 2.1·10⁷ keys each. That covers:
  - every key of ≤ 7 slots over labels 1–5;
  - every key of ≤ 5 slots over all labels of the build;
  - 2·10⁷ random keys of 9–16 slots (key16) or 9–17 slots (key17).
- **Per-step checksums:** fast equals ref with `--dp-variant key17` at n = 34 (no pruning) and n = 45 (pruning).
- **Existing tests pass:** `test_key17.py`, including width-17 random graphs against Held–Karp, now run with the fast kernel; `test_fast_kernel`, `test_dp_correctness`, `test_sm_merge`, `test_worker_cap`, `test_sm_crt`, `test_memory_budget`.

**Speed** (VM, aarch64, 1 thread, n = 56, no pruning, compute time per candidate):

| build | ref | fast |
|---|---|---|
| key16 | 160 ns | 59 ns |
| key17 | 198 ns | 103 ns |

The fast kernel makes key17 1.9× faster. key17 is still 1.7× slower than key16. Measured at the primitive level, the remaining cost of the 128-bit key is small: canonicalisation at 16 slots takes 32 ns against 26 ns, and pack plus unpack about 2 ns per state. So the gap is spread over all the 128-bit slot operations in `apply_edge`, the eliminations and the worker loop, with no single fix.

**Estimate for the Linux run at n = 77.** Scaling the measured 1104 ns per candidate by 103/198 gives about 575 ns. Compute would fall from 2523 s to about 1300 s, and the DP from 3149 s to roughly 1900–2000 s. This is an estimate to check on the next run.

**Possible next step,** if key17 matters (n = 78; the 8×8 knight graph): a split working key, with slots 0–15 in a u64 handled by the key16 code, and slot 16 kept separately. That would make key17 nearly as fast as key16, at the cost of special cases wherever slot 16 is touched.
