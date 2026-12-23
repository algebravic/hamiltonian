# A faster transition kernel for the sort–merge DP

Status: phase 1 is implemented (2026-12-05; results in §6). Phases 2–5 are designed, not implemented. The microbenchmarks below were run on the VM (aarch64), with prototype code in `$HOME/mb`, which is not in the repo.

## 1. The problem, measured

The E+ runs on the M3 show that, on one core, our DP spends most of its time computing new states, not moving memory. Per-step `[inst]` totals, 1 thread (`eplus_runs/ours*_t1.txt`):

| n | prune | DP | compute | flush | merge | compute per candidate | compute per input state |
|---|---|---|---|---|---|---|---|
| 60 | none | 225 s | 179 s | 32 s | 12 s | 277 ns | 677 ns |
| 60 | drop | 206 s | 181 s | 18 s | 5 s | 323 ns | 938 ns |
| 61 | none | 504 s | 416 s | 50 s | 36 s | 268 ns | 643 ns |
| 61 | drop | 492 s | 432 s | 36 s | 21 s | 338 ns | 994 ns |
| 62 | none | 2064 s | 1335 s | 135 s | 585 s | 276 ns | 738 ns |
| 62 | drop | 1836 s | 1505 s | 114 s | 211 s | 358 ns | 1136 ns |

A *candidate* is an output before the prune test: written plus dropped. Compute is 65–90% of DP time. On the M3 Pro at n = 75 (step 44, 6 workers) it is about 420 ns per candidate and about 65% of the step. Flush (radix sort of runs) costs 30–50 ns per written output, and merge 10–120 ns. So the sort–merge part is already cheap; the per-candidate arithmetic is the bottleneck.

### Where the time goes

For each input state, `sm_worker_runs` enumerates the edge subsets of size ≤ 2 (1 + b + b(b−1)/2 masks, where b is the number of back-edges). For each mask:
1. `apply_edge` for each chosen edge. Each successful call ends with `canon()`.
2. `apply_elim_seq` for each eliminated slot. Each call does `eliminate_slot`, then `canon()`, a partner scan, and `dangling_ends()`.
3. `sm_prune_classify()`, when pruning is on.
4. Pack and append to the buffer.

A surviving output therefore costs about 3–5 calls to `canon` and 1–2 to `dangling_ends`, plus the classification.

Microbenchmarks (VM, fs = 10, 2·10⁶ keys):

| routine | ns per call |
|---|---|
| `canon` (current) | 48–59 |
| `dangling_ends` (current) | 39–56 |
| `label_max` + `label_count` | 9 |
| whole worker inner loop, prune off (synthetic keys, fs = 10, b = 3, 2 eliminations) | 137 per attempt, 558 per output |

The current `canon` and `dangling_ends` loop over the slots with branches that depend on the data. The CPU predicts those branches badly on varied keys.

A naive branch-free `canon`, which keeps the label map in a u64, was **slower** (73–87 ns): its loop-carried dependency through the map costs more than the mispredictions saved. So the fix must reduce the work per call, and the number of calls, not just remove branches.

## 2. Proposed changes

All of them keep the outputs bit-identical: the same canonical keys, counts and step checksums. Everything below is for the key16 build; key17 is covered in §2.7.

### 2.1 Bit-parallel primitives on a u64 key (16 nibbles)

With `ONES = 0x1111…1`, `L7 = 0x7777…7` and `H8 = 0x8888…8`:
- **Zero nibbles.** `zmask(x) = ~(((x & L7) + L7) | x | L7) & H8` sets the high bit of every zero nibble, exactly. It is carry-free, because `(x & L7) + L7` cannot carry across nibbles.
- **Slots equal to t.** `zmask(k ^ t·ONES)`.
- **Label slots** (encoded value ≥ 3, i.e. decoded value ≥ 1). `labmask(k) = (((k & L7) + 0x5555…5) | k) & H8`. A nibble is ≥ 3 iff its low three bits plus 5 reach 8, or its bit 3 is set.
- **Whole-nibble mask** from high bits: `spread(h) = (h >> 3) · 0xF`.
- **Slot mask for fs slots:** `sm(fs)`.

From these:
- `label_count(t) = popcount(zmask(k ^ t·ONES) & sm)`.
- `label_rename(a → b)`: with `M = spread(zmask(k ^ a·ONES) & sm)`, the result is `(k & ~M) | (b·ONES & M)`.
- **`dangling_ends`.** Every label occurs at most twice, so the number of labels occurring once is 2D − L. Here L = `popcount(labmask & sm)` counts label slots, and D counts distinct labels, from a bitmask of the label values present. Prototype: 15–16 ns against 39 ns, and it agrees with the current function on 2·10⁶ valid keys. The identity needs the "at most twice" invariant, which canonical keys satisfy by construction.
- **`canon`.** Repeatedly take the lowest remaining label slot (ctz of the label mask), give every slot holding that label (`zmask`, at most 2 slots) the next canonical value, and remove them from the mask. There is one iteration per distinct label (≤ 9 for fs ≤ 16), with no inner loop over slots. Prototype: 26–28 ns against 48–53 ns, identical results on 2·10⁶ keys.

### 2.2 Canonicalise once per output, not after every operation

Intermediate keys need not be canonical. Only the stored key must be. Equivalence lemma:

> Call two keys equivalent (k ~ k′) if they differ only by a bijective renaming of label values. Then each of `apply_edge`, `eliminate_slot`, the partner test and the closure tests either rejects both of two equivalent keys, or maps them to equivalent keys. This holds provided a new chain label is chosen as a value unused in the key, rather than max + 1. Hence `canon(f_r ∘ … ∘ f_1(k)) = canon(f_r ∘ … ∘ f_1(canon k))`.

Proof sketch: every operation reads labels only through equality tests between slots (same chain or not), label counts, and the 0/−1/label distinction. All of these are invariant under renaming.

New label: take the lowest label value not present in the key, from the bitmask of label values present. A canonical input has at most 9 labels (fs ≤ 16, at most two dangling ends, every other label on two slots), and a step adds at most one new chain, because only v enters. So a free value among the 13 always exists. If none is found, the code aborts, as `canon` does today.

Saving: from 3–5 calls to `canon` per output down to 1, at about half the cost each.

### 2.3 Check dangling ends once per output

Lemma: within one step, the number of dangling ends (labels occurring once) never decreases.
- An edge creating a new chain adds a pair: no change.
- An edge extending a chain moves a label from w to v: no change.
- Merging chains a and b, with counts c_a, c_b ∈ {1, 2}, gives one label with count c_a + c_b − 2. For (2,2) the number of single labels is 0 before and after. For (1,2) it is 1 before and after. (1,1) is the closure case, which is handled separately and is valid only at the last step.
- An elimination of a labelled slot whose partner stays adds one. Eliminations of −1 slots change nothing, and eliminations of 0 slots reject the state.

So "more than 2 at some point in the step" is equivalent to "more than 2 at the end". One check per output, at the end, gives the same set of outputs. The intermediate checks only stopped some doomed candidates early.

### 2.4 Share work between edge subsets

Masks of size 2 apply their lower edge first. So compute `k_a = apply_edge(base, a)` once for each a and reuse it for every pair {a, b} with b > a. If k_a is invalid, all those pairs are skipped. This removes one `apply_edge` per pair and every pair attempt that would fail at its first edge.

### 2.5 Reject a whole input state early

A slot eliminated at this step whose value is 0 rejects the candidate, since a bare vertex would leave with degree 0. Edges change only the slots of v and of the back-neighbours w_j. So if an eliminated slot outside {v, w_j} is 0 in the input key, every candidate from that state is invalid. A single test per input state, `zmask(base) & elim_mask_outside`, skips the state. Similarly, an eliminated slot outside {v, w_j} that holds −1 is unaffected by the edges, and its elimination can be applied once per input state instead of once per candidate.

### 2.6 The prune test

`sm_prune_classify` costs about 60–80 ns per candidate (drop vs none above, per candidate). Planned changes:
- **(a)** Compute the label bitmasks with §2.1 instead of a `memset` and a slot loop.
- **(b)** Measure, before deciding, two ways to classify fewer keys:
  - classify after deduplication instead of in the workers. The final deduplication is 1.4–2.7×, but dropped keys would then occupy runs and buffers, about 12–21% more contributions;
  - a small per-thread cache of results keyed by the key.

(a) is part of this change; (b) only if the measurements justify it.

### 2.7 key17

In the key17 build `wkey_t` is u128 (17 slots, labels ≤ 9). §2.2–2.5 are independent of the representation. For §2.1, the same identities apply to two u64 words: slots 0–15 in the low word, slot 16 in the high nibble word. Plan: implement the primitives behind a small inline API (`k_zmask`, `k_labmask`, `k_used_labels`, …) with key16 and key17 versions. key17 stays on the current code until its version passes the same tests.

### 2.8 What does not change

Key formats, the pack/unpack functions, radix sort, runs and spill, the merge, CRT, the EH backend (which keeps the current functions as its reference), and the meaning of every `[inst]` line.

## 3. Verification

1. **Reference kept.** The current functions stay, renamed `*_ref`. A CLI flag `ham_count --sm-kernel fast|ref` (default `fast` once validated) selects the kernel through `sm_configure`. There is no environment variable.
2. **Exhaustive primitive tests (C, run from pytest).** For every key with fs ≤ 8 satisfying the invariants (labels at most twice, ≤ 2 dangling ends), check that fast and ref agree on `canon`, `dangling_ends`, `label_count` and `label_rename`. Also check that random compositions of edge and elimination operations followed by one `canon` equal the reference with `canon` after each operation. This is the executable check of the §2.2 lemma.
3. **Per step, the same table.** With the existing per-step checksum (`HAM_SM_CKSUM`, the test hook that `test_sm_merge.py` already uses), run n = 30–56 with both kernels and compare every step's checksum. Do it with prune none and drop, in both builds.
4. **End to end.** The existing tests (`test_dp_correctness` including `test_width_16_random_graphs`, `test_sm_merge`, `test_worker_cap`, `test_sm_crt`, `test_key17`), plus b071983 and b071984 for n ≤ 60.
5. **Speed.** Re-measure on the M3 with the `eplus_compare` setup: compute ns per candidate for n = 56–61. Also add a standalone microbenchmark `src/C/bench_transition.c`, with fixed seeds, the prototype numbers above, and the new kernel.

## 4. Expected effect (an estimate, not a measurement)

From the microbenchmarks:
- `canon`: about 4 calls at ~50 ns become 1 call at ~27 ns;
- `dangling_ends`: 1–2 calls at ~45 ns become 1 at ~15 ns;
- plus the savings from §2.4–2.5.

That suggests compute per candidate falls from about 270 ns to about 80–120 ns with prune off. With the prune test this would make the step 1.8–2.5× faster on one core, where compute is 80–90% of DP time. On the M3 Pro at n = 75, where compute is about 65% of the step, it would be roughly 1.4–1.7×. The real figure depends on how much of the 270 ns lies outside the routines measured; profiling after phase 1 will tell.

## 5. Phases

1. Primitives (§2.1) with exhaustive tests; the `--sm-kernel` flag; the microbenchmark.
2. Lazy `canon` and one dangling check (§2.2–2.3) in the sort–merge worker and in `sm_sample_outputs`, which share one inline `expand` function so they cannot drift apart. Checksum comparison.
3. Sharing between subsets and early rejection (§2.4–2.5).
4. The prune test (§2.6a); decide on (b) from measurements.
5. key17 port (§2.7).

Each phase ends with the tests of §3 and a timing table.

## 6. Phase 1 results (2026-12-05)

Implemented in `ham_dp_c.c` (key16 build):
- `canon_fast`, `dangling_ends_fast`, `label_count_fast` and `label_rename_fast`;
- the old functions renamed `*_ref`, with dispatch on `sm_set_kernel()`;
- `ham_count --sm-kernel fast|ref` (default `fast`);
- the C self-test `sm_kernel_selftest`;
- the microbenchmark `src/C/bench_transition.c`.

key17 uses the reference functions.

Checks:
- **Primitives.** The self-test compares fast and ref on every key of ≤ 8 slots over {interior, bare, labels 1–5} (6.7·10⁶ keys), every key of ≤ 6 slots over all 13 labels (1.2·10⁷), and 2·10⁷ random keys of 9–16 slots with arbitrary nibbles and junk above slot fs. There are 0 disagreements. A shorter version runs in `tests/test_fast_kernel.py`.
- **DP tables.** The per-step checksums (`HAM_SM_CKSUM`) are identical between fast and ref for n = 34 and 45 without pruning, and n = 40 and 45 with pruning (`tests/test_fast_kernel.py`).
- **Existing tests.** These pass: `test_dp_correctness`, `test_key17`, `test_sm_merge`, `test_worker_cap`, `test_sm_crt`, `test_hamiltonian`, `test_build_cache`, `test_edges_bound`, `test_run_plots`, `test_eplus_compare`.

Speed. VM (aarch64, 1 thread), n = 56, `--instrument`; the counts are identical:

| prune | kernel | DP | compute | compute per candidate |
|---|---|---|---|---|
| none | ref | 15.9 s | 9.33 s | 507 ns |
| none | fast | 9.85 s | 4.50 s | 245 ns |
| drop | ref | 18.0 s | 11.6 s | 695 ns |
| drop | fast | 14.8 s | 8.89 s | 531 ns |

Without pruning, phase 1 alone halves compute. With pruning the gain is 1.3×: the prune test (§2.6) is now the largest cost, about 290 ns per candidate, so phase 4 should come before phase 3.

`bench_transition` (VM, fs = 10 / 15):
- `canon`: 78 → 30 ns at fs = 10, and 97 → 30 ns at fs = 15;
- `dangling_ends`: 73 → 48 ns and 50 → 29 ns;
- `label_count`: 6 → 2 ns;
- `label_rename`: 17–22 → 2–14 ns.

VM timings are noisy. Re-measure on the M3 / M3 Pro.


Phase 5 (key17) is done; see `key17_fast_kernel_design.md` (2026-12-22).
