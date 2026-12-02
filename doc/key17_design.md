# A 17-slot state key (pathwidth 16, hence n = 77) — design

Status (2026-12-02): **implemented** (§9). One change from the proposal: `key17` is the same source compiled with `-DHAM_KEY17`, not a copied file (§4).
Context: n = 77 aborts with "needs 17 frontier slots". `key16` packs 16 slots × 4 bits into one `u64`.

## 1. Why 17 slots, and why only 17

* pw(G_{n+1}) ≤ pw(G_n) + 1: add the new vertex to every bag. G_n is an induced subgraph of G_{n+1}, so pw never drops. Hence pw(G_77) ∈ {15, 16}. The abort means 16 for every optimal ordering the solver found. The `kpw:` line of the log should say `pw=16`.
* Within a step the frontier holds pw + 1 vertices: the frontier plus the vertex being introduced (frontier16_findings.md §3). So pw = 16 needs 17 slots. This is the same off-by-one that broke the April n = 75 value.
* The next width (pw = 17, 18 slots) will come at some larger n. §6 covers it.

## 2. The slot alphabet is small

A slot holds one of: empty (beyond fs), interior (−1), degree 0, or a segment label. Encoded today as 0, 1, 2, 3 + (label − 1) in 4 bits, so labels 1..13 are representable.

**Claim.** After `canon`, a *completable* state with s ≤ 17 occupied slots uses at most 9 labels.

*Proof.* A label is a path segment. It occurs twice if both its ends are frontier vertices. It occurs once if its other end has left the frontier with degree 1, i.e. is an end of the Hamiltonian path ("dangling"). A completable state has at most 2 dangling ends in total. With L₂ labels occurring twice and L₁ ≤ 2 once, 2L₂ + L₁ ≤ s, so L = L₂ + L₁ ≤ (s + L₁)/2 ≤ (17 + 2)/2, i.e. L ≤ 9. `canon` numbers labels 1, 2, … in order of first occurrence, so the canonical labels are 1..9. □

**But the current code does not enforce "at most 2 dangling ends".** I checked `apply_elim_seq`. Eliminating a labelled vertex whose partner is still in the frontier just calls `canon`; nothing counts the single-occurrence labels. States with 3 or more dangling ends are dead, but they are removed only by the completability prune, test (D) in `sm_prune_classify`. That runs only in prune mode 2 and only when `sm_prune.active`. With pruning off, `key16` can hold such states. It is still correct (they never complete), and if the labels ran past 13, `canon` would abort, not miscount.

**So `key17` enforces it by construction.** In `apply_elim_seq`, when a labelled vertex leaves with its partner still present, it increments a dangling count. It returns 0 (state discarded) if the count exceeds 2, either from this elimination or from dangling labels already in the key. Counting the existing ones is one pass over ≤ 17 nibbles, done only on this branch. This discards only dead states, so the count is unchanged, and it makes the label bound hold whatever the prune mode. It is the same rule as the first half of test (D), minus the "forced degree-0" part.

So a canonical 17-slot key uses only **12 symbols** per slot: nibble values 0..11.

(Intermediate keys inside `apply_edge` may use larger labels before `canon`. That is fine, because packing (§3) is applied only to canonical keys.)

## 2a. The dangling-end check: default on, with an option

* **Where.** In `apply_elim_seq`, on the branch where a labelled vertex leaves and its partner is still in the frontier, a new dangling end has just been created. Count the labels that occur once in the result; if there are more than 2, return 0. Dangling ends are created only there. Edges only join or extend segments; a closure is handled separately.
* **Cost.** One pass over ≤ 17 nibbles, only on that branch, against ≈ 90 ns per contribution. Expected to be negligible, and it will be measured.
* **Effect on counts.** None: only dead states are discarded. With pruning on (mode 2, the default), these states are dropped anyway by test (D), slightly later. So the stored tables and per-step state counts should not change at all at active prune steps. With pruning off, or at steps where the prune is inactive, the tables get smaller.
* **Downsides.**
  1. A bug in the check would silently drop live states and give a wrong count. That is why it is tested against Held–Karp and against runs with the check off.
  2. Per-step state counts with pruning off would no longer match old logs, so cross-run comparisons must say which setting was used. The log header will print it.
  3. The prune report (mode 1) will show fewer (D) drops, because some are now caught earlier.
* **Option.** `--no-dangling-check` (CLI flag and config key, not an environment variable) turns it off in either variant. It is passed to C as a setter, `sm_set_dangling_check(int)`, like `sm_set_prune_mode`. This keeps the existing behaviour available for A/B runs.

## 3. Proposal: wide working key, packed 64-bit storage key

**Working key** (inside a step): `typedef unsigned __int128 wkey_t`, with the same 4-bit slot layout as today, up to 32 slots. All the slot helpers change from `u64` to `wkey_t`: `slot_get/set`, `label_*`, `canon`, `introduce`, `eliminate_slot`, `apply_edge`, `apply_elim_seq`, and the prune classifier. `KEY_CLOSED` becomes the all-ones `wkey_t`. The "4·(u_idx+1) == 64" special case in `eliminate_slot` goes away.

**Storage key** (tables, worker buffers, runs, spill files, snapshots, hashing, radix sort, merge): **unchanged `u64`**, so `SMEntry` stays `{u64 key; u64 val}`, 16 bytes. The storage key is a bijective code of the canonical working key:

* Group slots 0–14 into 5 triples. A triple of symbols in 0..11 has 12³ = 1728 ≤ 2¹¹ values, so it takes 11 bits instead of 12.
* Slots 15 and 16 stay 4-bit nibbles.
* Total: 5·11 + 2·4 = **63 bits**.

```
pack:   s = Σ_t  T3[(w >> 12t) & 0xFFF] << 11t   (t = 0..4)
          | ((w >> 60) & 0xFF) << 55
unpack: inverse, with the 2048-entry table T3inv
```

The tables are `T3`: 4096 × u16 (8 KB; nibble triples containing a symbol > 11 map to an invalid code) and `T3inv`: 2048 × u16 (4 KB). Both fit in L1. A pack or unpack costs 5 lookups plus shifts, a few ns, against ≈ 90 ns of work per generated contribution today.

Properties:
* The empty key packs to 0, so the initial state is still 0.
* Every packed key is < 2⁶³, so `UINT64_MAX` remains an impossible stored key, should anything still use it as a sentinel.
* Equality of packed keys is equality of states, so deduplication, hashing (`eh_hash`, `sm_bucket`), the radix sort, the merges, the spill format and the CRT snapshots need **no change at all**. This is the main argument for this design: the hot storage paths, where the earlier bugs were, are untouched.

**The only two boundaries:**
1. Reading an input state: `wkey_t k = unpack(curr[i].key)`.
2. Emitting an output: `BINSERT(pack(canon(nk, fs)))` (the five `canon(` call sites, lines ≈ 695–760 and 1157–1161), plus the closure path that adds to the total, which needs no key.

Any other place that interprets key bits must be found and converted. Candidates are the prune classifier (`sm_prune_classify`, `cmask`), debug and dump code, and any Python that decodes keys. Step 1 of the implementation is a grep for every `>> (4*`, `& 0xF` and `slot_get` outside the helpers.

**Safety checks (cheap, always on):**
* `canon` aborts if a label > 9 would be assigned. With the dangling rule of §2 this cannot happen, so if it fires the proof or the code is wrong.
* `pack` aborts on a nibble > 11 (invalid `T3` entry).
* The variant refuses in-step width > 17 up front, as `key16` does for > 16.

## 4. As a new variant, not a replacement

Add variant `key17` beside `key16` and `legacy15`, using the existing `_C_VARIANTS` table in `ham_dp_c.py`. *As implemented:* it is `ham_dp_c.c` compiled with `-DHAM_KEY17=1`, not a separate file. A copy of 4 700 lines would drift. The `#ifdef`s are confined to the key type, the pack/unpack functions, `sm_introduce`, and the EH/PEH code, which the key17 build compiles out and replaces with stubs that refuse. Without the define, the compiled key16 code is the same as before except for the dangling check (§2a). The define is part of the build flags, so the two builds have different cache keys.

* **Selection:** automatic, from `in_step_width(order)`: ≤ 16 → `key16`, 17 → `key17`, more → refuse with a clear message. `--dp-variant` overrides it. (The `HAM_DP_VARIANT` environment variable predates this; I'd retire it in favour of the flag.)
* **Why keep `key16`:** every value n ≤ 76 was computed with it, and `u128` arithmetic in the inner loop may cost something. Keeping it avoids any regression and allows an A/B timing on the same ordering.
* **Scope:** the sort–merge path only. EH and PEH refuse width 17. n = 77 will not fit on the laptop anyway.

## 5. Tests (before any n = 77 run)

1. **Pack/unpack.** Exhaustive over all 1728 valid triples, and round trips on 10⁷ random canonical 17-slot keys. Also: pack is injective on valid keys, and every invalid nibble is rejected.
2. **Held–Karp, exactly 17 slots.** Random graphs on 20–24 vertices with orderings whose in-step width is exactly 17 (dense random graphs; reject orderings with n_back > 16), against the Held–Karp count in `tests/test_dp_correctness.py`. This test found the 16-slot overlap.
3. **G_n with deliberately wide orderings.** G_36, G_38, G_40 with perturbed orderings of in-step width 17, against the known counts (§3 of frontier16_findings.md did this for 16).
4. **Agreement with `key16`.** n = 50–70 with optimal orderings under both variants: same counts, and the same per-step state counts after unpacking. Also time n = 70 under both, to measure the `u128` cost.
5. **The dangling check.** For n = 40–60: counts with the check on and off agree, and with pruning on the per-step tables are identical at every step where the prune is active. Also Held–Karp on random graphs with the check on.
6. **The label bound.** Instrument `canon` in `key17` to record the maximum label per step on G_70–G_76. By §2 it should never exceed 9; it is a direct check of the proof.

## 6. Beyond 17 slots

At 18 slots the bound gives L ≤ 10, i.e. 13 symbols. Then 13³ = 2197 > 2048, and 18 nibbles of 12+ symbols no longer fit 64 bits by this simple code. The information content would still fit: the number of states S(18) is about 9·10¹¹, about 40 bits. But a dense ranking is too slow for the inner loop.

So pw = 17 needs either:
* (a) a 128-bit storage key, with `SMEntry` = 24 bytes and changes to hashing, radix, merge, spill and snapshots; or
* (b) a cleverer 64-bit code, e.g. types in base 3 plus a compact encoding of the pairing.

That is a later decision. The working-key change made here (`wkey_t`) is needed for either, so none of it is wasted.

## 7. What to expect at n = 77

* **States.** The per-width state bound grows by S_D(16)/S_D(15) ≈ 5.3 (S: 5.7). At n = 76, with the edges ordering, the peak was 1.27 G states and the total work 45.4 G contributions. A rough guess for n = 77 is 5–8 G peak states (100–130 GB per table at 16 B) and 200–350 G contributions. That is about 1.5–2.5 h on the 64-core machine at today's shared-load rate (≈ 23 ns per contribution with 64 threads), plus the CRT replay. H(77) ≈ 10²⁰ > 2⁶⁴, so a replay is certain.
* **Memory.** This should fit in 768 GB with the existing in-sweep spill rule.
* **Confirmation.** As for n = 75 and 76, two different optimal orderings (edges and V₇).

## 8. Open questions for review

1. ~~The dangling-end rule~~ **Decided (2026-12-01):** on by default in both `key16` and `key17`, with `--no-dangling-check` to restore the present behaviour. See §2a.
2. Automatic variant selection vs. an explicit flag.
3. Whether to run test 4's timing on the laptop (pw ≤ 15 orderings) to quantify the `u128` cost, before deciding if `key17` could eventually replace `key16`.

## 9. Implementation (2026-12-02)

**C (`ham_dp_c.c`)**
* `wkey_t`: `u64` (key16) or `u128` (key17), with `MAX_FS_FAST` 16 or 17 and `MAX_LABEL` 13 or 9. All slot helpers, `canon`, `introduce`, `eliminate_slot`, `apply_edge`, `apply_elim_seq` and `sm_prune_classify` take `wkey_t`. `KEY_CLOSED = ~(wkey_t)0`. The special case in `eliminate_slot` is now `4(u_idx+1) >= key bits`.
* `canon` aborts if a label above `MAX_LABEL` would be assigned. In key17 that is 9, so every key17 run checks the §2 bound as it goes.
* `skey_pack` / `skey_unpack`: identity in key16; in key17, the 5 × 11 + 2 × 4 bit code with 4096- and 2048-entry tables (built by `skey_init` at the start of `count_ham_paths_sm`). `skey_pack` aborts on a nibble > 11 or a slot ≥ 17. Test hooks: `skey_pack_test`, `skey_unpack_test`.
* Boundaries: `sm_worker_runs` and `sm_sample_outputs` unpack the input key and pack each output; `sm_introduce` repacks (key17) or ORs the slot in (key16); the prune report unpacks. Tables, buffers, runs, spill files, merges, hashing and CRT snapshots are unchanged.
* Dangling check: `sm_set_dangling_check(int)` (default 1); `dangling_ends()` counts the labels that occur once. It is applied in `apply_elim_seq` when a labelled vertex leaves and its partner stays. It is used by both builds and by the EH path.
* key17 build: the EH table, rsort, `fused_sweep`, checkpoints and `count_ham_paths_c/_peh` are compiled out. The stubs print an error and return the overflow code. `-Wconversion` reports no `u128 → u64` truncation.

**Python**
* `ham_dp_c.py`: `_C_VARIANTS` entries now carry `-D` defines. `count_hamiltonian_paths_sm` picks key16 or key17 from `in_step_width` (`_auto_variant`) unless a variant was chosen explicitly (`set_c_variant`, `--dp-variant`, or the old `HAM_DP_VARIANT`). `set_c_variant_auto()` restores the automatic choice. EH and PEH always use key16 unless pinned. All three count functions take `dangling_check=True`.
* `ham_count.py`: `--no-dangling-check`; `--dp-variant` gains `key17` and is documented as overriding the automatic choice. The `# sort-merge:` header line (verbose/instrument) prints the variant and the dangling setting.

**Tests (all pass in the VM)**
* `tests/test_key17.py`:
  * the pack tables, exhaustively (5 positions × 1728 triples);
  * 2·10⁵ random 17-slot round trips, checked for injectivity;
  * Held–Karp on 3 random graphs (n = 18–19) whose ordering needs exactly 17 slots, for prune drop/none × dangling on/off;
  * key17 = key16 on G₄₀ and G₄₄, both counts (paths and cycles) and every per-step state count;
  * dangling check on/off on G₄₀ and G₄₆: same counts; identical per-step tables with pruning on; with pruning off, the tables are never larger and the total is strictly smaller.
* `tests/test_dp_correctness.py::test_gn_widths`: G₃₆ orderings of in-step width 17 now count correctly (paths and cycles) through the automatic choice. Pinned key16 still refuses them.

**Not yet done**
* Timing key16 vs key17 on the same pw ≤ 15 ordering at a size where it matters (n ≈ 60–70). The VM is too small for a meaningful number.
* The label bound on G₇₀–G₇₆ under key17 (test 6 of §5). Running them with `--dp-variant key17` does it, because `canon` aborts on a label > 9.
