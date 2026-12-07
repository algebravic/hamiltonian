# Splitting the DP to save memory: analysis of hybrid schemes

Status: analysis and design. Speculative; nothing is implemented. Data: the n = 63 profile on the M3 Pro (`new_63_prune_new.txt`), exact runs of the Python reference DP at n = 36 and 41 (`prune_study.py` semantics, with pruning), and the n = 64 run (`new_64_prune_new.txt`).

## 1. The question

Inclusion–exclusion (Karp, Bax) counts Hamiltonian paths in polynomial space but O*(2^n) time. The frontier DP runs in time about |table| × n and needs memory equal to the largest table. Can the two be combined, using something like inclusion–exclusion on small parts and a DP to reassemble them, to need less memory than the DP without paying the 2^n time?

## 2. What any reassembly must store

Cut the ordering at step c. Every Hamiltonian path restricted to the vertices introduced so far is a linear forest whose trace on the frontier F_c is a configuration σ (the DP state). The count is

  #HP = Σ_{σ, τ} f_c(σ) · M_c(σ, τ) · g_c(τ),

where f_c(σ) counts the prefix forests with trace σ, g_c(τ) counts the suffix forests with trace τ, and M_c(σ, τ) ∈ {0, 1} says whether the two join into a single path. Any algorithm that computes the two sides separately and joins them at c has to carry at least one number per needed configuration at c, unless the join matrix M_c is factored. So:

- **A scheme can only save memory in one of three ways:**
  - (a) join at cuts where few configurations occur;
  - (b) never materialise a whole cut, i.e. recompute instead;
  - (c) factor M_c, storing fewer numbers than configurations.
- **Inclusion–exclusion gets polynomial space by doing (b) completely:** it never forms a cut, and pays 2^n.
- **(c) is where the algebraic theory lives.** For the perfect-matching part of M_c, the rank over the rationals is 4^k/poly(k) (Curticapean, Lindzey, Nederlof, SODA 2018). This rank is what makes the O*(6^pw) counting algorithm of Bodlaender, Cygan, Kratsch and Nederlof (ICALP 2013) possible, and that bound is tight under SETH.
- **There is also evidence that exponential space is unavoidable for decomposition-based DP.** Pilipczuk and Wrochna (STACS 2016; TOCT 2018) relate polynomial space with FPT-like time on path decompositions to a conjecture on Longest Common Subsequence.

## 3. The shape of our tables

From the n = 63 profile (pathwidth 14):

| step | 26 | 30 | 33 | 34–46 | 47 | 50 |
|---|---|---|---|---|---|---|
| states (M) | 31 | 66 | 103 | 147–176 (peak 176 at step 41) | 37 | 71 |

The table is not a narrow spike but a **plateau of 13 steps**, all within 17% of the peak. Any scheme that holds whole tables only at cuts outside the high region needs cuts at a ≤ 33 and b ≥ 47, i.e. windows of 14 or more steps. Only 6 of the 14 frontier vertices at step 33 are still on the frontier at step 47.

## 4. Scheme A: batching the input through a window (scheme (a) of §2)

**Method.** The DP is linear. Split the table at step a into k batches. Run each batch alone through steps a+1, …, b, and add the k tables at step b. This is exact.
- Memory: T_a + T_b + the largest intermediate table of one batch.
- Work: Σ over batches of the batch tables.

**Duplication.** A state σ at step t ∈ (a, b] is produced by every batch that contains at least one of its ancestors at step a. Let m(σ) be the number of distinct ancestors. With a random (hash) split,

  E[Σ_batches |T_t^{(batch)}|] = Σ_σ k·(1 − (1 − 1/k)^{m(σ)}).

Each batch therefore holds a fraction 1 − (1 − 1/k)^{m(σ)} of the states, which is about 1 when m(σ) ≫ k.

m(σ) grows with the distance from a, because merging is heavy: the raw output shrinks by 1.6–1.7× per step at the plateau when equal keys are merged. So batching helps only over short windows.

**Measured** (exact DP with pruning, work-optimal ordering, windows centred on the peak, hash split of T_a). "Duplication" is the maximum over steps of Σ batch tables / full table; "per-batch peak" is the largest batch table as a fraction of the full peak.

| n | window length | k = 2 | k = 4 | k = 8 | k = 16 |
|---|---|---|---|---|---|
| 36 | 2 | 1.19 / 0.64 | 1.30 / 0.35 | 1.36 / 0.21 | 1.39 / 0.12 |
| 36 | 8 | 1.80 / 0.84 | 3.04 / 0.74 | 4.77 / 0.65 | 6.96 / 0.50 |
| 41 | 2 | 1.30 / 0.60 | 1.56 / 0.37 | 1.73 / 0.22 | 1.85 / 0.12 |
| 41 | 4 | 1.52 / 0.66 | 2.14 / 0.44 | 2.73 / 0.27 | 3.23 / 0.16 |
| 41 | 6 | 1.66 / 0.76 | 2.56 / 0.53 | 3.60 / 0.35 | 4.66 / 0.24 |
| 41 | 8 | 1.77 / 0.76 | 2.89 / 0.54 | 4.43 / 0.37 | 6.13 / 0.24 |

(each cell: duplication / per-batch peak)

At window length 8, halving the peak (k = 4) costs about 3× the work, and cutting it to a quarter (k = 16) costs about 6×. The windows that n = 63 would need are at least 14 steps long. At n = 41 the duplication still grows with length at 8 steps, so for 14+ steps at n = 63 I expect it to be worse still. That is an extrapolation and has not been measured.

**Batching by invariants.** A split with no duplication exists whenever some vertex u is on the frontier from a to b and gains no neighbour in (a, b]. Its degree status (0, chain end or interior) cannot change in the window: only edges at u change it, and u is not eliminated while it has neighbours still to come. States with different status vectors on such vertices therefore never merge, and splitting by that vector duplicates nothing.

For n = 63 there are **no such vertices** in any window covering the plateau (a ∈ {26, 30, 33}, b ∈ {47, 48, 50}). They exist only in short windows (9 vertices for 39→41, 3 for 33→41), which do not help.

**Verdict.** For G_n under kpw orderings, input batching across the plateau trades memory for time badly. Halving the memory costs roughly 3× or more in work. Spilling the runs to SSD, which the code already does, is far cheaper.

## 5. Scheme B: meet in the middle (scheme (c) of §2)

Run the DP forward to step c and backward, on the reversed ordering, to the same cut, then join with M_c. The memory is max(forward peak up to c, backward peak down to c) plus the cost of the join.

- **The plateau defeats it.** Any c inside the plateau already has a near-peak forward table on its own.
- **The join is a sparse bilinear form with a non-trivial compatibility test.** It costs at least one product per compatible pair of configurations, unless M_c is factored through a basis of size near its rank. At k ≈ 14 degree-1 slots, that rank (~4^k/poly(k)) is of the same order as our tables. A change of basis would also make the vectors dense.

**Verdict:** not promising for G_n.

## 6. Scheme C: inclusion–exclusion inside blocks (scheme (b) of §2)

For a block of consecutive vertices between two cuts, the transfer counts T(σ_L, σ_R) could each be computed by inclusion–exclusion over the block's vertices: polynomial space, 2^{|block|} time per entry.

- Feeding the DP requires many entries per input state, and the number of output configurations is again of table size.
- The DP itself computes the whole block in time proportional to the table sizes.

**Verdict:** inclusion–exclusion beats the DP only on blocks so wide that the DP cannot run at all, and there it costs 2^{|block|} per entry. I see no regime for G_n where this wins.

## 7. What does work: out-of-core sort-merge (scheme A with window length 1)

With a window of length 1, scheme A merges at every step, so the duplication is exactly 1. If the tables at the cuts live on SSD rather than in RAM, memory is no longer tied to the table size at all:

- **Input:** read the input table from SSD in chunks. Each chunk is a batch of a 1-step window.
- **Generation:** generate and flush runs as now. Runs that do not fit in RAM already spill.
- **Merge:** merge the runs directly into an output table written to SSD.
- **RAM** holds one input chunk, the worker buffers, the resident runs and the merge windows, all independent of the table size.

**The cost is I/O, not duplication.** At the n = 64 peak, one step has about 3.6 GB of input, 10 GB of runs (written and read back) and 3.6 GB of output: roughly 27 GB of SSD traffic. At the 3–6 GB/s of a recent Mac SSD that is about 5–9 s, against about 20 s of generation per peak step.

This estimate assumes the I/O overlaps poorly with computation; overlapping it would hide part of the cost. It has not been measured.

**Code changes:**
- Allow the input table to be stream-read in chunks: workers take chunks, not RAM slices.
- Allow the merge output to go to a file. The in-sweep spill and the file streams of the A1 merge already exist.
- Keep the checkpoint-friendly property: the table at each step is a file.

The decision rule would be the one the worker-cap rule already uses: go out of core only when the predicted step does not fit in RAM.

**Distribution across machines** fits the same structure, but differently from the batching I first suggested. Partition every table by hash range. Each machine generates the outputs of its input range and sends each output to the machine that owns its hash range; every machine then merges what it receives. The traffic per step is about the raw output (about 10 GB at the n = 64 peak). That is about 80 s per step on 1 Gb Ethernet and about 8 s on 10 GbE. So it pays only on a fast network. Batching avoids communication but, by §4, multiplies the work.

## 8. Context: n = 64 already fits on the 18 GB laptop

The n = 64 run (866.9 s, correct count 329054896751390) did not spill. Before the run I had predicted a spill of a few GB; that prediction was wrong.
- The automatic buffer size shrank the buffers to 2–8 M entries on the peak steps.
- The resident runs reached 9.95 GB against a spill limit of 10.17 GB.
- The peak RSS was 9.75 GB.

So the per-step buffer rule already postpones the memory wall by at least one n. Out-of-core streaming (§7) is the measure for when it is finally reached, perhaps n = 65–66 on this machine. That depends on how the plateau grows.

## 9. Experiments that would settle the open points

1. **Duplication over long windows.** Measure the duplication of scheme A with a window covering the whole plateau, at n = 50–56. This needs a C entry point that runs steps a..b from a given table. If it stays above about 3 at k = 4, as §4 predicts, scheme A is closed.
2. **Out-of-core I/O cost.** Prototype input streaming and file output at n = 61 with an artificially small budget (`HAM_SM_MERGE_BUDGET`), and compare against the in-RAM run: the time per peak step and the SSD traffic.
3. **Plateau growth.** Fit how the plateau grows with n, from the n = 58–64 logs, to predict when out-of-core becomes necessary on each machine.

## 10. Summary

- Joining parts across a cut needs either a whole cut's worth of numbers or a factorisation of the join matrix. Inclusion–exclusion avoids cuts entirely, but only by paying 2^n.
- For G_n, the high region of the table is a long plateau, not a spike. Batching across it costs about 3× or more in work for 2× less memory (measured on short windows; worse expected on long ones). No duplication-free split exists for windows covering the plateau at n = 63. Meet-in-the-middle and inclusion–exclusion inside blocks do not help either.
- The sound way to go beyond RAM is out-of-core sort-merge with a merge at every step. Its cost is SSD traffic, roughly 5–9 s per peak step at n = 64 by estimate, not duplicated work.
