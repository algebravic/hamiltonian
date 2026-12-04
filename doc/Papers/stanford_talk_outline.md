# Stanford CS talk: outline (draft for review before writing the Beamer file)

Working title: **Counting Hamiltonian paths on a frontier: from Algorithm E+ to cache-friendly sort–merge**

Length: 50 minutes plus questions. The audience may include Knuth, so the talk uses the language of pre-fascicle 8a (configs, classes, frontier), takes Algorithm E+ as the baseline, and is explicit about what is proved and what is measured.

## How it differs from the two earlier talks

| | Talk I (counting) | Talk II (engineering) | Stanford talk |
|---|---|---|---|
| Baseline | Held–Karp, ZDDs | earlier versions of our own code | **Knuth's E+ (`dynahamp`)**, measured on the same graphs and orderings |
| Orderings | MaxSAT → Kobayashi DAG, one slide | none | **a central section**: duality with E+, why the natural order fails, the Kobayashi DAG, a secondary cost over the optimal orderings |
| Engineering | one slide | the whole talk, as a history of fixes | **organised by the memory hierarchy**: why lookups that chase pointers lose, and how sort–merge turns them into streams |
| New material | | | E+ comparison, the duality of the two frontiers, load balance and the hash (shard simulation), the Lean proof of the DP's soundness |

## Structure

| Part | Slides | Min | Main message |
|---|---|---|---|
| 0. Opening | 1–2 | 2 | G_n, the counts to n = 77, and the three ingredients: a good order, a pruned state space, a memory-friendly table. |
| I. The problem in E+'s terms | 3–6 | 7 | Configs, classes and frontier exactly as in 8a; E+ adds the vertex ∞ for paths. **Our DP is E+ run backwards:** under the reverse ordering, the two frontiers are the same sets (a one-line proof). Table of design differences: direction, keys, trie vs sorted array, bignums vs residues mod 2⁶⁴ with CRT, pruning, threads, prefix series. |
| II. Pruning | 7–8 | 4 | Zhao Hui Du (杜朝晖)'s dead-state tests (C) and (D). They are not in E+. Proved sound, and formalised in Lean. At n = 61 there are 4.3× fewer states and the run is 4.2× faster. |
| III. Orderings | 9–14 | 11 | The cost is exponential in the frontier, so the order is everything. Natural order: the E+ frontier grows linearly (n = 40: 28; n = 60: 46). Its prefix series is free but stops near n ≈ 30. Vertex separation = pathwidth. Kobayashi's DP finds pw exactly in seconds, and its search graph contains a DAG of optimal orderings (≥ 10²⁶ for n = 75). A Pareto-label DP minimises a secondary cost (DP edges) exactly over that DAG: 0.8 s for pw and 22 s for the optimum at n = 75. **Caveat to say aloud:** the DAG is a strict subfamily of all optimal orderings; at small n it costs 0.3–1.7%. The choice within it still changes state counts 1.4–3×. |
| IV. Engineering for the cache | 15–24 | 18 | **The key part.** A step is a map (old class → ≤ 2^b new keys) followed by a reduce (add counts with equal keys). E+ does the reduce with a trie lookup per contribution: about q dependent loads, each a likely cache miss once the trie exceeds the LLC. Sort–merge does it with sequential passes: generate into per-thread buffers sized to L2, radix sort with write-combining buffers sized to L1, k-way merge with block buffers sized to L1, with the constants derived from the measured cache geometry. The hash order spreads radix buckets and balances workers (new measurements: raw-key order would give 1.1–1.7× imbalance against 1.05 for hash order; actual worker efficiency 98–99.7% on the M3 Pro, about 81% at 64 threads on Linux, where the loss is in the machine and not the data). Memory: the A1 global merge under a budget, spilling runs to SSD, and the macOS `malloc` trap. **Headline figure:** ns per contribution for E+, ours with 1 thread, and ours with all threads, from the E+ experiment. |
| V. Correctness at scale | 25–26 | 4 | Residues mod 2⁶⁴ with CRT replays. Two optimal orderings agree for n = 75–77. The withdrawn first n = 75 value (key-slot overlap) shows why. The Lean development: the abstract DP and the pruning are proved to count exactly the Hamiltonian paths (and cycles). |
| VI. Results and open problems | 27–29 | 4 | The table to n = 77 with the Hamiltonian cycle (HC) column, cycles new for 68–75. Growth rate and lower bounds. Open: secondary costs beyond the DAG, and treewidth DPs whose join step pays. |

Total about 50 minutes. If time is short, shorten Part V and the memory-budget slides of Part IV.

## Slides that can be reused

- Talk I: G_n, table structure, pruning, vertex separation, Kobayashi DAG, new values. Recast in E+ notation.
- Talk II: radix-sort buffer, hardware-adaptive constants, generate → sort → merge, parallel merge by hash range, macOS `malloc` trap, storage hierarchy lessons.
- New: E+/ours duality, the frontier table, ns/contribution, the load-balance figure (`run_plots` balance panel with shard simulation), the Lean slide.

## Data still needed

1. **E+ runs on the M3 Pro**, n = 40… as far as E+ goes in reasonable time, with `eplus_compare`:
   - E+ with the reverse-kpw order;
   - ours with `--prune none` and 1 thread, `drop` and 1 thread, and `drop` with all threads.
2. **E+ natural order** for n ≤ 30, to show the prefix series and its limit.
3. **A rerun of a large n on Linux with the current code** (n = 61 is enough), so that the balance slide shows the actual per-worker outputs and the shard simulation at 64 threads.
4. Optionally, a **cache-miss count** (Linux `perf stat -e cache-misses`) for E+ vs ours at one n. It would make the cache argument a measurement rather than an inference.
