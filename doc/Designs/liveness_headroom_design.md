# Stronger pruning: measure the headroom first, then add cheaper and stronger tests

Status: design. Nothing is implemented yet.

Target graphs: knight graphs, square boards k×k and strips k×n. The square-sum graphs are in hand; they serve as a control.

## 1. Question

Du's tests reject frontier states that cannot be completed. Can stronger tests reject enough more to pay for themselves? And where is the gain largest: on which graphs, and at which steps?

Two points shape the design.

1. **Du's tests are relaxations, not a short lookahead.** (D) compares each vertex's remaining degree with the degree it needs. (C) asks whether the remaining graph, with the frontier chains contracted to edges, is connected, which is a global condition. Both are necessary conditions for the real question: can the frontier pattern be completed to a Hamiltonian path in the remaining graph? "Looking further ahead" should therefore mean a tighter relaxation of that completion problem.

2. **Simulating k more steps cannot win.** Deciding that all of a state's descendants die within k steps means generating those descendants, which the DP does anyway in the next k steps. The DP does it better, because descendants of different states merge there and not inside a per-state lookahead. The only saving would be the storage and sorting of dead states while they last. A useful test must therefore be cheaper per state than generating its descendants. That is possible when most of the work depends only on the step, not on the state (§4).

## 2. Measuring the headroom

For a graph G and order σ, define after step k:
- P_k: the states kept (after Du's tests);
- L_k ⊆ P_k: the **live** states, those with at least one completion;
- D_k = P_k ∖ L_k: the dead states that survived Du's tests.

For a dead state x in D_k:
- **lifetime(x)**: the number of further steps before all of its descendants have been rejected;
- **work(x)**: the number of (descendant, step) pairs it generates, i.e. the candidates and states the DP spends on it. A descendant shared with other states is counted fractionally, by its share of the incoming contributions. That makes the per-state numbers add up to the total.

The headroom is

```
H = Σ_k |P_k| / Σ_k |L_k|            (states)
H_work = total work / work on live states
```

H_work bounds the speed-up from any further pruning, ignoring what the tests themselves cost. If the dead states mostly die within one or two steps, H_work is near 1 and nothing is worth building. If they survive many steps and fan out, it is large.

### 2.1 Computing exact liveness

Run the DP forward, keeping every step's table. Then sweep backward: a state at step k is live iff one of its successors at step k + 1 is live, and at the last step the live states are those that close a path.

- **Prototype (Python, `hamiltonian/fdp`).** The interpreted engine (`interp.Engine`), with its Du prunes (`prunes.py`), gets a `record=True` option that keeps the per-step maps. A separate pass runs the transitions again and marks liveness backward. Small graphs only: knight 5×5 and 6×6, G_n for n ≤ 40. It is independent of the C kernel, and its counts check the C results.
- **C (production kernel).** A test hook writes each step's merged table to the spill directory. The table is already sorted by `eh_hash(key)`, so a successor is found by binary search on its hash.

  The backward pass then:
  - reads the tables from the last step down;
  - regenerates each state's successors with the worker's own transition code (the shared `expand` function of the fast-kernel design);
  - looks each successor up in the next step's live bitmap.

  Memory: one table and one bitmap per step on disk, about 16 bytes per state per step. That makes knight 6×6, strips k×n with k ≤ 6, and G_n for n ≤ 52 feasible on the Mac.
- **Check.** Recompute the count from live states only. It must equal the original count.

### 2.2 Report

Command: `uv run headroom (N | --graph FILE.dimacs) [--ordering ...] --out DIR`. Per step it reports:
- |P_k|, |L_k|, |D_k|;
- histograms of lifetime and of work of the dead states;
- H and H_work.

For each dead state it records the **first test in §3 that would reject it** (their yields), and the work each test would have saved.

Output: `headroom.csv`, `summary.md`, and a figure in the style of `run_plots`: states per step split into live and dead, and the work that each test would save.

Graphs:
- knight 5×5 and 6×6; strips 4×n, 5×n, 6×n up to the size that fits;
- G_n at n = 30, 40, 50 as controls.

The headroom is measured both with the order the production code would use and with a natural order (row by row for boards), because it depends on the order.

## 3. Candidate tests

All are necessary conditions for completion, so none can reject a live state. Each is first checked against exact liveness on every graph in §2.2: zero live states may be rejected. Their yields come from the headroom runs before any of them goes into the C kernel.

Notation:
- U: the unprocessed vertices;
- N: the frontier vertices that are not interior;
- H*: the graph on N ∪ U, with the edges of G inside U and between N and U, and one edge for each frontier chain, joining its two ends (Du's (C) graph).

A completion is a Hamiltonian path of H* that uses every chain edge.

### T1. Cut sets (scattering)

For a Hamiltonian path P of a graph and a vertex set X, P − X has at most |X| + 1 components. The components of H* − X are unions of components of P − X, so

```
c(H* − X) ≤ |X| + 1       for every X ⊆ N ∪ U.
```

Du's (C) is the case X = ∅. The case |X| = 1 is a cut vertex whose removal leaves three or more components.

A sharpening: a component containing no path end must be entered and left through X, so the path ends tighten the bound.

Cost: the block-cut tree of G[U] is computed once per step. The frontier vertices attached to each block and each cut vertex are stored as bit masks. Per state the test is a few mask operations over the cut vertices; chain edges can merge components, which is handled with the same small fixed point as (C). The case |X| = 2 costs quadratically per step and the same per state.

### T2. Colour balance (bipartite graphs: knight graphs)

Every remaining edge has an unprocessed endpoint, since edges between processed vertices are already decided. In a bipartite G these edges join black to white.

Give each vertex of N ∪ U its residual degree r(v) as if it were interior in the final path:
- unprocessed: 2;
- bare frontier vertex: 2;
- chain end on the frontier: 1.

Let f be the number of path ends already fixed, which are the labels occurring once. Exactly 2 − f further vertices become path ends, and each such vertex lowers its own r by 1. Every chosen remaining edge contributes 1 to each colour, so

```
D = Σ_black r − Σ_white r      must satisfy   |D| ≤ 2 − f   and   D ≡ f (mod 2).
```

Cost: per step, the sums over U by colour; per state, two popcounts of the frontier masks by colour. It is O(1) per state and fits in the workers.

This is a global counting obstruction that Du's tests do not see. On knight boards, whose colour classes are nearly equal, it should bite whenever the processed part has used up the vertices of one colour unevenly. **The yield is the open question** that the headroom runs answer.

### T3. Degree-constrained subgraph (f-factor)

Drop "connected" and "acyclic". A completion is then a spanning subgraph of H* in which each vertex has degree r(v), except that 2 − f of them have degree r(v) − 1, and every chain edge is used. Whether one exists is an f-factor problem:
- **bipartite G:** a flow problem;
- **general G:** a matching problem, via Tutte's gadget.

The path ends are handled by adding a vertex joined to every candidate end, with demand 2 − f. T3 implies T2, and also Du's (D), and it catches Hall-type obstructions: a set of unprocessed vertices with too few neighbours left.

Cost: polynomial but far too slow per state. It is used only in §2 to measure the yield. If the yield is large, the cheap local version is T4.

### T4. Window tables (exact local feasibility, per step)

Fix a window of h steps. Let:
- E_W: the remaining edges incident to the frontier slots that are eliminated within those h steps, or to the next h vertices of σ;
- the window slots: those frontier slots and the next h vertices.

Each slot eliminated inside the window gets all its remaining edges from E_W. Once per step, enumerate the subsets of E_W, and record which patterns of residual demand on the window slots can be met. A slot leaving inside the window must reach its final degree; the slots that stay may stay below their final degree. Path ends are counted against 2 − f.

Per state, the test is one lookup indexed by the window slots' codes: bare, chain end or interior, two bits each, extracted with `pext`. Pairings and cycles are ignored, so it is a relaxation and stays sound.

Cost: 2^|E_W| per step and O(1) per state. The window h is chosen per step so that 2^|E_W| ≤ about 2²⁰. This is the "dynamic lookahead": its cost grows exponentially in the window per step, not per state.

## 4. Deployment, if the headroom justifies it

- **Where to test.** O(1) tests (T2, T4 lookups) run in the workers on candidates. Tests costing more than about 50 ns per state run after the merge, on unique states: the final deduplication is 1.4–2.7×, so they get that much cheaper. The price is storing some dead contributions until the merge.
- **When.** Per step, estimate each test's yield on the sample the worker-cap predictor already takes (65,536 input states), and enable the test for that step only if the measured yield × the expected work per dead state (from §2) exceeds its cost. The decision is per step and per test, and is logged in `[inst]`.
- **Soundness.** Each test gets a proof sketch, as in §3, and the empirical check of §2 on every test graph. A Lean statement in the style of `deadD_sound` and `deadC_sound` follows if a test goes into production.

## 5. Knight graphs: what else they need

- **Widths.** The pathwidth is 14 for 7×7 (MaxSAT) and 16 for 8×8 (kobayashi-pw), so 8×8 needs the 17-slot key build (`key17`); it fits. The boards from 9×9 up, whose pathwidth is presumably 18 or more, would need a wider key, which is a separate design.
- **Reference counts** of undirected open tours, from the directed counts in the literature divided by 2:
  - 5×5: 864;
  - 6×6: 3,318,960;
  - 7×7: 82,787,609,160 (our earlier run agrees);
  - 8×8: 9,795,914,085,489,952 (Knuth's check value).
- **The baseline.** Measure 6×6 and 7×7 with the current code and `--instrument`, with and without Du's tests, before any new test. This shows how much Du's tests already do on these graphs.

## 6. Phases

1. Python prototype of exact liveness and the headroom report (§2.1 prototype). Run it on knight 5×5 and 6×6 and on G_30 and G_40. Classify the dead states by T1–T3.
2. If a test's yield justifies it: C dump and backward pass (§2.1 C), and the headroom of knight 6×6 and strips, and G_50.
3. Implement the cheapest test with a large yield in C (likely T2 for knight graphs, T1 in general), with the per-step enable rule of §4. Then T4 if the headroom and the T3 yield suggest local obstructions dominate.

Each phase ends with a short results note in this directory.

## 7. Not in scope

Meet-in-the-middle joins and choosing a side per cut (the E+ discussion): it is also an exact liveness oracle, but a different design. Wider keys for 9×9 and up. Treewidth DPs.
