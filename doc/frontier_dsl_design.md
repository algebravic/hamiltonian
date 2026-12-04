# A specification language for frontier dynamic programs (design, before implementation)

Status (2026-12-03): design accepted with the decisions of §9; §10, the textual language and its compiler, added. Not implemented.

Companion to kobayashi-pw's `doc/dsl_design.md`. That language describes searches over vertex *sets*, where a state is the set S of placed vertices. This one describes dynamic programs whose state is a *labelled boundary*: a value for each frontier vertex, plus a partition of some of them. The architecture is the same:

* a problem layer P, with every reduction tied to a named lemma;
* a data layer D, whose annotations may change speed and memory, never the result;
* an engine E, written once and proved once.

## 0. Why the counting programs are one algorithm

Let G = (V, E) be a graph, σ = (v₁, …, vₙ) an ordering of V, and P_t = {v₁, …, v_t} the prefix. The **frontier** F_t ⊆ P_t is the set of placed vertices that still have a neighbour outside P_t. A **partial solution** at time t is a set X ⊆ E(G[P_t]) of chosen edges. A problem is a predicate Φ on edge sets and a weight in a semiring R. Its value is

> value(G, Φ) = ⊕ over X ⊆ E with Φ(X) of wt(X).

A frontier DP sweeps σ once. At step t it introduces v_t, chooses which edges from v_t back to F_{t−1} to take, removes from the frontier the vertices that have no neighbours left to place, and sums the weights of all partial solutions with the same **boundary datum** β_t(X). The datum is a small structure on F_t that determines which completions are possible.

| problem | Φ(X) | per-vertex attribute | partition of the frontier | global counter | acceptance |
|---|---|---|---|---|---|
| Hamiltonian paths (`ham_dp_c.c`) | X is a spanning path | deg ∈ {0, 1, 2} | chains, over vertices of degree 1 | path ends that left the frontier, ≤ 2 | one chain; every vertex has deg ≥ 1 when it leaves |
| Hamiltonian cycles (same file, `count_cycles`) | X is a spanning cycle | deg ∈ {0, 1, 2} | chains | none | all deg = 2; the cycle closes at the last step only |
| path covers | X is a disjoint union of paths covering V | deg ≤ 2 | chains | none | acyclic |
| spanning trees | X is a spanning tree | none | components | closed components, ≤ 0 | connected and acyclic |
| perfect matchings | every vertex has degree exactly 1 | deg ∈ {0, 1} | none | none | deg = 1 on leaving |
| k-factors, Steiner trees, … | as written | deg ≤ k | components | as needed | as written |

So the programs differ only in the datum and three local rules: what an edge does, what leaving requires, and what is accepted at the end. Everything else is shared: the sweep, the storage, the merging, the parallelism, the overflow handling and the choice of ordering.

**Prior work (checked 2026-12-03).**
* **Frontier-based search** (Kawahara, Inoue, Iwashita, Minato, IEICE Trans. Fundamentals E100-A (2017) 1773–1784; TR version 2014). This is exactly the generalisation in the table above.
  * One generic algorithm is parametrised by constraint sets: allowed degrees D, pairs required in the same component P or in different components S, allowed component counts C, cycle status Q, edge counts T.
  * The node state holds deg, comp, a cycle flag, and counters. The problem-specific part is two functions, UpdateInfo and CheckTerminal, which must work "locally".
  * Table 1 of the paper expresses s–t paths, spanning trees, Steiner trees, matchings and cycles as parameter settings, and the paper reports exact counts (about 8·10³³ spanning trees, about 2·10¹¹² matchings).
  * What it does *not* have: a general correctness theorem or proof obligations for user constraints (correctness is argued informally from Knuth's Simpath), a separate data layer, parallelism, and overflow or modular arithmetic.
* **TdZdd** (Iwashita and Minato, TR 2013) is a C++ library whose user "spec" class supplies a root and a child function. The library builds and reduces the decision diagram and evaluates it bottom-up, so it counts too. Again it has no proof obligations and no data layer.
* **Counting at scale with modular arithmetic is not new.**
  * Iwashita, Nakazawa, Kawahara, Uno and Minato (TR 2013) counted corner-to-corner paths of grid graphs up to n = 25 (A007764). They used a minimal perfect hash specialised to grids (planar nested pairs), 30 threads, about 480 GB of RAM, and nine runs modulo coprime 64-bit moduli combined by CRT.
  * Pettersson already used counters modulo prime powers with CRT for Hamiltonian cycles.
* **What is new here** is therefore:
  * (a) proof obligations with a lemma library, especially O5 (capacity), checked from the spec and the ordering;
  * (b) the P/D separation, with refinement conditions for the storage layer (sort–merge, spill, snapshots for CRT replay, so that only the steps after the first wrap are replayed rather than whole runs);
  * (c) state-count and edge-count bounds derived from the spec and fed to an exact optimiser over pathwidth-optimal orderings (kobayashi-pw).

  I found no exact ordering optimisation in the frontier-based search papers I read; they use given or heuristic edge orders. That is a weaker claim than the others, because I did not read every follow-up.

The hampath paper now cites both frameworks and the grid-counting report (`KawaharaFBS17`, `IwashitaGrid13`; TdZdd as `IwashitaTdZdd13` in the bib). The `graphillion` bib entry had the author list of a different paper (distribution-loss minimisation); it now cites Inoue, Iwashita, Kawahara and Minato, STTT 18 (2016) 57–66.

**Layers.**

1. **Layer P (problem)** is a mathematical description: the datum, the local rules, the acceptance, and the prunings, each tied to a lemma. It fixes *what* is counted and *why it is correct*.
2. **Layer D (data)** holds annotations: the key encoding, the value arithmetic, the table, the sweep kernel, the ordering cost, parallelism and spilling. Each one is a refinement of P.
3. **The engine E** is the frontier sweep of §1.2, written and proved once.

**Goal.** Hamiltonian paths in about 25 lines of P plus 10 of D, generating a kernel that runs as fast as the hand-written `ham_dp_c.c`.

## 1. The abstract model (what a spec denotes)

A spec denotes a **frontier system** 𝓕 = (Σ, β₀, intro, moves, apply, leave, accept, canon, key, decode, prune, wt) over (G, σ):

* **Σ(F)** is a finite set of data on a frontier F: an attribute per vertex of F, a partition of a subset of F, and bounded global counters.
* **intro(b, v)** extends a datum b on F to F + v, giving v its initial attribute.
* **moves(b, v) ⊆ 2^{back(v)}**, with back(v) = N(v) ∩ F, is the set of back-edge subsets to try. **apply(b, v, B)** ∈ Σ(F + v) ∪ {⊥} adds the edges of B, or rejects them (⊥).
* **leave(b, u)** ∈ Σ(F − u) ∪ {⊥} removes u from the frontier. It may require something of u (for example deg u ≥ 1) and may update the counters.
* **accept(b)** ∈ {0, 1} is evaluated on the datum of the empty frontier after step n.
* **canon** relabels the partition blocks to a canonical form. **key** encodes a canonical datum as a machine word, and **decode** is its inverse.
* **prune_t(b)** ∈ {0, 1} discards a datum at the end of step t.
* **wt(v, B)** ∈ R is the weight of the edges in B (1 for counting).

### 1.1 Proof obligations of a spec

For a partial solution X at time t, write β_t(X) for the datum it induces. A **completion** of X is a set Y of edges not yet decided, i.e. with at least one end outside P_t, such that Φ(X ∪ Y).

| | obligation | meaning |
|---|---|---|
| **O1** | **congruence** | If β_t(X) = β_t(X′), then X and X′ have the same completions. |
| **O2** | **exact transitions** | For each partial X at t − 1 and each B ⊆ back(v_t): the datum produced by intro, apply and leave is β_t(X ∪ B), or it is ⊥ and X ∪ B has no completion. Every B for which X ∪ B has a completion is in moves. |
| **O3** | **canonical key** | key ∘ canon identifies two data exactly when they differ only by a renaming of partition blocks; decode ∘ key = canon. |
| **O4** | **sound pruning** | prune_t(b) ⇒ no partial solution with datum b has a completion. |
| **O5** | **capacity** | Every datum reachable along σ fits the encoding: slots ≥ the in-step frontier width, symbols ≤ the alphabet, \|back(v)\| ≤ the subset limit. The value arithmetic is exact, or exact after CRT with a certified bound. |
| **O6** | **acceptance** | For X ⊆ E: accept(β_n(X)) = 1 ⇔ Φ(X). |

O1, O2 and O6 give correctness of the sum. O4 and the ⊥ case of O2 say that what is dropped never contributes. O3 makes the summation by key correct. O5 says the machine representation does not lie.

**O5 is the obligation the hand-written code kept violating.**
* Back-edges beyond 8 were silently dropped.
* A 16th slot overlapped the flag bits.
* A 17th slot did not fit at all.

Each was found by a wrong or impossible count, after the fact. In the DSL, O5 is checked at plan time from P and from the ordering's width, before any state is generated.

### 1.2 The engine E and its theorem

```
E(𝓕, σ):
  T ← {key(β₀) ↦ 1};  total ← 0
  for t = 1 … n:
    v ← σ_t;  L_t ← {u ∈ F_{t−1} + v : last neighbour of u is at position ≤ t}
    T′ ← ∅
    for (k, c) ∈ T:
      b ← intro(decode k, v)
      for B ∈ moves(b, v):
        b′ ← apply(b, v, B);              if b′ = ⊥: continue
        for u ∈ L_t (fixed order):  b′ ← leave(b′, u);  if b′ = ⊥: break
        if b′ = ⊥: continue
        if t = n: total ⊕= accept(b′) · c ⊗ wt(v, B);  continue
        if prune_t(b′): continue
        T′[key(canon b′)] ⊕= c ⊗ wt(v, B)
    T ← T′
  return total
```

The real engine also handles closure within a step: a chain closed by the last edge of step n is counted at once (`KEY_CLOSED`). That is part of apply/leave for the cycle and path problems, not of E.

**Theorem E.** Assume O1–O6. After step t, for every key k:

> T[k] = ⊕ of wt(X) over the partial solutions X at time t that have a completion and satisfy key(canon β_t(X)) = k,

plus, possibly, contributions of partial solutions with no completion. The latter are never pruned wrongly, and contribute 0 to `total`. At the end, total = value(G, Φ).

*Proof sketch.* Induction on t. O2 makes each step's update exact on completable solutions and harmless on the others. O3 makes the summation by key a summation by datum. O1 says the datum carries everything the future needs. O4 says pruning drops only uncompletable solutions. O6 makes the final test exact. O5 is what lets the C code compute these functions, rather than something else.

This is the argument the hampath paper makes for Hamiltonian paths (Lemmas restrict, datum and hk in §3). In the DSL it is proved once, for every problem.

## 2. Layer P: syntax

### 2.1 Core forms

```
problem NAME(G : Graph) {
  semiring   Count | Mod(p) | MinPlus(w) | Bool | Poly(x, w)       -- ⊕, ⊗, and wt(e)
  attr       a : 0..d  initial 0                                    -- per frontier vertex
  partition  π over {u : P(a u)}  [acyclic]                         -- chain / component labels
  counter    c : 0..m                                               -- global, bounded; overflow = ⊥
  edge       (u, v) requires φ(a u, a v, π)  effect  a u += 1; a v += 1; π.join(u, v)
             [closing a block ⇒ ⊥ unless last step]                 -- for acyclic π
  leave      u requires ψ(a u)  effect  χ(c, a u, π)                -- e.g. a dangling end: c += 1
  accept     Ψ(c, π)  by LEMMA                                      -- on the empty frontier
  prune      ρ(β, rest-of-graph)  by LEMMA                          -- optional, any number
  variant    NAME { … overrides … }
}
```

* **Expressions** are over the datum and the not-yet-placed part of the graph: attributes, the blocks of π (`same(u, v)`, `block_size`, `singletons`), counters, and the set U of unplaced vertices with its adjacency. Prunings use the last of these.
* **moves is derived, not written.**
  * With a degree bound d, any B with \|B\| > d − a(v) is rejected by `edge`. The compiler therefore enumerates only the subsets of size ≤ d − a(v): 1 + k + k(k − 1)/2 of the 2^k when d = 2 (`small-subsets`). This is the optimisation of `doc/subset_enumeration_design.md`, obtained here as a consequence of the spec.
  * Writing moves by hand is allowed only with `moves … by LEMMA`.
* **canon is derived from the partition declaration:** blocks are numbered by first occurrence along the frontier order, as `canon()` does today. `canon-first-occurrence` discharges O3.

### 2.2 Lemma library

| lemma | hypothesis | conclusion (form needed for O1, O2, O4 or O6) |
|---|---|---|
| `degree-congruence` | Φ constrains each vertex's final degree | The attribute "degree so far, capped at d" is a congruence for those constraints. |
| `connectivity-congruence` | Φ constrains connectivity or acyclicity of X | The partition of frontier vertices by component of X, together with the counters of closed components and of component ends that left, is a congruence. |
| `path-shape` | Φ = "X is a spanning path" | acyclic chains, deg ≤ 2 when placed, deg ≥ 1 when leaving, at most 2 dangling ends, one chain at the end, a chain may close only at step n. This is O1 + O6 for paths. |
| `cycle-shape` | Φ = "X is a spanning cycle" | As path-shape, but deg = 2 when leaving and no dangling ends; the closing edge must be at step n with all other frontier vertices interior. |
| `small-subsets` | attribute bound d, and `edge` increments both ends | Enumerating only \|B\| ≤ d − a(v) preserves O2. |
| `canon-first-occurrence` | block labels are arbitrary names | Renaming blocks by first occurrence is canonical (O3). |
| `dangling-bound` | path-shape | A datum with 3 single-occurrence labels has no completion. As a counter with bound 2 this is just overflow, so it needs no separate prune (`doc/key17_design.md` §2a). |
| `dead-D` (Du) | path-shape | Forced path ends > 2 ⇒ no completion. The forced ends are dangling ends, frontier vertices of degree 0 with one future neighbour, unplaced vertices with one usable neighbour, and fixed ends. (O4) |
| `dead-C` (Du) | path-shape or connectivity | The graph H on the non-interior frontier slots and U, with one link per two-slot chain, is disconnected ⇒ no completion. (O4) |
| `crt-bound` | an upper bound M on value, e.g. Bregman's | If 2^64 · ∏p_i > M, the CRT reconstruction from the residues is exact (O5 for values). |

As in kobayashi-pw, a new problem usually reuses these rows. A genuinely new reduction adds one row, and that row is the only new mathematics.

## 3. Layer D: syntax

```
impl NAME {
  key       nibbles(slots = w + 1)                  -- one 4-bit symbol per slot; w = vertex separation
            | packed(base = |alphabet|, groups = 3) -- key17: base-12 triples in 63 bits
            | wide(128)
  value     u64 wrap + crt(bound = bregman, snapshot = rolling(bytes))  | u128 | mod(p)
  table     sort-merge(threads, worker_cap = auto, runs = ram | spill(dir), merge = a1)
            | extendible-hash(rsort)
  sweep     fused(intro, moves, apply, leave, prune) ; prune = drop | report | none
  order     kpw(cost = edges | v7 | v2 | work | derived)     -- derived: from this spec (§9.4)
  check     capacity at plan time ; label bound at run time
}
```

Refinement conditions:

* **`key`** must be injective on the canonical data reachable along σ. For `nibbles` that is the capacity check (slots ≥ in-step width, symbols ≤ 15). For `packed` it is also the alphabet bound that the partition and counter declarations imply: with `dangling-bound`, at most ⌊(slots + 2)/2⌋ labels, which is 9 at 17 slots, so 12 symbols. The compiler derives this bound, and the generated code checks it at run time (`canon` aborts beyond it).
* **`value u64 wrap + crt`** is exact when `crt-bound` holds for the chosen primes. The compiler computes the number of primes from the bound, as `ham_dp_c.py` does now.
* **`table sort-merge`** is valid because ⊕ is associative and commutative and each contribution depends only on its source entry, so contributions can be generated in any order and summed by key in any order. The same holds for `extendible-hash`.
* **`sweep fused`** is valid because pruning at the end of the step is a function of the output datum only (O4).
* **`order`** only chooses σ, which never affects the value. With `cost = derived`, the edge-count bound is computed from P (§7, §9.4). It is an option, and the hand-chosen costs remain the default.

## 4. Hamiltonian paths in the DSL

This is `hamiltonian/fdp/specs/ham_paths.fdp` as implemented (milestones 0–1); `grammar.md` beside it gives the concrete syntax. Two changes from the first draft: the end of the path is a `close` event of the partition (a block losing its last member) counted by `closed`, rather than an acceptance test on the number of blocks; and a cycle closes by an edge inside one block of a non-acyclic partition, so the edge rule needs no `last_step` case. The `impl` block below is still the milestone-2 sketch; the spec file has a simpler one that parses and checks today.

```
problem ham_paths(G : Graph) {
  semiring Count
  attr deg : 0..2
  partition chain over {u : deg u = 1} acyclic
  counter ends : 0..2
  counter closed : 0..1
  edge (u, v)
      requires deg u < 2 ∧ deg v < 2
      effect deg u += 1; deg v += 1; join(chain, u, v)
  leave u
      requires deg u ≥ 1
      effect if deg u = 1 then ends += 1
  close chain
      requires last_step
      effect closed += 1
  accept closed = 1 ∧ ends = 2 by path-shape
  prune dead_D by dead-D
  prune dead_C by dead-C

  variant cycles {
    partition chain over {u : deg u = 1}
    leave u
        requires deg u = 2
    accept closed = 1 by cycle-shape
    prune dead_C by dead-C
  }
}

impl ham_paths as ham_dp {
  key       nibbles(slots = w + 1) if w + 1 ≤ 16 else packed(base = 12, groups = 3)
  value     u64 wrap + crt(bound = bregman, snapshot = rolling(1 GiB))
  table     sort-merge(threads = auto, worker_cap = auto, runs = ram | spill(dir))
  sweep     fused ; prune = drop
  order     kpw(cost = edges)
}
```

Derived pieces:

* **The symbol alphabet** is {empty, deg 0, interior (deg 2), end with label ℓ}. These are today's encoded values 0, 2, 1 and 3 + (ℓ − 1).
* **The label bound.** From `ends ≤ 2`, at most ⌊(s + 2)/2⌋ labels with s slots. That is the key17 argument, now produced by the compiler and not by hand.
* **moves** is the subsets of size ≤ 2 (`small-subsets`).
* **The dangling check** is counter overflow, not a separate rule.
* **Correctness.** O1 = degree-congruence + connectivity-congruence + path-shape. O2: the edge and leave rules realise path-shape exactly. O3 = canon-first-occurrence. O4 = dead-D + dead-C. O5 is checked at plan time. O6 = path-shape.

The acceptance test is that, with the same ordering, the generated kernel reproduces `ham_dp_c.c`'s per-step state counts exactly for n ≤ 61, and its counts for n ≤ 77.

## 5. Other problems, as a check on generality

| problem | datum | oracle for testing |
|---|---|---|
| Hamiltonian cycles | as paths, ends : 0..0 | `ham_dp_c.c` (`count_cycles`); Held–Karp |
| spanning trees | partition of all placed frontier vertices by component; a counter of closed components ≤ 0 | the matrix-tree theorem, exact for any graph |
| path covers | deg ≤ 2, acyclic chains, no counter | brute force for n ≤ 20 |
| perfect matchings | deg ∈ {0, 1}, no partition | permanent/Pfaffian for small n; brute force |
| Hamiltonian paths with fixed ends (e.g. 1 → 3, as in the lifting paper) | as paths, plus a flag per terminal | the seed searches in `hamiltonian/bounds/seeds.py` |

Spanning trees are the best generality test: they exercise a partition over *all* frontier vertices, not just the degree-1 ones, and the matrix-tree theorem is an exact oracle at any size.

## 6. Held–Karp, and what is out of scope

Held–Karp, f(S, v), is a DP over prefix *sets* with a last vertex. It is not a frontier DP along one ordering, so it belongs to kobayashi-pw's family, not this one. It stays the test oracle.

Tree-decomposition DPs, with a join of two children, are also out of scope for now. They could be added later as a second engine with an extra obligation (join exactness). Our measurements say they don't pay off for G_n.

## 7. What the DSL buys, and what it does not

**Buys**
* **O5 checked before running.** Slots, alphabet and subset limit are derived from P and the ordering. That would have caught all three historical bugs at plan time.
* **An oracle for free.** Every spec gets a brute-force or Held–Karp comparison on random small graphs. We wrote those tests by hand after each change.
* **Derived cost models.** The state-count bound S(w) of the hampath paper and the edge bound B(c₁, c₂) · m(nb) used by `--kpw-cost edges` both come from the alphabet and the move rule. The compiler can emit them for any spec and pass them to kobayashi-pw as a secondary cost, so each problem gets its own ordering cost without hand derivation.
* **Generality:** cycles, path covers, spanning trees and matchings come at the price of a few lines each.

**Does not buy**
* **Automatic proof of O1.** It comes from the lemma library, and from randomised comparison with brute force on small graphs, not from a prover.
* **Guaranteed speed.** The hand-written kernel fuses everything and uses nibble arithmetic on one machine word. The generated kernel must match it (§8.4).

## 8. Implementation

### 8.1 Where it lives
In this repository, as `hamiltonian/fdp/`, with relative imports. It reuses kobayashi-pw's DSL infrastructure where that fits: the IR node classes, the C code-generation helpers and the compile-and-cache layer (`jit.py`, `native.py`). The state model is different, so the IR for data is new.

### 8.2 Stages
0. **Front end (milestone 0).** The textual language of §10: grammar, parser, name resolution and type checking into the IR, the pretty-printer, and the round-trip tests. The specs in §4 and §5 are written as `.fdp` files from the start. The embedded Python API builds the same IR and remains for programmatic use and tests.
1. **Eager interpreter (milestone 1).** A Python implementation of E over Python data, plus the oracle harness. Accepted when it reproduces Hamiltonian path and cycle counts for G_n, n ≤ 40, and Held–Karp on random graphs, and spanning-tree counts against the matrix-tree theorem.
2. **Kernel generation (milestone 2).** Lower intro, apply, leave, canon, the key codec, moves and the prune classifiers to C, and link them into the existing sort–merge engine through a narrow interface: one function per step and entry, generated per spec. The storage layer (runs, spill, A1 merge, CRT snapshots) stays hand-written; it is shared and already correct.
3. **Parity (milestone 3).** Same per-step state counts as `ham_dp_c.c` for n ≤ 61, and DP time within 10% on n = 58–61 on the M3 Pro and on the Linux server.
4. **Generality (milestone 4).** Spanning trees, path covers and matchings, each with its oracle.
5. **Derived ordering cost (milestone 5).** The option of §9.4. Accepted when, for `ham_paths`, the emitted cost equals today's `--kpw-cost edges` (the same bound B(c₁, c₂) · m(nb), so the same optimal orderings), and when it gives a working cost for spanning trees, which have no hand-made one.

### 8.2a Status (2026-12-03)

Milestones 0 and 1 are done (`hamiltonian/fdp/`, `tests/test_fdp.py`):

* front end: `parser.py`, `resolve.py` (types, names, lemma names, prune requirements), `pretty.py` (Unicode and `--ascii`), `api.py`; round trip parse(pretty(s)) = s for every spec in both spellings;
* engine E: `interp.py` with Count and Mod(p), the `close` event, and the prunes `dead_D`, `dead_C` (`prunes.py`);
* specs: `ham_paths` (variant `cycles`), `path_covers`, `spanning_trees`, `perfect_matchings`;
* checks: each spec against its oracle (`oracles.py`: Held–Karp, matrix-tree, brute force) on random graphs with BFS and random orders, with and without prunes; Mod(p) against the exact count; G_n paths against the b-file for n ≤ 35 in the test suite, and n ≤ 40 by hand (n = 40 takes 39 s in pure Python); G_n cycles against `ham_dp_c` (`count_cycles`) for 30 ≤ n ≤ 41, same ordering.

**Lean (2026-12-03).** `lean/` (library `FrontierDP`, Lean 4.36 + Mathlib) proves, without `sorry`, that engine E on `ham_paths` as written (strict `close`, prunes `dead_D`, `dead_C`) counts exactly the spanning trees of maximum degree ≤ 2 of any graph on `n ≥ 2` vertices (`FDP.Ham.ham_paths_count`), and that the variant `cycles` counts the connected 2-regular spanning subgraphs (`ham_cycles_count`). Along the way it proves the lemmas `path-shape`, `cycle-shape`, `dead-D`, `dead-C` and `canon-first-occurrence` for this spec. `check` reports them as proved when the spec text matches the transcribed model (by fingerprint). Scope and gaps: `lean/README.md`.

### 8.3 Testing
* every spec against its oracle on random graphs (n ≤ 20) and on G_n (n ≤ 45);
* capacity checks exercised by orderings that need exactly the maximum width, as in `tests/test_key17.py`;
* the generated Hamiltonian kernel against `ham_dp_c.c`, step by step.

### 8.4 Risks
* **Speed.** The hot loop is about 90 ns per generated contribution, and much of that is memory traffic, so a generated kernel with the same data layout should come close. Nibble tricks such as `label_count` must survive generation. Mitigation: the generator emits the same helper shapes, and milestone 3 is a hard gate.
* **Scope creep.** Problems needing richer data (k-connectivity, colourings) could bloat Layer P. Mitigation: accept only what the lemma library covers, and add rows deliberately.
* **Two DSLs.** Sharing infrastructure with kobayashi-pw couples the repositories. Mitigation: depend only on the stable codegen/cache layer, which is already a dependency.

## 9. Decisions (2026-12-03)

1. **Location:** `hamiltonian/fdp/`, with relative imports.
2. **Coexistence.** The generated kernels stand beside the hand-written ones (`ham_dp_c.c`, variants `key16` and `key17`), as a separate backend selected explicitly, for example `ham_count --backend fdp:ham_paths`. They replace nothing. A comparison test runs both on the same orderings.
3. **Semirings.** Count and Mod(p) only, at first. Mod(p) is the arithmetic of the CRT replays, so the generated kernels can use the same overflow machinery. MinPlus and Poly come later; the IR keeps the semiring abstract so that adding them does not change the front end.
4. **Ordering cost: available as an option, not the default.**
   * The compiler derives the edge-count bound B(c₁, c₂) · m(nb) from the spec's alphabet and move rule. It writes it either as a kobayashi-pw secondary-cost spec (the `add_edges` form in `kobayashi_pw/dsl/hampath.py`, with its table) or as a table file that the existing edges cost reads.
   * It is selected by `order kpw(cost = derived)` in the impl block, or `--kpw-cost derived` on the command line.
   * The hand-chosen costs (`edges`, `v7`, `v2`, `work`) stay available and remain the default until the derived cost has passed milestone 5.

## 10. The textual language and its compiler

The textual forms in §2–§5 are meant to be written by hand and compiled, not only printed from the embedded API. A spec is a file `NAME.fdp` holding one `problem` block and any number of `impl` blocks; there are no other forms.

### 10.1 Pipeline

```
NAME.fdp ──lex/parse──▶ AST ──resolve/typecheck──▶ IR ──lemma checks──▶ checked IR
                                                     ▲                        │
             embedded Python API ────────────────────┘          ┌─────────────┴─────────────┐
                                                                ▼                           ▼
                                                       eager interpreter         C kernel generator
                                                                                          │
                                                        derived ordering cost ◀──────────┘ (option)
```

* **Lexer and parser.** Hand-written recursive descent, with a Pratt parser for expressions. It is small (I estimate 400–600 lines), needs no dependency, and gives control over error messages, which matters more than parser-generator convenience for a language of this size.
* **Name resolution and type checking.** Every identifier is resolved to an attribute, partition, counter, builtin (`deg`, `same`, `blocks`, `last_step`, `U`, …) or local binder. Types are vertex, integer, Boolean, block, and set of vertices. Attribute bounds and counter ranges are checked statically where they are constant. Unknown lemma names are errors.
* **Lemma checks.** As in kobayashi-pw: syntactic checks of each lemma's hypothesis where possible. Otherwise the hypothesis is recorded as an assumption, listed in the compiler's report next to the line that relies on it.
* **Diagnostics.** Every error and every capacity (O5) failure points at a source line and column, for example: `ham_paths.fdp:23:13: key nibbles(slots = 17): needs ≤ 16 slots; use packed(base = 12, groups = 3)`.

### 10.2 Concrete syntax

The syntax is the one in §2.1, §3 and §4, made precise by an EBNF grammar in `hamiltonian/fdp/grammar.md`. Points to settle in the grammar:

* **Unicode with ASCII equivalents.** Every operator has an ASCII spelling, so specs can be typed on any keyboard, and the pretty-printer can print either form. The pairs are ∧ `and`, ∨ `or`, ¬ `not`, ≤ `<=`, ≥ `>=`, ≠ `!=`, ∈ `in`, ⊆ `subset`, ∪ `|`, ∩ `&`, ∖ `\`, ⊕ `+=` in updates, → `->`, and subscripts written as `_`.
* **Comments** start with `--`, as in the design notes.
* **Effects.** `effect` clauses are sequences of updates. The parser checks that they update only attributes, counters and the partition. Updates are applied in the written order, which the eager interpreter and the C generator both preserve.
* **Variants.** `variant NAME { … }` overrides named clauses of the problem and inherits the rest.
* **Impl blocks** may refer only to the problem's declared names and to the ordering's width `w`, and must name an existing problem.

### 10.3 Round trip

The pretty-printer and the parser are tested against each other:

* **IR round trip:** parse(pretty(ir)) = ir for every IR the embedded API can build, both the specs in the repository and randomly generated small specs.
* **Source round trip:** pretty(parse(src)) = normalise(src), where normalise fixes spacing and the chosen operator spelling.

This keeps the two front ends equivalent. It also lets the textual form serve as the stored specification, with the Python API as a convenience.

### 10.4 Command line

```
python -m hamiltonian.fdp check    specs/ham_paths.fdp            # parse, typecheck, lemma report
python -m hamiltonian.fdp pretty   specs/ham_paths.fdp [--ascii]  # normalised form
python -m hamiltonian.fdp run      specs/ham_paths.fdp --gn 40 [--problem ham_paths.cycles] [--mod P] [--oracle] [--stats]   # engine E today; --impl NAME at milestone 2
python -m hamiltonian.fdp cost     specs/ham_paths.fdp -o edges_cost.json   # derived ordering cost (§9.4)
```

`ham_count --backend fdp:NAME` uses the compiled kernel through the same driver, so it shares the ordering, the logs, the CRT handling and spilling.

### 10.5 Later: the same front end for kobayashi-pw

kobayashi-pw's specs (`dsl/specs.py`) are written in Python today and printed with `pretty()`, the same situation as here. Once this front end exists, a second grammar for that DSL's `problem`/`impl` forms can reuse the lexer, the expression parser, the diagnostics and the round-trip harness. That is a separate change in that repository, after this one has settled.
