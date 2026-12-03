# Lean formalisation of the frontier-DP lemmas (Lean 4.36.0, Mathlib v4.36.0)

```
cd lean && lake exe cache get && lake build
```

The first build downloads Mathlib's cache into `lean/.lake/` (git-ignored).
`FrontierDP/Axioms.lean` prints the axioms of each main theorem: only `propext`,
`Classical.choice`, `Quot.sound`. There is no `sorry`.

The files are Lean *modules* (`module`, `public import`). That is needed to load them
against a Mathlib that was built elsewhere. They were checked by compiling each file with
`lean` against the `.olean` files of `kobayashi-pw/lean/.lake` (the same Lean and Mathlib
versions). They have not yet been built with `lake` on the Mac.

## What is proved

The subject is the specification `hamiltonian/fdp/specs/ham_paths.fdp` and its variant
`cycles`, run by engine E (`hamiltonian/fdp/interp.py`).

| file | content |
|---|---|
| `Engine.lean` | Engine E as a machine on **multisets of keys** (a table with counts is a representation of a multiset). **`tab_eq`**: the table after the stages is the multiset of final keys of all runs, one run per sequence of choices. **`card_filter_tab`**: accepted entries = accepted choice sequences. **`card_filter_prune`**: a prune that never fires on an accepted run does not change the count. Merging equal keys needs no separate proof: the step depends only on the key. |
| `Canon.lean` | **`canon_eq_iff`** (lemma `canon-first-occurrence`, O3): the engine's first-occurrence block labels of two labelings agree iff the labelings have the same non-members and the same blocks. So the stored key determines the partition, and the model may keep the partition as a relation. |
| `Graph.lean` | Reachability and acyclicity after adding one edge, degrees, and the degree sum of a tree. |
| `Ham/Model.lean` | The datum (`deg`, the partition `chain` as a relation, counters `ends`, `closed`) and the three sub-steps (intro, `edge (u,v)`, `leave u`), each a transcription of `Engine._apply`: `requires`, the effects in order, normalisation of the partition, and the `close` event for a block that lost its last member. `step` takes the back edges in increasing order, then the leavers in increasing order, as `interp.py` does. `strict = true` is the spec as written (`close chain requires last_step`). |
| `Ham/Sim.lean` | **`edge_sim`**, **`leave_sim`**, **`intro_sim`**: with *time* `(I, L)` (introduced, left) and edges `H` chosen so far, each sub-step maps `abs I L H` to `abs` of the new time and edges. The exception is that it returns ⊥ exactly when `Good` fails. `abs` gives: degree; same-block ⟺ frontier vertices of degree 1 joined in `H`; ends = vertices that left with degree 1; closed = some component is finished. These lemmas are obligations O1 and O2 (`degree-congruence`, `connectivity-congruence`) for this spec. |
| `Ham/Run.lean` | **`run_sim`**: the relaxed machine's run on the choices of `X ≤ G` ends in `abs univ univ X` if `Good`, else ⊥. **`accept_path_iff`** (lemma `path-shape`, O6): for `n ≥ 2`, acceptance ⟺ `X` is a spanning tree with all degrees ≤ 2. **`accept_cycle_iff`** (`cycle-shape`): acceptance ⟺ `X` connected and 2-regular. |
| `Ham/Strict.lean` | The spec as written agrees with the relaxed machine on every edge set it should accept. **`no_finished`**: for a Hamiltonian path or cycle, no component is finished before the last step, so `close … requires last_step` never rejects one. A strict step that succeeds is a relaxed step (`step_relax`). |
| `Ham/Prunes.lean` | `deadD`, `deadC` as predicates on the datum after a step. **`deadD_sound`** (`dead-D`) and **`deadC_sound`** (`dead-C`): they never fire on the run of a Hamiltonian path (`dead_C`: or of a cycle). |
| `Ham/Count.lean` | The choice sequences are in bijection with the subgraphs `X ≤ G` (`seqs_eq`). **`engine_accepts_iff`**. **`ham_paths_count`**: for `n ≥ 2`, the number of accepted entries of engine E's final table on `ham_paths` (strict, prunes `dead_D`, `dead_C`) equals `#{X ≤ G : X.IsTree ∧ ∀ v, X.degree v ≤ 2}`. **`ham_cycles_count`**: the same for the variant, against `#{X ≤ G : X.Connected ∧ ∀ v, X.degree v = 2}`. |

## Where the proofs stop

- **The model is a transcription.** `Ham/Model.lean` is written by hand from
  `ham_paths.fdp` and `interp.py`. It is not generated from the spec.
  - The link is a fingerprint. `lemmas.LEAN_MODELS` records a hash of each modelled
    problem's canonical text. `python -m hamiltonian.fdp check` reports a lemma use as
    "proved in Lean" only when the hash matches.
  - `test_lean_model_fingerprints` fails if the spec is edited.
  - The Python interpreter itself is not verified. The oracle tests cover the gap
    between `interp.py` and the model empirically.
- **`dead_C`'s implementation.** `prunes.py` decides connectivity with a union-find over
  the components of `G[U]`. The Lean predicate is the connectivity of the graph that this
  union-find represents. The two are the same by inspection, not by proof.
- **Orderings.** The theorems take the vertices in the order `0, …, n − 1`. That is no
  loss: `G` is any graph on `Fin n`, so it covers `G` relabelled by any ordering.
- **What "Hamiltonian path" means.** The target is a spanning tree with maximum degree
  ≤ 2. For cycles it is a connected 2-regular spanning subgraph. The equivalence with
  Mathlib's `Walk.IsHamiltonian` is classical but not proved here.
- **`n = 1`.** The spec counts 0 Hamiltonian paths (the single vertex leaves with degree
  0), against 1 by the definition above, so the theorem assumes `n ≥ 2`. `oracles.py`
  returns 1 for `n = 1`; the tests never use `n = 1`.
- **Not yet formalised.**
  - The specs `path_covers`, `spanning_trees`, `perfect_matchings` (lemmas
    `path-cover`, `spanning-tree`, `perfect-matching`).
  - `small-subsets`: the depth-first enumeration with early rejection gives the same
    multiset as filtering all subsets; the model enumerates all subsets.
  - `crt-bound`, which concerns the C kernel.
  - The semiring `Mod(p)`: the table mod p is the image of the counts under ℕ → ℤ/p.
