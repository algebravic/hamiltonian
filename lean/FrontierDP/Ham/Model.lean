module
public import FrontierDP.Engine
public import FrontierDP.Graph
public import Mathlib.Data.Finset.Sort

/-!
# `specs/ham_paths.fdp` as a machine

The vertices are `Fin n`, introduced in the order `0, 1, …, n - 1` (the engine's ordering,
after renaming each vertex by its position).  The datum `St` is the one engine E keeps,
transcribed field by field:

| spec                                            | `St`      |
|-------------------------------------------------|-----------|
| `attr deg : 0..2`                               | `deg`     |
| `partition chain over {u : deg u = 1} acyclic`  | `R` (same block) |
| `counter ends : 0..2`                           | `ends`    |
| `counter closed : 0..1`                         | `closed`  |

Off the frontier `deg = 0` and `R` is false, as in the engine, which deletes a vertex's
attributes and label when it leaves.  A partition is kept as its "same block" relation:
that is what the engine's canonical labels encode (`FrontierDP.Canon`).

Each sub-step is the engine's rule application (`interp.py`, `Engine._apply`):
`requires`, the effects in order, normalisation of the partition, and the `close` event
for a block that lost its last member.

The variant `cycles` (`Mode.cycle`) drops `acyclic` and changes `leave` and `accept`.
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Ham
open SimpleGraph Finset

/-- `ham_paths` or its variant `ham_paths.cycles`. -/
inductive Mode where
  | path
  | cycle
  deriving DecidableEq

variable {n : ℕ}

/-- The datum. -/
@[ext] structure St (n : ℕ) where
  deg : Fin n → ℕ
  R : Fin n → Fin n → Prop
  ends : ℕ
  closed : ℕ

/-- The datum before the first step. -/
def St.init : St n := ⟨fun _ => 0, fun _ _ => False, 0, 0⟩

/-- The `close chain` event: `requires last_step` (`ok` says whether it holds; it always
holds in the *relaxed* machine), `effect closed += 1` with `closed : 0..1`. -/
def fireClose (ok : Prop) (fire : Prop) (t : St n) : Option (St n) :=
  if fire then (if ok ∧ t.closed + 1 ≤ 1 then some { t with closed := t.closed + 1 } else none)
  else some t

/-- Degrees after `deg u += 1; deg v += 1` for the edge `(j, i)`. -/
def bump (s : St n) (j i x : Fin n) : ℕ :=
  s.deg x + (if x = j then 1 else 0) + (if x = i then 1 else 0)

/-- The block created by `join(chain, j, i)`: the blocks of `j` and `i`, and `j`, `i`. -/
def inM (s : St n) (j i x : Fin n) : Prop := x = j ∨ x = i ∨ s.R x j ∨ s.R x i

/-- `edge (u, v) requires deg u < 2 ∧ deg v < 2 effect deg u += 1; deg v += 1;
join(chain, u, v)`, with `u = j` (earlier) and `v = i` (the vertex being introduced).
In `Mode.path` the partition is acyclic: a join inside one block is ⊥.  After the
effects the partition keeps only members (`deg = 1`); the merged block fires `close` if
it existed before (`j` or `i` was a member) and now has no member. -/
def edgeSub (m : Mode) (ok : Prop) (j i : Fin n) (s : St n) : Option (St n) :=
  if s.deg j < 2 ∧ s.deg i < 2 then
    if m = .path ∧ s.R j i then none
    else
      fireClose ok ((s.deg j = 1 ∨ s.deg i = 1) ∧ ∀ x, inM s j i x → bump s j i x ≠ 1)
        { deg := bump s j i
          R := fun x y => bump s j i x = 1 ∧ bump s j i y = 1 ∧ (s.R x y ∨ (inM s j i x ∧ inM s j i y))
          ends := s.ends
          closed := s.closed }
  else none

/-- The `requires` of `leave u`: `deg u ≥ 1` for paths, `deg u = 2` for cycles. -/
def leaveReq : Mode → ℕ → Prop
  | .path, d => 1 ≤ d
  | .cycle, d => d = 2

/-- `leave u requires … effect if deg u = 1 then ends += 1` (paths; cycles have no effect),
then `u` is removed; its block fires `close` if `u` was its only member. -/
def leaveSub (m : Mode) (ok : Prop) (v : Fin n) (s : St n) : Option (St n) :=
  if leaveReq m (s.deg v) then
    if s.ends + (if m = .path ∧ s.deg v = 1 then 1 else 0) ≤ 2 then
      fireClose ok (s.deg v = 1 ∧ ∀ x, s.R v x → x = v)
        { deg := Function.update s.deg v 0
          R := fun x y => s.R x y ∧ x ≠ v ∧ y ≠ v
          ends := s.ends + (if m = .path ∧ s.deg v = 1 then 1 else 0)
          closed := s.closed }
    else none
  else none

/-- Introducing `i` with `attr deg … initial 0`. -/
def introSub (i : Fin n) (s : St n) : Option (St n) :=
  some { s with deg := Function.update s.deg i 0 }

variable (G : SimpleGraph (Fin n))

/-- The back edges of `i`: its earlier neighbours (all still on the frontier). -/
def back (i : Fin n) : Finset (Fin n) := univ.filter fun j => j < i ∧ G.Adj j i

/-- The vertices that leave at step `i`: introduced, with no neighbour after `i`, and
not already gone (they are `i` or a neighbour of `i`). -/
def leavers (i : Fin n) : Finset (Fin n) :=
  univ.filter fun v => v ≤ i ∧ (∀ w, G.Adj v w → w ≤ i) ∧ (v = i ∨ G.Adj v i)

/-- One step of engine E: introduce `i`, take the chosen back edges `S` in increasing
order, then let the leavers go in increasing order.  `strict = true` is the spec as
written (`close` requires `last_step`); `strict = false` is the relaxed machine. -/
def step (m : Mode) (strict : Bool) (i : Fin n) (s : St n) (S : Finset (Fin n)) :
    Option (St n) :=
  let ok : Prop := strict = false ∨ i.val + 1 = n
  (introSub i s).bind fun s =>
  ((S.sort (· ≤ ·)).foldlM (fun s j => edgeSub m ok j i s) s).bind fun s =>
  ((leavers G i).sort (· ≤ ·)).foldlM (fun s v => leaveSub m ok v s) s

/-- The machine: at stage `i` the choices are the subsets of the back edges of `i`. -/
def machine (m : Mode) (strict : Bool) : Machine (Fin n) (Finset (Fin n)) (St n) where
  ch i := (back G i).powerset
  f := step G m strict

/-- `accept closed = 1 ∧ ends = 2` (paths); `accept closed = 1` (cycles). -/
def accept : Mode → St n → Prop
  | .path, s => s.closed = 1 ∧ s.ends = 2
  | .cycle, s => s.closed = 1

/-- The choices made by the edge set `X`: at stage `i`, the back edges of `i` in `X`. -/
def choices (X : SimpleGraph (Fin n)) : List (Finset (Fin n)) :=
  (List.finRange n).map fun i => (back G i).filter (X.Adj · i)

end FDP.Ham
