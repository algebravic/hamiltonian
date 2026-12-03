module
public import Mathlib.Data.Fintype.Basic
public import Mathlib.Data.Finset.Max
public import Mathlib.Data.Fintype.Card

/-!
# Canonical block labels (lemma `canon-first-occurrence`, obligation O3)

The engine stores a partition of the frontier as one label per frontier position
(`none` for a non-member), and before storing a datum it renumbers the labels by first
occurrence: the block first met is `0`, the next new block `1`, and so on
(`Engine.encode` in `interp.py`).  A position's new label is the number of blocks whose
first occurrence comes before its block's first occurrence: `rank` below.

`canon_eq_iff`: two labelings get the same canonical labels iff they have the same
*pattern* (the same non-members and the same "same block" relation).  So the stored key
determines the partition, and equal partitions give equal keys; this is why the
simulation can keep the partition as a relation (`St.R`).
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Canon
open Finset

variable {k : ℕ}

/-- Same non-members, same blocks. -/
def Pat (a b : Fin k → Option ℕ) : Prop :=
  ∀ p q, (a p = none ↔ b p = none) ∧ (a p = a q ↔ b p = b q)

/-- The first position with the same label as `p`. -/
def first (a : Fin k → Option ℕ) (p : Fin k) : Fin k :=
  (univ.filter fun q => a q = a p).min' ⟨p, by simp⟩

/-- The number of blocks first met before the block of `p`. -/
def rank (a : Fin k → Option ℕ) (p : Fin k) : ℕ :=
  (univ.filter fun q => first a q = q ∧ a q ≠ none ∧ q < first a p).card

/-- First-occurrence labels. -/
def canon (a : Fin k → Option ℕ) : Fin k → Option ℕ := fun p => (a p).map fun _ => rank a p

theorem a_first (a : Fin k → Option ℕ) (p : Fin k) : a (first a p) = a p := by
  have := (univ.filter fun q => a q = a p).min'_mem ⟨p, by simp⟩
  simp only [mem_filter, mem_univ, true_and] at this
  exact this

theorem first_eq_iff (a : Fin k → Option ℕ) (p q : Fin k) : first a p = first a q ↔ a p = a q := by
  constructor
  · intro h
    calc a p = a (first a p) := (a_first a p).symm
      _ = a (first a q) := by rw [h]
      _ = a q := a_first a q
  · intro h
    unfold first
    simp_rw [h]

theorem first_first (a : Fin k → Option ℕ) (p : Fin k) : first a (first a p) = first a p :=
  (first_eq_iff a _ _).2 (a_first a p)

theorem first_congr {a b : Fin k → Option ℕ} (h : Pat a b) (p : Fin k) : first a p = first b p := by
  unfold first
  congr 1
  ext q
  simp only [mem_filter, mem_univ, true_and]
  exact (h q p).2

theorem rank_congr {a b : Fin k → Option ℕ} (h : Pat a b) (p : Fin k) : rank a p = rank b p := by
  unfold rank
  congr 1
  ext q
  simp only [mem_filter, mem_univ, true_and, first_congr h]
  rw [show (a q ≠ none) ↔ (b q ≠ none) from not_congr (h q q).1]

theorem rank_lt {a : Fin k → Option ℕ} {p q : Fin k} (hp : a p ≠ none)
    (hlt : first a p < first a q) : rank a p < rank a q := by
  unfold rank
  refine card_lt_card ⟨fun r hr => ?_, fun hsub => ?_⟩
  · simp only [mem_filter, mem_univ, true_and] at hr ⊢
    exact ⟨hr.1, hr.2.1, hr.2.2.trans hlt⟩
  · have hmem : first a p ∈ univ.filter fun r => first a r = r ∧ a r ≠ none ∧ r < first a q := by
      simp only [mem_filter, mem_univ, true_and]
      exact ⟨first_first a p, by rw [a_first a p]; exact hp, hlt⟩
    have := hsub hmem
    simp only [mem_filter, mem_univ, true_and] at this
    exact lt_irrefl _ this.2.2

theorem rank_eq_of_first {a : Fin k → Option ℕ} {p q : Fin k} (h : first a p = first a q) :
    rank a p = rank a q := by
  unfold rank; rw [h]

/-- A labeling has the pattern of its canonical form. -/
theorem pat_canon (a : Fin k → Option ℕ) : Pat a (canon a) := by
  intro p q
  refine ⟨by simp [canon], ?_⟩
  unfold canon
  cases hp : a p with
  | none =>
    cases hq : a q with
    | none => simp
    | some y => simp
  | some x =>
    cases hq : a q with
    | none => simp
    | some y =>
      simp only [Option.map_some, Option.some.injEq]
      constructor
      · intro hxy
        subst hxy
        exact rank_eq_of_first ((first_eq_iff a p q).2 (hp.trans hq.symm))
      · intro hr
        have hpn : a p ≠ none := by rw [hp]; simp
        have hqn : a q ≠ none := by rw [hq]; simp
        rcases lt_trichotomy (first a p) (first a q) with h | h | h
        · exact absurd hr (rank_lt hpn h).ne
        · have := (first_eq_iff a p q).1 h
          rw [hp, hq] at this
          exact Option.some.inj this
        · exact absurd hr (rank_lt hqn h).ne'

theorem Pat.symm {a b : Fin k → Option ℕ} (h : Pat a b) : Pat b a := fun p q =>
  ⟨(h p q).1.symm, (h p q).2.symm⟩

theorem Pat.trans {a b c : Fin k → Option ℕ} (h1 : Pat a b) (h2 : Pat b c) : Pat a c := fun p q =>
  ⟨(h1 p q).1.trans (h2 p q).1, (h1 p q).2.trans (h2 p q).2⟩

/-- **canon-first-occurrence.** -/
theorem canon_eq_iff (a b : Fin k → Option ℕ) : canon a = canon b ↔ Pat a b := by
  constructor
  · intro h
    exact (pat_canon a).trans (h ▸ (pat_canon b).symm)
  · intro h
    funext p
    unfold canon
    rw [rank_congr h p]
    cases ha : a p with
    | none => rw [(h p p).1.1 ha]
    | some x =>
      cases hb : b p with
      | none => exact absurd ((h p p).1.2 hb) (by rw [ha]; simp)
      | some y => rfl

end FDP.Canon
