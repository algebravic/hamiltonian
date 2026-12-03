module
public import Mathlib.Combinatorics.SimpleGraph.Acyclic
public import Mathlib.Combinatorics.SimpleGraph.DegreeSum
public import Mathlib.Combinatorics.SimpleGraph.Operations

/-!
# Graph facts used by the simulation

* `dg` : degree, with classical decidability, so it applies to every graph we build;
* `reachable_sup_edge_iff` : reachability after adding one edge;
* `not_isAcyclic_sup_edge` : an edge between two vertices already joined closes a cycle;
* `dg_sup_edge` : degrees after adding one edge;
* `Reachable.induction'`, `reachable_map` : transport along walks;
* `IsTree.sum_dg` : a tree on `N` vertices has degree sum `2(N - 1)`.
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP
open SimpleGraph Finset

variable {V : Type*} [Fintype V]

/-- The degree of `v` in `H` (classical decidability). -/
def dg (H : SimpleGraph V) (v : V) : ℕ := (univ.filter (H.Adj v)).card

theorem dg_eq_degree (H : SimpleGraph V) (v : V) [Fintype (H.neighborSet v)] :
    dg H v = H.degree v := by
  rw [dg, ← card_neighborFinset_eq_degree]
  congr 1
  ext w
  simp

theorem dg_mono {H H' : SimpleGraph V} (h : H ≤ H') (v : V) : dg H v ≤ dg H' v :=
  card_le_card fun w hw => by simp only [mem_filter, mem_univ, true_and] at hw ⊢; exact h hw

theorem dg_pos_of_reachable {H : SimpleGraph V} {x w : V} (h : H.Reachable x w) (hne : x ≠ w) :
    0 < dg H w := by
  obtain ⟨p⟩ := h.symm
  cases p with
  | nil => exact (hne rfl).elim
  | cons ha _ => exact card_pos.2 ⟨_, by simpa using ha⟩

theorem dg_eq_zero_iff {H : SimpleGraph V} {v : V} : dg H v = 0 ↔ ∀ w, ¬H.Adj v w := by
  simp [dg, Finset.card_eq_zero, Finset.filter_eq_empty_iff]

/-- Transport a property along a walk. -/
theorem Reachable.induction' {H : SimpleGraph V} (P : V → Prop)
    (hstep : ∀ u v, H.Adj u v → P u → P v) {x y : V} (h : H.Reachable x y) (hx : P x) : P y := by
  obtain ⟨p⟩ := h
  induction p with
  | nil => exact hx
  | cons ha _ ih => exact ih (hstep _ _ ha hx)

/-- A map that sends adjacent vertices to reachable ones sends reachable to reachable. -/
theorem reachable_map {W : Type*} {H : SimpleGraph V} {A : SimpleGraph W} (f : V → W)
    (hf : ∀ u v, H.Adj u v → A.Reachable (f u) (f v)) {x y : V} (h : H.Reachable x y) :
    A.Reachable (f x) (f y) :=
  Reachable.induction' (fun z => A.Reachable (f x) (f z))
    (fun u v huv hu => hu.trans (hf u v huv)) h Reachable.rfl

theorem reachable_sup_edge_iff {H : SimpleGraph V} {a b x y : V} :
    (H ⊔ edge a b).Reachable x y ↔ H.Reachable x y ∨ (H.Reachable x a ∧ H.Reachable b y) ∨
      (H.Reachable x b ∧ H.Reachable a y) := by
  constructor
  · rintro ⟨p⟩
    induction p with
    | nil => exact Or.inl Reachable.rfl
    | @cons u v w hadj _ ih =>
      rw [sup_adj] at hadj
      rcases hadj with hadj | hadj
      · have r := hadj.reachable
        rcases ih with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
        · exact Or.inl (r.trans h)
        · exact Or.inr (Or.inl ⟨r.trans h1, h2⟩)
        · exact Or.inr (Or.inr ⟨r.trans h1, h2⟩)
      · rw [edge_adj] at hadj
        rcases hadj with ⟨⟨rfl, rfl⟩ | ⟨rfl, rfl⟩, -⟩
        · rcases ih with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact Or.inr (Or.inl ⟨Reachable.rfl, h⟩)
          · exact Or.inl (h1.symm.trans h2)
          · exact Or.inl h2
        · rcases ih with h | ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact Or.inr (Or.inr ⟨Reachable.rfl, h⟩)
          · exact Or.inl h2
          · exact Or.inl (h1.symm.trans h2)
  · have hab : (H ⊔ edge a b).Reachable a b := by
      by_cases hne : a = b
      · subst hne; exact Reachable.rfl
      · exact Adj.reachable (by rw [sup_adj, edge_adj]; exact Or.inr ⟨Or.inl ⟨rfl, rfl⟩, hne⟩)
    have m : ∀ {u v}, H.Reachable u v → (H ⊔ edge a b).Reachable u v :=
      fun h => h.mono le_sup_left
    rintro (h | ⟨h1, h2⟩ | ⟨h1, h2⟩)
    · exact m h
    · exact (m h1).trans (hab.trans (m h2))
    · exact (m h1).trans (hab.symm.trans (m h2))

theorem reachable_sup_edge_of_left {H : SimpleGraph V} {a b x : V} :
    (H ⊔ edge a b).Reachable x a ↔ H.Reachable x a ∨ H.Reachable x b := by
  rw [reachable_sup_edge_iff]
  constructor
  · rintro (h | ⟨h, -⟩ | ⟨h, -⟩)
    · exact Or.inl h
    · exact Or.inl h
    · exact Or.inr h
  · rintro (h | h)
    · exact Or.inl h
    · exact Or.inr (Or.inr ⟨h, Reachable.rfl⟩)

theorem not_isAcyclic_sup_edge {H : SimpleGraph V} {a b : V} (hab : a ≠ b) (hn : ¬H.Adj a b)
    (hr : H.Reachable a b) : ¬(H ⊔ edge a b).IsAcyclic := by
  intro hA
  have hmem : s(a, b) ∈ (H ⊔ edge a b).edgeSet := by
    rw [mem_edgeSet, sup_adj, edge_adj]
    exact Or.inr ⟨Or.inl ⟨rfl, rfl⟩, hab⟩
  have hbr := isAcyclic_iff_forall_isBridge.1 hA hmem
  rw [isBridge_iff] at hbr
  apply hbr
  refine hr.mono fun u v huv => ?_
  rw [deleteEdges_adj, sup_adj]
  refine ⟨Or.inl huv, fun he => hn ?_⟩
  rw [Set.mem_singleton_iff, Sym2.eq_iff] at he
  rcases he with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · exact huv
  · exact huv.symm

theorem dg_sup_edge {H : SimpleGraph V} {a b : V} (hab : a ≠ b) (hn : ¬H.Adj a b) (v : V) :
    dg (H ⊔ edge a b) v = dg H v + (if v = a then 1 else 0) + (if v = b then 1 else 0) := by
  have hS : ∀ w, (H ⊔ edge a b).Adj v w ↔ H.Adj v w ∨ (v = a ∧ w = b) ∨ (v = b ∧ w = a) := by
    intro w
    rw [sup_adj, edge_adj]
    constructor
    · rintro (h | ⟨h, -⟩)
      · exact Or.inl h
      · exact Or.inr h
    · rintro (h | h)
      · exact Or.inl h
      · refine Or.inr ⟨h, ?_⟩
        rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
        · exact hab
        · exact Ne.symm hab
  by_cases hva : v = a
  · subst hva
    have hvb : v ≠ b := hab
    have hc : dg (H ⊔ edge v b) v = (insert b (univ.filter (H.Adj v))).card := by
      unfold dg; congr 1; ext w
      simp only [mem_filter, mem_univ, true_and, mem_insert, hS]
      aesop
    rw [hc, card_insert_of_notMem (by simpa using hn)]
    simp [hvb, dg]
  · by_cases hvb : v = b
    · subst hvb
      have hc : dg (H ⊔ edge a v) v = (insert a (univ.filter (H.Adj v))).card := by
        unfold dg; congr 1; ext w
        simp only [mem_filter, mem_univ, true_and, mem_insert, hS]
        aesop
      rw [hc, card_insert_of_notMem (by simpa using fun h => hn h.symm)]
      simp [hva, dg]
    · have hc : dg (H ⊔ edge a b) v = dg H v := by
        unfold dg; congr 1; ext w
        simp only [mem_filter, mem_univ, true_and, hS]
        aesop
      rw [hc]
      simp [hva, hvb]

/-- Degree sum of a tree. -/
theorem IsTree.sum_dg {H : SimpleGraph V} (h : H.IsTree) :
    ∑ v, dg H v = 2 * (Fintype.card V - 1) := by
  have h1 := sum_degrees_eq_twice_card_edges H
  have h2 := h.card_edgeFinset
  simp only [dg_eq_degree]
  convert h1 using 2
  omega

end FDP
