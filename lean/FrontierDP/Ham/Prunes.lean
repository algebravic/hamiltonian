module
public import FrontierDP.Ham.Strict

/-!
# The built-in prunes `dead_D` and `dead_C` (`prunes.py`), and their soundness

Both are evaluated on the datum after a step (time `t = i + 1`), as engine E does.

* `deadD` : more than two *forced ends*: ends that already left, frontier vertices of
  degree 0 with one later neighbour, and later vertices of degree ≤ 1 in `G`.
* `deadC` : the graph on `F' ∪ U` (frontier vertices of degree < 2, and the later
  vertices) with the edges of `G` that touch `U` and the links of each block, is not
  connected.  (`prunes.py` computes this connectivity with a union-find over the
  components of `G[U]`; that is an implementation of the same predicate.)

`deadD_sound` (lemma `dead-D`): on the run of a Hamiltonian path, `deadD` never holds.
`deadC_sound` (lemma `dead-C`): on the run of a good, connected edge set with degrees
≤ 2 (a Hamiltonian path or cycle), `deadC` never holds.
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Ham
open SimpleGraph Finset

variable {n : ℕ} (G : SimpleGraph (Fin n))

/-- Neighbours of `u` that are introduced after `t` steps. -/
def fut (t : ℕ) (u : Fin n) : ℕ := (univ.filter fun w => G.Adj u w ∧ t ≤ w.val).card

/-- `prune dead_D` after step `i`. -/
def deadD (i : Fin n) (s : St n) : Prop :=
  2 < s.ends +
    ((Itime (i.val + 1) \ Ltime G (i.val + 1)).filter fun u => s.deg u = 0 ∧ fut G (i.val + 1) u = 1).card +
    (univ.filter fun w : Fin n => i.val + 1 ≤ w.val ∧ dg G w ≤ 1).card

/-- The nodes of the graph of `dead_C`: `F'` (frontier, degree < 2) and `U` (later). -/
def nodeC (t : ℕ) (s : St n) (x : Fin n) : Prop :=
  (x ∈ Itime t ∧ x ∉ Ltime G t ∧ s.deg x < 2) ∨ t ≤ x.val

/-- The graph of `dead_C`. -/
def auxC (t : ℕ) (s : St n) : SimpleGraph (Fin n) where
  Adj x y := x ≠ y ∧ nodeC G t s x ∧ nodeC G t s y ∧
    ((G.Adj x y ∧ (t ≤ x.val ∨ t ≤ y.val)) ∨ s.R x y ∨ s.R y x)
  symm := ⟨fun x y ⟨h1, h2, h3, h4⟩ => ⟨Ne.symm h1, h3, h2, by
    rcases h4 with ⟨h, h'⟩ | h | h
    · exact Or.inl ⟨h.symm, h'.symm⟩
    · exact Or.inr (Or.inr h)
    · exact Or.inr (Or.inl h)⟩⟩
  loopless := ⟨fun _ h => h.1 rfl⟩

/-- `prune dead_C` after step `i`. -/
def deadC (i : Fin n) (s : St n) : Prop :=
  ∃ a b, nodeC G (i.val + 1) s a ∧ nodeC G (i.val + 1) s b ∧ ¬(auxC G (i.val + 1) s).Reachable a b

variable {G}

theorem dg_left {X : SimpleGraph (Fin n)} (hX : X ≤ G) {t : ℕ} {v : Fin n} (hv : v ∈ Ltime G t) :
    dg X v = dg (pre X t) v := by
  simp only [Ltime, mem_filter, mem_univ, true_and] at hv
  unfold dg
  congr 1
  ext w
  simp only [mem_filter, mem_univ, true_and]
  exact ⟨fun h => pre_adj.2 ⟨h, hv.1, hv.2 w (hX h)⟩, fun h => (pre_adj.1 h).1⟩

theorem dg_le_add_fut {X : SimpleGraph (Fin n)} (hX : X ≤ G) (t : ℕ) (u : Fin n) (hu : u.val < t) :
    dg X u ≤ dg (pre X t) u + fut G t u := by
  unfold dg fut
  refine (card_le_card fun w hw => ?_).trans (card_union_le _ _)
  simp only [mem_filter, mem_univ, true_and, mem_union] at hw ⊢
  by_cases hw' : w.val < t
  · exact Or.inl (pre_adj.2 ⟨hw, hu, hw'⟩)
  · exact Or.inr ⟨hX hw, by omega⟩

/-- **dead-D is sound** for Hamiltonian paths. -/
theorem deadD_sound (hn : 2 ≤ n) {X : SimpleGraph (Fin n)} (hX : X ≤ G) (ht : X.IsTree)
    (hdeg : ∀ v, dg X v ≤ 2) (i : Fin n) :
    ¬deadD G i (abs (Itime (i.val + 1)) (Ltime G (i.val + 1)) (pre X (i.val + 1))) := by
  set t := i.val + 1 with htdef
  obtain ⟨⟨-, -, hpos, -, -⟩, -, hends⟩ := (accept_path_iff hn X).2 ⟨ht, hdeg⟩
  have hS : (univ.filter fun v => dg X v ≤ 1) = univ.filter fun v => dg X v = 1 := by
    ext v; simp only [mem_filter, mem_univ, true_and]
    have := hpos v (mem_univ v)
    exact ⟨fun h => by show dg X v = 1; simp only [leaveReq] at this; omega, fun h => by omega⟩
  have hcardS : (univ.filter fun v => dg X v ≤ 1).card = 2 := by rw [hS]; exact hends
  set A := (Ltime G t).filter fun v => dg (pre X t) v = 1
  set B := (Itime t \ Ltime G t).filter fun u =>
    (abs (Itime t) (Ltime G t) (pre X t)).deg u = 0 ∧ fut G t u = 1
  set C := univ.filter fun w : Fin n => t ≤ w.val ∧ dg G w ≤ 1
  have hA : A ⊆ univ.filter fun v => dg X v ≤ 1 := by
    intro v hv
    simp only [A, mem_filter] at hv
    simp only [mem_filter, mem_univ, true_and]
    rw [dg_left hX hv.1]; omega
  have hB : B ⊆ univ.filter fun v => dg X v ≤ 1 := by
    intro u hu
    simp only [B, mem_filter, mem_sdiff] at hu
    obtain ⟨⟨hI, hL⟩, hd, hf⟩ := hu
    have hd' : dg (pre X t) u = 0 := by
      have : (abs (Itime t) (Ltime G t) (pre X t)).deg u = dg (pre X t) u := if_pos ⟨hI, hL⟩
      omega
    have hut : u.val < t := by simpa [Itime] using hI
    have := dg_le_add_fut hX t u hut
    simp only [mem_filter, mem_univ, true_and]
    omega
  have hC : C ⊆ univ.filter fun v => dg X v ≤ 1 := by
    intro w hw
    simp only [C, mem_filter, mem_univ, true_and] at hw ⊢
    exact (dg_mono hX w).trans hw.2
  have dAB : Disjoint A B := by
    rw [Finset.disjoint_left]
    intro v hvA hvB
    simp only [A, B, mem_filter, mem_sdiff] at hvA hvB
    exact hvB.1.2 hvA.1
  have dABC : Disjoint (A ∪ B) C := by
    rw [Finset.disjoint_left]
    intro v hv hvC
    simp only [C, mem_filter, mem_univ, true_and] at hvC
    have hvI : v ∈ Itime t := by
      rcases mem_union.1 hv with h | h
      · simp only [A, mem_filter] at h
        exact (struct_time (G := G) X t).sub h.1
      · simp only [B, mem_filter, mem_sdiff] at h
        exact h.1.1
    simp [Itime] at hvI
    omega
  have hsub : A ∪ B ∪ C ⊆ univ.filter fun v => dg X v ≤ 1 :=
    union_subset (union_subset hA hB) hC
  have hcard := card_le_card hsub
  rw [card_union_of_disjoint dABC, card_union_of_disjoint dAB, hcardS] at hcard
  unfold deadD
  rw [← htdef]
  show ¬(2 < A.card + B.card + C.card)
  omega

/-- **dead-C is sound** for good, connected edge sets with degrees ≤ 2. -/
theorem deadC_sound (m : Mode) {X : SimpleGraph (Fin n)} (hX : X ≤ G) (hdeg : ∀ v, dg X v ≤ 2)
    (hconn : X.Preconnected) (i : Fin n) :
    ¬deadC G i (abs (Itime (i.val + 1)) (Ltime G (i.val + 1)) (pre X (i.val + 1))) := by
  set t := i.val + 1 with htdef
  set s := abs (Itime t) (Ltime G t) (pre X t) with hs
  rintro ⟨a, b, ha, hb, hab⟩
  -- at the end there are no nodes
  rcases Nat.lt_or_ge t n with htn | htn
  swap
  · rcases ha with ⟨-, hL, -⟩ | ha
    · have := a.isLt
      exact hL (by
        simp only [Ltime, mem_filter, mem_univ, true_and]
        exact ⟨by omega, fun w _ => by have := w.isLt; omega⟩)
    · omega
  have hdegs : ∀ x, x ∈ Itime t ∧ x ∉ Ltime G t → s.deg x = dg (pre X t) x := fun x hx => if_pos hx
  -- two vertices of `F'` joined in `(pre X t)` are joined in the auxiliary graph
  have hA : ∀ w w', (w ∈ Itime t ∧ w ∉ Ltime G t ∧ dg (pre X t) w < 2) →
      (w' ∈ Itime t ∧ w' ∉ Ltime G t ∧ dg (pre X t) w' < 2) → (pre X t).Reachable w w' →
      (auxC G t s).Reachable w w' := by
    intro w w' hw hw' hr
    by_cases hww : w = w'
    · subst hww; exact Reachable.rfl
    · have h1 := dg_pos_of_reachable hr.symm (Ne.symm hww)
      have h2 := dg_pos_of_reachable hr hww
      refine Adj.reachable ⟨hww, Or.inl ⟨hw.1, hw.2.1, by rw [hdegs w ⟨hw.1, hw.2.1⟩]; exact hw.2.2⟩,
        Or.inl ⟨hw'.1, hw'.2.1, by rw [hdegs w' ⟨hw'.1, hw'.2.1⟩]; exact hw'.2.2⟩,
        Or.inr (Or.inl ⟨⟨hw.1, hw.2.1⟩, ⟨hw'.1, hw'.2.1⟩, by omega, by omega, hr⟩)⟩
  -- every component at time `t` has a vertex in `F'`
  have hnf : ∀ v, v.val < t → ∃ w, (pre X t).Reachable v w ∧
      (w ∈ Itime t ∧ w ∉ Ltime G t ∧ dg (pre X t) w < 2) := by
    intro v hv
    have := no_finished m hX hdeg hconn htn v
    unfold Fn at this
    push_neg at this
    obtain ⟨w, hw, hwI, hwL, hwd⟩ := this (by simp [Itime]; exact hv)
    exact ⟨w, hw, hwI, hwL, by omega⟩
  let rep : Fin n → Fin n := fun v => if h : v.val < t then (hnf v h).choose else v
  have hrep1 : ∀ v (h : v.val < t), (pre X t).Reachable v (rep v) ∧
      (rep v ∈ Itime t ∧ rep v ∉ Ltime G t ∧ dg (pre X t) (rep v) < 2) := by
    intro v h
    simp only [rep, dif_pos h]
    exact (hnf v h).choose_spec
  have hrep2 : ∀ v, t ≤ v.val → rep v = v := fun v h => by simp only [rep, dif_neg (by omega : ¬v.val < t)]
  -- `F'` vertices of an `X`-edge into `U`
  have hF' : ∀ y z, X.Adj y z → y.val < t → t ≤ z.val →
      (y ∈ Itime t ∧ y ∉ Ltime G t ∧ dg (pre X t) y < 2) := by
    intro y z hyz hy hz
    refine ⟨by simp [Itime]; exact hy, ?_, ?_⟩
    · simp only [Ltime, mem_filter, mem_univ, true_and, not_and, not_forall]
      exact fun _ => ⟨z, hX hyz, by omega⟩
    · have h3 := dg_lt_of_new_neighbour (pre_le X t) hyz (fun h => by have := (pre_adj.1 h).2.2; omega)
      have := hdeg y
      omega
  have hnode : ∀ x, (x ∈ Itime t ∧ x ∉ Ltime G t ∧ dg (pre X t) x < 2) → nodeC G t s x :=
    fun x hx => Or.inl ⟨hx.1, hx.2.1, by rw [hdegs x ⟨hx.1, hx.2.1⟩]; exact hx.2.2⟩
  have hcross : ∀ y z, X.Adj y z → y.val < t → t ≤ z.val → (auxC G t s).Adj y z := by
    intro y z hyz hy hz
    refine ⟨fun h => by rw [h] at hy; omega, hnode y (hF' y z hyz hy hz), Or.inr hz,
      Or.inl ⟨hX hyz, Or.inr hz⟩⟩
  have hstep : ∀ y z, X.Adj y z → (auxC G t s).Reachable (rep y) (rep z) := by
    intro y z hyz
    rcases Nat.lt_or_ge y.val t with hy | hy <;> rcases Nat.lt_or_ge z.val t with hz | hz
    · obtain ⟨r1, f1⟩ := hrep1 y hy
      obtain ⟨r2, f2⟩ := hrep1 z hz
      exact hA _ _ f1 f2 (r1.symm.trans ((Adj.reachable (pre_adj.2 ⟨hyz, hy, hz⟩)).trans r2))
    · obtain ⟨r1, f1⟩ := hrep1 y hy
      rw [hrep2 z hz]
      exact (hA _ _ f1 (hF' y z hyz hy hz) r1.symm).trans (hcross y z hyz hy hz).reachable
    · obtain ⟨r2, f2⟩ := hrep1 z hz
      rw [hrep2 y hy]
      exact (hcross z y hyz.symm hz hy).reachable.symm.trans (hA _ _ (hF' z y hyz.symm hz hy) f2 r2)
    · rw [hrep2 y hy, hrep2 z hz]
      refine Adj.reachable ⟨hyz.ne, Or.inr hy, Or.inr hz, Or.inl ⟨hX hyz, Or.inl hy⟩⟩
  have hto : ∀ x, nodeC G t s x → (auxC G t s).Reachable x (rep x) := by
    intro x hx
    rcases Nat.lt_or_ge x.val t with h | h
    · rcases hx with hx | hx
      · have hx' : x ∈ Itime t ∧ x ∉ Ltime G t ∧ dg (pre X t) x < 2 :=
          ⟨hx.1, hx.2.1, by rw [← hdegs x ⟨hx.1, hx.2.1⟩]; exact hx.2.2⟩
        obtain ⟨r, f⟩ := hrep1 x h
        exact hA _ _ hx' f r
      · omega
    · rw [hrep2 x h]
  exact hab ((hto a ha).trans ((reachable_map rep hstep (hconn a b)).trans (hto b hb).symm))

end FDP.Ham
