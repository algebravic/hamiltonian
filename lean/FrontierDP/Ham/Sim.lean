module
public import FrontierDP.Ham.Model

/-!
# Simulation: the datum is a function of the edges chosen so far

A *time* is a pair `(I, L)`: the introduced vertices and those that have left; the
frontier is `I \ L`.  `H` is the graph of the edges chosen so far.  `abs I L H` is the
datum the engine should hold, and `Good` says when it holds one at all (otherwise ⊥):

* `deg v` = degree of `v` in `H`, on the frontier;
* `R x y` ⟺ `x`, `y` are frontier vertices of degree 1 joined in `H` (same chain);
* `ends` = number of vertices that left with degree 1;
* `closed` = 1 if some component is *finished* (`Fn`: no frontier vertex of degree ≤ 1),
  else 0;
* `Good`: `H` acyclic (paths), degrees ≤ 2, every vertex that left satisfied the `leave`
  requirement, at most two ends, and all finished components are one.

The three sub-steps (intro, edge, leave) of the relaxed machine map `abs` to `abs`
(`intro_sim`, `edge_sim`, `leave_sim`), and `Good` only becomes false
(`good_of_edge`, `good_of_leave`): this is obligation O2 for `ham_paths` (and its
variant), with O1 (the datum is a congruence) as a consequence.
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Ham
open SimpleGraph Finset

variable {n : ℕ}

/-- `1` if `P`, else `0` (one decidability instance, used everywhere). -/
def ind (P : Prop) : ℕ := if P then 1 else 0

theorem ind_pos {P : Prop} (h : P) : ind P = 1 := if_pos h
theorem ind_neg {P : Prop} (h : ¬P) : ind P = 0 := if_neg h

section defs
variable (I L : Finset (Fin n)) (H : SimpleGraph (Fin n))

/-- `x` lies in a *finished* component: no vertex of it is on the frontier with degree ≤ 1. -/
def Fn (x : Fin n) : Prop := x ∈ I ∧ ∀ w, H.Reachable x w → ¬(w ∈ I ∧ w ∉ L ∧ dg H w ≤ 1)

/-- The datum determined by the time `(I, L)` and the edges `H`. -/
def abs : St n where
  deg v := if v ∈ I ∧ v ∉ L then dg H v else 0
  R x y := (x ∈ I ∧ x ∉ L) ∧ (y ∈ I ∧ y ∉ L) ∧ dg H x = 1 ∧ dg H y = 1 ∧ H.Reachable x y
  ends := (L.filter fun v => dg H v = 1).card
  closed := ind (∃ x, Fn I L H x)

/-- The run has not hit ⊥. -/
abbrev Good (m : Mode) : Prop :=
  (m = .path → H.IsAcyclic) ∧ (∀ v, dg H v ≤ 2) ∧ (∀ v ∈ L, leaveReq m (dg H v)) ∧
    (L.filter fun v => dg H v = 1).card ≤ 2 ∧
    (∀ x y, Fn I L H x → Fn I L H y → H.Reachable x y)

/-- Structural facts about a time: left vertices were introduced, and edges join
introduced vertices. -/
structure Struct : Prop where
  sub : L ⊆ I
  edges : ∀ u v, H.Adj u v → u ∈ I

end defs

theorem Struct.mem_of_reach {I L : Finset (Fin n)} {H : SimpleGraph (Fin n)} (hS : Struct I L H)
    {x y : Fin n} (h : H.Reachable x y) (hx : x ∈ I) : y ∈ I :=
  Reachable.induction' (· ∈ I) (fun u v huv _ => hS.edges v u huv.symm) h hx

/-- The `close` event, in the form used by the three simulation lemmas. -/
theorem fireClose_eq {ok fire G' P P' : Prop} [Decidable G'] (hok : ok) {t a : St n}
    (ht : t.closed = ind P) (ha : a = { t with closed := ind P' })
    (hG : G' ↔ ¬(fire ∧ P)) (h1 : fire → P') (h2 : ¬fire → (P' ↔ P)) :
    fireClose ok fire t = if G' then some a else none := by
  unfold fireClose
  by_cases hf : fire
  · have hP' := h1 hf
    by_cases hP : P
    · rw [if_pos hf, if_neg (fun h => by rw [ht, ind_pos hP] at h; omega),
        if_neg (fun h => hG.1 h ⟨hf, hP⟩)]
    · rw [if_pos hf, if_pos ⟨hok, by rw [ht, ind_neg hP]⟩, if_pos (hG.2 fun h => hP h.2), ha]
      congr 1
      rw [ht, ind_neg hP, ind_pos hP']
  · rw [if_neg hf, if_pos (hG.2 fun h => hf h.1), ha]
    congr 1
    obtain ⟨d, R, e, c⟩ := t
    simp only at ht ⊢
    rw [ht]
    by_cases hP : P
    · rw [ind_pos hP, ind_pos ((h2 hf).2 hP)]
    · rw [ind_neg hP, ind_neg (fun h => hP ((h2 hf).1 h))]

/-! ## Intro -/

section intro
variable {I L : Finset (Fin n)} {H : SimpleGraph (Fin n)} {i : Fin n}

theorem intro_sim (hS : Struct I L H) (hi : i ∉ I) :
    introSub i (abs I L H) = some (abs (insert i I) L H) := by
  have hiL : i ∉ L := fun h => hi (hS.sub h)
  have hiso : ∀ w, ¬H.Adj i w := fun w h => hi (hS.edges i w h)
  have hdi : dg H i = 0 := dg_eq_zero_iff.2 hiso
  have hreach : ∀ w, H.Reachable i w → w = i := fun w h =>
    (Reachable.induction' (· = i) (fun u v huv hu => absurd (hu ▸ huv) (hiso v)) h rfl)
  have hreach' : ∀ x, H.Reachable x i → x = i := fun x h => hreach x h.symm
  have hFn : ∀ x, Fn (insert i I) L H x ↔ Fn I L H x := by
    intro x
    unfold Fn
    by_cases hx : x = i
    · subst hx
      constructor
      · rintro ⟨-, h⟩
        exact absurd ⟨mem_insert_self _ _, hiL, by omega⟩ (h _ Reachable.rfl)
      · rintro ⟨h, -⟩
        exact absurd h hi
    · constructor
      · rintro ⟨hxI, h⟩
        refine ⟨(mem_insert.1 hxI).resolve_left hx, fun w hw hw' => h w hw ?_⟩
        exact ⟨mem_insert_of_mem hw'.1, hw'.2⟩
      · rintro ⟨hxI, h⟩
        refine ⟨mem_insert_of_mem hxI, fun w hw ⟨hwI, hwL, hwd⟩ => ?_⟩
        rcases mem_insert.1 hwI with rfl | hwI
        · exact hx (hreach' x hw)
        · exact h w hw ⟨hwI, hwL, hwd⟩
  refine congrArg some ?_
  ext
  · rename_i v
    simp only [abs, Function.update_apply]
    by_cases hv : v = i
    · subst hv; simp [hdi]
    · simp [hv]
  · rename_i x y
    simp only [abs]
    constructor
    · rintro ⟨⟨hx, hxL⟩, ⟨hy, hyL⟩, h⟩
      exact ⟨⟨mem_insert_of_mem hx, hxL⟩, ⟨mem_insert_of_mem hy, hyL⟩, h⟩
    · rintro ⟨⟨hx, hxL⟩, ⟨hy, hyL⟩, hdx, hdy, h⟩
      refine ⟨⟨(mem_insert.1 hx).resolve_left ?_, hxL⟩, ⟨(mem_insert.1 hy).resolve_left ?_, hyL⟩,
        hdx, hdy, h⟩
      · rintro rfl; omega
      · rintro rfl; omega
  · rfl
  · simp only [abs]
    simp_rw [hFn]

theorem intro_good (hS : Struct I L H) (hi : i ∉ I) (m : Mode) :
    Good (insert i I) L H m ↔ Good I L H m := by
  have hiL : i ∉ L := fun h => hi (hS.sub h)
  have hiso : ∀ w, ¬H.Adj i w := fun w h => hi (hS.edges i w h)
  have hdi : dg H i = 0 := dg_eq_zero_iff.2 hiso
  have hreach : ∀ x, H.Reachable x i → x = i := fun x h =>
    Reachable.induction' (· = i) (fun u v huv hu => absurd (hu ▸ huv) (hiso v)) h.symm rfl
  have hFn : ∀ x, Fn (insert i I) L H x ↔ Fn I L H x := by
    intro x
    unfold Fn
    by_cases hx : x = i
    · subst hx
      constructor
      · rintro ⟨-, h⟩
        exact absurd ⟨mem_insert_self _ _, hiL, by omega⟩ (h _ Reachable.rfl)
      · rintro ⟨h, -⟩
        exact absurd h hi
    · constructor
      · rintro ⟨hxI, h⟩
        refine ⟨(mem_insert.1 hxI).resolve_left hx, fun w hw hw' => h w hw ?_⟩
        exact ⟨mem_insert_of_mem hw'.1, hw'.2⟩
      · rintro ⟨hxI, h⟩
        refine ⟨mem_insert_of_mem hxI, fun w hw ⟨hwI, hwL, hwd⟩ => ?_⟩
        rcases mem_insert.1 hwI with rfl | hwI
        · exact hx (hreach x hw)
        · exact h w hw ⟨hwI, hwL, hwd⟩
  unfold Good
  simp_rw [hFn]

theorem intro_struct (hS : Struct I L H) : Struct (insert i I) L H :=
  ⟨hS.sub.trans (subset_insert _ _), fun u v h => mem_insert_of_mem (hS.edges u v h)⟩

end intro

/-! ## Edge -/

section edge
variable {I L : Finset (Fin n)} {H : SimpleGraph (Fin n)} {j i : Fin n}

theorem reach_sup_of_not {x : Fin n} (h1 : ¬H.Reachable x j) (h2 : ¬H.Reachable x i) (w : Fin n) :
    (H ⊔ edge j i).Reachable x w ↔ H.Reachable x w := by
  rw [reachable_sup_edge_iff]
  constructor
  · rintro (h | ⟨h, -⟩ | ⟨h, -⟩)
    · exact h
    · exact absurd h h1
    · exact absurd h h2
  · exact Or.inl

theorem Fn_sup_of_not (hji : j ≠ i) (hn : ¬H.Adj j i) {x : Fin n} (h1 : ¬H.Reachable x j)
    (h2 : ¬H.Reachable x i) : Fn I L (H ⊔ edge j i) x ↔ Fn I L H x := by
  unfold Fn
  refine and_congr Iff.rfl (forall_congr' fun w => ?_)
  rw [reach_sup_of_not h1 h2]
  constructor
  · intro h hw
    have hwj : w ≠ j := by rintro rfl; exact h1 hw
    have hwi : w ≠ i := by rintro rfl; exact h2 hw
    have := h hw
    rwa [dg_sup_edge hji hn, if_neg hwj, if_neg hwi] at this
  · intro h hw
    have hwj : w ≠ j := by rintro rfl; exact h1 hw
    have hwi : w ≠ i := by rintro rfl; exact h2 hw
    rw [dg_sup_edge hji hn, if_neg hwj, if_neg hwi]
    exact h hw

theorem not_reach_of_Fn {x v : Fin n} (h : Fn I L H x) (hv : v ∈ I ∧ v ∉ L) (hd : dg H v ≤ 1) :
    ¬H.Reachable x v := fun hr => h.2 v hr ⟨hv.1, hv.2, hd⟩

theorem edge_struct (hS : Struct I L H) (hj : j ∈ I) (hi : i ∈ I) : Struct I L (H ⊔ edge j i) := by
  refine ⟨hS.sub, fun u v h => ?_⟩
  rw [sup_adj, edge_adj] at h
  rcases h with h | ⟨⟨rfl, rfl⟩ | ⟨rfl, rfl⟩, -⟩
  · exact hS.edges u v h
  · exact hj
  · exact hi

theorem good_of_edge (m : Mode) (hj : j ∈ I ∧ j ∉ L) (hi : i ∈ I ∧ i ∉ L) (hji : j ≠ i)
    (hn : ¬H.Adj j i) (hG : Good I L (H ⊔ edge j i) m) : Good I L H m := by
  have hdg := dg_sup_edge hji hn
  have hdj : dg H j ≤ 1 := by have := hG.2.1 j; rw [hdg] at this; simp [hji] at this; omega
  have hdi : dg H i ≤ 1 := by
    have := hG.2.1 i; rw [hdg] at this; simp [Ne.symm hji] at this; omega
  have hL : ∀ v ∈ L, dg (H ⊔ edge j i) v = dg H v := fun v hv => by
    have h1 : v ≠ j := by rintro rfl; exact hj.2 hv
    have h2 : v ≠ i := by rintro rfl; exact hi.2 hv
    rw [hdg, if_neg h1, if_neg h2]; simp
  refine ⟨fun hm => (hG.1 hm).anti le_sup_left, fun v => (dg_mono le_sup_left v).trans (hG.2.1 v),
    fun v hv => hL v hv ▸ hG.2.2.1 v hv, ?_, ?_⟩
  · have := hG.2.2.2.1
    rwa [Finset.filter_congr (fun v hv => by rw [hL v hv])] at this
  · intro x y hx hy
    have hxj := not_reach_of_Fn hx hj hdj
    have hxi := not_reach_of_Fn hx hi hdi
    have hyj := not_reach_of_Fn hy hj hdj
    have hyi := not_reach_of_Fn hy hi hdi
    have := hG.2.2.2.2 x y ((Fn_sup_of_not hji hn hxj hxi).2 hx) ((Fn_sup_of_not hji hn hyj hyi).2 hy)
    exact (reach_sup_of_not hxj hxi y).1 this

theorem edge_sim (m : Mode) {ok : Prop} (hok : ok) (hS : Struct I L H) (hG : Good I L H m)
    (hj : j ∈ I ∧ j ∉ L) (hi : i ∈ I ∧ i ∉ L) (hji : j ≠ i) (hn : ¬H.Adj j i) :
    edgeSub m ok j i (abs I L H) =
      if Good I L (H ⊔ edge j i) m then some (abs I L (H ⊔ edge j i)) else none := by
  have hdg := dg_sup_edge hji hn
  have dj : (abs I L H).deg j = dg H j := if_pos hj
  have di : (abs I L H).deg i = dg H i := if_pos hi
  have hdgj : dg (H ⊔ edge j i) j = dg H j + 1 := by rw [hdg]; simp [hji]
  have hdgi : dg (H ⊔ edge j i) i = dg H i + 1 := by rw [hdg]; simp [Ne.symm hji]
  have hdgo : ∀ v, v ≠ j → v ≠ i → dg (H ⊔ edge j i) v = dg H v := fun v h1 h2 => by
    rw [hdg, if_neg h1, if_neg h2]; simp
  unfold edgeSub
  by_cases hlt : (abs I L H).deg j < 2 ∧ (abs I L H).deg i < 2
  swap
  · rw [if_neg hlt, if_neg]
    intro hG'
    apply hlt
    have h1 := hG'.2.1 j
    have h2 := hG'.2.1 i
    rw [hdgj] at h1
    rw [hdgi] at h2
    rw [dj, di]
    omega
  rw [if_pos hlt]
  rw [dj, di] at hlt
  have hdj : dg H j ≤ 1 := by omega
  have hdi : dg H i ≤ 1 := by omega
  have hRji : H.Reachable j i → (abs I L H).R j i := fun h =>
    ⟨hj, hi, by have := dg_pos_of_reachable h.symm (Ne.symm hji); omega,
      by have := dg_pos_of_reachable h hji; omega, h⟩
  by_cases hcyc : m = .path ∧ (abs I L H).R j i
  · rw [if_pos hcyc, if_neg]
    rintro ⟨hac, -⟩
    exact not_isAcyclic_sup_edge hji hn hcyc.2.2.2.2.2 (hac hcyc.1)
  rw [if_neg hcyc]
  -- notation for the rest of the proof
  set H' := H ⊔ edge j i with hH'
  set s := abs I L H with hs
  have hij' : H'.Adj i j := by rw [hH', sup_adj, edge_adj]; exact Or.inr ⟨Or.inr ⟨rfl, rfl⟩, Ne.symm hji⟩
  have hS' : Struct I L H' := edge_struct hS hj.1 hi.1
  have hdeg' : ∀ x, (abs I L H').deg x = (if x ∈ I ∧ x ∉ L then dg H' x else 0) := fun x => rfl
  have bump_eq : ∀ x, bump s j i x = (abs I L H').deg x := by
    intro x
    unfold bump
    rw [hdeg']
    by_cases hx : x ∈ I ∧ x ∉ L
    · rw [if_pos hx, hdg, hs, show (abs I L H).deg x = dg H x from if_pos hx]
      split_ifs <;> rfl
    · have hxj : x ≠ j := fun h => hx (h ▸ hj)
      have hxi : x ≠ i := fun h => hx (h ▸ hi)
      rw [if_neg hx, if_neg hxj, if_neg hxi, hs, show (abs I L H).deg x = 0 from if_neg hx]
  have bump1 : ∀ x, bump s j i x = 1 ↔ (x ∈ I ∧ x ∉ L) ∧ dg H' x = 1 := by
    intro x
    rw [bump_eq, hdeg']
    by_cases hx : x ∈ I ∧ x ∉ L
    · rw [if_pos hx]; exact ⟨fun h => ⟨hx, h⟩, fun h => h.2⟩
    · rw [if_neg hx]; exact ⟨fun h => absurd h (by omega), fun h => absurd h.1 hx⟩
  -- a member after the edge has degree 1 before, unless it is `j` or `i`
  have memb : ∀ x, (x ∈ I ∧ x ∉ L) → dg H' x = 1 → x = j ∨ x = i ∨ dg H x = 1 := by
    intro x _ h
    by_cases h1 : x = j
    · exact Or.inl h1
    by_cases h2 : x = i
    · exact Or.inr (Or.inl h2)
    exact Or.inr (Or.inr (by rw [← hdgo x h1 h2]; exact h))
  have inM_to : ∀ x, inM s j i x → H'.Reachable x j := by
    rintro x (rfl | rfl | h | h)
    · exact Reachable.rfl
    · exact hij'.reachable
    · exact h.2.2.2.2.mono le_sup_left
    · exact (h.2.2.2.2.mono le_sup_left).trans hij'.reachable
  have to_inM : ∀ x, (x ∈ I ∧ x ∉ L) → (x = j ∨ x = i ∨ dg H x = 1) → H'.Reachable x j →
      inM s j i x := by
    intro x hx hxd hr
    rcases hxd with h | h | hxd
    · exact Or.inl h
    · exact Or.inr (Or.inl h)
    by_cases h1 : x = j
    · exact Or.inl h1
    by_cases h2 : x = i
    · exact Or.inr (Or.inl h2)
    rcases (reachable_sup_edge_of_left.1 hr) with h | h
    · exact Or.inr (Or.inr (Or.inl ⟨hx, hj, hxd, by have := dg_pos_of_reachable h h1; omega, h⟩))
    · exact Or.inr (Or.inr (Or.inr ⟨hx, hi, hxd, by have := dg_pos_of_reachable h h2; omega, h⟩))
  -- the new partition is the components of `H'`
  have hR : ∀ x y, (bump s j i x = 1 ∧ bump s j i y = 1 ∧
      (s.R x y ∨ (inM s j i x ∧ inM s j i y))) ↔ (abs I L H').R x y := by
    intro x y
    show _ ↔ (x ∈ I ∧ x ∉ L) ∧ (y ∈ I ∧ y ∉ L) ∧ dg H' x = 1 ∧ dg H' y = 1 ∧ H'.Reachable x y
    rw [bump1, bump1]
    constructor
    · rintro ⟨⟨hx, hdx⟩, ⟨hy, hdy⟩, h | ⟨h1, h2⟩⟩
      · exact ⟨hx, hy, hdx, hdy, h.2.2.2.2.mono le_sup_left⟩
      · exact ⟨hx, hy, hdx, hdy, (inM_to x h1).trans (inM_to y h2).symm⟩
    · rintro ⟨hx, hy, hdx, hdy, hr⟩
      refine ⟨⟨hx, hdx⟩, ⟨hy, hdy⟩, ?_⟩
      by_cases hxj : H'.Reachable x j
      · exact Or.inr ⟨to_inM x hx (memb x hx hdx) hxj, to_inM y hy (memb y hy hdy) (hr.symm.trans hxj)⟩
      · have h1 : ¬H.Reachable x j := fun h => hxj (h.mono le_sup_left)
        have h2 : ¬H.Reachable x i := fun h => hxj ((h.mono le_sup_left).trans hij'.reachable)
        have hxj' : x ≠ j := by rintro rfl; exact hxj Reachable.rfl
        have hxi' : x ≠ i := by rintro rfl; exact hxj hij'.reachable
        have hyj' : y ≠ j := by rintro rfl; exact hxj hr
        have hyi' : y ≠ i := by rintro rfl; exact hxj (hr.trans hij'.reachable)
        refine Or.inl ⟨hx, hy, ?_, ?_, (reach_sup_of_not h1 h2 y).1 hr⟩
        · rw [← hdgo x hxj' hxi']; exact hdx
        · rw [← hdgo y hyj' hyi']; exact hdy
  -- firing the close event = the component of `j` in `H'` is finished
  have hfire : ((s.deg j = 1 ∨ s.deg i = 1) ∧ ∀ x, inM s j i x → bump s j i x ≠ 1) ↔
      Fn I L H' j := by
    rw [show s.deg j = dg H j from dj, show s.deg i = dg H i from di]
    constructor
    · rintro ⟨-, hall⟩
      refine ⟨hj.1, fun w hw ⟨hwI, hwL, hwd⟩ => ?_⟩
      have hpos : 0 < dg H' w := by
        by_cases hwj : w = j
        · subst hwj; rw [hdgj]; omega
        · exact dg_pos_of_reachable hw (Ne.symm hwj)
      have hw1 : dg H' w = 1 := by omega
      exact hall w (to_inM w ⟨hwI, hwL⟩ (memb w ⟨hwI, hwL⟩ hw1) hw.symm)
        ((bump1 w).2 ⟨⟨hwI, hwL⟩, hw1⟩)
    · intro hF
      refine ⟨?_, fun x hx hb => ?_⟩
      · by_contra hc
        push_neg at hc
        have h0 : dg H j = 0 := by omega
        exact hF.2 j Reachable.rfl ⟨hj.1, hj.2, by rw [hdgj]; omega⟩
      · obtain ⟨hxF, hxd⟩ := (bump1 x).1 hb
        exact hF.2 x (inM_to x hx).symm ⟨hxF.1, hxF.2, by omega⟩
  have hFn : ∀ x, Fn I L H' x ↔ Fn I L H x ∨ (H'.Reachable x j ∧ Fn I L H' j) := by
    intro x
    by_cases hxj : H'.Reachable x j
    · have hnot : ¬Fn I L H x := fun h => by
        rcases reachable_sup_edge_of_left.1 hxj with h' | h'
        · exact not_reach_of_Fn h hj hdj h'
        · exact not_reach_of_Fn h hi hdi h'
      simp only [hnot, hxj, true_and, false_or]
      unfold Fn
      have hxI : x ∈ I := hS'.mem_of_reach hxj.symm hj.1
      refine ⟨fun ⟨_, h⟩ => ⟨hj.1, fun w hw => h w (hxj.trans hw)⟩,
        fun ⟨_, h⟩ => ⟨hxI, fun w hw => h w (hxj.symm.trans hw)⟩⟩
    · have h1 : ¬H.Reachable x j := fun h => hxj (h.mono le_sup_left)
      have h2 : ¬H.Reachable x i := fun h => hxj ((h.mono le_sup_left).trans hij'.reachable)
      simp only [hxj, false_and, or_false]
      exact Fn_sup_of_not hji hn h1 h2
  have hL : ∀ v ∈ L, dg H' v = dg H v := fun v hv =>
    hdgo v (fun h => hj.2 (h ▸ hv)) (fun h => hi.2 (h ▸ hv))
  have hends : (L.filter fun v => dg H' v = 1) = L.filter fun v => dg H v = 1 :=
    Finset.filter_congr fun v hv => by rw [hL v hv]
  -- `Good` after the edge
  have hGood : Good I L H' m ↔
      ¬(((s.deg j = 1 ∨ s.deg i = 1) ∧ ∀ x, inM s j i x → bump s j i x ≠ 1) ∧ ∃ x, Fn I L H x) := by
    rw [hfire]
    have hac : m = .path → H'.IsAcyclic := by
      intro hm
      have hnr : ¬H.Reachable j i := fun h => hcyc ⟨hm, hRji h⟩
      exact (isAcyclic_add_edge_iff_of_not_reachable j i hnr).2 (hG.1 hm)
    have hdeg : ∀ v, dg H' v ≤ 2 := by
      intro v
      by_cases h1 : v = j
      · subst h1; rw [hdgj]; omega
      by_cases h2 : v = i
      · subst h2; rw [hdgi]; omega
      rw [hdgo v h1 h2]; exact hG.2.1 v
    have hlv : ∀ v ∈ L, leaveReq m (dg H' v) := fun v hv => by rw [hL v hv]; exact hG.2.2.1 v hv
    have hcard : (L.filter fun v => dg H' v = 1).card ≤ 2 := by rw [hends]; exact hG.2.2.2.1
    constructor
    · rintro ⟨-, -, -, -, hpw⟩ ⟨hFj, x, hx⟩
      have := hpw x j ((hFn x).2 (Or.inl hx)) hFj
      rcases reachable_sup_edge_of_left.1 this with h | h
      · exact not_reach_of_Fn hx hj hdj h
      · exact not_reach_of_Fn hx hi hdi h
    · intro hno
      refine ⟨hac, hdeg, hlv, hcard, fun x y hx hy => ?_⟩
      rcases (hFn x).1 hx with hx | ⟨hxr, hFj⟩ <;> rcases (hFn y).1 hy with hy | ⟨hyr, hFj'⟩
      · exact (hG.2.2.2.2 x y hx hy).mono le_sup_left
      · exact absurd ⟨hFj', x, hx⟩ hno
      · exact absurd ⟨hFj, y, hy⟩ hno
      · exact hxr.trans hyr.symm
  refine fireClose_eq (P := ∃ x, Fn I L H x) (P' := ∃ x, Fn I L H' x) hok ?_ ?_ hGood ?_ ?_
  · rw [hs]; rfl
  · ext x
    · exact (bump_eq x).symm
    · exact (hR _ _).symm
    · show (L.filter fun v => dg H' v = 1).card = (L.filter fun v => dg H v = 1).card
      rw [hends]
    · rfl
  · intro hf
    exact ⟨j, hfire.1 hf⟩
  · intro hf
    constructor
    · rintro ⟨x, hx⟩
      rcases (hFn x).1 hx with h | ⟨-, h⟩
      · exact ⟨x, h⟩
      · exact absurd (hfire.2 h) hf
    · rintro ⟨x, hx⟩
      exact ⟨x, (hFn x).2 (Or.inl hx)⟩

end edge

/-! ## Leave -/

section leave
variable {I L : Finset (Fin n)} {H : SimpleGraph (Fin n)} {v : Fin n}

theorem leave_struct (hS : Struct I L H) (hv : v ∈ I) : Struct I (insert v L) H :=
  ⟨insert_subset hv hS.sub, hS.edges⟩

theorem Fn_insert_of_Fn {x : Fin n} (h : Fn I L H x) : Fn I (insert v L) H x :=
  ⟨h.1, fun w hw ⟨hwI, hwL, hwd⟩ => h.2 w hw ⟨hwI, fun h' => hwL (mem_insert_of_mem h'), hwd⟩⟩

theorem good_of_leave (m : Mode) (hG : Good I (insert v L) H m) : Good I L H m :=
  ⟨hG.1, hG.2.1, fun u hu => hG.2.2.1 u (mem_insert_of_mem hu),
    (card_le_card (filter_subset_filter _ (subset_insert _ _))).trans hG.2.2.2.1,
    fun x y hx hy => hG.2.2.2.2 x y (Fn_insert_of_Fn hx) (Fn_insert_of_Fn hy)⟩

theorem leave_sim (m : Mode) {ok : Prop} (hok : ok) (hS : Struct I L H) (hG : Good I L H m)
    (hv : v ∈ I ∧ v ∉ L) :
    leaveSub m ok v (abs I L H) =
      if Good I (insert v L) H m then some (abs I (insert v L) H) else none := by
  have dv : (abs I L H).deg v = dg H v := if_pos hv
  unfold leaveSub
  rw [dv]
  by_cases hreq : leaveReq m (dg H v)
  swap
  · rw [if_neg hreq, if_neg]
    exact fun h => hreq (h.2.2.1 v (mem_insert_self _ _))
  rw [if_pos hreq]
  -- the new count of ends
  have hpath : (if m = .path ∧ dg H v = 1 then 1 else 0) = (if dg H v = 1 then 1 else 0) := by
    cases m with
    | path => simp
    | cycle =>
      have : dg H v = 2 := hreq
      simp [this]
  have hcount : (abs I L H).ends + (if m = .path ∧ dg H v = 1 then 1 else 0) =
      ((insert v L).filter fun u => dg H u = 1).card := by
    rw [hpath, filter_insert]
    show (L.filter fun u => dg H u = 1).card + _ = _
    by_cases h1 : dg H v = 1
    · rw [if_pos h1, if_pos h1, card_insert_of_notMem (fun h => hv.2 (mem_filter.1 h).1)]
    · rw [if_neg h1, if_neg h1]; rfl
  rw [hcount]
  by_cases hle : ((insert v L).filter fun u => dg H u = 1).card ≤ 2
  swap
  · rw [if_neg hle, if_neg]
    exact fun h => hle h.2.2.2.1
  rw [if_pos hle]
  set s := abs I L H with hs
  -- the close event: `v` was the last member of its block
  have hfire : (dg H v = 1 ∧ ∀ x, s.R v x → x = v) ↔ dg H v = 1 ∧ Fn I (insert v L) H v := by
    refine and_congr_right fun h1 => ?_
    constructor
    · intro hall
      refine ⟨hv.1, fun w hw ⟨hwI, hwL, hwd⟩ => ?_⟩
      have hwv : w ≠ v := fun h => hwL (h ▸ mem_insert_self _ _)
      have hpos := dg_pos_of_reachable hw (Ne.symm hwv)
      exact hwv (hall w ⟨hv, ⟨hwI, fun h => hwL (mem_insert_of_mem h)⟩, h1, by omega, hw⟩)
    · intro hF x hx
      by_contra hxv
      exact hF.2 x hx.2.2.2.2 ⟨hx.2.1.1, by
        rw [mem_insert]; rintro (h | h); exact hxv h; exact hx.2.1.2 h, by have := hx.2.2.2.1; omega⟩
  have hFn : ∀ x, Fn I (insert v L) H x ↔
      Fn I L H x ∨ (H.Reachable x v ∧ dg H v = 1 ∧ Fn I (insert v L) H v) := by
    intro x
    by_cases hxv : H.Reachable x v
    · have hxI : x ∈ I := hS.mem_of_reach hxv.symm hv.1
      have heq : Fn I (insert v L) H x ↔ Fn I (insert v L) H v :=
        ⟨fun ⟨_, h⟩ => ⟨hv.1, fun w hw => h w (hxv.trans hw)⟩,
          fun ⟨_, h⟩ => ⟨hxI, fun w hw => h w (hxv.symm.trans hw)⟩⟩
      by_cases h1 : dg H v = 1
      · have hnot : ¬Fn I L H x := fun h => not_reach_of_Fn h hv (by omega) hxv
        simp only [hnot, hxv, h1, true_and, false_or]
        exact heq
      · simp only [hxv, h1, false_and, and_false, or_false]
        constructor
        · rintro ⟨_, h⟩
          refine ⟨hxI, fun w hw ⟨hwI, hwL, hwd⟩ => h w hw ⟨hwI, ?_, hwd⟩⟩
          intro hmem
          rcases mem_insert.1 hmem with hwv | h'
          · have h0 : dg H v = 0 := by rw [hwv] at hwd; omega
            rw [h0] at hreq
            cases m <;> simp [leaveReq] at hreq
          · exact hwL h'
        · exact Fn_insert_of_Fn
    · simp only [hxv, false_and, or_false]
      constructor
      · rintro ⟨hxI, h⟩
        refine ⟨hxI, fun w hw ⟨hwI, hwL, hwd⟩ => h w hw ⟨hwI, ?_, hwd⟩⟩
        rw [mem_insert]
        rintro (rfl | h')
        · exact hxv hw
        · exact hwL h'
      · exact Fn_insert_of_Fn
  have hGood : Good I (insert v L) H m ↔
      ¬((dg H v = 1 ∧ ∀ x, s.R v x → x = v) ∧ ∃ x, Fn I L H x) := by
    rw [hfire]
    have hlv : ∀ u ∈ insert v L, leaveReq m (dg H u) := by
      intro u hu
      rcases mem_insert.1 hu with rfl | hu
      · exact hreq
      · exact hG.2.2.1 u hu
    constructor
    · rintro ⟨-, -, -, -, hpw⟩ ⟨⟨h1, hFv⟩, x, hx⟩
      exact not_reach_of_Fn hx hv (by omega) (hpw x v (Fn_insert_of_Fn hx) hFv)
    · intro hno
      refine ⟨hG.1, hG.2.1, hlv, hle, fun x y hx hy => ?_⟩
      rcases (hFn x).1 hx with hx | ⟨hxr, h1, hFv⟩ <;> rcases (hFn y).1 hy with hy | ⟨hyr, h1', hFv'⟩
      · exact hG.2.2.2.2 x y hx hy
      · exact absurd ⟨⟨h1', hFv'⟩, x, hx⟩ hno
      · exact absurd ⟨⟨h1, hFv⟩, y, hy⟩ hno
      · exact hxr.trans hyr.symm
  refine fireClose_eq (P := ∃ x, Fn I L H x) (P' := ∃ x, Fn I (insert v L) H x) hok ?_ ?_ hGood ?_ ?_
  · rw [hs]; rfl
  · ext x
    · show (if x ∈ I ∧ x ∉ insert v L then dg H x else 0) = Function.update s.deg v 0 x
      rw [Function.update_apply]
      by_cases hxv : x = v
      · rw [if_pos hxv, if_neg (fun h => h.2 (hxv ▸ mem_insert_self _ _))]
      · rw [if_neg hxv, hs]
        show _ = (if x ∈ I ∧ x ∉ L then dg H x else 0)
        simp [mem_insert, hxv]
    · rename_i y
      show (x ∈ I ∧ x ∉ insert v L) ∧ (y ∈ I ∧ y ∉ insert v L) ∧ dg H x = 1 ∧ dg H y = 1 ∧
          H.Reachable x y ↔ (s.R x y ∧ x ≠ v ∧ y ≠ v)
      rw [hs]
      show _ ↔ ((x ∈ I ∧ x ∉ L) ∧ (y ∈ I ∧ y ∉ L) ∧ dg H x = 1 ∧ dg H y = 1 ∧ H.Reachable x y) ∧
        x ≠ v ∧ y ≠ v
      simp only [mem_insert, not_or]
      tauto
    · rfl
    · rfl
  · rintro hf
    exact ⟨v, (hfire.1 hf).2⟩
  · intro hf
    constructor
    · rintro ⟨x, hx⟩
      rcases (hFn x).1 hx with h | ⟨-, h1, h⟩
      · exact ⟨x, h⟩
      · exact absurd (hfire.2 ⟨h1, h⟩) hf
    · rintro ⟨x, hx⟩
      exact ⟨x, Fn_insert_of_Fn hx⟩

end leave

end FDP.Ham
