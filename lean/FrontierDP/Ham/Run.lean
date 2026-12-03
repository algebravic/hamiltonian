module
public import FrontierDP.Ham.Sim

/-!
# The whole run (relaxed machine)

For an edge set `X ≤ G`, the time after `k` steps is

* `Itime k` = the vertices `< k` (introduced),
* `Ltime G k` = the vertices `< k` all of whose neighbours are `< k` (left),
* `pre X k` = the edges of `X` with both ends `< k` (chosen so far).

`run_sim`: the relaxed machine, fed the back-edge choices of `X`, ends in
`abs univ univ X` if `Good univ univ X`, and in ⊥ otherwise.

`accept_path_iff` / `accept_cycle_iff` (lemmas `path-shape`, `cycle-shape`, obligation O6):
acceptance at the end means `X` is a spanning tree of maximum degree ≤ 2 (a Hamiltonian
path; `n ≥ 2`), resp. a connected 2-regular spanning subgraph (a Hamiltonian cycle).
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Ham
open SimpleGraph Finset

variable {n : ℕ}

/-! ## Folds over the edges and the leavers of one step -/

/-- Add the edges `(j, i)`, `j ∈ js`, one at a time. -/
def addEdges (i : Fin n) : SimpleGraph (Fin n) → List (Fin n) → SimpleGraph (Fin n)
  | H, [] => H
  | H, j :: js => addEdges i (H ⊔ edge j i) js

theorem addEdges_adj (i : Fin n) (js : List (Fin n)) (H : SimpleGraph (Fin n)) (u v : Fin n) :
    (addEdges i H js).Adj u v ↔
      H.Adj u v ∨ ∃ j ∈ js, (u = j ∧ v = i ∨ u = i ∧ v = j) ∧ u ≠ v := by
  induction js generalizing H with
  | nil => simp [addEdges]
  | cons j js ih =>
    simp only [addEdges, ih, sup_adj, edge_adj, List.mem_cons]
    constructor
    · rintro ((h | h) | ⟨j', hj', h⟩)
      · exact Or.inl h
      · exact Or.inr ⟨j, Or.inl rfl, h⟩
      · exact Or.inr ⟨j', Or.inr hj', h⟩
    · rintro (h | ⟨j', rfl | hj', h⟩)
      · exact Or.inl (Or.inl h)
      · exact Or.inl (Or.inr h)
      · exact Or.inr ⟨j', hj', h⟩

section folds
variable {I L : Finset (Fin n)}

theorem good_of_addEdges (m : Mode) (i : Fin n) (hi : i ∈ I ∧ i ∉ L) :
    ∀ (js : List (Fin n)) (H : SimpleGraph (Fin n)), js.Nodup →
      (∀ j ∈ js, (j ∈ I ∧ j ∉ L) ∧ j ≠ i ∧ ¬H.Adj j i) →
      Good I L (addEdges i H js) m → Good I L H m
  | [], H, _, _, h => h
  | j :: js, H, hnd, hjs, h => by
    have hj := hjs j (List.mem_cons_self ..)
    have hnd' := List.nodup_cons.1 hnd
    refine good_of_edge m hj.1 hi hj.2.1 hj.2.2 (good_of_addEdges m i hi js _ hnd'.2 ?_ h)
    intro j' hj'
    obtain ⟨h1, h2, h3⟩ := hjs j' (List.mem_cons_of_mem _ hj')
    refine ⟨h1, h2, fun hadj => ?_⟩
    rw [sup_adj, edge_adj] at hadj
    rcases hadj with h | ⟨⟨rfl, -⟩ | ⟨rfl, -⟩, -⟩
    · exact h3 h
    · exact hnd'.1 hj'
    · exact h2 rfl

theorem edges_fold (m : Mode) {ok : Prop} (hok : ok) (i : Fin n) (hi : i ∈ I ∧ i ∉ L) :
    ∀ (js : List (Fin n)) (H : SimpleGraph (Fin n)), js.Nodup →
      (∀ j ∈ js, (j ∈ I ∧ j ∉ L) ∧ j ≠ i ∧ ¬H.Adj j i) → Struct I L H → Good I L H m →
      js.foldlM (fun s j => edgeSub m ok j i s) (abs I L H) =
        if Good I L (addEdges i H js) m then some (abs I L (addEdges i H js)) else none
  | [], H, _, _, _, hG => by
    show some (abs I L H) = if Good I L H m then some (abs I L H) else none
    rw [if_pos hG]
  | j :: js, H, hnd, hjs, hS, hG => by
    have hj := hjs j (List.mem_cons_self ..)
    have hnd' := List.nodup_cons.1 hnd
    have hjs' : ∀ j' ∈ js, (j' ∈ I ∧ j' ∉ L) ∧ j' ≠ i ∧ ¬(H ⊔ edge j i).Adj j' i := by
      intro j' hj'
      obtain ⟨h1, h2, h3⟩ := hjs j' (List.mem_cons_of_mem _ hj')
      refine ⟨h1, h2, fun hadj => ?_⟩
      rw [sup_adj, edge_adj] at hadj
      rcases hadj with h | ⟨⟨rfl, -⟩ | ⟨rfl, -⟩, -⟩
      · exact h3 h
      · exact hnd'.1 hj'
      · exact h2 rfl
    rw [List.foldlM_cons, edge_sim m hok hS hG hj.1 hi hj.2.1 hj.2.2]
    by_cases hG' : Good I L (H ⊔ edge j i) m
    · rw [if_pos hG']
      exact edges_fold m hok i hi js _ hnd'.2 hjs' (edge_struct hS hj.1.1 hi.1) hG'
    · rw [if_neg hG', if_neg]
      · rfl
      · exact fun h => hG' (good_of_addEdges m i hi js _ hnd'.2 hjs' h)

/-- Let the vertices `vs` leave one at a time. -/
def addLeaves : Finset (Fin n) → List (Fin n) → Finset (Fin n)
  | L, [] => L
  | L, v :: vs => addLeaves (insert v L) vs

theorem mem_addLeaves (L : Finset (Fin n)) (vs : List (Fin n)) (x : Fin n) :
    x ∈ addLeaves L vs ↔ x ∈ L ∨ x ∈ vs := by
  induction vs generalizing L with
  | nil => simp [addLeaves]
  | cons v vs ih =>
    simp only [addLeaves, ih, mem_insert, List.mem_cons]
    tauto

theorem good_of_addLeaves (m : Mode) (H : SimpleGraph (Fin n)) :
    ∀ (vs : List (Fin n)) (L : Finset (Fin n)), Good I (addLeaves L vs) H m → Good I L H m
  | [], _, h => h
  | _ :: vs, L, h => good_of_leave m (good_of_addLeaves m H vs _ h)

theorem leaves_fold (m : Mode) {ok : Prop} (hok : ok) (H : SimpleGraph (Fin n)) :
    ∀ (vs : List (Fin n)) (L : Finset (Fin n)), vs.Nodup → (∀ v ∈ vs, v ∈ I ∧ v ∉ L) →
      Struct I L H → Good I L H m →
      vs.foldlM (fun s v => leaveSub m ok v s) (abs I L H) =
        if Good I (addLeaves L vs) H m then some (abs I (addLeaves L vs) H) else none
  | [], L, _, _, _, hG => by
    show some (abs I L H) = if Good I L H m then some (abs I L H) else none
    rw [if_pos hG]
  | v :: vs, L, hnd, hvs, hS, hG => by
    have hv := hvs v (List.mem_cons_self ..)
    have hnd' := List.nodup_cons.1 hnd
    have hvs' : ∀ u ∈ vs, u ∈ I ∧ u ∉ insert v L := by
      intro u hu
      obtain ⟨h1, h2⟩ := hvs u (List.mem_cons_of_mem _ hu)
      refine ⟨h1, fun h => ?_⟩
      rcases mem_insert.1 h with rfl | h
      · exact hnd'.1 hu
      · exact h2 h
    rw [List.foldlM_cons, leave_sim m hok hS hG hv]
    by_cases hG' : Good I (insert v L) H m
    · rw [if_pos hG']
      exact leaves_fold m hok H vs _ hnd'.2 hvs' (leave_struct hS hv.1) hG'
    · rw [if_neg hG', if_neg]
      · rfl
      · exact fun h => hG' (good_of_addLeaves m H vs _ h)

end folds

/-! ## Times -/

variable (G : SimpleGraph (Fin n))

/-- Introduced after `k` steps. -/
def Itime (k : ℕ) : Finset (Fin n) := univ.filter fun v => v.val < k

/-- Left after `k` steps. -/
def Ltime (k : ℕ) : Finset (Fin n) := univ.filter fun v => v.val < k ∧ ∀ w, G.Adj v w → w.val < k

/-- The edges of `X` chosen in the first `k` steps. -/
def pre (X : SimpleGraph (Fin n)) (k : ℕ) : SimpleGraph (Fin n) where
  Adj u v := X.Adj u v ∧ u.val < k ∧ v.val < k
  symm := ⟨fun _ _ ⟨h, h1, h2⟩ => ⟨h.symm, h2, h1⟩⟩
  loopless := ⟨fun _ ⟨h, _⟩ => X.irrefl h⟩

variable {G}

theorem struct_time (X : SimpleGraph (Fin n)) (k : ℕ) :
    Struct (Itime k) (Ltime G k) (pre X k) :=
  ⟨fun v hv => by simp only [Ltime, Itime, mem_filter, mem_univ, true_and] at hv ⊢; exact hv.1,
    fun u v h => by simp only [Itime, mem_filter, mem_univ, true_and]; exact h.2.1⟩

theorem Itime_insert (i : Fin n) : insert i (Itime i.val) = Itime (n := n) (i.val + 1) := by
  ext v; simp only [Itime, mem_insert, mem_filter, mem_univ, true_and]
  constructor
  · rintro (rfl | h) <;> omega
  · intro h
    rcases Nat.lt_succ_iff_lt_or_eq.1 h with h | h
    · exact Or.inr h
    · exact Or.inl (Fin.ext h)

theorem not_mem_Itime (i : Fin n) : i ∉ Itime (n := n) i.val := by simp [Itime]

theorem mem_frontier_self (i : Fin n) : i ∈ Itime (i.val + 1) ∧ i ∉ Ltime G i.val := by
  simp [Itime, Ltime]

/-- The chosen back edges of `i`, in increasing order. -/
abbrev jsOf (X : SimpleGraph (Fin n)) (i : Fin n) : List (Fin n) :=
  ((back G i).filter (X.Adj · i)).sort (· ≤ ·)

theorem mem_jsOf {X : SimpleGraph (Fin n)} (hX : X ≤ G) (i j : Fin n) :
    j ∈ jsOf (G := G) X i ↔ j < i ∧ X.Adj j i := by
  rw [mem_sort]
  simp only [back, mem_filter, mem_univ, true_and]
  exact ⟨fun h => ⟨h.1.1, h.2⟩, fun h => ⟨⟨h.1, hX h.2⟩, h.2⟩⟩

theorem jsOf_ok {X : SimpleGraph (Fin n)} (hX : X ≤ G) (i : Fin n) :
    ∀ j ∈ jsOf (G := G) X i, (j ∈ Itime (i.val + 1) ∧ j ∉ Ltime G i.val) ∧ j ≠ i ∧
      ¬(pre X i.val).Adj j i := by
  intro j hj
  obtain ⟨hlt, hadj⟩ := (mem_jsOf hX i j).1 hj
  have := Fin.lt_def.1 hlt
  refine ⟨⟨?_, ?_⟩, ne_of_lt hlt, fun h => by have := h.2.2; omega⟩
  · simp only [Itime, mem_filter, mem_univ, true_and]; omega
  · simp only [Ltime, mem_filter, mem_univ, true_and, not_and, not_forall]
    exact fun _ => ⟨i, hX hadj, by omega⟩

theorem addEdges_pre {X : SimpleGraph (Fin n)} (hX : X ≤ G) (i : Fin n) :
    addEdges i (pre X i.val) (jsOf (G := G) X i) = pre X (i.val + 1) := by
  ext u v
  rw [addEdges_adj]
  simp only [pre]
  constructor
  · rintro (⟨h, hu, hv⟩ | ⟨j, hj, h, hne⟩)
    · exact ⟨h, by omega, by omega⟩
    · obtain ⟨hlt, hadj⟩ := (mem_jsOf hX i j).1 hj
      have := Fin.lt_def.1 hlt
      rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
      · exact ⟨hadj, by omega, by omega⟩
      · exact ⟨hadj.symm, by omega, by omega⟩
  · rintro ⟨h, hu, hv⟩
    have hne : u ≠ v := X.ne_of_adj h
    by_cases hu' : u.val < i.val
    · by_cases hv' : v.val < i.val
      · exact Or.inl ⟨h, hu', hv'⟩
      · have hvi : v = i := Fin.ext (by omega)
        subst hvi
        exact Or.inr ⟨u, (mem_jsOf hX _ u).2 ⟨Fin.lt_def.2 hu', h⟩, Or.inl ⟨rfl, rfl⟩, hne⟩
    · have hui : u = i := Fin.ext (by omega)
      subst hui
      have hv' : v.val < u.val := by
        rcases Nat.lt_or_ge v.val u.val with h' | h'
        · exact h'
        · exact absurd (Fin.ext (by omega) : v = u) (Ne.symm hne)
      exact Or.inr ⟨v, (mem_jsOf hX _ v).2 ⟨Fin.lt_def.2 hv', h.symm⟩, Or.inr ⟨rfl, rfl⟩, hne⟩

/-- The leavers of `i`, in increasing order. -/
abbrev vsOf (i : Fin n) : List (Fin n) := (leavers G i).sort (· ≤ ·)

theorem vsOf_ok (i : Fin n) : ∀ v ∈ vsOf (G := G) i, v ∈ Itime (i.val + 1) ∧ v ∉ Ltime G i.val := by
  intro v hv
  rw [mem_sort] at hv
  simp only [leavers, mem_filter, mem_univ, true_and] at hv
  obtain ⟨hle, -, hor⟩ := hv
  refine ⟨by simp only [Itime, mem_filter, mem_univ, true_and]; have := Fin.le_def.1 hle; omega, ?_⟩
  simp only [Ltime, mem_filter, mem_univ, true_and, not_and, not_forall]
  intro hvlt
  rcases hor with h | hadj
  · rw [h] at hvlt; exact absurd hvlt (lt_irrefl _)
  · exact ⟨i, hadj, by omega⟩

theorem addLeaves_L (i : Fin n) : addLeaves (Ltime G i.val) (vsOf (G := G) i) = Ltime G (i.val + 1) := by
  ext v
  rw [mem_addLeaves, mem_sort]
  simp only [Ltime, leavers, mem_filter, mem_univ, true_and]
  constructor
  · rintro (⟨h1, h2⟩ | ⟨h1, h2, -⟩)
    · exact ⟨by omega, fun w hw => by have := h2 w hw; omega⟩
    · exact ⟨by have := Fin.le_def.1 h1; omega, fun w hw => by have := Fin.le_def.1 (h2 w hw); omega⟩
  · rintro ⟨h1, h2⟩
    by_cases h : v.val < i.val ∧ ∀ w, G.Adj v w → w.val < i.val
    · exact Or.inl h
    · refine Or.inr ⟨Fin.le_def.2 (by omega), fun w hw => Fin.le_def.2 (by have := h2 w hw; omega), ?_⟩
      rw [not_and_or, not_forall] at h
      rcases h with h | ⟨w, hw⟩
      · exact Or.inl (Fin.ext (by omega))
      · rw [Classical.not_imp] at hw
        have := h2 w hw.1
        exact Or.inr (by rw [show i = w from Fin.ext (by omega)]; exact hw.1)

theorem struct_mid (X : SimpleGraph (Fin n)) (i : Fin n) (k : ℕ) (hk : k ≤ i.val + 1) :
    Struct (Itime (i.val + 1)) (Ltime G i.val) (pre X k) :=
  ⟨fun v hv => by
    simp only [Ltime, Itime, mem_filter, mem_univ, true_and] at hv ⊢
    have := hv.1; omega,
   fun u v h => by simp only [Itime, mem_filter, mem_univ, true_and]; have := h.2.1; omega⟩

theorem step_sim (m : Mode) (X : SimpleGraph (Fin n)) (hX : X ≤ G) (i : Fin n)
    (hG : Good (Itime i.val) (Ltime G i.val) (pre X i.val) m) :
    step G m false i (abs (Itime i.val) (Ltime G i.val) (pre X i.val))
        ((back G i).filter (X.Adj · i)) =
      if Good (Itime (i.val + 1)) (Ltime G (i.val + 1)) (pre X (i.val + 1)) m then
        some (abs (Itime (i.val + 1)) (Ltime G (i.val + 1)) (pre X (i.val + 1)))
      else none := by
  have hS0 := struct_time (G := G) X i.val
  have hG1 : Good (Itime (i.val + 1)) (Ltime G i.val) (pre X i.val) m := by
    rw [← Itime_insert]; exact (intro_good hS0 (not_mem_Itime i) m).2 hG
  unfold step
  simp only
  have hok : (True ∨ i.val + 1 = n) := Or.inl trivial
  rw [intro_sim hS0 (not_mem_Itime i), Option.bind_some, Itime_insert,
    edges_fold m hok i (mem_frontier_self i) (jsOf (G := G) X i) _ (sort_nodup _ _) (jsOf_ok hX i)
      (struct_mid X i i.val (by omega)) hG1,
    addEdges_pre hX]
  by_cases hG2 : Good (Itime (i.val + 1)) (Ltime G i.val) (pre X (i.val + 1)) m
  · rw [if_pos hG2, Option.bind_some,
      leaves_fold m hok _ (vsOf (G := G) i) _ (sort_nodup _ _) (vsOf_ok i) (struct_mid X i _ le_rfl) hG2,
      addLeaves_L]
  · rw [if_neg hG2, Option.bind_none, if_neg]
    intro h
    rw [← addLeaves_L] at h
    exact hG2 (good_of_addLeaves m _ (vsOf (G := G) i) _ h)

/-- `Good` only becomes false. -/
theorem good_step_mono (m : Mode) (X : SimpleGraph (Fin n)) (hX : X ≤ G) (i : Fin n)
    (h : Good (Itime (i.val + 1)) (Ltime G (i.val + 1)) (pre X (i.val + 1)) m) :
    Good (Itime i.val) (Ltime G i.val) (pre X i.val) m := by
  have hS0 := struct_time (G := G) X i.val
  rw [← intro_good hS0 (not_mem_Itime i) m, Itime_insert]
  refine good_of_addEdges m i (mem_frontier_self i) (jsOf (G := G) X i) _ (sort_nodup _ _) (jsOf_ok hX i) ?_
  rw [addEdges_pre hX]
  refine good_of_addLeaves m _ (vsOf (G := G) i) _ ?_
  rw [addLeaves_L]
  exact h

theorem good_mono (m : Mode) (X : SimpleGraph (Fin n)) (hX : X ≤ G) :
    ∀ d k, k + d ≤ n → Good (Itime (k + d)) (Ltime G (k + d)) (pre X (k + d)) m →
      Good (Itime k) (Ltime G k) (pre X k) m
  | 0, _, _, h => h
  | d + 1, k, hk, h => by
    have h' := good_mono m X hX d (k + 1) (by omega) (by rw [show k + 1 + d = k + (d + 1) by omega]; exact h)
    exact good_step_mono m X hX ⟨k, by omega⟩ h'

/-! ## The run -/

theorem choices_length (X : SimpleGraph (Fin n)) : (choices G X).length = n := by
  simp [choices]

theorem run_sim_aux (m : Mode) (X : SimpleGraph (Fin n)) (hX : X ≤ G) :
    ∀ d k, k + d = n → Good (Itime k) (Ltime G k) (pre X k) m →
      (machine G m false).run ((List.finRange n).drop k) ((choices G X).drop k)
          (abs (Itime k) (Ltime G k) (pre X k)) =
        if Good (Itime n) (Ltime G n) (pre X n) m then some (abs (Itime n) (Ltime G n) (pre X n))
        else none
  | 0, k, hk, hG => by
    obtain rfl : k = n := by omega
    rw [List.drop_of_length_le (by simp), List.drop_of_length_le (by rw [choices_length]),
      if_pos hG]
    rfl
  | d + 1, k, hk, hG => by
    have hkn : k < n := by omega
    have e1 : (List.finRange n).drop k = ⟨k, hkn⟩ :: (List.finRange n).drop (k + 1) := by
      rw [List.drop_eq_getElem_cons (by simp; omega)]
      simp
    have e2 : (choices G X).drop k =
        (back G ⟨k, hkn⟩).filter (X.Adj · ⟨k, hkn⟩) :: (choices G X).drop (k + 1) := by
      rw [List.drop_eq_getElem_cons (by rw [choices_length]; omega)]
      simp [choices]
    rw [e1, e2]
    simp only [Machine.run, machine]
    have := step_sim (G := G) m X hX ⟨k, hkn⟩ hG
    simp only at this
    rw [this]
    by_cases hG' : Good (Itime (k + 1)) (Ltime G (k + 1)) (pre X (k + 1)) m
    · rw [if_pos hG', Option.bind_some]
      exact run_sim_aux m X hX d (k + 1) (by omega) hG'
    · rw [if_neg hG', Option.bind_none, if_neg]
      intro hn
      exact hG' (good_mono m X hX d (k + 1) (by omega) (by rw [show k + 1 + d = n by omega]; exact hn))

theorem init_eq_abs (X : SimpleGraph (Fin n)) :
    (St.init : St n) = abs (Itime 0) (Ltime G 0) (pre X 0) := by
  ext
  · simp [abs, Itime, St.init]
  · simp [abs, Itime, St.init]
  · simp [abs, Ltime, St.init]
  · simp only [abs, St.init, Fn, Itime]
    rw [ind_neg]
    simp

theorem good_zero (m : Mode) (X : SimpleGraph (Fin n)) : Good (Itime 0) (Ltime G 0) (pre X 0) m := by
  have hbot : pre X 0 = ⊥ := by ext u v; simp [pre]
  refine ⟨fun _ => by rw [hbot]; exact isAcyclic_bot, fun v => ?_, fun v hv => by simp [Ltime] at hv,
    by simp [Ltime], fun x _ hx _ => by simp [Fn, Itime] at hx⟩
  rw [hbot]
  simp [dg]

theorem Itime_n : Itime (n := n) n = univ := by ext v; simp [Itime]
theorem Ltime_n : Ltime G n = univ := by ext v; simp [Ltime]
theorem pre_n (X : SimpleGraph (Fin n)) : pre X n = X := by ext u v; simp [pre]

/-- **The relaxed run of `X`**: ⊥ unless `Good`, and then the datum `abs univ univ X`. -/
theorem run_sim (m : Mode) (X : SimpleGraph (Fin n)) (hX : X ≤ G) :
    (machine G m false).run (List.finRange n) (choices G X) St.init =
      if Good univ univ X m then some (abs univ univ X) else none := by
  have := run_sim_aux m X hX n 0 (by omega) (good_zero m X)
  simp only [List.drop_zero] at this
  rw [init_eq_abs X, this, Itime_n, Ltime_n, pre_n]

/-! ## Acceptance (O6) -/

theorem Fn_univ (X : SimpleGraph (Fin n)) (x : Fin n) : Fn univ univ X x := by
  simp [Fn]

/-- **path-shape**: for `n ≥ 2`, the relaxed run of `X` is accepted iff `X` is a spanning
tree with all degrees ≤ 2, i.e. a Hamiltonian path. -/
theorem accept_path_iff (hn : 2 ≤ n) (X : SimpleGraph (Fin n)) :
    (Good univ univ X .path ∧ accept .path (abs univ univ X)) ↔
      X.IsTree ∧ ∀ v, dg X v ≤ 2 := by
  haveI : Nonempty (Fin n) := ⟨⟨0, by omega⟩⟩
  have hcl : (abs univ univ X).closed = 1 := ind_pos ⟨⟨0, by omega⟩, Fn_univ X _⟩
  constructor
  · rintro ⟨⟨hac, hdeg, -, -, hpw⟩, -⟩
    exact ⟨⟨⟨fun x y => hpw x y (Fn_univ X x) (Fn_univ X y)⟩, hac rfl⟩, hdeg⟩
  · rintro ⟨ht, hdeg⟩
    have hpos : ∀ v, 1 ≤ dg X v := by
      intro v
      obtain ⟨w, hw⟩ : ∃ w : Fin n, w ≠ v := by
        by_cases hv : v.val = 0
        · exact ⟨⟨1, by omega⟩, fun h => by rw [← h] at hv; simp at hv⟩
        · exact ⟨⟨0, by omega⟩, fun h => hv (by rw [← h])⟩
      exact dg_pos_of_reachable (ht.connected.preconnected w v) hw
    have hsum := IsTree.sum_dg ht
    have hcount : ∑ v, dg X v + (univ.filter fun v => dg X v = 1).card = 2 * n := by
      rw [card_filter, ← sum_add_distrib]
      rw [show 2 * n = ∑ _v : Fin n, 2 by simp [mul_comm]]
      refine sum_congr rfl fun v _ => ?_
      have := hpos v; have := hdeg v
      split_ifs <;> omega
    rw [Fintype.card_fin] at hsum
    have hends : (univ.filter fun v => dg X v = 1).card = 2 := by omega
    refine ⟨⟨fun _ => ht.isAcyclic, hdeg, fun v _ => hpos v, by rw [hends], fun x y _ _ =>
      ht.connected.preconnected x y⟩, hcl, hends⟩

/-- **cycle-shape**: the relaxed run of `X` in the variant `cycles` is accepted iff `X` is
connected and 2-regular, i.e. a Hamiltonian cycle. -/
theorem accept_cycle_iff (X : SimpleGraph (Fin n)) :
    (Good univ univ X .cycle ∧ accept .cycle (abs univ univ X)) ↔
      X.Connected ∧ ∀ v, dg X v = 2 := by
  constructor
  · rintro ⟨⟨-, -, hlv, -, hpw⟩, hcl⟩
    have hne : Nonempty (Fin n) := by
      by_contra h
      rw [not_nonempty_iff] at h
      have : (abs univ univ X).closed = 0 := ind_neg fun ⟨x, _⟩ => h.false x
      have hcl' : (abs univ univ X).closed = 1 := hcl
      omega
    exact ⟨⟨fun x y => hpw x y (Fn_univ X x) (Fn_univ X y)⟩, fun v => hlv v (mem_univ v)⟩
  · rintro ⟨hc, hdeg⟩
    obtain ⟨x⟩ := hc.nonempty
    refine ⟨⟨(fun h => nomatch h), fun v => (hdeg v).le, fun v _ => hdeg v, ?_,
      fun x y _ _ => hc.preconnected x y⟩, ind_pos ⟨x, Fn_univ X x⟩⟩
    rw [card_eq_zero.2 (filter_eq_empty_iff.2 fun v _ => by rw [hdeg v]; omega)]
    omega

end FDP.Ham
