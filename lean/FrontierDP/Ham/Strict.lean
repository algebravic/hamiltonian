module
public import FrontierDP.Ham.Run

/-!
# The spec as written: `close chain requires last_step`

The relaxed machine allows a block to close at any step; the spec allows it only at the
last step (`strict = true`).  Two facts connect them:

* `step_relax` : a strict step that succeeds is a relaxed step with the same result;
* `step_strict_of_closed` : a relaxed step that does not change `closed` is also a strict
  step;

and one fact about Hamiltonian paths and cycles:

* `no_finished` : if the final edge set is good and connected, no component is finished
  before the last step, so `closed = 0` until then (`closed_zero`).
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP.Ham
open SimpleGraph Finset

variable {n : ℕ}

theorem fireClose_mono {ok fire : Prop} {t t' : St n} (h : fireClose ok fire t = some t') :
    t.closed ≤ t'.closed := by
  unfold fireClose at h
  by_cases hf : fire
  · rw [if_pos hf] at h
    by_cases hc : ok ∧ t.closed + 1 ≤ 1
    · rw [if_pos hc] at h; cases h; simp
    · rw [if_neg hc] at h; cases h
  · rw [if_neg hf] at h; cases h; exact le_rfl

theorem fireClose_relax {ok fire : Prop} {t t' : St n} (h : fireClose ok fire t = some t') :
    fireClose True fire t = some t' := by
  unfold fireClose at h ⊢
  by_cases hf : fire
  · rw [if_pos hf] at h ⊢
    by_cases hc : ok ∧ t.closed + 1 ≤ 1
    · rw [if_pos hc] at h; rw [if_pos ⟨trivial, hc.2⟩]; exact h
    · rw [if_neg hc] at h; cases h
  · rw [if_neg hf] at h ⊢; exact h

theorem fireClose_strict {ok fire : Prop} {t t' : St n} (h : fireClose True fire t = some t')
    (hc : t'.closed = t.closed) : fireClose ok fire t = some t' := by
  unfold fireClose at h ⊢
  by_cases hf : fire
  · rw [if_pos hf] at h
    by_cases hc' : True ∧ t.closed + 1 ≤ 1
    · rw [if_pos hc'] at h; cases h; simp at hc
    · rw [if_neg hc'] at h; cases h
  · rw [if_neg hf] at h ⊢; exact h

section sub
variable {m : Mode} {ok : Prop}

theorem edgeSub_mono {j i : Fin n} {s t : St n} (h : edgeSub m ok j i s = some t) :
    s.closed ≤ t.closed := by
  unfold edgeSub at h
  by_cases h1 : s.deg j < 2 ∧ s.deg i < 2
  · rw [if_pos h1] at h
    by_cases h2 : m = .path ∧ s.R j i
    · rw [if_pos h2] at h; cases h
    · rw [if_neg h2] at h; have := fireClose_mono h; exact this
  · rw [if_neg h1] at h; cases h

theorem edgeSub_relax {j i : Fin n} {s t : St n} (h : edgeSub m ok j i s = some t) :
    edgeSub m True j i s = some t := by
  unfold edgeSub at h ⊢
  by_cases h1 : s.deg j < 2 ∧ s.deg i < 2
  · rw [if_pos h1] at h ⊢
    by_cases h2 : m = .path ∧ s.R j i
    · rw [if_pos h2] at h; cases h
    · rw [if_neg h2] at h ⊢; exact fireClose_relax h
  · rw [if_neg h1] at h; cases h

theorem edgeSub_strict {j i : Fin n} {s t : St n} (h : edgeSub m True j i s = some t)
    (hc : t.closed = s.closed) : edgeSub m ok j i s = some t := by
  unfold edgeSub at h ⊢
  by_cases h1 : s.deg j < 2 ∧ s.deg i < 2
  · rw [if_pos h1] at h ⊢
    by_cases h2 : m = .path ∧ s.R j i
    · rw [if_pos h2] at h; cases h
    · rw [if_neg h2] at h ⊢; exact fireClose_strict h hc
  · rw [if_neg h1] at h; cases h

theorem leaveSub_mono {v : Fin n} {s t : St n} (h : leaveSub m ok v s = some t) :
    s.closed ≤ t.closed := by
  unfold leaveSub at h
  by_cases h1 : leaveReq m (s.deg v)
  · rw [if_pos h1] at h
    by_cases h2 : s.ends + (if m = .path ∧ s.deg v = 1 then 1 else 0) ≤ 2
    · rw [if_pos h2] at h; have := fireClose_mono h; exact this
    · rw [if_neg h2] at h; cases h
  · rw [if_neg h1] at h; cases h

theorem leaveSub_relax {v : Fin n} {s t : St n} (h : leaveSub m ok v s = some t) :
    leaveSub m True v s = some t := by
  unfold leaveSub at h ⊢
  by_cases h1 : leaveReq m (s.deg v)
  · rw [if_pos h1] at h ⊢
    by_cases h2 : s.ends + (if m = .path ∧ s.deg v = 1 then 1 else 0) ≤ 2
    · rw [if_pos h2] at h ⊢; exact fireClose_relax h
    · rw [if_neg h2] at h; cases h
  · rw [if_neg h1] at h; cases h

theorem leaveSub_strict {v : Fin n} {s t : St n} (h : leaveSub m True v s = some t)
    (hc : t.closed = s.closed) : leaveSub m ok v s = some t := by
  unfold leaveSub at h ⊢
  by_cases h1 : leaveReq m (s.deg v)
  · rw [if_pos h1] at h ⊢
    by_cases h2 : s.ends + (if m = .path ∧ s.deg v = 1 then 1 else 0) ≤ 2
    · rw [if_pos h2] at h ⊢; exact fireClose_strict h hc
    · rw [if_neg h2] at h; cases h
  · rw [if_neg h1] at h; cases h

theorem edgeSub_congr {ok' : Prop} (h : ok ↔ ok') (j i : Fin n) (s : St n) :
    edgeSub m ok j i s = edgeSub m ok' j i s := by rw [propext h]

theorem leaveSub_congr {ok' : Prop} (h : ok ↔ ok') (v : Fin n) (s : St n) :
    leaveSub m ok v s = leaveSub m ok' v s := by rw [propext h]

end sub

section folds
variable {α : Type*}

theorem foldlM_mono (g : St n → α → Option (St n))
    (hg : ∀ s a t, g s a = some t → s.closed ≤ t.closed) :
    ∀ (l : List α) (s t : St n), l.foldlM g s = some t → s.closed ≤ t.closed
  | [], s, t, h => by cases h; exact le_rfl
  | a :: l, s, t, h => by
    rw [List.foldlM_cons] at h
    obtain ⟨t1, h1, h2⟩ := Option.bind_eq_some_iff.1 h
    exact (hg s a t1 h1).trans (foldlM_mono g hg l t1 t h2)

theorem foldlM_relax (f g : St n → α → Option (St n))
    (hfg : ∀ s a t, f s a = some t → g s a = some t) :
    ∀ (l : List α) (s t : St n), l.foldlM f s = some t → l.foldlM g s = some t
  | [], s, t, h => h
  | a :: l, s, t, h => by
    rw [List.foldlM_cons] at h ⊢
    obtain ⟨t1, h1, h2⟩ := Option.bind_eq_some_iff.1 h
    rw [hfg s a t1 h1]
    exact foldlM_relax f g hfg l t1 t h2

theorem foldlM_strict (f g : St n → α → Option (St n))
    (hg : ∀ s a t, g s a = some t → s.closed ≤ t.closed)
    (hfg : ∀ s a t, g s a = some t → t.closed = s.closed → f s a = some t) :
    ∀ (l : List α) (s t : St n), l.foldlM g s = some t → t.closed = s.closed →
      l.foldlM f s = some t
  | [], s, t, h, _ => h
  | a :: l, s, t, h, hc => by
    rw [List.foldlM_cons] at h ⊢
    obtain ⟨t1, h1, h2⟩ := Option.bind_eq_some_iff.1 h
    have m1 := hg s a t1 h1
    have m2 := foldlM_mono g hg l t1 t h2
    rw [hfg s a t1 h1 (by omega)]
    exact foldlM_strict f g hg hfg l t1 t h2 (by omega)

end folds

variable (G : SimpleGraph (Fin n))

/-- A successful strict step is a relaxed step. -/
theorem step_relax (m : Mode) (b : Bool) (i : Fin n) (s : St n) (S : Finset (Fin n)) (t : St n)
    (h : step G m b i s S = some t) : step G m false i s S = some t := by
  unfold step at h ⊢
  simp only at h ⊢
  obtain ⟨s1, h1, h2⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨s2, h3, h4⟩ := Option.bind_eq_some_iff.1 h2
  rw [h1, Option.bind_some,
    foldlM_relax _ _ (fun s j t h =>
      (edgeSub_congr (iff_true_intro (Or.inl trivial)) j i s).trans (edgeSub_relax h)) _ s1 s2 h3,
    Option.bind_some]
  exact foldlM_relax _ _ (fun s v t h =>
    (leaveSub_congr (iff_true_intro (Or.inl trivial)) v s).trans (leaveSub_relax h)) _ s2 t h4

/-- A relaxed step that keeps `closed` is a strict step. -/
theorem step_strict_of_closed (m : Mode) (b : Bool) (i : Fin n) (s : St n) (S : Finset (Fin n))
    (t : St n) (h : step G m false i s S = some t) (hc : t.closed = s.closed) :
    step G m b i s S = some t := by
  unfold step at h ⊢
  simp only at h ⊢
  obtain ⟨s1, h1, h2⟩ := Option.bind_eq_some_iff.1 h
  obtain ⟨s2, h3, h4⟩ := Option.bind_eq_some_iff.1 h2
  have e1 : s1.closed = s.closed := by
    unfold introSub at h1; cases h1; rfl
  have hge : ∀ (s : St n) (j : Fin n) (t : St n),
      edgeSub m (True ∨ i.val + 1 = n) j i s = some t → s.closed ≤ t.closed :=
    fun _ _ _ h => edgeSub_mono h
  have hgl : ∀ (s : St n) (v : Fin n) (t : St n),
      leaveSub m (True ∨ i.val + 1 = n) v s = some t → s.closed ≤ t.closed :=
    fun _ _ _ h => leaveSub_mono h
  have m1 := foldlM_mono _ hge _ s1 s2 h3
  have m2 := foldlM_mono _ hgl _ s2 t h4
  rw [h1, Option.bind_some,
    foldlM_strict _ _ hge (fun s j t h hc => edgeSub_strict (edgeSub_relax h) hc) _ s1 s2 h3
      (by omega),
    Option.bind_some]
  exact foldlM_strict _ _ hgl (fun s v t h hc => leaveSub_strict (leaveSub_relax h) hc) _ s2 t h4
    (by omega)

/-! ## No component finishes early -/

variable {G}

theorem pre_adj {X : SimpleGraph (Fin n)} {k : ℕ} {u v : Fin n} :
    (pre X k).Adj u v ↔ X.Adj u v ∧ u.val < k ∧ v.val < k := Iff.rfl

theorem pre_le (X : SimpleGraph (Fin n)) (k : ℕ) : pre X k ≤ X := fun _ _ h => (pre_adj.1 h).1

theorem dg_lt_of_new_neighbour {H X : SimpleGraph (Fin n)} (hle : H ≤ X) {y z : Fin n}
    (hX : X.Adj y z) (hH : ¬H.Adj y z) : dg H y < dg X y := by
  unfold dg
  refine card_lt_card ⟨fun w hw => ?_, fun hsub => hH ?_⟩
  · simp only [mem_filter, mem_univ, true_and] at hw ⊢; exact hle hw
  · have := hsub (show z ∈ univ.filter (X.Adj y) by simpa using hX)
    simpa using this

/-- If the final edge set is good and connected, then before the end of the run no
component is finished. -/
theorem no_finished (m : Mode) {X : SimpleGraph (Fin n)} (hX : X ≤ G)
    (hdeg : ∀ v, dg X v ≤ 2) (hconn : X.Preconnected) {t : ℕ} (ht : t < n) (x : Fin n) :
    ¬Fn (Itime t) (Ltime G t) (pre X t) x := by
  intro hF
  -- the component of `x` at time `t` is closed under the edges of `X`
  have hcl : ∀ y z, X.Adj y z → (pre X t).Reachable x y → (pre X t).Reachable x z := by
    intro y z hyz hy
    have hyI : y ∈ Itime t := (struct_time (G := G) X t).mem_of_reach hy hF.1
    have hyt : y.val < t := by simpa [Itime] using hyI
    by_cases hzt : z.val < t
    · exact hy.trans (Adj.reachable (pre_adj.2 ⟨hyz, hyt, hzt⟩))
    · exfalso
      have hyL : y ∉ Ltime G t := by
        simp only [Ltime, mem_filter, mem_univ, true_and, not_and, not_forall]
        exact fun _ => ⟨z, hX hyz, hzt⟩
      have h2 : 2 ≤ dg (pre X t) y := by
        by_contra hc
        exact hF.2 y hy ⟨hyI, hyL, by omega⟩
      have h3 := dg_lt_of_new_neighbour (pre_le X t) hyz (fun h => hzt (pre_adj.1 h).2.2)
      have := hdeg y
      omega
  have hlast : (pre X t).Reachable x ⟨n - 1, by omega⟩ :=
    Reachable.induction' (fun z => (pre X t).Reachable x z) (fun y z hyz hy => hcl y z hyz hy)
      (hconn x _) Reachable.rfl
  have := (struct_time (G := G) X t).mem_of_reach hlast hF.1
  simp [Itime] at this
  omega

theorem closed_zero (m : Mode) {X : SimpleGraph (Fin n)} (hX : X ≤ G)
    (hdeg : ∀ v, dg X v ≤ 2) (hconn : X.Preconnected) {t : ℕ} (ht : t < n) :
    (abs (Itime t) (Ltime G t) (pre X t)).closed = 0 :=
  ind_neg fun ⟨x, hx⟩ => no_finished m hX hdeg hconn ht x hx

end FDP.Ham
