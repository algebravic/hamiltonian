module
public import FrontierDP.Ham.Prunes

/-!
# The count

`engine G .path` is engine E on `specs/ham_paths.fdp` as written: the strict machine
(`close` requires `last_step`) with the prunes `dead_D` and `dead_C`; `engine G .cycle` is
the variant `cycles`, with its single prune `dead_C`.

* `seqs_eq` : the choice sequences of the engine are exactly the back-edge choices of the
  subgraphs `X ≤ G`, each once;
* `engine_accepts_iff` : the engine accepts the choices of `X` iff `X` is a Hamiltonian
  path (spanning tree, degrees ≤ 2), resp. a Hamiltonian cycle (connected, 2-regular);
* **`ham_paths_count`**, **`ham_cycles_count`** : the number of accepted entries of the
  final table is the number of Hamiltonian paths, resp. cycles, of `G`.
-/

@[expose] public section
noncomputable section
open scoped Classical

namespace FDP
open SimpleGraph Finset

namespace Machine

variable {ι : Type*} {β : Type*} {K : Type*} (M : Machine ι β K)

theorem mem_seqs (is : List ι) (l : List β) :
    l ∈ M.seqs is ↔ List.Forall₂ (fun i b => b ∈ M.ch i) is l := by
  induction is generalizing l with
  | nil => cases l <;> simp [seqs]
  | cons i is ih =>
    cases l with
    | nil => simp [seqs]
    | cons b bs =>
      simp only [seqs, Multiset.mem_bind, Multiset.mem_map, List.forall₂_cons, ← ih]
      constructor
      · rintro ⟨b', hb', bs', hbs', h⟩
        cases h
        exact ⟨Finset.mem_def.2 hb', hbs'⟩
      · rintro ⟨hb, hbs⟩
        exact ⟨b, hb, bs, hbs, rfl⟩

theorem nodup_seqs (is : List ι) : (M.seqs is).Nodup := by
  induction is with
  | nil => simp [seqs]
  | cons i is ih =>
    rw [seqs, Multiset.nodup_bind]
    refine ⟨fun b _ => ih.map (fun _ _ h => List.cons_injective h), ?_⟩
    refine Multiset.Nodup.pairwise (fun a _ b _ hab => ?_) (M.ch i).nodup
    simp only [Function.onFun]
    rw [Multiset.disjoint_left]
    intro l hl hl'
    rw [Multiset.mem_map] at hl hl'
    obtain ⟨_, -, rfl⟩ := hl
    obtain ⟨_, -, h⟩ := hl'
    exact hab (List.cons.inj h).1.symm

theorem run_mono (M' : Machine ι β K) (h : ∀ i k b k', M.f i k b = some k' → M'.f i k b = some k') :
    ∀ (is : List ι) (l : List β) (k k' : K), M.run is l k = some k' → M'.run is l k = some k'
  | [], [], _, _, hr => hr
  | [], _ :: _, _, _, hr => by simp [run] at hr
  | _ :: _, [], _, _, hr => by simp [run] at hr
  | i :: is, b :: bs, k, k', hr => by
    simp only [run] at hr ⊢
    obtain ⟨k1, h1, h2⟩ := Option.bind_eq_some_iff.1 hr
    rw [h i k b k1 h1, Option.bind_some]
    exact run_mono M' h is bs k1 k' h2

end Machine

namespace Ham

theorem getD_of_lt {α : Type*} (l : List α) {k : ℕ} (h : k < l.length) (d : α) :
    l.getD k d = l[k] := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]
  rfl

variable {n : ℕ} (G : SimpleGraph (Fin n))

/-- Engine E on `ham_paths` (`Mode.path`, prunes `dead_D`, `dead_C`) and on its variant
`cycles` (`Mode.cycle`, prune `dead_C`). -/
def engine : Mode → Machine (Fin n) (Finset (Fin n)) (St n)
  | .path => (machine G .path true).prune fun i s => deadD G i s ∨ deadC G i s
  | .cycle => (machine G .cycle true).prune (deadC G)

/-- What the engine counts. -/
def Target : Mode → SimpleGraph (Fin n) → Prop
  | .path, X => X.IsTree ∧ ∀ v, dg X v ≤ 2
  | .cycle, X => X.Connected ∧ ∀ v, dg X v = 2

/-! ## Choice sequences = subgraphs -/

/-- The subgraph with the back edges `l`. -/
def ofChoices (l : List (Finset (Fin n))) : SimpleGraph (Fin n) where
  Adj u v := (u < v ∧ u ∈ l.getD v.val ∅) ∨ (v < u ∧ v ∈ l.getD u.val ∅)
  symm := ⟨fun _ _ h => h.symm⟩
  loopless := ⟨fun _ h => by rcases h with ⟨h, -⟩ | ⟨h, -⟩ <;> exact lt_irrefl _ h⟩

variable {G}

theorem choices_getElem (X : SimpleGraph (Fin n)) (k : ℕ) (h : k < (choices G X).length) :
    (choices G X)[k] = (back G ⟨k, by simpa [choices] using h⟩).filter (X.Adj · ⟨k, by simpa [choices] using h⟩) := by
  simp [choices]

theorem adj_iff_choice {X : SimpleGraph (Fin n)} (hX : X ≤ G) {u v : Fin n} (huv : u < v) :
    X.Adj u v ↔ u ∈ (choices G X)[v.val]'(by simp [choices]) := by
  rw [choices_getElem]
  simp only [back, mem_filter, mem_univ, true_and]
  exact ⟨fun h => ⟨⟨huv, hX h⟩, h⟩, fun h => h.2⟩

theorem choices_inj {X Y : SimpleGraph (Fin n)} (hX : X ≤ G) (hY : Y ≤ G)
    (h : choices G X = choices G Y) : X = Y := by
  ext u v
  rcases lt_trichotomy u v with huv | rfl | huv
  · rw [adj_iff_choice hX huv, adj_iff_choice hY huv]
    simp only [h]
  · exact ⟨fun h => absurd h (X.irrefl), fun h => absurd h (Y.irrefl)⟩
  · rw [X.adj_comm, Y.adj_comm, adj_iff_choice hX huv, adj_iff_choice hY huv]
    simp only [h]

theorem seqs_eq (M : Machine (Fin n) (Finset (Fin n)) (St n)) (hch : ∀ i, M.ch i = (back G i).powerset) :
    M.seqs (List.finRange n) = (univ.filter (· ≤ G)).val.map (choices G) := by
  rw [Multiset.Nodup.ext (M.nodup_seqs _)
    ((Finset.nodup _).map_on fun X hX Y hY h => choices_inj (by simpa using hX) (by simpa using hY) h)]
  intro l
  rw [M.mem_seqs, Multiset.mem_map]
  simp only [hch, Finset.mem_powerset, Finset.mem_val, mem_filter, mem_univ, true_and]
  constructor
  · intro hl
    obtain ⟨hlen, hget⟩ := List.forall₂_iff_get.1 hl
    simp only [List.length_finRange] at hlen
    have hsub : ∀ k (hk : k < n), l.getD k ∅ ⊆ back G ⟨k, hk⟩ := by
      intro k hk
      have := hget k (by simp; omega) (by omega)
      simp only [List.get_eq_getElem, List.getElem_finRange] at this
      rw [getD_of_lt _ (by omega)]
      convert this using 2
      exact Fin.ext rfl
    refine ⟨ofChoices l, fun u v h => ?_, ?_⟩
    · rcases h with ⟨_, h⟩ | ⟨_, h⟩
      · have := hsub v.val v.isLt h
        simp only [back, mem_filter, mem_univ, true_and] at this
        exact this.2
      · have := hsub u.val u.isLt h
        simp only [back, mem_filter, mem_univ, true_and] at this
        exact this.2.symm
    · refine List.ext_getElem (by simp [choices]; omega) fun k h1 h2 => ?_
      rw [choices_getElem]
      have hk : k < n := by simpa [choices] using h1
      ext j
      rw [Finset.mem_filter]
      constructor
      · rintro ⟨hj, hadj⟩
        rcases hadj with ⟨_, h⟩ | ⟨h', _⟩
        · rwa [getD_of_lt _ h2 ∅] at h
        · simp only [back, mem_filter, mem_univ, true_and] at hj
          exact absurd (hj.1.trans h') (lt_irrefl _)
      · intro hj
        have hj' := hsub k hk (by rwa [getD_of_lt _ h2 ∅])
        refine ⟨hj', Or.inl ⟨?_, by rwa [getD_of_lt _ h2 ∅]⟩⟩
        simp only [back, mem_filter, mem_univ, true_and] at hj'
        exact hj'.1
  · rintro ⟨X, hX, rfl⟩
    simp only [choices]
    rw [List.forall₂_map_right_iff, List.forall₂_same]
    intro i _
    exact Finset.filter_subset _ _

/-! ## Acceptance -/

theorem step_last (m : Mode) (b : Bool) (i : Fin n) (h : i.val + 1 = n) (s : St n)
    (S : Finset (Fin n)) : step G m b i s S = step G m false i s S := by
  have e : ∀ c : Bool, (c = false ∨ i.val + 1 = n) = True := fun c =>
    propext (iff_true_intro (Or.inr h))
  simp only [step, e, true_or]

theorem target_good (hn : 2 ≤ n) (m : Mode) (X : SimpleGraph (Fin n)) :
    Target m X ↔ Good univ univ X m ∧ accept m (abs univ univ X) := by
  cases m with
  | path => exact (accept_path_iff hn X).symm
  | cycle => exact (accept_cycle_iff X).symm

/-- The engine's run on a Hamiltonian path / cycle reaches `abs` at every step. -/
theorem engine_run_aux (hn : 2 ≤ n) (m : Mode) {X : SimpleGraph (Fin n)} (hX : X ≤ G)
    (hT : Target m X) :
    ∀ d k, k + d = n →
      (engine G m).run ((List.finRange n).drop k) ((choices G X).drop k)
          (abs (Itime k) (Ltime G k) (pre X k)) = some (abs (Itime n) (Ltime G n) (pre X n))
  | 0, k, hk => by
    obtain rfl : k = n := by omega
    rw [List.drop_of_length_le (by simp), List.drop_of_length_le (by rw [choices_length])]
    rfl
  | d + 1, k, hk => by
    have hkn : k < n := by omega
    obtain ⟨hGood, -⟩ := (target_good hn m X).1 hT
    have hGn : Good (Itime n) (Ltime G n) (pre X n) m := by
      rw [Itime_n, Ltime_n, pre_n]; exact hGood
    have hdeg : ∀ v, dg X v ≤ 2 := by
      cases m with
      | path => exact hT.2
      | cycle => exact fun v => (hT.2 v).le
    have hconn : X.Preconnected := by
      cases m with
      | path => exact hT.1.connected.preconnected
      | cycle => exact hT.1.preconnected
    have hGk1 : Good (Itime (k + 1)) (Ltime G (k + 1)) (pre X (k + 1)) m :=
      good_mono m X hX d (k + 1) (by omega) (by rw [show k + 1 + d = n by omega]; exact hGn)
    have hGk : Good (Itime k) (Ltime G k) (pre X k) m :=
      good_mono m X hX (d + 1) k (by omega) (by rw [show k + (d + 1) = n by omega]; exact hGn)
    have e1 : (List.finRange n).drop k = ⟨k, hkn⟩ :: (List.finRange n).drop (k + 1) := by
      rw [List.drop_eq_getElem_cons (by simp; omega)]
      simp
    have e2 : (choices G X).drop k =
        (back G ⟨k, hkn⟩).filter (X.Adj · ⟨k, hkn⟩) :: (choices G X).drop (k + 1) := by
      rw [List.drop_eq_getElem_cons (by rw [choices_length]; omega)]
      simp [choices]
    rw [e1, e2]
    -- the strict step is the relaxed step
    have hrel := step_sim (G := G) m X hX ⟨k, hkn⟩ hGk
    simp only at hrel
    rw [if_pos hGk1] at hrel
    have hstrict : step G m true ⟨k, hkn⟩ (abs (Itime k) (Ltime G k) (pre X k))
        ((back G ⟨k, hkn⟩).filter (X.Adj · ⟨k, hkn⟩)) =
        some (abs (Itime (k + 1)) (Ltime G (k + 1)) (pre X (k + 1))) := by
      by_cases hlast : k + 1 = n
      · rw [step_last m true ⟨k, hkn⟩ hlast]; exact hrel
      · refine step_strict_of_closed G m true _ _ _ _ hrel ?_
        rw [closed_zero m hX hdeg hconn (show k + 1 < n by omega),
          closed_zero m hX hdeg hconn hkn]
    -- the prunes do not fire
    have hD : m = .path → ¬deadD G ⟨k, hkn⟩ (abs (Itime (k + 1)) (Ltime G (k + 1)) (pre X (k + 1))) := by
      rintro rfl
      exact deadD_sound hn hX hT.1 hT.2 ⟨k, hkn⟩
    have hC : ¬deadC G ⟨k, hkn⟩ (abs (Itime (k + 1)) (Ltime G (k + 1)) (pre X (k + 1))) :=
      deadC_sound m hX hdeg hconn ⟨k, hkn⟩
    have ih := engine_run_aux hn m hX hT d (k + 1) (by omega)
    cases m with
    | path =>
      simp only [engine, Machine.run, Machine.prune, machine] at ih ⊢
      rw [hstrict]
      simp only [Option.filter, hD rfl, hC, or_self, decide_false, Bool.not_false, if_true,
        Option.bind_some]
      exact ih
    | cycle =>
      simp only [engine, Machine.run, Machine.prune, machine] at ih ⊢
      rw [hstrict]
      simp only [Option.filter, hC, decide_false, Bool.not_false, if_true, Option.bind_some]
      exact ih

/-- **The engine accepts exactly the Hamiltonian paths (cycles).** -/
theorem engine_accepts_iff (hn : 2 ≤ n) (m : Mode) {X : SimpleGraph (Fin n)} (hX : X ≤ G) :
    (∃ k', (engine G m).run (List.finRange n) (choices G X) St.init = some k' ∧ accept m k') ↔
      Target m X := by
  constructor
  · rintro ⟨k', hrun, hacc⟩
    -- the engine's run is a run of the relaxed machine
    have hrel : (machine G m false).run (List.finRange n) (choices G X) St.init = some k' := by
      refine Machine.run_mono _ _ (fun i k b k' h => ?_) _ _ _ _ hrun
      cases m with
      | path =>
        simp only [engine, Machine.prune, machine] at h
        exact step_relax G _ true i k b k' (Option.eq_some_of_filter_eq_some h)
      | cycle =>
        simp only [engine, Machine.prune, machine] at h
        exact step_relax G _ true i k b k' (Option.eq_some_of_filter_eq_some h)
    rw [run_sim m X hX] at hrel
    split_ifs at hrel with hG
    cases hrel
    exact (target_good hn m X).2 ⟨hG, hacc⟩
  · intro hT
    refine ⟨abs univ univ X, ?_, ((target_good hn m X).1 hT).2⟩
    have := engine_run_aux hn m hX hT n 0 (by omega)
    simp only [List.drop_zero] at this
    rw [init_eq_abs X, this, Itime_n, Ltime_n, pre_n]

/-- Accepted entries of the final table = subgraphs satisfying `Target`. -/
theorem engine_count (hn : 2 ≤ n) (m : Mode) :
    (((engine G m).tab (List.finRange n) {St.init}).filter (accept m)).card =
      (univ.filter fun X : SimpleGraph (Fin n) => X ≤ G ∧ Target m X).card := by
  rw [Machine.card_filter_tab, seqs_eq (engine G m) (fun i => by cases m <;> rfl),
    Multiset.filter_map, Multiset.card_map]
  rw [Finset.card_def, Finset.filter_val, Multiset.filter_filter]
  congr 1
  refine Multiset.filter_congr fun X _ => ?_
  simp only [Function.comp]
  by_cases hX' : X ≤ G
  · rw [engine_accepts_iff hn m hX']; tauto
  · tauto

/-- **Theorem (ham_paths).** For `n ≥ 2`, engine E on `specs/ham_paths.fdp`, run on `G`
with its vertices in the order `0, …, n - 1`, ends with as many accepted entries as `G`
has Hamiltonian paths (spanning trees of maximum degree ≤ 2). -/
theorem ham_paths_count (hn : 2 ≤ n) :
    (((engine G .path).tab (List.finRange n) {St.init}).filter (accept .path)).card =
      (univ.filter fun X : SimpleGraph (Fin n) =>
        X ≤ G ∧ X.IsTree ∧ ∀ v, X.degree v ≤ 2).card := by
  rw [engine_count hn .path]
  congr 1
  ext X
  simp only [mem_filter, mem_univ, true_and, Target, dg_eq_degree]

/-- **Theorem (ham_paths.cycles).** Same, for Hamiltonian cycles (connected 2-regular
spanning subgraphs). -/
theorem ham_cycles_count (hn : 2 ≤ n) :
    (((engine G .cycle).tab (List.finRange n) {St.init}).filter (accept .cycle)).card =
      (univ.filter fun X : SimpleGraph (Fin n) =>
        X ≤ G ∧ X.Connected ∧ ∀ v, X.degree v = 2).card := by
  rw [engine_count hn .cycle]
  congr 1
  ext X
  simp only [mem_filter, mem_univ, true_and, Target, dg_eq_degree]

end Ham
end FDP
