module
public import Mathlib.Data.Multiset.Bind
public import Mathlib.Data.Multiset.Filter
public import Mathlib.Data.Finset.Basic
public import Mathlib.Data.Option.Basic

/-!
# Engine E as a multiset machine (`doc/frontier_dsl_design.md` §1.2)

The engine keeps a *table*: keys with multiplicities.  We model the table as a
`Multiset` of keys; a hash table or a sorted run of `(key, count)` pairs is a
representation of that multiset, so merging equal keys is not a separate step
of the model — it is the statement that the step depends only on the key.

* `tab_eq` : the table after the stages `is` is the multiset of final keys of all
  runs, one run per sequence of choices (here: subsets of back edges);
* `card_filter_tab` : the number of accepted entries is the number of choice
  sequences whose run is accepted;
* `run_prune` / `card_filter_prune` : a prune that never removes a key reached by an
  accepted run does not change the count.
-/

@[expose] public section

namespace FDP

universe u v w

/-- `ofOpt o` is the multiset with the element of `o`, if any. -/
def ofOpt {α : Type*} : Option α → Multiset α
  | none => 0
  | some a => {a}

@[simp] theorem ofOpt_none {α : Type*} : ofOpt (none : Option α) = 0 := rfl
@[simp] theorem ofOpt_some {α : Type*} (a : α) : ofOpt (some a) = {a} := rfl

theorem filterMap_eq_bind {α β : Type*} (f : α → Option β) (s : Multiset α) :
    s.filterMap f = s.bind (fun a => ofOpt (f a)) := by
  induction s using Multiset.induction_on with
  | empty => simp
  | cons a s ih =>
    cases h : f a with
    | none => simp [Multiset.filterMap_cons_none _ _ h, ih, h]
    | some b => simp [Multiset.filterMap_cons_some _ _ _ h, ih, h]

theorem ofOpt_bind {α β : Type*} (o : Option α) (g : α → Option β) :
    ofOpt (o.bind g) = (ofOpt o).bind (fun a => ofOpt (g a)) := by
  cases o <;> simp

/-- A staged nondeterministic machine: at stage `i`, from key `k`, the choice `b ∈ ch i`
leads to `f i k b` (`none` is ⊥: the datum has no completion). -/
structure Machine (ι : Type u) (β : Type v) (K : Type w) where
  ch : ι → Finset β
  f : ι → K → β → Option K

namespace Machine

variable {ι : Type u} {β : Type v} {K : Type w} (M : Machine ι β K)

/-- One engine step on a table. -/
def stepT (i : ι) (T : Multiset K) : Multiset K :=
  T.bind fun k => (M.ch i).val.filterMap (M.f i k)

/-- The table after running the stages `is` from the table `T`. -/
def tab : List ι → Multiset K → Multiset K
  | [], T => T
  | i :: is, T => tab is (M.stepT i T)

/-- All sequences of choices for the stages `is`. -/
def seqs : List ι → Multiset (List β)
  | [] => {[]}
  | i :: is => (M.ch i).val.bind fun b => (seqs is).map (b :: ·)

/-- The run of one sequence of choices. -/
def run : List ι → List β → K → Option K
  | [], [], k => some k
  | i :: is, b :: bs, k => (M.f i k b).bind (run is bs)
  | _, _, _ => none

theorem tab_bind (is : List ι) (T : Multiset K) :
    M.tab is T = T.bind (fun k => M.tab is {k}) := by
  induction is generalizing T with
  | nil =>
    show T = T.bind fun k => {k}
    rw [Multiset.bind_singleton, Multiset.map_id']
  | cons i is ih =>
    simp only [tab]
    have h : ∀ k, M.tab is (M.stepT i {k}) = (M.stepT i {k}).bind (fun k => M.tab is {k}) :=
      fun k => ih _
    rw [ih]
    simp only [h]
    simp only [stepT, Multiset.bind_assoc, Multiset.singleton_bind]

/-- **The table is the multiset of run results.** -/
theorem tab_eq (is : List ι) (k : K) :
    M.tab is {k} = (M.seqs is).filterMap (fun l => M.run is l k) := by
  induction is generalizing k with
  | nil => simp [tab, seqs, run, filterMap_eq_bind]
  | cons i is ih =>
    simp only [tab]
    rw [tab_bind]
    simp only [ih, stepT, Multiset.singleton_bind, seqs, filterMap_eq_bind,
      Multiset.bind_assoc, Multiset.bind_map, run, ofOpt_bind]
    refine Multiset.bind_congr fun b _ => ?_
    cases M.f i k b with
    | none => simp
    | some k' => simp

theorem card_filter_filterMap {α γ : Type*} (g : α → Option γ) (p : γ → Prop)
    [DecidablePred p] (s : Multiset α) :
    ((s.filterMap g).filter p).card =
      (s.filter (fun a => ∃ c, g a = some c ∧ p c)).card := by
  induction s using Multiset.induction_on with
  | empty => simp
  | cons a s ih =>
    cases h : g a with
    | none =>
      rw [Multiset.filterMap_cons_none _ _ h, ih, Multiset.filter_cons_of_neg]
      simp [h]
    | some c =>
      rw [Multiset.filterMap_cons_some _ _ _ h]
      by_cases hp : p c
      · rw [Multiset.filter_cons_of_pos _ hp, Multiset.filter_cons_of_pos _ ⟨c, h, hp⟩]
        simp [ih]
      · rw [Multiset.filter_cons_of_neg _ hp, Multiset.filter_cons_of_neg, ih]
        rintro ⟨c', hc', hp'⟩
        rw [h] at hc'
        cases hc'
        exact hp hp'

/-- **Counting.** Accepted entries of the final table = accepted choice sequences. -/
theorem card_filter_tab (is : List ι) (k : K) (p : K → Prop) [DecidablePred p] :
    ((M.tab is {k}).filter p).card =
      ((M.seqs is).filter (fun l => ∃ k', M.run is l k = some k' ∧ p k')).card := by
  rw [tab_eq, card_filter_filterMap]

/-! ## Prunes -/

/-- The machine with the keys satisfying `d i` dropped after stage `i`. -/
def prune (d : ι → K → Prop) [∀ i, DecidablePred (d i)] : Machine ι β K where
  ch := M.ch
  f i k b := (M.f i k b).filter (fun k' => !decide (d i k'))

/-- Every key reached by the run of `l` avoids `d`. -/
def Clean (d : ι → K → Prop) : List ι → List β → K → Prop
  | i :: is, b :: bs, k => ∀ k', M.f i k b = some k' → ¬ d i k' ∧ Clean d is bs k'
  | _, _, _ => True

theorem run_prune (d : ι → K → Prop) [∀ i, DecidablePred (d i)] (is : List ι)
    (l : List β) (k k' : K) :
    (M.prune d).run is l k = some k' ↔ M.run is l k = some k' ∧ M.Clean d is l k := by
  induction is generalizing l k with
  | nil => cases l <;> simp [run, Clean]
  | cons i is ih =>
    cases l with
    | nil => simp [run]
    | cons b bs =>
      simp only [run, Clean, prune]
      cases h : M.f i k b with
      | none => simp
      | some k1 =>
        by_cases hd : d i k1
        · simp [Option.filter, hd]
        · have : Option.filter (fun k' => !decide (d i k')) (some k1) = some k1 := by
            simp [Option.filter, hd]
          rw [this]
          simp only [Option.bind_some, Option.some.injEq, forall_eq', hd, not_false_eq_true,
            true_and]
          exact ih bs k1

theorem seqs_prune (d : ι → K → Prop) [∀ i, DecidablePred (d i)] (is : List ι) :
    (M.prune d).seqs is = M.seqs is := by
  induction is with
  | nil => rfl
  | cons i is ih => simp only [seqs, ih]; rfl

/-- **A sound prune does not change the count.** If every accepted run is clean, the
pruned machine accepts exactly the same choice sequences. -/
theorem card_filter_prune (d : ι → K → Prop) [∀ i, DecidablePred (d i)] (is : List ι)
    (k : K) (p : K → Prop) [DecidablePred p]
    (hsound : ∀ l ∈ M.seqs is, ∀ k', M.run is l k = some k' → p k' → M.Clean d is l k) :
    (((M.prune d).tab is {k}).filter p).card = ((M.tab is {k}).filter p).card := by
  rw [card_filter_tab, card_filter_tab]
  rw [seqs_prune]
  congr 1
  refine Multiset.filter_congr fun l hl => ?_
  constructor
  · rintro ⟨k', h, hp⟩
    exact ⟨k', ((M.run_prune d is l k k').1 h).1, hp⟩
  · rintro ⟨k', h, hp⟩
    exact ⟨k', (M.run_prune d is l k k').2 ⟨h, hsound l hl k' h hp⟩, hp⟩

end Machine
end FDP
