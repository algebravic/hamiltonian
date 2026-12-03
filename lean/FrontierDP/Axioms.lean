module
public import FrontierDP

/-! Axiom audit: each main theorem should depend only on Lean's standard axioms
(`propext`, `Classical.choice`, `Quot.sound`) — no `sorry`, no extra axioms. -/

#print axioms FDP.Machine.tab_eq
#print axioms FDP.Machine.card_filter_tab
#print axioms FDP.Machine.card_filter_prune
#print axioms FDP.Canon.canon_eq_iff
#print axioms FDP.Ham.edge_sim
#print axioms FDP.Ham.leave_sim
#print axioms FDP.Ham.run_sim
#print axioms FDP.Ham.accept_path_iff
#print axioms FDP.Ham.accept_cycle_iff
#print axioms FDP.Ham.no_finished
#print axioms FDP.Ham.deadD_sound
#print axioms FDP.Ham.deadC_sound
#print axioms FDP.Ham.engine_accepts_iff
#print axioms FDP.Ham.ham_paths_count
#print axioms FDP.Ham.ham_cycles_count
