"""The lemma library (doc/frontier_dsl_design.md §2.2).

Milestone 1 checks that every ``by NAME`` names a lemma here, and lists
each use in the compiler report.  A use is reported as *proved* when the
lemma has a Lean proof (``lean/``, library ``FrontierDP``) for that very
problem: the Lean model ``FrontierDP/Ham/Model.lean`` transcribes one spec
text, and the problem's canonical text (``pretty(problem, ascii=True)``)
must have the fingerprint recorded below.  Any edit to the spec changes the
fingerprint, and the use falls back to *assumed* until the model is updated.
Otherwise the hypothesis is assumed; randomised comparison with the oracles
(oracles.py, tests/test_fdp.py) backs the assumptions.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Lemma:
    name: str
    hypothesis: str
    conclusion: str
    obligation: str             # which of O1..O6 it discharges


LEMMAS = {l.name: l for l in [
    Lemma("degree-congruence", "Φ constrains each vertex's final degree",
          "degree so far, capped at the bound, is a congruence", "O1"),
    Lemma("connectivity-congruence", "Φ constrains connectivity or acyclicity of X",
          "the partition of the frontier by components of X, with counters of closed "
          "components and of ends that left, is a congruence", "O1"),
    Lemma("path-shape", "Φ(X) = X is a spanning path",
          "acyclic chains, deg ≤ 2, deg ≥ 1 on leaving, ≤ 2 path ends, one component "
          "closing at the last step: O1 + O6", "O1,O6"),
    Lemma("cycle-shape", "Φ(X) = X is a spanning cycle",
          "deg = 2 on leaving, the single chain closes at the last step: O1 + O6", "O1,O6"),
    Lemma("path-cover", "Φ(X) = X is a disjoint union of paths covering V",
          "deg ≤ 2 and acyclic chains: O1 + O6", "O1,O6"),
    Lemma("spanning-tree", "Φ(X) = X is a spanning tree",
          "acyclic components over all frontier vertices; one component closing at the "
          "last step: O1 + O6", "O1,O6"),
    Lemma("perfect-matching", "Φ(X) = every vertex has degree exactly 1",
          "deg ∈ {0,1}, deg = 1 on leaving: O1 + O6", "O1,O6"),
    Lemma("small-subsets", "attribute bound d and edge increments both ends",
          "only back-edge subsets of size ≤ d − a(v) can be accepted", "O2"),
    Lemma("canon-first-occurrence", "block labels are arbitrary names",
          "numbering blocks by first occurrence is canonical", "O3"),
    Lemma("dangling-bound", "path-shape",
          "a datum with 3 path ends that have left has no completion", "O4"),
    Lemma("dead-D", "path-shape",
          "more than two forced path ends ⇒ no completion (Du)", "O4"),
    Lemma("dead-C", "path-shape or connectivity",
          "the graph on the non-interior frontier and the unplaced vertices, with one "
          "link per chain, is disconnected ⇒ no completion (Du)", "O4"),
    Lemma("crt-bound", "an upper bound M on the value",
          "if the product of the moduli exceeds M, CRT reconstruction is exact", "O5"),
]}

# Built-in prunes: name -> (lemma, required declarations)
PRUNES = {
    "dead_D": ("dead-D", "attr deg with bound 2, a partition, counter ends"),
    "dead_C": ("dead-C", "attr deg with bound 2, a partition"),
}


# ── Lean proofs (lean/FrontierDP) ──────────────────────────────────────────
#: fingerprints of the problems the Lean model transcribes
LEAN_MODELS = {
    "ham_paths": "4052895f78836d68",
    "ham_paths.cycles": "4dcc879cecad8b9f",
}
_HAM = {"ham_paths", "ham_paths.cycles"}
#: lemma -> (Lean theorems, problems they are proved for; None = any problem)
LEAN = {
    "path-shape": ("FDP.Ham.run_sim, FDP.Ham.accept_path_iff", {"ham_paths"}),
    "cycle-shape": ("FDP.Ham.run_sim, FDP.Ham.accept_cycle_iff", {"ham_paths.cycles"}),
    "dead-D": ("FDP.Ham.deadD_sound", {"ham_paths"}),
    "dead-C": ("FDP.Ham.deadC_sound", _HAM),
    "degree-congruence": ("FDP.Ham.run_sim", _HAM),
    "connectivity-congruence": ("FDP.Ham.run_sim", _HAM),
    "dangling-bound": ("FDP.Ham.run_sim (range of counter ends)", {"ham_paths"}),
    "canon-first-occurrence": ("FDP.Canon.canon_eq_iff", None),
}
#: the end-to-end theorem for each modelled problem
LEAN_COUNT = {
    "ham_paths": "FDP.Ham.ham_paths_count",
    "ham_paths.cycles": "FDP.Ham.ham_cycles_count",
}


def fingerprint(problem) -> str:
    from .pretty import pretty
    return hashlib.sha256(pretty(problem, ascii=True).encode()).hexdigest()[:16]


def lean_model(problem) -> bool:
    """True if ``problem`` is, word for word, a problem the Lean model transcribes."""
    return LEAN_MODELS.get(problem.name) == fingerprint(problem)


def lean_status(lemma: str, problem) -> str | None:
    """The Lean theorems proving this use of ``lemma`` in ``problem``, if any."""
    if lemma not in LEAN:
        return None
    thms, probs = LEAN[lemma]
    if probs is None:
        return thms
    return thms if problem.name in probs and lean_model(problem) else None
