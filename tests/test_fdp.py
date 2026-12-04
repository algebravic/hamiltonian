"""fdp milestones 0 and 1: front end (parse/resolve/pretty) and engine E.

Engine E is checked against independent oracles (Held–Karp, matrix-tree,
brute force) on random graphs, with and without the prunes, in Count and
Mod(p); and against the b-file of A071983 on the square-sum graphs G_n.
"""
import random
from pathlib import Path

import pytest

from hamiltonian.fdp import (FdpError, SPEC_DIR, api, bfs_order, count, oracles,
                             parse, parse_file, pretty)
from hamiltonian.fdp.__main__ import square_sum_graph

SPECS = sorted(SPEC_DIR.glob("*.fdp"))
BFILE = Path(__file__).resolve().parents[1] / "data" / "b071983.txt"


def _spec(name):
    return parse_file(SPEC_DIR / f"{name}.fdp")


def _problems():
    out = []
    for f in SPECS:
        sf = parse_file(f)
        for p in sf.problems:
            out.append((sf, p.name))
            out += [(sf, f"{p.name}.{c.name}") for c in p.clauses if type(c).__name__ == "Variant"]
    return out


# ── milestone 0: front end ──────────────────────────────────────────────
@pytest.mark.parametrize("path", SPECS, ids=lambda p: p.stem)
@pytest.mark.parametrize("ascii", [False, True])
def test_round_trip(path, ascii):
    sf = parse_file(path)
    text = pretty(sf, ascii=ascii)
    assert parse(text) == sf
    assert pretty(parse(text), ascii=ascii) == text          # printing is a fixed point
    if ascii:
        assert all(ord(ch) < 128 for ch in text)


def test_unicode_and_ascii_agree():
    a = parse("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires d u = 0 ∧ ¬(d v ≠ 0) accept true }")
    b = parse("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires d u = 0 and not (d v != 0) accept true }")
    assert a == b


@pytest.mark.parametrize("src, msg", [
    ("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires e u = 0 accept true }", "not an attribute"),
    ("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires d w = 0 accept true }", "unknown name 'w'"),
    ("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires d u + 1 accept true }", "expected a bool"),
    ("problem p(G : Graph) { attr d : 0..1 edge (u, v) requires 1 < 2 < 3 accept true }", "do not chain"),
    ("problem p(G : Graph) { edge (u, v) accept true by no-such-lemma }", "unknown lemma"),
    ("problem p(G : Graph) { edge (u, v) prune dead_X accept true }", "unknown prune"),
    ("problem p(G : Graph) { edge (u, v) prune dead_C accept true }", "needs"),
    ("problem p(G : Graph) { attr d : 0..1 attr d : 0..2 edge (u, v) accept true }", "declared twice"),
    ("problem p(G : Graph) { edge (u, v) }", "accept"),
    ("problem p(G : Graph) { counter c : 1..2 edge (u, v) accept true }", "contain 0"),
    ("problem p(G : Graph) { semiring Field edge (u, v) accept true }", "unknown semiring"),
    ("problem p(G : Graph) { edge (u, v) accept true } impl p { colour red }", "unknown entry"),
    ("problem p(G : Graph) { edge (u, v) accept true $ }", "unexpected character"),
])
def test_errors(src, msg):
    with pytest.raises(FdpError) as e:
        parse(src, "t.fdp")
    assert msg in str(e.value)
    assert str(e.value).startswith("t.fdp:")


def test_error_position():
    src = "problem p(G : Graph) {\n  attr d : 0..1\n  edge (u, v) requires d x = 0\n  accept true\n}"
    with pytest.raises(FdpError) as e:
        parse(src, "t.fdp")
    assert str(e.value).startswith("t.fdp:3:26:")


def test_api_matches_text():
    built = (api.problem("perfect_matchings")
             .attr("deg", 0, 1)
             .edge("u", "v", requires="deg u = 0 and deg v = 0", effect=["deg u += 1", "deg v += 1"])
             .leave("u", requires="deg u = 1")
             .accept("true", by="perfect-matching")
             .build())
    assert built == _spec("perfect_matchings").problem()


# ── milestone 1: engine E ───────────────────────────────────────────────
def _random_graph(rng, n, p):
    adj = {v: set() for v in range(n)}
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < p:
                adj[a].add(b); adj[b].add(a)
    return adj


@pytest.mark.parametrize("sf, name", _problems(), ids=lambda x: x if isinstance(x, str) else "")
@pytest.mark.parametrize("prune", [True, False])
def test_against_oracle(sf, name, prune):
    prob = sf.problem(name)
    oracle = oracles.ORACLES[name]
    rng = random.Random(hash(name) % 1000 + prune)
    for trial in range(25):
        n = rng.randint(2, 9 if name == "path_covers" else 10)
        adj = _random_graph(rng, n, rng.choice([0.3, 0.5, 0.7]))
        order = list(adj)
        if trial % 2:
            rng.shuffle(order)                       # orders with wide frontiers too
        else:
            order = bfs_order(adj)
        got, _ = count(prob, adj, order=order, prune=prune)
        assert got == oracle(adj), (name, adj, order)


def test_mod_semiring():
    prob = _spec("spanning_trees").problem()
    rng = random.Random(7)
    for _ in range(10):
        adj = _random_graph(rng, 9, 0.6)
        exact = oracles.spanning_trees(adj)
        for p in (2, 3, 101):
            assert count(prob, adj, modulus=p)[0] == exact % p


def test_mod_semiring_declared():
    src = (SPEC_DIR / "spanning_trees.fdp").read_text().replace("{\n", "{\n  semiring Mod(5)\n", 1)
    prob = parse(src).problem()
    adj = _random_graph(random.Random(3), 8, 0.7)
    assert count(prob, adj)[0] == oracles.spanning_trees(adj) % 5


def _bfile():
    out = {}
    for line in BFILE.read_text().split("\n"):
        f = line.split()
        if len(f) == 2 and not line.startswith("#"):
            out[int(f[0])] = int(f[1])
    return out


@pytest.mark.parametrize("n", range(2, 36))
def test_gn_paths_bfile(n):
    b = _bfile()
    if n not in b:
        pytest.skip("not in the b-file")
    got, _ = count(_spec("ham_paths").problem(), square_sum_graph(n))
    assert got == b[n]


@pytest.mark.parametrize("n", range(2, 23))
def test_gn_paths_unpruned_small(n):
    adj = square_sum_graph(n)
    prob = _spec("ham_paths").problem()
    assert count(prob, adj, prune=False)[0] == count(prob, adj)[0]


@pytest.mark.parametrize("n", range(2, 14))
def test_gn_against_held_karp(n):
    adj = square_sum_graph(n)
    sf = _spec("ham_paths")
    assert count(sf.problem("ham_paths"), adj)[0] == oracles.ham_paths(adj)
    assert count(sf.problem("ham_paths.cycles"), adj)[0] == oracles.ham_cycles(adj)


def test_gn_first_cycle():
    """G_32 is the first square-sum graph with a Hamiltonian cycle."""
    prob = _spec("ham_paths").problem("ham_paths.cycles")
    assert count(prob, square_sum_graph(31))[0] == 0
    assert count(prob, square_sum_graph(32))[0] > 0


def test_prunes_are_used():
    prob = _spec("ham_paths").problem()
    _, st = count(prob, square_sum_graph(20))
    assert st.pruned.get("dead_D", 0) > 0 and st.pruned.get("dead_C", 0) > 0
    _, st0 = count(prob, square_sum_graph(30), prune=False)
    _, st1 = count(prob, square_sum_graph(30))
    assert st1.total_states < st0.total_states


def test_lean_model_fingerprints():
    """The Lean model (lean/FrontierDP/Ham/Model.lean) transcribes these spec texts.
    If this fails, the spec changed: update the model and its proofs, then the
    fingerprints in lemmas.LEAN_MODELS."""
    from hamiltonian.fdp.lemmas import lean_model
    sf = _spec("ham_paths")
    assert lean_model(sf.problem("ham_paths"))
    assert lean_model(sf.problem("ham_paths.cycles"))
