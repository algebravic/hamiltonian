"""The edge-bound ordering cost (--kpw-cost edges) bounds the real work of the DP.

At every step of the pruned frontier DP, the number of state-graph edges (accepted
contributions that survive pruning) is at most B(c1, c2) * m(nb), the step cost of
kobayashi_pw.orders.make_model_edges (doc/state_model_design.md §7)."""

import pytest

orders = pytest.importorskip("kobayashi_pw.orders")
if not hasattr(orders, "make_model_edges"):
    pytest.skip("kobayashi-pw without the edge-bound cost", allow_module_level=True)

from hamiltonian.claude import ham_kpw
from hamiltonian.claude.ham_ordering import build_graph
from hamiltonian.claude.prune_study import run_dp
from hamiltonian.claude.work_model import square_sum_graph


@pytest.mark.parametrize("n", [20, 25, 30, 34])
def test_bound_holds_stepwise(n):
    adj = build_graph(n)
    g = square_sum_graph(n)
    model = orders.make_model_edges(g)
    taus = []
    r = ham_kpw.kpw_order(adj, cost="v2", max_labels=0, engine="dsl")
    taus.append(r.order)
    r = ham_kpw.kpw_order(adj, cost="edges", max_labels=0, engine="dsl")
    taus.append(r.order)
    for tau in taus:
        res = run_dp(adj, tau, prune=True)
        feats = orders.tau_features(g, tau)
        bound_total = 0.0
        for st, f in zip(res["steps"], feats):
            a, _, _ = model(f, r.pw)
            edges = st["generated"] - st["dropped"]
            assert edges <= a + 1e-9, (n, st["step"], edges, a)
            bound_total += a
        assert sum(st["generated"] - st["dropped"] for st in res["steps"]) <= bound_total


@pytest.mark.parametrize("n", [25, 30])
def test_edges_optimum_is_exact_over_dag(n):
    adj = build_graph(n)
    rd = ham_kpw.kpw_order(adj, cost="edges", max_labels=0, engine="dsl")
    rp = ham_kpw.kpw_order(adj, cost="edges", max_labels=0, engine="kopt", python=True,
                           cache_dir=None)
    assert rd.value == pytest.approx(rp.value, rel=1e-12)
