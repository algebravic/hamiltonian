"""eplus_compare: frontier duality and the E+ output parser."""
from hamiltonian.claude.eplus_compare import eplus_frontier, our_frontier, parse_eplus, parse_time
from hamiltonian.claude.ham_ordering import build_graph


def test_frontier_duality():
    adj = build_graph(30)
    order = list(range(1, 31))[::3] + [v for v in range(1, 31) if v % 3 != 1]
    q = eplus_frontier(adj, order[::-1])        # E+ under the reversed order
    ours = our_frontier(adj, order)
    # E+ after m vertices of reverse(order) = ours after n - m vertices of order, plus n+1
    assert q == [f + 1 for f in ours[::-1]]


ERR = """
The frontier for 1-classes is ! 9 16.
There are 3 1-classes,
 resulting from 4 contributions and filling 9 pointers.
That's all; there are no 22-configs!
Storage requirements: 99 memsize, 4 deg, 7 wtsize, 18 maxprec.
        2.50 real         2.00 user         0.10 sys
             1073741824  maximum resident set size
"""


def test_parse_eplus():
    e = parse_eplus("There are 3 Hamiltonian 23-paths.\n", ERR)
    assert e["paths"] == {23: 3} and e["finished"]
    assert e["steps"][1] == {"q": 3, "classes": 3, "contribs": 4, "pointers": 9}
    assert e["maxmemptr"] == 99 and e["maxwtptr"] == 7
    assert e["wall_s"] == 2.5 and e["rss_gb"] == 1.0
    assert parse_time("\tElapsed (wall clock) time (h:mm:ss or m:ss): 1:02.5\n"
                      "\tMaximum resident set size (kbytes): 1048576\n") == (62.5, 1.0)
