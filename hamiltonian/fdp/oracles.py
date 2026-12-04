"""Independent exact counts for checking engine E on small graphs.

Graphs are adjacency dicts {vertex: set of neighbours}.  All counts are of
edge sets (undirected objects).
"""
from __future__ import annotations

from fractions import Fraction


def _index(adj):
    vs = sorted(adj, key=str)
    ix = {v: i for i, v in enumerate(vs)}
    nb = [sum(1 << ix[w] for w in adj[v]) for v in vs]
    return len(vs), nb


def ham_paths(adj) -> int:
    """Hamiltonian paths (Held–Karp over subsets; each path counted once)."""
    n, nb = _index(adj)
    if n == 0:
        return 0
    if n == 1:
        return 1
    full = (1 << n) - 1
    dp = [[0] * n for _ in range(1 << n)]
    for v in range(n):
        dp[1 << v][v] = 1
    for S in range(1, 1 << n):
        row = dp[S]
        for v in range(n):
            c = row[v]
            if c:
                free = nb[v] & ~S
                while free:
                    b = free & -free
                    free ^= b
                    dp[S | b][b.bit_length() - 1] += c
    return sum(dp[full]) // 2


def ham_cycles(adj) -> int:
    """Hamiltonian cycles (n ≥ 3; each cycle counted once)."""
    n, nb = _index(adj)
    if n < 3:
        return 0
    full = (1 << n) - 1
    dp = [[0] * n for _ in range(1 << n)]
    dp[1][0] = 1
    for S in range(1, 1 << n, 2):
        row = dp[S]
        for v in range(n):
            c = row[v]
            if c:
                free = nb[v] & ~S
                while free:
                    b = free & -free
                    free ^= b
                    dp[S | b][b.bit_length() - 1] += c
    return sum(dp[full][v] for v in range(1, n) if nb[v] & 1) // 2


def spanning_trees(adj) -> int:
    """Matrix-tree theorem: a cofactor of the Laplacian (exact rationals)."""
    vs = sorted(adj, key=str)
    n = len(vs)
    if n <= 1:
        return 1 if n == 1 else 0
    ix = {v: i for i, v in enumerate(vs)}
    L = [[Fraction(0)] * (n - 1) for _ in range(n - 1)]
    for v in vs[1:]:
        i = ix[v] - 1
        L[i][i] = Fraction(len(adj[v]))
        for w in adj[v]:
            j = ix[w] - 1
            if j >= 0:
                L[i][j] -= 1
    det = Fraction(1)
    m = n - 1
    for c in range(m):
        p = next((r for r in range(c, m) if L[r][c] != 0), None)
        if p is None:
            return 0
        if p != c:
            L[c], L[p] = L[p], L[c]
            det = -det
        det *= L[c][c]
        for r in range(c + 1, m):
            f = L[r][c] / L[c][c]
            if f:
                for k in range(c, m):
                    L[r][k] -= f * L[c][k]
    assert det.denominator == 1
    return int(det)


def perfect_matchings(adj) -> int:
    n, nb = _index(adj)

    def rec(S):                     # S = unmatched set
        if S == 0:
            return 1
        v = (S & -S).bit_length() - 1
        rest = S & ~(1 << v)
        tot, cand = 0, nb[v] & rest
        while cand:
            b = cand & -cand
            cand ^= b
            tot += rec(rest & ~b)
        return tot
    return rec((1 << n) - 1)


def path_covers(adj) -> int:
    """Edge sets in which every vertex has degree ≤ 2 and there is no cycle
    (spanning linear forests; isolated vertices are trivial paths)."""
    vs = sorted(adj, key=str)
    ix = {v: i for i, v in enumerate(vs)}
    edges = sorted({(min(ix[v], ix[w]), max(ix[v], ix[w])) for v in vs for w in adj[v]})
    deg = [0] * len(vs)
    parent = list(range(len(vs)))

    def find(x):
        while parent[x] != x:
            x = parent[x]
        return x

    def rec(k):
        if k == len(edges):
            return 1
        tot = rec(k + 1)
        a, b = edges[k]
        if deg[a] < 2 and deg[b] < 2:
            ra, rb = find(a), find(b)
            if ra != rb:
                deg[a] += 1; deg[b] += 1; parent[ra] = rb
                tot += rec(k + 1)
                deg[a] -= 1; deg[b] -= 1; parent[ra] = ra
        return tot
    return rec(0)


ORACLES = {"ham_paths": ham_paths, "ham_paths.cycles": ham_cycles,
           "spanning_trees": spanning_trees, "perfect_matchings": perfect_matchings,
           "path_covers": path_covers}
