"""Upper bound pw(G(n)) <= ceil(n/q) (pw(H_q) + 1) (doc/square_sum_bounds.tex,
Proposition prop:pwupper).

H_q is the graph on Z/q with r ~ s (r != s) when r + s is a square mod q.
Listing the residue classes of G(n) in an ordering of H_q of vertex
separation w gives an ordering of G(n) of vertex separation at most
ceil(n/q) (w + 1).  This module checks the certificate for q = 96
(data/bounds/pw_upper_h96.txt, w = 31), the hand case q = 4 (w = 1), and
evaluates the blown-up orderings on G(n) itself.

    python -m hamiltonian.bounds.pw_upper            # checks + table
"""
from __future__ import annotations

from math import ceil, isqrt
from pathlib import Path

DATA = Path(__file__).resolve().parents[2] / "data" / "bounds"


def hq(q: int) -> dict[int, list[int]]:
    sq = {k * k % q for k in range(q)}
    return {r: [s for s in range(q) if s != r and (r + s) % q in sq] for r in range(q)}


def gn(n: int) -> dict[int, list[int]]:
    sq = [k * k for k in range(2, isqrt(2 * n) + 2)]
    return {x: [s - x for s in sq if 1 <= s - x <= n and s - x != x] for x in range(1, n + 1)}


def vsep(adj: dict, order: list) -> int:
    """Vertex separation: max over prefixes of #placed vertices with an
    unplaced neighbour."""
    pos = {v: i for i, v in enumerate(order)}
    assert len(pos) == len(adj) == len(order)
    last = {v: max([pos[w] for w in adj[v]] + [pos[v]]) for v in order}
    live = best = 0
    ends: dict[int, int] = {}
    for i, v in enumerate(order):
        if last[v] > i:
            live += 1
            ends[last[v]] = ends.get(last[v], 0) + 1
        live -= ends.pop(i, 0)
        best = max(best, live)
    return best


def certificate(q: int = 96) -> list[int]:
    lines = [l for l in (DATA / f"pw_upper_h{q}.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")]
    return [int(t) for t in lines[0].split()]


def blowup(n: int, q: int, horder: list[int]) -> list[int]:
    return [x for c in horder for x in range(1, n + 1) if x % q == c]


def main() -> None:
    assert vsep(hq(4), [0, 1, 3, 2]) == 1
    h96 = certificate(96)
    w = vsep(hq(96), h96)
    print(f"H_96 certificate: vertex separation {w}")
    assert w == 31
    for n in (500, 2000, 8000, 20000):
        v = vsep(gn(n), blowup(n, 96, h96))
        b = ceil(n / 96) * (w + 1)
        print(f"n={n:6d}: blown-up ordering {v} = {v / n:.4f} n; bound {b} = {b / n:.4f} n")
        assert v <= b


if __name__ == "__main__":
    main()
