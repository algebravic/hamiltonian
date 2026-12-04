"""Command line: ``python -m hamiltonian.fdp {check,pretty,run} ...``.

  check  FILE...                       parse and check; list lemma uses
  pretty FILE [--ascii]                print in canonical form
  run    FILE [--problem NAME] (--gn N | --edges FILE) [--mod P] [--order bfs|natural]
         [--no-prune] [--oracle] [--stats]
"""
from __future__ import annotations

import argparse
import sys
import time

from . import ir
from .interp import count, bfs_order, frontier_widths
from .lemmas import LEMMAS, LEAN_COUNT, PRUNES, lean_model, lean_status
from .parser import FdpError, parse_file
from .pretty import pretty
from . import oracles


def square_sum_graph(n: int) -> dict:
    from math import isqrt
    adj = {v: set() for v in range(1, n + 1)}
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            r = isqrt(i + j)
            if r * r == i + j:
                adj[i].add(j); adj[j].add(i)
    return adj


def read_edges(path: str) -> dict:
    adj: dict = {}
    for line in open(path):
        line = line.split("#")[0].split()
        if not line:
            continue
        if len(line) == 1:
            adj.setdefault(line[0], set()); continue
        a, b = line[:2]
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def _report(sf: ir.SpecFile) -> str:
    out = []
    for p in sf.problems:
        names = [p.name] + [f"{p.name}.{v.name}" for v in p.of(ir.Variant)]
        for nm in names:
            q = sf.problem(nm)
            out.append(f"problem {nm}: ok")
            if lean_model(q) and nm in LEAN_COUNT:
                out.append(f"  count proved in Lean: {LEAN_COUNT[nm]} (lean/FrontierDP)")
            for c in q.clauses:
                lem = None
                if isinstance(c, ir.Accept):
                    lem, what = c.lemma, "accept"
                elif isinstance(c, ir.Prune):
                    lem, what = c.lemma or PRUNES[c.name][0], f"prune {c.name}"
                else:
                    continue
                if lem:
                    L = LEMMAS[lem]
                    pf = lean_status(lem, q)
                    if pf:
                        out.append(f"  {what}: {lem} [{L.obligation}] proved in Lean: {pf}")
                    else:
                        out.append(f"  {what}: {lem} [{L.obligation}] assumes: {L.hypothesis}")
                else:
                    out.append(f"  {what}: no lemma cited (obligation unchecked)")
    for m in sf.impls:
        out.append(f"impl {m.name} of {m.problem}: parsed ({len(m.entries)} entries; "
                   "code generation is milestone 2)")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hamiltonian.fdp")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("files", nargs="+")
    p = sub.add_parser("pretty"); p.add_argument("file"); p.add_argument("--ascii", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("file")
    r.add_argument("--problem", help="problem name, or NAME.VARIANT")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--gn", type=int, help="the square-sum graph G_n")
    g.add_argument("--edges", help="edge list file: 'a b' per line (a lone name is a vertex)")
    r.add_argument("--mod", type=int, help="count modulo P (semiring Mod(P))")
    r.add_argument("--order", choices=["bfs", "natural"], default="bfs")
    r.add_argument("--no-prune", action="store_true")
    r.add_argument("--oracle", action="store_true", help="also run the independent oracle")
    r.add_argument("--stats", action="store_true")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "check":
            for f in a.files:
                print(f"{f}:"); print(_report(parse_file(f)))
        elif a.cmd == "pretty":
            sys.stdout.write(pretty(parse_file(a.file), ascii=a.ascii))
        else:
            sf = parse_file(a.file)
            prob = sf.problem(a.problem)
            adj = square_sum_graph(a.gn) if a.gn else read_edges(a.edges)
            order = bfs_order(adj) if a.order == "bfs" else sorted(adj, key=str)
            t = time.time()
            val, st = count(prob, adj, order=order, modulus=a.mod, prune=not a.no_prune)
            dt = time.time() - t
            print(f"{prob.name}: {val}")
            if a.stats:
                fw = frontier_widths(adj, order)
                print(f"  vertices {len(adj)}, max frontier {max(fw, default=0)}, "
                      f"max states {st.max_states}, total states {st.total_states}, "
                      f"transitions {st.transitions}, pruned {st.pruned}, {dt:.2f} s")
            if a.oracle:
                key = prob.name
                if key not in oracles.ORACLES:
                    print(f"  no oracle for {key}"); return 0
                o = oracles.ORACLES[key](adj)
                o = o % a.mod if a.mod else o
                print(f"  oracle: {o} {'(agrees)' if o == val else '(DISAGREES)'}")
                return 0 if o == val else 1
    except FdpError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
