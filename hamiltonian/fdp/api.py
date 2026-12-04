"""Embedded builder: the same IR from Python (doc/frontier_dsl_design.md §4).

Expressions and effects are written as strings in the concrete syntax::

    from hamiltonian.fdp import api
    p = (api.problem("matchings")
           .attr("deg", 0, 1)
           .edge("u", "v", requires="deg u = 0 and deg v = 0",
                 effect=["deg u += 1", "deg v += 1"])
           .leave("u", requires="deg u = 1")
           .accept("true", by="perfect-matching")
           .build())

``build()`` resolves and checks the problem exactly as the parser does.
"""
from __future__ import annotations

from . import ir
from .parser import Parser, FdpError
from .resolve import resolve


def _expr(s: str):
    p = Parser(s, "<api>")
    e = p.expr()
    if not p.at("eof"):
        p.err("trailing text in expression")
    return e


def _effect(s: str):
    p = Parser(s, "<api>")
    f = p.effect()
    if not p.at("eof"):
        p.err("trailing text in effect")
    return f


def _effects(x):
    if x is None:
        return ()
    if isinstance(x, str):
        x = [x]
    return tuple(_effect(s) for s in x)


class ProblemBuilder:
    def __init__(self, name: str, graph: str = "G"):
        self.name, self.graph = name, graph
        self.clauses: list = []

    def semiring(self, name: str, arg=None):
        a = None if arg is None else (ir.Num(arg) if isinstance(arg, int) else ir.Name(arg))
        self.clauses.append(ir.Semiring(name, a)); return self

    def attr(self, name, lo, hi, initial=0):
        self.clauses.append(ir.Attr(name, lo, hi, initial)); return self

    def partition(self, name, over=None, acyclic=False):
        """over: None for all frontier vertices, or (var, predicate string)."""
        var, mem = (None, None) if over is None else (over[0], _expr(over[1]))
        self.clauses.append(ir.Partition(name, var, mem, acyclic)); return self

    def counter(self, name, lo, hi):
        self.clauses.append(ir.Counter(name, lo, hi)); return self

    def _rule(self, kind, params, requires, effect):
        self.clauses.append(ir.Rule(kind, tuple(params),
                                    None if requires is None else _expr(requires),
                                    _effects(effect)))
        return self

    def edge(self, u, v, requires=None, effect=None):
        return self._rule("edge", (u, v), requires, effect)

    def leave(self, u, requires=None, effect=None):
        return self._rule("leave", (u,), requires, effect)

    def close(self, partition, requires=None, effect=None):
        return self._rule("close", (partition,), requires, effect)

    def accept(self, expr, by=None):
        self.clauses.append(ir.Accept(_expr(expr), by)); return self

    def prune(self, name, by=None):
        self.clauses.append(ir.Prune(name, by)); return self

    def variant(self, name, build):
        """build: a function taking a fresh builder and adding the overriding clauses."""
        b = ProblemBuilder(name)
        build(b)
        self.clauses.append(ir.Variant(name, tuple(b.clauses))); return self

    def ir(self) -> ir.Problem:
        return ir.Problem(self.name, self.graph, "Graph", tuple(self.clauses))

    def build(self) -> ir.Problem:
        return resolve(ir.SpecFile((self.ir(),)), "<api>").problems[0]


def problem(name: str, graph: str = "G") -> ProblemBuilder:
    return ProblemBuilder(name, graph)


__all__ = ["problem", "ProblemBuilder", "FdpError"]
