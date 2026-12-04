"""Pretty printer: IR → ``.fdp`` text (Unicode by default, ``ascii=True`` for ASCII).

The output parses back to an equal IR: ``parse(pretty(s)) == s``.
"""
from __future__ import annotations

from . import ir

_UNI = {"and": "∧", "or": "∨", "not": "¬", "<=": "≤", ">=": "≥", "!=": "≠", ":=": "≔"}
# precedence: cond 0 < or 1 < and 2 < not 3 < cmp 4 < add 5 < mul 6 < unary 7 < primary 8
_PREC = {"or": 1, "and": 2, "=": 4, "!=": 4, "<": 4, "<=": 4, ">": 4, ">=": 4,
         "+": 5, "-": 5, "*": 6}


class Printer:
    def __init__(self, ascii: bool = False):
        self.ascii = ascii

    def op(self, o: str) -> str:
        return o if self.ascii else _UNI.get(o, o)

    # ── expressions ──
    def prec(self, e) -> int:
        if isinstance(e, ir.Cond):
            return 0
        if isinstance(e, ir.Binary):
            return _PREC[e.op]
        if isinstance(e, ir.Unary):
            return 3 if e.op == "not" else 7
        return 8

    def expr(self, e, need: int = 0) -> str:
        s = self._expr(e)
        return f"({s})" if self.prec(e) < need else s

    def _expr(self, e) -> str:
        if isinstance(e, ir.Num):
            return str(e.value)
        if isinstance(e, ir.BoolLit):
            return "true" if e.value else "false"
        if isinstance(e, ir.Name):
            return e.id
        if isinstance(e, ir.App):
            return f"{e.fn} {self.expr(e.arg, 8)}"
        if isinstance(e, ir.Call):
            if e.fn == "card" and len(e.args) == 1 and not e.kwargs:
                return f"|{self.expr(e.args[0])}|"
            parts = [self.expr(a) for a in e.args] + [f"{k} = {self.expr(v)}" for k, v in e.kwargs]
            return f"{e.fn}({', '.join(parts)})"
        if isinstance(e, ir.Unary):
            if e.op == "not":
                sp = " " if self.ascii else ""
                return f"{self.op('not')}{sp}{self.expr(e.arg, 3)}"
            return f"-{self.expr(e.arg, 7)}"
        if isinstance(e, ir.Binary):
            p = _PREC[e.op]
            if p == 4:                                  # comparisons do not chain
                return f"{self.expr(e.left, 5)} {self.op(e.op)} {self.expr(e.right, 5)}"
            return f"{self.expr(e.left, p)} {self.op(e.op)} {self.expr(e.right, p + 1)}"
        if isinstance(e, ir.Cond):
            return f"{self.expr(e.then, 1)} if {self.expr(e.cond, 1)} else {self.expr(e.other, 0)}"
        raise TypeError(e)

    # ── effects ──
    def effect(self, f) -> str:
        if isinstance(f, ir.If):
            return f"if {self.expr(f.cond)} then {self.effect(f.then)}"
        if isinstance(f, ir.Join):
            return f"join({f.partition}, {f.u}, {f.v})"
        if isinstance(f, ir.Update):
            return f"{self.expr(f.target)} {self.op(f.op)} {self.expr(f.value)}"
        raise TypeError(f)

    # ── clauses ──
    def clause(self, c, ind: str) -> list[str]:
        if isinstance(c, ir.Semiring):
            return [f"{ind}semiring {c.name}" + (f"({self.expr(c.arg)})" if c.arg is not None else "")]
        if isinstance(c, ir.Attr):
            return [f"{ind}attr {c.name} : {c.lo}..{c.hi}" + (f" initial {c.initial}" if c.initial else "")]
        if isinstance(c, ir.Partition):
            over = "all" if c.member is None else f"{{{c.var} : {self.expr(c.member)}}}"
            return [f"{ind}partition {c.name} over {over}" + (" acyclic" if c.acyclic else "")]
        if isinstance(c, ir.Counter):
            return [f"{ind}counter {c.name} : {c.lo}..{c.hi}"]
        if isinstance(c, ir.Rule):
            head = (f"edge ({c.params[0]}, {c.params[1]})" if c.kind == "edge"
                    else f"{c.kind} {c.params[0]}")
            out = [ind + head]
            if c.requires is not None:
                out.append(f"{ind}    requires {self.expr(c.requires)}")
            if c.effects:
                out.append(f"{ind}    effect {'; '.join(self.effect(f) for f in c.effects)}")
            return out
        if isinstance(c, ir.Accept):
            return [f"{ind}accept {self.expr(c.expr)}" + (f" by {c.lemma}" if c.lemma else "")]
        if isinstance(c, ir.Prune):
            return [f"{ind}prune {c.name}" + (f" by {c.lemma}" if c.lemma else "")]
        if isinstance(c, ir.Variant):
            out = [f"{ind}variant {c.name} {{"]
            for d in c.clauses:
                out += self.clause(d, ind + "  ")
            return out + [ind + "}"]
        raise TypeError(c)

    def problem(self, p: ir.Problem) -> str:
        out = [f"problem {p.name}({p.graph} : {p.graph_type}) {{"]
        for c in p.clauses:
            if isinstance(c, ir.Variant):
                out.append("")
            out += self.clause(c, "  ")
        return "\n".join(out + ["}"])

    def impl(self, m: ir.Impl) -> str:
        head = f"impl {m.problem}" + (f" as {m.name}" if m.name != m.problem else "") \
            + (f" extends {m.extends}" if m.extends else "")
        out = [head + " {"]
        w = max((len(e.key) for e in m.entries), default=0)
        out += [f"  {e.key.ljust(w)}  {self.expr(e.value)}" for e in m.entries]
        return "\n".join(out + ["}"])

    def file(self, sf: ir.SpecFile) -> str:
        parts = [self.problem(p) for p in sf.problems] + [self.impl(m) for m in sf.impls]
        return "\n\n".join(parts) + "\n"


def pretty(x, ascii: bool = False) -> str:
    pr = Printer(ascii)
    if isinstance(x, ir.SpecFile):
        return pr.file(x)
    if isinstance(x, ir.Problem):
        return pr.problem(x) + "\n"
    if isinstance(x, ir.Impl):
        return pr.impl(x) + "\n"
    return pr.expr(x)
