"""Name resolution and type checking: AST → resolved IR (Name.kind filled in).

Types: 'int', 'bool', 'vertex', 'partition'.  Errors are FdpError with
positions.  Each problem is checked as written and with each of its
variants applied.
"""
from __future__ import annotations

from dataclasses import replace

from . import ir
from .lemmas import LEMMAS, PRUNES
from .parser import FdpError

BUILTINS = {
    # name: (argument types, result type)
    "same": (("partition", "vertex", "vertex"), "bool"),
    "nblocks": (("partition",), "int"),
}
IMPL_KEYS = {"key", "value", "table", "sweep", "order", "check"}
SEMIRINGS = {"Count": 0, "Mod": 1}


class _Scope:
    def __init__(self, prob: ir.Problem, vertices=(), file="<spec>"):
        self.attrs = {a.name: a for a in prob.of(ir.Attr)}
        self.parts = {p.name: p for p in prob.of(ir.Partition)}
        self.counters = {c.name: c for c in prob.of(ir.Counter)}
        self.vertices = set(vertices)
        self.file = file

    def err(self, msg, pos):
        raise FdpError(msg, pos, self.file)

    def expr(self, e, want: str | None = None):
        """Return (resolved expr, type)."""
        r, t = self._expr(e)
        if want and t != want:
            self.err(f"expected a {want} expression, found {t}", getattr(e, "pos", None))
        return r, t

    def _expr(self, e):
        if isinstance(e, ir.Num):
            return e, "int"
        if isinstance(e, ir.BoolLit):
            return e, "bool"
        if isinstance(e, ir.Name):
            if e.id in self.vertices:
                return replace(e, kind="vertex"), "vertex"
            if e.id in self.counters:
                return replace(e, kind="counter"), "int"
            if e.id in self.parts:
                return replace(e, kind="partition"), "partition"
            if e.id == "last_step":
                return replace(e, kind="builtin"), "bool"
            if e.id in self.attrs:
                self.err(f"attribute {e.id!r} needs a vertex: write '{e.id} u'", e.pos)
            self.err(f"unknown name {e.id!r}", e.pos)
        if isinstance(e, ir.App):
            if e.fn not in self.attrs:
                self.err(f"{e.fn!r} is not an attribute", e.pos)
            a, _ = self.expr(e.arg, "vertex")
            return replace(e, arg=a), "int"
        if isinstance(e, ir.Call):
            if e.fn == "card":
                self.err("|...| is not supported in problems yet", e.pos)
            if e.fn not in BUILTINS:
                self.err(f"unknown function {e.fn!r} (builtins: {', '.join(sorted(BUILTINS))})", e.pos)
            if e.kwargs:
                self.err(f"{e.fn} takes no keyword arguments", e.pos)
            ats, rt = BUILTINS[e.fn]
            if len(e.args) != len(ats):
                self.err(f"{e.fn} takes {len(ats)} arguments", e.pos)
            args = tuple(self.expr(a, t)[0] for a, t in zip(e.args, ats))
            return replace(e, args=args), rt
        if isinstance(e, ir.Unary):
            if e.op == "not":
                return replace(e, arg=self.expr(e.arg, "bool")[0]), "bool"
            return replace(e, arg=self.expr(e.arg, "int")[0]), "int"
        if isinstance(e, ir.Binary):
            if e.op in ("and", "or"):
                return replace(e, left=self.expr(e.left, "bool")[0],
                               right=self.expr(e.right, "bool")[0]), "bool"
            if e.op in ("=", "!="):
                l, lt = self.expr(e.left)
                r, rt = self.expr(e.right)
                if lt != rt or lt not in ("int", "bool", "vertex"):
                    self.err(f"cannot compare {lt} with {rt}", e.pos)
                return replace(e, left=l, right=r), "bool"
            l = self.expr(e.left, "int")[0]
            r = self.expr(e.right, "int")[0]
            return replace(e, left=l, right=r), ("bool" if e.op in ("<", "<=", ">", ">=") else "int")
        if isinstance(e, ir.Cond):
            c = self.expr(e.cond, "bool")[0]
            a, at = self.expr(e.then)
            b, bt = self.expr(e.other)
            if at != bt:
                self.err("both branches of 'if … else' must have the same type", e.pos)
            return replace(e, then=a, cond=c, other=b), at
        self.err(f"unexpected expression {e!r}", getattr(e, "pos", None))

    def effect(self, f):
        if isinstance(f, ir.If):
            return replace(f, cond=self.expr(f.cond, "bool")[0], then=self.effect(f.then))
        if isinstance(f, ir.Join):
            if f.partition not in self.parts:
                self.err(f"unknown partition {f.partition!r}", f.pos)
            for x in (f.u, f.v):
                if x not in self.vertices:
                    self.err(f"{x!r} is not a vertex of this rule", f.pos)
            return f
        if isinstance(f, ir.Update):
            t = f.target
            if isinstance(t, ir.App):
                tt = self.expr(t)[0]
            else:
                if t.id not in self.counters:
                    self.err(f"{t.id!r} is not a counter (attributes need a vertex: 'deg u')", t.pos)
                tt = replace(t, kind="counter")
            return replace(f, target=tt, value=self.expr(f.value, "int")[0])
        self.err(f"unexpected effect {f!r}", getattr(f, "pos", None))


def _check_problem(p: ir.Problem, file: str) -> ir.Problem:
    def err(msg, pos=None):
        raise FdpError(f"problem {p.name}: {msg}", pos or p.pos, file)

    if p.graph_type != "Graph":
        err(f"graph type must be Graph (found {p.graph_type})")
    seen = {}
    for c in p.clauses:
        if isinstance(c, (ir.Attr, ir.Partition, ir.Counter)):
            k = (type(c).__name__, c.name)
            if c.name in seen:
                err(f"{c.name!r} is declared twice", c.pos)
            seen[c.name] = k
    if len(p.of(ir.Semiring)) > 1:
        err("more than one semiring")
    sr = p.one(ir.Semiring)
    if sr and sr.name not in SEMIRINGS:
        err(f"unknown semiring {sr.name!r} (Count or Mod(p))")
    if sr and (sr.arg is None) != (SEMIRINGS[sr.name] == 0):
        err(f"{sr.name} takes {SEMIRINGS[sr.name]} argument(s)")
    for a in p.of(ir.Attr):
        if not (a.lo <= a.initial <= a.hi):
            err(f"attr {a.name}: initial value outside {a.lo}..{a.hi}", a.pos)
    for c in p.of(ir.Counter):
        if c.lo > 0 or c.hi < 0:
            err(f"counter {c.name}: range must contain 0 (counters start at 0)", c.pos)
    if len(p.of(ir.Partition)) > 1:
        err("at most one partition is supported (milestone 1)")
    for k in ("edge", "leave"):
        if sum(1 for r in p.of(ir.Rule) if r.kind == k) > 1:
            err(f"more than one {k} rule")
    if not p.rule("edge"):
        err("no edge rule")
    if len(p.of(ir.Accept)) != 1 and not any(isinstance(c, ir.Variant) for c in p.clauses):
        err("exactly one accept clause is required")

    out = []
    for c in p.clauses:
        if isinstance(c, ir.Partition):
            if c.member is not None:
                c = replace(c, member=_Scope(p, (c.var,), file).expr(c.member, "bool")[0])
        elif isinstance(c, ir.Rule):
            if c.kind == "close":
                if c.params[0] not in {q.name for q in p.of(ir.Partition)}:
                    err(f"close: unknown partition {c.params[0]!r}", c.pos)
                sc = _Scope(p, (), file)
            else:
                if len(set(c.params)) != len(c.params):
                    err(f"{c.kind}: repeated vertex name", c.pos)
                sc = _Scope(p, c.params, file)
            req = sc.expr(c.requires, "bool")[0] if c.requires is not None else None
            c = replace(c, requires=req, effects=tuple(sc.effect(f) for f in c.effects))
        elif isinstance(c, ir.Accept):
            if c.lemma and c.lemma not in LEMMAS:
                err(f"unknown lemma {c.lemma!r}", c.pos)
            c = replace(c, expr=_Scope(p, (), file).expr(c.expr, "bool")[0])
        elif isinstance(c, ir.Prune):
            if c.name not in PRUNES:
                err(f"unknown prune {c.name!r} (built-in: {', '.join(sorted(PRUNES))})", c.pos)
            if c.lemma and c.lemma not in LEMMAS:
                err(f"unknown lemma {c.lemma!r}", c.pos)
            if c.lemma and c.lemma != PRUNES[c.name][0]:
                err(f"prune {c.name} is justified by {PRUNES[c.name][0]}, not {c.lemma}", c.pos)
            attrs = {a.name: a for a in p.of(ir.Attr)}
            if "deg" not in attrs or attrs["deg"].hi != 2 or not p.of(ir.Partition) \
                    or (c.name == "dead_D" and "ends" not in {k.name for k in p.of(ir.Counter)}):
                err(f"prune {c.name} needs {PRUNES[c.name][1]}", c.pos)
        out.append(c)
    return replace(p, clauses=tuple(out))


def _check_impl(m: ir.Impl, probs: dict, file: str) -> ir.Impl:
    if m.problem not in probs:
        raise FdpError(f"impl {m.name}: no problem {m.problem!r}", m.pos, file)
    for e in m.entries:
        if e.key not in IMPL_KEYS:
            raise FdpError(f"impl {m.name}: unknown entry {e.key!r} "
                           f"(one of {', '.join(sorted(IMPL_KEYS))})", e.pos, file)
    return m


def resolve(sf: ir.SpecFile, file: str = "<spec>") -> ir.SpecFile:
    probs = {}
    for p in sf.problems:
        if p.name in probs:
            raise FdpError(f"problem {p.name} defined twice", p.pos, file)
        rp = _check_problem(p, file)
        for v in rp.of(ir.Variant):                 # check each variant as applied
            merged = rp.variant(v.name)
            chk = _check_problem(merged, file)
            if len(chk.of(ir.Accept)) != 1:
                raise FdpError(f"variant {v.name}: exactly one accept clause is required", v.pos, file)
        # store variants resolved too
        cl = []
        for c in rp.clauses:
            if isinstance(c, ir.Variant):
                merged = _check_problem(rp.variant(c.name), file)
                keep = []
                for vc in c.clauses:
                    # take the resolved version of each overriding clause
                    keep.append(next(m for m in merged.clauses if type(m) is type(vc) and _same_slot(m, vc)))
                c = replace(c, clauses=tuple(keep))
            cl.append(c)
        probs[p.name] = replace(rp, clauses=tuple(cl))
    impls = tuple(_check_impl(m, probs, file) for m in sf.impls)
    return ir.SpecFile(tuple(probs[p.name] for p in sf.problems), impls)


def _same_slot(a, b) -> bool:
    if isinstance(a, (ir.Attr, ir.Partition, ir.Counter)):
        return a.name == b.name
    if isinstance(a, ir.Rule):
        return a.kind == b.kind and (a.kind != "close" or a.params == b.params)
    if isinstance(a, ir.Prune):
        return a.name == b.name
    return True
