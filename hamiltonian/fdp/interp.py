"""Engine E: the eager interpreter of a resolved problem (doc/frontier_dsl_design.md §5).

It is the reference semantics: slow (pure Python) but written to be read.
A *datum* at a step is: an attribute tuple for each frontier vertex, the
blocks of the partition (on its members), and the counters.  One step
introduces a vertex, chooses a subset of its back edges (depth-first, so a
rejected prefix cuts off all its extensions), lets the vertices with no
later neighbour leave, prunes, and stores the datum under its canonical key.

Events and their order, for each rule application:

* evaluate ``requires`` on the datum before the rule (else ⊥);
* run the effects in order; an attribute or counter outside its range is ⊥;
  ``join`` on an acyclic partition whose arguments are already in one block
  is ⊥;
* normalise the partition: frontier vertices satisfying the membership
  predicate and in no block get a block of their own; non-members and
  vertices that left are removed;
* each block present before the rule that now has no members (and was not
  merged into another) *vanishes*, and fires the ``close`` rule of its
  partition: its ``requires`` is evaluated (else ⊥) and its effects run.

``leave u`` is evaluated with u still present; u is then removed, which may
make its block vanish.  Accept is evaluated on the counters after the last
step, when the frontier is empty.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import ir
from .parser import FdpError
from . import prunes as _prunes


class Bottom(Exception):
    """The datum has no completion (⊥)."""


class _W:
    """A mutable working datum."""
    __slots__ = ("attrs", "lab", "ctr", "fresh", "merged")

    def __init__(self, attrs, lab, ctr, fresh):
        self.attrs, self.lab, self.ctr, self.fresh = attrs, lab, ctr, fresh
        self.merged = {}

    def copy(self) -> "_W":
        return _W(dict(self.attrs), dict(self.lab), dict(self.ctr), self.fresh)


@dataclass
class RunStats:
    steps: int = 0
    max_states: int = 0
    total_states: int = 0
    transitions: int = 0
    pruned: dict = field(default_factory=dict)
    profile: list = field(default_factory=list)       # states after each step


def bfs_order(adj: dict) -> list:
    """Best BFS order (smallest max frontier, then profile), as in ham_ordering."""
    vs = sorted(adj)
    best = None
    for s in vs:
        seen, q, h = {s}, [s], 0
        while h < len(q):
            v = q[h]; h += 1
            for w in sorted(adj[v]):
                if w not in seen:
                    seen.add(w); q.append(w)
        q += [v for v in vs if v not in seen]
        fw = frontier_widths(adj, q)
        k = (max(fw) if fw else 0, sum(fw))
        if best is None or k < best[0]:
            best = (k, q)
    return best[1] if best else []


def frontier_widths(adj: dict, order: list) -> list:
    pos = {v: i for i, v in enumerate(order)}
    last = {v: max([pos[w] for w in adj[v]] + [pos[v]]) for v in order}
    out, live = [], 0
    ends = {}
    for i, v in enumerate(order):
        live += 1
        out.append(live)                         # width while v's back edges are chosen
        ends[last[v]] = ends.get(last[v], 0) + 1
        live -= ends.pop(i, 0)
    return out


class Engine:
    def __init__(self, prob: ir.Problem, adj: dict, order: list | None = None,
                 modulus: int | None = None, params: dict | None = None,
                 prune: bool = True):
        self.p = prob
        self.adj = {v: set(ws) for v, ws in adj.items()}
        for v, ws in self.adj.items():
            for w in ws:
                if v not in self.adj.get(w, ()):
                    raise ValueError(f"adjacency is not symmetric: {v}-{w}")
                if w == v:
                    raise ValueError(f"loop at {v}")
        self.order = list(order) if order is not None else bfs_order(self.adj)
        if sorted(self.order) != sorted(self.adj):
            raise ValueError("order is not a permutation of the vertices")
        self.attrs = prob.of(ir.Attr)
        self.aidx = {a.name: i for i, a in enumerate(self.attrs)}
        self.init = tuple(a.initial for a in self.attrs)
        self.part = prob.one(ir.Partition)
        self.ctrs = prob.of(ir.Counter)
        self.cbound = {c.name: (c.lo, c.hi) for c in self.ctrs}
        self.edge = prob.rule("edge")
        self.leave = prob.rule("leave")
        self.close = prob.rule("close", self.part.name) if self.part else None
        self.accept = prob.one(ir.Accept)
        self.prunes = [c.name for c in prob.of(ir.Prune)] if prune else []
        self.modulus = modulus if modulus is not None else self._semiring_modulus(params or {})
        self.last = False
        self.stats = RunStats()

    def _semiring_modulus(self, params):
        sr = self.p.one(ir.Semiring)
        if sr is None or sr.name == "Count":
            return None
        a = sr.arg
        if isinstance(a, ir.Num):
            return a.value
        if isinstance(a, ir.Name):
            if a.id not in params:
                raise FdpError(f"semiring Mod({a.id}): give a value for {a.id}")
            return int(params[a.id])
        raise FdpError("semiring Mod needs an integer modulus")

    # ── expressions and effects ──
    def ev(self, e, w: _W, env: dict):
        t = type(e)
        if t is ir.Num or t is ir.BoolLit:
            return e.value
        if t is ir.Name:
            k = e.kind
            if k == "vertex":
                return env[e.id]
            if k == "counter":
                return w.ctr[e.id]
            if k == "partition":
                return e.id
            if e.id == "last_step":
                return self.last
            raise FdpError(f"unresolved name {e.id!r}", e.pos)
        if t is ir.App:
            return w.attrs[self.ev(e.arg, w, env)][self.aidx[e.fn]]
        if t is ir.Binary:
            op = e.op
            if op == "and":
                return bool(self.ev(e.left, w, env)) and bool(self.ev(e.right, w, env))
            if op == "or":
                return bool(self.ev(e.left, w, env)) or bool(self.ev(e.right, w, env))
            a, b = self.ev(e.left, w, env), self.ev(e.right, w, env)
            return {"=": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b,
                    "<=": lambda: a <= b, ">": lambda: a > b, ">=": lambda: a >= b,
                    "+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b}[op]()
        if t is ir.Unary:
            x = self.ev(e.arg, w, env)
            return (not x) if e.op == "not" else -x
        if t is ir.Cond:
            return self.ev(e.then, w, env) if self.ev(e.cond, w, env) else self.ev(e.other, w, env)
        if t is ir.Call:
            if e.fn == "same":
                u, v = self.ev(e.args[1], w, env), self.ev(e.args[2], w, env)
                return u in w.lab and v in w.lab and w.lab[u] == w.lab[v]
            if e.fn == "nblocks":
                return len(set(w.lab.values()))
        raise FdpError(f"cannot evaluate {e!r}", getattr(e, "pos", None))

    def do(self, f, w: _W, env: dict):
        t = type(f)
        if t is ir.If:
            if self.ev(f.cond, w, env):
                self.do(f.then, w, env)
        elif t is ir.Join:
            self._join(w, env[f.u], env[f.v])
        elif t is ir.Update:
            val = self.ev(f.value, w, env)
            tg = f.target
            if type(tg) is ir.App:
                v = self.ev(tg.arg, w, env)
                i = self.aidx[tg.fn]
                old = w.attrs[v][i]
                new = old + val if f.op == "+=" else old - val if f.op == "-=" else val
                a = self.attrs[i]
                if not (a.lo <= new <= a.hi):
                    raise Bottom
                at = list(w.attrs[v]); at[i] = new
                w.attrs[v] = tuple(at)
            else:
                old = w.ctr[tg.id]
                new = old + val if f.op == "+=" else old - val if f.op == "-=" else val
                lo, hi = self.cbound[tg.id]
                if not (lo <= new <= hi):
                    raise Bottom
                w.ctr[tg.id] = new
        else:
            raise FdpError(f"cannot run effect {f!r}")

    # ── the partition ──
    def _label(self, w: _W, u):
        if u not in w.lab:
            w.lab[u] = w.fresh
            w.fresh += 1
        return w.lab[u]

    def _join(self, w: _W, u, v):
        lu, lv = self._label(w, u), self._label(w, v)
        if lu == lv:
            if self.part.acyclic:
                raise Bottom
            return
        for x, l in w.lab.items():
            if l == lv:
                w.lab[x] = lu
        w.merged[lv] = lu

    def _member(self, w: _W, v) -> bool:
        m = self.part.member
        return True if m is None else bool(self.ev(m, w, {self.part.var: v}))

    def _normalise(self, w: _W, before: set, front):
        if self.part is None:
            return
        fs = set(front)
        for v in list(w.lab):
            if v not in fs:
                del w.lab[v]
        for v in front:
            m = self._member(w, v)
            if m and v not in w.lab:
                self._label(w, v)
            elif not m and v in w.lab:
                del w.lab[v]
        now = set(w.lab.values())
        for l in before:
            while l in w.merged:
                l = w.merged[l]
            if l not in now:
                now.add(l)                          # fire once per block
                self._fire_close(w)

    def _fire_close(self, w: _W):
        if self.close is None:
            return
        if self.close.requires is not None and not self.ev(self.close.requires, w, {}):
            raise Bottom
        for f in self.close.effects:
            self.do(f, w, {})

    def _apply(self, rule: ir.Rule, w: _W, env: dict, front, remove=None):
        before = set(w.lab.values())
        w.merged = {}
        if rule is not None:
            if rule.requires is not None and not self.ev(rule.requires, w, env):
                raise Bottom
            for f in rule.effects:
                self.do(f, w, env)
        if remove is not None:
            del w.attrs[remove]
            w.lab.pop(remove, None)
        self._normalise(w, before, front)

    # ── keys ──
    def encode(self, w: _W, front) -> tuple:
        canon, labs = {}, []
        for v in front:
            l = w.lab.get(v)
            if l is None:
                labs.append(-1)
            else:
                if l not in canon:
                    canon[l] = len(canon)
                labs.append(canon[l])
        return (tuple(w.attrs[v] for v in front), tuple(labs),
                tuple(w.ctr[c.name] for c in self.ctrs))

    def decode(self, key: tuple, front) -> _W:
        attrs, labs, ctr = key
        lab = {v: l for v, l in zip(front, labs) if l >= 0}
        return _W(dict(zip(front, attrs)), lab,
                  {c.name: x for c, x in zip(self.ctrs, ctr)}, max(labs, default=-1) + 1)

    # ── the sweep ──
    def run(self):
        order, adj = self.order, self.adj
        n = len(order)
        pos = {v: i for i, v in enumerate(order)}
        last_nb = {v: max([pos[w] for w in adj[v]] + [pos[v]]) for v in order}
        m = self.modulus
        e0 = self.edge.params if self.edge else None
        lp = self.leave.params[0] if self.leave else None

        front: list = []
        states = {self.encode(_W({}, {}, {c.name: 0 for c in self.ctrs}, 0), front): 1}
        for i, x in enumerate(order):
            self.last = (i == n - 1)
            back = [u for u in front if u in adj[x]]
            front1 = front + [x]
            leaving = [u for u in front1 if last_nb[u] <= i]
            front2 = [u for u in front1 if last_nb[u] > i]
            pctx = _prunes.StepContext(self, i, front2) if self.prunes else None
            new: dict = {}

            def finish(w: _W, val):
                w = w.copy()
                fr = list(front1)
                try:
                    for u in leaving:
                        fr.remove(u)
                        self._apply(self.leave, w, {lp: u} if lp else {}, fr, remove=u)
                except Bottom:
                    return
                for name in self.prunes:
                    if _prunes.PRUNE_FUNCS[name](pctx, w):
                        self.stats.pruned[name] = self.stats.pruned.get(name, 0) + 1
                        return
                k = self.encode(w, fr)
                s = new.get(k, 0) + val
                new[k] = s % m if m else s

            def dfs(w: _W, j: int, val):
                self.stats.transitions += 1
                if j == len(back):
                    finish(w, val)
                    return
                dfs(w, j + 1, val)                      # edge back[j] not taken
                if self.edge is None:
                    return
                w2 = w.copy()
                try:
                    self._apply(self.edge, w2, {e0[0]: back[j], e0[1]: x}, front1)
                except Bottom:
                    return
                dfs(w2, j + 1, val)

            for key, val in states.items():
                w = self.decode(key, front)
                w.attrs[x] = self.init
                try:
                    self._apply(None, w, {}, front1)
                except Bottom:
                    continue
                dfs(w, 0, val)
            states, front = new, front2
            self.stats.steps += 1
            self.stats.profile.append(len(states))
            self.stats.total_states += len(states)
            self.stats.max_states = max(self.stats.max_states, len(states))

        total = 0
        for key, val in states.items():
            w = self.decode(key, front)
            if self.accept is None or self.ev(self.accept.expr, w, {}):
                total += val
        return total % m if m else total


def count(prob: ir.Problem, adj: dict, **kw):
    """Run engine E; returns (value, stats)."""
    e = Engine(prob, adj, **kw)
    return e.run(), e.stats
