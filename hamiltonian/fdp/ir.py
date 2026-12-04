"""The intermediate representation of a frontier-DP spec (doc/frontier_dsl_design.md).

The parser builds these nodes from a ``.fdp`` file; the embedded Python API
(:mod:`.api`) builds the same nodes directly.  Equality ignores source
positions, so ``parse(pretty(spec)) == spec`` is a meaningful test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Union


@dataclass(frozen=True)
class Pos:
    line: int = 0
    col: int = 0

    def __str__(self) -> str:
        return f"{self.line}:{self.col}"


def _pos() -> Pos:
    return field(default_factory=Pos, compare=False, repr=False)


# ── expressions ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Num:
    value: int
    pos: Pos = _pos()


@dataclass(frozen=True)
class BoolLit:
    value: bool
    pos: Pos = _pos()


@dataclass(frozen=True)
class Name:
    """An identifier.  ``kind`` is filled in by resolution: 'vertex',
    'counter', 'partition', 'attr', 'builtin', 'param' or '' (unresolved)."""
    id: str
    kind: str = field(default="", compare=False)
    pos: Pos = _pos()


@dataclass(frozen=True)
class App:
    """Attribute application ``deg u``."""
    fn: str
    arg: "Expr"
    pos: Pos = _pos()


@dataclass(frozen=True)
class Call:
    """``f(a, b, key = c)``: builtins in problems, constructors in impls."""
    fn: str
    args: tuple = ()
    kwargs: tuple = ()          # ((name, Expr), ...)
    pos: Pos = _pos()


@dataclass(frozen=True)
class Unary:
    op: str                     # 'not', '-'
    arg: "Expr"
    pos: Pos = _pos()


@dataclass(frozen=True)
class Binary:
    op: str                     # 'or' 'and' '=' '!=' '<' '<=' '>' '>=' '+' '-' '*'
    left: "Expr"
    right: "Expr"
    pos: Pos = _pos()


@dataclass(frozen=True)
class Cond:
    """``a if c else b``."""
    then: "Expr"
    cond: "Expr"
    other: "Expr"
    pos: Pos = _pos()


Expr = Union[Num, BoolLit, Name, App, Call, Unary, Binary, Cond]


# ── effects ──────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Update:
    """``deg u += 1`` (target = App) or ``ends += 1`` (target = Name);
    op is '+=', '-=' or ':='."""
    target: Union[App, Name]
    op: str
    value: Expr
    pos: Pos = _pos()


@dataclass(frozen=True)
class Join:
    """``join(chain, u, v)``: merge the blocks of u and v."""
    partition: str
    u: str
    v: str
    pos: Pos = _pos()


@dataclass(frozen=True)
class If:
    """``if c then e``."""
    cond: Expr
    then: "Effect"
    pos: Pos = _pos()


Effect = Union[Update, Join, If]


# ── problem clauses ──────────────────────────────────────────────────────
@dataclass(frozen=True)
class Semiring:
    name: str                   # 'Count' | 'Mod'
    arg: Optional[Expr] = None  # modulus for Mod: Num or a parameter Name


@dataclass(frozen=True)
class Attr:
    name: str
    lo: int
    hi: int
    initial: int = 0
    pos: Pos = _pos()


@dataclass(frozen=True)
class Partition:
    """Blocks over the frontier vertices u with ``member`` (bound variable
    ``var``) true; ``member is None`` means all frontier vertices."""
    name: str
    var: Optional[str] = None
    member: Optional[Expr] = None
    acyclic: bool = False
    pos: Pos = _pos()


@dataclass(frozen=True)
class Counter:
    name: str
    lo: int
    hi: int
    pos: Pos = _pos()


@dataclass(frozen=True)
class Rule:
    """``edge (u, v)``, ``leave u`` or ``close π``: a requirement and effects."""
    kind: str                   # 'edge' | 'leave' | 'close'
    params: tuple               # ('u', 'v') | ('u',) | (partition name,)
    requires: Optional[Expr] = None
    effects: tuple = ()
    pos: Pos = _pos()


@dataclass(frozen=True)
class Accept:
    expr: Expr
    lemma: Optional[str] = None
    pos: Pos = _pos()


@dataclass(frozen=True)
class Prune:
    name: str
    lemma: Optional[str] = None
    pos: Pos = _pos()


@dataclass(frozen=True)
class Variant:
    name: str
    clauses: tuple
    pos: Pos = _pos()


Clause = Union[Semiring, Attr, Partition, Counter, Rule, Accept, Prune, Variant]


@dataclass(frozen=True)
class Problem:
    name: str
    graph: str                  # the parameter name, e.g. 'G'
    graph_type: str             # 'Graph'
    clauses: tuple
    pos: Pos = _pos()

    # convenient views (clauses keep the written order for printing)
    def of(self, cls):
        return [c for c in self.clauses if isinstance(c, cls)]

    def one(self, cls):
        xs = self.of(cls)
        return xs[0] if xs else None

    def rule(self, kind: str, param: Optional[str] = None):
        for c in self.clauses:
            if isinstance(c, Rule) and c.kind == kind and (param is None or c.params[0] == param):
                return c
        return None

    def variant(self, name: str) -> "Problem":
        """The problem with variant ``name`` applied: each clause of the
        variant replaces the clause of the same kind (and name, for attr,
        partition, counter, close); prune clauses replace all prunes."""
        vs = [c for c in self.clauses if isinstance(c, Variant) and c.name == name]
        if not vs:
            raise KeyError(f"problem {self.name} has no variant {name!r}")
        over = vs[0].clauses

        def key(c):
            if isinstance(c, (Attr, Partition, Counter)):
                return (type(c).__name__, c.name)
            if isinstance(c, Rule):
                return ("Rule", c.kind, c.params[0] if c.kind == "close" else "")
            if isinstance(c, Prune):
                return ("Prune",)
            return (type(c).__name__,)
        okeys = {key(c) for c in over}
        base = [c for c in self.clauses if not isinstance(c, Variant) and key(c) not in okeys]
        return Problem(f"{self.name}.{name}", self.graph, self.graph_type, tuple(base) + tuple(over))


# ── implementation blocks ────────────────────────────────────────────────
@dataclass(frozen=True)
class ImplEntry:
    key: str                    # 'key' 'value' 'table' 'sweep' 'order' 'check'
    value: Expr
    pos: Pos = _pos()


@dataclass(frozen=True)
class Impl:
    problem: str
    name: str
    entries: tuple
    extends: Optional[str] = None
    pos: Pos = _pos()


@dataclass(frozen=True)
class SpecFile:
    problems: tuple
    impls: tuple = ()

    def problem(self, name: Optional[str] = None) -> Problem:
        if name is None:
            if len(self.problems) != 1:
                raise KeyError("several problems; name one")
            return self.problems[0]
        base, _, var = name.partition(".")
        for p in self.problems:
            if p.name == base:
                return p.variant(var) if var else p
        raise KeyError(f"no problem {name!r}")
