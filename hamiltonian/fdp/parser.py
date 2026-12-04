"""Lexer and recursive-descent parser for ``.fdp`` files (grammar.md).

Every Unicode operator has an ASCII spelling; both are accepted.  Errors are
raised as :class:`FdpError` with ``file:line:col``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import ir


class FdpError(Exception):
    def __init__(self, msg: str, pos: ir.Pos | None = None, file: str = "<spec>"):
        self.msg, self.pos, self.file = msg, pos, file
        loc = f"{file}:{pos.line}:{pos.col}: " if pos else f"{file}: "
        super().__init__(loc + msg)


# Unicode -> ASCII token spellings
UNI = {"∧": "and", "∨": "or", "¬": "not", "≤": "<=", "≥": ">=", "≠": "!=",
       "∈": "in", "→": "->", "≔": ":="}
KEYWORDS = {"problem", "impl", "as", "extends", "semiring", "attr", "initial", "partition",
            "over", "all", "acyclic", "counter", "edge", "leave", "close", "requires",
            "effect", "accept", "prune", "by", "variant", "if", "then", "else", "and",
            "or", "not", "true", "false", "join", "in"}
OPS = ["..", ":=", "+=", "-=", "<=", ">=", "!=", "->", "(", ")", "{", "}", ",", ":", ";",
       "=", "<", ">", "+", "-", "*", "|"]


@dataclass
class Tok:
    kind: str       # 'id' 'int' 'kw' 'op' 'eof'
    text: str
    pos: ir.Pos


def lex(src: str, file: str = "<spec>") -> list[Tok]:
    toks: list[Tok] = []
    i, line, col = 0, 1, 1
    n = len(src)
    while i < n:
        c = src[i]
        if c == "\n":
            i += 1; line += 1; col = 1; continue
        if c in " \t\r":
            i += 1; col += 1; continue
        if src.startswith("--", i):                     # comment to end of line
            j = src.find("\n", i)
            j = n if j < 0 else j
            col += j - i; i = j; continue
        pos = ir.Pos(line, col)
        if c in UNI:
            t = UNI[c]
            toks.append(Tok("kw" if t in KEYWORDS else "op", t, pos))
            i += 1; col += 1; continue
        m = re.compile(r"[A-Za-z_][A-Za-z0-9_]*").match(src, i)
        if m:
            w = m.group(0)
            toks.append(Tok("kw" if w in KEYWORDS else "id", w, pos))
            col += len(w); i = m.end(); continue
        m = re.compile(r"[0-9]+").match(src, i)
        if m:
            toks.append(Tok("int", m.group(0), pos))
            col += len(m.group(0)); i = m.end(); continue
        for op in OPS:
            if src.startswith(op, i):
                toks.append(Tok("op", op, pos))
                i += len(op); col += len(op)
                break
        else:
            raise FdpError(f"unexpected character {c!r}", pos, file)
    toks.append(Tok("eof", "", ir.Pos(line, col)))
    return toks


CLAUSE_KW = {"semiring", "attr", "partition", "counter", "edge", "leave", "close",
             "accept", "prune", "variant"}


class Parser:
    def __init__(self, src: str, file: str = "<spec>"):
        self.file = file
        self.t = lex(src, file)
        self.i = 0
        self.juxtapose = True       # 'deg u' application; off inside impl blocks

    # ── token helpers ──
    @property
    def cur(self) -> Tok:
        return self.t[self.i]

    def peek(self, k: int = 1) -> Tok:
        return self.t[min(self.i + k, len(self.t) - 1)]

    def err(self, msg: str, tok: Tok | None = None):
        tok = tok or self.cur
        raise FdpError(msg + (f" (found {tok.text!r})" if tok.text else " (found end of file)"),
                       tok.pos, self.file)

    def at(self, kind: str, text: str | None = None) -> bool:
        return self.cur.kind == kind and (text is None or self.cur.text == text)

    def accept(self, kind: str, text: str | None = None):
        if self.at(kind, text):
            tok = self.cur; self.i += 1; return tok
        return None

    def expect(self, kind: str, text: str | None = None, what: str = "") -> Tok:
        tok = self.accept(kind, text)
        if tok is None:
            self.err(f"expected {what or text or kind}")
        return tok

    def ident(self, what: str = "identifier") -> Tok:
        return self.expect("id", what=what)

    def integer(self) -> int:
        neg = self.accept("op", "-") is not None
        v = int(self.expect("int", what="integer").text)
        return -v if neg else v

    def lemma(self) -> str:
        """A lemma name: identifiers joined by '-' (e.g. path-shape, dead-D)."""
        parts = [self.ident("lemma name").text]
        while self.at("op", "-") and self.peek().kind == "id":
            self.i += 1
            parts.append(self.ident().text)
        return "-".join(parts)

    # ── file ──
    def parse_file(self) -> ir.SpecFile:
        problems, impls = [], []
        while not self.at("eof"):
            if self.at("kw", "problem"):
                problems.append(self.problem())
            elif self.at("kw", "impl"):
                impls.append(self.impl())
            else:
                self.err("expected 'problem' or 'impl'")
        return ir.SpecFile(tuple(problems), tuple(impls))

    def problem(self) -> ir.Problem:
        start = self.expect("kw", "problem")
        name = self.ident("problem name").text
        self.expect("op", "(")
        g = self.ident("graph parameter").text
        self.expect("op", ":")
        gt = self.ident("graph type").text
        self.expect("op", ")")
        self.expect("op", "{")
        clauses = self.clauses()
        self.expect("op", "}")
        return ir.Problem(name, g, gt, tuple(clauses), start.pos)

    def clauses(self) -> list:
        out = []
        while not self.at("op", "}"):
            if not (self.cur.kind == "kw" and self.cur.text in CLAUSE_KW):
                self.err("expected a clause (" + ", ".join(sorted(CLAUSE_KW)) + ")")
            out.append(getattr(self, "c_" + self.cur.text)())
        return out

    # ── clauses ──
    def c_semiring(self):
        self.expect("kw", "semiring")
        name = self.ident("semiring (Count or Mod)").text
        arg = None
        if self.accept("op", "("):
            arg = self.expr()
            self.expect("op", ")")
        return ir.Semiring(name, arg)

    def c_attr(self):
        t = self.expect("kw", "attr")
        name = self.ident().text
        self.expect("op", ":")
        lo = self.integer(); self.expect("op", ".."); hi = self.integer()
        init = 0
        if self.accept("kw", "initial"):
            init = self.integer()
        return ir.Attr(name, lo, hi, init, t.pos)

    def c_partition(self):
        t = self.expect("kw", "partition")
        name = self.ident().text
        self.expect("kw", "over")
        var = member = None
        if not self.accept("kw", "all"):
            self.expect("op", "{")
            var = self.ident("bound vertex").text
            self.expect("op", ":")
            member = self.expr()
            self.expect("op", "}")
        acyc = self.accept("kw", "acyclic") is not None
        return ir.Partition(name, var, member, acyc, t.pos)

    def c_counter(self):
        t = self.expect("kw", "counter")
        name = self.ident().text
        self.expect("op", ":")
        lo = self.integer(); self.expect("op", ".."); hi = self.integer()
        return ir.Counter(name, lo, hi, t.pos)

    def _rule_tail(self, kind, params, t):
        req = None
        effs: list = []
        if self.accept("kw", "requires"):
            req = self.expr()
        if self.accept("kw", "effect"):
            effs.append(self.effect())
            while self.accept("op", ";"):
                effs.append(self.effect())
        return ir.Rule(kind, tuple(params), req, tuple(effs), t.pos)

    def c_edge(self):
        t = self.expect("kw", "edge")
        self.expect("op", "(")
        u = self.ident("vertex").text
        self.expect("op", ",")
        v = self.ident("vertex").text
        self.expect("op", ")")
        return self._rule_tail("edge", (u, v), t)

    def c_leave(self):
        t = self.expect("kw", "leave")
        return self._rule_tail("leave", (self.ident("vertex").text,), t)

    def c_close(self):
        t = self.expect("kw", "close")
        return self._rule_tail("close", (self.ident("partition").text,), t)

    def c_accept(self):
        t = self.expect("kw", "accept")
        e = self.expr()
        lem = self.lemma() if self.accept("kw", "by") else None
        return ir.Accept(e, lem, t.pos)

    def c_prune(self):
        t = self.expect("kw", "prune")
        name = self.ident("prune name").text
        lem = self.lemma() if self.accept("kw", "by") else None
        return ir.Prune(name, lem, t.pos)

    def c_variant(self):
        t = self.expect("kw", "variant")
        name = self.ident().text
        self.expect("op", "{")
        cl = self.clauses()
        self.expect("op", "}")
        if any(isinstance(c, ir.Variant) for c in cl):
            raise FdpError("variants cannot be nested", t.pos, self.file)
        return ir.Variant(name, tuple(cl), t.pos)

    # ── effects ──
    def effect(self):
        t = self.cur
        if self.accept("kw", "if"):
            c = self.expr()
            self.expect("kw", "then")
            return ir.If(c, self.effect(), t.pos)
        if self.accept("kw", "join"):
            self.expect("op", "(")
            p = self.ident("partition").text; self.expect("op", ",")
            u = self.ident("vertex").text; self.expect("op", ",")
            v = self.ident("vertex").text; self.expect("op", ")")
            return ir.Join(p, u, v, t.pos)
        name = self.ident("attribute or counter")
        if self.at("id"):
            target = ir.App(name.text, ir.Name(self.ident().text, pos=self.t[self.i - 1].pos), name.pos)
        else:
            target = ir.Name(name.text, pos=name.pos)
        op = self.cur
        if not (op.kind == "op" and op.text in ("+=", "-=", ":=")):
            self.err("expected '+=', '-=' or ':='")
        self.i += 1
        return ir.Update(target, op.text, self.expr(), t.pos)

    # ── expressions (precedence climbing) ──
    def expr(self):
        e = self.e_or()
        if self.at("kw", "if"):
            t = self.cur; self.i += 1
            c = self.e_or()
            self.expect("kw", "else")
            return ir.Cond(e, c, self.expr(), t.pos)
        return e

    def e_or(self):
        e = self.e_and()
        while self.at("kw", "or"):
            t = self.cur; self.i += 1
            e = ir.Binary("or", e, self.e_and(), t.pos)
        return e

    def e_and(self):
        e = self.e_not()
        while self.at("kw", "and"):
            t = self.cur; self.i += 1
            e = ir.Binary("and", e, self.e_not(), t.pos)
        return e

    def e_not(self):
        if self.at("kw", "not"):
            t = self.cur; self.i += 1
            return ir.Unary("not", self.e_not(), t.pos)
        return self.e_cmp()

    def e_cmp(self):
        e = self.e_add()
        if self.cur.kind == "op" and self.cur.text in ("=", "!=", "<", "<=", ">", ">="):
            t = self.cur; self.i += 1
            e = ir.Binary(t.text, e, self.e_add(), t.pos)
            if self.cur.kind == "op" and self.cur.text in ("=", "!=", "<", "<=", ">", ">="):
                self.err("comparisons do not chain; use 'and'")
        return e

    def e_add(self):
        e = self.e_mul()
        while self.cur.kind == "op" and self.cur.text in ("+", "-"):
            t = self.cur; self.i += 1
            e = ir.Binary(t.text, e, self.e_mul(), t.pos)
        return e

    def e_mul(self):
        e = self.e_unary()
        while self.at("op", "*"):
            t = self.cur; self.i += 1
            e = ir.Binary("*", e, self.e_unary(), t.pos)
        return e

    def e_unary(self):
        if self.at("op", "-"):
            t = self.cur; self.i += 1
            return ir.Unary("-", self.e_unary(), t.pos)
        return self.e_primary()

    def e_primary(self):
        t = self.cur
        if self.accept("int"):
            return ir.Num(int(t.text), t.pos)
        if self.accept("kw", "true"):
            return ir.BoolLit(True, t.pos)
        if self.accept("kw", "false"):
            return ir.BoolLit(False, t.pos)
        if self.accept("op", "("):
            e = self.expr()
            self.expect("op", ")")
            return e
        if self.accept("op", "|"):                      # |e|: size of a set-valued builtin
            e = self.expr()
            self.expect("op", "|")
            return ir.Call("card", (e,), (), t.pos)
        if self.at("id"):
            self.i += 1
            if self.accept("op", "("):                  # call with positional / keyword args
                args, kwargs = [], []
                if not self.at("op", ")"):
                    while True:
                        if self.at("id") and self.peek().kind == "op" and self.peek().text == "=":
                            k = self.ident().text; self.expect("op", "=")
                            kwargs.append((k, self.expr()))
                        else:
                            if kwargs:
                                self.err("positional argument after keyword argument")
                            args.append(self.expr())
                        if not self.accept("op", ","):
                            break
                self.expect("op", ")")
                return ir.Call(t.text, tuple(args), tuple(kwargs), t.pos)
            if self.juxtapose and self.at("id"):        # attribute application: deg u
                a = self.cur; self.i += 1
                return ir.App(t.text, ir.Name(a.text, pos=a.pos), t.pos)
            return ir.Name(t.text, pos=t.pos)
        self.err("expected an expression")

    # ── impl blocks ──
    def impl(self) -> ir.Impl:
        t = self.expect("kw", "impl")
        prob = self.ident("problem name").text
        name = prob
        if self.accept("kw", "as"):
            name = self.ident("implementation name").text
        ext = self.ident().text if self.accept("kw", "extends") else None
        self.expect("op", "{")
        entries = []
        self.juxtapose = False
        while not self.at("op", "}"):
            k = self.ident("impl entry (key, value, table, sweep, order, check)")
            entries.append(ir.ImplEntry(k.text, self.expr(), k.pos))
        self.juxtapose = True
        self.expect("op", "}")
        return ir.Impl(prob, name, tuple(entries), ext, t.pos)


def parse(src: str, file: str = "<spec>") -> ir.SpecFile:
    """Parse and resolve a spec file (raises FdpError)."""
    from .resolve import resolve
    sf = Parser(src, file).parse_file()
    return resolve(sf, file)


def parse_file(path) -> ir.SpecFile:
    from pathlib import Path
    p = Path(path)
    return parse(p.read_text(), str(p))
