# The `.fdp` language: concrete syntax (milestones 0–1)

This is the grammar the parser in `parser.py` accepts and the printer in
`pretty.py` emits.  Design and rationale: `doc/frontier_dsl_design.md`.

## Lexical

* Comments run from `--` to the end of the line.
* Identifiers: `[A-Za-z_][A-Za-z0-9_]*`.  Integers: `[0-9]+`.
* Every Unicode operator has an ASCII spelling; both are accepted, and
  `pretty --ascii` prints the ASCII one.

  | Unicode | ASCII | | Unicode | ASCII |
  |---|---|---|---|---|
  | `∧` | `and` | | `≤` | `<=` |
  | `∨` | `or`  | | `≥` | `>=` |
  | `¬` | `not` | | `≠` | `!=` |
  | `≔` | `:=`  | | `→`, `∈` | `->`, `in` (reserved) |

* Keywords: `problem impl as extends semiring attr initial partition over all
  acyclic counter edge leave close requires effect accept prune by variant if
  then else and or not true false join in`.

## Files

```
file      ::= { problem | impl }
problem   ::= "problem" NAME "(" NAME ":" "Graph" ")" "{" { clause } "}"
impl      ::= "impl" NAME [ "as" NAME ] [ "extends" NAME ] "{" { KEY expr } "}"
```

`KEY` is one of `key value table sweep order check`.  Impl blocks are parsed
and their keys checked; their meaning is milestone 2.  Inside an impl block
attribute application (`deg u`) is off, so entries need no separators.

## Clauses

```
clause    ::= "semiring" ( "Count" | "Mod" "(" expr ")" )
            | "attr" NAME ":" INT ".." INT [ "initial" INT ]
            | "partition" NAME "over" ( "all" | "{" NAME ":" expr "}" ) [ "acyclic" ]
            | "counter" NAME ":" INT ".." INT
            | "edge" "(" NAME "," NAME ")" tail
            | "leave" NAME tail
            | "close" NAME tail                       -- NAME is a partition
            | "accept" expr [ "by" LEMMA ]
            | "prune" NAME [ "by" LEMMA ]
            | "variant" NAME "{" { clause } "}"       -- not nested
tail      ::= [ "requires" expr ] [ "effect" effect { ";" effect } ]
effect    ::= "if" expr "then" effect
            | "join" "(" NAME "," NAME "," NAME ")"   -- partition, vertex, vertex
            | NAME [ NAME ] ( "+=" | "-=" | ":=" ) expr  -- attr u ⊕= e, or counter ⊕= e
LEMMA     ::= NAME { "-" NAME }                     -- e.g. path-shape, dead-D
```

Defaults: semiring `Count`; attributes start at `initial` (default 0);
counters start at 0 and their range must contain 0.

A variant overrides clauses of the base problem: an `attr`, `partition`,
`counter` or `close` of the same name, the `edge`/`leave` rule, the `accept`
clause, the semiring; if the variant has any `prune` clause, its prunes
replace all the base problem's prunes.  `P.V` names problem P with
variant V applied.

## Expressions

Lowest to highest precedence:

```
expr      ::= or [ "if" or "else" expr ]
or        ::= and { "or" and }
and       ::= not { "and" not }
not       ::= "not" not | cmp
cmp       ::= add [ ( "=" | "!=" | "<" | "<=" | ">" | ">=" ) add ]   -- no chaining
add       ::= mul { ( "+" | "-" ) mul }
mul       ::= unary { "*" unary }
unary     ::= "-" unary | primary
primary   ::= INT | "true" | "false" | "(" expr ")" | "|" expr "|"
            | NAME "(" args ")"          -- builtin call
            | NAME NAME                  -- attribute application: deg u
            | NAME
```

Builtins: `same(π, u, v)` (bool: u and v in one block of π),
`nblocks(π)` (int), `last_step` (bool: the step introducing the last
vertex).  `|e|` is reserved.

## Static checks (resolve.py)

* Types: `int`, `bool`, `vertex`, `partition`; conditions are `bool`;
  `=`/`≠` compare equal types.
* Names: rule parameters are vertices; `close` and `accept` see only
  counters and builtins; attributes must be applied to a vertex.
* Declarations are unique; at most one partition (milestone 1); one
  `edge` rule, at most one `leave` rule; exactly one `accept` per problem
  and per variant as applied.
* `by LEMMA` must name a lemma of `lemmas.py`; a built-in prune may only
  cite its own lemma, and requires the declarations it reads (`dead_D`:
  `attr deg : 0..2`, a partition, `counter ends`; `dead_C`: the first two).
* Errors are reported as `file:line:col: message`.

## Semantics (engine E, interp.py)

Per step: introduce the vertex with the initial attributes; choose a subset
of its back edges depth-first, applying `edge (earlier, new)` for each one
chosen; let each vertex with no later neighbour leave (`leave u` is
evaluated before u is removed); apply the prunes; store the datum under its
canonical key.  After each rule the partition is normalised (members
without a block get one, non-members are dropped) and each block that has
lost all its members fires `close`.  ⊥ (no completion) results from a
failed `requires`, a value outside its range, or a `join` inside one block
of an acyclic partition.  `accept` is evaluated on the counters at the end.

## The CLI

```
python -m hamiltonian.fdp check  FILE...
python -m hamiltonian.fdp pretty FILE [--ascii]
python -m hamiltonian.fdp run    FILE [--problem NAME[.VARIANT]] (--gn N | --edges FILE)
                                 [--mod P] [--order bfs|natural] [--no-prune] [--oracle] [--stats]
```
