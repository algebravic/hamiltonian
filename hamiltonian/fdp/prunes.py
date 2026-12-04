"""Built-in prunes (lemmas dead-D and dead-C; Du's two tests).

Both are *sound*: a pruned datum has no completion, for the problem shapes
named in their lemmas (paths for dead_D; paths or cycles for dead_C).  They
run on the datum after the leaves of a step.  Per-step data that does not
depend on the datum is computed once, in :class:`StepContext`.

dead_D.  A vertex whose final degree is at most 1 is a path end.  Forced
  ends: those that already left (counter ``ends``), frontier vertices of
  degree 0 with one later neighbour, and unplaced vertices of degree ≤ 1 in
  G.  More than two ⇒ no spanning path.

dead_C.  Let F' be the frontier vertices with degree < 2 and U the unplaced
  vertices.  Every future edge has an end in U and the other in F' ∪ U;
  every unfinished component of the current edge set meets F'.  Join the
  members of each block (chain) together.  If F' ∪ U is non-empty and the
  resulting graph is disconnected, the final edge set is disconnected.
"""
from __future__ import annotations


class StepContext:
    def __init__(self, eng, i: int, front: list):
        self.eng = eng
        order, adj = eng.order, eng.adj
        self.front = front
        self.U = order[i + 1:]
        uset = set(self.U)
        self.deg_i = eng.aidx.get("deg")
        # future neighbours of each frontier vertex
        self.fut = {u: sum(1 for w in adj[u] if w in uset) for u in front}
        self.low_unplaced = sum(1 for w in self.U if len(adj[w]) <= 1)
        # components of G[U]
        parent = {w: w for w in self.U}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for w in self.U:
            for z in adj[w]:
                if z in uset:
                    a, b = find(w), find(z)
                    if a != b:
                        parent[a] = b
        roots = sorted({find(w) for w in self.U}, key=str)
        cid = {r: k for k, r in enumerate(roots)}
        self.ncomp = len(roots)
        self.touch = {u: {cid[find(w)] for w in adj[u] if w in uset} for u in front}


def dead_D(ctx: StepContext, w) -> bool:
    d = ctx.deg_i
    forced = w.ctr.get("ends", 0) + ctx.low_unplaced
    for u in ctx.front:
        if w.attrs[u][d] == 0 and ctx.fut[u] == 1:
            forced += 1
    return forced > 2


def dead_C(ctx: StepContext, w) -> bool:
    d = ctx.deg_i
    fp = [u for u in ctx.front if w.attrs[u][d] < 2]
    k = ctx.ncomp
    if not fp and k <= 1:
        return False
    # nodes: 0..k-1 the components of G[U]; k.. the vertices of F'
    parent = list(range(k + len(fp)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[a] = b
    first = {}
    for j, u in enumerate(fp):
        for c in ctx.touch[u]:
            union(k + j, c)
        l = w.lab.get(u)
        if l is not None:
            if l in first:
                union(k + j, first[l])
            else:
                first[l] = k + j
    r = find(0)
    return any(find(x) != r for x in range(1, k + len(fp)))


PRUNE_FUNCS = {"dead_D": dead_D, "dead_C": dead_C}
