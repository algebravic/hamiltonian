"""
run_plots.py
------------
Plots from the verbose output of sort-merge runs of ``ham_count``
(doc/run_plots_design.md).

    python -m hamiltonian.claude.run_plots data/m3pro/m3pro_68-75_edge.txt --out plots/m3pro_68-75
    python -m hamiltonian.claude.run_plots data/m3pro/new_61.txt data/m3pro/new_61_no_prune.txt \\
        --out plots/prune61 --format pdf

Runs need ``--verbose`` (states per step, prune lines); time and memory
panels, and the load-balance figures (``<run>_balance``), also need
``--instrument``.  Missing data leaves a panel empty.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ── parsing ──────────────────────────────────────────────────────────────

_STEP = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)(?:\s|$)")
_RESULT = re.compile(r"^n=\s*(\d+)\s+pw=\s*(\d+).*?dp=([\d.]+)s\s+ham_paths=(\d+)(?:\s+ham_cycles=(\d+))?")
_PRUNE_MODE = re.compile(r"#\s*sort-merge:.*?prune=(\w+)")
_ORDCOST = [re.compile(r"ordering=kpw-dag\((\w+)\)"), re.compile(r"kpw:.*?opt\((\w+)")]
_INST = {
    "intro": re.compile(r"\[inst\] introduce:.*?\s(\d+)ms"),
    "crt": re.compile(r"\[inst\]\s+crt: log2U=(\d+)"),
    "maxrss": re.compile(r"\[inst\]\s+ram_merge:.*?maxrss_lifetime=([\d.]+)GB"),
    "compute": re.compile(r"\[inst\]\s+compute: max=(\d+)ms mean=(\d+)ms\s+flush: max=(\d+)ms mean=(\d+)ms"),
    "merge": re.compile(r"\[inst\]\s+merge_runs\(seq\): total=(\d+)ms.*?par_merge: (\d+)ms"),
    "edges": re.compile(r"\[inst\]\s+edges=(\d+) states=(\d+)"),
    "runs": re.compile(r"\[inst\]\s+runs: total=(\d+) spilled=(\d+) \(([\d.]+)GB\)"),
    "nruns": re.compile(r"\[inst\] step=(\d+) nb=(\d+) ext=(\d+) n_runs=(\d+)"),
    "dedup": re.compile(r"\[inst\]\s+raw_out=(\d+)M\s+deduped=(\d+)M"),
}
_WORKER = re.compile(r"\[inst\]\s+w(\d+)\s+(\d+)ms /\s+(\d+)ms /\s+(\d+)ms /\s+(\d+) /\s+(\d+)K"
                     r"(?:\s+out=(\d+) pruned=(\d+))?")
_SHARD_SIM = re.compile(r"\[inst\]\s+shard_sim: P=(\d+) S=(\d+) out_key=([\d.]+) out_hash=([\d.]+)"
                        r" gen_key=([\d.]+) gen_hash=([\d.]+)")
_MERGE_T = re.compile(r"\[inst\]\s+ram_merge: mode=(\w+)(?: T=(\d+))?")
_PRUNE_DROP = re.compile(r"\[prune\] step=(\d+) states=(\d+) dropped_raw=(\d+)")
_PRUNE_REPORT = re.compile(r"\[prune\] step=(\d+) states=(\d+) deadD=(\d+) deadC=(\d+)")


@dataclass
class Step:
    step: int
    vertex: int
    fs: int
    n_back: int
    states_in: int
    states_out: int
    step_ms: float
    cumul_ms: float
    intro_ms: float | None = None
    compute_ms: float | None = None      # max over workers
    flush_ms: float | None = None        # max over workers
    merge_ms: float | None = None        # par_merge + sequential merge
    edges: int | None = None             # contributions written (after pruning)
    spilled_gb: float | None = None
    maxrss_gb: float | None = None
    ext: int | None = None
    crt_log2U: int | None = None
    dropped: int | None = None           # prune=drop
    deadD: int | None = None             # prune=report
    deadC: int | None = None
    approx: bool = False                 # states only to the nearest million (no --verbose)
    w_compute: list | None = None        # per-worker sweep compute time (ms)
    w_flush: list | None = None          # per-worker flush (sort+dedup of runs) time (ms)
    merge_mode: str | None = None        # a1 (hash-range parallel merge) or a0
    merge_T: int | None = None           # threads in the a1 merge
    w_out: list | None = None            # per-worker written outputs (newer logs)
    w_pruned: list | None = None         # per-worker outputs dropped as dead
    sim: dict | None = None              # shard_sim: max/mean of sample parts, key vs hash order


@dataclass
class Run:
    source: str
    n: int | None = None
    pw: int | None = None
    dp_s: float | None = None
    paths: int | None = None
    cycles: int | None = None
    prune: str = "?"
    cost: str = "?"
    steps: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"n{self.n}_{self.prune}_{self.cost}_{Path(self.source).stem}"

    @property
    def order(self) -> tuple:
        return tuple(s.vertex for s in self.steps)

    @property
    def order_known(self) -> bool:
        return all(s.vertex >= 0 for s in self.steps)


def _synthetic(pend: dict, cum: float) -> Step:
    """A step known only from its [inst] block (log without --verbose)."""
    k = pend.pop("_step")
    nb = pend.pop("_nb", 0)
    dedup_m = pend.pop("_dedupM", None)
    si = pend.pop("_si", 0)
    out = pend.pop("_states", None)
    approx = out is None
    if out is None:
        out = (dedup_m or 0) * 1_000_000
    ms = sum(pend.get(a) or 0 for a in ("intro_ms", "compute_ms", "flush_ms", "merge_ms"))
    return Step(k, -1, -1, nb, si, out, ms, cum + ms, approx=approx, **pend)


def parse_log(path: str) -> list[Run]:
    runs: list[Run] = []
    cur = Run(path)
    pend: dict = {}
    prune_mode, cost = "?", "?"

    def flush_synthetic():
        nonlocal pend
        if "_step" in pend:
            cum = cur.steps[-1].cumul_ms if cur.steps else 0.0
            cur.steps.append(_synthetic(pend, cum))
            pend = {}

    for line in open(path, errors="replace"):
        m = _PRUNE_MODE.search(line)
        if m:
            prune_mode = m.group(1)
        for rx in _ORDCOST:
            m = rx.search(line)
            if m:
                cost = m.group(1)
        m = _RESULT.match(line)
        if m:
            flush_synthetic()
            cur.n, cur.pw, cur.dp_s = int(m.group(1)), int(m.group(2)), float(m.group(3))
            cur.paths = int(m.group(4))
            cur.cycles = int(m.group(5)) if m.group(5) else None
            cur.prune, cur.cost = prune_mode, cost
            if cur.steps:
                runs.append(cur)
            cur, pend = Run(path), {}
            continue
        if "[inst]" in line:
            m = _WORKER.search(line)
            if m:
                pend.setdefault("w_compute", []).append(float(m.group(2)))
                pend.setdefault("w_flush", []).append(float(m.group(3)))
                if m.group(7) is not None:
                    pend.setdefault("w_out", []).append(int(m.group(7)))
                    pend.setdefault("w_pruned", []).append(int(m.group(8)))
                continue
            m = _SHARD_SIM.search(line)
            if m:
                g = m.groups()
                pend["sim"] = {"P": int(g[0]), "S": int(g[1]), "out_key": float(g[2]),
                               "out_hash": float(g[3]), "gen_key": float(g[4]),
                               "gen_hash": float(g[5])}
                continue
            m = _MERGE_T.search(line)
            if m:
                pend["merge_mode"] = m.group(1)
                pend["merge_T"] = int(m.group(2)) if m.group(2) else None
            for k, rx in _INST.items():
                m = rx.search(line)
                if not m:
                    continue
                g = m.groups()
                if k == "intro":
                    flush_synthetic()
                    pend["intro_ms"] = float(g[0])
                    m2 = re.search(r"si=(\d+)M", line)
                    if m2:
                        pend["_si"] = int(m2.group(1)) * 1_000_000
                elif k == "crt":
                    pend["crt_log2U"] = int(g[0])
                elif k == "maxrss":
                    pend["maxrss_gb"] = float(g[0])
                elif k == "compute":
                    pend["compute_ms"], pend["flush_ms"] = float(g[0]), float(g[2])
                elif k == "merge":
                    pend["merge_ms"] = float(g[0]) + float(g[1])
                elif k == "edges":
                    pend["edges"] = int(g[0])
                    pend["_states"] = int(g[1])
                elif k == "dedup":
                    pend["_dedupM"] = int(g[1])
                elif k == "runs":
                    pend["spilled_gb"] = float(g[2])
                elif k == "nruns":
                    pend["ext"] = int(g[2])
                    pend["_step"], pend["_nb"] = int(g[0]), int(g[1])
                break
            continue
        m = _PRUNE_DROP.search(line)
        if m:
            pend["dropped"] = int(m.group(3))
            pend["_states"] = int(m.group(2))
            continue
        m = _PRUNE_REPORT.search(line)
        if m:
            pend["deadD"], pend["deadC"] = int(m.group(3)), int(m.group(4))
            pend["_states"] = int(m.group(2))
            continue
        m = _STEP.match(line)
        if m and not line.lstrip().startswith("["):
            g = m.groups()
            pend = {k: v for k, v in pend.items() if not k.startswith("_")}
            st = Step(int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[5]), int(g[6]),
                      float(g[7]), float(g[8]), **pend)
            if st.step == 0 and cur.steps:          # a run without a result line
                runs.append(cur)
                cur = Run(path)
            cur.steps.append(st)
            pend = {}
    flush_synthetic()
    if cur.steps:
        cur.prune, cur.cost = prune_mode, cost
        runs.append(cur)
    return runs


# ── summaries ────────────────────────────────────────────────────────────

def balance(s: Step) -> dict | None:
    """Load balance of the sweep of one step, from the per-worker [inst] lines.
    t_i = compute_i + flush_i is worker i's busy time; the sweep's wall time is
    about max t_i, and mean t_i is what it would be with perfect balance."""
    if not s.w_compute or len(s.w_compute) != len(s.w_flush or []):
        return None
    t = [c + f for c, f in zip(s.w_compute, s.w_flush)]
    P, mx = len(t), max(t)
    mean = sum(t) / P

    def ratio(v):
        m = sum(v) / len(v)
        return max(v) / m if m > 0 else float("nan")
    out = {"P": P, "t": t, "mean": mean, "max": mx, "loss_ms": mx - mean,
           "eff": mean / mx if mx > 0 else float("nan"),
           "lam": ratio(t), "lam_c": ratio(s.w_compute), "lam_f": ratio(s.w_flush),
           "lam_out": None, "lam_gen": None}
    if s.w_out and len(s.w_out) == P and sum(s.w_out) > 0:
        out["lam_out"] = ratio(s.w_out)
        out["lam_gen"] = ratio([o + d for o, d in zip(s.w_out, s.w_pruned)])
    return out


def random_shard_estimate(s: Step, P: int) -> float | None:
    """Estimated max/mean of per-worker work if each worker's shard were a uniform
    random sample of the step's input (what hashing is meant to give).

    Model: a state that yields k outputs (0 <= k <= 2^n_back) costs a + b k.
    For such a k with mean mu, Var k <= mu (2^n_back - mu), so the per-state
    coefficient of variation is at most sqrt(2^n_back / mu - 1), and a + b k is
    no more variable.  A shard of N/P random states then has CV at most
    sqrt(P/N) times that, and the largest of P roughly normal shard totals is
    about mean (1 + CV sqrt(2 ln P)).  An estimate, not a bound."""
    N = s.states_in
    outs = (s.edges or 0) + (s.dropped or 0)
    if N <= 0 or outs <= 0 or P < 2:
        return None
    mu = outs / N
    cv = math.sqrt(max(2 ** s.n_back / mu - 1, 0.0)) * math.sqrt(P / N)
    return 1 + cv * math.sqrt(2 * math.log(P))


def _balance_summary(r: Run) -> dict:
    SB = [(s, b) for s, b in ((s, balance(s)) for s in r.steps) if b]
    if not SB:
        return {"workers": None, "imbalance_loss_s": None, "sweep_eff": None,
                "sim_out_key": None, "sim_out_hash": None}
    B = [b for _, b in SB]
    loss = sum(b["loss_ms"] for b in B) / 1000
    busy = sum(b["max"] for b in B)
    # shard simulation, weighted by the step's mean worker time
    W = [(b["mean"], s.sim) for s, b in SB if s.sim]
    wt = sum(w for w, _ in W)
    sk = sum(w * d["out_key"] for w, d in W) / wt if wt else None
    sh = sum(w * d["out_hash"] for w, d in W) / wt if wt else None
    return {"workers": B[0]["P"], "imbalance_loss_s": loss,
            "sweep_eff": sum(b["mean"] for b in B) / busy if busy else None,
            "sim_out_key": sk, "sim_out_hash": sh}


def summarize(r: Run) -> dict:
    S = r.steps
    peak = max(S, key=lambda s: s.states_out)
    gen = [s.edges for s in S]
    drop = [s.dropped for s in S]
    tot_e = sum(e for e in gen if e is not None) if any(e is not None for e in gen) else None
    tot_d = sum(d for d in drop if d is not None) if any(d is not None for d in drop) else None
    share = tot_d / (tot_d + tot_e) if tot_d is not None and tot_e else None
    return {
        "run": r.label, "n": r.n, "pw": r.pw, "prune": r.prune, "cost": r.cost,
        "dp_s": r.dp_s if r.dp_s is not None else S[-1].cumul_ms / 1000,
        "peak_states": peak.states_out, "peak_step": peak.step,
        "total_states": sum(s.states_out for s in S),
        "contributions": tot_e, "dropped": tot_d, "dropped_share": share,
        "max_rss_gb": max((s.maxrss_gb or 0) for s in S) or None,
        "spilled_gb": sum((s.spilled_gb or 0) for s in S),
        "paths": r.paths, "cycles": r.cycles,
        **_balance_summary(r),
    }


def pairs(runs: list[Run]) -> list[tuple[Run, Run, bool]]:
    """(pruned, unpruned, ordering_verified) for runs with the same n and ordering.
    Without --verbose the ordering is not in the log; then runs with the same n,
    pathwidth and ordering cost are paired, marked unverified."""
    out = []
    for a in runs:
        if a.prune != "drop":
            continue
        for b in runs:
            if b.prune not in ("none", "report") or b.n != a.n or len(b.steps) != len(a.steps):
                continue
            if a.order_known and b.order_known:
                if a.order == b.order:
                    out.append((a, b, True))
            elif a.cost == b.cost and a.pw == b.pw:
                out.append((a, b, False))
    return out


# ── plots ────────────────────────────────────────────────────────────────

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, out: Path, name: str, fmts: list[str]):
    for f in fmts:
        fig.savefig(out / f"{name}.{f}", bbox_inches="tight", dpi=150)


def plot_overview(r: Run, out: Path, fmts: list[str]):
    plt = _plt()
    S = r.steps
    x = [s.step for s in S]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    title = f"n = {r.n}, pw = {r.pw}, prune = {r.prune}, ordering cost = {r.cost}"
    if r.dp_s is not None:
        title += f", DP {r.dp_s:.1f} s"
    fig.suptitle(title)

    a = ax[0][0]
    a.semilogy(x, [max(s.states_out, 1) for s in S], "o-", ms=3, label="states after step")
    a.set_xlabel("step"); a.set_ylabel("states")
    if all(s.fs >= 0 for s in S):
        b = a.twinx()
        b.step(x, [s.fs for s in S], where="mid", color="grey", alpha=0.6, label="frontier size")
        b.set_ylabel("frontier size")
    a.set_title("states per step" + (" (no --verbose: states to nearest million)"
                                     if all(s.approx for s in S if s.states_out) else ""))

    a = ax[0][1]
    parts = [("introduce", "intro_ms"), ("compute", "compute_ms"), ("flush", "flush_ms"),
             ("merge", "merge_ms")]
    if any(getattr(s, "compute_ms") is not None for s in S):
        bottom = [0.0] * len(S)
        for lab, attr in parts:
            vals = [(getattr(s, attr) or 0) / 1000 for s in S]
            a.bar(x, vals, bottom=bottom, label=lab, width=0.85)
            bottom = [p + v for p, v in zip(bottom, vals)]
        other = [max(s.step_ms / 1000 - b0, 0) for s, b0 in zip(S, bottom)]
        a.bar(x, other, bottom=bottom, label="other", width=0.85, color="lightgrey")
        a.legend(fontsize=8)
    else:
        a.bar(x, [s.step_ms / 1000 for s in S], width=0.85)
        a.text(0.5, 0.9, "(no --instrument data)", transform=a.transAxes, ha="center")
    a.set_xlabel("step"); a.set_ylabel("seconds"); a.set_title("time per step")

    a = ax[1][0]
    if any(s.dropped is not None for s in S) and all(s.edges is not None for s in S if s.dropped):
        kept = [s.edges or 0 for s in S]
        drop = [s.dropped or 0 for s in S]
        a.bar(x, kept, width=0.85, label="contributions kept")
        a.bar(x, drop, bottom=kept, width=0.85, label="contributions dropped as dead", color="tab:red")
        a.set_yscale("log"); a.set_ylabel("contributions")
        b = a.twinx()
        share = [d / (d + k) if d + k else 0 for d, k in zip(drop, kept)]
        b.plot(x, share, "k.-", ms=3, label="dropped share")
        b.set_ylim(0, 1); b.set_ylabel("dropped share")
        a.legend(fontsize=8, loc="upper left")
        a.set_title("pruning (dropped share: lower bound on the step's saving)")
    elif any(s.dropped is not None for s in S):
        a.semilogy(x, [max(s.states_out, 1) for s in S], "o-", ms=3, label="states kept")
        a.semilogy(x, [max(s.dropped or 0, 1) for s in S], "s-", ms=3, color="tab:red",
                   label="contributions dropped (raw)")
        a.legend(fontsize=8)
        a.set_title("pruning (no --instrument edge counts: no dropped share)")
    elif any(s.deadD is not None for s in S):
        live = [s.states_out - (s.deadD or 0) - (s.deadC or 0) for s in S]
        a.bar(x, live, width=0.85, label="live")
        a.bar(x, [s.deadD or 0 for s in S], bottom=live, width=0.85, label="dead by D")
        a.bar(x, [s.deadC or 0 for s in S], bottom=[l + (s.deadD or 0) for l, s in zip(live, S)],
              width=0.85, label="dead by C")
        a.set_yscale("log"); a.legend(fontsize=8); a.set_title("pruning (report mode: classified, kept)")
    else:
        a.text(0.5, 0.5, f"no pruning data (prune={r.prune})", transform=a.transAxes, ha="center")
        a.set_title("pruning")
    a.set_xlabel("step")

    a = ax[1][1]
    if any(s.maxrss_gb is not None for s in S):
        a.plot(x, [s.maxrss_gb for s in S], "o-", ms=3, label="peak RSS so far (GB)")
        a.bar(x, [s.spilled_gb or 0 for s in S], width=0.85, alpha=0.5, color="tab:orange",
              label="spilled to disk (GB)")
        a.legend(fontsize=8)
    else:
        a.text(0.5, 0.5, "(no --instrument data)", transform=a.transAxes, ha="center")
    a.set_xlabel("step"); a.set_ylabel("GB"); a.set_title("memory")
    fig.tight_layout()
    _save(fig, out, f"{r.label}_overview", fmts)
    plt.close(fig)


def plot_balance(r: Run, out: Path, fmts: list[str], min_s: float = 1.0):
    """Worker load balance of the sweep (needs --instrument)."""
    S = [s for s in r.steps if balance(s)]
    if not S:
        return
    plt = _plt()
    from matplotlib.colors import TwoSlopeNorm
    B = [balance(s) for s in S]
    P = B[0]["P"]
    x = [s.step for s in S]
    heavy = [(s, b) for s, b in zip(S, B) if b["mean"] >= min_s * 1000]
    loss = sum(b["loss_ms"] for b in B) / 1000
    fig, ax = plt.subplots(2, 3, figsize=(18, 8))
    fig.suptitle(f"n = {r.n}: sweep load balance over P = {P} workers "
                 f"(time lost to imbalance {loss:.0f} s"
                 + (f" of DP {r.dp_s:.0f} s" if r.dp_s else "") + ")")

    a = ax[0][0]
    a.bar(x, [b["mean"] / 1000 for b in B], width=0.85, label="mean worker time (balanced)")
    a.bar(x, [b["loss_ms"] / 1000 for b in B], bottom=[b["mean"] / 1000 for b in B],
          width=0.85, color="tab:red", label="max − mean (lost to imbalance)")
    a.set_xlabel("step"); a.set_ylabel("seconds"); a.legend(fontsize=8)
    a.set_title("sweep time per step (compute + flush)")

    a = ax[0][1]
    ok = [(s, b) for s, b in zip(S, B) if b["mean"] >= 0.2 * min_s * 1000]
    if ok:
        xs = [s.step for s, _ in ok]
        a.plot(xs, [b["lam_c"] for _, b in ok], "o-", ms=3, label="compute")
        a.plot(xs, [b["lam_f"] for _, b in ok], "s-", ms=3, label="flush (sort of runs)")
        a.plot(xs, [b["lam"] for _, b in ok], "k.-", ms=3, label="compute + flush")
        est = [(s.step, random_shard_estimate(s, P)) for s, _ in ok]
        est = [(u, v) for u, v in est if v is not None]
        if est:
            a.plot(*zip(*est), "--", color="tab:green",
                   label="random shards: estimated (data only)")
        a.axhline(1, color="grey", lw=0.5)
        a.legend(fontsize=8)
    a.set_xlabel("step"); a.set_ylabel("max / mean over workers")
    a.set_title(f"imbalance (steps with mean ≥ {0.2 * min_s:g} s)")

    a = ax[1][0]
    if heavy:
        M = [[t / b["mean"] for t in b["t"]] for _, b in heavy]
        lo = min(min(row) for row in M); hi = max(max(row) for row in M)
        dev = max(1 - lo, hi - 1, 0.01)
        im = a.imshow(list(map(list, zip(*M))), aspect="auto", cmap="RdBu_r", interpolation="nearest",
                      norm=TwoSlopeNorm(vcenter=1, vmin=max(1 - dev, 0.0), vmax=1 + dev))
        ticks = list(range(0, len(heavy), max(1, len(heavy) // 12)))
        a.set_xticks(ticks, [str(heavy[i][0].step) for i in ticks])
        fig.colorbar(im, ax=a, label="worker time / step mean")
        a.set_ylabel("worker")
    else:
        a.text(0.5, 0.5, f"no step with mean worker time ≥ {min_s:g} s",
               transform=a.transAxes, ha="center")
    a.set_xlabel("step"); a.set_title(f"per-worker time (steps with mean ≥ {min_s:g} s)")

    a = ax[1][1]
    if len(heavy) >= 2:
        M = [[t / b["mean"] for t in b["t"]] for _, b in heavy]
        avg = [sum(row[i] for row in M) / len(M) for i in range(P)]
        sd = [math.sqrt(sum((row[i] - avg[i]) ** 2 for row in M) / (len(M) - 1)) for i in range(P)]
        a.bar(range(P), [v - 1 for v in avg], bottom=1, yerr=sd, width=0.8, capsize=0 if P > 16 else 2,
              color=["tab:red" if v > 1 else "tab:blue" for v in avg])
        a.axhline(1, color="grey", lw=0.5)
        rho = _mean_corr(M)
        a.set_title(f"worker mean ± sd over {len(heavy)} steps; "
                    f"step-to-step correlation {rho:.2f}")
        a.set_xlabel("worker"); a.set_ylabel("worker time / step mean")
    else:
        a.text(0.5, 0.5, "need ≥ 2 heavy steps", transform=a.transAxes, ha="center")

    # what the hash buys
    a = ax[0][2]
    sims = [(s.step, s.sim) for s, b in zip(S, B) if s.sim and b["mean"] >= 0.2 * min_s * 1000]
    real = [(s.step, b["lam_out"]) for s, b in zip(S, B)
            if b["lam_out"] is not None and b["mean"] >= 0.2 * min_s * 1000]
    if sims:
        xs = [u for u, _ in sims]
        a.plot(xs, [d["out_key"] for _, d in sims], "o-", ms=3, color="tab:red",
               label="raw-key order (no hash), sample")
        a.plot(xs, [d["out_hash"] for _, d in sims], "s-", ms=3, color="tab:green",
               label="hash order, sample (noise floor)")
    if real:
        a.plot(*zip(*real), "k.-", ms=4, label="hash order, actual workers")
    if sims or real:
        a.axhline(1, color="grey", lw=0.5); a.legend(fontsize=8)
        ss = sims[0][1]["S"] // sims[0][1]["P"] if sims else None
        a.set_title("outputs per worker, max / mean" + (f" (~{ss} samples per part)" if ss else ""))
    else:
        a.text(0.5, 0.5, "(log has no shard_sim or per-worker counts:\nrerun with current code)",
               transform=a.transAxes, ha="center")
        a.set_title("outputs per worker, max / mean")
    a.set_xlabel("step"); a.set_ylabel("max / mean over workers")

    a = ax[1][2]
    pts = [(o / (sum(s.w_out) / P), t / b["mean"]) for s, b in heavy if s.w_out and sum(s.w_out)
           for o, t in zip(s.w_out, b["t"])]
    if pts:
        a.scatter(*zip(*pts), s=6, alpha=0.5)
        a.axhline(1, color="grey", lw=0.5); a.axvline(1, color="grey", lw=0.5)
        a.set_xlabel("worker outputs / step mean"); a.set_ylabel("worker time / step mean")
        a.set_title("does the data explain the time? (heavy steps)")
    else:
        a.text(0.5, 0.5, "(no per-worker output counts in log)", transform=a.transAxes, ha="center")
        a.set_title("worker time vs worker outputs")
    fig.tight_layout()
    _save(fig, out, f"{r.label}_balance", fmts)
    plt.close(fig)


def _mean_corr(M: list[list[float]]) -> float:
    """Mean Pearson correlation of consecutive rows: near 1 when the same workers
    are slow at every step (machine), near 0 when it varies (data or noise)."""
    cs = []
    for u, v in zip(M, M[1:]):
        mu, mv = sum(u) / len(u), sum(v) / len(v)
        su = math.sqrt(sum((a - mu) ** 2 for a in u)); sv = math.sqrt(sum((b - mv) ** 2 for b in v))
        if su > 0 and sv > 0:
            cs.append(sum((a - mu) * (b - mv) for a, b in zip(u, v)) / (su * sv))
    return sum(cs) / len(cs) if cs else float("nan")


def plot_compare(runs: list[Run], out: Path, fmts: list[str]):
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in runs:
        lab = f"n={r.n} {r.prune} {r.cost}"
        ax[0].semilogy([s.step for s in r.steps], [max(s.states_out, 1) for s in r.steps], label=lab)
        ax[1].plot([s.step for s in r.steps], [s.cumul_ms / 1000 for s in r.steps], label=lab)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("states"); ax[0].set_title("states per step")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("seconds"); ax[1].set_title("cumulative DP time")
    for a in ax:
        a.legend(fontsize=7)
    fig.tight_layout()
    _save(fig, out, "compare", fmts)
    plt.close(fig)


def plot_pair(a: Run, b: Run, verified: bool, out: Path, fmts: list[str]):
    """a pruned, b unpruned; same n and ordering."""
    plt = _plt()
    x = [s.step for s in a.steps]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    same = "same ordering" if verified else f"ordering cost {a.cost} in both; ordering not logged"
    fig.suptitle(f"pruning at n = {a.n} ({same}): "
                 f"DP {b.dp_s:.0f} s unpruned vs {a.dp_s:.0f} s pruned "
                 f"({b.dp_s / a.dp_s:.2f}x)")
    def ok(s):            # states known to better than 5%
        return s.states_out > 0 and (not s.approx or s.states_out >= 10_000_000)
    ratio = [sb.states_out / sa.states_out if ok(sa) and ok(sb) else float("nan")
             for sa, sb in zip(a.steps, b.steps)]
    tr = [sb.step_ms / sa.step_ms if sa.step_ms > 0 else float("nan")
          for sa, sb in zip(a.steps, b.steps)]
    ax[0].plot(x, ratio, "o-", ms=3, label="states: unpruned / pruned")
    ax[0].plot(x, tr, ".-", ms=3, alpha=0.7, label="step time: unpruned / pruned")
    ax[0].axhline(1, color="grey", lw=0.5)
    ax[0].set_xlabel("step"); ax[0].set_ylabel("ratio"); ax[0].legend(fontsize=8)
    approx = any(s.approx for s in a.steps + b.steps if s.states_out)
    ax[0].set_title("saving per step" + (" (state ratio only where states ≥ 10⁷)" if approx else ""))
    ax[1].plot(x, [s.cumul_ms / 1000 for s in b.steps], label=f"unpruned ({b.prune})")
    ax[1].plot(x, [s.cumul_ms / 1000 for s in a.steps], label="pruned (drop)")
    ax[1].set_xlabel("step"); ax[1].set_ylabel("seconds"); ax[1].legend(fontsize=8)
    ax[1].set_title("cumulative DP time")
    fig.tight_layout()
    _save(fig, out, f"prune_pair_n{a.n}", fmts)
    plt.close(fig)


def plot_across_n(summ: list[dict], out: Path, fmts: list[str]):
    plt = _plt()
    by = sorted((s for s in summ if s["n"] is not None and s["prune"] == "drop"), key=lambda s: s["n"])
    if len({s["n"] for s in by}) < 3:
        return
    ns = [s["n"] for s in by]
    from matplotlib.ticker import MaxNLocator
    fig, ax = plt.subplots(1, 4, figsize=(19, 4))
    ax[0].semilogy(ns, [s["dp_s"] for s in by], "o-"); ax[0].set_title("DP time (s)")
    ax[1].semilogy(ns, [s["peak_states"] for s in by], "o-"); ax[1].set_title("peak states")
    sh = [(n, s["dropped_share"]) for n, s in zip(ns, by) if s["dropped_share"] is not None]
    if sh:
        ax[2].plot(*zip(*sh), "o-")
    ax[2].set_ylim(0, 1); ax[2].set_title("dropped share of all contributions")
    lb = [(n, s["imbalance_loss_s"] / s["dp_s"]) for n, s in zip(ns, by)
          if s["imbalance_loss_s"] is not None and s["dp_s"]]
    if lb:
        ax[3].plot(*zip(*lb), "o-")
    ax[3].set_ylim(0, None); ax[3].set_title("share of DP time lost to worker imbalance")
    for a in ax:
        a.set_xlabel("n")
        a.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.tight_layout()
    _save(fig, out, "across_n", fmts)
    plt.close(fig)


# ── output tables ────────────────────────────────────────────────────────

def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3g}" if v < 1 else f"{v:,.1f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def write_tables(runs: list[Run], summ: list[dict], prs, out: Path):
    cols = ["run", "n", "pw", "prune", "cost", "dp_s", "peak_states", "peak_step", "total_states",
            "contributions", "dropped", "dropped_share", "max_rss_gb", "spilled_gb",
            "workers", "imbalance_loss_s", "sweep_eff", "sim_out_key", "sim_out_hash", "paths"]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for s in summ:
        lines.append("| " + " | ".join(_fmt(s[c]) for c in cols) + " |")
    if prs:
        lines += ["", "Matched pairs (same n, same ordering):", "",
                  "| n | unpruned run | DP unpruned (s) | DP pruned (s) | time ratio | peak states ratio | total states ratio |",
                  "|---|---|---|---|---|---|---|"]
        for a, b, ver in prs:
            sa, sb = summarize(a), summarize(b)
            lines.append(f"| {a.n} | {b.prune}{'' if ver else ' (ordering not logged)'} | {sb['dp_s']:.1f} | {sa['dp_s']:.1f} | "
                         f"{sb['dp_s'] / sa['dp_s']:.2f} | {sb['peak_states'] / sa['peak_states']:.2f} | "
                         f"{sb['total_states'] / sa['total_states']:.2f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    with open(out / "steps.csv", "w", newline="") as f:
        w = csv.writer(f)
        fields = list(Step.__dataclass_fields__)
        w.writerow(["run"] + fields)
        for r in runs:
            for s in r.steps:
                def cell(v):
                    if isinstance(v, list):
                        return ";".join(f"{x:.0f}" for x in v)
                    if isinstance(v, dict):
                        return ";".join(f"{a}={b}" for a, b in v.items())
                    return v
                w.writerow([r.label] + [cell(getattr(s, k)) for k in fields])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="run_plots", description=__doc__.split("\n\n")[0])
    ap.add_argument("logs", nargs="+", help="verbose ham_count logs (sort-merge)")
    ap.add_argument("--out", default="plots", help="output directory (default: plots)")
    ap.add_argument("--n", type=int, nargs="*", help="only these n")
    ap.add_argument("--format", nargs="+", default=["png"], choices=["png", "pdf", "svg"])
    ap.add_argument("--no-overview", action="store_true", help="skip the per-run overview figures")
    ap.add_argument("--no-balance", action="store_true", help="skip the per-run load-balance figures")
    ap.add_argument("--heavy", type=float, default=1.0, metavar="SEC",
                    help="steps whose mean worker time is at least SEC go into the per-worker "
                         "heat map and worker averages (default 1.0)")
    a = ap.parse_args(argv)

    runs = [r for p in a.logs for r in parse_log(p)]
    if a.n:
        runs = [r for r in runs if r.n in a.n]
    if not runs:
        print("no runs found (are the logs from --verbose sort-merge runs?)", file=sys.stderr)
        return 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = [summarize(r) for r in runs]
    prs = pairs(runs)
    for r, s in zip(runs, summ):
        print(f"{r.label}: {len(r.steps)} steps, DP {s['dp_s']:.1f} s, peak {s['peak_states']:,} states"
              + (f", dropped share {s['dropped_share']:.1%}" if s["dropped_share"] is not None else ""))
        if s["imbalance_loss_s"] is not None:
            print(f"    sweep: {s['workers']} workers, efficiency {s['sweep_eff']:.1%}, "
                  f"{s['imbalance_loss_s']:.1f} s lost to imbalance"
                  + (f"; outputs max/mean (time-weighted sample): raw-key order "
                     f"{s['sim_out_key']:.2f}, hash order {s['sim_out_hash']:.2f}"
                     if s["sim_out_key"] is not None else ""))
        if not a.no_overview:
            plot_overview(r, out, a.format)
        if not a.no_balance:
            plot_balance(r, out, a.format, a.heavy)
    same_n = {}
    for r in runs:
        same_n.setdefault(r.n, []).append(r)
    if len(runs) > 1 and len(runs) <= 12:
        plot_compare(runs, out, a.format)
    for x, y, ver in prs:
        plot_pair(x, y, ver, out, a.format)
        print(f"pair n={x.n}: unpruned {y.dp_s:.1f} s / pruned {x.dp_s:.1f} s = {y.dp_s / x.dp_s:.2f}x")
    for nn, rs in same_n.items():
        if len(rs) > 1 and not any(p[0].n == nn for p in prs):
            orders = {r.order for r in rs}
            if len(orders) > 1:
                print(f"n={nn}: {len(rs)} runs with different orderings; not paired")
    plot_across_n(summ, out, a.format)
    write_tables(runs, summ, prs, out)
    print(f"wrote {out}/summary.md, {out}/steps.csv and figures")
    return 0


if __name__ == "__main__":
    sys.exit(main())
