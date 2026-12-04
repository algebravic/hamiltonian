"""
graphillion_compare.py
----------------------
Graphillion's ZDD against our frontier DP on the same graphs and orderings.

For each n it computes one vertex ordering (kobayashi-pw, edge-count cost, or
best BFS) and runs, each in a child process with a time limit:

  ours        the sort-merge frontier DP with that ordering
  as-is       graphillion, edges sorted by (later endpoint, earlier endpoint)
              in that ordering and passed with traversal='as-is'
  greedy      graphillion with the same edge list and its default
              traversal='greedy' (what ham_graphillion.py used to do)

and reports time, peak resident memory, the count, the frontier width of the
edge order actually used, and the size of the result: for graphillion the
number of nodes of the final (reduced) ZDD; for ours the peak and the total
number of stored states over all steps.

Usage
-----
    python -m hamiltonian.claude.graphillion_compare 40 56
    python -m hamiltonian.claude.graphillion_compare 45 50 --methods ours as-is \
        --ordering bfs --timeout 600 --csv data/graphillion_compare.csv
"""
from __future__ import annotations

import argparse
import json
import re
import resource
import subprocess
import sys
import time

from .ham_ordering import best_bfs_order, build_graph, graphillion_edge_universe

METHODS = ("ours", "as-is", "greedy")


def edge_order_width(edges: list) -> int:
    """Max number of vertices that have both processed and unprocessed edges,
    over the positions in the edge order (graphillion's frontier)."""
    last, first = {}, {}
    for k, (u, v) in enumerate(edges):
        for x in (u, v):
            first.setdefault(x, k)
            last[x] = k
    best = 0
    for k in range(len(edges)):
        # vertices seen at or before k with an edge after k
        w = sum(1 for x in first if first[x] <= k < last[x])
        best = max(best, w)
    return best


def make_order(n: int, adj: dict, ordering: str) -> list:
    if ordering == "bfs":
        return best_bfs_order(adj, n)
    from . import ham_kpw
    return ham_kpw.kpw_order(adj, cost="edges").order


# ── child processes ──────────────────────────────────────────────────────

def _child_gln(n: int, order: list, traversal: str) -> dict:
    import graphillion as gln
    adj = build_graph(n)
    edges = graphillion_edge_universe(adj, n, order)
    gln.GraphSet.set_universe(edges, traversal=traversal)
    used = [tuple(e[:2]) for e in gln.GraphSet.universe()]
    t = time.perf_counter()
    gs = gln.GraphSet.paths(is_hamilton=True)
    dt = time.perf_counter() - t
    count = int(gs.len())
    nodes = sum(1 for line in gs.dumps().splitlines() if line and line[0].isdigit())
    return {"time": dt, "count": count, "zdd_nodes": nodes, "width": edge_order_width(used)}


def _child_ours(n: int, order: list) -> dict:
    from .ham_dp_c import count_hamiltonian_paths_sm
    adj = build_graph(n)
    t = time.perf_counter()
    count = count_hamiltonian_paths_sm(n, order, adj, verbose=True)
    return {"time": time.perf_counter() - t, "count": int(count)}


_STEP = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+[\d.]+\s+[\d.]+")


def _states_from_log(text: str) -> tuple[int, int]:
    outs = [int(m.group(7)) for m in map(_STEP.match, text.splitlines()) if m]
    return (max(outs, default=0), sum(outs))


def _rss_kb(pid: int) -> int:
    """Resident set size of a process in KiB (``ps``; Linux and macOS)."""
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)],
                             capture_output=True, text=True).stdout.strip()
        return int(out) if out else 0
    except (OSError, ValueError):
        return 0


def run_child(method: str, n: int, order: list, timeout: float,
              max_rss_gb: float | None = None) -> dict:
    """Run one method in a child process; kill it after ``timeout`` seconds or
    when its resident memory exceeds ``max_rss_gb`` (checked once a second)."""
    import tempfile
    cmd = [sys.executable, "-m", "hamiltonian.claude.graphillion_compare", "_child",
           method, str(n), ",".join(map(str, order))]
    t = time.perf_counter()
    with tempfile.TemporaryFile("w+") as fo, tempfile.TemporaryFile("w+") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, text=True)
        peak_kb, killed = 0, None
        while p.poll() is None:
            if time.perf_counter() - t > timeout:
                killed = f"timeout>{timeout:.0f}s"
            elif max_rss_gb is not None:
                peak_kb = max(peak_kb, _rss_kb(p.pid))
                if peak_kb > max_rss_gb * (1 << 20):
                    killed = f"killed: rss>{max_rss_gb:g}GB"
            if killed:
                p.kill()
                p.wait()
                return {"status": killed}
            time.sleep(0.2 if time.perf_counter() - t < 5 else 1.0)
        wall = time.perf_counter() - t
        fo.seek(0); fe.seek(0)
        stdout, stderr = fo.read(), fe.read()
    lines = [l for l in stdout.splitlines() if l.startswith("{")]
    if p.returncode != 0 or not lines:
        tail = (stderr.strip().splitlines() or ["?"])[-1]
        return {"status": f"failed: {tail[:80]}"}
    res = json.loads(lines[-1])
    res["status"] = "ok"
    res["wall"] = wall
    if method == "ours":
        res["peak_states"], res["total_states"] = _states_from_log(stdout + stderr)
    return res


def child_main(argv: list) -> int:
    method, n, order = argv[0], int(argv[1]), [int(x) for x in argv[2].split(",")]
    if method == "ours":
        res = _child_ours(n, order)
    else:
        res = _child_gln(n, order, method)
    # ru_maxrss is KiB on Linux, bytes on macOS
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    res["rss_mb"] = rss / (1 << 20) if sys.platform == "darwin" else rss / 1024
    print(json.dumps(res), flush=True)
    return 0


# ── driver ───────────────────────────────────────────────────────────────

def _ram_gb() -> float:
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            return int(out.stdout) / (1 << 30)
        import os
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / (1 << 30)
    except (OSError, ValueError):
        return 16.0


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_child":
        return child_main(argv[1:])
    ap = argparse.ArgumentParser(prog="graphillion_compare", description=__doc__.split("\n\n")[0])
    ap.add_argument("lo", type=int)
    ap.add_argument("hi", type=int, nargs="?")
    ap.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    ap.add_argument("--ordering", choices=["kpw", "bfs"], default="kpw",
                    help="vertex ordering shared by all methods (default kpw: edge-count cost)")
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds per run (default 900)")
    ap.add_argument("--max-rss-gb", type=float, default=None,
                    help="kill a run whose resident memory exceeds this (default: 80%% of RAM)")
    ap.add_argument("--keep-going", action="store_true",
                    help="keep trying a method at larger n after it timed out or was killed")
    ap.add_argument("--csv", help="append one row per run to this CSV file")
    a = ap.parse_args(argv)
    hi = a.hi if a.hi is not None else a.lo
    if a.max_rss_gb is None:
        a.max_rss_gb = 0.8 * _ram_gb()
    gave_up: set = set()

    hdr = f"{'n':>3} {'method':<7} {'width':>5} {'time_s':>9} {'rss_MB':>8} {'zdd|peak':>14} {'total':>14}  count"
    print(hdr, flush=True)
    csv = open(a.csv, "a") if a.csv else None
    if csv and csv.tell() == 0:
        csv.write("n,ordering,method,status,width,time_s,rss_mb,zdd_nodes,peak_states,total_states,count\n")
    for n in range(a.lo, hi + 1):
        adj = build_graph(n)
        order = make_order(n, adj, a.ordering)
        own_w = edge_order_width(graphillion_edge_universe(adj, n, order))
        counts = set()
        for m in a.methods:
            if m in gave_up:
                continue
            r = run_child(m, n, order, a.timeout, a.max_rss_gb)
            if r["status"] != "ok":
                if not a.keep_going:
                    gave_up.add(m)
                print(f"{n:>3} {m:<7} {'':>5} {r['status']}", flush=True)
                if csv:
                    csv.write(f"{n},{a.ordering},{m},{r['status']},,,,,,,\n")
                continue
            counts.add(r["count"])
            w = r.get("width", own_w)
            if m == "ours":
                s1, s2 = r["peak_states"], r["total_states"]
                sizes = f"{s1:>14,} {s2:>14,}"
            else:
                sizes = f"{r['zdd_nodes']:>14,} {'':>14}"
            print(f"{n:>3} {m:<7} {w:>5} {r['time']:>9.2f} {r['rss_mb']:>8.0f} {sizes}  {r['count']}",
                  flush=True)
            if csv:
                csv.write(f"{n},{a.ordering},{m},ok,{w},{r['time']:.3f},{r['rss_mb']:.0f},"
                          f"{r.get('zdd_nodes', '')},{r.get('peak_states', '')},"
                          f"{r.get('total_states', '')},{r['count']}\n")
                csv.flush()
        if len(counts) > 1:
            print(f"{n:>3} COUNTS DISAGREE: {sorted(counts)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
