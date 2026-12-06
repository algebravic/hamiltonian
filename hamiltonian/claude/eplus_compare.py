"""
eplus_compare.py
----------------
Knuth's Algorithm E+ (``dynahamp.w``, TAOCP pre-fascicle 8a) against our
frontier DP on the square-sum graphs (doc/eplus_compare_design.md).

E+ processes the vertices of an SGB graph in label order and keeps the
classes of the *forward* frontier (unprocessed vertices next to processed
ones, plus the extra vertex n+1).  That frontier under an ordering pi is our
frontier under reverse(pi), so the ordering that is optimal for E+ is the
reverse of our kobayashi-pw ordering.

Three subcommands:

    gen     write makegraph input files (vertex names in processing order,
            then edges), a manifest, and the thread configurations
    script  write run_eplus.sh, which builds the .gb files with makegraph and
            runs dynahamp and ham_count under /usr/bin/time
    parse   read the outputs, check the counts against data/b071983.txt, and
            write a summary, a CSV and figures

    python -m hamiltonian.claude.eplus_compare gen 40 56 --out eplus_runs \\
        --base-yaml config/m3pro.yaml
    python -m hamiltonian.claude.eplus_compare script eplus_runs \\
        --dynahamp ~/Mathematics/Files/knuth/Programs/dynahamp \\
        --makegraph ~/Mathematics/Files/knuth/Programs/makegraph
    sh eplus_runs/run_eplus.sh            # on the Mac
    python -m hamiltonian.claude.eplus_compare parse eplus_runs --out eplus_runs/report
"""
from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
from pathlib import Path

from .ham_ordering import build_graph

ORDERS = ("rkpw", "kpw", "natural")
OURS = (("none", "t1"), ("drop", "t1"), ("drop", "tall"))


# ── orderings and frontiers ──────────────────────────────────────────────

def kpw_order(adj: dict) -> list:
    from . import ham_kpw
    return list(ham_kpw.kpw_order(adj, cost="edges").order)


def eplus_frontier(adj: dict, order: list) -> list[int]:
    """|F_m| + 1 for m = 1..n-1: unprocessed vertices adjacent to the first m,
    plus Knuth's vertex n+1."""
    pos = {v: i for i, v in enumerate(order)}
    F: set = set()
    out = []
    for m, v in enumerate(order, 1):
        F.discard(v)
        F.update(w for w in adj[v] if pos[w] >= m)
        if m < len(order):
            out.append(len(F) + 1)
    return out


def our_frontier(adj: dict, order: list) -> list[int]:
    """|{v among the first m : v has a later neighbour}| for m = 1..n-1."""
    pos = {v: i for i, v in enumerate(order)}
    last = {v: max((pos[w] for w in adj[v]), default=-1) for v in order}
    return [sum(1 for v in order[:m] if last[v] >= m) for m in range(1, len(order))]


def order_for(name: str, adj: dict, n: int, cache: dict) -> list:
    if name == "natural":
        return list(range(1, n + 1))
    if "kpw" not in cache:
        cache["kpw"] = kpw_order(adj)
    return cache["kpw"][::-1] if name == "rkpw" else cache["kpw"]


# ── gen ──────────────────────────────────────────────────────────────────

def cmd_gen(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # Merge with an existing manifest: a later `gen` for other n adds runs
    # instead of replacing the record of earlier ones.
    mp = out / "manifest.json"
    man = json.loads(mp.read_text()) if mp.exists() else {"runs": [], "base_yaml": None}
    if a.base_yaml:
        import yaml
        base = yaml.safe_load(open(a.base_yaml)) or {}
        (out / "tall.yaml").write_text(yaml.safe_dump(base))
        (out / "t1.yaml").write_text(yaml.safe_dump({**base, "SM_NTHREADS": 1}))
        man["base_yaml"] = str(a.base_yaml)
    for n in range(a.lo, (a.hi or a.lo) + 1):
        adj = build_graph(n)
        cache: dict = {}
        for name in a.orders:
            order = order_for(name, adj, n, cache)
            q = eplus_frontier(adj, order)
            if max(q) > a.max_frontier:
                print(f"n={n} {name}: E+ frontier {max(q)} > {a.max_frontier}; skipped")
                continue
            stem = f"sqsum{n}_{name}"
            man["runs"] = [x for x in man["runs"] if x["stem"] != stem]
            edges = sorted((min(u, v), max(u, v)) for u in adj for v in adj[u] if u < v)
            lines = [" ".join(str(v) for v in order)] + [f"{u} {v}" for u, v in edges]
            (out / f"{stem}.txt").write_text("\n".join(lines) + "\n")
            man["runs"].append({"n": n, "order_name": name, "stem": stem, "order": order,
                                "eplus_q_max": max(q), "eplus_q": q,
                                "ours_fs_max": max(our_frontier(adj, cache.get("kpw", order)))})
            print(f"n={n} {name}: E+ frontier max {max(q)} (incl. n+1) -> {stem}.txt")
    man["runs"].sort(key=lambda x: (x["n"], x["order_name"]))
    mp.write_text(json.dumps(man, indent=1))
    return 0


# ── script ───────────────────────────────────────────────────────────────

def cmd_script(a) -> int:
    d = Path(a.dir)
    man = json.loads((d / "manifest.json").read_text())
    q = shlex.quote
    py = a.python
    lines = ["#!/bin/sh",
             "# Generated by eplus_compare script.  Runs from the hamiltonian repo root.",
             f"# E+ runs: {sum(1 for r in man['runs'])}; ours: {len(OURS)} settings per n.",
             "set -u",
             f"D={q(str(d.resolve()))}",
             f"MG={q(str(Path(a.makegraph).expanduser()))}",
             f"DH={q(str(Path(a.dynahamp).expanduser()))}",
             'TIME="/usr/bin/time -l"; [ "$(uname)" = Linux ] && TIME="/usr/bin/time -v"',
             ""]
    ns = sorted({r["n"] for r in man["runs"]})
    for r in man["runs"]:
        s = r["stem"]
        lines += [f'if [ ! -s "$D/{s}.err" ] || ! grep -q "That.s all" "$D/{s}.err"; then',
                  f'  echo "E+ {s}"',
                  f'  "$MG" {s} < "$D/{s}.txt" > "$D/{s}.mg.log" 2>&1 &&',
                  f'  $TIME "$DH" /tmp/{s}.gb > "$D/{s}.out" 2> "$D/{s}.err"',
                  "fi"]
    if not a.no_ours:
        for n in ns:
            for prune, th in OURS:
                if th == "t1" and not man.get("base_yaml"):
                    continue
                f = f"ours{n}_{prune}_{th}.txt"
                yml = f' --machine-yaml "$D/{th}.yaml"' if man.get("base_yaml") else ""
                lines += [f'if [ ! -s "$D/{f}" ] || ! grep -q "ham_paths=" "$D/{f}"; then',
                          f'  echo "ours n={n} prune={prune} {th}"',
                          f'  $TIME {py} -m hamiltonian.claude.ham_count {n} --sort-merge --verbose'
                          f' --instrument --prune {prune}{yml} > "$D/{f}" 2>&1',
                          "fi"]
    p = d / "run_eplus.sh"
    p.write_text("\n".join(lines) + "\n")
    p.chmod(0o755)
    print(f"wrote {p}")
    return 0


# ── parse ────────────────────────────────────────────────────────────────

_CLS = re.compile(r"There are (\d+) (\d+)-classes,")
_CON = re.compile(r"resulting from (\d+) contributions and filling (\d+) pointers")
_PATHS = re.compile(r"There are (\d+) Hamiltonian (\d+)-paths")
_STORE = re.compile(r"Storage requirements: (\d+) memsize, (\d+) deg, (\d+) wtsize")
_FRONT = re.compile(r"The frontier for (\d+)-classes is(.*)\.")
# /usr/bin/time: macOS -l and Linux -v
_REAL_MAC = re.compile(r"^\s*([\d.]+) real\b", re.M)
_RSS_MAC = re.compile(r"^\s*(\d+)\s+maximum resident set size", re.M)
_REAL_LNX = re.compile(r"Elapsed \(wall clock\) time.*?: (?:(\d+):)?(\d+):([\d.]+)")
_RSS_LNX = re.compile(r"Maximum resident set size \(kbytes\): (\d+)")
_FOOT_MAC = re.compile(r"^\s*(\d+)\s+peak memory footprint", re.M)
_CPU_MAC = re.compile(r"^\s*[\d.]+ real\s+([\d.]+) user\s+([\d.]+) sys", re.M)
_CPU_LNX = re.compile(r"User time \(seconds\): ([\d.]+)\s+System time \(seconds\): ([\d.]+)")


def parse_footprint(text: str) -> float | None:
    """macOS peak memory footprint (GB): unlike the maximum resident set size
    it includes pages macOS has compressed, so it shows memory pressure."""
    m = _FOOT_MAC.search(text)
    return int(m.group(1)) / 2 ** 30 if m else None


def parse_cpu(text: str) -> float | None:
    """user + sys CPU seconds from /usr/bin/time; unlike wall time it is not
    inflated by other load on the machine."""
    m = _CPU_MAC.search(text) or _CPU_LNX.search(text)
    return float(m.group(1)) + float(m.group(2)) if m else None


def parse_time(text: str) -> tuple[float | None, float | None]:
    """(wall seconds, peak RSS in GB) from /usr/bin/time -l or -v output."""
    m = _REAL_MAC.search(text)
    if m:
        r = _RSS_MAC.search(text)
        return float(m.group(1)), (int(r.group(1)) / 2 ** 30 if r else None)
    m = _REAL_LNX.search(text)
    if m:
        h, mi, s = m.groups()
        r = _RSS_LNX.search(text)
        return (int(h or 0) * 3600 + int(mi) * 60 + float(s),
                int(r.group(1)) / 2 ** 20 if r else None)
    return None, None


def parse_eplus(out_text: str, err_text: str) -> dict:
    steps: dict[int, dict] = {}
    last = None
    for line in err_text.splitlines():
        m = _CLS.search(line)
        if m:
            last = int(m.group(2))
            steps.setdefault(last, {})["classes"] = int(m.group(1))
            continue
        m = _CON.search(line)
        if m and last is not None:
            steps[last]["contribs"], steps[last]["pointers"] = int(m.group(1)), int(m.group(2))
            continue
        m = _FRONT.search(line)
        if m:
            steps.setdefault(int(m.group(1)), {})["q"] = len(m.group(2).split())
    paths = {int(m.group(2)): int(m.group(1)) for m in _PATHS.finditer(out_text)}
    st = _STORE.search(err_text)
    wall, rss = parse_time(err_text)
    return {"steps": steps, "paths": paths, "finished": "That's all" in err_text,
            "maxmemptr": int(st.group(1)) if st else None,
            "maxwtptr": int(st.group(3)) if st else None,
            "wall_s": wall, "rss_gb": rss, "cpu_s": parse_cpu(err_text),
            "footprint_gb": parse_footprint(err_text),
            "error": next((l for l in err_text.splitlines()
                           if l.startswith(("Oops", "Sorry", "Overflow", "I can't"))), None)}


def load_bfile(path: Path) -> dict[int, int]:
    out = {}
    if path.exists():
        for line in path.read_text().split("\n"):
            p = line.split()
            if len(p) == 2 and p[0].isdigit():
                out[int(p[0])] = int(p[1])
    return out


def cmd_parse(a) -> int:
    from .run_plots import parse_log
    d = Path(a.dir)
    out = Path(a.out or d / "report")
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((d / "manifest.json").read_text())
    bfile = load_bfile(Path(a.bfile))
    rows = []
    eplus: dict = {}
    for r in man["runs"]:
        s, n = r["stem"], r["n"]
        fo, fe = d / f"{s}.out", d / f"{s}.err"
        if not fe.exists():
            continue
        e = parse_eplus(fo.read_text() if fo.exists() else "", fe.read_text(errors="replace"))
        eplus[(n, r["order_name"])] = e
        cnt = e["paths"].get(n)
        S = e["steps"]
        rows.append({"n": n, "method": f"E+ {r['order_name']}", "frontier": r["eplus_q_max"],
                     "time_s": e["wall_s"], "cpu_s": e["cpu_s"], "rss_gb": e["rss_gb"],
                     "footprint_gb": e["footprint_gb"],
                     "peak": max((v.get("classes", 0) for v in S.values()), default=None),
                     "total": sum(v.get("classes", 0) for v in S.values()),
                     "contribs": sum(v.get("contribs", 0) for v in S.values()),
                     "count": cnt, "ok": (cnt == bfile.get(n)) if cnt is not None else None,
                     "note": e["error"] or ("" if e["finished"] else "unfinished")})
        if r["order_name"] == "natural" and e["paths"]:
            bad = [m for m, c in e["paths"].items() if m in bfile and bfile[m] != c]
            rows[-1]["note"] += (f" prefix series m<={max(e['paths'])}"
                                 + (f", MISMATCH at {bad}" if bad else ", all match b071983"))
    ours: dict = {}
    for n in sorted({r["n"] for r in man["runs"]}):
        kpw = next((r["order"] for r in man["runs"] if r["n"] == n and r["order_name"] == "kpw"),
                   None)
        rk = next((r["order"] for r in man["runs"] if r["n"] == n and r["order_name"] == "rkpw"),
                  None)
        kpw = kpw or (rk[::-1] if rk else None)
        for prune, th in OURS:
            f = d / f"ours{n}_{prune}_{th}.txt"
            if not f.exists():
                continue
            runs = [x for x in parse_log(str(f)) if x.n == n]
            if not runs:
                continue
            x = runs[-1]
            ours[(n, prune, th)] = x
            txt = f.read_text(errors="replace")
            wall, rss = parse_time(txt)
            same = kpw is not None and x.order_known and list(x.order) == list(kpw)
            rows.append({"n": n, "method": f"ours {prune} {th}", "frontier": max(s.fs for s in x.steps),
                         "time_s": wall if wall is not None else x.dp_s, "dp_s": x.dp_s,
                         "cpu_s": parse_cpu(txt), "rss_gb": rss,
                         "peak": max(s.states_out for s in x.steps),
                         "total": sum(s.states_out for s in x.steps),
                         "contribs": sum((s.edges or 0) for s in x.steps) or None,
                         "count": x.paths, "ok": x.paths == bfile.get(n) if x.paths else None,
                         "note": "" if same else "ordering differs from manifest"})
    write_report(rows, eplus, ours, man, out)
    return 0


def _f(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return "yes" if v else "NO"
    if isinstance(v, float):
        return f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def write_report(rows, eplus, ours, man, out: Path):
    cols = ["n", "method", "frontier", "time_s", "cpu_s", "rss_gb", "footprint_gb", "peak", "total", "contribs",
            "ns_per_contrib", "count", "ok", "note"]
    for r in rows:
        t = r.get("dp_s") or r.get("time_s")      # ours: DP time, without the ordering
        r["ns_per_contrib"] = t * 1e9 / r["contribs"] if t and r.get("contribs") else None
    rows.sort(key=lambda r: (r["n"], r["method"]))
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(_f(r.get(c)) for c in cols) + " |" for r in rows]
    md += ["", "frontier: largest E+ frontier including n+1, or our largest fs.",
           "time_s: wall time from /usr/bin/time (E+ includes reading the graph; ours "
           "includes computing the ordering, see dp_s in the CSV).",
           "footprint_gb: macOS peak memory footprint, E+ only (it includes compressed pages; "
           "for ours /usr/bin/time reports the footprint of the wrong process, so it is omitted).",
           "cpu_s: user + sys CPU from /usr/bin/time (all threads; robust to other load).",
           "contribs: E+ contributions; ours: contributions written after pruning (edges=)."]
    (out / "eplus_summary.md").write_text("\n".join(md) + "\n")
    import csv
    with open(out / "eplus_compare.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols + ["dp_s"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    try:
        _plots(rows, eplus, ours, out)
    except ImportError:
        pass
    print(f"wrote {out}/eplus_summary.md and eplus_compare.csv")


def _plots(rows, eplus, ours, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    for (n, oname), e in eplus.items():
        if oname != "rkpw" or not e["steps"]:
            continue
        fig, ax = plt.subplots(figsize=(8, 4.5))
        S = sorted((m, v["classes"]) for m, v in e["steps"].items() if "classes" in v)
        # E+ under reverse(pi) after m vertices has the frontier we have after n-m steps
        ax.semilogy([n - m for m, _ in S], [max(c, 1) for _, c in S], "o-", ms=3,
                    label="E+ classes (reverse order; x = n − m)")
        for (nn, prune, th), x in ours.items():
            if nn == n and th == "t1":
                ax.semilogy([s.step + 1 for s in x.steps], [max(s.states_out, 1) for s in x.steps],
                            ".-", ms=3, label=f"ours, prune={prune}")
        ax.set_xlabel("vertices processed by our DP (same frontier set)")
        ax.set_ylabel("classes / states"); ax.legend(fontsize=8)
        ax.set_title(f"n = {n}: E+ vs our DP, same frontier sets")
        fig.tight_layout(); fig.savefig(out / f"eplus_steps_n{n}.png", dpi=150); plt.close(fig)
    meth = sorted({r["method"] for r in rows})
    if len({r["n"] for r in rows}) < 2:
        return
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for mth in meth:
        R = sorted((r for r in rows if r["method"] == mth), key=lambda r: r["n"])
        for a, key in zip(ax, ("time_s", "rss_gb", "peak")):
            pts = [(r["n"], r[key]) for r in R if r.get(key)]
            if pts:
                a.semilogy(*zip(*pts), "o-", ms=3, label=mth)
    for a, t in zip(ax, ("wall time (s)", "peak RSS (GB)", "peak classes / states")):
        a.set_title(t); a.set_xlabel("n"); a.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "eplus_across_n.png", dpi=150); plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="eplus_compare", description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen", help="write makegraph inputs and a manifest")
    g.add_argument("lo", type=int)
    g.add_argument("hi", type=int, nargs="?")
    g.add_argument("--out", required=True)
    g.add_argument("--orders", nargs="+", choices=ORDERS, default=["rkpw"],
                   help="rkpw: reverse of our kobayashi-pw order (optimal for E+, default); "
                        "kpw: our order as is; natural: 1..n (gives the prefix series)")
    g.add_argument("--max-frontier", type=int, default=20,
                   help="skip orderings whose E+ frontier (incl. n+1) exceeds this (default 20)")
    g.add_argument("--base-yaml", help="machine.yaml for our runs; a 1-thread copy is also written")
    s = sp.add_parser("script", help="write run_eplus.sh")
    s.add_argument("dir")
    s.add_argument("--dynahamp", required=True)
    s.add_argument("--makegraph", required=True)
    s.add_argument("--python", default="uv run python", help="how to run our code (default: uv run python)")
    s.add_argument("--no-ours", action="store_true", help="only the E+ runs")
    p = sp.add_parser("parse", help="summarize the outputs")
    p.add_argument("dir")
    p.add_argument("--out")
    p.add_argument("--bfile", default="data/b071983.txt")
    a = ap.parse_args(argv)
    return {"gen": cmd_gen, "script": cmd_script, "parse": cmd_parse}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
