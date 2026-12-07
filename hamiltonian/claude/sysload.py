"""
sysload.py
----------
A one-line report of other load on the machine, printed at the start of a
run (doc/tune_params_and_load_check.md).  Timings taken while a browser or
another computation is running are misleading; this makes that visible in
the log.

    # system: load 1.84 (1 min) on 8 CPUs; memory available 5.2 of 16.0 GB (32%)
    # WARNING: load 1.84 > 1.0 before the run started; busiest: firefox 41%, ...

It only reports; it never stops a run.
"""
from __future__ import annotations

import os
import platform
import subprocess

LOAD_WARN = 1.0          # 1-minute load average before the run starts
MEM_WARN = 0.25          # fraction of RAM available


def _sysctl(key: str) -> str | None:
    try:
        r = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def memory() -> tuple[float | None, float | None]:
    """(available GB, total GB), or None where unknown."""
    if platform.system() == "Darwin":
        tot = _sysctl("hw.memsize")
        lvl = _sysctl("kern.memorystatus_level")      # percent of memory available
        if tot and tot.isdigit():
            t = int(tot) / 2 ** 30
            return (t * int(lvl) / 100 if lvl and lvl.isdigit() else None), t
        return None, None
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) / 2 ** 20          # kB -> GB
        return info.get("MemAvailable"), info.get("MemTotal")
    except (OSError, ValueError):
        return None, None


def top_processes(by: str = "cpu", k: int = 3) -> list[tuple[str, float]]:
    """The k heaviest programs other than this one, summed over processes with
    the same name: (name, %CPU or GB resident)."""
    col = "pcpu" if by == "cpu" else "rss"
    try:
        r = subprocess.run(["ps", "-Ao", f"pid=,{col}=,comm="],
                           capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return []
    me = {os.getpid(), os.getppid()}
    rows: dict[str, float] = {}
    for line in r.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid, val = int(parts[0]), float(parts[1])
        except ValueError:
            continue
        if pid in me or parts[2].strip() in ("ps", "/bin/ps"):
            continue
        name = os.path.basename(parts[2].strip())
        rows[name] = rows.get(name, 0.0) + (val if by == "cpu" else val / 2 ** 20)  # rss in kB
    # summed per program name: a browser is many processes
    return sorted(rows.items(), key=lambda r: -r[1])[:k]


def report(load_warn: float = LOAD_WARN, mem_warn: float = MEM_WARN) -> list[str]:
    """Lines to print (each starting with '#')."""
    try:
        load = os.getloadavg()[0]
    except OSError:
        load = None
    ncpu = os.cpu_count() or 1
    avail, total = memory()
    s = "# system: "
    s += f"load {load:.2f} (1 min) on {ncpu} CPUs" if load is not None else "load unknown"
    if avail is not None and total:
        s += f"; memory available {avail:.1f} of {total:.1f} GB ({100 * avail / total:.0f}%)"
    lines = [s]
    if load is not None and load > load_warn:
        top = ", ".join(f"{n} {v:.0f}%" for n, v in top_processes("cpu"))
        lines.append(f"# WARNING: load {load:.2f} > {load_warn:g} before the run started; "
                     f"timings will be inflated.  Busiest: {top}")
    if avail is not None and total and avail < mem_warn * total:
        top = ", ".join(f"{n} {v:.1f} GB" for n, v in top_processes("rss"))
        lines.append(f"# WARNING: only {avail:.1f} GB ({100 * avail / total:.0f}%) of memory "
                     f"available; the run may spill or swap.  Largest: {top}")
    return lines
