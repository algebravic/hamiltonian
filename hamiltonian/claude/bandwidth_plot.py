"""Plot and compare the output of ``cacheprobe --bandwidth``
(doc/bandwidth_probe_method.md).

    python -m hamiltonian.claude.bandwidth_plot bandwidth_m3.yaml bandwidth_m3pro.yaml \\
        -o bandwidth.pdf

One page per kernel: aggregate GB/s against the per-thread working set W
(log scale), one line per thread count T; with several files, one line style
per machine.  Dotted vertical lines mark the cache sizes of the first file.
A plateau table (GB/s per level and T, all files side by side) is printed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def load(path: str) -> tuple[str, dict]:
    d = yaml.safe_load(Path(path).read_text())["cacheprobe"]
    return Path(path).stem.removeprefix("bandwidth_"), d


def plateau_table(runs: list[tuple[str, dict]]) -> str:
    lines = []
    kernels = list(runs[0][1]["bandwidth"]["plateaus"])
    for k in kernels:
        lines.append(f"{k}:")
        for name, d in runs:
            pl = d["bandwidth"]["plateaus"].get(k, {})
            cells = []
            for lvl, byT in pl.items():
                if byT:
                    cells.append(f"{lvl} " + " ".join(f"T{t}={v:.0f}" for t, v in byT.items()))
            lines.append(f"  {name:>12}: " + ";  ".join(cells))
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="+")
    ap.add_argument("-o", "--output", default="bandwidth.pdf")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    runs = [load(f) for f in a.files]
    print(plateau_table(runs))
    styles = ["-", "--", ":", "-."]
    lv = runs[0][1]["bandwidth"]["levels_bytes"]
    kernels = list(runs[0][1]["bandwidth"]["curves"])
    with PdfPages(a.output) as pdf:
        for k in kernels:
            fig, ax = plt.subplots(figsize=(8, 5))
            for mi, (name, d) in enumerate(runs):
                curves = d["bandwidth"]["curves"].get(k, {})
                for ti, (T, pts) in enumerate(curves.items()):
                    if not pts:
                        continue
                    ax.plot([p[0] for p in pts], [p[1] for p in pts],
                            styles[mi % len(styles)], color=f"C{ti}",
                            label=f"{name} T={T}")
            for key in ("L1d", "L2", "L3"):
                if lv.get(key, -1) and lv.get(key, -1) > 0:
                    ax.axvline(lv[key], color="grey", ls=":", lw=0.8)
                    ax.text(lv[key], ax.get_ylim()[1] * 0.98, key, fontsize=8,
                            ha="right", va="top", color="grey")
            ax.set_xscale("log", base=2)
            ax.set_xlabel("working set per thread W (bytes)")
            ax.set_ylabel("aggregate GB/s (bytes requested)")
            ax.set_title(k)
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
