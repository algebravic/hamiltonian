# Comparing Knuth's Algorithm E+ (`dynahamp.w`) with our frontier DP

Status: the tool is implemented (`hamiltonian/claude/eplus_compare.py`). The E+ runs must be done on the Mac, which has the Stanford GraphBase; the VM has no SGB.

## What E+ computes

`dynahamp` reads an SGB graph on vertices 1..n and processes them in label order. It adds a vertex `n+1` (printed `!`) adjacent to every vertex, so Hamiltonian paths of G become Hamiltonian cycles of G⁺. After step m it holds the equivalence classes of m-configs. A class is a code per vertex of the frontier F_m ∪ {n+1}: bare 0, inner −1, or outer j, where the two outer ends of a subpath share j. The classes live in a trie whose keys are those codes, with bignum weights of at most 100 decimal digits.

A by-product is the number of Hamiltonian paths of every prefix G|{1..m}. The run reports these as "There are N Hamiltonian m-paths."

E+ has no completability pruning. It is single-threaded. Its tables are allocated once at their maximum sizes, which are compile-time constants:
- `memsize` = 3·10⁹ trie pointers × 8 B = 24 GB;
- `wtsize` = 10⁹ classes × 56 B of weight;
- `oldmemsize` = 450 MB;
- `deg` = 10, which allows at most 8 subpaths, because codes must be < 10.

On macOS `malloc` of these sizes succeeds lazily, so only the pages actually touched count against RAM.

## Frontiers: E+ is our DP run backwards

For an ordering π and a prefix S of π:
- **Ours:** the frontier is {v ∈ S : v has a neighbour ∉ S}, the vertex-separation boundary.
- **E+:** the frontier is {v ∉ S : v has a neighbour ∈ S}, plus the vertex n+1.

With P the complement of S, Knuth's frontier for S under π equals ours for P under reverse(π). Hence:
- **The optimal ordering for E+ is the reverse of an optimal ordering for us.** Its largest frontier is pw + 1, the +1 being n+1.
- **The natural ordering 1..n**, the only one that gives the prefix series for the square-sum graphs (G_N|{1..m} = G_m), has frontier growing linearly in n.

Largest frontiers computed with the tool (q includes n+1):

| n | ours, kpw order | E+, reverse kpw | E+, kpw order | E+, natural order |
|---|---|---|---|---|
| 30 | 5 | 6 | 8 | 20 |
| 40 | 7 | 8 | 13 | 28 |
| 50 | 9 | 10 | 17 | 36 |
| 60 | 13 | 14 | 20 | 46 |

So for G_n the prefix-series feature is usable only for small N. The fair comparison feeds E+ the reverse of our kobayashi-pw ordering. That is the same DAG optimum, of cost `edges`, which was chosen for our direction, so it is optimal in width but not necessarily in E+'s class counts.

E+ relabels nothing: it processes in label order. So the tool writes G_n with the vertex names (the original numbers) listed in the chosen order. `makegraph` numbers vertices in the order of its first input line.

## Experiment

For each n in a range (default 40..60; E+ is single-threaded, so start small):

1. **E+, reverse-kpw order:** `makegraph sqsumN_rkpw < sqsumN_rkpw.txt`, then `/usr/bin/time -l dynahamp /tmp/sqsumN_rkpw.gb`.
2. **E+, natural order**, while its frontier is at most 20 (about n ≤ 30). This shows the prefix series and why it does not scale.
3. **Ours, `--sort-merge --verbose --instrument`, with three settings:**
   - `--prune none` with 1 thread: same algorithmic content as E+, one core;
   - `--prune drop` with 1 thread;
   - `--prune drop` with all threads, the production setting.

   The thread count comes from a generated `machine.yaml` passed with `--machine-yaml`.

## Measurements

| | E+ (parsed from its output) | ours (via `run_plots.parse_log`) |
|---|---|---|
| per step | classes ("There are K m-classes"), contributions, trie pointers, frontier | states, contributions (`edges=`) |
| totals | final count at m = n (checked against b071983), storage line (`maxmemptr`, `maxwtptr`) | DP time, peak and total states |
| time and memory | wall time and peak RSS from `/usr/bin/time -l` (macOS) or `-v` (Linux) | the same, from the log and `/usr/bin/time` |

Derived figures:
- time per contribution (ns), for E+ vs ours with 1 thread and no pruning: the engineering (trie with bignums vs sort–merge with 64-bit CRT residues);
- the class/state ratio per step under the same frontier sets. E+ under reverse(π) and ours under π visit the same frontier sets in opposite directions; the per-step counts differ, but the peak and total are comparable;
- what pruning and threads add.

## Output

The `parse` subcommand writes to `--out`:
- `eplus_summary.md` and `eplus_compare.csv`;
- `eplus_steps_nN.png`: classes per step for E+ (plotted against n − m, so that it lines up with our step) and our states per step;
- `eplus_across_n.png`: time, peak RSS, and peak classes/states against n, for each method.

## Caveats to state in the talk

- E+ was written to be clear (Knuth calls it "hastily hacked" from DYNAHAM) and to get the prefix series; it was not tuned for throughput. Comparing times measures two different design goals.
- E+'s weights are exact bignums; ours are residues modulo 2⁶⁴ with CRT replays when needed. That is part of the engineering difference, not a flaw in either.
- E+'s fixed table sizes cap n, unless it is recompiled with larger `memsize`, `wtsize` and `oldmemsize`.
