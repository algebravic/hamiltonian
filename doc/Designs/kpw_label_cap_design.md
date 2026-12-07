# Bounding the time spent choosing among pathwidth-optimal orderings

Status: implemented 2026-11-27 (`ham_kpw.kpw_order`, `ham_count --kpw-max-labels/--kpw-time-budget`); results at the end.

## Problem

`--ordering kpw` has two stages:
1. find the minimum pathwidth, and the DAG of the pathwidth-optimal orderings;
2. minimise a secondary cost, by default the fitted work model, over that DAG.

The work cost is not additive along the DAG, so stage 2 keeps a set of Pareto labels, the non-dominated partial costs, at each DAG node. On graphs with many nearly equivalent optimal orderings, this set grows without limit.

Measured on k×k grids in the Linux VM, with the DSL engine and the work cost:

| grid | pw | DAG nodes | stage 1 | stage 2 | labels |
|---|---|---|---|---|---|
| 7×7 | 7 | 20 k | 0.0 s | 0.5 s | 148 |
| 8×8 | 8 | 80 k | 0.2 s | 5.2 s | 487 |
| 9×9 | 9 | 318 k | 0.7 s | 86.8 s | 2200 |
| 10×10 | 10 | 1.25 M | 7.4 s | not finished (est. 15–25 min) | — |

For comparison, the square-sum graphs G_n for n ≤ 63 use 26–318 labels and at most 2.6 s in stage 2.

Capping the labels (`--kpw-max-labels L`) makes the result possibly non-optimal (reported as "truncated"). On grids it loses almost nothing:

| grid | L | stage 2 | value | exact? |
|---|---|---|---|---|
| 8×8 | ∞ (487) | 5.2 s | 7818 | yes |
| 8×8 | 8 | 1.0 s | 7818 | no (same value) |
| 9×9 | ∞ (2200) | 86.8 s | 1.794e5 | yes |
| 9×9 | 512 | 56.4 s | 1.794e5 | no |
| 9×9 | 128 | 24.4 s | 1.794e5 | no |
| 9×9 | 32 | 9.8 s | 1.794e5 | no |
| 9×9 | 8 | 7.6 s | 1.817e5 (+1.3%) | no |
| 10×10 | 16 | 45.3 s | 1.368e7 | no |

At 9×9 the stage-2 time grows like about L^0.6 between L = 32 and 512 (9.8 → 24.4 → 56.4 s), and the cap is not tight beyond that (87 s with no cap at 2200 labels). A truncated run can still return the exact optimum value, but the solver cannot certify this.

## Proposal

**1. A progressive cap (new default behaviour).** When `--kpw-max-labels` is not given, stage 2 runs a sequence of capped solves with caps L₀, 8L₀, 64L₀, …. The defaults are L₀ = 64, then 512, 4096, and finally no cap. It stops at the first of:
- **(a)** a run that is not truncated. Its result is the exact optimum, the same answer as today. For G_n (26–318 labels) this usually takes two runs, 64 (truncated) and 512 (exact).
- **(b)** the time budget is exhausted. Before each further run, its time is predicted as the last run's time multiplied by the growth of the last two runs, or by 3 if there was only one. If that would exceed the remaining budget, stop and return the best ordering found so far, with a warning.

Each truncated run gives a valid pathwidth-optimal ordering whose value is an upper bound on the optimum. The best of these is kept.

**2. A budget option.** `--kpw-time-budget SECONDS` (default 60) applies to stage 2 only. Stage 1 is not interrupted; it was at most 7.4 s in every case measured.

**3. An explicit cap keeps today's behaviour.** `--kpw-max-labels L` means a single run with cap L, exactly as now. `--kpw-max-labels 0` means no cap and no budget: the exact optimum, however long it takes.

**4. Reporting.** The `kpw:` log line gains the sequence of caps, each with its time and value, and says whether the result is exact:
```
kpw: pw=10 ... opt(work,DSL-c) caps=64:12.1s/1.368e7,512:61.3s/1.368e7 stop=budget value=1.368e7 (not proven optimal)
```
If the work model's value could not be certified, the "(truncated)" marker remains, so that logs and tables can tell an exact optimum from a near-optimal ordering.

**5. Both engines.** The same loop wraps `_dsl_order` (DSL engine) and the kopt/Python path, since both already accept `max_labels` and report `exact`. `kpw_candidates` passes the same settings to each cost it optimises.

## Why not the alternatives

- **A fixed default cap.** Simple, but it silently gives up exactness on G_n whenever labels exceed the cap. The progressive cap keeps exact results wherever they are cheap.
- **Interrupting a run.** The DSL solve runs in-process, in generated C, and cannot be stopped cleanly. Predicting the next run's time and not starting it is simpler, and errs only by at most one run's time.
- **Switching to an additive cost (v2) for large label sets.** That changes the objective, not just the precision, and v2 was the weakest cost on G_n.

## Where it lives

- `ham_kpw.py`: a new helper `_progressive(solve_once, budget, caps)`, called from `kpw_order` when `max_labels is None`, and the new log fields in `KpwResult.summary()`.
- `ham_count.py`: the new `--kpw-time-budget` option, and the meaning of `--kpw-max-labels 0`.

## Tests

1. On G_n for n = 40–56, the progressive default returns the same ordering and value as an uncapped run, and is marked exact.
2. On the 9×9 grid with a 15 s budget, it stops after the 64-label run, returns a truncated result, and the value equals the 32-label value or better.
3. `--kpw-max-labels L` gives identical results to today's code. `--kpw-max-labels 0` gives the exact optimum.

## Open question

Is the work model meaningful on graphs unlike G_n, such as grids or knight graphs? It was fitted only on G_n. Telling the work-model optima apart there is of doubtful value, which is a further reason to bound the time spent on it.

## Results (Linux VM, DSL engine, work cost, default budget 60 s)

| graph | caps run | stop | stage-2 time | value | uncapped |
|---|---|---|---|---|---|
| G_50 | 64: 0.2 s, 512: 0.2 s | exact | 0.4 s | 1.263e5 | same order |
| G_58 | 64: 3.1 s, 512: 2.8 s | exact | 5.9 s | 7.818e8 | 2.9 s, same value |
| G_63 | 64: 8.6 s, 512: 8.5 s | exact | 17.1 s | 1.044e11 | |
| 8×8 grid | 64: 1.1 s, 512: 2.8 s | exact | 3.9 s | 7818 | 5.2 s |
| 9×9 grid (budget 15 s) | 64: 10.6 s | budget | 10.6 s | 1.794e5 (= optimum, not certified) | 86.8 s |
| 10×10 grid | 64: 60.8 s | budget | 60.8 s | 1.304e7 | est. 15–25 min |

The cost of the progressive default on G_n is about twice the single exact run, because the 64-label run is truncated (up to about 9 s at n = 63). That is negligible next to the DP.

End to end, `ham_count --graph data/Dimacs/grid_10_10.dimacs --sort-merge --kpw-time-budget 20` gives 730044829512632 Hamiltonian paths, equal to OEIS A120443(10); the ordering took 13.5 s and the DP 4.2 s.

Tests are in `tests/test_kpw.py`:
- `test_progressive_equals_uncapped` (G_40, 48, 56, both engines);
- `test_progressive_budget_stops_on_grid`;
- `test_explicit_cap_single_run`.

All of `test_kpw.py` passes (50 passed, 7 skipped).

Also changed: with `--prune drop`, the per-step `[prune]` lines are now printed only with `-v` or `--instrument`.
