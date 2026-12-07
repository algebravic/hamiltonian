# `run_plots`: plots from verbose sort–merge logs

Status: implemented (`hamiltonian/claude/run_plots.py`).

## Input

One or more logs of `ham_count` with the sort–merge backend, run with `--verbose`; plots of time and memory also need `--instrument`. A log may contain several values of `n`. A run ends at its result line `n= … dp=… ham_paths=…`. Every log line before that line, back to the previous result line, belongs to that run.

Per step the parser reads:

| source line | fields |
|---|---|
| step line `step vertex fs n_back e_bag states_in states_out step_ms cumul_ms {bag}` | the frontier size `fs` and the states before and after the step |
| `[inst] introduce: … Nms` | introduce time |
| `[inst] compute: max= mean=  flush: max= mean=` | worker compute and flush times |
| `[inst] merge_runs(seq): … par_merge: Nms` | merge time |
| `[inst] edges=E states=S` | contributions written to runs (after pruning) |
| `[inst] runs: … spilled=K (G GB)` and `ram_merge: … maxrss_lifetime=G GB` | memory |
| `[prune] … dropped_raw=D` (mode `drop`) | contributions discarded as dead |
| `[prune] … deadD= deadC=` (mode `report`) | states classified, not dropped |

The run header lines give the prune mode (`# sort-merge: … prune=`) and the ordering cost (`ordering=kpw-dag(edges)` or `kpw: … opt(work, …)`). The vertex column gives the ordering, so the tool can tell whether two runs used the same ordering.

## What "saving from pruning" can mean

1. **Within one `drop` run.** Per step, the share of generated contributions that were dropped is `D / (D + E)`. This is a lower bound on the step's work saved: the dropped states would also have had descendants. It needs `--instrument` for `E`. Without it, the tool shows `D` against `states_out`.
2. **A `report` run.** This gives the dead fraction of each step's states, split into `dead_D` and `dead_C`. It does not show the cumulative effect, because nothing is dropped.
3. **A matched pair: `drop` and `none` (or `report`) runs with the same `n` and the same ordering.** This gives the true saving: the ratio of states per step and the ratio of cumulative time. The tool pairs runs automatically when both are present. It refuses to pair runs whose orderings differ, because the ratio would then mix ordering and pruning.

## Output (in `--out DIR`)

- `<run>_overview.{png,pdf}`, four panels:
  - states per step on a log scale, with the frontier size `fs` on a second axis;
  - step time split into introduce / compute / flush / merge / other;
  - pruning: kept vs dropped contributions per step, and the dropped share;
  - memory: the lifetime peak RSS, and the GB spilled per step.
- `compare_states` and `compare_time`: states per step and cumulative time, all runs overlaid (only when there are several runs).
- `prune_pair_n<N>`: for each matched pair, the state ratio and the time ratio per step, and the cumulative time.
- `across_n`, when the logs cover several `n` with the same prune mode: DP time, peak states, and total dropped share against `n`.
- `summary.md` and `steps.csv`: one row per run, and the per-step data, for further use.

## Load balance (`--instrument`)

### What the hash does

In the sweep of each step, worker `i` takes the contiguous slice `[i·N/P, (i+1)·N/P)` of the input table. The table comes out of the previous merge sorted by `eh_hash(key)`, the bijective 64-bit mixer `fmix64`. Introduce then modifies keys in place, but the order is unchanged. So each slice is, in effect, a pseudo-random sample of the states. Without the hash, the table would be sorted by raw key, and a slice would be a range of frontier patterns, whose fan-out (0…2^n_back outputs) and prune rate can differ systematically between slices. The hash also spreads keys over the radix-sort buckets: raw keys use 2 of the 256 buckets. The A1 merge splits the work into T ranges of hash values chosen by sampled splitters.

### What the log contains

Per step:
- each worker's compute and flush times: `[inst] wI  Cms / Fms / 0ms / 0 / 0K`. Under the A1 merge the last three fields are always 0.
- `compute: max= mean=` and `flush: max= mean=`.

It contains no per-worker output counts and no run without the hash. So the log measures the balance that was achieved; it cannot measure the counterfactual.

### Figures: `<run>_balance`

1. **Sweep time per step.** The mean worker time (what perfect balance would give) is stacked with max − mean (the time lost to imbalance). The sum over steps is printed and goes into `summary.md` as `imbalance_loss_s`. `sweep_eff` is Σ mean / Σ max.
2. **Max/mean per step** for compute, flush and their sum. The dashed line is an estimate of the max/mean that the data alone would cause if the slices were uniform random samples:
   - Suppose a state with k outputs (0 ≤ k ≤ 2^n_back) costs a + bk. With mean μ = (E + D)/N (written plus dropped contributions per input state), Var k ≤ μ(2^n_back − μ). So the per-state CV is at most √(2^n_back/μ − 1), and a + bk is no more variable.
   - A slice of N/P states has CV at most √(P/N) times that, and max/mean ≈ 1 + CV·√(2 ln P).
   - This is an estimate under the random-sample model, not a theorem about `fmix64`.
3. **Heat map** of worker time / step mean, for steps with mean ≥ `--heavy` seconds.
4. **Per-worker mean ± sd** over those steps, with the mean correlation between consecutive steps. A correlation near 1 means the same workers are slow every step: the cause is the machine (core type, placement). A correlation near 0 means the cause varies from step to step: noise, contention, or (with poor hashing) data.

`across_n` gains a fourth panel: the share of DP time lost to imbalance.

### C additions (implemented 2026-12-04, `ham_dp_c.c`)

Two additions let the tool separate data imbalance from machine imbalance, and measure what the hash buys:
- **Per-worker counts.** The worker line gains `out=` (`W[i].raw_out`) and `pruned=` at its end; the old fields are kept so that older parsers still work. Their max/mean is the data imbalance actually realised, independent of the machine.
- **A counterfactual from the existing sample.** The cap predictor already samples 65,536 input states (`sample=65536`) and computes their fan-out. Under `--instrument`, sort that sample by raw key, cut it into P contiguous parts, and print max/mean per part of the written outputs and of the outputs before pruning, next to the same for hash order (`[inst] shard_sim: P= S= out_key= out_hash= gen_key= gen_hash=`). Parts are compared by their per-sample mean, because their sizes differ by one. With about 1,000 samples per part, the sampling noise is about 3%. That is enough to show a large effect.

The balance figure has a third column for these:
- max/mean of outputs per worker: raw-key order (sample), hash order (sample; the noise floor), and the actual workers;
- a scatter of worker time against worker outputs on the heavy steps.

`summary.md` gains `sim_out_key` and `sim_out_hash`, the shard-sim figures averaged over the steps, weighted by their mean worker time.

Check (n=52, P=64, VM): the count matches b071983. On the heavy steps, raw-key order gives max/mean 1.1–1.7 and hash order 1.04–1.08, which is at the noise floor for about 100–800 samples per part. The actual workers match the hash-order sample.
