# Memory budget from available memory, not total RAM

Status: implemented 2026-12-07 (see §6). The margin rule was revised during implementation (§2).

## 1. Problem

The sort–merge backend plans every step against a budget:

```
B = ram − 4 GiB − (CRT snapshots held in RAM)          (sm_merge_budget, ham_dp_c.c)
```

Here `ram` is the physical RAM (`hw.memsize` or `MemTotal`), minus `--mem-reserve-gb` if given. B sets:
- the in-sweep spill limit, beyond which runs go to SSD;
- the A1 merge plan;
- the worker buffer size.

When other programs hold memory, B is larger than what the OS can actually give. The run then does not spill in an orderly way: macOS compresses its pages instead, and Linux would swap.

Observed on the M3 (16 GB), n = 70 (`data/m3/m3_70_newy.txt`):
- 7.4 GB was available at the start, but B = 12 GB;
- at steps 41–42 the merges were predicted to need up to 12 GB (`pred_peak`), while resident memory stayed at 7.4 GB;
- those merges were 2.8–3.5× slower than on the M3 Pro, with no spilling at all.

That is the signature of compressed memory, and our own spill was never triggered.

## 2. Change

Plan against the memory that is available when the DP starts:

```
avail  = memory available at the start of the DP (sysload.memory(): macOS
         kern.memorystatus_level × hw.memsize; Linux MemAvailable)
margin = 10% of avail, clamped to [0.5 GiB, 4 GiB]
B      = avail − margin, at most ram − 1 GiB, at least 1 GiB
ram_eff = B + 4 GiB                 (so that sm_merge_budget gives B)
```

`--mem-reserve-gb` is still applied after this, as before.

- **No C change.** `ram_eff` is passed where `ram` is passed now. The C budget, the spill limit, the A1 plan, the worker-cap choice and the default CRT snapshot size (`ram // 16`) all follow from it.
- **When it is measured.** `avail` is read inside `count_hamiltonian_paths_sm`, after the ordering and the Python-side graph setup. So it already excludes this process's own memory at that point (Python, the ordering DAG). What remains for the tables is what the planner gets.
- **Margin.** 10% of available, between 0.5 and 4 GiB, for other programs' growth during the run and for allocator slack. The 4 GiB cap keeps the big machine's budget close to what it had: about 736 GB with 740 GB available, against 764 GB before.
- **The 4 GiB OS reserve is not applied again.** Available memory already excludes the OS and the other programs. On a machine with little RAM the old rule gave B = 0: the VM, with 3.8 GB total, spilled every run.
- **Bounds.** B ≤ ram − 1 GiB, and B ≥ 1 GiB. Below 1 GiB the run spills almost everything but stays correct.
- **Unknown available memory** (no `sysctl` or `/proc`), or an explicit `ram_bytes`: `ram` is used, as today.

Example, M3 with 7.4 GB available: margin 0.74, so B = 6.7 GB instead of 12 GB. Steps 41–44 then spill to SSD in sequential runs instead of being compressed.

## 3. Interface

- `ham_count --memory-budget available|total`, default `available`. `total` restores the old behaviour. The same option exists as the `memory_budget=` argument of `count_hamiltonian_paths_sm`.
- One line is printed at the start of the DP (with the other `#` lines):
  ```
  # memory budget: 16.0 GB total, 7.4 GB available at start -> planning with 6.7 GB (--memory-budget available)
  ```
  The budget printed is B: what `sm_merge_budget` will return before CRT snapshots are subtracted.
- `--ram-gb` (SA ordering only) is unrelated and stays as it is.

## 4. What is not changed, and limits

- **Measured once.** If another program grows during the run, nothing reacts. Re-reading the available memory each step in C, and lowering `sm_spill_limit`, is a possible follow-up. It needs care, because our own previous-step tables count as "used" at that moment.
- **Plans that exceed the budget.** At step 43 on the M3, the A1 plan's `pred_peak` (17.4 GB) exceeded the budget (12 GB). The plan can exceed B when even its smallest variant does not fit. A smaller B makes this case more frequent at the largest steps. This change does not alter how that case is handled; it is worth checking in the `[inst]` output of the next M3 run.
- **macOS's measure of available memory.** It counts memory macOS can reclaim (inactive and file-backed pages) as available. That is the right notion here, but freeing those pages is not free when the run grows into them.

## 5. Verification

- **Unit:** the arithmetic of `_effective_ram()` (a new helper), with given (total, available) values: the margin, the floor, the cap at total, `--mem-reserve-gb` applied after, and `total` policy unchanged.
- **Counts unchanged:** b071983 for a few n with both policies; the existing sort–merge tests pass, since with ample available memory the budget changes little.
- **Effect:** the next M3 n = 70 run. Expect more `spilled=` at steps 41–44, and merge times closer to the M3 Pro's (a ratio near the thread ratio, not 3×).

## 6. Implementation notes

- `hamiltonian/claude/ham_dp_c.py`: `_effective_ram(ram, avail, policy)`, and its use in `count_hamiltonian_paths_sm` before `--mem-reserve-gb`.
- `hamiltonian/claude/ham_count.py`: `--memory-budget`.
- `tests/test_memory_budget.py`.
