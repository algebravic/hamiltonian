# Spill space: clear failures and an early check — design

Status (2026-12-02): **proposal, not implemented.**
Context: the n = 77 run with the V₇ ordering (`data/linux_data/new_77_sm_new_pruned-v7-failed.txt`) aborted 71 minutes in, during step 61, with

```
FATAL: spill write failed (1272567712 bytes at 39449599072 in /tmp)
```

from three workers. Nothing in the log says why the write failed. Afterwards `df /tmp` showed 88% used, which looked like enough room. But spill files are `unlink`ed as soon as they are created (`sm_spill_open`), so their space was freed when the process died, and `df` could not show the peak.

Two gaps: (1) the failure is not diagnosed; (2) nothing checks, before a step, whether the spill directory can hold what the step is about to spill. A step that cannot fit fails only after its whole sweep has run.

## 1. Diagnose the failure (`sm_pwrite_all`, `sm_spill_open`)

* Report `strerror(errno)` when `pwrite` returns −1. A return of 0 (a short write with no error) is reported as "no progress (disk full?)".
* Add the context needed to act on it:
  * the step;
  * this worker's spill bytes so far, and the total over all workers (a new process-wide atomic `sm_spilled_total`, incremented next to `ws->spilled_bytes`);
  * the free space in the spill directory now, from `fstatvfs(fd)`: `f_bavail · f_frsize`;
  * the reminder that spill files are unlinked, so `df` afterwards shows the space as free;
  * the hint `--spill-dir DIR` (default `$TMPDIR`, then `/tmp`).
* Same treatment for `mkstemp` failing in `sm_spill_open` (`strerror(errno)` and the directory).
* Only one thread prints the full message (`__sync_bool_compare_and_swap` on a flag, as the tmpfs warning does). The others abort without repeating it, so the log shows one clear message instead of three truncated ones.

Example (numbers illustrative):

```
FATAL: spill write failed at step 61: No space left on device
  spill dir /tmp: 0.0 GB free; this step has spilled 1843.2 GB (64 workers),
  this worker 39.4 GB.  Spill files are unlinked, so df shows the space as free
  once the process has exited.  Use --spill-dir on a larger disk.
```

## 2. Check before the sweep, and log free space every step

`sm_fused_sweep` already predicts the step's raw output, before choosing the worker cap: `pred` entries, from `sm_sample_outputs`. It also knows the RAM budget for runs, `sm_spill_limit`. Before the sweep starts:

* **Predicted spill.** S = max(0, ρ · pred · 16 B − `sm_spill_limit`).
  * ρ is the reduction from deduplication within runs, taken from the previous step's `after_run` ratio (1.0 at the first step).
  * S over-estimates when deduplication is stronger than in the previous step, and is exact otherwise. The sample itself has the usual sampling error.
* **Free space.** `statvfs(sm_spill_dir_get())`, using `f_bavail · f_frsize` (what an unprivileged process may use).
* **Decision.**
  * S ≤ 0.8 · free: proceed.
  * 0.8 · free < S ≤ 1.5 · free: proceed, but print a warning with both numbers. The estimate might be high, and the run would otherwise stop for nothing.
  * S > 1.5 · free: stop before the sweep, with the same message as §1 plus the prediction. The run is then lost at the start of the step, not after it. In the V₇ case the stop would have come at the start of step 61, 71 minutes in, rather than during its sweep. For a step that alone would take hours, it saves the whole step.
  * `--spill-check warn` downgrades the stop to a warning (for when the user knows the estimate is pessimistic). `--spill-check off` disables the check. Both are CLI flags and config keys, not environment variables.
* **Logging.** The existing per-step `[inst] runs:` line gains the predicted spill and the free space:

  ```
  runs: total=256 spilled=0 (0.00GB) resident_runs=125.42GB spill_limit=625.84GB
        pred_spill=0.00GB spill_free=412.3GB dir=/tmp
  ```

  This shows how close a run came, even when it succeeded.

**What this cannot catch:** other processes filling the disk during the step, and the CRT snapshot when it is written to disk (`sm_snap_take`, `to_disk`). It shares the directory but is a single table, so the check adds its size to S when a snapshot is due at that step.

## 3. Python side

* `count_hamiltonian_paths_sm(..., spill_check="stop")`; `ham_count --spill-check {stop,warn,off}`.
* At start-up, when `--sort-merge` is used, print the spill directory and its free space once (Python `os.statvfs`), next to the existing `# sort-merge:` line. A run aimed at a small `/tmp` is then visible in the header.

## 4. Tests

1. **Forced spill into a full directory.** A small loopback-size directory is not available in CI. Instead, add a test hook to `sm_pwrite_all` that fails after N bytes with `ENOSPC`, set from Python (`sm_set_spill_fail_after(bytes)`, test-only). The test checks for one FATAL message with "No space left on device", the step, and the total. The process aborts, so the test runs it in a subprocess, as `test_sm_crt.py` already does.
2. **The pre-step check.** With the existing `HAM_SM_SPILL_LIMIT` test hook forcing a small RAM budget, and a fake free-space value from a second test hook (`sm_set_spill_free_override(bytes)`): S > 1.5 · free stops before the sweep with the expected message, and `warn` proceeds. Both hooks are test-only setters, not environment variables.
3. **No behaviour change otherwise.** `tests/test_sm_merge.py` (which forces spills) passes unchanged, with `spill_check="stop"` and plenty of space.

## 5. Not proposed

Picking the spill directory automatically (the largest writable filesystem). It is convenient, but it could put hundreds of GB on a disk the user did not intend, and `--spill-dir` is explicit.
