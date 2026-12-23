# tune_params as a command, its output argument, and a load check in ham_count

Status: implemented 2026-12-06.

## 1. `tune_params` gets a `main()` and becomes a command

The script used to run at import time: arguments were parsed, benchmarks compiled and all stages run as module-level code. Now:
- the module level keeps the imports, the C benchmark source `BENCH_C`, and the two probe helpers (`run_cacheprobe`, `run_bandwidth`);
- everything else runs inside `main(argv=None) -> int`;
- `if __name__ == "__main__": sys.exit(main())` keeps `python -m hamiltonian.claude.tune_params` and `python tune_params.py` working;
- `pyproject.toml` gains `tune-params = "hamiltonian.claude.tune_params:main"`, so after `uv sync` the command is `uv run tune-params …`.

The stages, the measurements and the recommendations are unchanged. The code only moved into `main`; text in multi-line strings was not re-indented.

## 2. `--output` is the output file

Before: `--output P` wrote `machine.yaml` in P's directory and ignored P's own name. `--probe-only` and `--bandwidth` did the same.

Now:
- **`--output FILE`** is the machine YAML that is written. Default: no file is written, as before; only the report is printed.
- **Checked before any benchmark runs.** If FILE exists and is a directory, the command stops with an error. If its parent directory does not exist, it also stops; nothing is created silently.
- **`--probe-only`** updates FILE in place, merging the probe keys into it. Default: `./machine.yaml`.
- **`--bandwidth`** writes `bandwidth_<host>.yaml` in FILE's directory, or the current directory. It is a different file by design, so it does not overwrite the machine YAML. To choose its name directly, `--bandwidth-output FILE` was added.

The docstring's old mention of patching `ham_dp_c.py` is removed: the tuner writes YAML, and `ham_dp_c.py` reads it (`--machine-yaml`).

## 3. Load check at the start of `ham_count`

New module `hamiltonian/claude/sysload.py`, called once at the start of a run, prints one line to stderr:

```
# system: load 1.84 (1 min) on 8 CPUs; memory available 5.2 of 16.0 GB (32%)
```

and warns, naming the three heaviest processes, when:
- the 1-minute load average is above 1.0 (the run has not started, so this load is other programs), or
- available memory is under 25% of RAM.

The heaviest programs are ranked by CPU for a load warning and by resident memory for a memory warning (`ps`). Processes with the same name are summed, because a browser runs as many processes.

Sources:
- **macOS:** `os.getloadavg()`; `sysctl hw.memsize`; available = `kern.memorystatus_level`, the percentage of memory available, which macOS also uses for memory pressure.
- **Linux:** `os.getloadavg()`; `MemTotal` and `MemAvailable` from `/proc/meminfo`.

It only reports and never stops a run. `--no-load-check` turns it off.

Caveat: the load average is a 1-minute moving average, so a program that has just started or stopped is only partly reflected. Firefox with many tabs mostly shows as low available memory, not as high load.
