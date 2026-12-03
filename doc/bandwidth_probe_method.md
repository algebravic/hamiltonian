# How `cacheprobe --bandwidth` measures transfer rates

A short guide to the method and to reading the output. The design and the choices behind it are in `bandwidth_probe_design.md`. The code is the `--bandwidth` section of `src/C/cacheprobe.c`.

## Running it

```
python hamiltonian/claude/tune_params.py --bandwidth [--quick]      # writes bandwidth_<host>.yaml
python -m hamiltonian.claude.bandwidth_plot bandwidth_m3.yaml bandwidth_m3pro.yaml -o bw.pdf
```

* **Run time.** Without `--quick`, about 1 minute on a 2-core machine and a few minutes on a 12-core Mac. The 64-core server will take longer, maybe 10 minutes; I haven't run it there.
* **`--quick`** uses fewer sizes (one per octave), three thread counts (1, the P-core or physical-core count, all) and four kernels (read, write, copy, scatter256).
* **Quiet machine.** Run it on an otherwise idle machine. Other load shows up directly in the numbers.

## The idea

Data moves from DRAM to the shared cache (the SLC on Apple, the L3 on x86), then to L2, then to L1, and then into registers. Where it comes from depends on how much data is being touched over and over. So:

1. Give each thread a buffer of W bytes, and run a simple loop over it many times. After the first pass, the buffer sits in the smallest cache that can hold it, and every further pass runs at that level's speed.
2. Measure the bytes per second, then repeat for W from 4 KiB up to hundreds of MB.
3. The curve of GB/s against W has **plateaus**, one per level, joined by drops near each cache size. The height of a plateau is the transfer rate from that level into the core.

Then repeat with T threads, each with its own buffer:

* A **private** level (L1, and L2 on most x86) gives about T times the one-thread rate.
* A **shared** level saturates: adding threads stops helping. The thread count where the curve stops rising is the number of cores that resource can feed.

That is the question for the M3: whether 4 threads already saturate DRAM, or the cluster L2.

## The kernels (what the loop does)

| kernel | loop body | bytes counted per byte of W |
|---|---|---|
| `read` | add every 64-bit word into 8 independent vector accumulators | 1 |
| `write` | store a vector constant | 1 |
| `write_nt` | the same with non-temporal stores (clang only), which bypass the cache | 1 |
| `copy` | `dst[i] = src[i]`, own loop | 2 |
| `memcpy` | the C library's `memcpy` | 2 |
| `rmw` | `x[i] ^= c` in place (like `sm_introduce`) | 2 |
| `scatter256` | 16-byte entries distributed by their top key byte into 256 write buffers of 32 entries, each flushed to its own output region (like the radix pass) | 2 |
| `kmerge` | 256 sequential streams read round-robin, one 16-byte entry at a time (like the A1 merge over many runs) | 1 |

* **Native vector width.** Loops use the machine's native vector width: 16 bytes (NEON on Apple, SSE2) or 32 bytes (AVX2, when built with `-march=native` on x86). The width is printed as `vector_bytes`. A vector wider than the hardware made GCC on AArch64 three times slower, which would measure the compiler, not the memory.
* **No hidden library calls.** The file is built with `-fno-builtin`, so the copy and write loops stay loops. `memcpy` is measured on purpose, as its own kernel.

## Timing

* **Threads.** For each thread count T there are exactly T threads; the main thread is thread 0. On Linux they are pinned to distinct physical cores before any SMT siblings. On macOS they cannot be pinned, but run at the highest QoS, which prefers P-cores.
* **Buffers.** Each thread allocates and first touches its own buffers before timing. That keeps the memory local to the thread's socket on multi-socket Linux machines, and keeps page faults out of the timings.
* **One measurement.** All threads wait at a spin barrier. The clock starts when the barrier is released and stops when the last thread finishes its passes. GB/s = (bytes counted) × passes × T / time.
* **Length.** The number of passes is set so that one measurement lasts about 20 ms (10 ms with `--quick`). Each point is measured 5 times (3 with `--quick`), after a warm-up pass. The output keeps the **best** and the **median**. Best is the hardware's capability; a median far below it means interference.

## Reading the output

* `curves: kernel: T: [[W, best, median], ...]`: the raw data; `bandwidth_plot.py` draws these.
* `plateaus: kernel: level: {T: GB/s}`: the median of the best values over the sizes W that lie inside one level. W counts as inside a level when it is at most half that level's share per thread and at least twice the previous level's share. With T threads on consecutive cores, a level of size S shared by k cores gives each thread S·⌈T/k⌉/T. DRAM means a total footprint T·W of at least 4 × all last-level cache, and at least 256 MiB. A level with no sizes inside its window is shown as `{}`.
* `levels_bytes`: the cache sizes used for the windows, from the OS. In a VM, or on Apple's SLC (which macOS does not report), they are missing or guesses, so trust the curves more than the plateaus there.
* `cores`: logical and physical counts; on Apple, P and E core counts. Points with T above the P-core count may include E-cores.

## Caveats

* **Bytes requested, not bytes moved.** A store to a line that is not in the cache usually reads the line first ("write-allocate"). So `write`, `copy` and `scatter256` at DRAM sizes move up to about twice the counted bytes. Comparing `write` with `write_nt` shows the effect where `write_nt` exists. Prefetchers may also fetch more than the loop asks for.
* **The timings include the loop's own overhead.** At L1 sizes the loop's own instructions can be the limit, so the L1 plateau is the core's load/store throughput, not a cache property.
* **Machine-wide effects.** Frequency changes (turbo, thermal limits) and other processes affect all numbers. A run that disagrees with itself by more than about 10% at the plateaus should be repeated.
* **Smoke tests only so far.** I ran it on a 4-core ARM VM and a 2-core x86 VM. Their numbers are not meaningful hardware results, and the M3 and M3 Pro numbers are yours to measure.
