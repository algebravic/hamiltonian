# Measuring transfer rates between cache levels — design

Status (2026-12-02): **implemented** in `src/C/cacheprobe.c` (`--bandwidth`), `tune_params.py --bandwidth` and `hamiltonian/claude/bandwidth_plot.py`. `bandwidth_probe_method.md` explains how to read the output. Changes from this proposal:
* For each T there are exactly T threads, with the main thread as thread 0, so no idle thread spins during a measurement.
* The vector width is native (16 B, or 32 B with AVX2), because GCC lowers a wider generic vector through the stack.
* The plateau windows use each shared level's capacity per thread, S·⌈T/k⌉/T.
* DRAM means a footprint of at least 4 × the total last-level cache and at least 256 MiB.
* `write_nt` exists only where the compiler has `__builtin_nontemporal_store` (clang).
* `tune_params.py` also links the geometry probe with `-lm`, which it now needs.
Context: on the same n = 58 run, the M3 iMac (4P + 4E) and the M3 Pro laptop differ more than their core counts explain. On the M3, 4 and 8 threads both took 39 s and 2 threads 53 s, which points to a shared resource saturating at about 4 threads. `cacheprobe` measures cache *geometry* and *latency*. It does not measure *bandwidth*, i.e. how many bytes per second each level can deliver, to one core and to many.

## 1. What to measure

**Bandwidth curves.** For each kernel K (§2), each thread count T, and each working-set size W per thread: the aggregate bytes per second.

* **Sizes W:** 4 KiB to min(RAM/(8T), 4 GiB), 4 points per octave. The knees fall at the level sizes, which cacheprobe already knows.
* **Thread counts T:**
  * Linux: 1, 2, 4, …, up to the number of physical cores, then the full logical count. Threads are pinned to distinct physical cores first, then to SMT siblings (`first_non_sibling_cpu` already finds the siblings).
  * macOS: the same powers of 2, plus exactly the P-core count (`hw.perflevel0.physicalcpu`) and the total. There is no pinning; QoS user-interactive prefers P-cores, as cacheprobe does now. The P and E counts are printed, because once T exceeds the P-core count some threads run on E-cores. That is part of what we want to see on the M3.
* **Private buffers.** Each thread has its own buffer of W bytes, so the total footprint is T·W. This separates per-core limits (L1, and the L2 share on x86) from shared limits (cluster L2 on Apple, SLC/L3, DRAM). The output reports both W and T·W.

**Plateaus.** One number per level, from the curves:

* the median GB/s over the sizes W ≤ ½·(level size), and above the previous level's size;
* for DRAM, sizes with T·W ≥ 8 × the last-level cache.

They are reported for T = 1, for T = the P-core count (macOS) or physical cores (Linux), and for the best T. The plateau is what "L2 → core at N threads" means in practice.

## 2. Kernels

Generic ones (as in STREAM), and two that mirror the DP's own access patterns.

| kernel | per element | reads : writes | mirrors in the DP |
|---|---|---|---|
| `read` | sum of 64-bit words, 8 independent vector accumulators | 1 : 0 | merge streams, input scan |
| `write` | store a vector constant (changes every pass) | 0 : 1 | buffer fill |
| `copy` | dst[i] = src[i] (own loop; `memcpy` also, separately) | 1 : 1 | `sm_flush_run` copy, A1 copy |
| `rmw` | x[i] ^= c, in place | 1 : 1 | `sm_introduce` (in-place key update) |
| `scatter` | 16-byte entries distributed by an 8-bit hash into 256 write buffers of B entries, flushed to 256 output regions | 1 : 2 | radix pass (`rbuf_pass`, `RSORT_BITS`) |
| `kmerge` | K sequential streams read round-robin, 16 bytes each, for K = 16, 64, 256, 1024 | 1 : 0 | A1 merge over K runs |

* **Byte accounting.** GB/s counts the bytes the program asks for (read + write), not the hidden traffic. A store into a line not in cache usually also reads it first ("write-allocate"). So `write` and `copy` at DRAM sizes understate the bus traffic, by up to a factor of 2 for `write`. This will be stated in the output. Where the platform has a non-allocating store, it is a separate kernel variant (`write_nt`), so the two can be compared: `movnt` on x86, `stnp` or `DC ZVA` on AArch64.
* **Preventing the compiler from cheating.** Kernels are written with GCC/Clang vector extensions (`__attribute__((vector_size(32)))`), so the same source vectorizes on x86 and AArch64. The reduction goes into a global `volatile` sink. The file is compiled with `-fno-builtin`, so the copy and write loops are not turned into library calls. `memcpy` is measured on purpose as its own kernel.

## 3. Timing

* **Start.** Threads start together at a spin barrier (macOS has no `pthread_barrier`). The clock runs from the barrier to the last thread finishing.
* **Length.** Passes are chosen so that one measurement takes ≥ 20 ms. Each point is measured 5 times; the best and the median are both reported. A gap between them flags interference or frequency changes.
* **Warm-up.** Buffers are touched (`big_alloc` already does this) and run through once before timing, so first-touch page faults and macOS memory compression are not measured.
* **Run time.** About 1–2 minutes for the full probe; `--quick` uses 2 points per octave and T ∈ {1, all}.

## 4. Output and integration

* **A new mode** of `src/C/cacheprobe.c`: `cacheprobe --bandwidth`, reusing `big_alloc`, `now_ns`, `pin_to` and `os_geometry`. Without the flag, cacheprobe and `tune_params.py` behave exactly as now. Bandwidth is a diagnostic for now, not a tuning input.
* **YAML** under `cacheprobe: bandwidth:`:
  * `cores:` (P/E or physical/logical);
  * `curves:` (kernel → T → list of [W, GB/s best, GB/s median]);
  * `plateaus:` (kernel → level → {T: GB/s});
  * `notes:` (write-allocate, E-cores).
* **A plotting script**, `hamiltonian/claude/bandwidth_plot.py`. For each kernel it draws GB/s against W, one line per T. The vertical lines at the level sizes come from the same YAML. Two machines' YAML files can be overlaid, e.g. the M3 and the M3 Pro.
* **`tune_params.py --bandwidth`** runs the mode and stores the YAML next to `machine.yaml` as `bandwidth_<host>.yaml`. It does not merge it into `machine.yaml`.

## 5. What this should settle about the M3 vs the M3 Pro

* **The thread count where DRAM bandwidth saturates** (`read`, `kmerge`, `scatter` at DRAM sizes). If the M3 saturates at T ≈ 4, that explains why 4 and 8 threads gave the same time.
* **Whether the cluster L2 or the SLC is the limit, rather than DRAM.** Those are the plateaus at intermediate W.
* **The cost of E-cores:** the step in the curves when T passes the P-core count.
* **The scatter rate** at 256 streams against plain `write`. This tells whether the radix pass is bandwidth-bound or limited by the number of streams, which the hardware's write buffers and prefetchers can track only so far.

With the plateaus in hand, the per-step profile of a DP run (bytes read and written per phase, from the `[inst]` lines) can be turned into a bandwidth-bound lower time for each phase. Comparing that with the measured phase times shows which phases are bandwidth-bound on which machine.

## 6. Checks

* **Plateau order:** L1 ≥ L2 ≥ SLC/L3 ≥ DRAM for `read` at T = 1 on every machine. Any violation is printed as a warning, not hidden.
* **Agreement with `memcpy`:** the own `copy` loop is within a factor of 1.5 of `memcpy` at all sizes. Otherwise the kernel is not doing what it should.
* **Against a known value:** on the Linux server, DRAM `read` at all cores should be near what the platform's STREAM-type tools report there. Run one if one is installed. I don't want to assert published figures for the Apple machines without measuring them.
* **Repeatability:** two runs on the same machine agree to within 10% at the plateaus. Otherwise the probe says so.
