# Speaker notes: "Record Merging at Scale" (Talk II of II, about 48 minutes plus questions)

Source: `engineering_hamiltonian.tex`; the same notes, slide by slide, are in `engineering_hamiltonian_notes.pdf` (`make notes`).

Arc: one record-merging problem, five iterations; each fix exposes the next bottleneck. The storage hierarchy and the operating system, not the asymptotics, decide the design.

| Part | Slides | Minutes | Point to land |
|---|---|---|---|
| Opening | 1–2 | 2 | The audience does not need Hamiltonian paths: the DP is a black box that emits (key, count) pairs. |
| I. The problem | 3–5 | 5 | A stream of (key, value) pairs must be summed by key, at a scale where the table fits neither in cache nor in RAM. Where it arose (one DP step = scan, transform, sum equal keys); then generalise: group-by, graph analytics, data-flow analysis. Why it is hard: a random insert beyond L3 costs one DRAM access (≈ 100 ns); a 20 GB peak swaps on an 18 GB laptop. |
| II. Linear probing | 6–8 | 5 | The textbook hash table fails on memory, not on speed: pre-allocation from the input estimate wastes space (6% used at n = 59, step 39), and resizing needs three tables at once. The write-combining buffer gives 1.78×, but only postpones the problem. |
| III. Extendible hashing | 9–11 | 6 | Extendible hashing grows with its contents, so memory tracks the output. L1-sized buckets, slab pool, directory: the 1979 disk-page design applied to DRAM vs cache. The naive split scans the whole directory (a 10× regression); the range fix. Then the write buffer stops helping, which motivates Part IV. |
| IV. Locality | 12–14 | 5 | Locality has to be enforced by reordering the writes; caches and prefetchers will not supply it. Radix-sort insertion buffer: each bucket is loaded from DRAM once per flush. Thresholds come from the cache sizes at build time; a new machine recompiles automatically. |
| V. The OS memory manager | 15–17 | 4 | The OS is part of the algorithm. free() did not return memory: 73–88 GB of swap at n = 61; madvise is only advisory on macOS. The fix: allocations above the mmap threshold, so free() unmaps. |
| VI. Going parallel | 18–25 | 13 | Reduce by sorting, not by hashing: sorted runs are sequential, bounded, and split cleanly across threads. Why the obvious parallelisations failed (1 min). Generate → sort → merge (3 min, the key slide): contributions are independent, only the summation couples them. Workers, runs, RAM/SSD (2 min); parallel merge by hash range (2 min). Load balancing without a cost model (2 min): tables in hash order make static slices random samples; max/mean 1.03–1.19 at n = 75. Correctness hazards (2 min). Pruning (1 min): Du's idea from Talk I, 4.2× at n = 61. |
| VII. Results and lessons | 26–32 | 8 | The iterations compound, and the lessons apply beyond this DP. The n = 58 progression and the n = 61 profile (65% of the time in four steps). Results to n = 77: the times for n = 61–76 come from one run of the current code on 14 Dec 2026 (bit-parallel key operations, 1.4–1.6× faster than the build before); n = 77 is from the earlier build. The counts are the point. Lessons: pick three or four, and end with "an answer at a new boundary is a conjecture". |

Audience notes:
- If short of time, compress Parts II–V (the serial history) and keep Part VI, which is the current design.
- Tell the raw-key splitter bug on slide 23 and the MADV_FREE story on slide 24 (it returned zeros and a wrong count, silently); they are the memorable parts of Part VI. Mention that the first n = 75 answer was wrong and how it was found.

Build with `make` in this directory; `make tempclean` removes the intermediate files.
