# Speaker notes: "Counting Hamiltonian Paths" (Talk I of II, about 48 minutes plus questions)

Source: `counting_hamiltonian.tex`; the same notes, slide by slide, are in `counting_hamiltonian_notes.pdf` (`make notes`).

Arc: a hard counting problem → frontier DP → the cost is governed by pathwidth → exact optimal orderings → new values to n = 77.

| Part | Slides | Minutes | Point to land |
|---|---|---|---|
| Opening | 1–2 | 2 | Name the six parts; 30 seconds on the outline. |
| I. The problem | 3–4 | 4 | G_n is concrete and sparse, and counting its Hamiltonian paths is #P-complete; brute force (61! ≈ 10⁸³) is hopeless. Connected for n ≥ 15, small degree, no Hamiltonian path for n = 18–20. The last row of the table (n = 77, about 9.9·10¹⁹) is the goal of the talk. |
| II. Classical DP | 5–9 | 12 | The DP needs only the connectivity of the current frontier, so the processing order decides the cost. Held–Karp (1 min): 2ⁿn subsets, infeasible at n = 61. Table structure (4 min, the key slide): a state pairs up path ends on the frontier; introduce, add edges, eliminate. Ordering (2 min). Pruning after Du (3–4 min): dead if (C) the rest is disconnected or (D) more than two path ends are forced; proved safe; at n = 61, 4.4× fewer states and 4.2× faster. |
| III. State counts and pathwidth | 10–13 | 9 | The exponent is the pathwidth, not n. At most S(w) states (S_D(w) with pruning); each unit of width costs about 5–5.5×. The Bell-number bound is false at these widths: say so. Vertex separation = pathwidth. FPT: f(pw)·poly(n); treewidth is smaller for G_n, but the tree DP's join step does not pay off here. Transition: everything depends on the best orderings. |
| IV. Computing the best ordering | 14–17 | 10 | Exact pathwidth in seconds, and exact optimisation over a huge family of optimal orderings. MaxSAT and annealing (slides 15–16, 3 min): the first pipeline; slow (2179 s for the n = 75 ordering), annealing finds only local optima. Kobayashi DAG (slide 17, 5–6 min, the key slide): one bottleneck search gives pw; the optimal layer is a DAG with ≥ 10²⁶ orderings; a Pareto-label DP minimises a secondary cost exactly (n = 75: 0.8 s for pw, 22 s for the optimum). |
| V. Practical computation | 18–20 | 5 | With the ordering fixed, the bottleneck is merging hundreds of millions of (state, count) records per step: that is Talk II. Give the n = 61 scale and the one-line fix, no data structures. Competing approaches: ZDDs, plain Held–Karp and inclusion–exclusion lose to the frontier DP when pw ≪ n. |
| VI. New results | 21–24 | 6 | Exact values of \|Ham(G_n)\| for all n ≤ 77. Pathwidth rises at n = 61, 75 and 77 (n = 77 needed a 17-slot state key). Be candid about n = 75: the first value was wrong (key-slot overlap at the first width-15 frontier) and is withdrawn; the new value, and n = 76 and 77, are each confirmed by two different optimal orderings. The same runs count Hamiltonian cycles (OEIS A071984) at no extra cost: OEIS had them to n = 67, we add 68–75. Use the cascade slide as the conclusion. |

Audience notes:
- If short of time, shorten Part V (it is Talk II's subject) and the MaxSAT/annealing slides in Part IV.
- On slide 17 say the caveats aloud: the DAG is a strict subfamily of all optimal orderings (it costs 0.3–1.7% at small n); the choice among optimal orderings still changes state counts 1.4–3×, and which secondary cost to minimise is not settled. Details are in the separate pathwidth paper.
- On slide 11, the "3 values per frontier vertex" count (degree 0, interior, path end) is what replaces the Bell numbers; it is worth one sentence.
- End by pointing to Talk II and the papers.

Build with `make` in this directory; `make tempclean` removes the intermediate files.
