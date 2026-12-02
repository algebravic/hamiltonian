# How many DP states can a frontier of width w hold?

Summary: the paper's bound "at most Bell(w) states" is **false** for our encoding. The exact number of possible keys is S(w) below. It exceeds Bell(w) for every w ≤ 18, by 4.4× at w = 14, and the DP actually stores more than Bell(w) states. With pruning, the bound drops to S_D(w), which is Pettersson's count T_w extended by at most two dangling chain ends.

## 1. The encoding

A key at step t (current code, key16) has one 4-bit slot per frontier vertex, in a fixed slot order shared by all states at that step. Each slot holds one of:

- 0: degree 0 so far (a trivial path);
- −1: degree 2 (interior);
- a label L ≥ 1: the vertex is an end of a path segment. The label occurs **twice** if the other end is also on the frontier, and **once** if the other end has left (a *dangling* end).

Labels are canonical: they are renumbered by first appearance (`canon()`, called after every edge and every elimination). There are no other bits. The closed-chain flag of the legacy15 key was removed on 2026-11-26: such states are discarded at once.

## 2. Exact count of possible keys

A key is therefore determined by:
- a set of 2j slots matched into j pairs (paired ends);
- for each of the other w − 2j slots, one of {0, −1, dangling end}.

Canonical labelling makes this correspondence one-to-one. Hence

  S(w) = Σ_j C(w,2j) (2j−1)!! 3^{w−2j},   EGF e^{3x + x²/2}.

**With pruning.** Test (D) bounds the number of forced path ends by 2, and every dangling end is one, so a surviving state has at most two dangling ends:

  S_D(w) = Σ_j C(w,2j)(2j−1)!! Σ_{d≤2} C(w−2j,d) 2^{w−2j−d} = T_w + w T_{w−1} + C(w,2) T_{w−2}.

**Pettersson.** His border structures (partitions of a subset of the border into parts of size one or two) are our keys with no dangling end. His count is

  T_w = Σ_j C(w,2j)(2j−1)!! 2^{w−2j},   with T_w = 2T_{w−1} + (w−1)T_{w−2} and EGF e^{2x + x²/2}.

A Hamiltonian cycle has no ends, so T_w is exactly his state space. For paths, up to two dangling ends are added.

| w | Bell(w) | T_w (cycles) | S_D(w) (paths, pruned) | S(w) (paths, unpruned) | S/Bell |
|---|---|---|---|---|---|
| 9 | 21,147 | 29,186 | 160,523 | 227,124 | 10.7 |
| 10 | 115,975 | 123,109 | 738,654 | 1,112,184 | 9.6 |
| 11 | 678,570 | 538,078 | 3,497,507 | 5,607,792 | 8.3 |
| 12 | 4,213,597 | 2,430,355 | 17,012,485 | 29,057,400 | 6.9 |
| 13 | 27,644,437 | 11,317,646 | 84,882,345 | 154,465,704 | 5.6 |
| 14 | 190,899,322 | 54,229,907 | 433,839,256 | 841,143,312 | 4.4 |
| 15 | 1,382,958,545 | 266,906,858 | 2,268,708,293 | 4,685,949,792 | 3.4 |
| 16 | 10,480,142,147 | 1,347,262,321 | 12,125,360,889 | 26,674,999,056 | 2.5 |

- **Crossovers.** S(w) < Bell(w) only from w = 19, and S_D(w) < Bell(w) from w = 17.
- **Asymptotics.** For the EGF e^{ax + x²/2} the coefficient count is ~ (w/e)^{w/2} e^{a√w − a²/4}/√2. I checked this numerically: the ratio to the formula is 1.15 at w = 160 for a = 3 and tends to 1 slowly.
  - So log S(w) ~ (w/2) log w, against log Bell(w) ~ w log w. Asymptotically the true state space is far smaller than Bell. At the widths we use, it is larger.
- **Growth per unit of width.** At w = 14 → 15 the ratio is 5.6 for S, 5.2 for S_D and 4.9 for T, against 7.2 for Bell. The ratio grows like √w, not like w / ln w.

## 3. Checks against the logs

All checks below are on the logged states_out at frontier size fs.

**Current code.**
- No log exceeds S(fs).
- Pruned runs never exceed S_D(fs).
- The pruned peaks fill about half of S_D:
  - n = 66: 2.37·10⁸ at fs = 14, which is 0.55·S_D(14) and 0.28·S(14);
  - n = 75: 1.23·10⁹ at fs = 15, which is 0.54·S_D(15).
- The stored counts **exceed Bell**:
  - n = 66 pruned peak: 2.37·10⁸ > Bell(14) = 1.91·10⁸;
  - n = 55, unpruned, ordering from count_55_sm_new.txt: 2.04·10⁵ states at fs = 9 against Bell(9) = 21,147.

  So the Bell bound is not just unproved; it is contradicted.
- Late in a run the table can come close to saturating: n = 55 unpruned reaches 0.94·S(8) at step 52.

**Legacy15 logs (before 2026-11-26).**
- Several unpruned runs exceed S(fs), by up to 1.93×. Re-running the identical ordering (count_55_sm_new.txt) with current code gives counts within S. The difference is the old closed-chain flag bit, which kept dead states with a closed chain: the old bound is 2·S(fs).
- The n = 74 unpruned legacy run peaks at 0.97 of 2·S.
- The withdrawn n = 75 legacy run first exceeds 2·S(fs) at step 42 (1.90·10⁹ > 1.68·10⁹ at fs = 14), and later reaches 3.1×. This is the key-slot overlap bug.

**Suggested safeguard (not implemented).** After every step, assert that the table size is at most S(fs) (S_D(fs) with pruning). It costs nothing, and it would have stopped the bad n = 75 run at step 42 instead of producing a wrong count.

## 4. What has to change

*Done 2026-11-28:* the paper (§2.2, Observation 1, §9, §9.6), app_algorithms.tex and talk1 (Part III, the frontier slide, FPT, Competing Approaches, the cascade and the speaker notes) now use S(w) and S_D(w).


The paper uses Bell(w) as a state bound in several places:
- §2.2;
- Observation 1 in §3;
- the Bell(13)/Bell(14) ratio in §9;
- the treewidth comparison in §9.6, with Bell(tw)² against Bell(pw);
- app_algorithms.tex in the bounds paper.

talk1 uses it in more places:
- the whole "Bell Numbers: Why They Determine Complexity" slide;
- the frontier-width slide;
- the FPT slide;
- Competing Approaches;
- the Key Insight Cascade;
- the speaker notes ("6–7× per unit of width").

**Proposed replacement statement.** The keys at a step with frontier width w are in bijection with matchings of a subset of the frontier, each other vertex being degree 0, interior or a dangling end. So there are at most S(w) of them, and at most S_D(w) after pruning. These counts are proved; the reachable fraction (about half of S_D at the peaks) is empirical.

The qualitative message of the talk survives: the cost is superexponential in the width, so the width is the parameter. Only the function changes, from Bell to S, and so does the per-unit factor: about 5–5.6×, not 6–7×.

The treewidth comparison should be redone with the right counts. A tree-decomposition join combines two states over the same bag, so its cost is governed by pairs of compatible keys, not by Bell(tw)². I have not redone it.

## 5. Extending the border by several vertices at once (Pettersson refs [5], [15])

Pettersson (§2.1) says one can extend several vertices at a time, as in Haanpää–Östergård (Math. Comp. 2014) and Karavaev (2010). This can reduce the maximum border size, but the running time of an extension step depends strongly on the number of vertices added. He does not use it himself. I have not read [5] or [15]; the following is based on his description and our own data.

**What we already do.** Within one step we introduce the vertex, apply its back-edges and apply all eliminations before storing. The in-step width fs + 1 is never stored. That is the one-vertex version.

**What a block version would buy.** Store tables only at chosen cut steps, and compute each block's transition directly. The stored width is then the maximum width at the cuts. It is below pw only if the cuts avoid every step at width pw, so each block must span a whole run of consecutive pw-width steps.

**Our profiles.**
- n = 63 and n = 66: the frontier stays at width 14 for 27 consecutive steps (steps 20–46). A block must span the whole plateau.
- n = 75: the width alternates between 15 and 14 in the middle of the run. But there is a 13-step run at width 15 (steps 22–34), and the other runs at 15 are 3–5 steps long.

**Cost.** Computing a block transition state by state is scheme A of hybrid_memory_design.md with batches of size one. We measured that scheme: the duplication grows with window length, about 3× work for 2× memory over 8-step windows, and more for longer ones. A transfer-matrix style block (enumerating the block's local configurations once and applying them to all states) changes the constant but not the fact that the block's internal width exceeds the stored width.

**Conclusion.** Under kpw orderings for G_n, multi-vertex extension would not lower the stored width without blocks of 13–27 steps. At those lengths the measured duplication makes it a bad trade.

**Where it could help.** An ordering chosen for it: among the pw-optimal orderings, prefer ones whose width-pw steps come in short runs separated by width-(pw−1) cuts. The kpw DAG could optimise that as a secondary cost, since "length of the current run at width pw" is step-local with a counter. I have not tried this. Whether such orderings exist for G_63 is an open question.
