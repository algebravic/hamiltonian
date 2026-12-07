# A state-count model for choosing orderings (design note, 2026-11-30)

## 1. The problem

Among the pathwidth-optimal orderings in the kpw DAG, the Pareto-label optimiser minimises a step-local cost exactly. The default cost, `--cost work`, comes from `work_model.json`, and it is not choosing well:

- **Across n = 63–68** on the M3 Pro (all pw = 14), the model value rises steadily, from 155 to 181. The realised totals do not: 4.65·10⁹ states at n = 64, against 2.94·10⁹ at n = 65 and 3.20·10⁹ at n = 68. On its own this is not proof, because G_n changes with n.
- **Within one n**, the evidence is direct:
  - at n = 75, the V7 optimum needed 24% fewer states than the work optimum;
  - for 50 ≤ n ≤ 56, totals across optimal orderings varied 1.4–3.0×;
  - in the ordering study now running on the M3 Pro (n ≤ 59 so far), the V2 optimum and V2 ranks 2 and 3 beat the other candidates by a large margin, by Victor's reading of the results.

## 2. Why the current model fails

`work_model.json` is a least-squares fit of the per-step growth log(states_out/states_in) on 11 step-local features. The optimiser minimises predicted W = Σ_t ŝ_t·2^{n_back}. Several things are wrong with it:

1. **Its training data are unrepresentative.** It was fitted on 407 steps from 9 runs, all at n = 60. Those runs used legacy code: unpruned, with the closed-chain flag. Pruning changes the growth per step by factors of 2–4, and it does so differently for different kinds of step.
2. **It was never validated across n.** The stored `r2_leave_one_n_out` equals the in-sample r² because there is only one n.
3. **It fits a per-step quantity, not what we want to rank.** A per-step RMSE of 0.41 in log units compounds over about 40 steps. What we need is the right *ranking* of whole orderings at the same n, and the fit never looks at that.
4. **`step/(n−1)` is a position feature, not a structural one.** It lets the fit absorb differences between runs that have nothing to do with the step, and it extrapolates badly.
5. **The objective is out of date.** It weights by 2^{n_back}, but the DP now enumerates only 1 + n_back + C(n_back, 2) masks per state. It also has no term for the peak table, which costs time on an 18 GB machine (time per state rose from 183 to 240 ns as the peak grew from 1.8·10⁸ to 2.8·10⁸, n = 63–68).

V2 = Σ 2^{n_back}(f/pw)² + 0.001 Σ f has no fitted parameters at all. That it wins suggests the fitted model is doing worse than having no model.

## 3. Plan

### Step A: data
- Use only current-code, pruned logs, since that is the DP we run:
  - `data/m3pro/new_6*_prune_new.txt`;
  - `data/linux_data/*_pruned*.txt`;
  - the n = 66 laptop run;
  - and above all the ordering-study runs, which give many orderings at the same n.
- Use the per-step tables: vertex, fs, n_back, states_in, states_out (after pruning).
- Keep steps with states_in ≥ 1000, as now.
- Keep track of which run and which n every step comes from, for cross-validation.

### Step B: the model
- **Target:** y_t = log(states_out / states_in), the same quantity as now.
- **Features:** only those the DAG optimiser can compute at a step, i.e. from the step context (S, x). Start with the current set minus `step/(n−1)`: const, n_back, n_elim, fw, fw_before, e_bag, log_bell_components, n_back·fw, n_elim·fw_before, n_back². A new feature means a change to the kobayashi-pw DSL spec, so new features wait until the current set has been shown to be inadequate.
- **Fit:** weighted least squares, weighting each step by states_in, so that steps on the plateau count more than early, cheap steps. Ridge penalty chosen by cross-validation.
- **Validation** must be honest:
  - leave-one-n-out on the per-step fit;
  - **within-n ranking** on the ordering-study candidates: for each n, Spearman ρ between predicted and realised total states;
  - **regret:** realised total of the model's choice ÷ best realised total among the candidates, with every fold refitted without that n.

### Step C: the objective
The optimiser's interface is cost += a + p·e and p ← max(p·e·k, 1), with p the carried state proxy. Two versions:
- **States:** e = 1, k = exp(ŷ). The cost is Σ ŝ_t, the total number of states.
- **Work:** e = m(n_back) = 1 + n_back + C(n_back, 2), k = exp(ŷ)/m. The cost is Σ ŝ_t·m_t, the number of generated candidates.

Both fit the interface, so both are exact over the DAG. Wall time follows total states roughly linearly on every machine (183–240 ns per state on the M3 Pro), so the states objective is the primary one.

**A peak term** is not step-local in this interface, because max is not additive. If the study shows that the peak matters separately from the total, one option is to carry p^q and add a Σ ŝ_t^q term with q > 1. That needs an extension of the optimiser, so it is deferred.

### Step D: the decision rule
On the ordering-study data, compare the regret of:
- the new states model and the new work model;
- V2, V7 and the old work model.

The candidate costs must be evaluated out of sample: for the fitted models, refit without that n.
- If a fitted model beats V2 on median and worst-case regret, it becomes the default.
- Otherwise V2 becomes the default, `--cost work` stays available, and we look for better features only if the remaining regret against the best candidate is large.

### Step E: check against the ordering study (item (1))
The candidate sets are fixed in `cands_<n>.json`. Two checks:
1. **Ranking:** rank the existing candidates by each model's predicted cost and compute ρ and regret against the measured totals. This costs nothing to run.
2. **New optimum:** the new model's own optimum over the DAG is usually not among the candidates. Run it at each n in the study (58–64). It must beat, or match, the best candidate. On the M3 Pro that is about 15 minutes per n at the top of the range.

## 4. What is proved and what is empirical

- **Proved:** the optimiser's result is exact for the model it is given, over the relevant-set DAG (a strict subfamily of the optimal orderings).
- **Empirical:**
  - everything about how well a model predicts;
  - regret is measured only against the candidates we ran, not against the true best ordering.

## 5. Deliverables
- `work_model.py`:
  - `fit` takes a list of logs or study directories, with the weighting, ridge and grouped cross-validation;
  - writes `state_model.json`, recording the training runs, the CV ρ and regret;
  - keeps `work_model.json` as is for comparison.
- `ham_kpw.cost_model` gains `--cost states`, from the new fit with e = 1.
- `ordering_study.py analyze` reports ρ and out-of-sample regret per cost.
- A results section appended to this note.

## 6. Results (2026-11-30): the ordering study at n = 58–61, M3 Pro

**Data.** The ordering study tar has 23 candidates at each of n = 58–61 (all done) and 3 at n = 62. There are 16 samples from the DAG, plus the optima of V2, V7 and the four fitted work models. V2 ranks 2 and 3 give exactly the same tables as the V2 optimum, so they are effectively duplicates. The analysis scripts are `~/osa_*.py` in the VM scratch area. They are not in the repository yet.

**Realised totals, as a multiple of the best candidate at that n:**

| n (pw) | V2 opt | best fitted-model opt | V7 opt | samples |
|---|---|---|---|---|
| 58 (12) | **1.00** | 1.21 (linux, sri); work 1.67 | 2.06 | 1.41–2.35 |
| 59 (13) | **1.00** | 1.21 (linux); work 4.39 | 3.99 | 2.29–4.74 |
| 60 (13) | 1.14 | 1.26 (sri); work 1.79 | 1.46 | **1.00** (sample8) – 2.13 |
| 61 (14) | **1.00** | 2.59 (work); linux 3.17, sri 3.47 | 1.14 | 2.07–3.00 |

DP time follows the totals. At n = 61, V2 took 110 s and the work optimum 276 s.

**Ranking test, leave-one-n-out.**
- The new state-count fits were trained on every other n, using the study runs plus the 12 single-ordering logs (M3 Pro n = 63–68, Linux n = 61–75).
  - Feature set A is the current features minus `step/(n−1)`.
  - Feature set B is A plus the true number of back edges (see below).
- Each cost ranks the candidates at the held-out n. The table reports Spearman ρ with the realised totals, and the regret of the candidate it would choose:

| cost | n=58 | n=59 | n=60 | n=61 |
|---|---|---|---|---|
| V2 | ρ 0.71, ×1.00 | ρ 0.61, ×1.00 | ρ 0.41, ×1.14 | ρ 0.30, ×1.00 |
| new fit A | 0.24, ×1.44 | 0.32, ×3.33 | 0.07, ×1.71 | 0.63, ×1.00 |
| new fit B | 0.46, ×1.44 | 0.33, ×3.33 | −0.08, ×1.56 | 0.66, ×1.00 |
| old work models | 0.45–0.54, ×1.21–1.67 | 0.48–0.55, ×1.21–4.39 | 0.27–0.48, ×1.26–1.79 | −0.06–0.24, ×2.59–3.47 |
| V7 | −0.13, ×2.06 | −0.20, ×3.99 | 0.17, ×1.46 | 0.22, ×1.14 |

(The repository's `work_model.json` differs from the one that generated the candidates, which was md5 8b74…. The "old work models" row uses the repository copy.)

**Conclusions.**
1. **The per-step log-linear growth model does not rank orderings well,** even when refitted on current pruned data without the position feature. Its regret at a held-out n reaches 3.3×. The per-step errors compound over about 40 steps and swamp the real differences between orderings. By the decision rule in §3 D, V2 becomes the default.
2. **V2 has no fitted parameters, and it is the best or near-best candidate at every n:** 1.00, 1.00, 1.14 and 1.00 of the best. At n = 61 its optimum has 2.6× fewer states than the work optimum.
3. **The candidate pool is biased.** The V2 optimum is in the pool, so any V2-like cost will pick it. Variants of V2 all had the same geometric-mean regret, 1.03, over the four n:
   - the base, 2^{n_back} against 1 + n_back + C(n_back, 2) masks;
   - surviving against true n_back;
   - the frontier exponent a, from 1 to 16.

   Raising a improves ρ (up to 0.8 at n = 58). Choosing among the variants needs their own DAG optima to be run.
4. **The two n_back's differ.** `StepFeatures.n_back` counts only the back-neighbours that stay on the frontier after the step. The DP branches on all back edges, which number n_back + n_elim when v is not isolated. V2 uses the surviving count, and the old work model's e = 2^{n_back} used it too.
5. **There is still room.** At n = 60 one random sample (sample8) beats V2 by 14%. So V2 is not optimal, but no cost we have identifies the better ordering.
6. **Three n = 61 samples are anomalous:** 9, 11 and 15 took 965–1385 s for about 1.4·10⁹ states, against about 300 s for the others. That is presumably memory pressure or other load. Use states, not time, when comparing orderings.

**Next.**
- (a) Make `--kpw-cost v2` the default. This is a one-line change.
- (b) Rerun one production n, n = 64 on the M3 Pro, with V2. Under the work model it took 867 s.
- (c) Run the DAG optima of two or three V2 variants (true n_back with masks, frontier exponent a = 8) at n = 58–61, to choose within the family.
- (d) The cross-n non-monotonicity at n = 63–68 should be re-examined after (b).

## 7. Stepping back: the cost is the number of edges of the state graph (2026-12-01)

**The quantity to minimise.** The frontier DP is a walk through a layered graph. Its nodes at step t are the live boundary data at step t (Section 3 of the paper). There is an edge β → β·B for each input state β and each set B of back edges whose result is accepted (valid and not pruned). This graph is the frontier analogue of the Held–Karp graph on (S, v).

Every unit of work in a step is attached to this graph:
- generating a contribution;
- writing it to a buffer;
- sorting it;
- merging it.

The quantity `raw_M` in the instrumented logs is exactly the number of edges, E_t. The states, |L_t|, are only the edges that remain after duplicates are merged.

**Check on the study, n = 58–64, M3 Pro.**
- The generation phase costs 72–88 ns per edge on every ordering and every n, once the anomalous runs are excluded.
- There are 1.8–2.4 edges per state, and the ratio grows with n. So edges are a better predictor of time than states.
- log(time) against log(edges) gives r = 0.99 at n = 58–61.

**The anomalous runs are machine noise, not the orderings.** Some runs at n = 61–64 take 3× longer per edge in generation (195–333 ns). v2-rank2 and v2-rank3 produce identical tables, yet at n = 63 they took 567 s and 1539 s. So time is unreliable on this laptop, and edges are the measurement to compare orderings by.

**A bound, proved and with no parameters.** Write S_t for the prefix and F_t for the frontier. For a frontier vertex u, let d_S(u) be its number of neighbours in S_t. A valid datum gives u a degree of at most min(2, d_S(u)). It pairs ends only within one component of G[S_t]. After pruning it has at most two dangling ends.

Let B(S_t) be the number of data satisfying these constraints. It is computed by a product over components of small polynomials in the number of ends. Then

  E_t ≤ |L_{t−1}| · m(n_back,t) ≤ B(S_{t−1}) · m(n_back,t),   m(k) = 1 + k + C(k,2),

so U(σ) = Σ_t B(S_{t−1})·m(n_back,t) is an upper bound on the total number of edges. It is step-additive: it has no compounding term, so its exact optimum over the DAG is a shortest path, with one label per node.

**Ranking test (no new runs).** Spearman ρ between each cost and the realised edges over the 23–24 candidates at each n:

| n | 58 | 59 | 60 | 61 | 62 | 63 | 64 |
|---|---|---|---|---|---|---|---|
| U (bound on edges) | 0.82 | 0.87 | 0.60 | 0.66 | 0.75 | 0.73 | 0.77 |
| V2 (surviving n_back, as optimised) | 0.66 | 0.61 | 0.48 | 0.37 | 0.47 | 0.24 | 0.49 |
| V2 (true n_back, as in the paper) | 0.56 | 0.59 | 0.26 | 0.33 | 0.40 | 0.29 | 0.53 |

U ranks the orderings better than V2 at every n, with no fitted parameters. Two caveats:
- Its choice *within the candidate pool* is the same as V2's, with regret 1.00–1.16. The pool contains no U-optimal ordering.
- The bound is loose. The realised tables fill a median of 30% of B(S_t) (10th–90th percentile 10–56%), but the ranking is what matters.

Taking components into account changed nothing here.

**The ordering-study candidates by realised edges, n = 62–64.** opt-v2 has the fewest edges at all three n. At n = 63 and 64, V2 ranks 1–3 come out 11–16% worse. Their V2 cost is essentially tied with the optimum's, which shows how coarse V2 is.

**Proposal.**
1. **Optimise U exactly over the DAG.** B(S_{t−1}) needs the prefix S_{t−1} (for d_S and the components), and `StepFeatures` has only the frontier mask. So kobayashi-pw needs a small extension: add the prefix mask T to `StepFeatures` (the C DSL engine has T already). Then add `--kpw-cost edges`.
2. **Run the U-optimum at n = 58–64** and compare its realised edges with opt-v2's (and with sample8 at n = 60).
3. **Tighten B if it helps,** for example with pruning test (D), which applies to future degrees. That should improve the ranking further, and each tightening stays a proved bound.
4. **For the paper:** state W ≈ c·E with E the edges of the state graph, U as a proved bound, and the study results.

## 8. Step 1 implemented (2026-12-01): `--kpw-cost edges`

**kobayashi-pw**
- `orders.py`:
  - `StepFeatures.prefix` holds the mask of the τ prefix T before v is placed. It is a new field with a default, and `tau_block_features` sets it.
  - `edge_state_bound(c1, c2)` computes the bound, and `EDGE_BOUND` tabulates it for c1, c2 ≤ 32.
  - `masks(nb)` counts the back-edge subsets that can be valid.
  - `make_model_edges(g)` gives the additive step cost a = B(c1, c2)·m(nb), with c1, c2 counted on F(T) and nb = |N(v) ∩ T|.
- `dsl/hampath.py`: `add_edges` is the same cost in the DSL IR, compiled to C. It is included in `hampath_costs()`.
- `tests/test_edges_cost.py` (41 tests) checks four things:
  - B against direct enumeration of the boundary data, for c1, c2 ≤ 4;
  - `masks`;
  - that the DSL and Python optimisers give the same optimum value (n = 16–30, eager and C modes; random graphs);
  - `StepFeatures.prefix`.
- The existing DSL secondary tests that were run still pass. The n = 30 case of `test_equals_orders_optimize` was not run: it is too slow in the VM.

**hamiltonian**
- `ham_kpw.py`:
  - `COSTS` includes `edges`;
  - `cost_model(..., g=)` builds the edge model, which needs the graph;
  - with engine `kopt` the edge cost is optimised in Python, since kopt has no such cost and only one label per node is needed;
  - with engine `dsl` it is optimised in generated C.
- `ham_count.py`: the `--kpw-cost` help mentions `edges`. The default is still `work`.
- `tests/test_edges_bound.py`: at n = 20, 25, 30 and 34, for the V2 and edge optima, every step's real number of state-graph edges (the reference DP, with pruning) is at most the step's bound. The DSL and Python optimisers also agree. `tests/test_kpw.py` was adapted (the model needs g; kopt has no edge cost), and all 66 tests pass, with 10 skipped.

**First result, n = 58 (VM).** The optimum of the edge bound took 1.5 s to compute (DSL, exact, one label). The DP gives the right count.

| ordering | edges (Σ `dedup_stages: raw=`) | states |
|---|---|---|
| edges optimum | 99 M | 47.05 M |
| opt-v2 (study) | 84 M | 47.14 M |

At n = 58 the edges optimum has **18% more** edges than opt-v2, and essentially the same number of states. *Correction (2026-12-01):* this paragraph first said "10% fewer edges", because it compared `raw_out=` with the study's edge count. In the A1 merge path, `raw_out=` is the count after the workers' in-run deduplication, not the number of generated contributions. The edge count is `dedup_stages: raw=`, which is what the study's `raw_M` holds.

**Note.** hamiltonian pins kobayashi-pw to a git revision. The new cost becomes available to `uv run` only after kobayashi-pw is committed and pushed and the pin is updated (`uv lock --upgrade-package kobayashi-pw`).

**n = 63 on the M3 Pro (`new_63_prune_edges.txt`, 2026-12-01).** The optimisation took 1.8 s; the DSL result is exact, with one label.

| ordering | edges | states | peak table | DP time |
|---|---|---|---|---|
| edges optimum | 4.04·10⁹ | 1.57·10⁹ | 2.01·10⁸ | 377 s |
| opt-v2 (best in the study) | 4.89·10⁹ | 2.13·10⁹ | 2.18·10⁸ | 469 s |
| work model (production run) | 6.96·10⁹ | 3.27·10⁹ | 1.76·10⁸ | 599 s |

- **Against opt-v2,** the edges optimum has 17% fewer edges and 27% fewer states, and its time is 20% lower. (Corrected: the first version of this table used `raw_out=`; see the correction at n = 58.)
- **Against the work model,** it has 42% fewer edges and 52% fewer states.
- **The peak table is not minimised.** It is 14% larger than the work model's peak, because U bounds the total, not the peak. It did not spill.

**n = 67 on the M3 Pro (`new_67_prune_edges.txt`).** The optimisation took 2.0 s; the DSL result is exact.

| ordering | edges | states | peak table | spilled | DP time |
|---|---|---|---|---|---|
| edges optimum | 5.28·10⁹ | 2.00·10⁹ | 2.12·10⁸ | 2.8 GB | 484 s |
| work model (`data/m3pro/new_67_prune_new.txt`) | 8.73·10⁹ | 3.39·10⁹ | 2.82·10⁸ | 5.2 GB | 813 s |

- The edges optimum has 40% fewer edges, 41% fewer states and a 25% lower peak table (corrected as above).
- Its time is 40% lower, matching the edge count.
- There is no opt-v2 run at n = 67 to compare with.

## 9. Default switched; towards a theory (2026-12-01)

**Default.** `--kpw-cost edges` is now the default, both in `ham_count` and in `ham_kpw.kpw_order` / `_kpw_order_once`. `tests/test_kpw.py` and `tests/test_edges_bound.py` pass (72 passed, 10 skipped).

**A two-sided bound B₂.** A frontier vertex u also needs enough future neighbours.
- With degree k in L, it needs 2 − k more edges, all to vertices outside S. So k = 0 with d_U(u) = 1 is possible only if u is a final path end.
- That case uses up one unit of the two-end budget, as dangling ends do.

Counting data under both degree constraints and the shared budget gives B₂(S) ≤ B(S). On the study (n = 58–64, steps with more than 10⁶ states):

| bound | states/bound: median | p10 | p90 | max |
|---|---|---|---|---|
| B (prefix degrees only) | 0.30 | 0.10 | 0.56 | 0.81 |
| B₂ (prefix and future degrees) | 0.49 | 0.14 | 0.90 | **1.00** |

B₂ is attained exactly at some steps. Its median fill per n is 0.35–0.54, with no trend in n. It does not rank orderings better than U, though (ρ is better at n = 59 and worse elsewhere). So U stays the optimised cost. The rest of the slack (the fill of 0.1–0.9) comes from pairing: two ends can be paired only if a path joins them inside S, and a path through U must also exist.

**What the graphop limit can and cannot give.** The bounds paper's limit has kernel κ(x, y) = 1/(2√(x+y)) on the archimedean side, together with the profinite residue structure. Degrees grow like √n·∫κ(x, ·).

1. **The ordering at a given n.** Probably no help. B and B₂ already use the exact local degree profile of G_n. The limit only averages that profile, and it loses the residue effects that decide which orderings are good at n ≈ 60–75.
2. **Asymptotics.** Here the limit should be useful:
   - **Pathwidth.** Degrees tend to infinity and edges join distant positions (x + y ≈ k²/n), so the limit looks like an expander. That suggests pw(G_n) = Θ(n). The data are consistent: pw/n is about 0.18–0.23 for 50 ≤ n ≤ 75 (for example 12/58, 14/61, 14/74, 15/75). A spectral or expansion bound on the graphop would make "pw ≥ c·n" a conjecture with a heuristic constant. A continuum vertex-separation problem on the graphop would give the matching upper constant.
   - **Work.** Edges ≈ φ·Σ_t B₂(S_t)·m_t, with φ roughly constant (0.35–0.54 here) and log B₂ ~ (w/2) log w. With w ≈ c·n, the DP's work grows like exp((c/2)·n log n·(1+o(1))). Compare H(n) itself, about exp((n/2) log n + Cn): the exponent ratio is about c, roughly 0.2. That is a heuristic, not a theorem: it needs pw = Θ(n), and it needs the fill not to decay.
   - **Fill.** In the random model R(n), with p_ij = κ(i/n, j/n)/√n, many paths join any two frontier ends through S once degrees are large. The heuristic predicts that almost every datum allowed by the local degrees is reachable, so the pairing slack should shrink as n grows. The data (n = 58–64) do not show a trend yet.

**Proposed next steps on the theory side.**
- (a) Compute the continuum vertex-separation constant for κ, and compare it with pw/n.
- (b) Fit log(edges) against (w/2) log w across n = 50–75 to test the growth law.
- (c) Look for a proof of pw = Ω(n) through an expansion property of G_n. That would be a theorem about the square-sum graphs worth having for its own sake.

## 10. Growth law, and a correction (2026-12-01)

**Exact edge counts.** `ham_dp_c.c --instrument` now prints `[inst] edges=<E> states=<S>` per step. E is the exact number of contributions generated, before any deduplication. At n = 40 it matches the reference DP (`prune_study.run_dp`: generated − dropped) at every step.

The older `dedup_stages: raw=…M` counts are floored to whole millions per step. They therefore understate small runs: at n = 57–59 the sum of floored values is 72–91% of the exact count.

**Correction: edges optimum against opt-v2.** Comparing like with like (floored sums against floored sums):

| n | edges optimum | opt-v2 | ratio |
|---|---|---|---|
| 58 | 99 M | 84 M | **1.18** |
| 59 | 150 M | 153 M | 0.98 |
| 63 | 4.04·10⁹ | 4.89·10⁹ | 0.83 |

Against the old default (the work model) it is far better: 0.58 at n = 63 and 0.60 at n = 67. Against V2 it is mixed at small n. U is an upper bound on the edges, not an estimate of them, so its optimum need not minimise the true count.

**Growth law.** Data: edges-optimum orderings at n = 30–59 (VM, exact counts, `data/edges_growth/`) and at n = 63 and 67 (M3 Pro).

- **E/U lies between 0.10 and 0.25.** It is 0.20–0.25 for most n ≥ 44, where U is the bound evaluated on the run's ordering.
- **Regression on U:** log E = −1.96 + 1.018·log U, with RMSE 0.27 (a factor of 1.3) over n = 40–67, while E spans 4.5 orders of magnitude. So E ≈ 0.14·U^{1.02}, and the bound captures the growth almost exactly.
- **Regression on the width alone:** log E = 3.88 + 0.98·(pw/2) log pw, with RMSE 0.74. The slope agrees with the predicted law. The scatter comes from the number of steps spent at (or within one of) the maximum width, which varies from 14 to 36, and from the fill.
- **Regression on S_D(pw) and the plateau length:** log E = −9.64 + 1.17·log S_D(pw) + 2.93·log(#steps ≥ pw − 1), with RMSE 0.29.

**Conclusion.** Empirically, E ≈ c·U with c ≈ 0.2. U grows like (plateau length) × S_D(pw) × m, and log S_D(pw) ~ (pw/2) log pw. The asymptotics of the work therefore reduce to those of the pathwidth (see `doc/pathwidth_linear.md`) and of the plateau length.
