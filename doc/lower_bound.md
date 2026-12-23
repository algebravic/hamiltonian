The question
============
Define the undirected graph G(n) for each positive integer n as
follows: G(n) has n vertices labeled 1 through n. There is an edge
between i and j if and only if i+j is a perfect square. Explicit
calculations for n<=75 show that G(n) has at least an exponential in n
Hamiltonian paths. I would like to prove an exponential lower bound
for sufficiently large n.

I know that Gerbicz has an explicit inductive construction which shows
the existence of a Hamiltonian path for all sufficiently large n, but
I don't see how to use that to get an exponential lower bound.

Can we use Posa rotations along with Gerbicz's construction?

Answer
======
Quick finding: none of the 13 base paths 1→3 in G(35) has a parity-preserving reversal. Next I'll check the glue step and look at larger bases.

Glue arrangement 1→3 exists, so the ×25 lift can be iterated. Now I'll check the whole chain end to end for a base with one move.

I have a proof of an exponential lower bound along the subsequence N_m = 43.5·25^m − ½ (43, 1087, 27187, …). It does not yet cover every large N; the remaining gap is in Gerbicz's general step.

**Why the ×25 lift alone isn't enough.** Gerbicz's step takes a Hamiltonian path b of G(n) from 1 to 3 (n odd) and builds 25 paths, one for each c in −12..12:

T(c) = (25b_p + (−1)^{p+1} c), running from 25+c to 75+c.

These paths partition [13, 25n+12], and the glue vertices 1..12 string them together. The segment endpoints don't depend on n, so a single glue arrangement works at every level. I found one that runs from 1 to 3, so the step can be repeated. The catch: T(c) and T(−c) must come from base paths with the same set of even-position vertices. So only 13 of the 25 classes can choose their base path freely. That gives log H(25n+12) ≳ 13·log H(n), which grows only like N^{log 13/log 25} ≈ N^{0.80}.

**The fix: count moves, not paths.** Define a *move* as an interior window of the path that can be re-ordered so that:
- the endpoints of the window stay fixed,
- the result is still a path in G, and
- every vertex keeps the parity of its position.

Such a move doesn't change the even-position set. So it lifts to a valid move inside every T(c), and T(c) and T(−c) can apply it independently. Since n is odd, all 25 lifted copies are again parity-preserving moves of the glued path. Moves in disjoint windows with at least one vertex between them can be applied independently. So:

- k separated moves give at least 2^k Hamiltonian paths;
- k(25n+12) ≥ 25·k(n), which grows linearly in N.

**Base case (computer-checked).** G(43) has a path from 1 to 3 with one move: two odd-length reversals. The block 24 | 40 9 27 37 12 | 13 36 28 8 41 | 23 becomes 24 | 12 37 27 9 40 | 41 8 28 36 13 | 23. This gives

**H(N_m) ≥ 2^{(2N_m+1)/87}.**

I built the paths at levels 1 and 2 explicitly (N = 1087 and 27187). Each is a Hamiltonian path from 1 to 3, with 25 and 625 separated moves respectively, all verified. Gerbicz's own seed n = 35 doesn't work: none of the 13 paths of G(35) from 1 to 3 has such a move. You don't actually need a move in the base, though. One new move created by the glue at any level is enough, because every later level multiplies it by 25.

**Pósa rotations.** A single rotation moves an endpoint. Here the endpoints are pinned: the glue fixes the ends of every T(c), and the next iteration needs the path to run from 1 to 3. So endpoint rotations give at most a constant factor per class per level, and that factor is not multiplied at later levels. What gets multiplied is a re-ordering with fixed endpoints that preserves position parity. A rotation followed by a rotation back to the original endpoint is exactly that (the G(43) move is of this type). So Pósa-style arguments are useful as a way to find moves, as long as you stay within that class.

**What's left for all large N.** Gerbicz's construction for general N uses other offsets than the pure ×25 step. If in his general step every class is still a lift of a base path of size about N/25 (sizes n and n±1 are fine), the move count still grows by a factor of 25 per level. The losses per level are a factor of (1 − O(1/N)), and their product over geometrically growing N converges, so the moves stay at least δN for every N. The base would then be a finite computation: one certificate path per n in a range of about [n₀, 25n₀]. I have not checked that his general step has this "every class is a lift" structure; that is the gap.

Files are in `exponential_lower_bound.md`, `verify.py`, `base.py` and
`lift.py`; the glue arrangement is listed in §4 of the write-up.

Question
========
Can you explain why the factor of 25 arises in Gerbicz's construction?
Is it that the factor needs to be a square and smaller squares don't
work, or is there some other strong structural reason?

Answer
======
It's partly the square requirement, but the specific choice of 25 is not forced by deep structure. 25 is the smallest odd square for which the finite gluing problem can be solved. The square requirement rules out every non-square factor, odd t follows from how the residues pair up, and a computation plus a spacing heuristic rule out 9.

**1. Why the factor must be a square.** The lift only works if multiplying by m sends edges to edges, which means m·k² must be a square for every k. That forces m = t². The additive offsets then have to alternate in sign along the path, x_p = t²·b_p ± c, so that they cancel in every consecutive sum. That is why the offsets come in ±c pairs.

**2. Why t should be odd.** The 2h+1 lifted paths, one per offset c ∈ [−h, h] with h = (t²−1)/2, partition [h+1, t²n+h]. The leftover numbers 1..h are the glue. This uses one representative of each residue class mod t², and that only works cleanly when t² is odd. When t is even, the class of t²/2 is its own negative, so the lift with offset c = t²/2 has nothing to pair with. Covering each number t²(k+½) exactly once would then require every vertex of the base path to sit at a position of the same parity, which is impossible.

**3. Why the endpoints are 1 and 3.** For the step to repeat, the output must again run from u to w. Since the output starts and ends on glue numbers, u and w must lie in 1..h. The lifted paths then have endpoints near t²u and t²w, which don't depend on n. So the gluing is a fixed finite Hamiltonian-path problem: string together h glue numbers and 2h+1 forced endpoint pairs, using square sums. Each value of t succeeds or fails once and for all.

**4. Why not 9.** I checked t = 3 exhaustively in this scheme. I tried every endpoint pair u ≠ w in {1,…,4}, with n both odd and even (the two sign patterns at the ends), and there is no glue arrangement in any of the 24 cases. For t = 5, a randomized search found arrangements for (1,3) and (1,2) with both parities. For t = 7 it found one for (1,2) with n even; the other t = 7 cases I tried were inconclusive within the search budget, not ruled out.

**5. A heuristic for why 5 is the threshold.** The lifted endpoints sit in windows of width about t² around t²u and t²w. Most junctions in the glue path join two such windows, or a window and a glue number, with sums around t²(u+w). Near such a sum, squares are spaced about 2t√(u+w) apart. The windows reliably contain enough square-sum pairs only when t² is larger than that spacing, i.e. t > 2√(u+w). With (u, w) = (1, 3) that means t > 4. For t = 3, even the smallest choice u+w = 3 gives 2√3 ≈ 3.46 > 3. So at t = 3 there are too few square sums available to make the 12 junctions; at t = 5 there are plenty.

So 25 is the first value where this small finite problem has a solution, and t = 5 also keeps the problem small. The t = 3 result only covers this exact scheme: glue set exactly {1..h} and base endpoints in {1..h}. A variant with other glue sets or larger endpoints might work with 9; I haven't excluded that.

This bears on your exponential bound. The moves in the base path get
multiplied by t² per level, and N grows by the same t², so the density
of moves is preserved for any odd t ≥ 5 whose gluing closes. A larger
t buys nothing per level, but it gives more subsequences. That could
help in covering all N, if you combine several values of t with
different seeds.

Question
========
Here's something extremely speculative: since the graph G(n) is an
induced subgraph of G(n+1) it makes sense to define the direct limit
G(infinity). I know that graphons can be defined for dense families of
graphs, but this family isn't dense. So, is there some sort of
modification to the definition of graphon that can apply here?

Answer
======
Yes, with one twist. The sparse-graphon theories apply in principle, but the natural limit for G(n) is not a function on [0,1]². It lives on [0,1] × Ẑ, where Ẑ is the profinite integers, and on the Ẑ factor it is a singular measure. Working that out gave a concrete prediction for log H(n), which matches your counts unexpectedly well.

**1. Which regime.** Vertex i has about √(n+i) − √i neighbours, so every degree is Θ(√n). The edge density is p_n ≍ n^{-1/2}. That is too sparse for ordinary graphons and too dense for Benjamini–Schramm local limits. It is the intermediate regime that the L^p graphon theory of Borgs–Chayes–Cohn–Zhao, "measures on the square" (Kunszenti-Kovács–Lovász–Szegedy) and action convergence (Backhausz–Szegedy) were built for.

**2. The obvious candidate fails.** Rescale the adjacency step function by √n. Near a sum m the squares have density 1/(2√m), so the averaged limit is

  κ(x,y) = 1/(2√(x+y)),

which is in L^p for p < 4. But G(n) does not converge to κ in cut norm. Take S = T = the multiples of 4. Their sums are ≡ 0 mod 4, and a number ≡ 0 mod 4 is a square twice as often as a typical number (k² ≡ 0 mod 4 has the two solutions k ≡ 0, 2). That gives a discrepancy of fixed size for every n.

It gets worse. Partition the vertices by residue mod Q, with Q a primorial. At each odd prime ℓ, half the residues are nonzero squares, and each has 2 square roots. So the L^p norm of the block-averaged rescaled graph grows like 2^{(p−1)ω(Q)}, which is unbounded. The sequence is therefore not L^p upper-regular for any p > 1, and the Borgs–Chayes–Cohn–Zhao theory does not apply as it stands. I have done this calculation only at heuristic level.

**3. A limit that encodes the arithmetic.** Send vertex i to the pair (i/n, i) in Ω = [0,1] × Ẑ, with Lebesgue × Haar measure on Ω. The natural limit is the symmetric measure on Ω² given by

  κ(x,y) dx dy ⊗ ν(dα, dβ).

Here ν is the law of (α, σ − α), where α is Haar-distributed and σ = k² for a Haar-random k. In other words, the pair sums to a "random profinite square". Squares form a Haar-null set in Ẑ, so ν is singular with respect to Haar ⊗ Haar. The limit is therefore a measure-valued kernel, which is exactly the kind of object in the measures-on-the-square and action-convergence frameworks.

Convergence against test sets of the form (interval) × (residue class mod q) follows from the equidistribution of squares in residue classes. I expect, but have not proved, that the full sequence G(n), with adjacency scaled by √n, converges in action convergence to this operator.

On G(∞) itself: since the G(n) are initial segments, this is really a scaling limit of G(∞) viewed at scale n. The archimedean part is scale-covariant, κ(nx, ny) = n^{-1/2} κ(x,y), which is graphex-like, but G(∞) is not exchangeable.

**4. The payoff: a sharp prediction for H(n).** Use the limit in a first-moment (Sanov / Schrödinger-bridge) heuristic. Then

  log H(n) ≈ log(n!/2) − ((n−1)/2) log n + C·n + o(n),

  C = sup over couplings π of (uniform, uniform) of [ ∫ log κ dπ − KL(π ‖ λ²) ] = −2 ∫₀¹ log a,

where a solves a(x) ∫₀¹ a(y) κ(x,y) dy = 1. Symmetric Sinkhorn iteration gives C ≈ −0.63254, stable under grid refinement.

The profinite factor contributes nothing at exponential order. At each prime the local kernel is translation-invariant, ρ(i+j), so π ∝ ρ is already a coupling and attains log ∫ρ = 0.

Here are the residuals, log H(n) − prediction, against the counts I had to hand:

| n | 35 | 40 | 45 | 57 | 59 | 61 | 62 | 63 |
|---|---|---|---|---|---|---|---|---|
| residual | 0.89 | −1.81 | 0.10 | −1.50 | −1.74 | −1.19 | −0.50 | 0.40 |

All residuals are O(1) while log H(n) itself is about 32 at n = 63. These are only eight points. There could be a hidden α·log n term, and nothing in the heuristic makes it rigorous for a deterministic graph. Checking for drift in the residual through your n ≤ 75 data would be the obvious test.

If the prediction holds, H(n) grows like (√n/e)^n e^{Cn}, far beyond exponential.

**5. A possible rigorous route that connects to your Pósa question.** In G(n,p), the number of Hamilton cycles is n!pn(1+ o(1))n asymptotically almost surely (a.a.s.), provided that p ≥ ln n+ln ln n+ω(1)/n (Glebov–Krivelevich). The pseudo-random version of the argument runs in two steps. 1. We first use (6) and the Egorychev-Falikman theorem to estimate from below the number of 2-factors in G, weighted by their numbers of cycles. 2. Then we prove that the contribution of 2-factors with many cycles to this number is rather insignificant. The cycles of a factor are then merged by rotation–extension.

For G(n), Egorychev–Falikman applied to the Sinkhorn-scaled adjacency
matrix should give, rigorously, about (√n/e)^n e^{Cn} cycle covers,
provided the discrete scaling vectors track a(x). The hard part is the
merging step: it needs expansion for small sets, and the arithmetic
structure (mod 4, and so on) may get in the way. That merging is where
Pósa rotations would do real work, and if it goes through you would
get a superexponential bound, not just an exponential one.

Question
========
This is quite interesting. Can you write this up as a latex paper
along with precise references to the literature? All of this should be
attached to the repo in ~/Programming/Combinatorics/hamiltonian. The
latex file should go in the doc subdirectory, and any python programs
in the hamiltonian/bounds subdirectory.

Answer
======
Writing the code first. One claim from earlier needs checking before it goes in the paper: I only tested G(35) for odd reversals, not for general parity-preserving moves.

Seed n₀ = 45 has two separated moves, which improves the constant to 2^{(4N+2)/91}. Now the plan file and the paper.

Quick check that it runs in place in the repo:

I've written the paper, `doc/square_sum_bounds.tex` (8 pages, compiled to the PDF alongside it), and put the code in `hamiltonian/bounds/`. The certificate check runs in the repo and passes. Nothing is committed to git.

**What's proved and what isn't.** The paper marks this throughout:
- **Theorems:**
  - the lifting step and the lemma that parity-preserving moves lift into all 25 classes;
  - the exponential bound along the subsequences;
  - the exact edge count of G(n);
  - the mod-4 fact that rules out the obvious limit kernel.
- **Computer-verified:**
  - the seed paths;
  - no glue arrangement exists for t = 3 (exhaustive);
  - the explicit lifts to N = 1137 and 28437.
- **Conditional or conjectural:**
  - extending the bound to all large N, which needs Gerbicz's general step to have the "every class is a lift" form;
  - the profinite limit;
  - the asymptotic constant C.

**Two corrections to what I told you earlier:**
- **Gerbicz's own seed, G(35), works after all.** It has no parity-preserving moves in short windows, but it does have them in long ones (window length 15 or more). That gives H(N) ≥ 2^{(2N+1)/71} along N = (71·25^m − 1)/2.
- **There is a better seed: G(45) has a path from 1 to 3 with two separated moves.** So the main theorem is now **H(N) ≥ 2^{(4N+2)/91}** for N = (91·25^m − 1)/2. Exhaustive search shows no seed below 41 has two moves. Random sampling up to 69 found nothing better than 45.

**Fit to your counts.** Using all of `data/b071983.txt`, the residuals from the conjectured asymptotic stay in [−2.68, 1.24] for every n from 15 to 74. The least-squares fit suggests an extra −log n term, but the range is too short to say.

**Please recheck H(75).** H(75)/H(74) is about 300, while the neighbouring ratios are 2 to 5, and its residual jumps by 4.7. Vertex 75 has only four neighbours (6, 25, 46, 69), so this looks like a possible error in the count.

**References.** I checked these against the publisher or arXiv pages:
- Borgs–Chayes–Cohn–Zhao I and II
- Kunszenti-Kovács–Lovász–Szegedy
- Backhausz–Szegedy
- Glebov–Krivelevich
- Krivelevich (pseudo-random graphs)
- Kenyon–Král'–Radin–Winkler
- Jooken–Zamfirescu
- Berlekamp–Guy

The classical ones (Egorychev, Falikman, Bregman, Pósa, Sinkhorn, Cooper–Frieze, Cuckler–Kahn, Léonard, Borgs–Chayes–Cohn–Holden) are from my own knowledge and worth a quick proofread. I cite Ferber–Kwan–Sudakov and Veitch–Roy by arXiv number only, since I couldn't confirm their journal versions.

**Code.** All modules use relative imports; run them as `uv run python -m hamiltonian.bounds.<module>`. Before writing them I put the plan in `doc/bounds_plan.md`.
- `certificate.py`: checks the seeds and the lifts.
- `glue.py`: glue search; `--t 3 --exhaustive` reproduces the "none for 9" result.
- `seeds.py`: searches for seed paths.
- `sinkhorn.py`: computes C.
- `residuals.py`: produces the table of residuals.
- `edges.py`: checks the edge count and the mod-4 factor.

The seed and glue data are in `data/bounds/certificate.json`. I overwrote your copy of `lift.py`. Your older `base.py` and `verify.py` (and the `~` backups) are still there, because deleting files isn't enabled; they are superseded and can be removed.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/bounds_plan.md
- data/bounds/certificate.json
- hamiltonian/bounds/

Question
========
I can see you point about n=75. That was an especially difficult
calculation, as I had to keep adjusting the parameters in machine.yaml
in order for it not to crash. It was run on a machine with 1 TB memory
and 64 processors. I don't have access to it anymore. I would like to
give a talk about this, but the audience is probably not familiar with
graphons (or graphops or graphexes). I'd like to structure it so as to
give them a reasonable idea of what the conjectured approach is in the
last section of the paper.

Answer
======
Beamer talk, about 50 minutes, aimed at a research audience. While planning it I found a rigorous upper bound that makes the last section much stronger, so I'll check it first.

Now I'll add the upper bound and the mod-4 structure to the paper:

Now the talk itself:

The talk is in `doc/talk/` as a beamer file with 24 frames, sized for about 50 minutes. While building it I also found a rigorous upper bound that makes the last part of the talk much stronger.

**New result: a proved upper bound.** I added a vertex joined to every other vertex. Each directed Hamiltonian path then closes up into a cycle cover of the enlarged graph. Bregman's permanent bound, applied to the degree profile √n·(√(1+x) − √x), then gives

  log H(n) ≤ (n/2) log n + (B−1)n + o(n),  B = √2/2 − (3/2)·log(1+√2) = −0.614954…

The conjectured constant C = −0.632538 is strictly smaller, by the Gibbs variational principle, and sits only 0.0175 below B. So the conjecture says the truth is very close to Bregman, and the open problem is entirely the lower bound. I added this to the paper as a new proposition, with the proof.

**How the talk is built for people who haven't seen graphons**
- **Part I (lifting):** the ×25 lift and the moves argument. No graph-limit background is needed.
- **Part II (graph limits):** a graphon is introduced as the limit of the adjacency matrix drawn as a pixel picture. Then the actual picture of G(n): edges lie on the anti-diagonals i + j = k², which average out to κ(x,y) = 1/(2√(x+y)). Sorting the vertices by residue mod 4 shows half the blocks empty and the other half at twice the density. That is why the limit has to remember residues. The formal frameworks (graphops and the rest) get one line, only so people know where to look.
- **Part III (counting):** first-moment counting framed as energy versus entropy. Hamiltonian cycles would like to use pairs of small numbers, but must use every vertex once. Then the Schrödinger/Sinkhorn solution, the plot of the data against C, and the Bregman bound.
- **Part IV (route to a proof):** the template is van der Waerden for many cycle covers, then few cycles, then merging by Pósa rotations. The slides say exactly what would have to be proved (Lemmas L1–L3) and where the arithmetic gets in the way.

**Two things to know before presenting**
- **G(n) is not pseudo-random.** The residue classes 1 and 3 mod 4 are independent sets. So is the class 1 mod 3, of size about n/3. There are no edges between the classes 0 and 2 mod 4. Standard rotation arguments assume any two large sets are joined by an edge, so they need a residue-aware form. I've noted that the quotient graphs on residue classes are connected, which is what makes this plausible.
- **Lemmas L1–L3 are not proved and are labelled that way.** Every slide carries a tag: [proved], [computer-verified], [heuristic] or [conjecture].

**On H(75):** since you can't rerun the exact computation, a cheap check is to run your importance-sampling estimator (`ham_is.py`) at n = 74 and n = 75. It only needs to tell a ratio of about 300 from a ratio of about 3 to 5, and even a rough estimate can do that.

The other new code is `hamiltonian/bounds/bregman.py` (the finite and asymptotic bound) and `hamiltonian/bounds/talk_figures.py`, which writes the figures into `doc/talk/figs/`. I described both in `doc/bounds_plan.md` before adding them.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/talk/square_sum_talk.tex
- doc/talk/square_sum_talk.pdf
- doc/talk/talk_notes.md
- doc/talk/figs/
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/bounds_plan.md
- hamiltonian/bounds/bregman.py
- hamiltonian/bounds/talk_figures.py

Question
========
On slide 3 you don't say what N is (as opposed to n). I'm assuming
that it means a subsequence from Gerbicz. Is that right? Also, it
would be nice to have an illustration of gluing two sequences in
Gerbicz's construction.

Answer
======
Yes, N is a subsequence, but not quite Gerbicz's. It is N = (91·25^m − 1)/2 = 45, 1137, 28437, …, the iterated lifts of a seed path in G(45). Gerbicz's own seed, G(35), gives his sequence (71·25^m − 1)/2 with the weaker bound 2^{(2N+1)/71}. Slide 3 should say all this; I'll fix it.

Drawing the gluing exposed a real error, which I'll also fix. The glue table in the paper (and in the markdown write-up I gave you earlier) brackets the wrong pairs. In the list `1 15 65 35 85 …`, the segment T₋₁₀ is 15→65, and 65+35 = 100 is a *junction* between two segments; the table bracketed the junction pairs instead of the segments. The code always parsed it correctly, which is why the verification passed. I've checked all 36 junction sums in the corrected version.

Now fixing the paper's glue table and adding the same figure there:

Good. The older `doc/exponential_lower_bound.md` in your repo has the same wrong bracketing, so I'll fix it in place:

The new slide shifts the numbers in the speaker notes, so I'll update those too:

Slide 3 now defines N, and slide 5 is a new gluing illustration. Drawing the gluing also exposed a wrong glue table in the paper, which I've corrected.

**What N is.** As I said above, it's the sequence N = (91·25^m − 1)/2 = 45, 1137, 28437, …, built from the G(45) seed; Gerbicz's own seed gives his sequence (71·25^m − 1)/2 and the weaker bound. Slide 3 now says this.

**The gluing slide.** It uses the actual seed path b = (1, 35, 29, 20, …, 33, 3) in G(45).
- **Top row:** the whole glued path in outline. It goes from glue vertex 1, through T₋₁₀ (15⋯65), T₁₀ (35⋯85), T₁₁ (36⋯86), …, to T₈ traversed backwards, and ends at glue vertex 3. Each junction is labelled with its square: 16, 100, 121, …, 36.
- **Below:** T₋₁₀ = 15, 885, 715, 510, …, 835, 65 and T₁₀ = 35, 865, 735, 490, …, 815, 85, drawn as two rows. Inside each segment the sums are 900, 1600, 1225, …. These are 25 × (1+35), 25 × (35+29), 25 × (29+20), copied from b.
- **The junction:** the end of the first row (65) is joined to the start of the second (35) by an ordinary square, 65 + 35 = 100, which is not a multiple of 25.

That is the whole idea of the construction: square sums inside a segment are inherited from b, and the joins between segments are a small square-sum puzzle that is the same at every level.

**The wrong table.** The glue table in the paper, and in the earlier `doc/exponential_lower_bound.md`, bracketed the junctions instead of the segments. The first segment is [15 65], not [65 35]. The code always read the list correctly, so all the verified results stand. I've corrected both files and checked all 36 junction sums, and the paper now includes the same gluing figure.

The figure source is `doc/figs/gluing.tex`, which both the paper and the talk read in. I also updated the slide numbers in `doc/talk/talk_notes.md`, since the new slide shifts everything after slide 4 by one.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/talk/square_sum_talk.tex
- doc/talk/square_sum_talk.pdf
- doc/talk/talk_notes.md
- doc/figs/gluing.tex
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/exponential_lower_bound.md

Question
========
On slide 7 you first talk about k. There it's just a particular
parameter. But the lemma on slide 8 talks about the function k(n). Are
you saying that the choice of k depends only on n and not on the
individual sequence. It's not clear?

Answer
======
You're right, the slides blur two things. The count of moves is a property of an individual path. k(n) should be defined as the best count over all suitable paths of G(n). The lemma is really about a path, and the inequality for k(n) follows from it. I'll make slides 7 and 8 say exactly that.

No, k doesn't depend only on n. The number of moves is a property of each individual path, and different Hamiltonian paths of the same G(n) can have different numbers. The slides blurred this, and I've fixed them:

- **Slide 7:** now says the move count belongs to a path P. If P has k separated moves, applying any subset of them gives 2^k distinct Hamiltonian paths with the same ends as P.
- **Slide 8, the lemma:** now stated for a single path. If a base path b in G(n) has k separated moves, its lift P′ in G(25n+12) has 25k.
- **Slide 8, the consequence:** for odd n it defines k(n) as the largest number of separated moves over all Hamiltonian paths of G(n) from 1 to 3. Applying the lemma to a path that achieves this maximum gives k(25n+12) ≥ 25·k(n).
- **Slide 8, the theorem:** now says *some* path of G(45) from 1 to 3 has two separated moves, i.e. k(45) ≥ 2.

The proof never needs the maximum. It only needs one path with k moves, and then follows the lifts of that one path. k(n) is there so the growth claim can be stated as a function of n.

The paper already states the lemma and theorem per path, and the definition of k(N) in its "All large N" subsection is also a maximum over paths, so it needed no change.

The updated slides are in ~/Programming/Combinatorics/hamiltonian:
- doc/talk/square_sum_talk.tex
- doc/talk/square_sum_talk.pdf

Question
========
I don't need it on the slides but do you have a reference for the use
of Schroedinger bridge and the potential along with Sinkhorn
scaling. So I can it worked out in other cases in detail?

Answer
======
The key step is recognising that our constant is a static Schrödinger bridge in disguise. Take the reference measure R(dx dy) = κ(x,y) dx dy / Z with Z = ∫∫κ. Then

  C = log Z − min over couplings μ of (λ, λ) of KL(μ ‖ R).

In the entropic optimal transport literature this is the case cost c = −log κ, regularisation ε = 1, and uniform marginals. The minimiser has the form μ = e^{φ(x)+ψ(y)} R. The functions φ and ψ are called the *Schrödinger potentials*; by symmetry here e^{φ} = e^{ψ} = √Z · a. Sinkhorn's algorithm (also called IPFP) is alternating projection onto the two marginal constraints. With that dictionary, here is where to read up.

**Theory of the potentials and of Sinkhorn**
- **Nutz, *Introduction to Entropic Optimal Transport*** (lecture notes, Columbia, version of Dec. 2022). The cleanest self-contained account. It develops mathematical foundations for entropic optimal transport and Sinkhorn's algorithm in a self-contained yet general way, with chapters on static Schrödinger bridges, duality, and Sinkhorn's algorithm. It uses exactly the reformulation above: inf over π∈Π(µ,ν) of H(π|R), by introducing the auxiliary reference measure R with dR ∝ e^{−c/ε} d(µ⊗ν). Available at math.columbia.edu/~mnutz/docs/EOT_lecture_notes.pdf.
- **Borwein, Lewis and Nussbaum, "Entropy minimization, DAD problems, and doubly stochastic kernels"**, J. Funct. Anal. 123 (1994), 264–307. This is the continuous Sinkhorn problem itself. The classical DAD problem asks, for a square matrix A with nonnegative entries, when it is possible to find positive diagonal matrices D1 and D2 with D1AD2 doubly stochastic, and the paper treats various continuous and measurable generalizations of this problem. This is the reference for existence and uniqueness of a(x).
- **Nussbaum, "Entropy minimization, Hilbert's projective metric, and scaling integral kernels"**, J. Funct. Anal. 115 (1993), 45–99 . This proves convergence of the iteration as a contraction in Hilbert's projective metric.
- **Two surveys:** Idel's review of matrix scaling (arXiv:1609.06349) covers over 70 years of matrix scaling. Léonard's survey of the Schrödinger problem (DCDS-A 34 (2014)) is already cited in the paper.
- **Peyré and Cuturi, *Computational Optimal Transport***, Found. Trends Mach. Learn. 11 (2019); arXiv:1803.00567. Chapter 4 covers the numerics. This one is from my own knowledge, so check the details.

**The same variational principle used for counting permutations (closest to our use)**
- **Mukherjee, "Estimation in exponential families on permutations"**, Ann. Statist. 44 (2016), 853–875. He computes asymptotics of the normalizing constant for a class of one parameter exponential families on permutations which includes Mallows model with Spearmans's Footrule and Spearman's Rank Correlation Statistic, and an iterative algorithm (IPFP) is proved to converge to the limiting normalizing constant. His normalising constant Σ_π exp(θ Σ_i f(i/n, π(i)/n)) is exactly our E_π ∏κ, with f = log κ and θ = 1. It has worked examples: f = |x−y| (footrule) and f = xy (rank correlation). His theorems assume a continuous f, so our log κ, which tends to −∞… correction: log κ is unbounded *above* at the corner (0,0), so it needs an extra truncation step.
- **Mukherjee and Tagami** (arXiv:2304.04074) make the link explicit: the proposed model in [28, Eq (1.1)] has connections to entropic optimal transport (EOT).
- **Starr, "Thermodynamic limit for the Mallows model on S_n"**, J. Math. Phys. 50 (2009) (arXiv:0904.0696). This works out the limiting density in closed form for the Mallows model. That model has a two-body weight (inversions) rather than our one-body weight, so it is a fully worked example of the method rather than of our exact equation.

**Connecting permanents to scaling (Step 1 of the paper)**
- **Bochi, Iommi and Ponce, "The Scaling Mean and a Law of Large Permanents"** (arXiv:1502.02997). It relates the permanental mean and the scaling mean, using results including the van der Waerden conjecture. This is the closest thing I found to Lemma L1. It doesn't treat a kernel sampled on a grid directly, but its "scaling mean" is the same object as our ∏ d_i.

**Caveat for applying these to κ.** Most of these results assume a kernel bounded above and below. Our κ is bounded below on [0,1]² (κ ≥ 1/(2√2)) but has an integrable singularity at (0,0). So the Hilbert-metric contraction argument doesn't apply as stated. The measurable-kernel results of Borwein–Lewis–Nussbaum are the place to check existence. The numerics were stable: C agreed to 6 digits across grids of 400, 1600 and 3200 points.

If you'd like, I can add the relevant ones to the paper's
bibliography, next to the Schrödinger-bridge discussion in §5.

Question
========
Yes, add them to the paper bibliography.

Answer
======
I've added the nine references to the paper. They're grouped by purpose in a new Remark 5.2, right after the Sinkhorn computation of C.

- **The dictionary:** the remark first states C = log Z − min_{μ∈Π(λ,λ)} KL(μ‖R), with R = κ dx dy / Z. This is the static Schrödinger bridge with cost −log κ, regularisation ε = 1 and uniform marginals, in Nutz's notation. The potentials are e^φ = e^ψ = √Z · a.
- **Existence and uniqueness of the continuous scaling:** Borwein–Lewis–Nussbaum (1994) and Nussbaum (1993).
- **Surveys:** Idel for matrix scaling; Léonard and Nutz for Schrödinger bridges.
- **Numerics:** Peyré–Cuturi.
- **The same formula for exponential families on permutations, with worked examples:** Mukherjee (Ann. Statist. 2016) and Mukherjee–Tagami.
- **A fully worked example with a two-body weight (the Mallows model):** Starr (2009).
- **Permanental means versus scaling means**, relevant to Lemma L1: Bochi–Iommi–Ponce.

The remark ends with the caveat about the singularity of κ at (0,0). The contraction argument of Nussbaum (1993) doesn't apply verbatim, and Mukherjee's setting needs log κ truncated near the corner.

I also sorted the whole bibliography alphabetically, since the new entries had broken the order.

Two of the new references rely on my own knowledge rather than a check against the source:
- **Peyré–Cuturi:** I gave Found. Trends Mach. Learn. 11 (2019), 355–607; please verify the volume and pages.
- **Starr:** I couldn't confirm the article number in J. Math. Phys. 50 (2009), so the entry gives only the volume, year and arXiv number.

All the others match their publisher or arXiv pages.

The updated paper is in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf

Question
========
I find the conjecture for the asymptotics of the number of Hamiltonian
paths in G(n) quite compelling, However, the only problem that I see,
is that the asymptotics are only whp (probably a.s.) for a finite
graph sampled from the graphop. Is there a path to applying it to the
specific family G(n)?

Answer
======
Before answering, I'll check numerically the step of the proof route that already has a deterministic tool.

Yes, there's a path. The random model R(n) was only used to guess the constant C, and the proof template it points to can be run deterministically on G(n). In the deterministic version (Krivelevich's pseudo-random-graph argument), randomness only ever supplies a few structural inputs. For G(n) each of those inputs becomes a concrete statement about squares, so the conjecture is really about the deterministic family; the graphop only predicts the answer.

**Step 1 (counting cycle covers) is already deterministic, and the numbers match C.** Cycle covers of G(n) are counted by the permanent of its adjacency matrix A. Gurvits and Samorodnitsky give a lower bound that holds for any matrix and any doubly stochastic B: Let A = (a_ij) be a nonnegative matrix and let B = (b_ij) be a doubly stochastic matrix, then log per(A) is at least Σ b_ij log(a_ij/b_ij) + Σ (1−b_ij) log(1−b_ij). This builds on Gurvits's Bethe lower bound, derived from Schrijver's permanental inequality. There is no randomness anywhere: every doubly stochastic B supported on the edges of G(n) gives a valid lower bound.

I took B to be the actual Sinkhorn scaling of A_{G(n)}:

| n | (bound − (n/2) log n)/n | C − 1 |
|---|---|---|
| 1,000 | −1.60375 | −1.63254 |
| 4,000 | −1.61752 | |
| 16,000 | −1.62498 | |
| 64,000 | −1.62871 | |

The gap halves each time n quadruples, so it closes like n^{−1/2}, and the limit is the constant from the continuum Schrödinger problem. So for the real graph, log per(A) ≥ (n/2) log n + (C−1)n − O(√n) numerically. This also gives deterministic evidence that the residue structure doesn't shift the constant.

A proof of this step looks within reach. Take the ansatz p_ij ≈ a(i/n) a(j/n)/√n on the edges. Its row sums are sums of a smooth function over the squares in an interval, Σ_k a((k² − i)/n), so Euler–Maclaurin controls them and no residue classes appear. What remains is a perturbation lemma that corrects the O(n^{−1/2}) errors in the row and column sums to make the matrix exactly doubly stochastic, without losing more than o(n) in entropy. I'd make this the first theorem to aim for:

  log(number of cycle covers of G(n)) = log n! − (n/2) log n + Cn + o(n), with the matching upper bound having constant B in place of C.

**Step 2 (few cycles).** Krivelevich bounds the cycle covers that have many cycles by counting short cycles in the graph and applying Bregman to what is left. For G(n), a cycle of length L is a solution of a system of alternating square equations (x₁+x₂ = a₁², x₂+x₃ = a₂², …) with ordering constraints. Counting these is classical Diophantine work, and it involves residues only mildly. A spectral version should also work: in a random cover, the expected number of cycles is roughly Σ_L tr(Pᴸ)/L. The residue characters (mod 4 and so on) contribute only finitely many eigenvalues of constant size, so plausibly the number of cycles is O(√n), comfortably o(n/log n).

**Step 3 (merging cycles by rotation) is where the arithmetic really matters.** G(n) has independent sets of linear size, so the proof needs a residue-aware expansion lemma, as on the talk slide. This is the genuinely new number-theoretic ingredient.

**The upper bound is the weaker side.** Bregman is deterministic but gives only B. The general comparisons between the permanent and its Bethe approximation lose an exponential factor: Bethe(A) ≤ per(A) ≤ 2^{n/2} Bethe(A), and Anari [3] and Narang and Perkins [18] improved the factor to c^n for some absolute constant c < √2. We need e^{o(n)}. The girth-dependent improvements don't help either, because G(n) has triangles, e.g. 6 + 19 = 25, 19 + 30 = 49, 30 + 6 = 36. A sharp upper bound would need a "large-degree Bethe-exactness" theorem for deterministic matrices, which I don't know to exist. So a realistic target is a lower bound with constant C and an upper bound with constant B, leaving a gap of 0.0175 per vertex.

Would you like me to add this as a section of the paper,
"Deterministic route for G(n)"? It would include the
Gurvits–Samorodnitsky bound, the table above, and statements of the
three lemmas, together with a `bethe.py` script in
`hamiltonian/bounds/`.

Question
========
Yes, add this section to the paper. Also, since I (and a number of the
readers) may not be familiar with the details of the graphop and
sinkhorn argument, I'd like to add an Appendix which fleshes it out
(perhaps 5 to 6 pages).

Answer
======
I'll document the code addition first, then write the module, the section and the appendix.

The row-sum error of the continuum ansatz shrinks like n^{−1/2}, which is what the section needs. Now the new section and the appendix:

Now the appendix:

Checking two numbers I put in the appendix before compiling:

I've added the new section on a deterministic route for G(n) (§7, pp. 8–11) and the appendix explaining graph limits, permutons and Sinkhorn (Appendix A, pp. 11–15). The paper is now 16 pages. Both are kept as separate files and read into the main file.

**§7, a deterministic route for G(n)**
- **Cycle covers (§7.1):** the Gurvits / Gurvits–Samorodnitsky Bethe bound is stated as a theorem. Its corollary: any doubly stochastic matrix supported on the edges of G(n) gives a lower bound for the log of the number of cycle covers. The section includes the table of values from the actual Sinkhorn scaling for n up to 64,000, which approach C−1 at rate about n^{−1/2}. The proved upper bound has constant B and comes from Bregman's theorem.
- **Why the discrete scaling tracks the continuum (§7.2):** a new Lemma 7.3 with a full proof. Sums of a function of bounded variation over the squares in an interval equal √n·∫ f κ plus O(1). No residue classes enter, which is why the continuum guess a(i/n)a(j/n)/√n is nearly doubly stochastic. The table also records the measured row-sum error of that guess.
- **Problems L1, L2, L3:** stated precisely as Problems 7.4–7.6.
  - L1 is a flow-correction problem.
  - L2 reduces to counting short cycles, i.e. Diophantine systems in squares.
  - L3 is the residue-aware expansion needed for rotations.
- **The upper bound (§7.5):** explains why it is the weaker side.

**Appendix A**
- **Graph limits:** dense graphons and cut distance, then the sparse L^p theory and exactly why G(n) breaks it.
- **The profinite integers:** Haar measure, and the measure of the squares in ℤ_p, which is p/(2(p+1)) for odd p and 1/6 for p = 2. So the squares are Haar-null.
- **A joint equidistribution proposition, with proof:** it counts edges by interval and residue class. From it the limit operator Tf(x,α) = ∫ κ(x,y) E_{s∼σ} f(y, s−α) dy follows, and graphops are introduced informally around it.
- **Permutons and their large deviations:** the LDP plus Varadhan's lemma, with a truncation that handles the corner singularity of κ. This makes the first-moment constant a theorem for the random model, Proposition A.4, and the appendix spells out which two steps of §5 remain heuristic.
- **The Schrödinger problem:** the Gibbs principle, existence and uniqueness, the product form a(x)a(y)κ, symmetry, the value C = −2∫ log a, and a dual min–max formula. Any trial function gives an upper bound on C and any permuton a lower bound.
- **Sinkhorn:** convergence via Birkhoff–Hopf contraction in Hilbert's projective metric, the truncation estimate C − C_M = O(M^{−2}), and the numerics.
- **The discrete side:** matrix scaling, van der Waerden versus Bethe, and the explicit asymptotic computation. It ends with "where the residues went": the arithmetic coupling already has uniform marginals, so it contributes 0 to C.
- **A dictionary table** matching each continuum object to its finite-n counterpart.

Ten new references are added, and the bibliography is re-sorted. Three of them come from my own knowledge rather than a check against the source: Csiszár (1975), Birkhoff (1957) and Sinkhorn–Knopp (1967).

**Code:** `hamiltonian/bounds/bethe.py` produces the §7 table and the row-sum errors. I described it in `doc/bounds_plan.md` before adding it.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/sec_deterministic.tex
- doc/app_limits.tex
- doc/bounds_plan.md
- hamiltonian/bounds/bethe.py

Question
========
Can the Hamiltonian Permanent, as described starting on page 7 of the
attached paper play a useful role?

Answer
======
Yes, I think it could be quite useful, though not as an algorithm. Its value is that it turns counting Hamiltonian cycles into extracting one coefficient of a single generating function. That generating function can be attacked with a saddle-point (circle-method) analysis whose saddle point is exactly our Sinkhorn scaling. That would bypass the weakest part of the proof route in §7, Problems L2 and L3.

**What it gives us.** Barvinok defines hamp(A) = Σ_{g∈Hₙ} ∏ a_{i,g(i)}, the sum over permutations that are single n-cycles. Lemma 4.2 (p. 8) proves the identity

  hamp(A) = (1/n) · [x₁⋯xₙ] Tr(D(x)A)ⁿ.

For a 0/1 matrix, hamp(A) is the number of directed Hamiltonian cycles. The same argument handles paths, which is what H(n) counts:

  2H(n) = [x₁⋯xₙ] 𝟙ᵀ(D(x)A)^{n−1}D(x)𝟙.

Compare the permanent: per A = [x₁⋯xₙ] ∏ᵢ (Ax)ᵢ, which counts all cycle covers. That difference is the point. The route in §7 goes through cycle covers and then has to show that covers with few cycles dominate (L2) and that cycles can be merged (L3), and L3 is where the arithmetic causes real trouble. The trace formula only ever sees single cycles, so neither step is needed.

**Computationally it doesn't help.**
- Algorithm 4.3 is O(n⁴2ⁿ) with polynomial space, so n = 75 is far out of reach. Your frontier DP is much better.
- The fixed-rank algorithm (4.5) doesn't apply: A_{G(n)} has essentially full rank.
- The random model's mean matrix pᵢⱼ = 1/(2√(i+j)) is a positive Hankel matrix that is numerically low-rank. Its Hamiltonian permanent is *exactly* the expected number of Hamiltonian cycles of the random model. But the rank needed grows with n, and the cost n^{O(r²)} rules this out.

**Theoretically it suggests a circle method for Hamiltonian cycles.** Write the coefficient as an integral over the n-torus:

  hamp(A) = (1/n) ∫_{𝕋ⁿ} Tr(D(r e^{iθ})A)ⁿ ∏ⱼ (rⱼ e^{iθⱼ})⁻¹ dθ/(2π)ⁿ.

Take rⱼ = dⱼ², where S = DAD is the Sinkhorn scaling. Then D(r)A is similar to S, which has spectral radius 1, so the integrand near θ = 0 is about (∏dⱼ²)⁻¹ · λ₁(θ)ⁿ e^{−iΣθⱼ}.
- **Major arc.** The integrand doesn't change along the diagonal θ → θ + c𝟙. On the complementary directions, a Gaussian approximation should give a factor n!/nⁿ · e^{o(n)}. The e^{o(n)} needs the log-determinant of the relevant quadratic form to be o(n), which holds when ‖S‖_F² = o(n), and for G(n) we have ‖S‖_F² = O(√n). The result is

  log hamp(A) ≈ −log n + log(n!/nⁿ) − 2Σ log dⱼ = log n! − (n/2) log n + Cn + o(n).

That is exactly the conjecture's main term, now for Hamiltonian cycles directly rather than for cycle covers. Sanity check on the complete graph, A = J − I: the formula gives about (n−1)!/e, while the truth is (n−1)!, so the error is an O(1) factor.
- **Minor arcs.** Away from the diagonal, cancellation has to make |Tr(D(e^{iθ})S)ⁿ| small. The danger points are θⱼ = 2πaj/q. Every closed walk v₁v₂⋯ with v_t + v_{t+1} = k_t² has Σv_t = ½Σk_t². So at those points the phases are Gauss-sum-like sums e^{πi(a/q)Σk_t²}. Their imperfect cancellation for small q is exactly the local factors ϱ_q. In other words, our "singular series" heuristic becomes a concrete minor-arc estimate.
- **The easy part is too weak.** Cauchy's bound alone (|coefficient| ≤ the maximum of the integrand on the torus) gives log hamp ≤ (n/2) log n + Cn. That is worse than Bregman, because it loses the factor eⁿ. All of the content is in the Gaussian and minor-arc analysis.

**Precedents and caveats.** Saddle-point analysis of torus integrals in n dimensions, with n → ∞ and a maximum-entropy saddle point, is the method of:
- Barvinok and Hartigan, counting contingency tables and graphs with a given degree sequence (Trans. AMS 2012; Random Structures Algorithms 2013);
- Isaev and McKay, cumulant expansions of such integrals (Random Structures Algorithms 2018).

These citations are from memory, so check them. Those results are mostly for dense matrices. Our degrees are about √n, which makes the Gaussian step plausible but the minor-arc bounds genuinely new. Controlling Tr(D(e^{iθ})S)ⁿ on the minor arcs is a spectral problem: λ₁(θ) has to drop by a margin ε for θ off the major arcs, uniformly in n. It is analytic number theory, but of a more standard kind than the residue-aware expansion needed for L3.

**A cheap test.** We have exact counts for n ≤ 74. The major-arc prediction with its explicit Gaussian correction, which uses the actual Sinkhorn scaling of G(n), predicts the O(1) residual in our data table directly. If the residuals match, that is good evidence the minor arcs contribute only e^{o(n)}. If they don't, the size of the mismatch measures the arithmetic correction.

I can work out the Gaussian factor, run that comparison, and if it
holds up add a short subsection to §7 presenting this as an
alternative to L2–L3.

Question
========
Work out the Gaussian factor and run the comparison. Add a subsection
if it holds up.

Answer
======
I'll start by deriving the prediction, then test it against your exact counts.

That first refinement is far off, so I'll try the natural alternative weighting before drawing conclusions:

Citation confirmed. Now the plan addendum and the module:

Confirmed: for n ≤ 30 the scaling degenerates, with some entries going to 0 and d to ∞, so A lacks total support. From n = 31 on it is well behaved. Now the subsection:

Checking two numbers I put in the text:

Both fixes are in. Committing to your repo:

The Gaussian factor did not hold up, but the zeroth-order version of Barvinok's approach did. A predictor built from the Sinkhorn scaling of each actual G(n) fits your exact counts much better than the constant-C formula. I added it as §7.6.

**An exact identity.** Rescale A to its doubly stochastic Sinkhorn form S = DAD. Then Barvinok's path identity becomes exactly

  2H(n) = n·(∏ d_j)⁻² · E[d_{X₁}d_{Xₙ}; X₁,…,Xₙ distinct],

where X is the stationary Markov chain with transition matrix S. Replacing the probability that the chain never revisits a vertex by its i.i.d. value n!/nⁿ, and decoupling the endpoints, gives the predictor

  Ĥ(n) = (n/2)·(n!/nⁿ)·(∏ d_j)⁻²·(mean d)².

Asymptotically this has the same constant C, but it uses the actual scaling of each G(n).

**What failed**
- **The Gaussian factor itself.** The visit counts are lattice variables with mean 1, so their local probabilities behave like Poisson (e⁻¹ each), not Gaussian ((2π)^{−1/2} each). The saddle-point approximation is therefore wrong at exponential order, by about 0.081n in the logarithm even for the complete graph.
- **First-order "loop" corrections.** I tried the pair-collision factor and the det′(I − S) factor. They shift log Ĥ by −23 to −29 and by −8 to −10, when the correction actually needed is about +2. At these sizes the degrees are only 2–7 and S has eigenvalues down to −0.95, so nothing here is a small perturbation.

**What held up**

| Residual of log H(n), 31 ≤ n ≤ 74 | Standard deviation | Range |
|---|---|---|
| Constant-C formula | 0.72 | [−2.7, 0.9] |
| Scaling predictor Ĥ(n) | 0.23 | [1.89, 3.11] |

The new residual is smooth: it moves by at most 0.6 between consecutive n, and usually by less than 0.15. The dips of the old residual near n = 40, 58–60 and 70 are explained entirely by the scaling vector of A_{G(n)}. What's left is a slowly varying offset of about 2, consistent with e^{o(n)}. For n ≤ 30 the scaling degenerates, because A_{G(n)} lacks total support there.

**The case against H(75) is now much stronger.** Against Ĥ its residual is +6.25, a jump of +4.3 from a curve that otherwise never moves more than 0.6 per step.

**What the subsection adds as an open problem.** Everything beyond Problem L1 now reduces to one statement, Problem L*: for this Markov chain, the log of the probability that X₁,…,Xₙ are all distinct is log(n!/nⁿ) + o(n). Together with L1, that would prove the conjecture for paths directly, without going through cycle covers. The data suggest the ratio is in fact e^{O(1)} in this range.

**Code and reference.** The new script is `hamiltonian/bounds/hamp_predictor.py`; it also writes the figure and evaluates the two failed corrections. Before adding it I described it in `doc/bounds_plan.md`. I added Barvinok, Math. Oper. Res. 21 (1996), 65–84 to the bibliography, checked against the publisher's record.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/sec_deterministic.tex
- doc/figs/predictor.pdf
- doc/bounds_plan.md
- hamiltonian/bounds/hamp_predictor.py

Question
========
The writeup of the paper refers to various files and programs. That
may be fine for someone whose looking at the whole repo. However, if
the paper is to be submitted for publication, that doesn't work.  I
know that some publications allow one to attach other relevant files,
but that always doesn't hold. Can you write a separate, necessarily
longer, version in which you discuss the data and algorithms (which
may be written in informative pseudocode) that you refer to in the
current paper?

Answer
======
I'll start by finding every place the current paper refers to files or programs.

Few references, all easy to replace. Most of the work is the new material. First I'll regenerate every data set the long version will tabulate, starting the slow random seed search in the background:

Now the glue arrangements I'll tabulate, the exhaustive t = 3 check, and the exhaustive seed statistics:

The random seed search has finished: k = 2 at n₀ = 45, 55, 63, 65 and 69, and 45 is still the best ratio. I have all the data now. First, the plan addendum:

Now the generator for Appendix C. It recomputes or checks every number it prints:

While that runs, I'll write Appendix B:

Two fixes: the position convention in the certificate algorithm, and a softer statement about the memory used for n = 75.

Appendix C generated with all its checks passing. Now I'll assemble the long version from the short one:

The hang was a LaTeX trap in the generated glue tables: a line break `\\` followed directly by `[` is read as an optional spacing argument. I'll fix the generator and patch the generated file:

A corrupted bookmark file left by the killed run; removing it:

It compiles: 26 pages. Two cleanups: one overfull line, and one character that forced a bitmap font (bad for a submission). I'll find both:

Two Type 3 font sources remain: the matplotlib figure, which I'll re-export with embedded TrueType fonts, and one bitmap font. Locating the latter:

Layout is reasonable. I'll inspect two pages closely:

Moves that span two lines lose their alignment. I'll fix the generator and regenerate Appendix C:

Good. Committing everything:

I've written the separate long version, `square_sum_bounds_long.tex` (26 pages). It doesn't mention a single file, program or module. The short version is unchanged apart from two small fixes noted below.

**What changed from the short version**
- Every reference to a file or program now points to an algorithm or a data table instead.
- The "Software" section is now "Computations". It is a table mapping each computational claim to the algorithm that produced it and the data that supports it.
- The abstract says the paper is self-contained.

**Appendix B: Algorithms.** Eleven procedures in pseudocode, divided into two kinds.
- **Exact, integer-only:**
  - the frontier dynamic program that counts paths;
  - the lift;
  - the glue search;
  - the search for moves, with a short proof that the greedy selection is optimal;
  - certificate verification, with the index bookkeeping for reversed segments;
  - the seed search;
  - the Bregman bound and the edge count, using exact degree and edge formulas.
- **Numerical, double precision:** the continuum Sinkhorn computation of C, the Sinkhorn scaling of G(n) with its Bethe value, and the scaling predictor. Their convergence residuals are reported, and the appendix states that they support evidence only, never a theorem.

**Appendix C: Data**
- The full table of H(n) for 15 ≤ n ≤ 75.
- Complete certificates: the three seed paths with each move's window, anchors, and old and new contents; a table of the lift checks for two levels; and four more glue arrangements (for the other endpoint pairs and t = 5, 7), each with all junction sums checked.
- Seed-search tables, with exhaustive values of k(n) for odd n ≤ 41.
- The numerical tables for C, edge counts, the Bregman and Bethe bounds, and both residuals for every n.

Every number in Appendix C was generated and checked by `hamiltonian/bounds/long_data.py`, not transcribed by hand. I described that script in `doc/bounds_plan.md` before writing it.

**Please check one passage.** The description of the counting DP (Algorithm 1, start of Appendix B) is a generic frontier/"mate" dynamic program in the style of Knuth's SIMPATH. Please make it match your actual implementation: the ordering heuristic, the state encoding, and how states are merged in parallel. Also check the sentence in C.1 about where the counts came from (and whether any were cross-checked against OEIS). Both spots carry a `%% CHECK` comment in the source. I gave the Knuth and Kawahara et al. references from my own knowledge, without checking them against the sources.

**Fixes made along the way**
- Fonts that journals reject:
  - Both versions: "Pósa" is now written as `P\'osa` instead of a raw accented character.
  - The predictor figure now embeds TrueType fonts instead of Type 3, which many journals reject.
  - Long version only: it now uses T1 fonts with Latin Modern, so the PDF has no bitmap fonts.
- The data generator now avoids a LaTeX trap: a line break followed by `[` hung the compilation.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds_long.tex
- doc/square_sum_bounds_long.pdf
- doc/app_algorithms.tex
- doc/app_data.tex
- doc/app_limits_long.tex
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- doc/figs/predictor.pdf
- doc/bounds_plan.md
- hamiltonian/bounds/long_data.py
- hamiltonian/bounds/hamp_predictor.py
- data/bounds/seed_search_exhaustive.txt
- data/bounds/seed_search_random.txt
- data/bounds/glue_other.json

Question
========
For the exact calculations I didn't use SIMPATH. At first I used the
package graphillion which implements a version of the SIMPATH
algorithm. On advice from the author, Minato, I determined a good
vertex order by implementating the exact pathwidth algorithm of
Coudert. I found that this was running out of storage at about n=56. I
then changed to using a dynamic programming algorithm based on
Held-Karp, but with using the exact pathwidth order. I found later
that this was laid out in
@article{pettersson2014enumerating,
  title={Enumerating hamiltonian cycles},
  author={Pettersson, Ville H},
  journal={The Electronic Journal of Combinatorics},
  pages={P4--7},
  year={2014}
}
I had to do a lot of work (with Claude) to optimize use of the storage
hierarchy, and use parallel processing.

Answer
======
Your repo has `doc/hampath_paper_full.tex`, which presumably documents the counting computation itself. I'll describe the algorithm from it rather than from my guess:

Now the bibliography and the provenance sentence in Appendix C:

The layout is fine apart from two comments that wrap awkwardly. Shortening them, then committing:

I've rewritten §B.1 and Algorithm 1 of the long version to describe the method you actually used. I based them on your engineering write-up, `doc/hampath_paper_full.tex`, rather than on my earlier guess.

**§B.1 now describes two stages**
- **Graphillion stage (n ≤ 56):** frontier-based zero-suppressed decision diagrams (the SIMPATH approach), using an optimal vertex-separation ordering as Minato advised. That ordering came from Coudert's integer-programming formulation solved exactly as a weighted MaxSAT. The text says this ran out of storage at about n = 56.
- **Dynamic programming stage:** a Held–Karp-type recursion restricted to a path decomposition along the same ordering, i.e. Pettersson's approach, which the text says you found afterwards. It gives the widths w = 11 at n = 57 and w = 13 at n = 59.

**Algorithm 1 is now vertex-by-vertex**, matching your implementation.
- The state encoding follows your write-up: each frontier vertex has status 0, −1 (interior) or a chain label, and there is a closed-chain counter c ∈ {0,1}. Labels are canonicalised, so there are at most Bell(w) patterns.
- The text explains why c is needed: without it, phantom states arise, and n = 15 gives 11 instead of 1.
- The edge sweep for each vertex covers all subsets X of its earlier neighbours at once and is fused with the eliminations that follow, as in your v4.
- An "ordering and engineering" paragraph covers the simulated-annealing refinement of the ordering, the packed 64-bit hash-table keys, and the 16 GB machine being enough for n ≤ 59.

**Please check this sentence.** I wrote that the runs up to n = 75 used a parallel version that partitions the state tables among worker processes, uses the storage hierarchy deliberately, and merges with deduplication at each step, on the 1 TB / 64-core machine. That is reconstructed from fragments of our earlier conversations, not from a document, and it carries a `%% CHECK` comment in the source. The paragraph also cites your engineering paper as "in preparation".

**Other changes**
- The C.1 sentence now says the values for n ≤ 56 were first obtained with Graphillion and that the dynamic program extended them to n = 75.
- The short version now has one sentence on how the counts were computed, citing Pettersson and Coudert.
- I removed the Kawahara et al. reference, which no longer applies, and added these:
  - Pettersson, Electron. J. Combin. 21(4) (2014), #P4.7. You gave the number as "P4--7"; I believe it is P4.7, so please confirm.
  - Coudert's report, Graphillion, Minato (1993), Kinnersley (1992), Bellman (1962) and Held–Karp (1962), with the details taken from your engineering paper's bibliography.
  - Your engineering paper.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/square_sum_bounds_long.tex
- doc/square_sum_bounds_long.pdf
- doc/app_algorithms.tex
- doc/app_data.tex
- doc/square_sum_bounds.tex
- doc/square_sum_bounds.pdf
- hamiltonian/bounds/long_data.py

Question
========
I've also reorganized: I put all the tex and pdf files in doc/Papers
. The engineering part also has an overview in doc/Talks/talk2.tex
. Also, I like to have all the references in a separated bibtex file.

Answer
======
I'll look at the new layout first.

Identical to my copies, so I'll work locally in the same layout. Extracting all entries from the long version, which contains every reference the short one uses:

Now the BibTeX file. It has the 54 existing entries plus one new one: Fagin et al. (1979) on extendible hashing, cited in the corrected engineering paragraph.

Now switching both papers to `\bibliography{square_sum}`, fixing the figure paths, and correcting the engineering paragraph from your talk:

Both compile cleanly. The two BibTeX warnings are just entries with no page numbers: an article-number journal and a paper I couldn't confirm pages for. Let me check how the reference list renders:

The references render correctly. Before committing I'll recheck that you haven't edited the files on your machine in the meantime:

Committed. Last, a check that both papers build on your machine in their new location:

Your two requests are done. Both papers now use a separate BibTeX file, `doc/Papers/square_sum.bib`, and build in their new location. I also corrected the description of the counting computation using your engineering talk.

**Separate bibliography.** `square_sum.bib` holds all 55 references and is shared by both versions, which now end with `\bibliographystyle{amsplain}` and `\bibliography{square_sum}`. Build each one as pdflatex, bibtex, pdflatex, pdflatex.
- Fifty-four entries are the existing ones. The new one is Fagin, Nievergelt, Pippenger and Strong (1979) on extendible hashing, cited in the corrected engineering paragraph.
- BibTeX gives two harmless warnings: Borgs et al. (2018, J. Mach. Learn. Res.) has an article number rather than pages, and I couldn't confirm the page numbers for Starr (2009).
- amsplain doesn't print the doi fields; they are still in the file if you switch to a style that does.

**Paths after your move**
- `\input{figs/gluing.tex}` in both papers and `figs/predictor.pdf` in `sec_deterministic.tex` now point to `../figs/`.
- The data generator `long_data.py` now writes `doc/Papers/app_data.tex`.
- I recorded the new layout in `doc/bounds_plan.md`.

**Engineering paragraph, rewritten from `talk2.tex`.** It now says:
- 64-bit state keys with 128-bit counts.
- At each step the work is merging a stream of (key, count) pairs into the next table, which is an extendible hash table, so it grows with the actual output.
- New pairs go first into a radix-sort buffer keyed by a hash prefix, so each bucket is loaded into cache once per flush rather than once per insertion.
- Buffer and bucket sizes are chosen from the machine's cache sizes, and freed slabs are returned to the OS explicitly.
- The headline example: n = 61, with width 14 and a peak of 620 million states, ran in 97 minutes in under 2 GB on an M3 Pro.

Your talk says nothing about the parallel version, so the paragraph only says the cases up to n = 75 were run with a parallel version on the 1 TB / 64-core machine. A `%% CHECK` comment marks where you could add one sentence on how that version splits the work.

**Build check.** I confirmed both papers build here, with no errors and no undefined references: 18 pages for the short version, 27 for the long one. On your machine the short version also builds cleanly. The long version stopped there only because the sandboxed Linux shell I use on your computer lacks the `algorithms`/`algorithmicx` packages. Those are standard in a full MacTeX install, so it should build for you, but I couldn't confirm that.

Your Papers and Talks folders now hold the papers and `talk1`/`talk2`, but my beamer talk is still in `doc/talk/`. Its paths, like `../figs/gluing.tex`, still work there if you want to move it.

Files are in ~/Programming/Combinatorics/hamiltonian:
- doc/Papers/square_sum.bib
- doc/Papers/square_sum_bounds.tex
- doc/Papers/square_sum_bounds.pdf
- doc/Papers/square_sum_bounds_long.tex
- doc/Papers/square_sum_bounds_long.pdf
- doc/Papers/app_algorithms.tex
- doc/Papers/sec_deterministic.tex
- doc/bounds_plan.md
- hamiltonian/bounds/long_data.py

Question
========
I should update talk2. It was written before I pushed the calculations
through n=75 (even though that calculation should be checked).  I see
that hampath_paper_full also isn't updated to reflect the
parallelism. You can see that implemented in the code in
hamiltonian/claude . The main idea is that the contributions to the
updated sum can be done in parallel. There was some effort to balance
the work as it isn't obvious from just looking at the subset how to
balance it. Can you look at the the various markdown files, and the
code in hamiltonian/claude to extract the algorithms?

Answer
======
I'll start by surveying the code and the notes.

The current code is `hamiltonian/claude/ham_dp_c.c` (138 KB, dated April 22). The session notes are inside `files.zip` archives in `doc/Claude/*`. I'll list which markdown files those contain:

The zip archives hold only code snapshots. The notes that mention parallelism are `doc/new_claude.md` and `doc/lower_bound.md`:

The `count_ham_paths_sm` backend (from line 1266 on) is the parallel code. I'll read it section by section, starting with its header comment and the parallel merge:

Note that runs are sorted by hash value, not by raw key, which is what makes the hash-range splitting balanced. Next, the work-stealing queue, run flushing, and the worker loop:

Shards here are static, `[i·chunk, (i+1)·chunk)`. Yet a work-stealing queue and `SM_STEAL_FACTOR` are defined, so I'll find where they're used:

The queue is defined but never called; the final code shards inputs statically. The session log should say what happened to it:

The work-stealing queue doesn't appear in the log's account of the final design. I'll check the older code snapshots for where it was actually used:

Before the C was split into its own file it was embedded in `ham_dp_c.py`, so the stealing may have been used in those earlier versions:

The queue is defined in every snapshot but never called. One final check across all the snapshots:

Overflow is detected, and the Python wrapper raises an error rather than returning a wrong number. I'll check for any unflagged u64 additions, and look at what the n = 75 log recorded:

There are 14 profile logs for n = 75. If several of them finished, comparing their results is a direct check on the suspect value:

I wrote up the parallel algorithm in `doc/parallel_dp_algorithms.md`. Your summary of the main idea is right. A source state together with a subset of the new vertex's back-edges gives at most one contribution to the next table. The only thing that couples different sources is adding up the counts for equal keys. So the code generates contributions in parallel, sorts them, and merges with dedup in parallel. No shared table is written during the parallel phases, and no counts are updated with atomics.

**The balancing.** It's simpler than it looks from the code. Every run, and the merged table itself, is sorted by `eh_hash(key)`, which scrambles the keys. So a contiguous slice of the table is effectively a random sample of states, and the static slices `[i·chunk, (i+1)·chunk)` get about the same mix of heavy and light states. The merge splits hash space using sampled splitters. Equal keys have equal hashes, so dedup stays exact inside each range.

**What the code and logs show:**
- **Balance at n = 75 (63 workers).** The slowest worker took 1.03–1.19× the mean time on the heavy steps, and up to 1.9× on the light steps, which cost little in total.
- **A balancing bug found along the way.** An earlier version sorted runs by raw key but split the merge in hash space, which left 5 of 6 merge threads idle. The fix was to sort everywhere by `eh_hash`.
- **The work-stealing queue is never used.** `SMWorkQueue`/`sm_wq_claim` appears in every snapshot but is never called, so the `steal_factor` setting has no effect.

**H(75) needs a recheck.** There is only one completed n = 75 run. It is also the first run where two untested limits are reached:
- The frontier width is 15, the most the 64-bit key can hold.
- The total exceeds 2⁶⁴. Per-state counts are u64 with an overflow flag, and totals are u128.

The document proposes cheap tests for both on small n with known counts. Without a big machine, those tests can check the code paths but can't independently confirm the H(75) value.

There are also two small discrepancies to settle before the papers and talk are updated:
- Your note says the machine had 1 TB, but `config/n75_linux.yaml` says 768 GB.
- Code comments say entries are 24 bytes; they have been 16 bytes since the count was changed from u128 to u64.

If the extraction looks right to you, the next step is to update
`talk2.tex` and `hampath_paper_full.tex` from it, and to fill the `%%
CHECK` sentence in `app_algorithms.tex`.

Question
========
The 768GB is correct. As you can see from the files in data/linux only
`profile_76log.txt` was a finished run. Previous attempts all aborted
because of running out of storage. I had to hand-tune the machine.yaml
file until I could get the run to finish. As you can see from the log
file, I used the sort/merge variant because that has the best
locality.  Everything you've noted looks correct.

Answer
======
Now I'll update the markdown note to match, then rebuild the long paper.

I've made the corrections in the long paper and in `doc/parallel_dp_algorithms.md`. There's no `profile_76log.txt` in `data/linux`, so I took you to mean `profile_75log.txt`, the one that ends with `ham_paths=652211775281872067084`.

- **Long paper, Appendix B.** The machine is now 768 GB and 64 cores. The `%% CHECK` comment is replaced by a short paragraph on the parallel sort/merge version. It covers how work is split across workers, why slices of a hash-ordered table balance the work, and the hash-range merge. It also says plainly that the n = 75 run is the only one to reach frontier width 15 and the only one whose total exceeds 2⁶⁴, and that it hasn't been repeated. The PDF is rebuilt at 27 pages.
- **The note.** It now says the n = 75 run used a hand-tuned `machine.yaml`. It also records what the other 13 n = 75 logs show. They are aborted attempts, and several reached steps with width 15 before running out of storage. Since none produced a total, they don't test whether the width-15 encoding is correct. Every completed run for n ≤ 74 has maximum width 14, so the cheap width-15 test on a small n is still the most useful check.

Next is updating `talk2.tex` and `hampath_paper_full.tex` along the
lines of section 7 of the note.

Question
========
Do the next step of updating `talk2.tex` and `hampath_paper_full.tex`

Answer
======
I'll start by reading both files' structure.

Now the new talk frames.

Talk is done. Now the paper sections.

I've updated both the talk and the paper, built them, and saved them back to your repo along with the bibliography.

The value for n = 75 looks wrong, not just untested. H(75)/H(74) ≈ 300, while H(n)/H(n−1) stays between 1.3 and 6.4 for every n from 62 to 74. That also matches the scaling predictor putting H(75) about 70 times lower. Both documents now call H(75) provisional, and give this jump as a reason along with it being the first run at frontier width 15 and the first total above 2⁶⁴. It's the first thing I would check.

**`talk2.tex`** (now 31 slides, up from 22):
- **New Part VI, "Going Parallel"** (6 slides):
  - why the two hash-table attempts failed;
  - a diagram of how workers generate contributions, sort them into runs and merge them;
  - workers, runs and the decision to keep runs in RAM or spill them to SSD, with the memory bound;
  - the parallel merge by hash range;
  - load balancing by storing tables in hash order, with the measured worker-time ratios and the raw-key bug;
  - correctness hazards (the `MADV_FREE` silent data loss, the 64-bit count guard) and which cross-checks passed.
- **Results and lessons:**
  - a table of H(61)–H(75) with run times on the 768 GB machine;
  - a "Lessons from Going Parallel" slide, which mentions your hand-tuning of `machine.yaml` and that only one of the 14 attempts at n = 75 finished.
- **Outline, subtitle and closing slide** now cover the parallel version.

**`hampath_paper_full.tex`** (now 18 pages):
- **Abstract, introduction and conclusion** now run to n = 74, with n = 75 provisional.
- **New section on extendible hashing** (the version that reached n = 61 on the laptop), summarising the material from the talk.
- **New section on the parallel sort–merge version:** earlier attempts, why contributions are independent, one step in detail, the merge by hash range, load balancing, safeguards and tuning.
- **Counts table** now covers n = 56–75, with a paragraph on n = 75 and the cheap checks that need no large machine.
- **Bibliography** is now in `square_sum.bib`. I added entries for Giscard–Rochet and htd. Four references the text never cites (Minato, Kinnersley, Bellman, Held–Karp) are kept in the list with `\nocite` so it doesn't shrink.

The paper still has Type 3 fonts and three overfull lines. Both were
there before my edits; switching to `lmodern`/T1 would fix the fonts.

Question
========
Fix the fonts

Answer
======
Your copy on disk is unchanged since my last write, so it is safe to overwrite.

The paper's fonts are fixed: I added `\usepackage[T1]{fontenc}` and `\usepackage{lmodern}`, and the PDF now embeds only Latin Modern Type 1 fonts. `talk2.pdf` had no Type 3 fonts, so I left it alone.

I also fixed the three overfull lines that were already there:
- I added break points in `apply_elim_seq` in the fused-sweep list.
- I narrowed the gap in the cost-function equation from `\qquad` to `\quad`.
- I set the cost-function history table in `\small`.

The paper still builds cleanly at 18 pages, and both the `.tex` and
the PDF are saved in `doc/Papers`.

Question
========
One peculiarity that I don't quite understand is why the run for n=74
took much less time than the runs for n=62 through n=73. There was
another user on the machine during all that time, so it might have
just been because we were fighting for resources.

Answer
======
Let me look at the logs before guessing.

All four n=74 runs did exactly the same work, which is informative. Let me compare their configurations.

The fast runs all date from after April 16, with the same 64 workers. Let me see what changed between April 13 and 16.

The "mlp" runs used the same ordering as the slow one (identical profile and identical work), so the ordering isn't the explanation. Let me compare a heavy step between the slow and fast n=74 runs.

The slow run's time went mostly into the introduce step, not into computing states. Let me confirm when the code changed, using the snapshots.

I've found the cause, and it also shows I got something wrong in the documents. Let me fix those before answering.

The n=75 run also used 64 workers (w0–w63), not 63 as I had written. I'll correct that too.

Competition from the other user doesn't explain it; the code changed. The runs for n = 62–73, and your first n = 74 run (3449 s), used the code of April 11–13. The three fast n = 74 runs (945, 957 and 1205 s) used the code from April 16 on. All four n = 74 runs did exactly the same work, about 1.31·10¹¹ state × subset combinations, so the comparison is like for like. Here is where the 2500 s went:

| | old run (Apr 13) | new run (Apr 16) |
|---|---|---|
| introduce | 1417 s | 12 s |
| merge | 1002 s | 240 s |
| flush | 581 s | 306 s |
| generating states | 345 s | 337 s |
| steps spilled to SSD | 3 | 0 |

- **Introduce.** The old code re-sorted the entire table by hash after every introduce, which took 40–50% of the run time for every n from 62 to 74. The sort was never needed: introducing a vertex never makes two keys equal, so nothing gets combined, and the workers don't need sorted input. Doing the introduce in place removed it.
- **Merge and flush.** Entries shrank from 24 to 16 bytes, so there is a third less data to move. As a result, the three heaviest steps (35, 49, 55) no longer spill to SSD. Step 35 alone went from 433 s to 56 s.
- **Generating states.** This is unchanged. It's the CPU-bound part, so it is where competition for the cores would show up most. In the April 17 run it is actually higher (496 s) and less evenly balanced across workers, which may be the other user.

Per unit of work, all the old runs take 21–28 ns and the new ones 7–9 ns. So n = 62–73 would presumably run about 3× faster with the current code.

This also showed that I had two things wrong in the documents, which I've now corrected and rebuilt:
- **The four n = 74 runs all used the same ordering.** I had written that they used different orderings. They check the code changes, not the ordering, so no n ≤ 74 has been checked across orderings either.
- **The n = 75 run used 64 workers, not 63.**

I also rewrote how the documents describe the in-place introduce. The
table ends up ordered by the hash of each previous key, not the new
one, which is still effectively random, so the load-balancing argument
holds. The talk's results table and the paper's counts table now show
3449 s for n = 74, so its time is comparable with n = 62–73, with a
note giving the 945 s from the later code. The paper also gives the
breakdown above.

Question
========
In `talk2.tex` it still mentions n=61 as a new record. This should
certainly be updated to at least n=74 (with an appropriate caveat
about the n=75 value).

Answer
======
The closing slide's wrapping is ugly; I'll fix it.

The talk now presents n = 74 as the record and calls n = 75 provisional:

- **The n = 61 slide** no longer says "New result … first time computed". The block is now headed "Laptop milestone": H(61) is the largest n done on the laptop, and the parallel sort–merge later took the exact counts to n = 74.
- **The results slide** is now titled "New Results: Exact to n = 74; n = 75 Provisional". It keeps the H(75) footnote and the "n = 75 needs a second run" box, which gives the ratio of about 300 and the one finished attempt out of 14.
- **The outline** now reads "Exact to n = 74" and "n = 75: provisional".
- **The closing slide** reads "n = 61 in 97 minutes on a laptop / exact counts to n = 74 on 64 cores / n = 75: one run, not yet confirmed".

The engineering paper already treated n = 74 as the extent and n = 75
as provisional, so it needed no change. The talk is still 31 slides;
the `.tex` and PDF are saved in `doc/Talks`.

Question
========
Look in the repo in ~/Programming/Combinatorics/kobayashi-pw . This
gives a new implementation of vertex separation/pathwidth that is much
more efficient than the MaxSat algorithm. It also generates a DAG
which encodes all of the possible minimal pathwidth orderings. It is
possible to run the exact optimization of the secondary cost function
over that DAG used by simulated annealing (see some of the markdown
files in its doc subdirectory). It would be useful if I could use the
functions from that repo in place of the MaxSat simulated annealing
precomputation. Can you work on that?

Answer
======
The DAG optimiser already exists in `orders.py`. Now the hamiltonian side: how orderings are produced and consumed.

SA actually uses `_sa_cost_fn` when one is loaded. Let me look at that model, since it's the one the n = 75 run optimised.

The pieces exist on both sides. Before writing the plan, I'll check the API and measure how the DAG route scales up to n = 75.

The connected shell is a small Linux VM and the `kpw` binaries are macOS builds, so I'll do the measurements in my own workspace instead.

DAG construction takes seconds. Now n = 71–75, where n = 75 has width 15:

n = 75 takes 3 s, against 1284 s for MaxSAT. Next, the Python V7 optimiser on these DAGs, checked against `_dp_cost` from your repo:

The V7 optimum matches your `_dp_cost` exactly. Now the larger n, in the background:

While that runs: what SA actually optimises when `sa_cost_params.json` is present.

All 19 orderings are recovered and reproduce the logged frontier sizes. Checking the V7 runs:

A notable result already. I'll get the actual work for each logged run, which is ground truth to test the cost models against.

For n = 57–60 the actual work is small enough to run the real DP here on both orderings. Staging the DP code:

Both orderings give the correct H(57). I'll queue n = 58–60 in the background, after the V7 optimisations finish.

The DP comparisons for n = 58–60 are still running. In the meantime I'll draft the design document.

Now the plan document, while n = 59–60 finish.

The n = 59 DAG run stopped at step 45 without an error message, which looks like the 7 GB container running out of memory. I'll see whether the SA run survives.

The prediction is badly miscalibrated (4.5·10⁶ predicted), but the ordering is genuinely good: 2.52·10⁸ actual work, 45% less than the SA ordering. Checking the count, then n = 58:

The n = 59 optimisation is slower: the work model produces Pareto fronts of hundreds of labels, unlike V7's single label. While it runs, I'll revise the plan around these results.

The n = 60 run was killed for running out of memory at step 42, after 3.4·10⁹ of work. I'll rerun with smaller worker buffers.

While n = 60 reruns, the revised plan:

Saving the plan and the experiment scripts to the repo:

I haven't changed any code yet. Following your preference, I've written a plan, `doc/kpw_ordering_plan.md`, backed by measurements and real DP runs. The DAG works well as a replacement for the pathwidth computation, but the measurements change which objective I'd optimise over it.

**Pathwidth and the DAG take seconds.** `kpw2 -c` builds the DAG of optimal orderings in 0.2–4 s for n = 57–75; at n = 75 it takes 3 s, against 2179 s for MaxSAT plus SA. Its pathwidth agrees with MaxSAT for every n from 57 to 75. The exact V7 optimum over the DAG matches `_dp_cost` to all printed digits. Loading the DAG and optimising it in Python adds 10–95 s.

**V7 is a poor objective.** I recovered the orderings actually used from the step logs; all 19 reproduce the logged frontiers. Then I ran the real DP on them and on the alternatives:

| n | SA ordering (logged) | V7 optimum on DAG | fitted-model optimum on DAG |
|---|---|---|---|
| 57 | 1 | 0.95 | **0.55** |
| 58 | 1 | 0.83 | **0.44** |
| 59 | 1 | > 1.19 | **0.65** |
| 60 | 1 | 1.14 | ran out of memory at step 43 |

Entries are total DP work relative to the SA ordering; lower is better. All completed runs give the correct H(n). The V7 run at n = 59 also ran out of memory, at step 45, after already doing 1.19× the SA ordering's total work.

- **Fitted model.** This is a least-squares fit of log(states_out/states_in) on 11 features of each step, from your 925 logged steps. It explains 88% of the per-step variance with each n held out. Predicted work fits the (a, e, k) form in `orders.py`, so it can be minimised exactly over the DAG. For each n I fitted it without that n's own run. Its optimum also roughly halves peak states at n = 58–59.
- **Its absolute predictions are off by 1–2 orders of magnitude.** It is only good for ranking orderings, and it knows nothing about memory: at n = 60 its ordering does less work through step 42, but then needed more memory than this 7 GB container has.
- **The MLP that SA currently optimises is unreliable.** It gave the ordering used for n = 75 the lowest predicted cost of all 19 runs, while that was by far the most expensive one. Its spill penalty never fires, because its predicted state counts are about 40× below the real peaks.

Everything above was tested only for n ≤ 60, on four graphs.

**The plan:**
- a new `ham_kpw.py` that builds and caches the DAG and returns exact optima;
- a new `work_model.py` with a script that fits the model from `profile_*.txt` logs;
- a `--ordering {maxsat,kpw,bfs}` option in `ham_count`, with options to polish the result with the existing SA or to rerank candidates by partial DP;
- tests;
- kobayashi-pw as an editable path dependency.

At n = 75 the DAG offers about 5.6·10³⁸ other optimal orderings, which makes the H(75) recheck easier to set up.

The experiment scripts and orderings are in `doc/kpw_plan/`. They hard-code paths on my machine, so they record what I ran rather than being ready to rerun.

Decisions for you:
1. Should the default objective be the fitted work model (my recommendation) or V7?
2. Should `--ordering` default to `kpw` now, or stay `maxsat` until you've compared at n ≥ 61 on a large machine?
3. Do you want a C optimiser added to kobayashi-pw? Exact optimisation under the fitted model takes 4–6 minutes per n in Python at n = 59–60, and likely longer at n = 75; in C it would be seconds.
4. Should the MLP annealing path stay behind `--ordering maxsat`, or
   be retired?
   
   
Question
========
All 4 are good. As far as 2 and 4, keep the old orderings available by
option for now. As far as the fitted work model that sounds good,
except that I notice that n=60 ran out of memory. Is there a, possibly
suboptimal, variant which uses less memory. Where is the memory use?
Is it another dynamic program? Orginally I thought that the DAG might
be like a BDD, in that the amount of memory necessary for optimization
was essentially the size of the DAG. Is this different?

Answer
======
Before answering, let me check two things: what step 43 of the n = 60 ordering looked like, and how much memory the DAG optimisation itself uses.

The counts at step 43 explain the failure. Now the optimiser's own memory, measured at n = 58 for both objectives:

The memory that ran out at n = 60 was the Hamiltonian-path counting DP (`ham_dp_c`), not the ordering optimisation. This container has only 7 GB.

**What the counting DP ran out on.** With the fitted ordering, step 43 starts from 64M states and adds a vertex with at least 3 back-edges. That is up to about 5·10⁸ raw contributions before deduplication, around 8 GB, so the step spills to disk and the run was killed. The V7 ordering got through a step almost as large at step 42 (62.6M states, 3 back-edges), but that step's output was only 27M states thanks to eliminations. So a step's memory depends on both its raw contributions and the size of its output, and the work objective penalises neither.

**The optimisation over the DAG is another dynamic program, and it is BDD-like up to the number of labels per node.** It is linear in the DAG, but each node stores a set of labels rather than one value:

- **V7 (and V2):** one label per node, so memory is essentially the DAG's size. At n = 58 the run used 95 MB after loading the DAG (45k nodes, 321k arcs) and 110 MB after optimising.
- **The fitted work model:** a label is the pair (cost so far, predicted state count). If one partial ordering is cheaper so far and another has fewer predicted states, both must be kept, because either can win later. That produced up to 366–905 labels per node, and 826 MB at n = 58 in Python. A C version would store 24 bytes per label instead of a Python object, roughly 30× less.

**Lower-memory variants.** I've added these to the plan as a new section, "3.4a Memory":

1. **Exact optimum under a memory cap (recommended).** Discard labels whose predicted per-step size exceeds a cap. Because the discard rule is monotone in the predicted state count, the answer is still the exact minimum work subject to the cap. It also prunes the labels that make the fronts large, so the optimiser uses less memory too. The model's absolute predictions are off by 1–2 orders of magnitude, so the cap should be relative:
   - first find the smallest achievable predicted peak B with a bottleneck pass over the DAG;
   - then allow r·B, set per machine with `--kpw-mem-slack r` (no cap by default).
2. **A spill penalty** in the cost, like your ext factor. It is also exact, but has the same calibration problem, so I'd add it only after refitting the model.
3. **Bounded labels** (`--kpw-max-labels L`), which `orders.optimize` already supports. The result may be suboptimal, the optimiser's memory is at most DAG size × L, and it reports whether truncation happened.

I'd skip the second greedy rule (`-g`) for this. It shrinks the DAG 2–6×, but your earlier measurements showed its orderings are noticeably worse.

With your decisions folded in (old orderings kept behind an option,
the C optimiser, the fitted model as default), the plan is ready to
implement. Should the memory cap go in from the start, or after a
first version without it?

Question
========
Run a first version without the memory cap.

Answer
======
I'll implement the first version: the kpw ordering path in `ham_count`, the fitted work model, caching, tests, and an end-to-end run. The optimiser stays in Python for now; the C optimiser is a separate change to kobayashi-pw. First, the repo layout:

I have what I need. Writing the fitted work model module first:

Now `ham_kpw.py`: building and caching the DAG, and the exact optima.

Now the `ham_count.py` changes:

Now fitting `work_model.json` from the Linux logs through the new CLI path:

Now the tests:

Square-sum graphs have too many orderings to enumerate, except for n ≤ 12. I'll enumerate on those plus small random graphs:

All pass; the six skips are the MaxSAT comparisons, because `separation` isn't installed here. I'll try installing it from GitHub:

All 50 tests pass. Now end-to-end runs through `ham_count`, starting with the old MaxSAT path to check it is unchanged:

Now n = 57 with the sort-merge backend, run twice to exercise the cache, plus the candidate-reranking option at n = 50:

The main path works, and the cached second run skips kpw. The candidate reranking crashed inside the existing `partial_dp_time_c`:

That's a pre-existing bug: `partial_dp_time_c` predates the cycle-count outputs added to the C function, so `--multi-start-validate` is broken for MaxSAT too. Let me see how the full count calls it:

Works. A quick check of `--kpw-polish` and of setting `ordering: kpw` in a config file:

Everything works end to end. Now `pyproject.toml`:

Adding an "Implemented" section to the plan:

The first version is written into your repo and working. `uv run count 57 --ordering kpw --sort-merge` gets its ordering from the kobayashi-pw DAG and the exact optimum of the fitted work model over it, with no MaxSAT and no annealing. Run `uv sync` first: `pyproject.toml` now has kobayashi-pw as an editable path dependency (`../kobayashi-pw`), and `uv.lock` needs updating.

All 50 new tests pass, including the pathwidth comparison against MaxSAT for n = 15–40. Every DP count I ran matched `data/b071983.txt`.

- **Speed:** at n = 57 the ordering takes 17.6 s, against 67 s for MaxSAT + SA in the old log. 16 s of it is the Python optimiser, which the C optimiser will remove.
- **Caching:** the DAG is saved in `data/dags/` the first time, so later runs on the same graph skip `kpw`.
- **Old orderings:** `--ordering maxsat` is still the default and behaves as before. `--ordering bfs` gives the BFS ordering, and `--no-pw` still works as an alias for it.

**What's new:**
- **`ham_kpw.py`** builds and caches the DAG and minimises the chosen cost over it: `work` (the default), `v7` or `v2`. Every ordering it returns is checked to be pathwidth-optimal.
- **`work_model.py`** holds the fitted model and a `fit-work-model` command for refitting from profile logs. It reads the ordering from each log's `vertex` column, skips logs that aren't G(n) runs, and uses each distinct ordering once. `work_model.json` is fitted on the 19 distinct Linux runs (n = 57–75). New runs made with kpw orderings can be added when you refit; that is the guard against the model being gamed.
- **New `ham_count` options:**
  - `--kpw-cost` and `--work-model` choose the cost;
  - `--kpw-bin`, `--kpw-threads`, `--dag-cache` and `--kpw-greedy2` control building the DAG;
  - `--kpw-max-labels L` bounds the optimiser's memory, at the risk of a suboptimal ordering;
  - `--kpw-polish` runs the old annealing starting from the DAG optimum;
  - `--kpw-candidates K` picks among several DAG orderings by a partial DP.

  The result line is unchanged, so anything that parses the logs still works.

**A bug I fixed along the way:** `partial_dp_time_c` in `ham_dp_c.py` was passing 12 arguments to a C function that has taken 14 since cycle counting was added. So `--multi-start-validate` has been raising a `TypeError` with the MaxSAT path too.

When `--kpw-candidates` ranks candidates, each one prints `sa_cost=0.000e+00`, because the existing ranking routine expects an annealing cost. The chosen candidate is named on the next line.

The C optimiser for kobayashi-pw is next. It's a change to that repo,
so I'll write its plan first.

Question
========

Answer
======

I'll start by reading the parts of kobayashi-pw the C optimiser has to reproduce exactly: the expansion routine (its order determines each block's step features) and the C programs' DAG and bitset code.

Now the Python side in kobayashi-pw: the shared work features, a matching log-linear model, and `optimize_file`, which runs `kopt`.

I wrote a garbled body for `optimize_file`: it runs `kopt` twice and passes `-q`, which suppresses the ordering. Rewriting it cleanly:

Compiles without warnings. Checking C against Python on the same DAG files for all three models:

Now `work_model.py` takes its features from kobayashi-pw, so `fit-work-model`, the Python optimiser and `kopt` all use one definition:

Updating the hamiltonian tests for the new handle and adding a C-vs-Python check:

Now a test file for kobayashi-pw itself:

All 16 kobayashi-pw tests pass, including the three new `kopt` tests against Python and brute-force enumeration. Now the Makefile, `.gitignore`, README and change notes:

The repo's active changelog is the root `CHANGES.md`, which you have uncommitted edits in. Rather than touch it, I'll put the `kopt` notes in a new `doc/kopt.md`:

Now the plan document's new section, including the extendible-hashing vs sort/merge answer:

The Makefile is marked protected for remote writes, so `make kopt` will need one rule added by hand. Let me check that the rest landed and builds on your machine's toolchain:

The C optimiser is written and tested, and `ham_count --ordering kpw` now uses it. At n = 75 the whole ordering step takes 11 s: 2.9 s for `kpw2` and 8.3 s for the optimiser, using 411 MB. The MaxSAT + annealing ordering took 2179 s. One thing is left for you: the remote tools couldn't write to the kobayashi-pw `Makefile`, so please add this rule to `src/C/Makefile` (and `kopt` to `all`):

```make
kopt: kopt.c
	$(CC) -O3 -march=native -Wall -Wextra -o $@ $< -lm
```

Then run `make kopt`. Without the binary, `ham_count` falls back to the Python optimiser, which takes minutes for n ≥ 59.

**What's new in kobayashi-pw** (`kopt.c` builds cleanly with gcc 11 on your connected machine):
- **`src/C/kopt.c`** runs the same exact optimisation as the Python version on a DAG file, for the V2, V7 and work models.
- **Agreement:** on n = 40–57 it returns exactly the same orderings as Python, for all three costs. It also matches brute-force enumeration of every DAG path on random graphs, with and without `-g`.
- **Speed:**

  | n | ordering time (kpw + kopt) | before |
  |---|---|---|
  | 57 | 0.4 s | 17.6 s with the Python optimiser |
  | 61 | 15.7 s (616 MB) | 930 s with MaxSAT + SA |
  | 75 | 11.3 s (411 MB) | 2179 s with MaxSAT + SA |

- **`orders.py`** now defines the work model's features in one place, so the fit, the Python optimiser and `kopt` all use the same definition. It also adds `optimize_file`, which runs `kopt`. The new `tests/test_kopt.py` and the existing tests all pass (16 in all).
- **Notes:** I put these in `doc/kopt.md` and a new README section, and left the root `CHANGES.md` alone because it has your uncommitted edits.

**Changes in the hamiltonian repo:**
- `ham_kpw` uses `kopt` automatically when it's built, and now reads only the DAG file's header instead of loading the whole DAG into Python.
- New options: `--kpw-python` forces the Python optimiser, and `--kopt-bin` gives an explicit path to the binary.
- All 59 tests pass, including a new one checking that the C and Python optimisers agree.

**Generating the model file:** as you found in the plan, the command is

```
uv run fit-work-model data/linux/profile_*.txt -o hamiltonian/claude/work_model.json
```

Any `ham_count` log with the per-step table works (`--profile` or `-v`). Logs from other graphs, and repeats of an ordering already seen, are skipped.

**Does the model depend on extendible hashing vs sort/merge? No.** It predicts how many states each step produces, and those states are determined by the graph and the ordering alone. Both backends build the same table, so logs from either backend or either machine are valid training data. The quantity being minimised, total work W = Σ states × 2^(back-edges), is the same for both.

What differs is how work turns into time and memory:
- **Extendible hashing:** time is roughly proportional to W, and memory to the table size.
- **Sort/merge:** time is also roughly proportional to W, but steps that spill to SSD cost 2–3× more.

So backend-specific behaviour belongs in the cost being minimised (a spill penalty for sort/merge, or a state cap for extendible hashing), not in the model. That is the memory-cap work deferred from this version.

Question
========
If I put kobayashi-pw on a public github and add it as a dependency
that way, how does the referring repo build the compiled programs? Is
there some other entry in kobayshi-pw that tells the installing
program how to run the Makefile?

Answer
======
Not automatically. Nothing in a `pyproject.toml` says "run this Makefile". The only hook an installer calls is the build backend named in `[build-system]`, and kobayashi-pw uses `uv_build`, which packages Python files and never runs a C compiler. Two consequences:

- **A git dependency gives you only the Python package.** uv builds a wheel from `src/kobayashi_pw` alone. `src/C` sits outside the package, so neither the sources nor any binaries would be installed.
- **It only works now because of the editable path install.** With `path = "../kobayashi-pw", editable = true`, `find_kpw` and `find_kopt` find the binaries next to your checkout, where you ran `make`.

There are three ways to make an installed copy have working programs.

1. **Compile on first use (my recommendation).** Ship the C sources inside the package and have `find_kpw`/`find_kopt` compile them with `cc` into a cache directory the first time they're needed. This is the pattern your DSL already uses, compiling generated C into `~/.cache/kobayashi_pw`.
   - It needs no build-backend change, works the same for git, path and PyPI installs, and compiles with `-march=native` on the machine that runs it. That suits the 64-core box.
   - It needs a C compiler wherever it runs.
   - The sources must be inside the installed package. You can keep them in `src/C` (your convention) if the build backend maps them into the wheel. I know hatchling can do that (`[tool.hatch.build.targets.wheel.force-include]`, e.g. `"src/C" = "kobayashi_pw/csrc"`). I'm not sure `uv_build` can, so that would need checking.

2. **Compile at install time.** Switch to a build backend that runs code while building the wheel:
   - a hatchling build hook (a `hatch_build.py` that runs `make`);
   - setuptools with a custom build step;
   - scikit-build-core (CMake) or meson-python.

   It installs the executables into the package directory. uv then compiles while building the wheel from the git source, which also needs a compiler there. The wheel becomes platform-specific, and if you ever upload wheels you'd have to drop `-march=native`.

3. **Prebuilt wheels.** Build per-platform wheels with cibuildwheel and publish them to PyPI. Users then need no compiler, but this only makes sense if you want it on PyPI, and it gives up `-march=native`.

Option 1 changes the least and fits how you already work. Its cost is
roughly 1–2 s of compilation on the first call per machine and binary,
with the cache keyed on a hash of the source and compiler flags. If
you'd like it, I'll write the plan first, covering the file layout,
cache location, invalidation, and how the hamiltonian repo's
dependency line would change.

Question
========
I like option 1: compile on first use. An interesting alternative is
to use the DSL in kobayashi-pw. Can you write the DAG optimization in
terms of that DSL, or do you need to add additional top-level specs in
the DSL design?

Answer
======
To answer that I need to read the DSL's design and code.

Not with the DSL as it stands. The move system is already there, but the objective, the engine and part of the IR would be new, so it needs additions to the design. I read `doc/dsl_design.md`, `dsl_milestone1.md` and the DSL code (`specs.py`, `problem.py`, `ir.py`, `eager.py`, `dsl_engine.h`) to check this.

**What already fits.** The DAG optimisation runs over exactly the move system that `specs.vertex_separation()` defines:
- the states are relevant sets;
- the moves are x followed by its closure;
- `apply` returns the full added block, as obligation O4 requires.

`kopt` recomputes exactly those arcs and blocks. So the spec itself (closure rules, moves, key) would not change.

**What is missing:**

1. **A different objective and a second engine.** The DSL compiles specs against one fixed engine, E, which minimises the largest step cost along a path. The DAG problem is a dynamic program over a fixed DAG with a path-dependent objective: a running cost plus a carried state count p, which needs a set of Pareto labels at each node. That is a second fixed engine (say `dsl_dagopt.h`, the same algorithm as `kopt.c`) with its own theorem:
   - when e = 0 (additive costs), one label per node suffices;
   - when e ≥ 0, the cost-to-go is nondecreasing in p, so keeping the Pareto labels is exact;
   - truncating labels gives a flagged, possibly suboptimal answer.

   The design already lists `output dag(complete, prune=co-reachable)`, `pareto(secondary)` and `k-best` as Layer-D outputs, but they are milestone-2 items. The DAG output isn't implemented in the DSL yet.

2. **A new top-level clause in Layer P**, something like
   ```
   secondary  step(T, v) = (a, e, k)   direction reverse   by pareto-monotone | additive
   ```
   - **Direction.** The cost is evaluated in the frontier-DP direction: T = V∖S is the placed prefix and the block is reversed. That is expressible with the complement, which the IR has.
   - **Derived arc value.** It would be a fold of (a, e, k) along the reversed block. This is the analogue of the derived arc cost, which today is the maximum of w along the block.
   - **Lemma library.** Two new rows: `additive` and `pareto-monotone` (the second with hypothesis e ≥ 0).

3. **IR extensions.** The IR has only Set, Int, Bool, Vertex and Seq types. The work model and V7 also need:
   - a real-number type with exp, log and powers;
   - a components primitive, such as `sum over components of G[A] of g(size)`, for the Bell-number term;
   - table constants (the Bell numbers) and integer-to-real casts.

   Everything else in the work model is set algebra the IR already has. For example, F(T) = T ∩ N(V∖T); n_back = |N(v) ∩ T ∩ F′|; e_bag = Σ_{u∈F′} |N(u) ∩ F′| / 2.

4. **Block order becomes part of the semantics.** For the bottleneck search, the order of closure additions within a block doesn't matter: closure steps never raise the cost, and the closed set is the same in any order. For secondary costs the order matters, because the features are computed step by step. The DSL's compiled closure may use a neighbour worklist, whose order differs from `core.expand`'s sweep, and that would give different blocks and a different optimum. The clean rule: when a `secondary` clause is present, closure is the sweep, as in eager mode, `core.expand` and `kopt`.

**What it would buy:**
- **Models become Python.** The work model, V7 and V2 would each be about 15 lines of spec, traced and compiled, instead of hand-written C in `kopt.c`. A refitted or reshaped model (new features, a memory penalty) would need no C changes.
- **Checking comes for free.** `check()` could compare the compiled and eager modes, and both against brute-force enumeration of DAG paths, the way `test_kopt.py` does now.
- **Compile-on-first-use is already built.** The DSL's JIT already compiles with a lock and atomic rename, caches the result, keys the cache on hashes of the IR and compiler, and handles W buckets. Option 1 for `kpw`/`kpw2`/`kopt` can reuse that machinery.

**The cost:** the milestone-2 DAG output, the real-number IR with the components primitive, the second engine and the two lemmas. `kopt` is effectively the hand-written reference that the generated code would have to match, in the way `kpw`/`kcw` served for milestone 1.

So the DAG optimisation is a modest extension of the DSL rather than
something it can express today. Since this changes the design, I'd
write it up first as an addendum to `dsl_design.md`, with the clause
syntax, the IR additions, the engine and its theorem, the block-order
rule, and the acceptance tests against `kopt`. Should I do that,
together with the plan for compile-on-first-use?

Question
========
Write up the design, and I'll look it over and tell you to proceed.

Answer
======
I'll check the JIT and IR details the design will build on, so the write-up refers to what is actually there.

I've written the design as `kobayashi-pw/doc/dsl_secondary_design.md`. Nothing is implemented yet.

**Part A: secondary costs in the DSL.**
- **New `secondary` clause.** The step model returns (a, e, k) from the placed prefix T and the vertex v. Its fold along each block is derived automatically, the way the bottleneck arc cost already is. Several named costs (V2, V7, work) can share one move system and one DAG.
- **New engine with an exactness theorem.** A fixed second engine runs `kopt`'s Pareto-label DP, alongside the existing bottleneck engine. Two new library lemmas cover it: `additive` and `pareto_monotone`, the second with hypotheses e ≥ 0 and e·k ≥ 0. A sign analysis on the expressions confirms both hypotheses for V2, V7 and the work model.
- **Block order is pinned.** Once a secondary cost is present, the order of vertices within a block affects the answer. So the closure must be the sweep used by `core.expand` and `kopt`, not the DSL's faster neighbour-worklist order.
- **IR additions:**
  - a real-number type with exp, log and powers;
  - constant tables (log Bell numbers);
  - a sum over connected components;
  - runtime parameters, so refitting `work_model.json` doesn't force a recompile.
- **The DAG itself.** The DSL engine gains a complete mode with backward pruning, which is the existing milestone-2 `output dag` item. It can also read the DAG files `kpw2` writes.
- **Acceptance:**
  - brute-force enumeration of all DAG paths for n ≤ 12;
  - compiled and eager modes agree;
  - identical orderings to `kopt` on the square-sum graphs n = 40–75;
  - within 1.3× of `kopt`'s time.

**Part B: compile on first use.**
- The C sources ship inside the package.
- A new `kobayashi_pw/native.py` compiles `kpw`, `kpw2`, `kopt` and the rest on demand, with `-march=native`. Binaries are cached under `$KPW_CACHE`, keyed on the source, flags and compiler, with locking. It reuses the DSL's existing JIT helpers.
- The word size W is chosen from n, which removes the n ≤ 128 limit of today's `kpw2` build.
- Every place that currently looks for binaries next to the source tree switches to `native.py`, in both kobayashi-pw and hamiltonian. Hamiltonian can then depend on kobayashi-pw from git.

I propose doing Part B first: it's small and independent, and it's what makes the git dependency work.

The document ends with three questions for you:
1. **Build backend.** Is switching to hatchling acceptable if `uv_build` can't include `src/C`? I'll check whether it can before changing anything. The alternative is moving the C sources under the package directory.
2. **Where the work-model spec lives.** I lean to keeping V2 and V7 in kobayashi-pw, where they already are, and putting the work model in hamiltonian.
3. **`kopt.c` after acceptance.** Keep it as the hand-written reference, or retire it?

Question
========
1: yes hatchling is good. 2: that sounds ok, since, in the future I
might use kobayashi-pw in other optimizations. 3: Keep it as a
hand-written reference. The last time I looked the hand-written kpw
was slightly better than the output of the DSL. If this is the case
with kopt we should keep it around to analyze it and see if we can
make the DSL output match it.

Answer
======
I'll record your three decisions in the design document so it stays the reference for implementation.

I've replaced the open questions at the end of `doc/dsl_secondary_design.md` with a "Decisions" section recording your three answers:

1. **Build backend:** hatchling, with `src/C` packaged inside the wheel as `kobayashi_pw/_csrc`.
2. **Where the models live:** V2 and V7 stay in kobayashi-pw. The work model's features, fit and spec stay in hamiltonian, which passes the coefficients to the DSL as runtime parameters. kobayashi-pw keeps only the general machinery, so it stays reusable for other optimisations.
3. **`kopt.c`** stays as the hand-written reference. I changed the speed acceptance test from a pass/fail threshold to a measurement. If the generated optimiser is slower than `kopt`, I'll profile both and write up the specific differences, with the code-generation changes that would close them, in `doc/dsl_codegen_perf.md` before the DSL path becomes the default in hamiltonian.

When you've finished looking it over and want me to proceed, I'll
start with Part B, compile-on-first-use, then Part A in the order
given in §B7.

Question
========
Do part B first, then part A.

Answer
======
Starting Part B. I need a complete, current copy of kobayashi-pw (you have uncommitted changes in several of the files involved), so I'll list what's there.

`kpw2` and `kopt` take `-DW`; the others have fixed sizes. Writing `native.py`:

Now the call sites: `orders_cli`, `orders` and the DSL's `jit.py`.

Now packaging, with hatchling and an explicit file list so stray binaries in `src/C` can't end up in the wheel:

`build.toml` at the root is an unused leftover holding the old `uv_build` stanza; I'll leave it and mention it. Now the tests: point the existing ones at `native.py`, and add `tests/test_native.py`.

All 63 kobayashi-pw tests pass, with no prebuilt binaries in `src/C`. Now the real test of Part B: build a wheel, install it into an empty virtual environment, and run from outside the source tree.

All 59 hamiltonian tests pass with binaries coming from `native.py`. Now the kobayashi-pw README, and a status note in the design document:

Copying Part B back. First a check that your hamiltonian files are still the versions I last wrote:

Part B is done and copied back. A short progress note before Part A, which is much larger:

**Part B (compile on first use) is done and copied back to both repos.**

- **What changed:**
  - kobayashi-pw now builds with hatchling, and the wheel carries the C sources as `kobayashi_pw/_csrc`;
  - the new `kobayashi_pw/native.py` compiles kpw, kpw2, kopt, kcw, bab and fullcount on first use, with `-march=native`, cached under `~/.cache/kobayashi_pw/bin`;
  - kpw2 and kopt get the word count W that n needs, so there is no n ≤ 128 limit;
  - `orders`, `orders_cli`, the DSL JIT and hamiltonian's `ham_kpw` all get their binaries from it;
  - there is a new `kobayashi-pw-build` command for compiling ahead of time.
- **Tests:** 63 kobayashi-pw tests (including the new `tests/test_native.py`) and 59 hamiltonian tests pass.
- **Wheel check:** I built a wheel, installed it into an empty virtual environment, and ran from outside the source tree. kpw (n = 63), kpw2 (n = 75), kopt and a DSL solve all compiled and ran from the packaged sources.
- **What you need to do:** run `uv sync` in kobayashi-pw, because the build backend changed. In hamiltonian the dependency is still the editable path; a pinned git line is ready, commented out, for when the repo is public.

Starting Part A now.

The IR traces as intended. Now eager evaluation of the new nodes:

Now the lemma library. Checking how lemmas are declared:

Now `Problem.secondary`/`param`/`table`, and the eager E2 with complete-mode search:

Now the eager engine: complete mode, E2, and the step evaluation shared by the fold and by whole-ordering evaluation.

Now the hampath V2/V7 models as DSL specs (they stay in kobayashi-pw), plus a reusable log-linear work form for hamiltonian:

Before the C side, checking the eager E2 against `orders.optimize` on small square-sum graphs, for all three costs:

The eager E2 matches `orders.optimize` exactly, including nontrivial Pareto fronts (up to 10 labels per node at n = 30). Now the compiled side. Here is the full engine loop I'm about to refactor:

The refactor keeps all 11 existing DSL tests passing. Now code generation for real expressions and the secondary functions:

Now the generated `dag_arcs`, the per-cost `sec_step_*`, and `sec_block`:

Now the E2 engine header, the C counterpart of the eager `dagopt` and of `kopt`:

Now the JIT side: include `dsl_dagopt.h` when secondary clauses are present, and a `run_dagopt` binding.

Identical orderings at every n so far, with costs equal to about 10⁻¹⁵, and the DSL total time is within about 10% of `kpw` + `kopt`. Continuing to n = 75:

Still identical to eager mode and to `kopt` (9 of 9 cases). Re-measuring the timings:

V7's density term goes through an integer `//` (e_bag = Σ … // 2), which the sign analysis didn't cover. Adding it:

The wheel-list test caught the new `dsl_dagopt.h` header, as intended. Adding it to the wheel:

All 81 kobayashi-pw tests pass. Now hamiltonian: the DSL path behind an option (`--kpw-engine dsl`), with `kopt` staying the default, as agreed.

Now a short section in the hamiltonian plan document, then copying everything back:

Checking that the files I last wrote are unchanged on your side before overwriting:

All match. Copying Part A back, with modification-time guards on the files I hadn't touched before:

Part A is finished, so both parts are done, Part B first as you asked. All the files are now in both repos on your machine. Nothing was rejected: the files you could have edited were only overwritten after checking they hadn't changed since I last wrote them. Run `uv sync` in kobayashi-pw to pick up the new C header. That header is `dsl_dagopt.h`, and it's now in the wheel's list of C sources.

**What Part A adds.** The DSL can now express secondary costs, i.e. the optimisation over the DAG of optimal orderings:
- **Declaring a cost:** `P.secondary(step, name, direction="reverse")` declares one, with `table()` and `param(name, size, nonneg)` as inputs to it.
- **Solving:** `solve(output="pareto", secondary=..., params=...)` runs a Pareto-label DP over the complete relevant-set table. It uses either the eager interpreter or generated C that is compiled on first use.
- **The work model:** `dsl/hampath.py` writes your V2, V7 and fitted log-linear model as DSL specs.
- **Exactness:** the lemma checker has two new checks, `additive` and `pareto_monotone`. `pareto_monotone` is the condition of Theorem E2 (e ≥ 0 and e·k ≥ 0). When it holds, a result marked `exact=True` is the proven optimum, unless the `max_labels` cap truncated the label sets, in which case `exact` is false.

**Correctness.** This was checked empirically on the cases tested, not proven in general:
- The eager DP agrees with brute force over every optimal path, across 180 (graph, cost) pairs.
- The compiled code agrees with eager, and both agree with `orders.optimize`.
- On G₄₀–G₇₅ the DSL picks exactly the same ordering as kopt, with costs equal to within about 1e‑15 relative.

**Speed.** The DSL version takes 0.69–1.02× kopt's time on the optimisation itself, and 0.66–1.02× of kpw `-c` plus kopt end to end. My first measurement had it 1.05–1.8× slower, but that was a mistake: I was counting the pruning of dead states as part of the DSL's optimisation, whereas kpw counts it under `-c`. The prefix-union codegen change I tried made no measurable difference. `dsl_codegen_perf.md` has the details. So unlike last time with kpw, the DSL output doesn't trail the hand-written code here; kopt stays as the reference anyway.

**In hamiltonian.** `ham_count --kpw-engine dsl` is available, and kopt is still the default. A new test checks that the DSL engine matches kopt at n=30, 40 and 50. An end-to-end run at n=57 with the DSL engine gave the correct count, and the ordering step took 0.39 s.

**Where it departs from the design** (listed in `dsl_secondary_design.md`):
- Only the reverse direction is implemented; `direction="forward"` raises `NotImplementedError`.
- The DSL has no k-best or sampling of near-optimal orderings. `--kpw-candidates` still goes through the `KPWDAG3` file.
- The greedy2 block order only matches kopt when the graph is treated as one component, so `_solve_pareto` doesn't split it into components.

Test status: 81 pass in kobayashi-pw and 68 in hamiltonian. I ran them in my copies here, not on your machine, so the suites should be run on your side after `uv sync`. Nothing has been committed to git, so the changes are ready for you to review and commit.

Files are in:
- **kobayashi-pw:**
  - `src/kobayashi_pw/dsl/`: `ir.py`, `eager.py`, `lemma.py`, `problem.py`, `codegen.py`, `jit.py`, new `hampath.py`
  - `src/C/`: `dsl_rt.h`, `dsl_engine.h`, new `dsl_dagopt.h`
  - `tests/test_dsl_secondary.py` (new)
  - `pyproject.toml`, `README.md`
  - `doc/dsl_codegen_perf.md`, `doc/dsl_secondary_design.md`
- **hamiltonian:**
  - `hamiltonian/claude/ham_kpw.py`, `ham_count.py`
  - `tests/test_kpw.py`
  - `doc/kpw_ordering_plan.md`, which gains a section 7
  
  
Question
========
The progam `ham_dp_c` uses the values in `machine.yaml` to optimize the
use of cache. However, `machine.yaml` does not have information about
the size of the cache lines, nor the set associativity of the various
Lx caches. Would taking account of this information help to make more
efficient use of memory? If so, can you work on changes which will
both gather that information (I understand that `sysctl` on the Mac
does not contain information about associcativity, but that must be
determined via experimentation) and use it in `ham_dp_c`. This may be
especially significant with respect to parallel threads so that they
don't "step on each other".

Answer
======
I'll start by reading how `ham_dp_c` currently uses `machine.yaml` and where its memory traffic goes. Then I'll write a design doc for you to review before I change any code.

Yes, in a few places, but these changes are not where most of the time goes at n=75. I've written the analysis and plan to `doc/cache_geometry_plan.md` in the hamiltonian repo. No code is changed yet.

**Your logs show where the time goes.** Breaking the instrumentation lines into phases:
- **Linux, n=75 (`profile_75log.txt`):**
  - **51.7% (3026 s of 5851 s) is spent in the per-worker `sm_merge_runs` loop.** In RAM mode it runs one worker after another on the main thread (around line 3033). The log already labels it `merge_runs(seq)`, and it accounts for the unexplained 60–70% of every large RAM-mode step.
  - Ext-mode steps already merge all runs in one parallel pass and don't have this gap.
  - Replacing it with one parallel merge over all the runs, which is what the ext path already does, should cut the total roughly 40–50%. That's an estimate from the phase table, not a measurement. Peak memory would be no higher than now.
- **M2 Pro, n=61:** the radix sort (the "flush" phase) is 31% of the time. That is where cache geometry genuinely pays.
- **Compute phase:** about 120 ns per subset evaluation at only about 2 GB/s across all threads. It is limited by the arithmetic, so cache geometry won't help it.

**Where the geometry matters:**
- **Associativity matters essentially only for L1.** L1 is indexed by virtual address bits inside the page, so power-of-two strides alias predictably there.
  - For L2 and L3, the index bits above the page come from the physical page number, which is effectively random with 4 KiB or 16 KiB pages. Layout can neither cause nor fix conflicts there unless you use huge pages. Zen 4's L3 and Apple's SLC are also hashed.
  - I'd still measure L2 associativity on the Mac, using minimal eviction sets (Vila–Köpf–Morales), which works despite the random mapping. But the result is mostly a sanity check, not a tuning knob.
- **Sharing matters more for threads stepping on each other.** Several buffer sizes assume each thread owns a whole cache. In fact the Apple L2 is shared by a whole cluster, the Zen 4 L3 is shared per CCD, and SMT siblings would share L1.
- **Existing false-sharing padding doesn't work.** The per-worker structs are allocated with `calloc`, which ignores their 64/128-byte alignment attribute.
- **Radix sort layout:** the current buffers start all 256 bucket heads in a single L1 set on the M3 at the start of every pass. I've proposed small, line-aligned buffers that fit in L1, which is conflict-free by construction. Add whole-line flushes that skip the read before a store, and sort in L2-sized chunks after a first partition pass. That cuts the memory round trips from 8 to 2–3.
- **Inconsistency:** `SMEntry` is 16 bytes, but `ham_dp_c.py` and `tune_params.py` assume 24 bytes. The default sizes are therefore off by 1.5×, and the tuner benchmarks a record of a different size from the one the DP uses.

The suggested order is:
1. the parallel merge;
2. the cheap fixes: alignment, per-thread cache shares, the 16-byte sizes;
3. a `cacheprobe.c` measurement tool plus new `machine.yaml` keys;
4. the radix-sort rework, only if a stand-alone benchmark shows ≥1.5×.

The tuning has to be run on your Mac and the Linux machine themselves. The Linux VM I can reach on your Mac reports no cache sizes, so it's only good for correctness tests.

Questions before I start:
- Can you send `lscpu` and `grep . /sys/devices/system/cpu/cpu0/cache/index*/*` from the Linux machine, and say whether SMT was on? The comment in `n75_linux.yaml` ("2 CCDs", 64 cores) doesn't add up for a Zen 4 part, since each CCD has 8 cores.
- Should `cacheprobe.c` go next to `ham_dp_c.c` (how this repo is organised) or in a new `src/C` (your usual layout)?
- Was the serial merge loop deliberate, for example to stay under a
  memory limit at some step?
  
Question
========
Look at data/linux_arch.txt

Answer
======
The Linux machine is laid out differently from what the configuration assumes. It has two EPYC 9124 sockets with 16 cores each and SMT 2. That is 32 physical cores and 64 logical CPUs, split across two NUMA nodes. I've added a new §0a and a NUMA item G to `doc/cache_geometry_plan.md` to cover this.

What this changes:

- **The 64 workers share cores.** `SM_NTHREADS: 64` is the logical CPU count, although the comment in `n75_linux.yaml` says it is physical cores. Each worker therefore shares its L1 (32 KiB, 8-way, 64 sets) and its L2 (1 MiB, 8-way) with its SMT sibling, e.g. cpus 0 and 32.
  - Each thread's real share is 16 KiB of L1, 512 KiB of L2 and 2 MiB of L3. An L3 is 16 MiB, shared by 4 cores (8 threads), and there are 8 of them.
- **The sibling-collision fix (B3) now applies.** Siblings share an L1 whose set index lies inside the 4 KiB page offset. Their radix buffers sit at the same page offsets, so their hot bucket heads compete for the same sets.
  - The fix is to offset odd siblings' buffers by 2 KiB. It only works fully if threads are pinned, so it is paired with G1.
  - The L1-resident sort buffers (C1) must also be sized to the 16 KiB share.
- **`SM_SLC_BYTES: 64 MiB` matches no cache on this machine.** In the parallel ext merge, each of the 64 merge threads gets 64 MiB of stream buffers against a real share of 2 MiB.
  - So in practice it sets the read-ahead size for the SSD/mmap runs, not a cache budget. That value may still be right for I/O, but it should be tuned under that name rather than derived from a cache size.
- **NUMA placement is now an item.** Nothing in `ham_dp_c.c` pins threads or places memory, so under first-touch a large fraction of DRAM traffic is probably remote. This is an inference I haven't measured.
  - The cheapest test needs no code: run around n=70 once under `numactl --interleave=all` and once under the default.
  - Run `SM_NTHREADS=32` against `64` in the same session. I'd expect the sweep to gain from SMT and the bandwidth-bound radix sort possibly to lose.
- **Associativity is now known from sysfs.** On this machine the probe tool only needs to check sysfs, not measure from scratch. The eviction-set measurement is still needed on the Mac.

None of this changes the top item. On that machine the serial per-worker merge is still about half of the n=75 run time, and parallelising it doesn't depend on the cache layout.

Shall I start there? The open questions are where `cacheprobe.c`
should live, and whether the serial merge loop was deliberate.

Question
========
Put cacheprobe.c in src/C. From what I remember the serial merge may
have been deliberate. At one point it was running out of memory. I
would think a better plan would be to adapt its parallelism to the
memory configuration.

Answer
======
I've rewritten section A of `doc/cache_geometry_plan.md` so the merge's parallelism is set by the memory available, and `cacheprobe.c` is now placed in `src/C`. No code has changed yet.

The serial loop's memory cost is clear from the code. Let R be the total size of all workers' sorted runs. Run one worker at a time, the peak is R plus the largest single worker's runs. Run all workers at once, it is about 2R, which is presumably the OOM you hit. The final merge after it already peaks near 2R unless the pairwise fallback takes over.

The plan has two steps:

- **A0: parallel inside each worker's merge, no extra memory.** `sm_merge_runs` already splits each worker's runs into 256 independent hash buckets. A0 merges those buckets with up to 64 threads, writing each into its upper-bound position in the output and then compacting. Workers stay one at a time, so the peak memory is exactly what it is today. This is the smallest change, and it should take most of the 51.7% the serial loop costs at n=75. That is an estimate, not yet measured.
- **A1: one global parallel merge that frees its input as it goes.** This replaces both merge stages with a single parallel merge over all the runs, the same algorithm the ext path already uses. Each thread hands back the input pages it has consumed (`madvise`), and output only becomes resident as it is written. The peak is then at most R plus the threads' unreleased input, versus about 2R now.
  - **How parallelism follows memory:** from the free memory at merge time, it picks the thread count and how often input is released so the unreleased amount fits in half the free memory. If even one thread won't fit, it falls back to A0. For example, 192 streams, 64 threads and a 256 KiB release step leave about 3 GiB unreleased.
  - **Follow-on gain:** because A1 lowers the peak, the RAM-or-SSD decision could keep some steps in RAM that now spill to SSD. I'd enable that only after A1 is validated.

Both steps log the predicted peak and the real peak RSS for every step, so the memory claim gets measured rather than assumed. I can run the correctness tests up to n=60, checking state counts, per-step checksums and final counts against the current code. The Linux timing run at about n=70 is yours.

Shall I go ahead with A0 and then A1, followed by the cheap fixes (B1,
B2, D) and `src/C/cacheprobe.c`?

Question
========
Do A0 then A1. Then B1, B2, D and src/C/cacheprobe.c

Answer
======
I've implemented A0, A1, B1, B2, D and `src/C/cacheprobe.c`, and all of them are now in the repo on your Mac. In every configuration I tried, each step's state table and the final count match the unmodified code exactly. The memory reduction is measured. I haven't been able to show a speed-up you can rely on, because I could only run on 2-core virtual machines. Nothing is committed to git.

- **A0:** each worker's merge now runs on all threads, split over up to 4096 hash buckets. Workers are still merged one at a time, so peak memory is unchanged.
- **A1:** a single parallel merge over all workers' runs that hands each input page back to the OS once it has been read. It picks its thread count and release size from the memory available, and falls back to A0 when even one thread won't fit.
  - At n=47 (4 M-entry cap, 4 threads), peak memory during the merge dropped from about 2R to about R, where R is the size of the runs being merged:

    | step | R | A0 peak | A1 peak |
    |---|---|---|---|
    | 33 | 0.23 GB | 0.71 GB | 0.45 GB |
    | 34 | 0.34 GB | 1.00 GB | 0.59 GB |
    | 35 | 0.39 GB | 1.07 GB | 0.63 GB |
    | 36 | 0.52 GB | 1.45 GB | 0.65 GB |

  - One change from the plan: each thread writes into its own chunks, and `nxt` is then allocated at its exact size and filled by a parallel copy. That avoids a large virtual reservation (no overcommit needed) and a serial compaction step.
- **B1:** per-thread state is padded to 128 bytes and actually allocated at 128-byte alignment. `calloc` had been ignoring the alignment attribute.
- **B2:** the default `SM_RBUF_SIZE` and `SM_BB_BUF` now use each thread's share of L2 and L1, taking SMT siblings and the Apple cluster L2 into account. Values in `machine.yaml` still override them.
  - Correction to my earlier note: the `SM_BB_BUF` formula was right except that it used the whole L1, not the thread's share. Its P is the number of streams one merge reads, not the number of threads sharing L1.
- **D:** the 24→16-byte entry size is fixed in `ham_dp_c.py` and `tune_params.py`, including the tuner's benchmark struct. macOS cache sizes now come from the P-core (`perflevel0`) keys.
- **`cacheprobe.c`:** `tune_params.py` runs it when writing `machine.yaml`, or alone with `--probe-only`, and it fills new informational `_cache` keys.
  - L1 matched sysfs exactly in the cloud VM.
  - The coherence-granularity and L2-associativity measurements fail in virtual machines. The probe then reports `null` rather than a guess.
  - In the Linux VM on your Mac the L1 result varied from run to run, so treat any VM numbers as untrustworthy. None of these measurements has been tested on real hardware.

Things you should know before running it:
- Merge timings, on 2 vCPUs only: at n=47 the per-worker stage went from 16.4 s to 9.4 s with A0, and A1's single merge took 11.5 s against 20.1 s for the old two stages. The real test is the 32-core Linux machine, where the serial stage was 52% of the n=75 run.
- On Linux the file now defines `_DEFAULT_SOURCE` so that `madvise` is actually available. As a side effect, an existing `MADV_FREE` call in the hash-table (EH) path, which had been silently compiled out on Linux, now runs.
- I left the RAM-or-SSD decision (`sm_should_use_ext`) at its old 2× budget. Lowering it to A1's bound should keep more steps in RAM, but I'd do that only after you've validated A1 on the Linux machine.
- `count_hamiltonian_paths_sm` gained a `ram_bytes=` argument so the new test doesn't depend on the host's RAM. The test also passes on the aarch64 Linux VM.
- The new environment switches (`HAM_SM_CKSUM`, `HAM_SM_MERGE`, `HAM_SM_MERGE_BUDGET`) are for testing and change nothing by default.

To check on your machines:
1. Run `uv run pytest tests/test_sm_merge.py`.
2. Run `uv run python -m hamiltonian.claude.tune_params --probe-only --output hamiltonian/claude/machine.yaml` natively on the Mac and on the Linux machine.
3. Do an n≈70 run on the Linux machine with `instrument: true`. The new `[inst] ram_merge:` lines show the chosen thread count and release size, plus the predicted and measured peak for each step. Setting `HAM_SM_MERGE=a0` gives an A/B comparison against A0.

Section 6 of `cache_geometry_plan.md` has the full details.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.c`
- `hamiltonian/claude/ham_dp_c.py`
- `hamiltonian/claude/tune_params.py`
- `src/C/cacheprobe.c`
- `tests/test_sm_merge.py`
- `doc/cache_geometry_plan.md`

Question
========
I ran tune_params on the linux machine and ran n=69 with the generated
machine.yaml. It now took 410.119 seconds for n=69.

Answer
======
That's a large gain: the only earlier n=69 run on that machine took 1465 s of DP time. But the logs I have can't say how much of the 3.6× comes from the new merge code.

That earlier run is `data/linux/profile_69linux.txt`, from April 12. It differs from today's run in three ways besides the code changes:

- **Ordering.** April used the MaxSAT ordering (pathwidth 14, profile 805). Your recent runs use the kpw work-model ordering, which by itself could account for a large factor.
- **Parameters.** The `machine.yaml` that tune_params just generated is different from the hand-tuned one.
- **Code.** Besides A0/A1/B1/B2, the code has changed since April 12. The n=75 log already shows a different instrumentation layout.

A0 probably did nothing on this run. In April every worker produced a single run at every step, so the serial per-worker merge it parallelises had no work to do. A1 replaces the final merge, which was only 15% of that run. Much of the gap was in time the April instrumentation doesn't attribute: about half of each large step.

Two things would settle it:

1. **The new log and the generated `machine.yaml`** (drop them in `data/linux/`). From the `[inst]` lines I can split the 410 s by phase and compare with April step by step. The new `ram_merge:` lines also show the thread count, release size and predicted vs. measured peak memory on the real machine. Please also confirm the count came out as 6,697,388,275,608,246.
2. **One A/B run.** Same ordering, same `machine.yaml`, with
   `HAM_SM_MERGE=a0`. When each worker has a single run, the `a0` path
   is exactly the old merge, so the difference isolates A1. If you
   also want the tuning effect, run the old hand-tuned yaml with the
   default merge.
   
Question
========
You can find `new_74_sm_new.txt linux.yaml new_69_sm_new.txt
linux_work_model.json` in `data/linux` I didn't run them
instrumented. Notice that 74 now dies at the very last step because of
overflow 64 bits.

Answer
======
The overflow looks real, and the run already contains a cheap check of that. I've written up a diagnosis and a proposed fix in `doc/sm_overflow_plan.md`; nothing is implemented yet.

**Why it overflows.** Each state's count is stored as a 64-bit integer, and the comment saying that is safe for n ≤ ~110 is wrong. It reasons from the final answer. But a state's count is the number of partial path systems on the vertices processed so far, and H(n) doesn't bound that. Most of those partial systems are discarded only in the final eliminations.

**Why it shows up now.** The kpw ordering narrows the tail of the run a lot:

| step | states, kpw order (new run) | states, MaxSAT order (April) |
|---|---|---|
| 71 | 4,492 | 431,514 |
| 72 | 57 | 245 |

The same total count is packed into 4× fewer states at step 72, so each state's count is about 4× larger. H(74) ≈ 2.18·10¹⁸ is already within a factor of 8.5 of 2⁶⁴, so that is enough to wrap.

**Why I don't think the new merge caused it.** The new merge never changes a count: in every test the per-step checksums, including the sum of all counts, matched the old code. Overflow is detected in the same place as before. The check only runs after the last step, so "dies at the very last step" means "is noticed then". The wrap itself was probably at steps 71–72.

**The run is not wasted.** The DP only ever adds counts, so with wrapping arithmetic everything it computes is exact modulo 2⁶⁴. Your run computed H(74) mod 2⁶⁴, and the Python code throws that away when it raises the error. If that residue equals 2,176,025,661,130,535,741 (the earlier H(74), which is below 2⁶⁴), it confirms both that the wrap is genuine and that the new merge code is correct.

**What I propose:**
1. On overflow, report the residue mod 2⁶⁴ and the first step at which a count wrapped, instead of discarding the result.
2. For exact results without wider entries, rerun with all counts reduced modulo the prime 2⁶¹−1 and combine the two residues by the Chinese remainder theorem.
   - This leaves memory and speed per step unchanged, but costs a second run when the first one wrapped.
   - It is exact only if X < 2⁶⁴·(2⁶¹−1) ≈ 2¹²⁵. I have no useful bound proving that; simple degree-product bounds for these graphs come out around 2²⁷⁰.
   - So this needs your call: add a third modulus (≈2¹⁸⁶, still unproven but very comfortable, since H(75) ≈ 2⁶⁹), or certify X with a double-precision lane whose error can be rigorously bounded (more memory, or a third run).
3. I'm not proposing 128-bit counts. They cost 1.5× memory and bandwidth on every step, and memory is what limits n ≥ 75.
4. Separately, `tune_params.py` writes YAML aliases (`*id001`) into `machine.yaml`. They're harmless, but I'd turn them off.

On speed, only totals are comparable, because the ordering, parameters and code all changed at once: n=69 took 410 s against 1465 s in April, and the n=74 DP took 733 s against the best April run's 945 s.

Shall I implement 1, 2 and 4, and which way do you want the 2¹²⁵
hypothesis handled?

Question
========
Do 1 2 and 4. The Chinese Remainder sounds like a good idea.  It's too
bad that the overflow happened at the very last step. Didn't we work
out a rigorous upper bound, or is that too loose?

Answer
======
Yes, we did work one out: the Brégman–Minc bound in `hamiltonian/bounds/bregman.py`. It is too loose to estimate H(n), but tight enough to make the CRT rigorous. Items 1, 2 and 4 are done, and the tests pass both here and on the aarch64 Linux VM.

**Why the bound is enough.** For n = 74 it gives about 2^114, while H(74) is about 2^61. The CRT only needs a modulus above the bound. The 64-bit run plus one prime, 2⁶¹−1, gives a modulus of about 2^125. That certifies every n up to 79; two primes reach about n = 104. The code computes the bound from the graph's degrees and uses the fewest primes that clear it, with a one-bit margin. It also asserts that the result is below the bound.

**The overflow at the last step should now be cheap to recover.** While the DP runs, it keeps a copy of the most recent state table that fits in min(1 GiB, RAM/64), until the first wrap. Any copy taken at or before the wrap step still has exact counts. So after the normal run, only the steps from that copy onward are rerun mod the prime. At n = 74 those last steps have between about 10⁴ and 10⁷ states, so the extra work should be seconds rather than another 733 s. That's an estimate, since I don't know your exact wrap step. If a wrap ever happens at a step too big to copy, the whole DP is rerun once per prime instead. Either way, stderr gets a one-line note saying what was done.

**What changed:**
- **Item 1:** `--on-overflow residue` stops with an `SMOverflow` exception that carries the count mod 2⁶⁴ and the first step that wrapped. `crt`, the default, recovers the exact count.
- **Item 2:** the exact recovery above. The cycle count gets the same treatment.
- **Item 4:** the wrong "safe for n ≤ ~110" comment is replaced, and `tune_params.py` no longer writes `*id001` aliases into `machine.yaml`.
- **A bug fix:** the overflow flag was never reset, so in a run over several n, every n after the first overflow would have been reported as overflowed.
- **Checks:** the step-by-step state tables are bit-identical to the previous code at n = 45 and 47. The new tests force early wraps by pretending counts are 12, 16 or 20 bits wide at n = 41. They check exact paths and cycles by both routes, the residue mode, combining three moduli, and the SSD-spill path.

The memory cost is the saved copy, at most 1 GiB, plus one copy per small step. Simply rerunning your n = 74 job should give the exact count. Expect 2,176,025,661,130,535,741, and the stderr note will report where the wrap happened.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.c`
- `hamiltonian/claude/ham_dp_c.py`
- `hamiltonian/claude/ham_count.py`
- `hamiltonian/claude/tune_params.py`
- `tests/test_sm_crt.py`
- `doc/sm_overflow_plan.md`

Question
========
Look at `data/linux/new_74_sm_new_instrumented.txt`

Answer
======
The instrumented run gave the right answer in 684.6 s. Every step stayed in RAM; none spilled to SSD.

**Correction:** the counts first wrapped at step 68, not the last step. The message only prints at the end. That's when the table had 48 M states. Its saved copy was 0.77 GB, under the 1 GiB limit, so only steps 68–73 were replayed mod 2⁶¹−1, which took 5.2 s (0.8% of the run).

**Where the time went, against the best April run.** The April run is `profile_74new.txt` (MaxSAT ordering, old code). Compute and flush are summed per-step maxima across the 64 workers.

| | April | now | per unit of work |
|---|---|---|---|
| total DP | 950 s | 679 s | |
| work W = Σ states_in · 2^n_back | 131.4 G | 108.5 G | ordering: −17% |
| compute (sweep) | 496 s | 295 s | 242 → 174 ns per subset·thread (−28%) |
| flush (radix sort) | 289 s | 198 s | 364 → 258 ns per raw entry·thread (−29%) |
| final merge | 237 s | 118 s | 4.65 → 2.40 ns per raw entry (−48%) |
| unattributed | ~0 | 67 s | |

How I read it:
- **Ordering.** The kpw work ordering cuts the work by 17% (raw output is about the same, 49 G against 51 G entries).
- **Merge.** A1 roughly halves the merge cost per entry. It is the only change aimed at that phase, but I can't separate it cleanly from other differences. In April every worker made a single run, so the serial per-worker merge (A0's target) cost nothing in either run. The gain is in the final merge and in how its output is allocated.
- **Compute and flush.** Both got about 28% faster per unit of work, and none of my changes touch them. Likely causes:
  - the smaller worker buffer that tune_params chose (32 M entries against, I believe, the 128 M in `n75_linux.yaml`), which means fewer page faults on large freshly allocated buffers;
  - the other user who was on the machine in April.

  I can't tell these apart from these two logs.

**Memory.** The merge's peak was at most 56 GB (step 48) against a 752 GB budget. With that much headroom, A1 chose the largest release granule, 64 MB. That is bigger than each thread's slice of a run (about 5 MB), so it never released input early. The peak was therefore about R + the output, roughly 1.3 R. That's the intended behaviour: it only trades speed for memory when memory is tight. The predicted peak of about 2R is a deliberately loose upper bound. A1 will only really be exercised at n = 75.

**What's left.** Compute is 43% of the time and is limited by arithmetic, not memory. Flush is 29% and is the radix sort, which the C redesign in the plan targets. Two cheap experiments would settle the attribution:
1. Same kpw ordering and same new `machine.yaml`, but with `HAM_SM_MERGE=a0`. That reproduces the old merge path and isolates A1.
2. Same ordering, but with the old hand-tuned yaml. That isolates the tuning effect on compute and flush.

The instrumentation line now prints `n_runs=0` under A1, because the
runs are freed before the line is printed. I'll fix that with whatever
comes next.

Question
========
I'm running n=75 now with the new code. It just finished step 43 in
709 seconds up until then.

Answer
======
That's a big improvement. The April n = 75 run (`profile_75log.txt`, MaxSAT ordering) had taken 1,929 s by the end of step 43, so the new code is 2.7× faster to that point.

Step 43 doesn't mark the same amount of work in the two runs, though, because the orderings differ. In April, step 43 was only 33% of the way through the 5,851 s total. The run peaked at 3.8 G states at step 41, and the expensive steps ran from about 37 to 62. Most of the cost, including the RAM steps where the serial merge took about half the time, came after step 43. So I wouldn't extrapolate the total from this yet.

Two things to look for when it finishes:

- **Memory.** In the `[inst] ram_merge:` lines, compare `hwm` with `R` and `budget` on the large steps. At n = 74 A1 never needed to release input, because memory was ample. n = 75 is where the release granule G should shrink, and where the measured peak would show whether A1 stays near R.
- **Overflow.** A wrap is very likely, since H(75) ≈ 6.5·10²⁰ > 2⁶⁴. One prime still certifies it: the Brégman bound is 2^116.3, below the 2^125 modulus. It will be cheap only if the first wrap happens at a step small enough to fit the 1 GiB snapshot (64 M states). Otherwise you'll see "full reruns" in the stderr note, which would double the run time.

If that full rerun would be unwelcome, the snapshot limit can be
raised with `crt_snap_bytes`. For example, 32 GB covers about 2 G
states; RAM is not binding at these sizes. It can't be changed on the
run already in progress, but you can still compare against the April
step table now if you send me the output so far.

Question
========
Look at `data/linux/new_75_sm_new.txt` for the partial run up until
now.

Answer
======
Up to step 44 the run looks good: 980 s against 2,190 s for the April run at the same step. That isn't a like-for-like comparison, because the kpw ordering produces bigger tables. The peak so far is 7.15 G states at step 44, against April's 3.8 G peak for the whole run.

**Breakdown so far.** Of the 980 s, compute is 36%, flush 20% and merge 35%. 97 s is not attributed to any phase. The four steps that spilled to SSD (40, 41, 42 and 44) account for 694 s, or 71%.

**A1 under real memory pressure (step 43).** This is the first step where A1 had to adapt:
- R = 135 GB of runs; it picked a 31 MB release granule and the predicted peak was 272 GB.
- The measured peak was 231 GB, about R plus the output, against a 752 GB budget.
- It still released nothing early. With K = 320 runs, each thread's slice of a run is about 6.6 MB, smaller than the 31 MB granule, so release only happens when a thread finishes. That is consistent with the bound, and memory was nowhere near binding.
- The merge took 18.4 s plus 13.5 s of copy, for 9.1 G raw entries.

**The SSD spills look unnecessary.** The RAM-or-SSD test, `sm_should_use_ext`, decides before the sweep and assumes three things:
- every one of the 2^n_back subsets of back edges is valid;
- every worker fills a whole number of buffers;
- the merge needs 2 × raw.

The actual raw output is about a third of its estimate. For step 40 it estimates 412 GB of runs and an 824 GB merge, so it goes to SSD. What was really needed:

| step | states_in | raw (actual) | RAM path peak: max(sweep, A1 merge) | decision |
|---|---|---|---|---|
| 40 | 3.09 G | 8.5 G (136 GB) | ≈ 248 GB | SSD |
| 41 | 3.88 G | 9.7 G (156 GB) | ≈ 282 GB | SSD |
| 42 | 5.33 G | 7.3 G (117 GB) | ≈ 267 GB | SSD |
| 44 | 6.67 G | 19.4 G (310 GB) | ≈ 481 GB | SSD |

Here the sweep peak is the input table plus 64 GB of worker buffers plus the runs, and the merge peak is about R + N. Every one of these would have fit in 752 GB.

Judging by step 43, which stayed in RAM and took 83 s for 9.1 G raw entries, these four steps would have taken roughly 70–90 s each (step 44 around 170 s) instead of 115–271 s. That would have saved something like 300–350 s already, with more of these steps still to come. This is an extrapolation from one step, not a measurement.

**What I'd propose next:** decide during the sweep, not before it. Every run starts in RAM. A shared counter tracks the bytes of RAM runs, and once a run would push the predicted A1 peak past the budget, that worker writes its remaining runs to SSD.
- The merge then reads a mix of RAM and SSD runs. A1's merge already works on any array it can point to, and the SSD runs are memory-mapped, so it needs only a small generalisation.
- It cannot run out of memory, because it is driven by measured sizes rather than an estimate, and it only spills when memory is genuinely short.
- A step-level estimate based on the previous step's measured growth would be simpler, but it isn't safe: growth varies a lot from step to step.

**About the CRT.** With 7 G states in the middle of the run, the first wrap is likely to come at a step much larger than the 1 GiB snapshot (64 M states). If so, recovery will be a full rerun mod 2⁶¹−1, which roughly doubles the time. On this machine `crt_snap_bytes` could safely be tens of GB. For future runs I'd add a `ham_count` option for it, or raise the default to RAM/16.

Shall I write the design for the in-sweep spill decision, plus the
snapshot option, before implementing?

Question
========
Do the design for in-sweep spill plus snapshot. Right now n=75 just
finished step 49 in time 1723 seconds.

I've written the design to `doc/sm_spill_snapshot_design.md`; nothing is implemented yet. Step 49 at 1,723 s compares with 3,434 s for April's run, about 2× faster at that point.

First, a correction: the "ext" steps never went to SSD. The ext store is anonymous memory, so RAM, or swap if the machine has any; it only falls back to a disk temp file if that memory can't be reserved. What makes ext steps slow is their older merge: about 6–7 ns per raw entry, against 3.5 ns for A1. My conclusion stands, though. Steps 40–44 took the slow path because an estimate made before the sweep was 3× too pessimistic.

**The design:**
1. **One run layout, decided while the sweep runs.** A shared counter tracks the bytes of runs held in RAM. When a worker flushes a run, it keeps it in RAM if the step still fits: input table + worker buffers + snapshot + 4 GiB reserve + the smallest merge plan. Otherwise it writes that one run to real disk. This rule bounds memory by construction, with no estimate of the step's output. The old pre-sweep decision (`sm_should_use_ext`) is retired; the old ext merge stays for one release behind `HAM_SM_LAYOUT=ext` for comparison.
2. **Real disk spill.** Each worker gets one deleted-on-open file in `--spill-dir` (default `$TMPDIR`). A1 learns to read buffered file streams alongside RAM streams, and the page cache is dropped after each read. Spilling happens only when RAM is genuinely short.
3. **Snapshots only where a wrap is possible.** Every count after step s is at most U_s = 2^n_back × (sum of the step's input counts). That sum is exact in 128 bits and costs one add per entry. So if U_s < 2⁶⁴, step s provably cannot wrap.
   - **One anchor snapshot** at the first step where U_s ≥ 2⁶⁴. It's kept in RAM up to `--crt-snap-gb`, by default min(RAM/16, 64 GiB), which is 47 GB on the Linux machine. If bigger, it's written once to disk.
   - **Smaller rolling snapshots** after that, as now, until the first actual wrap.
   - **The cost:** a replay never costs more than a full rerun, and usually much less.
4. **New per-step instrumentation:** RAM run bytes, spilled runs, U_s, the snapshot taken, and A1's RAM and file stream counts. It also fixes the bogus `n_runs=0` in the logs.

There are tests for spill (none, partial, all), for the U_s inequality (exact under the 2^b test hook), and for the CRT with the anchor in RAM, on disk, and absent.

From step 43's rate, the fast path would have saved roughly 300–350 s by step 44, with more on the later big steps; that's an extrapolation from one step. Out of scope: a step whose output table alone doesn't fit in RAM. It would now fail early with a clear message instead of swapping.

Two questions:
- Does the Linux machine have swap, and where does `TMPDIR` point? This matters for the default spill directory, and it might explain April's "running out of storage".
- Should I go ahead with implementing this?

Question
========
Go ahead and implement it. I just checked TMPDIR is not set. The temp files are ending up /tmp . I can see the compiled c files from the run there.

Answer
======
The in-sweep spill and the new CRT snapshots are implemented and in the repo. The tests pass here and on the aarch64 Linux VM. Your n=75 run is unaffected: it is using the library it compiled at start-up.

**The 100% CPU you saw.** In "ext" steps the merge itself runs in parallel. Before it, a serial loop sets up the buffers, and after it, one serial `memmove` packs the threads' outputs together. At step 44 that `memmove` moves about 110 GB, and that is the 100% phase. The new merge has neither; it writes per-thread chunks and copies them into place in parallel. A second serial phase happened on every path: freeing the input table, a single `munmap` of up to ~100 GB, which the kernel does on one core. Tables of 1 GiB or more are now released by all threads first.

**What's new:**
- **Spill decision during the sweep.** Every step keeps its runs in RAM and uses the new merge. When a worker finishes a run, it keeps it only if the step still fits its memory budget. Otherwise the run is appended to that worker's spill file, which is deleted as soon as it's created. The merge reads RAM and spilled runs together.
  - The spill directory is `--spill-dir`, defaulting to `$TMPDIR` and then `/tmp`. If the directory is tmpfs (i.e. RAM), the code prints a warning. Please check whether `/tmp` on that machine is tmpfs.
- **CRT snapshots** follow the rigorous bound from the design. The DP now sums each step's input counts exactly in 128 bits.
  - The anchor snapshot is taken at the first step where a wrap becomes possible. It's kept in RAM up to `--crt-snap-gb`, by default min(RAM/16, 64 GiB), or about 47 GB on that machine. A larger one is written once to the spill directory.
  - After that, rolling snapshots of up to 1 GiB follow until the first wrap.
- **The old merge as fallback is gone.** Even the new merge's smallest plan peaks lower, and the old merge can't read spilled runs. This also fixed a crash: the old fallback aborted on a step with no runs at all.
- **The old layout** is still available with `HAM_SM_LAYOUT=ext`, for comparison.
- **Instrumentation** now shows per step: run counts with spilled runs and bytes, the spill limit, the snapshot taken, and the new merge's RAM and file stream counts. `n_runs` is now the total over all workers.

**Tests:**
- In `tests/test_sm_merge.py`, per-step state checksums are identical across all variants at n = 36 and 41: no spill, partial spill, everything spilled, the old layout, and nominal RAM so low that every run spills.
- `tests/test_sm_crt.py` checks the CRT with the anchor in RAM and on disk. It also checks that the first wrap never comes before the first step where a wrap was possible. With 12-bit counts, for example, a wrap was first possible at step 12 and first happened at step 25.
- At n = 47, per-step checksums match the unmodified code with and without spilling. With a 0.2 GB spill limit, 1,246 runs were spilled and peak memory dropped from 1,069 MB to 959 MB. That run took 41 s, against 66 s for the old code.

The cost: the anchor can hold up to 47 GB of RAM for the rest of the run, and that is taken off every later step's budget. `--crt-snap-gb 0` sends it to disk instead.

On the n = 75 run's remaining steps, I'd expect every step to stay in RAM with no spilling; `top` should show the merge phase near 6000%.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.c`
- `hamiltonian/claude/ham_dp_c.py`
- `hamiltonian/claude/ham_count.py`
- `tests/test_sm_merge.py`
- `tests/test_sm_crt.py`
- `doc/sm_spill_snapshot_design.md`

Question
========
Look at `data/linux/new_75_sm_new.txt`. It crashed (OOM?) after
step 57. I didn't see any status code.

Answer
======
The crash is almost certainly the OOM killer, but the more important finding is that this n = 75 run would have given a wrong count anyway, and so did the April n = 75 run. I found two counting bugs while investigating; both are now fixed or guarded, and the details are in `doc/frontier16_findings.md`.

**The crash.** The log stops inside step 58, right after `introduce: si=9311M`: a 149 GB input table, with no traceback and no C message. That is what a SIGKILL from the Linux OOM killer looks like. `dmesg -T | grep -iE "killed process|out of memory"` on the machine would confirm it. The run used the binary it compiled at start-up, from before the spill rule.

**Bug 1: back-edges after the 8th were silently dropped.**
- The code kept at most 8 back-edges per vertex and silently dropped the rest. I found it by comparing against an independent Held-Karp count on random graphs.
- It's now fixed: up to 16 back-edges, with a hard error beyond that.
- No logged run reached 8 back-edges (G_n peaks at 5–6), so none of your results are affected.

**Bug 2: an in-step frontier of 16 corrupts the state key.**
- The 64-bit key holds 15 frontier slots plus two flag bits (bits 62–63). The guard let a frontier of 15 through before introducing the next vertex. That vertex then went into a 16th slot that overlaps the flags.
- During a step the frontier is one more than the pw/`max_fw` that `ham_count` prints. So every pw = 15 ordering hits this.
- The evidence is conclusive:
  - With an in-step frontier of at most 15, all 45 random test graphs agree with Held-Karp, as do all 12 perturbed orderings of G_36, G_38 and G_40.
  - At a frontier of exactly 16, 7 of 15 random graphs and all 9 G_n orderings are wrong. For example, G_36 gave 1728, 105 and 61 instead of 12,960.
- n ≤ 74 is unaffected, since those orderings have pw ≤ 14. Both n = 74 runs agree.
- **But n = 75 used pw = 15 orderings in both runs, so the April value 652,211,775,281,872,067,084 should be treated as withdrawn, not just caveated.** That affects `talk2.tex` and the papers.

**What I committed:**
- Orderings that need a 16-slot frontier are now refused up front with a clear message, and the C loops check it too.
- A new `tests/test_dp_correctness.py` checks against Held-Karp. The old code fails all four of its back-edge graphs; the new code passes, alongside the existing merge and CRT tests.

**Proposal, not implemented.** I think the 16th slot fits in the same 64-bit key, with no memory cost, which would make n = 75 possible again:
- The NC flag only matters within the last step. A chain that closes at an earlier step can never be extended into a Hamiltonian path, so that state can be dropped immediately. At the last step the closure is counted directly.
- The MARKER bit only keeps the initial key non-zero. A sentinel value of `UINT64_MAX` can replace it, because that is never a valid key: a label occurs at most twice.

This changes the state semantics, so I'd like you to check that argument before I touch the encoding. Pathwidth 16, which will presumably come at some n > 75, would still need 128-bit keys, at 1.5–2× the memory.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.c`
- `hamiltonian/claude/ham_dp_c.py`
- `tests/test_dp_correctness.py`
- `doc/frontier16_findings.md`


Question
========
I found that `dmesg` didn't accept the `-T` argument on that machine,
so I couldn't get any useful information. I'm glad that you found the
bug. If this changes the state semantics, the conservative thing to do
is to keep the existing semantics (perhaps in a separate file), so we
can always compare, and revert if necessary. I'd say to go ahead with
the new semantics.

Answer
======
The 16-slot key is in, all the new tests pass here and on the Linux VM, and the original encoding is kept for comparison.

- **Two variants.** `ham_dp_c.c` now has the new key: 16 frontier slots and no flag bits. The old 15-slot key with the two flags is frozen in `ham_dp_c_legacy15.c`. Apart from the encoding, the legacy file has all of yesterday's fixes. You choose with `ham_dp_c.set_c_variant("legacy15")` or `HAM_DP_VARIANT=legacy15`; the frontier-width check follows whichever is selected.
- **What changed in the counting.** If a path closes before the last step, that state is now discarded at once; if it closes at the last step, it is counted at once. Nothing has to remember a "closed" flag between steps any more. The other details are in §5 of `doc/frontier16_findings.md`.
- **Old checkpoints.** The checkpoint format version is bumped, so EH checkpoints written with the old key are rejected rather than misread.

Checks, all exact (paths and cycles, for both the sort-merge and hash-table back ends):

| check | result |
|---|---|
| random graphs needing 14, 15 or 16 slots, against Held-Karp | 51 / 51 exact |
| G_36, G_40, G_44, new key against legacy | identical; G_44 is 5,301,127 paths and 10,091 cycles |
| eight orderings of G_36/40/44 that need 16 slots | all exact; legacy refuses them |
| G_47 against the original code | same count, 68,361,609 |
| merge and CRT tests | pass with both variants |

As designed, an ordering that needs 17 slots (pathwidth 16) is refused with a clear message; it would need a 128-bit key.

**A hiccup during the commit.** The first copy of `ham_dp_c.c` to your Mac silently delivered yesterday's file. The VM test run caught it, I recommitted, and the checksum on your Mac now matches mine. The other files were correct the first time.

**For n = 75.** The pw = 15 orderings now run correctly, so a rerun with the new code gives a trustworthy count. The April value should stay withdrawn until it's reproduced.

Before rerunning, two things:
- **If it gets killed again,** `dmesg | grep -iE "killed process|out of memory"` works without `-T`, or try `journalctl -k`. Either should confirm whether it was the OOM killer.
- **The spill directory.** `findmnt /tmp` and `df -h /tmp` will show whether `/tmp` is a real disk with enough room; the spill rule may write runs there. If it isn't, pass `--spill-dir` pointing at a disk.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.c`
- `hamiltonian/claude/ham_dp_c_legacy15.c`
- `hamiltonian/claude/ham_dp_c.py`
- `tests/test_dp_correctness.py`
- `doc/frontier16_findings.md`

Question
========
One striking thing. I ran n=58 on my iMac which has an M3, and on an
older laptop which has an M2. The older laptop has 12 cores, and the
iMac 6, but the iMac takes around 122 seconds, and the M2 29. I would
have expected a speedup of about 2x but not 4x. You can see the
`machine.yaml` and `work_model.json` in the main directory. There are
two others I copies from the M2 machine prefixed with `sri` but using
those on the M3 made no difference.

Could the m3 have been reusing the old compiled files? How do you
decide whether to recompile or not? Should there be CLI to delete the
files. I would think that you should key them via a hash of the
relevant inputs. That would be the safest way.

Answer
======
The M3 couldn't have picked up a binary built from an older version of `ham_dp_c.c`. It could, though, be running a binary built by a different compiler than you think, and the compiler choice is the likeliest cause of the 4×. The interrupted VM run isn't still going; I checked, and only my own shells were left.

**How it decides today** (`_get_lib` in `ham_dp_c.py`):
- The cache key is `md5(ham_dp_c.c)[:12]` plus the two compile-time constants (`EH_BKT_CAP`, `RSORT_BITS`).
- The library is stored as `ham_dp.so` in `$TMPDIR/ham_dp_c_<key>/`. On macOS that's a per-user `/var/folders/...` directory, so the two Macs never share builds.
- If that file already exists, it is loaded without recompiling.

So any edit to the C source gives a new key and a fresh build. But the key leaves out several things that affect the binary:
- **Which compiler.** It uses `gcc-15` if that's on `PATH` and plain `gcc` otherwise. On a Mac, plain `gcc` is Apple clang. If the M2 laptop has Homebrew's gcc-15 and the iMac doesn't, the two machines run differently compiled code. Clang and gcc can differ a lot on this kind of code (`__int128` arithmetic, the label loops in `canon`). That fits a ratio beyond the 2× you'd expect from 4 versus 8 P-cores. Nothing is printed to say which compiler was used, so the log can't settle it. `which gcc-15` on each machine would.
- **The compiler's version and the flags.** An upgraded gcc-15 or a change to `-O3 -march=native` would silently reuse the old `.so`.
- **Incomplete or concurrent builds.** If gcc is interrupted it can leave a partial `.so` that later fails to load, and two processes building the same key at once can collide.

On `sri-machine.yaml`: it holds only the probe's informational keys (written by `--probe-only`) and no `SM_*` tuning values. So on the iMac those runs used the iMac's own defaults, which is why it made no difference. Separately, the probe's L1 measurement fails natively on Apple Silicon (k\* = 2 at every stride, reported as null), so that needs a look too.

**What I'd change.** This is your hash-of-all-inputs idea; kobayashi-pw's `native.py` already does it this way.
- **Key:** sha256 over the C source, the compiler's resolved path and `--version` output, all flags and `-D` constants, the C variant (`key16` or `legacy15`), and the platform and machine type.
- **Storage:** a persistent cache directory, `$HAM_DP_CACHE` or `~/.cache/hamiltonian/ham_dp_c/<key>/`. Builds happen under a file lock and are renamed into place only once complete, so a half-built file can never be loaded.
- **Log line:** each run prints `# ham_dp_c: compiled` or `cached`, with the key, compiler, version and flags.
- **Commands:**
  - `python -m hamiltonian.claude.ham_dp_c --list-cache` and `--clear-cache`;
  - `ham_count --rebuild` to force a fresh build;
  - `--cc PATH` (or `HAM_DP_CC`) to choose the compiler explicitly, so you can compare clang and gcc-15 on the same machine.

Shall I implement that? Then an instrumented n = 58 run on each Mac
(`--instrument`, a couple of minutes) would show the compiler in the
log and split the time into compute, sort and merge, so the 4× can be
attributed properly.

Question
========
Yes, implement that.

Answer
======
The build cache is in and committed, with tests passing here and on the Linux VM. To your question: no, it doesn't look at `$CC`.

**How it picks the compiler**, first match wins:
1. `ham_count --cc PATH`, or `set_compiler(path)` from Python;
2. the environment variable `$HAM_DP_CC`;
3. `gcc-15`, if it is on `PATH`;
4. otherwise plain `gcc`. On a Mac without Homebrew gcc, that is Apple clang.

I left `$CC` out because it is often set for other builds, for example by conda or Homebrew, and it would silently change which compiler this uses. Now that the compiler is part of the cache key and printed on every run, honouring it would be safe. If you'd like that, I'd put `$CC` between steps 2 and 3.

**How the cache works now:**
- **Key:** a SHA-256 over the C source and variant (`key16` or `legacy15`), the compiler's resolved path and full `--version` output, every flag and `-D` constant, and the OS and CPU type. Changing any of these gives a new build.
- **Storage:** `$HAM_DP_CACHE`, defaulting to `~/.cache/hamiltonian/ham_dp_c/<key>/`, with a `meta.json` recording those inputs. It no longer uses `$TMPDIR`.
- **Builds:** done under a file lock and moved into place only when complete, so a half-built library can never be loaded, and a forced rebuild happens only once per run.
- **Log:** every run prints whether the library was compiled or cached, the key, the compiler and version, and the flags. It also prints the settings in effect: `SM_NTHREADS`, `SM_WORKER_CAP`, `SM_RBUF_SIZE`, `SM_BB_BUF`, `SM_PAR_MERGE_THRESH`.
- **Commands:**
  - `python -m hamiltonian.claude.ham_dp_c --list-cache`
  - `python -m hamiltonian.claude.ham_dp_c --clear-cache`, which also removes old-style `$TMPDIR/ham_dp_c_*` builds
  - `python -m hamiltonian.claude.ham_dp_c --build [--cc …] [--variant …]`
  - `ham_count --rebuild`, `--cc PATH` and `--dp-variant {key16,legacy15}`

**For the M3 against M2 question:** run n = 58 once on each machine with `--instrument`. The header lines will show which compiler each machine really used, and the thread count. To compare compilers on the iMac, add `--cc gcc-15` (if it's installed) or `--cc clang`. Each compiler gets its own cached build, so you can switch back and forth without rebuilding.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- `hamiltonian/claude/ham_dp_c.py`
- `hamiltonian/claude/ham_count.py`
- `tests/test_build_cache.py`

Question
========
There are two C++ programs in `/Users/victorsmiller/Programming/Combinatorics/hamiltonian/doc/contrib` which calculate the number of Hamiltonian paths for the square graph written by others. They both use the Held-Karp DP but it's not clear what vertex ordering they use. Can you look at them and write a markdown doc which analyzes them, and points out possible shortcomings?

Answer
======
I've written `doc/contrib_analysis.md`. Neither program actually uses Held-Karp, and `A071984_opt.cpp` counts Hamiltonian cycles, not paths. I compiled both and ran them in the Linux VM with 4 threads; the timings below are single runs.

**`A071984_opt.cpp` (Dobbelaere)** is a plain backtracking search with no memoization.
- It counts each cycle once by forcing it to start through a vertex that has only two neighbours (for example 14–50–31 when 50 ≤ N ≤ 70). I checked the degrees and the trick is sound.
- Its only pruning is a degree check on the vertices left behind.
- There is no real vertex ordering, just the order the search happens to extend the path.
- Limits: it stops at N = 70 and runs on one thread. Turning it into a path counter would break the start-vertex trick and most of the pruning.
- It reproduced its own commented values for N = 32–52 in about 2 minutes. The time grows about 2.3× per step in N.

**`path4.cpp` (no author named)** is a frontier DP whose state is the same kind as ours: the endpoint pairs of path fragments, plus a bitmask of vertices that already have two edges.
- **Ordering:** fixed, N, N−1, …, 1. Its frontier peaks at about 0.7·N, which is 40 at N = 58. Our ordering gives pathwidth 12 there.
- **Endpoints:** it adds a pseudo-edge between the two path endpoints and starts with all N(N−1)/2 endpoint pairs as separate states. That multiplies the state count, because pairs of small vertices survive almost to the end.
- **The DP is only used at the top:** states are merged for the first 7 vertices only. After that it is an unmemoized search. I tried running the merged DP all the way down, and that was slower (N = 42 didn't finish in 40 s, against 11.5 s for the original).
- **Speed:** it matches `data/b071983.txt` for N ≤ 44. N = 42 took 11.5 s and N = 44 took 131 s, so N = 58 is out of reach.
- **Other costs and limits:** it stores states in a `std::map` and rebuilds a union-find for every new state. It only works for N ≤ 62 with 64-bit `long`, and fails for N ≥ 32 on Windows, where `long` is 32 bits. One of its pruning tests is weaker than it could be.
- **Correctness:** I found no bug, but I haven't proved its pair-list update routines correct line by line; agreement with the reference data is evidence, not proof.

`path4` has one idea we don't use: pruning states whose remaining graph is disconnected, and forcing an edge when an endpoint has only one option left. With our much smaller frontier it's unclear whether that would pay off. It could be measured cheaply by counting how many of our new states would fail the connectivity check.

Question
========
The author of `path4.cpp` is Zhao Hui Du, a frequent contribution of
OEIS. It's worthwhile to test his idea about disconnected graphs.

Answer
======
I'll write a short design note first, then add the check to the key16 code behind an environment variable that is off by default, and measure it.

Pruned and unpruned counts agree with `b071983.txt` for every n from 15 to 50. Next, timing at n = 58:

While that runs, I'll put Zhao Hui Du's name into the contrib analysis.

Pruning gives n = 58 in 130 s in the VM; without it the run had only reached step 37 after 158 s. Now the test suite, with pruning on and off:

Connectivity never removed a state that the endpoint budget had kept; the budget alone accounts for all of the 55% at n = 52. I'll write the results into the design note and commit.

Du's idea pays off, but not through connectivity. A simpler test that comes with it, an "endpoint budget", does all the work. With it on, the counts are unchanged and n = 57 and 58 run about 2.3× faster in the Linux VM.

**What I added.** The check is in the key16 C file, turned on by `HAM_SM_PRUNE`; it is off by default. `HAM_SM_PRUNE=1` only reports how many states are dead, `HAM_SM_PRUNE=2` drops them. I wrote the design note before the code; it's `doc/sm_prune_design.md`, with the results added at the end. After each step, two necessary conditions for a state to be completable are checked:
- **(D) Endpoint budget:** a Hamiltonian path has only two ends. Some vertices are already forced to be ends: the far end of a chain that has left the frontier, an untouched frontier vertex with only one later neighbour, and a later vertex with only one usable neighbour. If more than two are forced, the state is dead.
- **(C) Connectivity:** the unfinished frontier vertices, the vertices not yet processed, and the existing chains must form one connected graph. This is Du's test.

Our DP had neither check. A dead state, such as one with three dangling chains, was carried and multiplied to the very last step before it died.

**Correctness (VM, 4 threads):**
- **Counts:** with pruning on, path counts are unchanged and match `b071983.txt` for every n from 15 to 50, and for 53 and 55–58. Cycle counts match for n = 32–48, including Dobbelaere's values.
- **Tests:** the full correctness suite passes, including the random width-16 graphs checked against Held-Karp. Two other tests fail with pruning on: one expects a 12-bit overflow and the other expects spills, and pruning makes the counts and tables too small for either to happen. Both pass with pruning off.

**What it finds.** About 55% of all states at n = 52 are dead, and 25–75% per step at n = 40. Every one of them fails the endpoint budget; connectivity never removes a state the budget would have kept.

**Speed:**

| n | Unpruned | Pruned |
|---|---|---|
| 55 | 9.4 s | 5.2 s |
| 56 | 16.6 s | 11.2 s |
| 57 | 68.2 s | 29.4 s |
| 58 | not finished: step 37 after 158 s | 130 s total (step 37 at 65 s) |

At n = 58, the table at step 37 shrinks from 24.5 M states to 7.5 M. These are single runs each, and the VM's orderings differ from the Mac's.

**Still to do:**
- find out which part of the endpoint budget fires;
- probably drop the connectivity test, which costs time and removes nothing extra;
- prune before generating each state's successors, not only after;
- run it at n = 69 or 74 on your machines, e.g. `HAM_SM_PRUNE=2 ham_count 69 …`, before making it the default.

I also added Zhao Hui Du's name to `doc/contrib_analysis.md`.

My `git commit` failed: the VM has no git identity, and deleting files
in the folder isn't allowed. The three files are staged in your index
but not committed. That step also left a couple of stray temporary
files under `.git/objects`, which are harmless.

Question
========
Look at `count_58_sm_pruned2.txt` and `count_58_sm_newest.txt` in the
main directory. The first uses HAM_SM_PRUNE=1 and the latter
doesn't. On the positive side there are a lot of pruned states, but
it's 40% slower. This is rather puzzling.

Answer
======
The slowdown is expected: mode 1 doesn't prune anything. That's my naming at fault. `HAM_SM_PRUNE=1` is report-only: it keeps every state, so the DP does the same work as an unpruned run. On top of that, after each step's merge it classifies the whole merged table on one thread, purely to print the `[prune] … deadD=… live=…` line. At steps 30–42 that means scanning 10–15 M states per step serially, which adds up to the extra time you saw. The mode that drops dead states is `HAM_SM_PRUNE=2`.

There is a second, smaller confound: the two runs used different orderings, so even mode 2 against `count_58_sm_newest.txt` wouldn't be a clean comparison.

| | `count_58_sm_newest.txt` | `count_58_sm_pruned2.txt` |
|---|---|---|
| machine yaml | `sri-machine.yaml` | `machine.yaml` |
| kpw ordering | labels=318, value 4.974e9 | labels=200, value 7.818e8 |

The orderings differ in places, for example at step 32, where the newest run has 12.46 M output states and the pruned2 run 10.12 M.

For a clean A/B, run both with the same yaml:
```
HAM_SM_PRUNE=2 ham_count 58 … --machine-yaml machine.yaml
HAM_SM_PRUNE=0 ham_count 58 … --machine-yaml machine.yaml
```

Your run does confirm the potential. At steps 40–42, between 36% and 47% of the states are live. With mode 2 those dead states are never written, so their successors at the next step are never generated either.

To avoid the same confusion later, I'd like to replace the numbers
with names, `HAM_SM_PRUNE=report` and `HAM_SM_PRUNE=drop`, and make
the report pass multithreaded. Should I make that change?

Question
========
I just reran it with HAM_SM_PRUNE=2. Now it takes 49 seconds - a
little over 2x. I usually don't like passing parameters via the
environment. Could you make it a command line option - make drop the
defulat, report and none as options. Also, can you make kpw with the
dsl the default now instead of maxsat? Also, I've made kobayashi-pw
public on github, so you should adjust pyproject.toml.

You should also add the pruning modification (with attribution to the
code of Zhao Hui Du) to the latex paper and slides.

Answer
======
Now the slides.

The paper builds cleanly and the slide fits. Now I'll finish checking the CLI changes from before, since that test run was interrupted.

Tests pass apart from one case that runs past the VM's time limit; it passed earlier in pruning-only form. Next, `uv.lock`:

I've added the pruning to the paper and the slides, crediting Zhao Hui Du's program. I've also made the code changes from your previous message. Both LaTeX files compile cleanly, and the tests pass except one long test case that I couldn't finish here (details at the end).

**Paper** (`doc/Papers/hampath_paper_full.tex`): a new section 13, "Pruning States That Cannot Be Completed", sits just before Results.
- **Attribution:** it opens with Du's program, cited as a new entry `DuPath4` in `square_sum.bib`. I don't know the program's date or where it was published, so the entry says "C++ program, communicated to the author"; please correct it if it appeared on the OEIS or elsewhere.
- **Proposition 2:** it states both necessary conditions, connectivity (C) and the endpoint budget (D), with a proof. A remark extends the argument to the cycle count.
- **Implementation and Effect:** these subsections cover how the test runs in the workers, the correctness checks, the dead-state fractions, a timing table from the Linux VM and your 49.5 s on the iMac. They also say that the runs for n = 62–75 were made without pruning.
- **Conclusion:** I added one item to the list of contributions.
- There is a `% TODO` comment asking for an unpruned iMac time with the same ordering. Your earlier 111 s run used a different ordering, so it isn't a fair comparison. If you run `ham_count 58 --sort-merge --prune none --machine-yaml machine.yaml`, I'll put that figure in.

**Slides** (`doc/Talks/talk2.tex`): there is a new slide, "Pruning States That Cannot Finish — after Zhao Hui Du", at the end of Part VI, and an extra line in the outline. I looked at both pages rendered and the text fits.

**Code:**
- **`--prune {drop,report,none}`:** this is now a `ham_count` option, and a `prune=` argument to `count_hamiltonian_paths_sm`. `drop` is the default, and the environment variable is no longer read. With `-v`, the log says which mode was used. The old `legacy15` variant prints a note that it has no pruning.
- **Ordering defaults:** `--ordering` now defaults to `kpw` and `--kpw-engine` to `dsl`.
- **`pyproject.toml`:** kobayashi-pw now comes from `github.com/algebravic/kobayashi-pw`, pinned to commit `5f52863`, which is your current `master` on GitHub. The editable local path is left as a comment. I regenerated `uv.lock`; the only change is the kobayashi-pw source.
- **Tests:** the two tests tuned to unpruned table sizes now pass `prune="none"`, and the Held-Karp comparisons now check both `drop` and `none`. Everything passes except `test_many_back_edges[2]`: running both modes now takes longer than the VM's 3-minute limit, so I couldn't finish it here. It passed earlier with pruning alone, so please run it on your machine.
- **Design note:** `doc/sm_prune_design.md` is updated to describe the option.

**Housekeeping:**
- The preview images I made to check the layout are in `doc/Talks/_to_delete/` and `doc/Papers/_to_delete/`, because I can't delete files in your folder. Both folders can be removed.
- From my earlier failed commit, `ham_dp_c.c`, `doc/sm_prune_design.md` and `doc/contrib_analysis.md` are still staged in git. They are staged in their versions from before this round of edits, so run `git add` again before you commit.

Question
========
Zhao Hui Du's code is available here
`https://github.com/emathgroup/selectedTopics/blob/master/content/attached/files/path4.cpp`
That github has lots of unannotated programs solving various problems.

Answer
======
I've added the GitHub link to the `DuPath4` entry in `square_sum.bib`, and the paper's reference now shows it. The paper recompiles without errors.

- **Same program:** the file at that link is byte-for-byte identical to your `doc/contrib/path4.cpp`, so the timings and analysis I did apply to the published version.
- **Analysis doc:** `doc/contrib_analysis.md` now names the repository and links to it.
- **No date in the citation:** the GitHub page shows no author, commit or date for the file, so the entry still has none. If you know when Du wrote it or posted it, I can add a `year`.

If you'd like, I could survey the other programs in that repository to
see whether any of them handle the square-sum graph or a related
counting problem.

Question
========
First, the pruning idea is really in the basic algorithm (even though
it definitely affects the run time) rather than the engineering part,
so it should be moved to talk1, and mentioned in talk2 by comparison
of timing (and storage use). Yes, survey the other programs in Zhao's
repo to see if any are relevant.

Answer
======
Slides are done. Now the survey write-up.

I've moved the pruning into talk1 and turned the talk2 slide into a timing and storage comparison. The survey of Zhao Hui Du's repository is in `doc/emathgroup_survey.md`: two things in it are relevant, a version of his program that counts cycles and a forum post on counting knight's tours. Both talks compile, and I looked at the changed slides rendered.

**`talk1.tex`, the algorithm talk:**
- A new slide, "Pruning States That Cannot Finish — after Zhao Hui Du", sits at the end of the classical-DP part, right after "Why Ordering Matters".
- It states the two conditions as a proposition: the connectivity test and the endpoint budget, the rule that a path has only two ends. It gives a one-line argument for why dropping these states leaves the count unchanged, the simplest dead state (three chains whose far ends have already left the frontier), and how much is dead: 55% of all states at n = 52.
- The outline has a new line for it. I tightened two spaces so that "Treewidth comparison" still fits on the page.

**`talk2.tex`, the engineering talk:** the old slide is now "Effect of Pruning on Time and Storage".
- **Time:** the table from the Linux VM.
- **Storage:** n = 58 on your iMac, same ordering for both runs.

  | | without pruning | with pruning |
  |---|---|---|
  | peak table (states) | 15.0 M | 5.5 M |
  | peak table (16 B per state) | 241 MB | 88 MB |
  | states over all steps | 167 M | 58 M |

  The unpruned sizes come from your `--prune report` run, which keeps every state, so they are exactly the unpruned tables.
- **Caveat on the slide:** the worker buffers don't shrink, so the process's peak memory falls less than the tables do.
- **iMac time:** the slide gives your 49.5 s pruned, but no unpruned time on the iMac, because there is no clean `--prune none` run with that ordering yet. The paper has the same gap, marked with a TODO.

I left the paper's pruning section where it is, after the sort-merge section. To match the talks it should probably move up next to the DP correctness section, section 4. Should I move it?

**What in the repository is relevant.** The repository is the source of a blog that collects topics from the Chinese forum bbs.emath.ac.cn. The programs are unannotated attachments from forum threads; apart from one small script, no post links to them, and no post discusses the square-sum problem.
- **`path4.2.cpp`** is a version of Du's program that counts Hamiltonian cycles instead of paths. It is evidently his, since the code is otherwise identical to `path4.cpp`.
  - It starts from vertex N with its two cycle edges already fixed, instead of from all N(N−1)/2 pairs of endpoints. It also uses 128-bit masks, so N can go up to 127, and merges states for 9 levels instead of 6.
  - Its counts agree with A071984 for N = 34–50, so it is an independent check by a third method.
  - It took 10–12 s for N = 48 and 50, and didn't finish N = 52 within 55 s. That makes it slower than Dobbelaere's program (about 32 s for N = 52) and much slower than ours.
- **The knight's-tour post** (`knight-tour.md`) describes KeyTo9_Fans's row-by-row frontier DP for closed knight's tours. Its state is the same as ours: how many edges each frontier vertex already has, plus labels saying which ones are joined. It reached 19381952998732022416892 closed tours on the 9×10 Chinese chessboard (OEIS A175881, A193054, A193055).
  - The post says open tours, i.e. Hamiltonian paths, on that board have never been counted.
  - That could be a target for our DP with a kpw ordering. Row by row, its frontier is about 19 vertices, more than our 16 slots, so the first step would be computing the pathwidth of that knight graph.

Everything else is unrelated: Wordle solvers, word-grid fillers, number-theory searches, and so on. The survey lists them briefly; for files without comments, the description is my reading of the code.

**Cleanup:** the preview images I made to check the slides are in
`doc/Talks/_to_delete/` again, since I can't delete files in your
folder. `doc/Papers/_to_delete/` from last time is still there
too. Both folders can be removed.


Question
========
I'll be regenerating the timings. I just ran n=61 on an M3Pro laptop
with 18GB with the new code. It took 281.874 seconds (the optimal
pathwidth ordering added another 1.98 seconds).

Answer
======
The n = 61 log checks out, and your question about Du's algorithm can largely be answered from his own repository and the OEIS records.

**The n = 61 run (`new_61.txt`)**
- **The count matches:** 3711439128718, the same as A071983(61) in `data/b071983.txt`.
- **Configuration:** 6 threads, Apple clang, pathwidth 14, everything in RAM. No step spilled to disk, and the peak resident memory was 8.66 GB.
- **Where the 282 s went:** about 228 s generating states, 32 s in the per-worker sorts (flushes), and 21 s in the parallel merges. Generating states dominates; it was 15–16 s per step at steps 40–41.
- **Pruning:** 1.88 G of the 4.39 G generated contributions (43%) were dropped before being stored. The largest table had 145 M states, at step 41.

  That 43% counts only what was dropped at each step. It doesn't include the successors those dead states would have produced. The unpruned run will show the full effect.

**Du's algorithm.** The dates line up closely with his GitHub repository:

| Sequence | Values Du added | Program in his repository |
|---|---|---|
| A071983 (paths) | a(55)-a(56): Zhao Hui Du, Apr 25 2024; a(57)-a(58): Zhao Hui Du, Apr 26 2024 | `path4.cpp` |
| A071984 (cycles) | a(64) from Zhao Hui Du, Apr 30 2024; a(65) from Zhao Hui Du, May 08 2024 | `path4.2.cpp` |

- **Timing:** the repository's only commit is dated 14 May 2024, a week after his last OEIS addition.
- **Fit with each program:** `path4.cpp` has 64-bit masks, which cover the paths for n ≤ 58. The cycle values for n = 64 and 65 need more than 62 vertices, and `path4.2.cpp` is exactly that change: 128-bit masks, one vertex's two cycle edges fixed at the start, and states merged for 9 levels instead of 6.

This is circumstantial, not proof, but it is strong. He almost certainly used these two programs, and their method is the one in `doc/contrib_analysis.md`:
- the vertices are processed in descending order, with each state recording the fragment endpoints and a mask of finished vertices;
- states are merged by a `std::map` for the first few levels, then the rest is searched in parallel with OpenMP;
- states are dropped by the degree, connectivity and forced-edge tests.

The OEIS records also suggest that `path4.2` is fast enough on cycles to reach n = 65; on N ≤ 52 in our VM it was slower than Dobbelaere's backtracking. A few hours on a fast multicore machine at n = 65 is plausible, but I haven't measured anything at that size.

If he replies, two questions are worth asking: what D and how many threads he used, and how long n = 58 and n = 65 took. That would let the paper compare methods fairly.

**The OEIS page itself.** The A071983 page says the b-file runs to n = 75, but its data section stops at a(58). Also, the b-file is described as "Table of n, a(n) for n = 15..75," with terms n=15..59 from Zhao Hui Du. Your b-file note credits Du with n up to 59, but his OEIS extensions only go to a(58), so you may want to check whether that 59 is right.

**A new target.** For A071984 the LINKS section lists a table of n,
a(n) for n = 32..67 by Lawrence Li. Our DP already counts cycles with
`--cycles` at essentially no extra cost. If your Linux runs to n = 75
can be repeated with `--cycles`, or were already run that way, they
would extend A071984 well past 67.

Question
========
I tried to extend the data section of the OEIS page with values after
58, but I was overruled by the administrators. They said that the
values on the page were enough, and any further values should go in
the b-file, which I did.

Answer
======
That explains the gap, so it isn't something to fix. The OEIS limits the data section to about three lines (roughly 260 characters), and A071983's terms are already 12 digits long by a(58). New terms only appearing in the b-file is the normal outcome, and the page is consistent as it stands.

The one thing I'd still check is the b-file note: the credit "terms
n=15..59 from Zhao Hui Du". On the main page his extensions go only to
a(58). Unless he also posted a(59) somewhere, for example on the wiki
or in an earlier b-file, the credit should probably end at 58. a(59)
would then be credited to whoever computed it first, which may be you.

Question
========
That comment about 15..59 was there before I posted my values. He must
have run into the same restriction that I had.

Answer
======
That makes sense, and I withdraw the suggestion. If the note predates your edit, Du almost certainly submitted a b-file running to n = 59 at the time. The data section was cut off at a(58) for the same reason yours was, so his a(59) appears only in the b-file. The credit "15..59 from Zhao Hui Du" is then correct, and a(59) is his as well.

So the paper should credit a(55)–a(59) to Du, not a(55)–a(58), and
your values start at a(60). Your own computation agrees with his a(59)
= 332409010079 (from `data/b071983.txt`), which is an independent
confirmation of his term.

Question
========
The unpruned version just finished. The log is in
`new_61_no_prune.txt`

Answer
======
With the same machine, build and ordering, pruning makes n = 61 4.2× faster, and the unpruned run gives the same count. Both logs record the same build key, settings, `machine.yaml` and ordering (pathwidth 14, profile 637), so pruning is the only difference between them.

| n = 61, M3 Pro, 18 GB, 6 threads | no pruning | pruning | ratio |
|---|---|---|---|
| DP time | 1177.1 s | 282.0 s | **4.17×** |
| contributions generated | 15.95 G | 4.39 G (of which 1.88 G dropped) | 3.6× |
| states, summed over steps | 6.52 G | 1.50 G | 4.4× |
| largest table (step 41) | 702 M states (11.2 GB) | 144 M states (2.3 GB) | 4.9× |
| peak RSS | 12.08 GB | 8.66 GB | 1.4× |
| steps that spilled to disk | 11 (up to 25 GB written) | 0 | |
| generating states (sum of per-step maxima) | 773 s | 228 s | 3.4× |
| per-worker sorts | 236 s | 32 s | 7.4× |
| parallel merges | 182 s | 21 s | 8.7× |

Points worth noting:
- **The gain grows with n.** It was 2.3× at n = 57 in the VM and is 4.2× here. Dead states at one step also cut the work at every later step, and the tables get larger as n grows. The more pruning removes, the more of what remains is spared.
- **Generating states gains least, 3.4× against 4.4× fewer states.** The pruned run pays for a check on every key, and it still generates the 1.88 G contributions that are then dropped. Applying the test to input states before generating their successors, which was idea 3 in the design note, would attack exactly this part.
- **Sorting and merging gain more than the reduction in states.** Without pruning, 11 steps spilled to disk on this 18 GB machine, and those sorts and merges ran partly from disk. The pruned run fit in RAM throughout.
- **Peak RSS falls much less than the tables do.** The worker buffers take a fixed 2 × 6 × 32 M × 16 B ≈ 6.4 GB in both runs. Lowering `SM_WORKER_CAP` in the yaml would now cut the pruned run's peak memory substantially.

These are single runs. The 4.2× is a measurement on one machine, not a general claim.

This pair is a cleaner comparison than any of the VM numbers. I'd like to make it the headline:
- in the paper, replacing the TODO and extending Table 3;
- in talk2's time-and-storage slide;
- in talk1's "How much is dead?" box.

Shall I make those changes now, or wait for the rest of your
regenerated timings?

Question
========
Make them now. When I get more timings we can edit them in. This does
bring up a more interesting theoretical problem: is it possible to
predict from the structure of the graph (and maybe the ordering) how
much pruning we get - even within a small factor would be good. I also
wonder how much the choice of the orderings achieving pathwidth affect
that.


Answer
======
Paper, talk1 and talk2 now use the n = 61 pair. Before answering the theory question, a quick computation to check a bound I want to quote:

I've switched the paper, talk1 and talk2 over to the n = 61 pair; all three compile, and I looked at the changed pages.
- **Paper:** a new Table 4 gives the time and memory comparison. The TODO is gone, with a comment where the further timings will go, and the conclusion now says 4.2× at n = 61.
- **talk2:** the timing-and-storage slide is now built around the n = 61 table, with the reasons sorting and merging gain most and peak memory least.
- **talk1:** the "How much is dead?" box now quotes n = 61: 4.4× fewer states and 4.2× faster.

I also corrected something I had written in both places: "the saving compounds". The table-size ratio at a step is not a product over earlier steps. Without pruning, the table at a step is every reachable state, including successors of states already dead. With pruning, it is the states that passed the tests at every step so far. Their ratio grows along the run, to 4.9 at the largest step of n = 61, because path ends accumulate outside the frontier as vertices are eliminated. The new text says that instead.

### Can the pruning gain be predicted?

Fix the graph and the ordering, and look at one step t. Three sets of states are nested:

- **L_t:** the states used by at least one Hamiltonian path. Pruning by exact completability would leave exactly these.
- **P_t:** the states the pruned DP keeps. The two tests are only necessary conditions, so P_t ⊇ L_t.
- **R_t:** the states the unpruned DP keeps, i.e. all reachable ones. R_t ⊇ P_t.

The quantity to predict is Σ|R_t| / Σ|P_t|. The ratio Σ|R_t| / Σ|L_t| would be the ceiling for any further pruning test.

**Pairings alone cannot explain the measured gain.** Every state rejected so far fails the endpoint budget (D). So start with the part of a state that the budget restricts: how the frontier vertices with one edge are paired.
- Suppose m frontier vertices have degree 1. The unpruned DP can pair them in up to I(m) ways, where I(m) is the number of partial matchings: any number of the m can be "dangling", meaning their chain's other end has already been eliminated.
- With pruning, at most 2 can be dangling.
- If every pairing occurred equally often, the ratio of state counts would be:

| m | 8 | 10 | 12 | 13 | 14 | 15 | 16 |
|---|---|---|---|---|---|---|---|
| I(m) / (pairings with ≤ 2 dangling) | 1.46 | 1.67 | 1.93 | 4.21 | 2.21 | 5.11 | 2.53 |

At pathwidth 14, m ≤ 14 at any step, so the ratio from pairings is at most about 4.2 (m = 13) and no more than 2.2 for even m. The measured ratio at the largest step of n = 61 is 4.9. So, provided pairings really are near-uniform, most of the gain comes from the other two terms of the budget:
- frontier vertices with no edges yet and only one neighbour still to come;
- future vertices with only one usable neighbour.

Both terms depend on the graph and the ordering together. G_n has many vertices of degree 2–3, especially near n. A vertex spends a stretch of the run with a single neighbour still to come before it is eliminated. That stretch is the "frontier sojourn" quantity already in the paper's cost-function section. Its length, and whether the vertex is still untouched during it, is set by the ordering.

**A candidate predictor**, to be tested rather than claimed: for each state, let
- s = the number of dangling chains;
- z₁ = the number of untouched frontier vertices with one neighbour still to come;
- w₁ = the number of future vertices with only one usable neighbour.

A state is dead when s + z₁ + w₁ > 2. The per-step dead fraction could then be estimated from how often each frontier position is in each condition. Those frequencies are cheap to sample at small n, and could probably be approximated from the ordering alone. Whether that gets within a small factor is unknown until it is tested.

### How much does the choice among pathwidth-optimal orderings matter?

I expect it to matter a lot, because the forced-end terms depend on the order and the pathwidth doesn't. There is also a practical consequence. The kpw secondary cost, the fitted work model, was fitted on unpruned runs. With pruning on, it may now rank the optimal orderings in the wrong order. It probably needs refitting, and possibly a new feature: the forced-end opportunities above.

### Experiments that would settle this

1. **The ceiling Σ|L_t|.** At n ≤ 50, keep all the tables, then walk backwards and mark every state that has a live successor. This gives exact counts of completable states. It shows how close the two tests come to exact completability, and whether any further test could gain more.
2. **Spread across orderings.** For n = 50–56, sample several pathwidth-optimal orderings from the kpw DAG, some k-best by the work model and some random. Run each with `--prune none` and `--prune drop`. Then relate the gain to candidate features: frontier sizes, forced-end opportunities, and sojourn lengths.
3. **Refit the work model with pruning on,** and see whether kpw then picks different orderings, and faster ones.

All three fit in the VM at these sizes. As you prefer, I'd write a
short design note first, covering the definitions, the instrumentation
in the C code, and the feature list, and then run 1 and 2. Shall I go
ahead?

Question
========
Write a design note, but go ahead also. The design note should be
there in any case.

I finished n=62 on the m3pro, 18GB laptop. Here's the log `new_62_prune.txt`

Answer
=======
n = 62 is correct: 19133360717991, the same as `data/b071983.txt`. It took 452.1 s on the 18 GB laptop, against 1049 s on the 64-core Linux machine (the time in the paper's results table, without pruning).

| M3 Pro, 18 GB, 6 threads, pruned | n = 61 | n = 62 | 62/61 |
|---|---|---|---|
| DP time | 282.0 s | 452.1 s | 1.60 |
| states, summed over steps | 1.50 G | 2.51 G | 1.67 |
| contributions generated | 4.39 G | 7.45 G (3.17 G dropped, 43%) | 1.70 |
| largest table | 144 M (step 41) | 158 M (step 42) | 1.10 |
| peak RSS | 8.66 GB | 9.23 GB | |
| steps that spilled to disk | 0 | 0 | |
| Linux 64-core time, unpruned | 699 s | 1049 s | 1.50 |

Both runs used the same build and settings. Generating states is again about 80% of the time (367 s), with 53 s in the per-worker sorts and 32 s in the merges. The time grows with the number of states (1.60× against 1.67×), and the largest table barely grows. So n = 63 and 64 at pathwidth 14 should still fit in RAM on this machine. An unpruned n = 62 run would very likely spill, as n = 61 did, so I wouldn't spend 30 minutes on it unless you want the ratio for the paper.

**Where experiment 1 stands.** The study code is written, `prune_study.py`, a Python version of the DP that also finds the live states, with the design note in `doc/prune_prediction_design.md`. Its per-step counts match the C DP exactly at n = 36, 40 and 44, with and without pruning. Before you stopped the last call, it had finished n = 30–42 and n = 44 with the work-optimal ordering. In the table below:
- ρ is the gain from pruning (total states without pruning, divided by with);
- the gap is how many states pruning keeps compared with the states that actually lie on a Hamiltonian path (the "live" states);
- the ceiling, ρ × gap, is the most that any pruning test could gain.

| n | 34 | 36 | 38 | 40 | 41 | 42 | 44 |
|---|---|---|---|---|---|---|---|
| ρ | 1.79 | 1.81 | 2.29 | 2.64 | 2.49 | 2.75 | 2.28 |
| gap | 1.34 | 1.22 | 1.57 | 1.34 | 1.54 | 1.92 | 1.33 |
| ceiling | 2.39 | 2.20 | 3.58 | 3.55 | 3.82 | 5.29 | 3.04 |

So far the two pruning tests capture most of what is possible: the remaining gap is mostly 1.2–1.6, and 1.9 at n = 42. At most a further factor of about 1.3–1.9 remains for any better test at these n. Whether that gap grows with n is the open question; the Python code is too slow beyond about n = 44 to answer it directly.

The per-step results for each n are only in the VM, under `~/ps`; nothing is in your repo yet. Nothing is running now.

Shall I resume? The plan would be: copy those results into
`data/prune_study/`, write up experiment 1, including how well the
independence predictor does, and then run experiment 2, the spread
over pathwidth-optimal orderings for n = 50–56, using the C code.

Question
========
Yes, please resume.

Answer
======
Both experiments are done. Writing up the results:

Experiments 1 and 2 are done. The main answer to your question: the pruning gain comes down to how many states have too many path ends, and a simple model of that predicts the gain to within a few percent. I can't yet predict it from the graph and ordering alone. All of this is in the VM at n ≤ 56; the write-up is `doc/prune_prediction_results.md`, beside the design note.

**Experiment 1: exact sets of completable states, n = 30–44, work-optimal ordering**

1. **Predicting the gain reduces to predicting the dead fraction.** At every step of every n, the pruned table is exactly the set of reachable states that pass the tests, with zero difference. So the gain is ρ = Σ|R_t| / Σ|R_t|(1 − d_t), where d_t is the fraction of reachable states that fail. Nothing about how earlier pruning propagates needs to be modelled. This is an empirical observation at these n.
2. **Dangling chains do most of it.** A dangling chain is one whose other end has already left the frontier, so that end is one of the path's two ends. States with more than two dangling chains make up 31–75% of all dead states, and the share rises with n. Both other terms, frontier vertices with one neighbour left and future vertices with one usable neighbour, rarely kill a state on their own.

   One fact here is proved: **the number of dangling chains never decreases before the last step**, because any transition that removed one would close the path. So a state with three dangling chains has only dead descendants. This explains why the dead fraction rises along a run.
3. **The independence predictor is accurate.** Treat the three terms of the endpoint budget as independent, using each one's distribution over the reachable states. This predicts the dead fraction to within 0.5–2.9 percentage points, and ρ to within 1–6% for n ≥ 31 (13% at n = 30). The open step is predicting those three distributions from the graph and ordering without running the DP. I suggest a model for that in the results file, but haven't tried it.
4. **Our tests are close to exact completability.** The pruned DP keeps 1.2–2.2 times as many states as actually lie on a Hamiltonian path, mostly 1.2–1.7. So no better necessary condition could reduce the states by more than that. Whether this gap grows with n needs a C version of the backward pass; the Python code stops being practical around n = 44.

**Experiment 2: 14 pathwidth-optimal orderings per n, n = 50, 52, 54, 56**

5. **The choice of ordering matters.** Summed over all steps, the number of states varies by 1.4–3.0× across these orderings without pruning, and 1.4–2.2× with it. The gain itself varies by about ±15% around its mean at fixed n.
6. **Pruning narrows the differences.** Orderings that are worse without pruning gain more from it.
7. **The ranking barely changes.** The rank correlation between unpruned and pruned state counts is 0.89–0.96. The best ordering is the same with and without pruning at 3 of the 4 n; at n = 54 the two best differ by 3.5%. So refitting the work model for pruning (experiment 3) looks low-value at these n, although its time predictions are now off by the factor ρ.
8. **No ordering-only feature predicts the gain well yet.** The best is the number of forced-end opportunities, rank correlation 0.52–0.87 with ρ. That gets the direction right but is too weak to give ρ within a small factor.

The code is `hamiltonian/claude/prune_study.py`, and the raw results and tables are in `data/prune_study/`; the analysis file can be regenerated from the raw results.

One problem with the file transfer to your machine: an earlier copy of
`prune_study.py` arrived on your machine stale, without my last
edits. Experiment 1 was run with that copy. It differs only in
skipping one sanity check (that every completable state is also in the
pruned table) and doing a redundant extra pass, so the numbers
stand. The file in the repo is now the current version, and I
confirmed the copies match.

Question
========
Yes, please resume.

Answer
======
The time isn't going into finding the minimum pathwidth. It goes into the second stage, which picks the cheapest ordering among all the pathwidth-optimal ones. For square grids that stage blows up. I timed the k×k grid in the Linux VM with the current defaults (kpw ordering, DSL engine, work-model cost):

| grid | pw | DAG nodes | search for min pw | choosing the ordering | Pareto labels |
|---|---|---|---|---|---|
| 7×7 | 7 | 20 k | 0.0 s | 0.5 s | 148 |
| 8×8 | 8 | 80 k | 0.2 s | 5.2 s | 487 |
| 9×9 | 9 | 318 k | 0.7 s | 86.8 s | 2200 |
| 10×10 | 10 | 1.25 M | 7.4 s | (not run to completion) | |

The pathwidth search stays fast: 7.4 s at 10×10. The ordering stage multiplies by roughly 10–17 per unit of k, so 10×10 would take something like 15–25 minutes, and probably more, since the growth rate is itself increasing. That's an extrapolation; I didn't run it. The cause is the number of Pareto labels kept per DAG node, about 4.5× more per unit of k. The work-model cost doesn't decompose along the DAG, so the optimiser has to keep every non-dominated partial cost. A grid has an enormous number of nearly equivalent pathwidth-optimal orderings, so very little gets dominated. The square-sum graphs needed only 26–318 labels, which is why we never saw this there.

Capping the labels with `--kpw-max-labels` loses almost nothing:

| grid | labels | time | work value |
|---|---|---|---|
| 8×8 | all (487) | 5.2 s | 7818 |
| 8×8 | 8 | 1.0 s | 7818 |
| 9×9 | all (2200) | 86.8 s | 1.794e5 |
| 9×9 | 32 | 9.8 s | 1.794e5 |
| 9×9 | 8 | 7.6 s | 1.817e5 (+1.3%) |
| 10×10 | 16 | 45.3 s | 1.368e7 |

With a cap, the result is no longer guaranteed optimal, and the log marks it "(truncated)". In these cases the cap found the optimum or came within 1.3% of it.

For this graph, I'd run it with:
```
ham_count --graph data/Dimacs/grid_10_10.dimacs --sort-merge --kpw-max-labels 32
```
Two caveats:
- **The work model wasn't fitted on grids.** It was fitted on square-sum graphs, so its fine distinctions between grid orderings mean little anyway.
- **The ordering choice matters less here.** A grid at pathwidth 10 is a small DP, and the ordering effects we measured were at most 1.4–3× on square-sum graphs. A cheap cost is a reasonable alternative, e.g. `--kpw-cost v2`; I haven't timed that.

A real fix belongs in `ham_kpw`. Two options:
- a default cap when none is given, e.g. 256 labels, with a warning saying the result may not be optimal;
- a time budget that falls back to a cap once it's exceeded.

I'd write the design note first, as usual. Should I?

Question
========
Write the design note.

The n=63 run for the square graph finished on the M3pro/18GB
laptop. It's in `new_63_prune.txt`

Answer
======
Now the design note:

I've written the design note for bounding the ordering stage, and your n = 63 run checks out.

**The design note** is `doc/kpw_label_cap_design.md`; nothing is implemented yet.
- **Progressive cap, new default:** when `--kpw-max-labels` isn't given, the optimiser runs with caps of 64, 512, 4096 labels and then none. It stops at the first run that isn't truncated, which is the exact optimum. If the time budget runs out first, it stops and keeps the best ordering found so far, with a warning that it isn't proven optimal.
- **Budget:** a new `--kpw-time-budget SECONDS`, default 60, covering only the ordering stage. Before each further run it predicts that run's time from the previous ones and skips it if it would exceed the budget. A run can't be interrupted once started, so this prediction is what keeps within the budget.
- **Explicit caps:** `--kpw-max-labels L` behaves exactly as now, and `--kpw-max-labels 0` means no cap and no budget.
- **Logging:** the log line lists each cap tried, with its time and value, and says whether the result is exact.
- **Effect:** G_n needed 26–318 labels in the runs I checked, so the default should normally still finish exactly within one or two runs. Grids would get a near-optimal ordering in about a minute instead of 15–25 minutes or more.

I added two cap measurements on the 9×9 grid. With 128 labels it took 24.4 s and with 512 labels 56.4 s, both reaching the exact optimum's value (uncapped: 86.8 s). So a smaller cap is cheaper but not proportionally so, and the result often matches the optimum even when the solver can't certify it.

**n = 63 (`new_63_prune.txt`)** is correct: 121460168051419, matching `data/b071983.txt`. It took 622.9 s, against 1162 s on the 64-core Linux machine without pruning. The run summed 3.25 G states over all steps, its largest table had 176 M states (step 41), and peak memory was 10.0 GB.

Steps 39–42 each wrote about 1 GB of runs to disk, so on 18 GB n = 63
is at the edge of fitting in RAM. Most of the memory pressure is the
fixed worker buffers: 6 workers × 2 × 32 M entries × 16 bytes ≈ 6.4
GB. Halving `SM_WORKER_CAP` in `yaml/new-machine.yaml` to 16 M would
free about 3.2 GB, which should avoid spilling at n = 63 and probably
at n = 64. The cost is more, smaller sorted batches for the merge to
combine; I don't know how much that costs at these sizes.

Question
========
Implement the caps as described in the design note

Answer
======
The progressive caps are in, and `grid_10_10` now runs end to end. The ordering took 13.5 s with a 20 s budget, the DP 4.2 s, and the count is 730044829512632, which equals A120443, the number of (undirected) Hamiltonian paths in the n X n grid graph, at n = 10.

**What changed:**
- **`ham_kpw.kpw_order`:** with no `max_labels`, it now uses the progressive cap. It runs with caps of 64, 512 and 4096 labels, then uncapped. It stops at the first exact result, or skips any run predicted to exceed `time_budget`, which defaults to 60 s. The first run always completes. `max_labels=0` means uncapped and always exact; `L > 0` is one run with cap L, as before. `kpw_candidates` passes the budget through.
- **Log line:** the `kpw:` line now lists each cap with its time and value, and says why it stopped. For example, for the 10×10 grid: `caps=64:60.8s/1.304e+07 stop=budget … (truncated; not proven optimal)`.
- **`ham_count`:** there is a new `--kpw-time-budget SECS`, and the help for `--kpw-max-labels` explains the three modes.
- **The C file:** the per-step `[prune]` lines are now printed only with `-v` or `--instrument`, because they were cluttering normal runs.

**Measured in the VM**, with defaults unless noted:

| graph | runs | result |
|---|---|---|
| G_58 | 64 (truncated), then 512 | exact, 5.9 s (2.9 s uncapped) |
| G_63 | 64 (truncated), then 512 | exact, 17.1 s |
| 8×8 grid | 64 (truncated), then 512 | exact, 3.9 s (5.2 s uncapped) |
| 9×9 grid, 15 s budget | 64 | stopped at budget, 10.6 s; same value as the true optimum (86.8 s uncapped), but not certified |
| 10×10 grid | 64 | stopped at budget, 60.8 s, value 1.304e7 |

One correction to my design note: square-sum graphs usually take **two** runs, not one. They need 26–318 labels, so the 64-label run is truncated and the 512-label run is exact. The ordering stage therefore costs about twice what an uncapped run would, up to about 9 s extra at n = 63, which is negligible next to the DP. I've corrected the note and added a results section to it.

**Tests:** I added `test_progressive_equals_uncapped` (G_40, G_48 and G_56, both engines, same ordering and value as uncapped), `test_progressive_budget_stops_on_grid` and `test_explicit_cap_single_run`. All of `tests/test_kpw.py` passes: 50 passed, 7 skipped.

On the VM, `ham_count` doesn't find `work_model.json` at its default
path, so it falls back to the v7 cost. On your Mac the work model is
found, so you'll see the work cost instead.

Question
========
Re: your suggestion of halving `SM_WORKER_CAP`. Can this be figured out
dynamically by the program instead of informed guessing and rerun?

Answer
======
Yes. The program already has everything it needs to choose the buffer size at each step. Once a step's input table has been built it knows the input size, n_back, its RAM budget, and how much output the previous steps produced per input state. The worker buffers are also freed and reallocated at every step (`ham_dp_c.c` line ~3830), so the size could differ from step to step at no cost. Today `SM_WORKER_CAP` is one fixed number for the whole run, and at n = 63 it reserved 6.4 GB of buffers on an 18 GB machine.

To find out what the buffer size actually costs, I ran n = 58 in the VM with two sizes, same ordering:

| SM_WORKER_CAP | DP time | generate | per-worker sorts | merge | runs per step (max) | duplicates removed within a run |
|---|---|---|---|---|---|---|
| 32 M entries (512 MB) | 131.7 s | 94.8 s | 19.9 s | 18.1 s | 4 | up to 1.74× |
| 1 M entries (16 MB) | 125.7 s | 85.1 s | 14.8 s | 25.9 s | 24 | up to 1.16× |

These are single runs in the VM, so a few seconds either way is noise. The pattern is what matters:
- **Smaller buffers make the sorts cheaper**, since a 16 MB buffer sits much closer to cache.
- **Smaller buffers make the merge dearer**, with 6× as many sorted runs to combine.
- **Smaller buffers remove fewer duplicates before writing a run.** Each run then holds more entries, so part of the memory saved on buffers comes back as larger runs.

Overall, at this size, a 32-fold reduction in buffer size cost nothing in time. So the buffer size is mainly a memory decision, and it's one that can be made per step.

**How the rule would work**, at the start of each step:
1. **Predict the step's output.** Use the input size times the output-per-input ratio seen at earlier steps with the same n_back, falling back to 2^n_back.
2. **Never make a buffer larger than one worker's share of that output.** Beyond that it only wastes memory. At n = 58 every step fit in a single 32 M buffer, so nearly all of each 512 MB buffer was unused.
3. **Take the largest size**, up to the yaml value, whose predicted total fits the budget: input table + buffers + runs (corrected for the weaker in-run dedup at that size) + merge reserve.
4. **If no size fits, spilling is unavoidable.** Then choose the size that minimises the predicted spill, without exceeding a maximum number of runs, so the merge doesn't degrade.

`SM_WORKER_CAP` in the yaml would then become an upper limit, not a fixed value. For your n = 63 run, steps 39–42 would have chosen about 16 M and avoided the roughly 1 GB spills. That is a prediction; it can't be checked until it's implemented.

One more option, which I'd leave for later: let workers shrink their buffers in the middle of a step when the RAM-resident runs approach the spill limit. That reacts to bad predictions, but it is more intricate code.

Following your usual practice, I'd write this up as a design note
first: the rule, the memory model with the dedup correction, where it
goes in `sm_fused_sweep`, the log fields, and the tests. Shall I?

Answer
======
Write the design note.

The n=63 run with SM_WORKER_CAP halved is in `new_63_prune_capped.txt`

Answer
======
Halving `SM_WORKER_CAP` did what the design note predicts: nothing spilled. Both runs give the correct count, 121460168051419, with the same build, ordering and settings except the buffer size.

| n = 63, M3 Pro 18 GB, 6 threads | 32 M buffers | 16 M buffers |
|---|---|---|
| DP time | 622.9 s | 601.1 s |
| generate | 492 s | 489 s |
| per-worker sorts (flushes) | 82 s | 57 s |
| merge | 51 s | 54 s |
| most runs in one step | 18 | 36 |
| steps that spilled to disk | 4 (≈ 1 GB each) | 0 |
| smallest spill limit | 5.17 GB | 8.17 GB |
| peak RSS | 10.01 GB | 9.36 GB |

- **The spill disappeared.** The smallest spill limit rose by 3.0 GB, the 3.2 GB of buffers freed minus a little elsewhere. I had estimated about 8.4 GB for step 41 from the earlier log, and the actual minimum over all steps was 8.17 GB, so the memory model holds up. Steps 39–42 needed at most about 6.4 GB of runs, so they now fit with room to spare.
- **Time improved by only 22 s (3.5%), about the size of run-to-run noise.** The gain is all in the sorts: no spill writes, and smaller buffers that sit closer to cache. The merge got 3 s slower with twice as many runs. Generating states, about 80% of the time, is unchanged.
- **Peak RSS fell by 0.65 GB**, not the full 3.2 GB freed from the buffers. The peak is now probably set by the merge phase (input table plus runs plus output) rather than by generation.

So on this machine n = 63 was only just over the memory edge, and 16 M is clearly the better fixed setting. That is exactly what the per-step rule would have chosen for the steps that matter. This run supports the design rather than replacing it. A fixed 16 M will spill again at some larger n, while the automatic rule keeps buffers as large as memory allows when there's room and shrinks them when there isn't.

For now, keep `SM_WORKER_CAP: 16777216` in `yaml/new-machine.yaml` for
n = 64 and beyond. Shall I implement the automatic version as
described in the note?

Question
========
Implement the automatic version

The parameters in `work_model.json` are determined by analyzing a few
runs.  Is it possible to come up with an informative model, and use
that to determined parameters. I'm concerned that the paucity or bias
of the run data might cause the choice of parameters to be bad.


Answer
======
The automatic buffer size is implemented and tested, and its design note is updated (`doc/worker_cap_design.md`). I've also looked into your work-model question: the data behind the model is thinner than it looks, and our own experiments show it costing up to 18%.

**What's implemented**
- **One change from the design:** each step's output is predicted by **sampling**, not from history. Before the workers start, the step's transitions, eliminations and pruning are run on up to 65,536 evenly spaced input states, and the count is scaled up to the full input. History had no data at the first step with a new n_back, exactly where the 2^n_back fallback is too high. Sampling costs a few milliseconds per step. At n = 57 it predicted the output exactly to the precision logged (`pred=4M actual=4M`).
- **The rule:** the buffer size C is the largest power of two between `SM_WORKER_CAP_MIN` (default 1 M entries) and `SM_WORKER_CAP` (now the maximum) that fits the budget, starting from one worker's share plus 25%. If nothing fits, C is the minimum.
- **Options:**
  - `ham_count --worker-cap {auto,fixed}`, default `auto`;
  - yaml keys `SM_WORKER_CAP_MIN` and `SM_MAX_RUNS`, printed in the header.
- **Logging:**
  - `--instrument` prints a `cap:` line per step;
  - the `-v` step tag now shows what actually happened, `[sm]`, `[sm+spill k/K]` or `[ext]`, replacing the stale `[ext]`.
- **Checks:**
  - counts for n = 30–50 are identical under `auto` and `fixed`;
  - the new `tests/test_worker_cap.py` checks that the per-step checksums are identical across five settings of cap and policy;
  - with a forced 300 MB budget, `fixed` spills and `auto` doesn't;
  - n = 57 with a 600 MB budget: `fixed` spilled at every step, `auto` at none, same count.
  - The merge, CRT and build-cache tests pass, as do two of the correctness tests. The remaining correctness tests ran too long for the VM's time limit, so I didn't run them after this change.
- **A caveat on my earlier measurement:** the VM has only 3 GB of RAM, so its merge budget is zero and every run in my 32 M vs 1 M comparison spilled to disk. That comparison still shows the sort/merge trade-off, but it isn't a measurement of the in-RAM case. I've added this caveat to the note.
- **Still to measure:** `auto` vs `fixed` timings on your M3 Pro at n = 61–63.

**Your question about `work_model.json`.** Your concern is justified, and more specifically than you may think:
- **All 9 fitting logs are n = 60.** They contribute 407 steps, but they are 9 orderings of one graph.
- **The out-of-sample check means nothing.** `r2_leave_one_n_out` equals the in-sample R² (0.894) because there is only one n to leave out.
- **The data is biased.** The logs are unpruned runs, from orderings chosen by earlier SA/MaxSAT experiments, not representative samples of the pathwidth-optimal orderings it now ranks.
- **It costs us.** In experiment 2, the work-optimal ordering was the best pruned ordering only at n = 56. At n = 50, 52 and 54 other pathwidth-optimal orderings beat it by 4%, 9% and 18% in total pruned states.

**What would improve it**, in increasing order of ambition:
1. **Better data and an honest check.** The experiment-2 code already produces per-step state counts for uniform samples of pathwidth-optimal orderings, cheaply, pruned and unpruned. Refit across many n, say 44–58, validate by leaving out a whole n, and score by what actually matters: how well the model ranks orderings, not R² per step.
2. **A model built from the DP's mechanics.** Replace the 11-term free regression with a few factors that have a meaning:
   - expansion of 2^n_back, times the fraction of back-edge subsets that are valid;
   - collapse from eliminations;
   - survival under pruning, which the dangling-chain lemma and the independence predictor already describe.

   Their parameters would be estimated with shrinkage towards the values the mechanics imply, so sparse or biased data can't push them far.
3. **Measuring instead of predicting.** The sampler I just wrote estimates a step's output from its actual input. Combined with a partial DP over the first k steps (`--kpw-candidates` already ranks candidates by a partial DP), it could rank a handful of candidate orderings directly, with no fitted model.

I'd start with option 1, since it tells us how good or bad the current
model is before anything gets redesigned. Shall I write it up as a
design note?

Question
========
Write a design note

Answer
======
I've written the design note: `doc/work_model_redesign.md`. It sets out three phases, with a decision point after the first.

**Phase 1: better data and an honest check (do first).**
- **Data:** for n = 44–56, take about 20 orderings per n: the work, v7 and v2 optima, the 3 best under v2, and 16 uniform samples from the pathwidth-optimal DAG. Run the C DP on each with and without pruning, and record the per-step state counts. The n = 50–56 data from experiment 2 already covers part of this.
- **Target:** the quantity kpw actually minimises, Σ_t s_t·2^{n_back}, measured on pruned runs.
- **Validation:** leave one n out. The metrics are rank correlation between predicted and actual cost over the orderings, regret of the model's pick against the best sampled ordering, and regret of its exact optimum over the whole DAG, which is what matters in production. Per-step RMSE is reported but not used to decide.
- **Baselines:** the current model, a refit of the same model on the new data, v7, v2, and the frontier sum.
- **Decision rule:** adopt the refit model only if its median regret improves and no held-out n is more than 5% worse.
- **Code fix:** `work_model.py` will report a leave-one-n-out score only when the fit covers at least two values of n.

**Phase 2: a model built from the DP's mechanics, only if Phase 1 leaves real regret (above about 5%).** Per-step growth is split into three factors:
- **Expansion:** how many back-edge subsets are valid, from a simple model of how many frontier vertices are interior or chain ends.
- **Deduplication:** a log-Bell bound with a coefficient whose prior is centred at 1.
- **Pruning survival:** from the independence predictor and the dangling-chain lemma.

The few parameters are fitted with Bayesian shrinkage towards their mechanistic values, so sparse or biased data can't pull them far. This is labelled as research.

**Phase 3: ranking by measurement.** Use the Phase 1 data to check whether a partial DP over the first k steps (what `--kpw-candidates` already does) ranks orderings in the same order as their full totals. If it does, ranking a short list of candidates directly avoids having a model at all.

**Limits stated in the note:** validation only goes up to n =
56–60. The "best" ordering is the best of about 20 samples, not the
true optimum, so the true regret could be larger. The targets are
state counts, so the VM's 3 GB of RAM doesn't affect them.

Question
========
Re: 2^{n_back}: I understand that n_back is the relevant set size, but
is there an argument for c^{n_back} for c different from 2?

Answer
======
Not 2 exactly. The real per-step cost isn't of the form c^{n_back} at all: 2^{n_back} counts work the code does but doesn't need to do.

First, a correction to the premise. In our DP, n_back is the number of **back-edges of the vertex being introduced**, its edges to vertices already on the frontier. It isn't the size of a Kobayashi relevant set, which is a different notion. The sweep loops over all 2^{n_back} subsets of those edges for every input state, which is where the 2^{n_back} in W = Σ s_t·2^{nb_t} comes from.

**A valid subset has at most 2 edges.** This follows from the transition rules. The new vertex v enters with no edges. After one chosen edge it is a chain end, and after two it is interior. A third edge at v is always rejected, because `apply_edge` refuses an interior endpoint. So each input state produces at most

  1 + n_back + C(n_back, 2)

outputs: 2, 4, 7 and 11 for n_back = 1–4. That grows quadratically, not exponentially. The other 2^{n_back} − (that number) subsets are enumerated and then rejected.

**What the n = 61 logs show** (steps with at least 20 M input states, averaged by n_back):

| n_back | steps | compute ms per M inputs, pruned | written per input, pruned | written per input, unpruned | 2^{nb} | 1 + nb + C(nb,2) |
|---|---|---|---|---|---|---|
| 1 | 2 | 42 | 1.67 | 1.85 | 2 | 2 |
| 2 | 11 | 111 | 1.69 | 2.24 | 4 | 4 |
| 3 | 5 | 220 | 2.03 | 3.10 | 8 | 7 |
| 4 | 1 | 359 | 0.42 | 0.66 | 16 | 11 |

- **Generation cost does grow by about 2 per back-edge** (the per-step ratios are 2.6, 2.0 and 1.6). The code really does walk through all 2^{n_back} subsets, so c ≈ 2 is a fair description of the current generation time. The nb = 4 row rests on a single step.
- **The number of outputs barely depends on n_back** (about 1.7–2 per input, lower at nb = 4 where many vertices are eliminated). That number is what drives the sorting, the merging and the memory, and the model already captures it through s_{t+1}.

So the honest per-step cost has two parts: an enumeration term in 2^{n_back}, which is cheap per subset because invalid ones are rejected early, and a much more expensive term per output. One exponent c can't fit both, and the fitted c would differ between pruned and unpruned runs.

**Two consequences:**
1. **A code change.** The sweep could enumerate only the subsets of size ≤ 2. Generation would then cost in proportion to 1 + nb + C(nb, 2) instead of 2^{nb}. For G_n, where n_back ≤ 4, the saving is modest: at most 16 against 11 attempts, and fewer edge applications per attempt. For graphs with more back-edges, such as knight graphs or other orderings, it would be large: at n_back = 8 it is 37 against 256. The results can't change, since the skipped subsets are exactly the ones always rejected.
2. **A better cost model needs no fixed c.** The exact DAG optimiser accepts any nonnegative per-step multiplier e_t of the carried state count, the e of the (a, e, k) form. So the cost can be e_t = α·(subsets enumerated at step t) + β·(expected outputs per input). α and β, or even a small table indexed by n_back, can be fitted to the measured per-step generation, sort and merge times, which the instrumented logs already record. Fitting e_t this way belongs in Phase 1 of the work-model note as an extra target, next to state counts.

Shall I add both to the design notes (the enumeration change as its
own short note, the cost form to the work-model note), or go straight
to implementing the enumeration change, since it's small and can't
change any result?

Question
========
Write the design notes (for my records), but also go straight to
implementing the enumeration change.

Answer
======
I'll write a short note for the subset enumeration, then save per-step checksums from the current code, so the change can be compared step by step afterwards.

Baseline saved. Now the change:

Per-step digests and all counts (paths and cycles, sort-merge and EH backends) are identical. Now the back-edge-heavy tests and a timing comparison:

The test that previously ran past the VM's 3-minute limit (`test_many_back_edges[2]`, graphs with a hub vertex of about 9 back-edges) now passes in 39 s. Remaining tests and a G_n timing:

The change is in place. Now the two notes for your records:

The sweep now enumerates only the back-edge subsets of size ≤ 2, and every count and per-step table is unchanged. The two design notes are written.

**Why it's safe (proved in the note):** the new vertex starts with degree 0. After two accepted edges it is interior, or the key is `KEY_CLOSED` at the last step, and `apply_edge` rejects any further edge in both cases. So every subset of size ≥ 3 always failed. Cycle counting only fires on an edge with nothing after it in the subset, so those subsets never added a cycle either. Within each subset the edges are still applied in increasing order.

**The change:** a mask list, the empty set, then singletons, then pairs, used in the three places that looped over all 2^{n_back} subsets:
- `sm_worker_runs`, the sort-merge DP;
- `fused_sweep`, the EH backend;
- `sm_sample_outputs`, the worker-cap sampler.

That's 1 + n_back + C(n_back, 2) masks: 11 instead of 16 at n_back = 4, and 37 instead of 256 at n_back = 8. The legacy15 variant is untouched.

**Checks:**
- **Identical tables:** per-step checksums are identical before and after for G_41 (BFS ordering, pruned and unpruned), G_50 (kpw ordering, both modes) and G_36.
- **Identical totals:** paths and cycles, on both the sort-merge and EH backends.
- **Tests:** the correctness tests (including the comparisons with Held-Karp) and the merge, CRT, worker-cap and kpw tests all pass.

**Effect:**
- **G_58, n_back ≤ 4:** generating states took 94.8 s before and 83.4 s after (−12%). Total DP time went from 131.7 s to 128.9 s, which is within noise for single VM runs.
- **Graphs with many back-edges:** `test_many_back_edges[2]`, whose random graphs have a hub vertex with about 9 back-edges, used to exceed the VM's 3-minute limit. It now takes 39 s.

**The notes:**
- `doc/subset_enumeration_design.md` has the proof, the change, the verification and the timings.
- `doc/work_model_redesign.md` gains a section on the per-step cost multiplier, between Phase 1 and Phase 2:
  - 2^{n_back} no longer describes the code;
  - the cost is better written as α·(masks per input) + β·(outputs per input), using the n = 61 data on how many outputs each input produces;
  - the exact DAG optimiser accepts any nonnegative per-step multiplier, so no c^{n_back} form is needed;
  - fitting α and β needs timings from runs that fit in RAM, so it has to be done on the Macs rather than in the VM.

**Before your next runs:** the C source changed twice today, for the worker-cap code and then this enumeration change. Your next run will recompile automatically, and the log header shows the new build key. Your n = 64 run would be a good first test of both changes together: `--worker-cap auto`, the default, with `--instrument` to get the per-step buffer-size line.

Question
========
Here's n=63 with the new code. It took essentially the same time as
with the previous code, but never used external storage
`new_63_prune_new.txt`

Answer
======
That matches what I'd expect: no spills, a count that matches `data/b071983.txt` (121460168051419), and about the same time. That's because your yaml still caps the buffers at 16 M, so on the big steps `auto` chose exactly what the hand-set value was already giving.

| n = 63, M3 Pro 18 GB | 32 M fixed | 16 M fixed | new code (`auto`, max 16 M) |
|---|---|---|---|
| DP time | 622.9 s | 601.1 s | 599.4 s |
| generate | 492 s | 489 s | 479 s |
| per-worker sorts | 82 s | 57 s | 62 s |
| merge | 51 s | 54 s | 56 s |
| steps that spilled | 4 | 0 | 0 |
| peak RSS | 10.01 GB | 9.36 GB | 9.16 GB |

What the log shows about the new code:
- **The buffer choice.** It picked 16 M, the yaml maximum, on 32 steps; 25 of those wanted more than that (one worker's share reached 100 M). 1 M on 26 small steps, and 2–8 M on 5 intermediate ones. On every step it judged that the plan fit in RAM, and no step spilled. So the gain over the hand-set 16 M is only the smaller buffers on small steps, which is why peak RSS fell a little and time didn't change.
- **The output prediction is accurate.** On all 29 steps with more than 50 M contributions, the sampled estimate was within 1% of the actual output (e.g. `pred=509M actual=509M`).
- **The subset change gained only about 2% in state generation (489 → 479 s)**, within noise. That's expected for G_n, where n_back ≤ 4: 11 masks instead of 16 at most, and the rejected subsets were cheap anyway. The big gains are on graphs with many back-edges.
- **Headroom.** The largest resident runs reached 6.85 GB against the smallest spill limit of 8.17 GB, so n = 63 fits with about 1.3 GB to spare.

**For n = 64:** if its tables grow by the 1.3–1.7× seen from 61 to 63, the runs at the peak steps would need roughly 9–12 GB. That's more than this machine can hold even with smaller buffers. `auto` will then drop the buffer size towards 1 M on those steps, which frees about 3 GB, and the rest will spill. Expect some spilling at n = 64 on 18 GB, but less than a fixed setting would give. This is an extrapolation.

You can now set `SM_WORKER_CAP` back to 32 M (or leave it out) in
`yaml/new-machine.yaml`. `auto` treats it only as an upper limit and
shrinks the buffers itself when memory is short, so the hand-tuned
value is no longer needed.

Question
========
I've wondered about the following: The inclusion-exclusion approaches
to counting Hamiltonian paths have the advantage that they don't use
much storage, but they have a bad dependence on n. Is there some
possibility of using a hybrid algorithm - somehow to use
inclusion-exclusion on small parts, and then use dynamic programming
to reassemble them?

Answer
======
Partly. The inclusion–exclusion part buys little here, but the "split into pieces and reassemble" part does, because the DP is linear. That gives a real way to trade time for memory, and it would also let one count be spread over several machines.

**Why plain inclusion–exclusion doesn't combine well with the DP.** Karp-style inclusion–exclusion gets polynomial space because it never represents an interface: it sums, over subsets X of the vertices, walk counts that need only a current endpoint. Our DP's memory is already exactly one interface's worth: the table at the widest step is the set of frontier configurations at that cut. Any scheme that computes pieces separately and joins them by DP has to hold, at each cut where pieces meet, a value for every interface configuration that occurs there. So it cannot use less memory than our DP does at those cuts. It can only gain in one of two ways:

1. **Join at narrower cuts and recompute in between.** This is the classical trade. As one survey puts it, there is a simple tradeoff trick, first observed by Lokshtanov et al. [38], which can often be used to reduce the space complexity to polynomial at the cost of increasing the time complexity.
2. **Compress the interface algebraically**, storing fewer numbers per cut than there are configurations. This is where inclusion–exclusion-style ideas really enter. The relevant theory is sharp:
   - The rank of M_k over the rationals is 4^k / poly(k), where M_k is the matrix recording which pairs of perfect matchings join into a single cycle.
   - As a consequence, … Hamiltonian cycles cannot be counted in time O^*((6-ϵ)^pw) for any ϵ>0 unless SETH fails. This bound is tight due to a O∗(6^pw) time algorithm by Bodlaender et al. (ICALP 2013).

   That algorithm works with a basis of size about the rank in place of all pairings. These are worst-case results, though. Our actual tables (about 1.5 × 10^8 states at pathwidth 14, after pruning) are far smaller than the worst case, so I doubt a change of basis would shrink them in practice, and it would make each state dense. This is my judgement, not a measurement.

On polynomial space itself, the theory is discouraging for path decompositions. Pilipczuk and Wrochna relate the question to a conjecture that the Longest Common Subsequence problem parameterized by the number of input strings does not admit an algorithm that simultaneously uses XP time and FPT space. In other words, exponential-in-width space is probably unavoidable for any decomposition-based method. Tree-depth is the exception, but for G_n it is at least the pathwidth plus one, and the time cost of recursing to that depth would be prohibitive.

**What does work for us: batching through the wide region.** Each step is a linear map, from the table at one step to the table at the next. Take two steps a < b around the peak, where the tables at a and b are smaller than the peak. Then:
- split the table at step a into k batches;
- run each batch separately through steps a+1 … b;
- add the k resulting tables together at step b (one more sort-merge) and continue.

The result is exactly the same, by linearity. The peak memory becomes about the step-a and step-b tables plus the largest intermediate table of one batch, instead of the full peak table. The price is duplicated work: two batches can produce the same state before step b, and the merge that would have combined them happens only at b. The duplication factor is Σ_batches |states| / |all states|, step by step. It is a measurable number, and it decides whether this beats spilling to disk.

Two side benefits:
- **Several machines.** Batches never interact until step b, so a run too large for any one machine could be split across the iMac, the M2 and the Linux box, with only the step-b tables brought together.
- **Choosing the batches.** Splitting by hash is the default. Splitting by the status of frontier vertices that persist until step b might reduce the duplication; I haven't checked whether such a split exists.

**What it depends on, honestly:**
- **Narrow cuts.** The memory gain needs a step before the peak, and one after it, whose tables are clearly smaller than the peak. In the n = 61 and 63 logs, the tables stay at 130–176 M states for many steps around the peak, so the narrow cuts may be some distance from it. That makes the duplication worse.
- **Duplication.** Deduplication reduces the raw output by about 1.6–1.7× per step at these sizes, so a lot of merging does happen and could be lost between batches.
- **Exact equality.** The algebra guarantees it. Measuring the duplication factor for k = 2, 4 and 8 on n = 58–61 would show whether the scheme pays.

If it helps, I can write this up as a design note: choosing a and b,
batching, accumulation, and the duplication measurement. The
measurement needs only a small C entry point that runs a range of
steps from a given input table, plus a driver. Shall I?

Question
========
Write a design note. Since this is more speculative it requires a
deeper analysis

Here's the results of n=64 with the new code on the M3Pro/18GB laptop: `new_64_prune_new.txt`

Answer
======
Here is the design note, with the measurements from n = 63's step profile, the exact duplication runs at n = 36 and 41, and the n = 64 result folded in:

**n = 64** is correct (329054896751390) and took 866.9 s on the 18 GB laptop, against 1551 s for the unpruned run on the 64-core Linux machine. **It never spilled**, and I had predicted it would. The automatic buffer sizing dropped the buffers to 2–8 M entries on the peak steps. The resident runs reached 9.95 GB against a spill limit of 10.17 GB, and peak memory was 9.75 GB. The memory limit on this machine is therefore at least one n further out than I estimated. From n = 63 to 64 the time grew 1.45× and the total number of states 1.43×.

**The hybrid analysis** is in `doc/hybrid_memory_design.md`. In short, the hybrid schemes don't pay for G_n, and the sound way past RAM is to keep the tables on SSD.

1. **Where savings could come from.** Joining a prefix and a suffix at a cut needs a number for every configuration that occurs at the cut, unless the join matrix is factored. So a hybrid can only save memory by joining where few configurations occur, by recomputing instead of storing, or by factoring the join. Inclusion–exclusion does the second completely, at a cost of 2^n. The factoring route is the rank theory: the matching-compatibility matrix on k slots has rank about 4^k, and at our frontier sizes that's about as large as our actual tables.
2. **The peak is a plateau, not a spike.** At n = 63 the table stays within 17% of its peak for 13 consecutive steps (34–46). A cut-based scheme therefore needs windows of at least 14 steps.
3. **Splitting the input into batches** is exact, since the DP is linear, but a state reached from several batches gets computed once per batch. I measured this exactly with the Python DP at n = 36 and 41. Over an 8-step window, halving the per-batch peak costs about 3× the work, and quartering it about 6×, and the cost grows with the window length. For the 14-step windows n = 63 would need, I expect it to be worse still; that's not measured.

   A split with no duplicated work exists only if some vertex stays on the frontier through the whole window without gaining a neighbour. At n = 63, no window covering the plateau has such a vertex.
4. **Meet-in-the-middle and inclusion–exclusion within blocks** don't help. The plateau makes the forward table near its peak at any interior cut, and inclusion–exclusion costs 2^{block size} per transfer entry.
5. **What works: out-of-core sort-merge.** This keeps the per-step merge, so no work is duplicated, but streams the tables to and from SSD. RAM then no longer depends on table size. At the n = 64 peak that's about 27 GB of SSD traffic per step, roughly 5–9 s at Mac SSD speeds against about 20 s of generation. That's an estimate, not measured. Spreading a run over several machines fits the same design, partitioned by hash, but needs about 10 GB of network traffic per step, so it only pays on 10 GbE.

The note ends with three experiments:
- the duplication over a window covering the whole plateau, at n = 50–56;
- a prototype of SSD-resident tables at n = 61 with an artificially small memory budget;
- fitting how the plateau grows with n, to predict when each machine
  would need the SSD version.
  
Question
========
Here's n=65 `new_65_prune_new.txt` Strangely it took less time than
n=64.

Answer
======
It isn't strange once you look at the tables. n = 65 had far fewer states in total, because its high-water region is much shorter, though taller. The count is correct: 780444607816976.

| M3 Pro, 18 GB, same code | n = 63 | n = 64 | n = 65 |
|---|---|---|---|
| DP time | 599 s | 867 s | 670 s |
| states, summed over all steps | 3.25 G | 4.65 G | 2.94 G |
| steps with > 100 M states | 15 | 24 | 10 |
| peak table | 176 M | 224 M (step 42) | 279 M (step 40) |
| profile (Σ frontier sizes) | 706 | 722 | 717 |
| steps that spilled | 0 | 0 | 2 (1.6 + 3.2 GB) |

- **Why n = 65 was faster.** At n = 64 the tables stay above 100 M states for 24 steps, a long plateau. At n = 65 they climb higher (279 M) but collapse after step 42, from 248 M to 59 M at step 43, a step where four back-edges arrive and several vertices are eliminated at once. Time follows the total number of states, 4.65 G against 2.94 G, not the peak or n. The square-sum graph changes as n grows, since each new vertex adds edges to existing ones and can shorten the plateau, so the difficulty needn't be monotone in n. The old unpruned Linux runs already hinted at this: 1551 s at n = 64 and 1643 s at n = 65, only 6% apart.
- **The work model missed this.** Its score for the chosen ordering rose from 160.6 at n = 64 to 165.5 at n = 65, while the actual state total fell by 37%. Comparing scores across different graphs isn't what it's designed for, since it is only meant to rank orderings of the same graph. Still, it's one more sign that its absolute values carry little information, which supports the validation plan in the work-model note.
- **n = 65 is at the memory wall.** Because its peak is taller, two
  steps spilled even with the smallest buffers (745 and 822 runs,
  against a limit of 1024). The resident runs sat at the spill limit
  (9.95 against 9.96 GB). The spills were small and cheap, but n = 66
  and beyond will need either more RAM or the SSD-resident tables from
  the hybrid note. That holds unless their tables also happen to
  collapse early; that depends on each graph and can't be predicted
  from n alone.
  
Question
========
In `data/linux_data` are a bunch of profile files. The three most
recent (from today) are from running the new code.

Answer
======
All three Linux runs give the right counts, and they are dramatically faster than before: n = 70 now takes 171 s, against 1635 s in the paper's table.

| Linux, 64 threads, new code | n = 61 | n = 64 | n = 70 |
|---|---|---|---|
| DP time | 104.4 s | 158.8 s | 171.3 s |
| paper's time (unpruned, older code) | 699 s | 1551 s | 1635 s |
| speed-up | 6.7× | 9.8× | 9.5× |
| states, summed over steps | 1.85 G | 2.91 G | 2.99 G |
| peak table | 195 M | 226 M | 239 M |
| generate / sort / merge | 68 / 11 / 24 s | 101 / 20 / 35 s | 110 / 21 / 39 s |
| steps that spilled | 0 | 0 | 0 |
| ordering stage | 29.9 s | 6.6 s | 8.0 s |

**A clean pruning comparison at n = 61.** Yesterday's `new_61_sm_new.txt` used the same ordering (same profile, 627, and work value 6.878e9) without pruning. It took 248.2 s with 6.10 G states. Today's pruned run took 104.4 s with 1.85 G states: 3.3× fewer states and 2.4× faster on 64 threads. Other changes landed in between (subset enumeration, automatic buffers), so not all of the 2.4× is pruning. The state ratio, though, is due to pruning alone.

**The two machines are using different work models, and so are choosing different orderings.** The ordering scores don't match: 6.878e9 and 2.938e10 on Linux, against 155 and 160.6 on the Mac. The profiles differ too: 694 on Linux against 722 on the Mac at n = 64. The `machine.yaml` path on Linux is `…/hamiltonian/claude/machine.yaml`, so its work model is presumably also the one in `hamiltonian/claude/`, while the Mac reads a different `work_model.json`. The difference matters a lot:

| n = 64 | Linux ordering | Mac ordering |
|---|---|---|
| states, summed over steps | 2.91 G | 4.65 G |
| steps with > 100 M states | (shorter plateau) | 24 |
| peak table | 226 M | 224 M |

**The Linux ordering is 1.6× less work, with the same peak.** That is a concrete case of the model-dependence you were worried about. It's also more evidence for the validation plan in `doc/work_model_redesign.md`: here two fits disagree by a factor of 1.6 in the actual work of the ordering they select.

Two practical points:
- **Use the same ordering on both machines.** Copy whichever work model is better, Linux's on this evidence, to both machines, or run the Mac with an explicit ordering file. Then the Mac and Linux timings can be compared directly.
- **Compare per state, not per run.** Per billion states, Linux takes about 55 s and the Mac about 186 s, a ratio of 3.4 for about 10× the threads. That fits the sort-merge being memory-bandwidth-bound rather than core-bound. It's a rough figure, because the orderings differ.

The progressive label cap behaved as designed on Linux. With its work model, n = 61 needs about 1000 labels, so stage 2 took three runs (caps 64, 512, 4096; 29.9 s in all) before reaching the exact optimum. n = 64 and n = 70 needed two.

I could update the paper's results table and the talk2 timing slide
with these Linux numbers, giving the old and new times side by
side. Do you want that now, or after you've settled which work model
to use?

Question
========
Agreed: settle the model first, then update the paper and talks once. I checked what's in the repo, and it already explains part of the discrepancy. There are four different work models, fitted on very different data:

| file | runs | n covered | steps | R² (in-sample) |
|---|---|---|---|---|
| `work_model.json` (repo root) | 9 | 60 only | 407 | 0.894 |
| `sri_work_model.json` | 4 | 58, 60, 61, 62 | 177 | 0.872 |
| `work_m2pro.json` | 1 | 61 | 43 | 0.947 |
| `data/linux/linux_work_model.json` | 19 | 57–75 | 925 | 0.887 |

The default path, `hamiltonian/claude/work_model.json`, doesn't exist in this checkout, so each machine is using whichever file it has been given. Judging from the scores in the logs, the Linux machine is using a model like `linux_work_model.json`, fitted on 19 runs across n = 57–75. That is the one that picked the ordering with 1.6× fewer states at n = 64. The Mac appears to use the repo-root model fitted only on n = 60. I'm inferring that from the score scales and the files present; I haven't confirmed it on either machine.

Note also that the highest in-sample R² belongs to the model fitted on a single run, which shows why in-sample R² is the wrong criterion for choosing between them.

Phase 1 of `doc/work_model_redesign.md` gives a direct way to settle this. The first step is cheap, because it needs no new fitting: score all four existing models by how well they rank orderings, using held-out n. Data:
- the experiment-2 orderings at n = 50–56, which already exist;
- new ordering samples at n = 58–64. These runs are fast on the Linux box: n = 64 takes 2.6 minutes.

The measure is regret: how much worse each model's chosen ordering is than the best one sampled. A refit on that broader data comes after.

Since the Linux machine is now about 5× faster per run than the
laptop, it is the natural place to generate the n = 58–64 ordering
samples. Shall I set up the driver for that? It would be a
`prune_study.py` mode that writes a resumable batch of runs you can
start there.


Question
========
In `data/linux_data/new_74_sm_new_pruned.txt` is the run for n=74 on
the linux machine.

Answer
======
**n = 74 on Linux** is correct (2176025661130535741) and took 359.9 s: half of yesterday's 684.6 s with the same ordering, and about a tenth of the paper's 3449 s.

| n = 74, Linux 64 threads, same ordering (profile 862) | yesterday, unpruned | today, pruned |
|---|---|---|
| DP time | 684.6 s | 359.9 s |
| states, summed over steps | 17.0 G | 6.66 G (2.6× fewer) |
| peak table | 798 M | 361 M |
| generate / sort / merge | 298 / 199 / 120 s | 263 / 54 / 49 s |
| 64-bit wrap | at step 68, recovered by a replay modulo a prime | none |

- **The 64-bit wrap is gone.** The snapshots were still taken, because the safe upper bound on the counts exceeded 2^64 (it reached about 2^67), but no count actually wrapped. The likely reason is that the wrap came from counts carried by dead states, which pruning now removes. The final count is below 2^64.
- **Sorting and merging gained most (3.7×, 2.4×); state generation barely changed (12%).** On 64 cores, generation now takes most of the time. The pruning check runs on every contribution before it's dropped, which offsets part of the saving there.

**The driver** is `hamiltonian/claude/ordering_study.py`, with usage and the hardware plan added to `doc/work_model_redesign.md`. It has three subcommands.

1. **`candidates`**, run once on one machine. For each n it writes `data/ordering_study/cands_<n>.json`, holding:
   - the exact optimum under each work-model file you list, plus the v7 and v2 optima;
   - the 3 best orderings under v2, and 16 random samples from the pathwidth-optimal orderings;
   - every model's predicted cost for every candidate, and an md5 of each model file.

   Generate these on the Linux box. In the VM, without the kpw binaries, one n took over a minute, so I stopped there, and no candidate files exist in the repo yet. Then copy or commit them, so every machine runs exactly the same orderings:
   ```
   python -m hamiltonian.claude.ordering_study candidates 58 66 \
       --models work_model.json data/linux/linux_work_model.json sri_work_model.json work_m2pro.json
   ```
2. **`run`**, on each machine; it can be stopped and restarted. For every candidate it runs the pruned DP with full instrumentation and writes one file per run under `data/ordering_study/<host>/`. Each file holds:
   - the per-step table and the per-step generate, sort, merge and introduce times;
   - the outputs written, the buffer size and any spills;
   - the count, checked against `data/b071983.txt`.

   The first run also writes `host.json`: CPU, P and E core counts on macOS, RAM, cache sizes and sharing, and the `machine.yaml` used. The log headers record the compiler, build key and `SM_*` settings.
   ```
   python -m hamiltonian.claude.ordering_study run 58 66 --machine-yaml <yaml>
   ```
3. **`analyze`** writes `data/ordering_study/analysis.md`. It has two parts:
   - **Each work model's regret per n,** taken from the state counts, which are the same on every machine:
     - how much worse its own optimum is than the best candidate;
     - how much worse its best-scoring candidate is;
     - the rank correlation between its predictions and the actual counts.
   - **Per-machine cost coefficients,** in ns per unit:
     - generation per back-edge subset tried;
     - generation per output;
     - sort per output;
     - merge per run entry.

**Hardware correlation.** Those four coefficients are the machine-dependent part of the cost; the state counts are not. Comparing them across hosts against the fingerprints tests which resource limits each phase. I expect generation to follow core count and clock speed, and sorting and merging to follow memory bandwidth, with the merge also depending on cache size. The fingerprint doesn't yet include memory bandwidth; a STREAM-style probe, possibly added to `cacheprobe.c`, would supply it.

**First result, from a test at n = 44 in the VM (10 candidates):** the
repo-root model's optimum came within 1.09× of the best candidate,
while the Linux model's optimum was 1.50× worse. That's the opposite
of what n = 64 showed, where the Linux model's ordering had 1.6× fewer
states. One small n settles nothing, which is why the n = 58–66 runs
matter.

Question
========
n=75 finished: `data/linux_data/new_75_sm_new_pruned.txt`

Answer
======
n = 75 finished in 1047 s (the paper lists 5851 s), but the count is **not** the one we have on record: 9231885593047053408, against 652211775281872067084 in `data/b071983.txt`.

The value on record is the April result, the one we withdrew after finding the 16-slot bug: n = 75 is the first n with pathwidth 15, where that bug applied. It is still in `data/b071983.txt` and in the paper's table, where it is marked as a single unconfirmed run, and presumably also in the OEIS b-file you submitted. Today's run is the first n = 75 run with the fixed code. Yesterday's `new_75_sm_new.txt` was the pre-fix run that crashed at step 57.

**The ratio test supports the new value** (evidence, not proof):

| n | a(n) | a(n)/a(n−1) |
|---|---|---|
| 72 | 132407660925860729 | 2.01 |
| 73 | 536884024745221467 | 4.05 |
| 74 | 2176025661130535741 | 4.05 |
| 75 new | 9231885593047053408 | 4.24 |
| 75 April (withdrawn) | 652211775281872067084 | 300 |

**Details of the run:**
- pathwidth 15, 64 threads, nothing spilled;
- 19.9 G states summed over the steps, with a peak table of 1.23 G states (at step 54);
- the runs in memory peaked at 47.8 GB.
- The safe upper bound on the counts reached about 2^69, so snapshots were taken, but no count actually wrapped, and the final value is below 2^64.
- Choosing the ordering took 21.9 s: three runs of the label cap before the exact optimum.

**Before this goes to the OEIS**, I'd want it confirmed independently. Both of these fit easily on the Linux machine:
1. **Same ordering, `--prune none`.** This checks the pruning: the tables will be larger, roughly 5× more states going by n = 61–74, so the run should take around an hour.
2. **A different ordering, with pruning.** For example `--kpw-cost v7`, or `--work-model` pointing at another model file. This exercises a different sequence of states and transitions, so agreement there is strong evidence for the count itself.

If both agree, the record needs updating in three places: the OEIS
b-file, `data/b071983.txt`, and the paper's table and footnote. I can
make the last two changes once you've confirmed. I haven't touched
them yet. The b-file change is yours to submit.

Question
========
Is the difference between this and the old value an exact power of 2

Answer
======
No. The difference is

  652211775281872067084 − 9231885593047053408 = 642979889688825013676 = 2^2 × 160744972422206253419,

and the second factor is odd. So the two values agree only modulo 4.

It isn't a multiple of 2^64 either. The difference is 34.86 × 2^64, and the old value modulo 2^64 is 6575732702037760524, not the new value. So the old number isn't the new one with some 64-bit wraps added back, and a missed or misapplied wrap correction doesn't explain it. The two values also disagree modulo 2^61 − 1, the first prime used for the CRT replay.

That fits the explanation we already had. The April run had the 16-slot bug: at pathwidth 15, two frontier slots could overlap in the key, so the old code counted a different set of configurations. That kind of error leaves no arithmetic signature like a power of 2 or a multiple of 2^64. It just gives a wrong count. That makes the two confirmation runs (no pruning, and a different ordering) the way to settle the new value, rather than any reconciliation of the two numbers.No. The difference is

  652211775281872067084 − 9231885593047053408 = 642979889688825013676 = 2^2 × 160744972422206253419,

and the second factor is odd. So the two values agree only modulo 4.

It isn't a multiple of 2^64 either. The difference is 34.86 × 2^64, and the old value modulo 2^64 is 6575732702037760524, not the new value. So the old number isn't the new one with some 64-bit wraps added back, and a missed or misapplied wrap correction doesn't explain it. The two values also disagree modulo 2^61 − 1, the first prime used for the CRT replay.

That fits the explanation we already had. The April run had the 16-slot bug: at pathwidth 15, two frontier slots could overlap in the key, so the old code counted a different set of configurations. That kind of error leaves no arithmetic signature like a power of 2 or a multiple of 2^64. It just gives a wrong count. That makes the two confirmation runs (no pruning, and a different ordering) the way to settle the new value, rather than any reconciliation of the two numbers.

Question
========
Different n=75 with v7: `data/linux_data/new_75_sm_new_pruned-v7.txt`

Answer
======
The v7 run gives exactly the same count, **9231885593047053408**, from a substantially different ordering.

| n = 75, Linux 64 threads, pruned | work-model ordering | v7 ordering |
|---|---|---|
| count | 9231885593047053408 | 9231885593047053408 |
| profile (Σ frontier sizes) | 922 | 911 |
| vertex positions that differ from the work-model ordering | — | 71 of 75 (from step 0) |
| states, summed over steps | 19.9 G | 15.2 G |
| peak table | 1.23 G (step 54) | 1.37 G (step 48) |
| DP time | 1047 s | 963 s |
| 64-bit wraps | none | none |

**Why this is strong confirmation.** The two runs put vertices in different positions at 71 of the 75 steps, starting with the very first vertex. So they pass through different frontiers, different state tables and different transitions, and they agree on a 19-digit number. A bug that depends on the state encoding or on particular frontier configurations would almost certainly not produce the same wrong answer on both paths. The kind of error that caused the April value, slots overlapping in the key at width 15, would show up as disagreement here.

**What it doesn't independently check.** Both runs use the same code: the transition rules, the pruning and the sort-merge. A systematic error in the rules themselves would affect both. Two things guard against that, though neither is a check at n = 75 itself: the same code agrees with A071983 for every n up to 74, and with Held-Karp on random graphs of width 16. A `--prune none` run would also check the pruning at n = 75. Given this agreement, I'd consider it optional.

**A side result on the work model.** At n = 75, v7's ordering needed 24% fewer states and was 8% faster than the work model's choice, even though it has the larger peak table. That's another data point that the work model's choices are not reliably the best.

I'm treating a(75) = 9231885593047053408 as confirmed on this evidence. Corrections needed:
- **OEIS b-file:** replace the old a(75). That's yours to submit.
- **`data/b071983.txt`:** replace the line for 75.
- **The paper:**
  - the table entry, dropping the "single run; not confirmed" footnote;
  - the text describing n = 75 as unconfirmed and the first total above 2^64. The new value is below 2^64, so n = 75 is no longer the first count to exceed 64 bits;
  - mention of the withdrawn April value and its cause, the 16-slot overlap, now fixed.
- **talk2:** the slide that lists n = 75 as not yet cross-checked, and the results slide.

Shall I make the repo, paper and talk changes now? Or, as with the
timings, would you rather wait until the work-model question is
settled, and update the paper once?

Question
========
Make the repo paper and talk changes now. We'll probably make other
changes as we refine the parameters. Does the new, duplicated, value
fit better with the predicted models from the graphops?

Answer
======
The repo, paper and talk now carry the corrected a(75). And yes: the new value fits both asymptotic predictions from the bounds paper (the graphop limit) where the old one was a clear outlier.

| n | residual vs constant-C formula r_C | residual vs scaling predictor r_S |
|---|---|---|
| 73 | −1.12 | +1.89 |
| 74 | −0.75 | +1.95 |
| 75, withdrawn April value | +3.92 | +6.25 |
| **75, new value** | **−0.34** | **+1.99** |

I recomputed r_C exactly from the paper's formula, log H(n) − [log(n!/2) − ((n−1)/2)·log n + C·n] with C = −0.632538: it gives −0.341 at n = 75, against −0.750 at n = 74.

For r_S I didn't rerun the Sinkhorn predictor. The new value is smaller by a factor of 70.65, so its log is lower by exactly 4.258, and that shift applies equally to both residuals. Hence 6.25 − 4.26 = +1.99.

Both residuals are now in line with their neighbours:
- **Scaling predictor.** The appendix says r_S moves by at most 0.6 between consecutive n. The new value moves it by +0.04 from n = 74, inside its usual range [1.89, 3.11].
- **Constant-C formula.** The new r_C of −0.34 is well inside its range of [−2.68, +1.24] for n ≤ 74.

So the "anomalous n = 75" remark in the bounds paper is resolved. The prediction it flagged was right, and the number was wrong.

**Changes made:**
- **Data:**
  - `data/b071983.txt` and `data/values.txt`: line 75 now reads 9231885593047053408. Your OEIS b-file still has the old value; that's yours to submit.
  - `doc/parallel_dp_algorithms.md`: the April run's entry is marked as withdrawn, with the cause.
- **`hampath_paper_full.tex`:**
  - The abstract and the conclusion now say n ≤ 75, dropping "provisional".
  - The table row for 75 has the new value, 1047 s, and a footnote saying it was confirmed by a second ordering.
  - The paragraph "The value for n = 75" is rewritten. It gives the cause of the old error: at width 15 a step needs 16 slots, and in the old key the 16th slot overlapped the two flag bits. It also covers why the new 16-slot key needs no flags, the Held-Karp tests at width 16, the two orderings that differ in 71 of 75 positions, the ratio of 4.24 and the two residuals.
  - It notes that the count is below 2^64. Intermediate counts did wrap before pruning, and those wraps were recovered exactly by the CRT replay.
  - The April-run sentence in the tuning section points to the withdrawal.
  - The paper compiles without errors.
- **talk2:**
  - The correctness slide's "Not yet cross-checked" box is now "n = 75: the April value was wrong", with the cause.
  - The results slide has the new row and footnote, the width-15 scale bullet updated, and an "n = 75 confirmed" box.
  - Lesson 11 now says the first answer at the new boundary was in fact wrong.
  - I checked both slides rendered; the preview images are in `doc/Talks/_to_delete/`.

**Still showing the old value or the anomaly:** the bounds paper
(`square_sum_bounds.tex`, its long version, `sec_deterministic.tex`
and `app_data.tex`) and its predictor figure. It reads
`data/b071983.txt`, so the old a(75) is still in its tables, its
"rechecking H(75)" remark, and the figure caption calling n = 75 "the
suspect value". The tables and the remark are quick to fix with the
residuals above. The figure needs regenerating with the
`hamp_predictor` script. Shall I update that paper too?

Question
========
Update the paper too.

Answer
======
The bounds paper, its long version and its talk now use the corrected a(75), and both figures are regenerated. With the new value, n = 75 sits on both prediction curves (residual −0.34 against the constant-C formula, +2.00 against the scaling predictor), and the spike at the right of the figures is gone.

**Text changes:**
- **`square_sum_bounds.tex` and `square_sum_bounds_long.tex`:**
  - The abstract now says the formula is consistent with the exact counts for 15 ≤ n ≤ **75**.
  - In the residual table, r(75) changes from +3.92 to **−0.34**.
  - The caption's statistics now cover 40 ≤ n ≤ 75: mean −0.69, standard deviation 0.71, and a log-n fit slope of about −0.9 (previously −0.70, 0.72 and −1.0). It now quotes log H(75) ≈ 43.7.
  - The "anomalous, suggest rechecking" remark is now a short account. It gives the old value and why it was flagged, the cause (width 15 needs 16 slots during a step, and the old encoding had 15), and the confirmed value with its ratio of 4.24 and residual −0.34. It ends: "The prediction flagged the error before it was found in the code."
- **`sec_deterministic.tex`** (included in both versions):
  - The predictor's range statement now covers 31 ≤ n ≤ 75. Recomputing with n = 75 included leaves the quoted figures unchanged: the range is [1.89, 3.11] and the standard deviations are 0.23 and 0.72.
  - "the suspect value" is removed from the figure caption.
  - The paragraph on n = 75 now records the withdrawn value and the new residual, +2.00, a change of +0.05 from n = 74.
- **`app_data.tex`:** the count table entry and caption, and the residual row for n = 75 (−0.34 and +2.00).
- **`app_algorithms.tex`:** the "has not been repeated" sentence now says the value was confirmed by two orderings, after the 15-slot value was withdrawn.

**Talk** (`doc/talk/square_sum_talk.tex`): the data slide's caption now reads 15 ≤ n ≤ 75 and log H(75) = 43.7, and explains the earlier anomaly. I removed "Recompute H(75)" from the open problems.

**Figures and scripts:**
- **`hamp_predictor.py`:**
  - Its summary statistics no longer exclude n = 75.
  - It was writing its figure to `doc/figs/`, but the paper uses `doc/Papers/figs/`, so it had never updated the figure the paper actually shows. I pointed it at the right folder and regenerated `doc/Papers/figs/predictor.pdf`.
  - The stray copy it had made earlier is in `doc/Papers/_to_delete/`.
- **`talk_figures.py`:** n = 75 was plotted as a separate red "anomalous" point. It is now an ordinary data point, and `doc/talk/figs/counts.pdf` is regenerated.
- **`long_data.py`,** which generates `app_data.tex`: I updated its caption string so a regeneration won't bring back "suspect".

**Checked:** the short paper and the talk compile without errors, and I looked at the updated figure page, the remark and the talk slide. The long version couldn't be compiled here because the VM lacks `algorithm.sty`. Its changes are the same text blocks as the short version plus the shared appendix files, but please compile it once on your machine.

The preview images are in `doc/Papers/_to_delete/` and
`doc/Talks/_to_delete/`.

Question
========
Shouldn't the paper mention the much better pathwidth solver derived
from Kobayashi? Especially the fact that we can now represent all
orderings of minimal pathwidth in a compact data structure that allows
us to optimize. The details will be in a separate paper about the
Kobayashi inspired algorithm.

Answer
======
Yes, it should. I've added a new Section 10 to `hampath_paper_full.tex`, "Exact Pathwidth and Optimisation over All Optimal Orderings", just before Memory Efficiency, and it points to your separate pathwidth paper for the details. The paper compiles cleanly: 23 pages, no undefined references.

The wording needs one correction. The DAG does not hold *all* the orderings of minimal pathwidth. It holds a strict subfamily: the ones whose block boundaries fall at relevant sets. In the frontier DP's direction, those are the prefixes where every introduced vertex already has an eliminated neighbour. The paper says this and gives the measured cost: for 25 ≤ n ≤ 35, the V2 optimum over the DAG is within 0.3–1.7% of the optimum over all pathwidth-optimal orderings. The family is still enormous, at least 2.2·10^33 orderings for G_61.

**What the section covers:**
- **One-pass search:** Kobayashi's relevant-set DP, at most 3^τ sets. Because a step's cost doesn't depend on k, the pathwidth and an optimal ordering come out of one bottleneck search, never more work than one decision call at k = pw. The Coudert–Mazauric–Nisse greedy rule cuts the number of sets 2–6×. Against Sage's branch and bound, the C code is 6–8× faster, or 10–22× with the greedy rule.
- **The DAG of optimal orderings:**
  - how it is built: complete the last level, then prune backward;
  - node counts and ordering counts for n = 57, 58, 59, 61;
  - the subfamily caveat above.
- **Exact secondary optimisation:** a step-local cost with a multiplicative carry is minimised exactly over the DAG by a Pareto-label DP, which replaces the simulated annealing. At n = 75 it needs at most 884 labels at a node. Graphs with many equivalent orderings need more (about 2200 for the 9×9 grid), so the default runs with label caps of 64, 512, 4096, then none, and reports whether the result is certified optimal.
- **Effect:**
  - n = 75 ordering time drops from 2179 s (April, MaxSAT plus annealing) to 0.8 s for the pathwidth and 22 s for the work-model optimum, on the 64-thread Linux machine. I didn't have a record of which machine the April run used, so the text doesn't claim it was the same one.
  - For 50 ≤ n ≤ 56, state totals vary 1.4–3.0× across 12 distinct optimal orderings per n (1.4–2.2× with pruning).
  - At n = 75 the V7 optimum needed 24% fewer states than the work-model optimum (1.52·10^10 vs 1.99·10^10, summed from the two logs).
  - The two DAG optima also gave the independent confirmation of H(75).

I checked each number against the logs and docs. The draft I wrote before checking had three errors, now fixed: the Sage speedup, "a few hundred labels" (it's 884), and "14 orderings" (12 are distinct).

**Other edits:**
- The abstract, the intro roadmap and the contributions list now mention the solver.
- The conclusion's last sentence no longer says the method relies on a MaxSAT pathwidth solver.
- `square_sum.bib` has four new entries: Kob15, CLTV13 (Chapelle et al., for the 3^τ bound), CMN14, and MillerPathwidth (marked "in preparation").

There are stale `hampath_paper_full.aux` and `.bbl` files in `doc/Papers` from an earlier build. They don't cite the new entries, so run bibtex once when you build locally.

I can add a matching slide to talk1 if you want one.

Question
========
Add a matching slide to talk1.

So can the DAG produced by the kobayashi inspired method be used to calculate an exact count of orderings yielding minimum pathwidth?

Answer
======
The slide is in place: talk1 slide 17, "Now: Kobayashi's DP and a DAG of Optimal Orderings", placed after the simulated-annealing slide. I also added "Now: Kobayashi's DP" to the outline and rewrote the MaxSAT box of the "Key Insight Cascade" slide. The slide fits on the page.

**Your question: not from the relevant-set DAG.** That DAG can't give the exact number of minimum-pathwidth orderings, for two separate reasons:

1. **Its paths are a strict subfamily.** Many optimal orderings never decompose into blocks that end at relevant sets. Weighting each arc by the number of valid orders inside its block would still miss them, because they aren't on any path. A Kobayashi-style normalisation does map every optimal ordering onto a DAG path, but it's many-to-one, and I don't know a way to count its preimages.
2. **Even inside the subfamily, the path count is an undercount.** Each expansion block is counted as one fixed order. So 2.2·10^33 for G_61 is the number of DAG paths, a lower bound.

**But an exact count is easy with a different, larger DAG.** In the solver's convention, an ordering has width ≤ pw exactly when each of its prefixes S has at most pw vertices outside S with a neighbour in S. So the number of optimal orderings is the number of paths from ∅ to V through the "feasible" prefix sets. `census.py` in kobayashi-pw already computes this, and I ran it just now:

| n | pw | relevant-DAG paths | exact number of optimal orderings |
|---|---|---|---|
| 25 | 4 | 2.1e9 | 8.3e12 |
| 30 | 5 | 2.6e12 | 1.5e18 |
| 35 | 5 | 7.6e9 | 2.0e13 |
| 36 | 6 | 1.0e14 | 4.7e19 |
| 38 | 7 | 1.2e17 | 5.7e24 |
| 40 | 7 | 2.9e16 | 1.6e23 |

The DAG paths cover between a few times 10^-4 and 10^-8 of the optimal orderings. Even so, the V2 optimum over the DAG was within 1.7% of the global one, because most of the missing orderings are reshufflings of the same structure.

**How far the exact count can go.** `fullcount.c` stores every layer, which ran out of memory at n=58 on a 7 GB machine (n=57 has 51.7M feasible sets, with a largest layer of 12.8M). For counting alone, a forward pass that keeps only two layers is enough: add each set's count into its successors and read off the count at V. Peak memory is then about two layers, so I'd expect n in the low 60s to fit on the Linux machine. That's an estimate I haven't measured. The counts would pass 2^128 at some point, so the pass would need two 64-bit primes and CRT, as in the main DP. Sizing the family exactly would also make "the DAG is a subfamily" quantitative at the n you actually run.

I can write that forward counter if you want those numbers. It's a
self-contained C change to kobayashi-pw, so I'd put a short design
note there first.

Question
========
Add the forward counter as a separate program. I intend to submit
these counts as a new sequence for the OEIS.

On slide 17 of talk1 in the heading should "Now" be "New"? Also the
numbers in the table on slide 22 should be update to the new values
through 75, with appropriate changes to the rest of the slide.

And slide 24 should also be updated to n=75.


Answer
======
Both parts are done. `optcount` is a new standalone program in kobayashi-pw, and it has the counts for G_1 through G_56. The three talk1 slides are fixed too.

## optcount (`src/C/optcount.c`)

It computes pw(G) and the exact number of vertex orderings whose width equals pw(G), for graphs with up to 64 vertices.

- **Method:** it walks forward through the "feasible" prefix sets one layer at a time, keeping only two layers in memory. The count for a set is the sum of the counts of the sets one smaller that lead into it, and the answer is the count for the full vertex set.
- **Exact integers:** counts are stored with enough 64-bit words to hold n! (5 words at n=64), so there is no modular arithmetic and overflow can't happen.
- **pw is certified both ways:** the program shows that an ordering of width pw exists and that none of width pw − 1 does. `-p P` starts the search at P, after first checking that P−1 gives 0.
- **Usage:**
  - `optcount -s A-B` prints `n a(n)` lines (b-file format); `-l` adds pw and the time.
  - `-k K` counts orderings of width at most K, with no claim that K is the minimum.
- **Convention:** the count is the same in your Hamiltonian-path DP's convention, because reversing an ordering maps each prefix's boundary to the other convention's frontier exactly.
- **Checks** (15 tests, all pass):
  - brute force over all permutations for G_1 to G_8 and for 12 random graphs;
  - the independent Python implementation (`census.full_dag`) at n = 26, 30 and 33, plus agreement with the earlier census numbers for 25 ≤ n ≤ 40;
  - the number of feasible sets matches the older `fullcount` program at n = 50 and n = 55.
- **Registration:** it's added to `native.py`, the `pyproject` wheel list, the `src/C` Makefile and the README. Nothing is committed.

The first terms (n = 1 onward) are 1, 2, 6, 24, 40, 96, 96, 96, 192, 192, 384, 384, 564960, 257952, …. On the VM every n ≤ 56 took at most 52 s, but n = 57 needs more than its 3 GB. On the Linux machine, memory rather than time should be the limit.

Before you submit to the OEIS:
- I couldn't search the OEIS from here (its search page blocks automated access), so please search the first terms yourself.
- The companion sequence pw(G_n) may also be new: 0,0,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,3,…. It's the second column of the data file.
- The first terms are degenerate: a(1), a(2) = n! because G_1 and G_2 have no edges, and pw = 1 for n = 3..12.

## talk1

- **Slide 17:** the title now says "New:" instead of "Now:", and the outline item matches.
- **Slide 22**, "New Values: |Ham(G_n)| for n ≤ 75":
  - the table lists n, pw and |Ham(G_n)| for 57–75, with the n=75 row highlighted;
  - I removed the n=61 step profile and the speedup chain from the April n=57 runs;
  - in their place are a note on where pw rises (at n = 61 and n = 75), a short "later gains" note (pruning gave 4.2× at n=61), and a box saying the n=75 value was checked with two different orderings and the earlier value is withdrawn;
  - I left out per-row times, since you want to wait on timings until the work model is settled.
- **Slide 24:** it now says "New results: |Ham(G_n)| for n ≤ 75" and gives |Ham(G_75)|.

Two other slides still describe the April state. The graph slide says "n=61: computed for the first time", and the Key Insight Cascade says "enables n=61 in 97 minutes". Tell me if you want those updated too.

Files are in kobayashi-pw:
- src/C/optcount.c
- tests/test_optcount.py
- doc/optcount.md (design, verification, results and a draft OEIS entry)
- data/optcount_sq.txt
- data/b_optcount_sq.txt (b-file for n = 1–56)

Question
========
Update the other slides

Answer
======
I've updated the three other talk1 slides that still described the April state. The talk compiles to 24 pages and I checked each changed slide visually.

- **Slide 4 (The Square-Sum Graph):**
  - The value table now ends with n = 61 and n = 75, with the n = 75 row highlighted.
  - The caption "n=61: computed for the first time" now reads "New values for n ≤ 75 (Part VI)".
- **Slide 19 (The Record-Merging Bottleneck):** I kept the n = 61 scale numbers (619M states, about 20 GB), because they motivate Talk II. After "97 min on M3 Pro" I added "Now, with pruning: 282 s (M3 Pro laptop)". I didn't say "same laptop" because I don't know whether the April 97-minute run used the same machine.
- **Slide 23 (Key Insight Cascade):** the last box now says "Storage-aware engineering plus pruning reaches n = 75 (17 min DP, 64 cores)". The 17 minutes is the 1047 s DP-only time from the work-model-ordering run.

Both times are measured values from the logs, but they will change once the work model is settled. They're the only timings I added to talk1.

I left the Part IV slides on MaxSAT and simulated annealing as they
were. They're the historical pipeline, and the new Kobayashi slide
follows them. Say if you want them labelled as the earlier method or
shortened.

Question
========
When you made up slides for kobayashi-pw you included helpful speaker
notes indicating for each group of slides how much time I should spend
and what is the main message. Can you do that for talk1 and talk2?

Answer
======
I've added speaker notes to talk1 and talk2. Each group of slides has a note with its time, main message and a short per-slide breakdown, plus an overall timing plan on the title slide. The normal slide decks are unchanged; the notes only appear when you build the notes version.

I didn't have a talk length for these two, so I budgeted each for about 48 minutes plus questions. Each overall note says what to cut first if you have less time. Tell me the actual slot and I'll rescale.

**Talk I** (the algorithm talk):

| Part | Slides | Minutes | Main message |
|---|---|---|---|
| Opening | 1–2 | 2 | The arc of the talk |
| I. The Problem | 3–4 | 4 | Counting is #P-complete; the table is the goal |
| II. Classical DP | 5–9 | 12 | Only the frontier's connectivity matters, so the ordering decides the cost; pruning gives 4.2× |
| III. Bell numbers and pathwidth | 10–13 | 9 | The exponent is the pathwidth, not n |
| IV. Computing the best ordering | 14–17 | 10 | Exact pathwidth in seconds, and exact optimisation over ≥10^26 optimal orderings |
| V. Practical computation | 18–20 | 5 | Merging the records is the bottleneck; that's Talk II |
| VI. New results | 21–24 | 6 | Exact values for n ≤ 75 |

- **Part IV:** the note tells you to cover the MaxSAT and annealing slides briefly, as the first pipeline. It also reminds you to state two caveats aloud: the DAG holds only a subfamily of the optimal orderings, and which cost to minimise is still open.
- **Part VI:** the note suggests being candid that the first n=75 value was wrong and has been withdrawn.

**Talk II** (the engineering talk):

| Part | Slides | Minutes | Main message |
|---|---|---|---|
| Opening | 1–2 | 2 | The arc of the talk |
| I. The Problem | 3–5 | 5 | Summing a key/value stream when the table doesn't fit in cache or RAM |
| II. Linear probing | 6–8 | 5 | The textbook hash table fails on memory, not speed |
| III. Extendible hashing | 9–11 | 6 | The table grows with its contents |
| IV. Locality at scale | 12–14 | 5 | Locality has to be enforced by reordering the writes |
| V. OS memory management | 15–17 | 4 | The OS is part of the algorithm |
| VI. Going parallel | 18–25 | 13 | Reduce by sorting, not hashing (the current design) |
| VII. Results and lessons | 26–32 | 8 | The iterations compound, and the lessons apply beyond this DP |

The Part VII note reminds you to say that the per-n times on the n ≤ 75 results slide (slide 29) come from different code versions.

**Building the notes:** compile with `pdflatex -jobname talk1_notes "\def\talknotes{}\input{talk1}"`, and the same for talk2. This gives one page per group, with the slide thumbnail above the notes.

I've put `talk1_notes.pdf` and `talk2_notes.pdf` in `doc/Talks`. I
also replaced `talk1.pdf` and `talk2.pdf` there with fresh builds, so
`talk1.pdf` now includes today's slide changes.

Question
========
The n=66 run finished on the M3Pro/18GB laptop: `new_66_prune_new.txt`

Answer
======
n=66 took 810.8 s of DP on the M3 Pro/18 GB, and its count, 1,389,466,102,344,323, matches the value already in `data/b071983.txt`.

Compared with n=64 and n=65 from the same code on the same laptop:

| n | pw | DP time | total states (pruned) | peak step | steps spilled to SSD |
|---|---|---|---|---|---|
| 64 | 14 | 867 s | 4.65e9 | 2.24e8 (step 42) | 0 |
| 65 | 14 | 670 s | 2.94e9 | 2.79e8 (step 40) | 2 |
| 66 | 14 | 811 s | 3.99e9 | 2.37e8 (step 39) | 1 (step 43, 4 of 666 runs) |

- **Time follows total states, not n.** The time per state is 1.9–2.3×10⁻⁷ s in all three runs. So n=65 was faster than n=64 because its ordering gives about 37% fewer states. n=66 falls between them for the same reason.
- **Spilling barely matters at this size.** n=66 spilled 4 of 666 runs at one step, and the peak memory use was 10.7 GB against a 14 GB budget.
- **Ordering:** the pathwidth search took 0.3 s, and the work-model optimum came out exact at the first label cap, in 1.1 s.

Within one pathwidth, how much an ordering costs is set by the state
count it produces. That's what the work model should predict, so these
three runs are good data for fitting it once we come back to it.

Question
========
You should include a reference to the following paper, since he laid
out the use of pathwidth for the problem of counting Hamiltonian
cycles. You should say something about it in the main text of the
paper.

@article{Pettersson,
  author  = {Pettersson, Ville H.},
  title   = {Enumerating {H}amiltonian cycles},
  journal = {Electron. J. Combin.},
  volume  = {21},
  number  = {4},
  pages   = {\#P4.7},
  year    = {2014},
}

Answer
======
I've added Pettersson to the paper. It now credits him in the introduction and has a paragraph on his paper in §2.2, "Pathwidth and the frontier DP". The paper compiles cleanly to 23 pages with no undefined references. `square_sum.bib` already had exactly your entry, so I didn't add a duplicate.

**Introduction.** One new sentence says the tool we use is the frontier (border) DP along a small-width vertex ordering. It says Pettersson set this out for counting Hamiltonian cycles, with pathwidth as the governing parameter.

**§2.2.** A new paragraph, opening with "This method is not new", says what his paper contains. I checked each point against the paper:
- He processes the vertices in a fixed order and keeps one counter per border structure, with individual cycles never stored. The answer is the sum, over the final border structures, of each counter times the number of ways to complete that structure.
- A border structure is a partition of some subset of the border (vertices in U adjacent to unprocessed vertices) into parts of size one or two.
- The stated criterion is to minimize the maximum border size over all steps, which the paper equates with "the vertex separation number, or equivalently pathwidth."
- He doesn't give an algorithm for an optimal ordering. His orderings are fixed by graph family: lexicographic for grid and king's graphs, reverse lexicographic for triangular grids, and distance from a corner with lexicographic tie-breaking for 3D grids.
- Counts are computed modulo several prime powers (up to 256), and the total is recovered with the Chinese remainder theorem.
- Memory, not CPU time, was the binding constraint in all cases.
- He notes that the approach can easily be modified to enumerate hamiltonian paths and other similar structures.
- The paragraph also mentions that he gives exact counts of the possible border structures.

The paragraph ends by saying what is different here. G_n has no natural geometry, so finding an optimal ordering, and choosing among the many optimal ones, is a large part of our work (§§2.3, 9 and 10). The last sentence says you found Pettersson's paper only after the DP had been developed, the same statement `app_algorithms.tex` in the bounds paper already makes.

One related point I didn't change. Our text bounds the number of
states by Bell(w), while Pettersson gives an exact recurrence for the
number of border structures. The two count somewhat different things:
his parts have size at most two, and our state encoding has three slot
kinds plus the closed-chain flag. So I didn't compare the bounds in
the text. If you want, I can work out whether his count gives a
tighter bound for our encoding.

Question
========
Work that out. Also Pettersson mentions other papers (his references 5
and 15) for extending the border by more than one vertex at a
time. Have we ever considered that?

Answer
======
The paper's Bell-number bound is wrong, and the logs contradict it. For our encoding the exact number of possible states is a different count, S(w), which is larger than Bell(w) at every width we use. Pettersson's count is the right starting point: with pruning, our bound is his count extended by at most two loose path ends. On the second question, we've already studied the closely related trade-off. On our orderings it would only help with blocks 13–27 steps long, which our measurements say is a bad deal. The full write-up is in `doc/state_count_bound.md`.

## 1. The state count

**What a state looks like.** In the current 16-slot key encoding, each frontier vertex has one of these values:
- **0:** no edges yet.
- **−1:** it already has two edges (interior).
- **A label:** it is the end of a path segment.
  - The label appears twice if the segment's other end is also on the frontier.
  - It appears once if the other end has already been eliminated. I'll call this a *dangling* end.

Labels are always renumbered in order of first appearance, and there are no other bits in the key. So a state is exactly: a matching on some of the frontier slots, with every other slot set to 0, −1 or a dangling end.

**Counts.** These are proved, not measured.
- **Unpruned:** S(w) = Σⱼ C(w,2j)(2j−1)!! 3^{w−2j}.
- **Pruned:** pruning test (D) allows at most two forced path ends, so at most two dangling ends survive. That gives S_D(w) = T_w + w·T_{w−1} + C(w,2)·T_{w−2}.
- **Pettersson's border structures are our states with no dangling end.** His T_w = Σⱼ C(w,2j)(2j−1)!! 2^{w−2j} is the count he gives for cycles. A cycle has no ends; a path adds up to two.

| w | Bell(w) | T_w | S_D(w) | S(w) |
|---|---|---|---|---|
| 14 | 1.91e8 | 5.4e7 | 4.34e8 | 8.41e8 |
| 15 | 1.38e9 | 2.7e8 | 2.27e9 | 4.69e9 |

- **Small widths:** S(w) is larger than Bell(w) for every w up to 18, and S_D(w) for every w up to 16.
- **Large widths:** S grows much more slowly than Bell. log S(w) is about (w/2) log w, while log Bell(w) is about w log w; I checked the asymptotic formula numerically.
- **Per unit of width:** going from w = 14 to 15 multiplies S by 5.6 and S_D by 5.2. Bell gives 7.2, which is where the "6–7× per unit of width" in the talk came from.

**Against the logs:**
- No current-code run exceeds S, and no pruned run exceeds S_D. The pruned peaks fill about half of S_D: 0.55 at n = 66, 0.54 at n = 75.
- **Bell is exceeded in practice.** The pruned peak at n = 66 is 2.37e8 states, above Bell(14) = 1.91e8. An unpruned n = 55 run held 2.04e5 states at w = 9, about ten times Bell(9).
- **Older logs** (before the 26 November key change) exceed S by up to 1.93×. I re-ran one of those orderings with the current code and the counts fell within S. The difference is the old "closed chain" flag bit, which doubles the bound to 2·S.
- **The withdrawn n = 75 run** goes over even that doubled bound from step 42 onward, by up to 3.1×. That's the key-slot bug.

A one-line check after every step, table size ≤ S(fs) (or S_D(fs) with pruning), would have stopped that run at step 42 of 75. I haven't added it; it's an easy change if you want it.

**What this breaks.** The conclusion that the cost is superexponential in the width, so width is the parameter, still stands. Only the function and the per-unit factor change. These places use Bell as a state bound:
- **Paper:** §2.2, Observation 1, the Bell(13)/Bell(14) ratio in §9, and the treewidth comparison in §9.6. The treewidth argument needs to be redone, not just relabelled.
- **Bounds paper:** `app_algorithms.tex`.
- **talk1:** the Bell slide, the FPT slide, Competing Approaches, the Key Insight Cascade, and the speaker notes.

The note has proposed replacement wording. I haven't edited any of these yet, because the talk1 change reshapes all of Part III; tell me if you want me to go ahead.

## 2. Extending the border by several vertices at once

I haven't read references [5] or [15] themselves; this is based on what Pettersson says about them. Section 2.1 says: "Instead of extending partial hamiltonian cycles one vertex at a time, one could extend several vertices at a time. Some examples of this approach include [5, 15]." It adds: "Extending several vertices at a time can help reduce the maximum border size." It also notes a drawback: "the running time for the extension step depends strongly on the number of vertices being added at one time." The paper does not use multi-vertex extension.

**What we already do.** We do the one-vertex version. Within a step we add the vertex, apply its edges and do the eliminations before storing, so the in-step width (one more than the stored width) is never stored.

**What blocks would buy.** If tables were stored only at chosen cut steps, the stored width could fall below pw only when every cut avoids the width-pw steps. So each block would have to span a whole run of consecutive width-pw steps. Our profiles make that expensive:
- **n = 63 and n = 66:** the width stays at 14 for 27 consecutive steps.
- **n = 75:** the width alternates between 15 and 14, but there is still one run of 13 steps at 15.

**Cost.** Computing a block's transition state by state is the same as the window batching we measured in `hybrid_memory_design.md` (scheme A there, with batches of one state). Over 8-step windows, halving memory cost about 3× the work, and the cost grew with window length. So with our current orderings this is a bad trade.

**Where it might still pay.** We could pick, among the optimal
orderings, ones where the width-pw steps come in short runs separated
by width pw−1. The Kobayashi DAG could optimise for that as a
secondary cost. I haven't tried it, and I don't know whether such
orderings exist for G_63.

Question
========
Fix the places in the paper and talks where you use the Bell bound.

Answer
======
Now the paper edits.

Now talk1.

I've replaced the Bell bound everywhere it was used. The main paper and talk1 both compile, and I checked the changed slides visually.

**Main paper (`hampath_paper_full.tex`, now 24 pages):**
- **§2.2** has a new paragraph, "How many states?". It describes a state as a matching of segment ends plus one of three values on each other frontier vertex, and gives the bounds:
  - S(w) without pruning;
  - S_D(w) with pruning, written in terms of Pettersson's T_w.

  It gives the values at w = 14 and the growth rate of about 5.5× per unit of width. It also says explicitly that Bell(w) is not a bound here, and gives the n = 66 table (2.37·10⁸ states, more than Bell(14)) as the example. It separates what is proved (the bounds) from what is measured (the peak tables hold about 55% of S_D).
- **Observation 1** now says that under a pathwidth-optimal ordering a step holds at most S(pw) states, or S_D(pw) after pruning.
- **§9:**
  - The Bell(13)/Bell(14) argument now uses S, which falls about 5.4× from w = 14 to w = 13. The "57 million → 8 million" estimate becomes about 10 million, and is stated as holding only if the tables were equally full.
  - **§9.6 (treewidth):** a straightforward join checks up to S(tw)² pairs, against S(pw) states for a path step. For tw = 9 and pw = 10 that is 5.2·10¹⁰ against 1.1·10⁶, so a join costs about 4.6·10⁴ path steps in the worst case. The old figure was 3,856. The text says these are worst-case bounds and that we didn't implement a faster join.

**Bounds paper (`app_algorithms.tex`):** the state description now gives the S(w) formula, notes that the bound doubles with the closed-chain flag `c`, and notes that it exceeds Bell(w) for w ≤ 18. I couldn't compile this one here, because the VM is missing `algorithm.sty`.

**talk1:**
- **Part III** is renamed "State Counts and Pathwidth", and the outline item changed to match.
- **Slide 11** is now "How Many States Can a Frontier Hold?":
  - the slot-by-slot definition and the formula for S(w);
  - S_D(w) with pruning, and Pettersson's T_w for cycles;
  - a table of S_D and S for w = 11–15, labelled with the pw of each G_n;
  - the growth rate;
  - a "Not Bell numbers" box with the n = 66 counterexample.
- **Slide 12:** the count bound is now n·S(pw). Against 2^61 that is a reduction of more than 10⁹ (previously stated as 10¹⁰).
- **Slide 13:** the FPT function is now S(pw)·poly(pw). The treewidth box uses S(11)² ≈ 3.1·10¹³ against S(14) ≈ 8.4·10⁸.
- **Smaller fixes:**
  - the frontier-width slide now says "at most S(|F_i|)";
  - Competing Approaches says O(S(pw)·n) states;
  - the Key Insight Cascade says "at most S(pw) states per step… about 5× per unit of pw";
  - the Part III speaker note now says to point out that the often-quoted Bell bound is false at these widths.

I rebuilt `talk1.pdf` and `talk1_notes.pdf` in `doc/Talks`. Talk2 never used the bound. `state_count_bound.md` now records these fixes.

**Two inconsistencies I left alone:**
- **§4.1 of the paper** still describes the old key, with the closed-chain counter `c`. The current code doesn't store `c`; it discards those states at once. §2.2 counts the current encoding, so §4.1 should be updated to match. I can do that next.
- **The treewidth slide** says tw(G_61) ≈ 11–12, but the paper says
  the heuristic decompositions for n ≥ 57 are wider than the
  pathwidth. I didn't change either.
  
Question
========
The beginning of the paper in the subsection (How many states?) is a
little too abrupt. I think that that part should be moved after the
details of the dynamic programming recursion.

I would like a part of the paper which works out in detail the
following:

Bellman, and later Held and Karp gave a dynamic programming solution
for finding the smallest tour in the travelling salesman problem, in
which we have a connected graph \(G=(V,E)\) with positive weights
\(w(e)\) for every edge \(e \in E\), \(w((u,v)) = \infty\) if \((u,v)
\not \in E\), and for \(u,v \in V\),
\(d(u,v)\) is the minimal weight of a path from \(u\) to \(v\):
\[d(u,v) = \min\{\sum_{i=0}^{r-1} w((u_i,u_{i+1})) : u = u_0,\dots,u_r
= v\}.
\]

Then their method had states \((S,v)\) where \(S \subset V\), \(v
\in S\), where \(G[S]\) is the induced subgraph on the subset \(S\).

\[f((S,v)) = \min_{w \in N(v) \cap S} \left( f(S\backslash\{v\}, w) +
d(v,w) \right)
\]

and \(f(\{v\},v) = 0\).

The adaptation of this method to counting Hamiltonian paths uses the
recurrence
\[f((S,v)) = \sum_{w \in N(v)} f((S \backslash \{v\}, w)).\]
and
\(f(\{v\},v) = 1\).

And then the number of Hamiltonian paths is
\[\frac{1}{2}\sum_{v \in V} f(V,v).\]
The \(\frac{1}{2}\) comes from the fact that we've counted a path and
its reverse.

Question: How do we justify this? I would assume that \(f(S,v)\) is
the number of disjoint unions of paths (since \(G[S]\) may be
disconnected) so that every vertex in \(G[S]\) is on a unique
path. So, given that, how do we prove the inductive step?

Given this, we can imagine that we have a large graph whose nodes are
labeled by pairs \((S,v)\) with a directed edge from
\((S \backslash \{v\}, w)\) to \((S,v)\) for every \(w \in N(v) \cap
S\). We define a node as **live** if there is a path in that graph to
some node labeled with \((V,v)\) for some \(v\). Without loss of
generality we can restrict ourselves to the subgraph with only live
nodes. I think that this both motivates using minimal pathwidth, and
also pruning nodes (such as done by Zhao Hui Du).

Also, what's the specific modification that we need to make to count
cycles (and not just paths)?

Answer
======
Now the main edit.

I've added a new Section 3, "From Held–Karp to the Frontier DP", and moved the "How many states?" paragraph into it, after the recursion is set up. §2.2 now ends with a short sentence pointing ahead to Section 3. The paper compiles cleanly to 28 pages.

**Your inductive step: f(S,v) counts single paths, not disjoint unions.** It is the number of Hamiltonian paths of G[S] that end at v. The proof (Lemma 1) goes like this:
- Write a path as the sequence of its vertices (u₁,…,u_k), so that {u₁,…,u_k} = S and u_k = v.
- Deleting v from the end gives a sequence for (S∖{v}, u_{k−1}), with u_{k−1} ∈ N(v) ∩ (S∖{v}).
- Appending v is the inverse, so this is a bijection, and induction on |S| gives the recursion.

If G[S] is disconnected, f(S,v) = 0. The total is ½ Σ_v f(V,v) because each Hamiltonian path has exactly two vertex sequences, one from each end, and they differ when n ≥ 2. The recursion's sum must run over N(v) ∩ (S∖{v}), not over all of N(v).

**Disjoint unions of paths belong to the frontier DP.** Held–Karp grows each path in its own vertex order, so the state has to name the whole visited set S. The frontier DP instead cuts every Hamiltonian path at the same prefix S_i of a fixed ordering. What lies inside S_i is a disjoint union of paths (isolated vertices included), and Section 3.4 proves this version:
- **Lemma 5:** every such restriction satisfies two conditions:
  - every vertex that has left the frontier is used;
  - every component has an end on the frontier.
- **Lemma 6:** whether a set of outside edges completes such a forest to a Hamiltonian path depends only on its boundary data. That is, for each frontier vertex: its degree, and which frontier vertex is the other end of its path (or that the other end has already left the frontier).
- **The count:** H(G) = Σ_β h_i(β)·c_i(β) at every step i, where h_i(β) counts the forests with boundary data β and c_i(β) counts their completions.
- **The recursion:** a rule taking step i to step i+1, which is exactly what the C code implements.

**Your "live" nodes.** In the Held–Karp state graph, Proposition 3 shows that (S,v) is live exactly when G[(V∖S) ∪ {v}] has a Hamiltonian path starting at v. Deleting the nodes that aren't live leaves the count unchanged. A table that stores only nonzero entries already holds only nodes that can be reached from the start. Deciding liveness exactly is itself a Hamiltonian-path problem, so pruning has to use necessary conditions. The paper gives Held–Karp forms of Du's two tests:
- the remaining graph is connected;
- at most one remaining vertex has degree 1 in it.

The same holds in the frontier DP (Section 3.6), where Du's tests are the cheap necessary conditions for liveness.

**Pathwidth.** You're right that this motivates pathwidth, though it comes in through the frontier DP rather than through liveness. Pruning alone doesn't make Held–Karp practical, because its states still name the set S. In the frontier DP, the number of states at step i is at most S(|F_i|), where F_i is the frontier. Minimising the largest frontier over all orderings is exactly the pathwidth. That part is Section 3.5, the relocated "How many states?" paragraph.

**Counting cycles (Section 3.7):**
- **Held–Karp:** fix a start vertex s, which removes the n rotations of each cycle. Count paths from s with the same recursion; then C(G) = ½ Σ over neighbours v of s of f_s(V,v), for n ≥ 3. The ½ accounts for the two directions.
- **Frontier DP, two changes:**
  - a vertex of degree 1 can never leave the frontier, since a cycle has no ends; the states are then exactly Pettersson's border structures, at most T_w of them;
  - joining the two ends of the same path is allowed, but only at the last step, and only when every other frontier vertex is interior.

  Our code already counts cycles this way in the same pass as paths. Du's tests stay valid for cycles, since a state that can be completed to a cycle has no forced path ends.

**Two corrections to the TSP formula.** Your version, with d(v,w) and w ∈ N(v) ∩ S, mixes two problems:
- With the graph's own edge weights, the sum runs over neighbours only, and the tours are Hamiltonian cycles of G.
- With the shortest-path distance d, it solves the metric closure, whose tours may revisit vertices of G; then the minimum must run over all of S∖{v}, not only N(v).

Held–Karp also fixes the start vertex; setting the value to 0 on every singleton gives the shortest Hamiltonian path instead of the shortest tour. The paper now states both points.

§4.1 still describes the old closed-chain counter c, which the current
code no longer stores. Section 3 matches the current code, so §4.1
should be brought in line with it; I can do that next.

Question
========
Bring section 4.1 in line with section 3.

Answer
======
Section 4.1 now matches Section 3, and the paper still compiles cleanly at 28 pages.

**§4.1, "State encoding":**
- A state is the boundary datum β of Section 3, stored as one entry per frontier vertex. All states at a step list the frontier vertices in the same order.
- The entries are: 0 (no edge yet), −1 (interior), or a label. Paired ends share a label, so it appears twice; a dangling end's label appears once.
- Labels are renumbered in order of first appearance, so each datum has exactly one tuple. This is the one-to-one correspondence used for the bound S(w) in §3.5.
- There is no counter c any more. A chain with no end left on the frontier breaks condition (b), so it is rejected at once before the last step and counted at once at the last step.
- One closing paragraph covers the C layout: 4 bits per entry, 16 entries in a 64-bit key, so frontiers up to width 15 fit.

**§4.2, now "A subtle correctness bug and its history":** the n = 15 phantom-state bug (11 instead of 1) is now explained as the first version not applying condition (b). Then:
- the flag c was the first fix;
- it became redundant once (b) is checked whenever a chain closes, and the current code stores no flag;
- the flag bits are what limited the old key to 15 entries, which is what broke n = 75. This cross-references the results section, which already says so.

**Knock-on fixes:**
- **Pruning section:** it used σ for a state and σ_u for an entry, while Section 3 uses σ for the vertex ordering. I renamed these to β and s_u (18 lines). I also replaced "half-external chains" with "dangling ends", the term §3 and §4 now use.
- **Cross-references:** the three references that point at the
  encoding now go to the new §4.1 label rather than the section as a
  whole.
  
Question
========
A reference point: I thought that if a Chinese name is Zhao Hui Du,
that Zhao was the family name. If that's the case we should refer to
him either as Zhao or the full name Zhao Hui Du.

Answer
======
I don't think Zhao is his family name. Most likely it's Du, so "Du" is the right short form.

My reasoning:

- **The name parses naturally as given name Zhaohui plus family name Du.** Zhaohui (朝晖, 昭辉 and similar) is a very common Chinese given name, and Du (杜) is a common family name. Read your way, his given name would be "Hui Du", and Du is not a usual second syllable in a given name. Zhao (赵) is also a common family name, so on its face the order is ambiguous; it's the "Hui Du" half that makes that reading unlikely.
- **He writes it in Western order.** On OEIS and its wiki he appears as "Zhao Hui Du". Chinese contributors writing in English, like Zhi-Wei Sun, usually put the given name first and the family name last.
- **Unrelated people with the same romanization use that order.** For example, a DBLP author lists as "Zhaohui Du", with the family name last.

This is an inference, not something I found stated. I couldn't find his name in Chinese characters or any page that says outright which part is his family name.

Since you've already contacted him through the OEIS wiki, the simplest way to settle it is to ask him how he wants to be cited.

The paper and talks currently say "Zhao Hui Du" in full at first
mention, and use "Du's idea" and "Du's tests" after that. If Du is his
family name, that's correct as it stands. If you'd rather not depend
on the inference, I can switch every short reference to the full name
"Zhao Hui Du", which is right either way.

Question
========
Could you produce a separate comment annotated version of Zhao Hui
Du's `path4.cpp` to indicate where he has the algorithm for pruning
states? I'd like to send it to him, and ask if he also has a write up
somewhere.


Answer
======

I've made the annotated copy of Zhao Hui Du's `path4.cpp`. It's `path4_annotated.cpp`, sent here and also saved next to the original in `doc/contrib`.

**I only added lines.** Every added line starts with `// [VM]`, and I checked that deleting those lines gives back your copy of `path4.cpp` exactly. The annotated file also compiles and gives the right counts for N = 25 (10) and N = 30 (20). The header gives the md5 of the copy I worked from. I didn't compare it byte for byte with the version in his GitHub repository.

**What the annotations cover:**
- **Header:** what the program counts (A071983). How it works:
  - it adds a pseudo-edge between the path's two ends, so it really counts Hamiltonian cycles;
  - it processes vertices in descending order;
  - it records path fragments as their end pairs, and degree-2 vertices in a bitmask;
  - it runs the dynamic program for D levels, then switches to depth-first search.

  A summary of where the pruning is follows.
- **The pruning, marked where it happens:**
  - **(P1)** in `makenewis`: a cycle may close only when it is the last fragment and every remaining vertex already has degree 2.
  - **(P2)** the counting test `cnpair + mbc(x) < x` at every call site, with a note that `2·cnpair + mbc(x) ≤ x−1` would also be sound and sharper.
  - **(P3)** inside `is_connected`. It defines the remaining graph, which excludes the edge between a fragment's own two ends, then marks three tests:
    - **(a)** the degree test: a vertex of degree 1 is pruned;
    - **(b)** the connectivity test;
    - **(c)** forced edges: an end with only one possible edge is joined at once, and the whole test is re-run on the result.
- **Our analogue:** the header says our code uses versions of (a) and (b), and credits the idea to his program. Ours allows up to two path ends instead of none, because we don't add a pseudo-edge. It also says we don't use (c).

Here's a possible note to send with it:

> Dear Zhao Hui Du,
>
> I've been computing A071983 (Hamiltonian paths in the square-sum graph) with a frontier dynamic program over pathwidth-optimal vertex orderings, and the values now go up to n = 75. Your path4.cpp was very helpful. In particular, pruning states whose remaining graph is disconnected or has a vertex of degree 1 gave us about a 4× speedup at n = 61, and I credit the idea to you in the paper. I've attached a copy of path4.cpp with comments marking where I believe the pruning happens; the code itself is unchanged. Could you tell me whether I've understood it correctly, and whether you have a write-up of the method (or of the values you computed for A071983 and A071984) that I could cite? I'd also like to know how you'd prefer your name to appear in the citation.
>
> Best regards,
> Victor Miller

The last question in the note also settles which part of his name is
the family name.

Question
========
Here is how he gave his name and email. Does that help in determining
what his family name is? 杜朝晖 <zhaohuidu2016@163.com>

Answer
======
Yes, that settles it: his family name is Du.

Written in Chinese, 杜朝晖 puts the family name first:
- **杜 (Dù)** is the family name, and a common one.
- **朝晖 (Zhāohuī)** is his given name, meaning "morning sunlight".

So in Chinese order he is Du Zhaohui. "Zhao Hui Du" is the Western order he uses himself, with the given name split into two syllables. His email address, zhaohuidu, follows the same pattern: given name first, then family name.

The paper and talks already treat him this way, so nothing needs to change:
- The first mention uses his full name, "Zhao Hui Du".
- After that they say "Du's idea" and "Du's tests".
- The BibTeX entry `DuPath4` has `author = {Du, Zhao Hui}`, so BibTeX treats Du as the surname and sorts and abbreviates the entry correctly.

If you'd like the Chinese characters in the citation too, the entry
could read `{Du, Zhao Hui (杜朝晖)}`. That needs a CJK-capable setup
such as `xeCJK` or `CJKutf8`, so I'd only add it if he asks for it.

Question
========
Yes, add that (this is in keeping with the practice of Donald Knuth).

Answer
======
No figures; edit in place, then compile in the container which has CJK fonts.

I've added the Chinese characters to the citation. The reference now prints as:

> [6] Zhao Hui Du (杜朝晖), *path4.cpp: counting Hamiltonian paths in the square-sum graph*, C++ program in the emathgroup selectedTopics repository, …

I compiled the paper (28 pages, no errors or undefined references) and checked that the characters render correctly in the bibliography. The entry still sorts under Du.

**What changed:**
- **`square_sum.bib`:** the `DuPath4` author is now `{{Du\zhparen{杜朝晖}}, Zhao Hui}`. I also added `@preamble{"\providecommand{\zhparen}[1]{}"}` at the top of the file. Any other paper that cites this entry without CJK support then just prints "Du" instead of failing.
- **`hampath_paper_full.tex`:** loads `CJKutf8` and defines `\zhparen{…}` as " (…)" set in the gbsn (Song) font. The same macro will work for any other Chinese names you add later.

**Building it yourself:** the paper now needs the `CJK` package and the Arphic gbsn font.
- MacTeX's full installation includes both.
- With BasicTeX, run `tlmgr install cjk arphic`.
- The Linux VM I've been using for builds has neither and can't
  install them. From now on I'll compile this paper in my own
  workspace, where I installed them.
  
Question
========
Look at the two files in the main directory `m2pro-run-58.txt` and
`m3-run-58.txt` They were run with the same `work_model.json` (and you
can see that the ordering is the same). The m2pro is about 3x than the
m3. I realize that it has 8 threads instead of 4 and 18GB instead of
16GB for the m3. I thought that the m3 was supposed to be slightly
faster. Can you account for the difference?

Answer
======
Mostly yes: the M2 Pro runs twice as many threads and has twice the memory bandwidth, which together roughly account for a factor near 3. The M3's faster cores win back only about 15%. One part I can't explain from the logs, and the experiment below would settle it.

**What the logs show.** Both runs use the same ordering and produce the same answer, H(58) = 123092214818.
- **Run time:** 13.6 s on the M2 Pro versus 41.1 s on the M3.
- **The slowdown is uniform:** every expensive step is 2.5–3.9× slower on the M3. A steady ratio like that points to throughput, not to one bad step.
- **No memory pressure:** the largest table has only 5.5 million states. Neither run used external storage, and 16 GB versus 18 GB of RAM plays no part at n = 58.

**What the hardware predicts:**
- **Threads, about 2×.** The M2 Pro run used 8 worker threads and the M3 run 4. The M3 has 4 performance cores, so 4 threads is right for it. The M2 Pro has 6 or 8 performance cores depending on the model, so all 8 threads were fast cores on the 12-core model.
- **Per-core speed, about 15% in the M3's favour.** Apple says the M3 performance cores are about 15% faster than the M2's. That's the "slightly faster" you expected, but it applies per core.
- **Memory bandwidth, the main extra factor.** The base M3 has 100 GB/s and the M2 Pro has 200 GB/s. The sort–merge stage moves every generated state through the radix sort, the run buffers and the merge, so it is limited by memory traffic rather than arithmetic. With 4 threads the M3 is probably already close to its bandwidth limit.

Putting these together, 2× threads divided by 1.15× core speed gives about 1.7×. If the DP is largely bandwidth-limited, the doubled bandwidth plausibly brings the total to about 3×.

**The part I can't explain.** The single-threaded ordering step was also about twice as slow on the M3: 3.0 s versus 1.4 s for the work-model optimisation. Hardware differences don't predict that. Two things could cause it:
- You built the M3 run with `--cc gcc-16` and the M2 Pro run with Apple clang. The ordering optimiser generates and compiles C code, so its time may include a gcc-16 compile.
- Something may have slowed the M3 itself: Low Power Mode, other load, or the job being scheduled onto efficiency cores.

The two `machine.yaml` files also differ (`SM_RBUF_SIZE` 32 vs 128, `SM_BB_BUF` 2048 vs 1024, worker cap), though I'd expect those to matter less.

**Two runs would separate the causes:**
1. Rerun the M3 with Apple clang (drop `--cc`) and check that Low Power Mode is off. If the ordering time falls to about 1.5 s, the compiler or power setting explains the unexplained part.
2. Run the M2 Pro with `SM_NTHREADS=4` in its `machine.yaml`. At equal thread counts, the remaining M2 Pro / M3 ratio isolates bandwidth against per-core speed.

Also, the M3 has 4 efficiency cores the run doesn't use. Trying 6–8
threads on it may help somewhat, but if bandwidth is the limit, extra
threads won't help much.

Question
========
It must be the bandwidth. I went back to using the Apple clang and
changed the threads to 8, but the total time on M3 is now 39.07. Low
power mode is off.  The M3 is an iMac desktop.

Answer
======
That run doesn't quite prove it's bandwidth, because going from 4 to 8 threads on the M3 changes something else too.

**The 8-thread result has two possible explanations.**
- **Bandwidth:** with 4 threads the M3's memory is already saturated, so more threads can't help. You're right that this would fit.
- **Mixed core speeds:** the M3 has 4 performance cores and 4 efficiency cores, so 4 of the 8 threads ran on the slower efficiency cores. Our workers each get an equal-sized slice of the table. That balances well when all cores run at the same speed, but here each step waits for the slowest worker. In that case adding threads gains almost nothing even when bandwidth isn't the limit.

Either one would turn 41.1 s into 39.1 s.

**Three checks would separate them:**
1. **Thread scaling on the M3:** compare 1, 2 and 4 threads. If going from 2 to 4 gives much less than 2×, memory bandwidth is the limit. If 4 threads is nearly twice as fast as 2, the cores are the limit, and the 8-thread run was held back by the efficiency cores.
2. **Worker imbalance in the 8-thread run:** add `--instrument`. Each step then prints the slowest and average worker compute time. A ratio well above the 1.03–1.19 we see on the Linux machine means the efficiency cores are setting the pace.
3. **The M2 Pro at 4 threads:** this gives the cleanest single comparison. Same number of fast cores on both machines, so whatever ratio remains is bandwidth against per-core speed.

The ordering times in your new log should also say whether gcc-16 caused the 2× slowdown in the single-threaded step.

If the efficiency cores turn out to be the problem, the fix is to
split the work into smaller pieces that workers pick up as they
finish, rather than one fixed slice each. On a machine that mixes fast
and slow cores it could matter, so it would be worth measuring before
deciding.

Question
========
When I was using 4 cores on the M3 I also got 39 seconds, so the extra
cores made no difference.

Answer
======
That still doesn't settle it, because both explanations predict the same thing here.

- **Bandwidth limit:** if 4 threads already saturate the M3's memory, then 8 threads take the same 39 s.
- **Waiting on the slow cores:** each worker gets an equal slice of every step. With 8 threads, 4 of the slices run on efficiency cores, and each step lasts until the slowest slice finishes. Suppose an efficiency core runs at about half the speed of a performance core on this code (I haven't measured that). Then a 1/8 slice on an efficiency core takes as long as a 1/4 slice on a performance core, which also gives 39 s.

**The run that decides it is the M3 with 2 threads.**
- If 2 threads take well under twice the 4-thread time, say 50–60 s, then memory bandwidth is the limit. Extra threads beyond about 2–4 can't help on this machine.
- If 2 threads take close to 78 s, the M3's performance cores aren't bandwidth-limited at 4 threads. Then the 8-thread run is being held back by the efficiency cores, and giving work to whichever worker is free would let the M3 gain from them.

Your runs also show the compiler mattered only a little: gcc-16 gave
41 s and Apple clang 39 s at 4 threads. So the compiler doesn't
explain the 3× gap with the M2 Pro.

Question
========
Running with 2 cores took 53.186 seconds, only 50% longer than 4
cores.

Answer
======
That 2-thread run shows the M3 stops scaling early, but it can't yet tell us why. There are two explanations, and the instrumented run below separates them.

**What the numbers say.** Times were 53.2 s with 2 threads, 39 s with 4, and 39 s with 8.
- Going from 2 to 4 threads gave 1.36×, against an ideal of 2×.
- Going from 4 to 8 gave nothing.

**Two explanations fit equally well:**

1. **A serial part.** Suppose the time is T(k) = s + p/k, where s is work done by one thread and p is work split across k threads. Fitting the 2- and 4-thread times gives s ≈ 25 s and p ≈ 57 s.
   - That predicts about 32 s with 8 threads. The extra slowness of the efficiency cores would absorb the difference, which fits the 39 s you saw.
   - There is an obvious candidate for s. Merges run single-threaded until a table reaches `SM_PAR_MERGE_THRESH` = 50 million states. At n = 58 the largest table is 5.5 million, so every merge in this run is sequential.
2. **Bandwidth saturation.** The parallel phases may already be close to the M3's 100 GB/s with 2–4 threads.

The two can combine, and the 3× gap with the M2 Pro suggests they do:
- With s ≈ 25 s on the M3, the M2 Pro's whole run of 13.6 s means its sequential part is at least about 2× faster.
- Its performance cores are only about 15% faster per core, so that serial part can't be compute-bound.
- A sequential merge streams through memory, so the M2 Pro's higher bandwidth would show up there even with one thread.

**Telling them apart.** Run n = 58 once on the M3 with `--instrument` and 4 threads. Each step then reports:
- `compute` (generation and sort, parallel);
- `merge_runs(seq)`;
- `par_merge`.

Summing the `merge_runs(seq)` times gives s directly, without the fit. A 1-thread run would add a third data point to check the model.

**If the sequential merge turns out to be large, there's a cheap fix.** Lower `SM_PAR_MERGE_THRESH` in `machine.yaml`, to something like 1 million, so mid-sized tables merge in parallel too. It's just a setting, so you can try it before we change any code. It would help every machine at small and medium n, the M2 Pro included.

Question
========
Look at `m3-instrumented-58.txt`

Answer
======
The instrumented run rules out the sequential merge I suspected. Almost all the time is in the parallel generation phase, which is evenly balanced across threads and still scales poorly.

**Where the 39 s go** (summed over steps, 4 threads):

| phase | time | share |
|---|---|---|
| generation, slowest worker | 27.5 s | 70% |
| flush (sort of worker buffers), slowest worker | 3.7 s | 9% |
| `par_merge` | 4.1 s | 11% |
| RAM merge (`T=1`) | 4.1 s | 11% |
| `merge_runs(seq)` | 0 | 0 |

Corrections to my last two messages:
- **Sequential merge:** the `merge_runs(seq)` step is zero throughout. The only stage that looks single-threaded is the RAM merge, at about 4 s. The 25 s serial part I fitted from the 2- and 4-thread times doesn't exist.
- **Uneven workers:** ruled out. Slowest and average worker times differ by about 1% in every step, so no thread is holding the others back.
- **Memory bandwidth:** unlikely. The tables are small: 5.5M states at most, and peak memory is 0.62 GB. The step that dominates (step 42) handles 5.47M input states. Each worker spends about 5 µs of compute per input state, and writes about 1 GB in total over 6.7 s. That is far below 100 GB/s, so the generation phase looks compute-bound, not bandwidth-bound.

**What's left unexplained.** Generation is about 70% of the run, it's perfectly balanced and it isn't streaming much memory. Yet doubling the threads from 2 to 4 gave only 1.36× overall. That only works out if each thread does less work per second with 4 threads running than with 2. The cause could be:
- shared L2 cache or memory-latency contention on the M3's performance cluster;
- the cores clocking down with more of them active;
- threads moving onto the efficiency cores.

The M2 Pro looks better per thread as well. Assuming its time divides the same way, its 8 threads use about 76 thread-seconds of generation, against about 110 on the M3, even though its cores are rated slower. That is an estimate; we have no instrumented M2 Pro run to confirm it.

**To pin it down,** run the same n = 58 command with `--instrument` four times:
- on the M3 with 1 thread and with 2 threads;
- on the M2 Pro with 4 threads and with 8 threads.

Then the slowest-worker generation time × threads, per input state, gives each machine's cost per thread directly:
- **Flat across thread counts on each machine:** the cores scale normally, and the M3 is simply slower per thread on this code. A profile of the generation loop would then show why.
- **Rising with thread count, on the M3 especially:** that is
  contention for something shared on the chip, and we can measure
  what.
  
Question
========
In `data/m3pro` are logs from runs on an m3pro/18GB. If you notice,
n=68 was faster than n=64,65,66,67. This emphasizes what we noted
previously: our `work_model.json` and the secondary optimization is
not doing the best job of minimizing states.

Answer
======
The logs back up your point: the model's ranking of n = 63–68 doesn't match what the runs actually cost. On their own, though, they don't prove it chose a bad ordering for any one n.

| n | model value | total states | peak table | DP time | time per state |
|---|---|---|---|---|---|
| 63 | 155.4 | 3.27e9 | 1.76e8 | 599 s | 183 ns |
| 64 | 160.6 | **4.65e9** | 2.24e8 | **867 s** | 187 ns |
| 65 | 165.5 | 2.94e9 | 2.79e8 | 670 s | 228 ns |
| 66 | 170.5 | 3.99e9 | 2.37e8 | 811 s | 203 ns |
| 67 | 175.8 | 3.39e9 | 2.82e8 | 813 s | 240 ns |
| 68 | 181.0 | 3.20e9 | 2.84e8 | 715 s | 223 ns |

All six have pathwidth 14.

**What the table shows:**
- **The model value just climbs with n**, about 5 per step. The real cost doesn't: n = 64 needed 45% more states than n = 65. So the model value mostly tracks n and says very little about which orderings are cheap.
- **Time follows total states, with a second factor.** Time per state rises from 183 to 240 ns as the peak table grows. On 18 GB, a bigger peak means more memory pressure and some spilling. So the real cost depends on the peak as well as the total, and the current cost function has no peak term.

**The caveat:** G_n changes with n, so n = 68 could simply be an easier graph than n = 64. To show the secondary optimization picks badly, we need orderings compared at the same n. We have some evidence of that already:
- At n = 75, the V7 optimum needed 24% fewer states than the work-model optimum.
- For 50 ≤ n ≤ 56, total states across optimal orderings varied by 1.4–3.0×.

**How to settle it at the sizes that matter:**
1. **Measure the spread at n = 64.** The `ordering_study.py` driver runs the work, V7 and V2 optima plus samples from the DAG at one n. Running it at n = 64 would tell us how much the current choice leaves on the table. It's about 15 minutes per ordering on this laptop.
2. **Fit a cost model to states instead of time.** Every log now records `states_in` and `states_out` at each step, along with the step's features: number of back edges, eliminations, frontier change. That's thousands of steps from n = 55–75 across four machines. If we fit the per-step growth factor out/in to those step-local features, the Pareto-label optimizer can minimize predicted total states exactly over the DAG, plus a term for the peak. That separates "which ordering produces fewer states" from "how fast this machine processes a state", which are mixed together in the current time-fitted model.

My suggestion is to do (2) and check it against (1). I'd write the
design note first, as with the earlier changes. Shall I start it?

Question
========
Do (2) and then check against (1). Write the design note first. Right
now I'm running the ordering_study on the m3pro/18GB. It's only
through n=59, but I'd say that opt-v2, v2-rank2 and v2-rank3 are
winning buy a very large margin. Do you want me to give you the
generated json's for the ordering?

Answer
======
The design note is in `doc/state_model_design.md`. Yes, please send the ordering-study results, and send the whole `data/ordering_study` directory rather than just the candidate JSONs.

**What to send.** The directory should hold two kinds of file:
- `cands_<n>.json`: the fixed candidate orderings for each n.
- The per-run JSONs under `data/ordering_study/<host>/`. These are the ones I need most.

Each run record has the step table (`states_in`, `states_out` after pruning, `n_back`, frontier) for one ordering. That's what the refit trains on. It's also how I'll check ranking within one n, which is what the current model gets wrong. Copy what's finished so far and send the rest when the study ends. The tool skips completed runs, so the copy won't interfere with the run.

**What the note diagnoses about the current `work_model.json`:**
- **Unrepresentative training data.** It was fitted on 407 steps from 9 runs, all at n = 60. Those runs used the old code: unpruned, with the closed-chain flag. Its "leave-one-n-out" r² equals its in-sample r², because there was only one n to leave out.
- **A feature that isn't structural.** It includes `step/(n−1)`, which describes where a step falls in the run, not what the step does.
- **An out-of-date objective.** It weights each step by 2^{n_back}, but the DP now enumerates only 1 + n_back + C(n_back, 2) masks per state.
- **No term for the peak table.**

V2 has no fitted parameters at all, so V2 winning suggests the fitted model is doing worse than no model.

**The plan in the note:**
1. **Refit on current data.** Use only pruned runs from the current code, the ordering-study runs above all. Drop the position feature. Fit by least squares, weighted by `states_in` and penalised (ridge).
2. **Validate on ranking.** Judge the fit by how well it ranks orderings at the same n (Spearman ρ, and regret against the best measured candidate), refitting without each n before testing on it.
3. **Optimise total states.** Add `--cost states`, which minimises predicted total states exactly over the DAG within the optimiser's existing interface. A peak term would need an extension to the optimiser, so it's deferred unless the data show the peak matters separately from the total.
4. **Decide the default.** The new model becomes the default only if it beats V2 on both median and worst-case regret out of sample. Otherwise V2 becomes the default.
5. **Check against the study (your item 1).** Two parts:
   - rank the existing candidates by each model, which needs no new runs;
   - run the new model's own optimum at each n from 58 to 64. That's about 15 minutes per n at the top of the range on the M3 Pro.

Once your files arrive I'll start on steps 1 and 2.

Question
========
The whole ordering_study run is taking a long time. The output, so
far, is in `data/new_order.tar`

Answer
======
Now I'll append the results to the design note.

I've done (2) and checked it against (1), and the refit doesn't work: the state-count model still ranks orderings badly, and the simple V2 cost is clearly better. I've appended the results to `doc/state_model_design.md` as §6.

**What your study shows.** All 23 candidates finished at each of n = 58–61; n = 62 has 3 so far. Each entry is total states as a multiple of the best candidate at that n:

| n | V2 optimum | best fitted-model optimum | old work model | V7 optimum |
|---|---|---|---|---|
| 58 | **1.00** | 1.21 | 1.67 | 2.06 |
| 59 | **1.00** | 1.21 | 4.39 | 3.99 |
| 60 | 1.14 | 1.26 | 1.79 | 1.46 |
| 61 | **1.00** | 2.59 | 2.59 | 1.14 |

At n = 61, V2 needed 2.6× fewer states than the work model (5.8e8 against 1.5e9), and the DP took 110 s instead of 276 s. Your V2 rank 2 and rank 3 orderings produce exactly the same tables as the V2 optimum, so they are effectively duplicates.

**The refit.** I fitted new state-count models only on current pruned data:
- your study runs, plus the twelve single-ordering logs (n = 63–68 on the M3 Pro, n = 61–75 on Linux);
- two feature sets: the old features without the position term, and that plus the true back-edge count;
- each fit tested on an n it hadn't seen, by ranking that n's 23 candidates.

The fits ranked poorly. Rank correlation with the measured totals was between −0.08 and 0.66, and choosing by them would have cost up to 3.3× the best candidate's states. V2 ranks better at three of the four sizes (rank correlation 0.30–0.71), with regret 1.00, 1.00, 1.14 and 1.00. The likely cause is that small per-step prediction errors compound over about 40 steps, which swamps the real differences between orderings. By the decision rule in the note, V2 should become the default.

**Caveats:**
- **The pool favours V2.** The V2 optimum is one of the candidates, so any V2-like cost will pick it. Variants of V2 (different multiplier, different back-edge count, frontier exponent from 1 to 16) all tie at an average regret of 1.03. To choose among them, their own optimal orderings have to be run.
- **V2 isn't optimal.** At n = 60, one random sample beat V2 by 14%, and none of our costs finds it.
- **The back-edge count V2 uses isn't the one the DP branches on.** It counts only back-neighbours that stay on the frontier after the step; the DP branches on all of them (that count plus the number eliminated). The old work model used the same partial count.
- **Three n = 61 samples ran 3–4× slow** for normal state counts, which looks like memory pressure or other load on the machine. I compared orderings by state counts, not times.
- **The repository's `work_model.json` isn't the copy your study used** (they have different checksums), so the old-work-model ranking row in the note's table is for the repository copy. The optimum's realised state count in the table above is from your run.

**Proposed next steps:**
1. Change the default to `--kpw-cost v2`, a one-line change in `ham_count.py`. Say if you want it.
2. Rerun n = 64 on the M3 Pro with `--kpw-cost v2`. It took 867 s with the work model, so this confirms the gain at production size.
3. Run the optimal orderings of two or three V2 variants at n = 58–61
   to choose within the family. Each run takes 10–110 s.
   
Question
========
Are the details of the V2 model explained in the hampath paper?

Answer
======
Partly. The paper gives V2's formula and history, but not the version that won in your study, and its verdict on V2 is now out of date.

**What the paper says.** V2 is defined in §9.5, "Evolution of the cost function":

  cost₂(σ) = Σ_s 2^{n_back(s)}·(f_s/pw)² + 0.001·Σ_s f_s

The section tells the story from the simulated-annealing era. V2 was the best of V1–V5 at n = 58 (138 s). It then "failed" at n = 59 and n = 61, because a plateau of expanding steps at full width scored no worse than isolated cheap steps. The geometric-proxy cost V5 was then adopted to fix that. A table later in the section summarises V1–V5.

**What it doesn't say:**

1. **That conclusion no longer holds.** It came from legacy, unpruned code, with annealing started from a MaxSAT ordering, so V2 never reached its own optimum. In your study, the exact V2 optimum over the DAG, with pruning, is the best or near-best ordering at every n from 58 to 61. Its descendants V5/V7 and the fitted work models do worse. §10 mentions V2 only through the 0.3–1.7% DAG-restriction check.
2. **The n_back in the formula isn't the one the optimiser uses.** The paper's n_back (its macro `\nb`) is the number of back edges the DP branches on, as in §7, which enumerates 2^{n_back} subsets. The `model_v2` that produced `opt-v2` in your study counts only the back-neighbours that stay on the frontier after the step. That is the DP's count minus the neighbours eliminated at that step. So the ordering that won is not V2 as the paper writes it, and the paper never mentions the difference.
3. **The 2^{n_back} factor is out of date.** The DP now enumerates only 1 + n_back + C(n_back, 2) masks per state. Since V2 is a heuristic rather than a work count, this matters only for the motivation the paper gives it.

Here is what I'd add to the paper once we've settled which V2 variant to use (next step (3) from before):
- A short paragraph in §10 that defines the V2 variant actually optimised over the DAG, with its n_back.
- The study table, giving each optimum's state total as a multiple of the best candidate at n = 58–61.
- A sentence in §9.5 saying the "failure" was a failure of the annealing, not of the cost.

I'd hold off on these text changes until the variant runs are
done. Alternatively, I can draft them now and fill in the numbers
afterwards.

Question
========
The ordering run through n=64 finished. Look at the updated file
`data/new_order.tar` . I think that we should step back and think more
clearly rather than being guided by just some empirical tests. You
mentioned that it looks like the work is proportional to the number of
states, but I think a better measure might be the number of edges in
the labeled (S,v) graph.

Answer
======
I agree that edges are the better measure. The study backs it up, and it leads to a cost function with no fitted parameters that ranks orderings better than V2. I've added the analysis to the design note as §7.

**Edges are what the DP pays for.** The states at step t and the transitions β → β·B that survive the validity and pruning tests form a layered graph. It is the frontier version of your graph on the (S, v) states. Each edge is one contribution that gets generated, buffered, sorted and merged. The `raw_M` column in the instrumented logs counts exactly these edges; states are what remains after duplicate keys are merged. In your study (n = 58–64, 164 runs):
- **Time is proportional to edges.** Generation costs 72–88 ns per edge across all orderings and all n, and log(time) against log(edges) has correlation 0.99 at n = 58–61. Edges per state grow from 1.8 to 2.4 with n, so states are the weaker predictor.
- **Times on the laptop aren't reliable.** Some runs at n = 61–64 spent 3× longer per edge in generation. This is the machine, not the ordering. At n = 63, v2-rank2 and v2-rank3 produce identical tables, yet one took 567 s and the other 1539 s. So orderings should be compared by edge count, not time.
- **The V2 optimum (opt-v2) has the fewest edges** at every n except 60, where it has 8% more than sample8.

**A provable bound.** For each frontier vertex u, let d_S(u) be its number of already-processed neighbours. In any valid state, u has degree at most min(2, d_S(u)). Two path ends can be paired only if they lie in the same component of G[S]. After pruning there are at most two dangling ends. Let B(S) be the number of states that satisfy these constraints; it is quick to compute. Then

  E_t ≤ |L_{t−1}|·m(n_back) ≤ B(S_{t−1})·m(n_back),

where E_t is the number of edges at step t, L_{t−1} is the table of states going into the step, and m(n_back) = 1 + n_back + C(n_back, 2) is the number of edge subsets the DP tries. So U(σ) = Σ_t B(S_{t−1})·m(n_back,t) is an upper bound on the total edges. It is a sum of independent per-step terms, so its exact optimum over the DAG is a plain shortest path.

**Ranking test.** This is the Spearman correlation between each cost and the realised edge counts over the 23–24 candidates at each n:

| n | 58 | 59 | 60 | 61 | 62 | 63 | 64 |
|---|---|---|---|---|---|---|---|
| U | 0.82 | 0.87 | 0.60 | 0.66 | 0.75 | 0.73 | 0.77 |
| V2, as optimised | 0.66 | 0.61 | 0.48 | 0.37 | 0.47 | 0.24 | 0.49 |
| V2, as in the paper | 0.56 | 0.59 | 0.26 | 0.33 | 0.40 | 0.29 | 0.53 |

U ranks better than V2 at every n. Two caveats:
- **The bound is loose.** The real tables fill a median of 30% of B. For choosing an ordering, only the ranking matters.
- **The pool can't show U's real benefit.** None of the candidates is U's own optimum, so picking from this pool, U chooses the same orderings V2 does.

**V2 is coarse.** At n = 63 and 64, V2's ranks 1–3 have essentially the same V2 cost as its optimum, but 11–16% more edges.

**Next steps, as in §7 of the note:**
1. **Add the prefix set to the optimiser's per-step information.** This is a small change in kobayashi-pw, because B(S) needs the prefix S and not just the frontier. Then add `--kpw-cost edges` to optimise U exactly.
2. **Run U's optimal ordering at n = 58–64** and compare its edge count with opt-v2's. Those runs take 10 s to about 10 min each on the M3 Pro.
3. **Tighten B** if that helps, for example with Zhao Hui Du's endpoint test applied to future degrees. Each tightening is still a proved bound.

Shall I implement step 1?

Question
========
Implement step 1

Answer
======
I've implemented step 1: `--kpw-cost edges` now finds the ordering that exactly minimizes the edge bound U over the DAG. In a first run at n = 58, that ordering produced 10% fewer edges than the best ordering in your study.

**At n = 58** (one run, on my VM): finding the ordering took 1.5 s, and the DP gave the correct count.

| ordering | edges | states |
|---|---|---|
| edges optimum | 76 M | 47.05 M |
| opt-v2 (best in your study) | 84 M | 47.14 M |

Edges here is the sum of the per-step `raw_M` values (counts in millions), the same measure as in your study. The state counts are essentially equal. This is a single n, so it needs the n = 58–64 runs on your machine before drawing conclusions.

**What changed in kobayashi-pw:**
- Each step of the optimiser can now see the prefix placed so far. That's what the bound needs: each frontier vertex's number of neighbours in the prefix. The new field has a default, so existing costs are unaffected.
- The bound B and the new `edges` cost exist both in Python and in the DSL. With the DSL engine, the default, the cost is compiled to C.
- New tests (41, all passing):
  - B matches a direct enumeration of the possible states for small cases;
  - the masks count is right;
  - the DSL and Python optimisers give the same optimum on square-sum graphs (n = 16–30) and random graphs.
- The existing DSL cost tests still pass, except two slow cases I couldn't finish in the VM: n = 30 in `test_equals_orders_optimize`, and the second brute-force case. They don't exercise the new code, but they're worth running on your machine.

**What changed in hamiltonian:**
- `ham_kpw` accepts the `edges` cost. With the `kopt` engine it is optimised in Python, since kopt has no such cost and an additive cost needs only one label per node.
- The `--kpw-cost` help mentions it. The default is still `work`.
- New test: for orderings at n = 20, 25, 30 and 34, every step's real edge count from the reference DP is at most that step's bound. `test_kpw.py` needed small changes and passes (66 passed, 10 skipped).

Details are in §8 of `doc/state_model_design.md`.

**Before you can use it.** Nothing is committed in either repo. hamiltonian pins kobayashi-pw to a git revision, so `uv run` will keep using the old version until you:
1. commit and push the kobayashi-pw changes;
2. run `uv lock --upgrade-package kobayashi-pw` in hamiltonian.

Then this runs the comparison on the M3 Pro:
```
uv run count 58 64 --sort-merge --kpw-cost edges --kpw-engine dsl --verbose --instrument
```
Compare its total `raw_out` against opt-v2's at each n.

Question
========
I tried `--kpw-cost edges` after rebuilding `kobayashi-pw` but I get
the following error: ```cannot import name 'make_model_edges' from
'kobayashi_pw.orders'
(/Users/victorsmiller/Programming/Combinatorics/hamiltonian/.venv/lib/python3.13/site-packages/kobayashi_pw/orders.py). Did
you mean: 'make_model_v7'?```

Answer
======
Your hamiltonian environment is still installing the old version of kobayashi-pw, and the new code was never committed. Rebuilding kobayashi-pw doesn't reach it, for two reasons:

- **The version is pinned.** hamiltonian's `pyproject.toml` fixes kobayashi-pw to GitHub commit `5f52863…`, and `uv run` installs exactly that commit.
- **The new code isn't in any commit.** My kobayashi-pw changes (`orders.py`, `dsl/hampath.py` and the rest) are staged but not committed. `master` is still at `5f52863`, the same as `origin/master`.

Also, `uv lock --upgrade-package kobayashi-pw` (my earlier suggestion) won't help on its own, because the pin is a fixed `rev`.

**Option 1: use your local kobayashi-pw directly.** This is simplest while both repos are changing. `pyproject.toml` already has this option as a comment. Replace the `kobayashi-pw = { git = … }` line under `[tool.uv.sources]` with:
```toml
kobayashi-pw = { path = "../kobayashi-pw", editable = true }
```
then run:
```
cd ~/Programming/Combinatorics/hamiltonian
uv sync
uv run count 58 --sort-merge --kpw-cost edges --kpw-engine dsl --verbose --instrument
```
After that, edits in kobayashi-pw take effect immediately, with no reinstall.

**Option 2: keep the git pin.** Commit and push kobayashi-pw first:
```
cd ~/Programming/Combinatorics/kobayashi-pw
git add tests/test_edges_cost.py src/C/optcount.c tests/test_optcount.py doc/optcount.md data/optcount_sq.txt data/b_optcount_sq.txt
git commit -m "Edge-bound ordering cost (make_model_edges, DSL add_edges); optcount"
git push
```
Then in hamiltonian, set `rev = "<new commit hash>"` in `pyproject.toml` and run `uv lock && uv sync`.

The `git add` line picks up the new untracked files: the edge-cost tests and the `optcount` files from last week. The modified files are already staged.

I can't do either step from here. Git can't commit in your connected
folders, and the environment has to be rebuilt on your Mac.

Question
========
I changed `pyproject.toml` to unpin kobayashi-pw. Now it works.

Answer
======
Good. Since kobayashi-pw is now an editable install, any change there takes effect in hamiltonian without reinstalling.

Next is running the edges optimum at the study sizes on the M3 Pro:

```
uv run count 58 64 --sort-merge --kpw-cost edges --kpw-engine dsl --verbose --instrument
```

Compare its total `raw_out` (edges) with opt-v2's at each n. Use edges rather than time, because some study runs on this laptop were up to 3× slower with identical tables. When it's done, send the log and I'll put the comparison in §8 of the design note.

Two things are still open:

- **Committing the repos.** Both repos have uncommitted changes. With the editable install that doesn't affect your runs, but kobayashi-pw should be committed and pushed before you pin a git revision again.
- **The default cost.** It's still `work`. I'd keep it until the n =
  58–64 runs show whether `edges` beats V2. Then we pick one, and I'll
  update the paper's ordering section to match.

Question
========
I just ran n=63 on the m3pro/18GB with `--kpw-cost edges`. It took 377
seconds as opposed to the previous best run on that machine of 580
seconds.

Answer
======
That's a substantial improvement: 377 s against your previous best of 580 s, about 35% less. It also beats every ordering in the study at n = 63. The study's best was opt-v2, which took 469 s with 4.89·10⁹ edges and 2.13·10⁹ states. The edges ordering is about 20% faster than that.

Times on this laptop vary a lot, though. In the study at n = 63, two orderings that produce identical tables took 567 s and 1539 s. So the edge and state counts are the reliable comparison. If you save the log of this run (`--verbose --instrument` gives the `raw_out` lines), I'll pull out its edge and state totals and the peak table size, compare them with opt-v2 and the work-model ordering at n = 63, and record the result in §8 of the design note.

If the edge count also comes out about 20% below opt-v2, then the
bound U predicts real savings at production size and not only at n
= 58. I'd then propose making `edges` the default cost, after the
remaining sizes (58–62 and 64) confirm it.

Question
========
The log is in `new_63_prune_edges.txt`

Answer
======
The edge counts confirm the speedup is real: the new ordering does about 30% less work than the best ordering in the study, and about 45% less than the work-model ordering.

| n = 63, M3 Pro | edges | states | peak table | DP time |
|---|---|---|---|---|
| edges optimum (this run) | 3.47·10⁹ | 1.57·10⁹ | 2.01·10⁸ | 377 s |
| opt-v2 (best in the study) | 4.89·10⁹ | 2.13·10⁹ | 2.18·10⁸ | 469 s |
| work model (your earlier run) | 6.25·10⁹ | 3.27·10⁹ | 1.76·10⁸ | 599 s |

- **Edges:** 29% fewer than opt-v2 and 44% fewer than the work-model ordering. That's a bigger gain than at n = 58, where it was 10% fewer than opt-v2.
- **States:** 27% fewer than opt-v2 and 52% fewer than the work-model ordering.
- **Time:** the 20% saving against opt-v2 is less than the 29% drop in edges would suggest. This run cost 109 ns per edge against 96 for opt-v2, which is within this laptop's run-to-run variation.
- **Peak table:** larger than the work-model ordering's, because the bound limits the total number of edges, not the peak. It still fit in memory without spilling. If the peak ever matters, the bound could be extended to cover it.

I've added the table to §8 of the design note.

This is one strong result, at n = 58 and now n = 63. The cost has no
fitted parameters and is a proved bound, which makes it a natural
default. I'd still run n = 59–62 and 64 with `--kpw-cost edges` before
switching. That shows whether it beats opt-v2 at every size, and those
runs are short except at 64. If it does, I'll make `edges` the default
and update the paper. The ordering section would then state the cost
as a proved bound on the edges of the state graph, include the study
table, and correct the V2 history.
  
Question
========
Look at `new_67_prune_edges.txt` . That's an even better result.

Answer
======
At n = 67 the edges ordering cut the DP time from 813 s to 484 s (40% less) compared with the work-model run, and the edge count fell by the same proportion.

| n = 67, M3 Pro | edges | states | peak table | spilled | DP time |
|---|---|---|---|---|---|
| edges optimum | 4.71·10⁹ | 2.00·10⁹ | 2.12·10⁸ | 2.8 GB | 484 s |
| work model (earlier run) | 8.18·10⁹ | 3.39·10⁹ | 2.82·10⁸ | 5.2 GB | 813 s |

- **Time tracks edges.** The work per edge was about the same in both runs (103 and 99 ns), so the saving is all fewer edges. The time is now also lower than the earlier work-model runs at n = 64, 66 and 67, which took 811–867 s.
- **Peak and spill fell too.** Unlike n = 63, where the peak table grew slightly, the peak dropped 25% here. The amount spilled to SSD fell from 5.2 GB to 2.8 GB.
- **Only the work model to compare with.** The study stopped at n = 64, so there is no opt-v2 run at 67. At n = 63, the edges optimum beat opt-v2 by 29% in edges and the work model by 44%; the 42% gain here is over the work model.

I've added the table to §8 of the design note.

At both n = 63 and n = 67 the new ordering cut edges and states by 30–50%, and the time fell in proportion. That's enough for me to recommend making `edges` the default `--kpw-cost` now, rather than waiting for the remaining study sizes. The cost has no fitted parameters, it is a proved upper bound on the work, and it takes about 2 s to optimise. Shall I switch the default? Once you confirm, I'll also update the paper's ordering section:

- the new cost and its bound;
- the study table;
- a note that the old V2 "failure" came from the annealing, not from
  V2 itself.
  
Question
========
Switch to that as a default. It would be good if we could work out
some sort of theoretical estimation of this. I understand that the
connectivity of the graph is a little unusual. Can the graphop models
give us a useful heuristic?

Answer
======
`edges` is now the default cost. On the theory, I think the graphop limit won't help choose orderings at n ≈ 60–75, but it should give useful asymptotic predictions.

**The switch.** `--kpw-cost` now defaults to `edges` in both `ham_count` and `ham_kpw.kpw_order`. The help text says why. The tests pass (72 passed, 10 skipped).

**Why the bound works, and how tight it is.** The bound counts the states compatible with each frontier vertex's degree into the processed vertices. A vertex also needs enough unprocessed neighbours to reach degree 2, unless it ends the path. I added that second constraint to get a two-sided bound B₂, and checked it on your study data (n = 58–64):

| bound | states / bound: median | 10–90% range | max |
|---|---|---|---|
| B (degrees into processed vertices only) | 0.30 | 0.10–0.56 | 0.81 |
| B₂ (degrees on both sides) | 0.49 | 0.14–0.90 | **1.00** |

B₂ is attained exactly at some steps, so for this graph it is the right first-order quantity. It doesn't rank orderings better than the current bound, though, so the optimiser keeps the current one. The remaining gap, the factor between 0.1 and 0.9, comes from which path ends can actually be joined: through the processed vertices on one side, and through the unprocessed ones on the other.

**What the graphop can and can't give.** The limit object in the bounds paper has kernel κ(x,y) = 1/(2√(x+y)) plus the residue structure.

- **Choosing orderings at our sizes: probably no help.** The bound already uses the exact local degrees of G_n. The limit only averages them, and loses the residue effects that make one ordering better than another at n ≈ 60–75.
- **Asymptotics: plausibly yes.** Degrees grow like √n, and edges join far-apart positions (x + y ≈ k²/n), so the limit looks like an expander. That suggests three things:
  1. **Pathwidth is linear in n.** The data fit pw/n ≈ 0.18–0.23 for 50 ≤ n ≤ 75 (for example 12/58, 14/61, 14/74, 15/75).
  2. **The work grows like exp((c/2)·n log n).** With frontier width w ≈ cn, the bound grows like exp((w/2) log w). The number of paths H(n) grows like exp((n/2) log n + Cn), so the DP's exponent is about c ≈ 0.2 times that of brute-force counting. This is a heuristic: it assumes pw = Θ(n) and that the bound stays a roughly constant fraction full.
  3. **The gap should shrink with n.** In the random-graph version of the limit, any two frontier ends are joined by many paths, so almost every degree-compatible state should be reachable. Our data (n = 58–64) don't show a trend yet.

The details are in §9 of `doc/state_model_design.md`.

**Possible next steps on the theory:**
1. Compute the continuum vertex-separation constant for κ and compare it with pw/n ≈ 0.2.
2. Fit log(edges) against (w/2) log w over n = 50–75 to test the growth law.
3. Try to prove pw(G_n) = Ω(n) from an expansion property of the square-sum graphs. That would be a real theorem in its own right, and it would make the asymptotic work estimate more than a heuristic.

I'd start with 2, since it uses only data we already have. Shall I go
ahead?

Question
========
Start with (2) and then try (3).

Answer
======
I've done (2) and made a start on (3). The growth law holds, and pathwidth growing linearly in n looks provable. The proof is complete except for two standard circle-method estimates, which I've stated but not written out in full. First, a correction to what I told you this morning.

**Correction: the edges ordering doesn't beat V2 everywhere.** My n = 58 and n = 63 edge counts were wrong. In the merge path these runs used, the `raw_out=` line counts entries after each worker has already removed its own duplicates. The study's edge counts come from the `dedup_stages: raw=` line, which counts everything generated. Compared on the same measure:

| n | edges ordering | opt-v2 | ratio |
|---|---|---|---|
| 58 | 99 M | 84 M | **1.18** |
| 59 | 150 M | 153 M | 0.98 |
| 63 | 4.04·10⁹ | 4.89·10⁹ | 0.83 |

Against the old default (the work model) it is still far better: 0.58 at n = 63 and 0.60 at n = 67. Against V2 it is mixed at small n. U is an upper bound, not an estimate, so its optimum needn't minimise the true number of edges. I've corrected §8 of the design note and kept `edges` as the default, since the comparison that mattered for the switch was against the work model.

To avoid this happening again, `--instrument` now prints an exact `edges=E states=S` line per step. That's a small change to `ham_dp_c.c`. At n = 40 it matches the Python reference DP at every step. The old "…M" figures are rounded down to whole millions per step, so they undercount small runs by 10–30%.

**(2) Growth law.** I ran the edges ordering on the VM at n = 30–59 with exact counts (logs in `data/edges_growth/`), and added your n = 63 and 67 runs:

- **The bound tracks the real work.** Fitting log E against log U over n = 40–67 gives slope 1.02 with an rms error of 0.27, i.e. within a factor of 1.3. That's across 4.5 orders of magnitude in E. Here E is the edge count and U the bound evaluated on the same ordering; E/U is about 0.2–0.25 for n ≥ 44.
- **Against pathwidth alone,** log E against (pw/2) log pw has slope 0.98, as the law predicts, but the error grows to a factor of about 2. The extra scatter comes from how many steps the ordering spends at full width, which ranges from 14 to 36.

So asymptotically, the work comes down to the pathwidth and how long the full-width plateau lasts.

**(3) Linear pathwidth.** The written-up proof sketch is in `doc/pathwidth_linear.md`.

- **The claim:** pw(G_n) ≥ (c − o(1))·n with c = (1 − 1/√2)/(8√2) ≈ 0.026.
- **From cut to pathwidth.** Take the first half S of any ordering. Every edge leaving S starts at a frontier vertex, and every vertex has degree at most √n + 1. So pw ≥ e(S, S^c)/(√n + 1), and it's enough to show every half-size set has a cut of order n^{3/2}.
- **The cut bound.**
  1. Weight each square k² by 2k, so the squares have density about 1.
  2. The major arcs then contribute |A||A^c| plus correction terms, which are Gauss sums times F(a/q)², where F is the Fourier transform of A.
  3. Two facts control the correction terms. First, |G(a,q)|/q ≤ 1/√2 for every q ≥ 2, with equality at q = 4. Second, the large sieve bounds Σ|F(a/q)|² by |A||A^c| + o(n²).
  4. Together these give a cut of at least (1 − 1/√2)·|A||A^c|, up to normalisation.

  The factor 1 − 1/√2 is exactly the spectral gap of the profinite part of the graphop limit, so the graphop is doing real work here.
- **What isn't written out:** Weyl's inequality on the minor arcs, and the major-arc approximation.
- **Numerical check at n = 20,000.** The smallest cut I found, among residue-class sets, intervals and a random half, is 0.276 against the proof's bound of 0.104. It comes from the residue classes {0, 1} mod 4, exactly where the Gauss sum reaches 1/√2.

**Caveats:**
- **The constant is weak.** The data give pw/n ≈ 0.2, against the proven ≈ 0.026. The losses come from dividing by the maximum degree and from the cruder weight. The note lists three ways to improve it.
- **No matching upper bound.** That pw = O(n) with c ≈ 0.2 is supported only by the data up to n = 75.
- **The consequence for the DP is conditional.** Any ordering then has a step where the bound on states is exp(Ω(n log n)). That the DP actually has to store that many states also needs the tables to stay a constant fraction full, which so far is only observed.

The natural next step is to finish the circle-method estimates
properly, which would make this a theorem for the bounds paper.

Question
========
Finish the circle method estimate

Answer
======
The circle-method estimate is now done, so pw(G_n) ≥ (c − o(1))·n with c = (1 − 1/√2)/(8√2) ≈ 0.0259 is a theorem, with an explicit power-saving error term. The 4-page note is `doc/Papers/pathwidth_linear.pdf`. It compiles cleanly against `square_sum.bib`, to which I added the large-sieve paper and Vaughan's book.

**How the proof goes:**

1. **From the cut to pathwidth.** Take the first half of an optimal ordering. Every edge leaving it starts at a frontier vertex, and every degree is at most √n + 1. So pw ≥ e(S, S^c)/(√n + 1), and it's enough to bound the cut of every half-size set from below.
2. **Reduction to a quadratic form.** I count only edges whose sum is a square k² ≤ K², K = ⌈√(2n)⌉, and give each weight 2k. That loses at most a factor 2K, and the squares then have density about 1. With u = 1_A − ½, the indicator of a crossing pair is 1_A(x)1_{A^c}(y) = ¼ + ½(u(x) − u(y)) − u(x)u(y). The middle term cancels because the weight is symmetric in x and y. So the weighted cut is n²/4 + O(n^{3/2}) minus Σ_u = Σ u(x)u(y)·λ(x+y). This step replaces the Fourier sketch I gave earlier.
3. **Main lemma: |Σ_u| ≤ (1/√2)·n²/4 + O(n^{2−δ}).** With Q = n^{1/10}:
   - **Minor arcs.** Weyl's inequality (Vaughan, Lemma 2.4), with partial summation for the weight 2k, gives sup|T| ≪ n^{1−1/40+ε}.
   - **Major arcs.** T = (G(a,q)/q)·J(β) + O(QK), proved directly by splitting k into residue classes mod q.
   - **Tails.** I replace J by the discrete sum V_M with M > 2n. Then ∫₀¹ U(a/q+β)²V_M(β)dβ = U(a/q)² holds exactly. The parts outside the arcs are controlled by the Q⁻²-spacing of the fractions a/q and by |G(a,q)| ≤ √(2q); they come to O(n^{2−1/20}).
   - **The main term.** It is Σ_q Σ_a (G(a,q)/q)·U(a/q)². The q = 1 term is (Σu)² ≤ ¼, because |A| = ⌊n/2⌋. For q ≥ 2, |G(a,q)|/q ≤ 1/√2, with equality only when 4 | q. The large sieve then bounds what's left by (1/√2)(n + Q²)·n/4.
4. **Error term.** Any δ < 1/40 works.

**Two things to know:**
- **The constant is weak.** It is 0.026, against pw/n ≈ 0.2 in the data. Most of the loss comes from dividing by the maximum degree; the rest comes from replacing the density 1/(2√(x+y)) by its minimum. The upper bound pw = O(n) is trivial, so the true constant is still open.
- **It doesn't prove the DP is slow.** Any frontier DP has to pass a width of at least cn, where up to exp(Ω(n log n)) states are possible. That the tables actually fill a constant fraction of that is only observed (about 20%), not proved.

The proof stands alone, but it would fit naturally in the bounds paper
next to the graphop section. There the factor 1 − 1/√2 reads as the
spectral gap of the profinite part. Shall I add it there?

Question
========
Yes, add it there.

Answer
======
I've added the linear-pathwidth result to the bounds paper, in both `square_sum_bounds.tex` and `square_sum_bounds_long.tex`. The short version compiles cleanly (22 pages, no undefined references or overfull boxes). I couldn't compile the long version here because this machine lacks `algorithm.sty`, so it still needs a run on yours. It has the same edits and inputs the new appendix after `app_limits_long`.

**What's in the main text** (new §4.2, "Edge expansion and pathwidth", at the end of the limit-objects section):
- **Opening paragraph:** explains the factor 1 − 1/√2 as the spectral gap of the profinite part of Λ. The largest normalized Gauss sum is 1/√2, attained exactly when 4 | q, and the archimedean part κ is bounded below on [0,1]². The theorem below does not depend on Conjecture 4.4.
- **Theorem 4.5:** every half of [n] has at least (1−1/√2)/(8√2)·n^{3/2}(1−O(n^{−δ})) edges to the other half, for some absolute δ > 0. I didn't state a specific δ, since the proof doesn't fix one.
- **Corollary 4.6:** pw(G(n)) ≥ 0.0259n(1−o(1)).
- **The mod-4 check:** at n = 20000 the set {x ≡ 0,1 mod 4} has half the cut of a random half. Dividing by ¼n^{3/2}, that's 0.276 against 0.552, while the theorem gives 0.104. A sentence ties this to Proposition 4.2, where the same modulus defeats κ.
- **Remark 4.7** ties the result to the exact counts:
  - For 50 ≤ n ≤ 75 the orderings used have width between 0.17n and 0.23n (15 at n = 75). Our logs don't say whether every one of those widths is exact pathwidth, so the text doesn't claim it.
  - About equal losses come from the cut bound (0.104 vs 0.276) and from dividing by the degree √n.
  - Any frontier DP must pass a frontier of linear width, where up to exp(Ω(n log n)) states are possible.
  - That a constant fraction of those states actually occurs is observed in our runs, not proved.

**Also changed:**
- **New appendix `app_expansion.tex`:** Appendix B, "Proof of Theorem 4.5 and Corollary 4.6", adapted from `pathwidth_linear.tex`. Its labels are prefixed `exp:` so they can't clash with the paper's, and the local macros are replaced by standard commands.
- **Introduction:** a new item in the Results list cites the theorem and corollary.
- **Citation:** the short paper has no algorithms appendix, so there the exact counts cite `MillerEngineering`. The long version cites both that appendix and `MillerEngineering`.

`pathwidth_linear.tex` is still there as a standalone note. The
rebuilt `square_sum_bounds.pdf` is in `doc/Papers`. Since I can't
delete files in your folder, I moved my preview images to
`doc/Papers/_to_delete/` for you to remove.

Question
========
The 4 newest files in `data/m3pro` give results from running on the
M3Pro/18GB macbook pro. Notice that I can now run n=75 there.

Answer
======
The n=75 run on the M3 Pro gave the right count, 9231885593047053408, matching `b071983.txt`. It took 2786 s (46 min) on 6 threads, and peak memory stayed at 11.7 GB of the 18. The counts for n=69–72 also match.

The edges ordering is what made n=75 fit on the laptop. Compared with the earlier 64-core Linux run at n=75:

| run | peak states | total states | edges | DP time |
|---|---|---|---|---|
| Linux, 64 threads, v7 ordering | 1.37 G | 15.2 G | 42.9 G | 963 s |
| M3 Pro, 6 threads, edges ordering | 0.90 G | 8.8 G | 23.9 G | 2786 s |

- **Less work at n=75.** The edges ordering cuts total work by 44% and peak states by about a third at the same width, 15. The smaller peak is what keeps the run within 18 GB.
- **Per thread, the laptop does about twice the work of the server.** It handles about 1.4 M edges/s per thread against 0.7 M for the server. Part of that is simply the smaller amount of work.
- **The cost of spilling.** About 36 GB went to SSD, and the time per edge rose from about 91 ns (n=69–72) to 116 ns. Spilling costs roughly 25%, which isn't bad for a 2× larger frontier.
- **Smaller n.** At width 14, n=69 (499 s) through n=72 (703 s) with the edges ordering all beat the work-model runs at n=63–68 (600–870 s). For example, n=69 needs 5.5 G edges against 8.7 G for n=67 under the old cost.
- **The jump to n=75.** It costs about 3× the edges of n=72, mostly because the width goes from 14 to 15.

The n=75 rows in your logs give the time per edge and the edge counts. I didn't find separate `[inst] edges=` lines in these logs, so the edge counts above are the `dedup_stages raw=` totals. That is the same measure the ordering study used.

Talk 1 still says n=75 took 17 min on 64 cores. I can add a line
saying it now runs in 46 min on an 18 GB laptop, and add this table to
`state_model_design.md`. You haven't run n=73 or n=74 on the laptop
yet; those would fill in the curve.

Question
========
The 3 newest files in `data/linux_data` are from running the new code
on the linux server. Note that there were a bunch of other users on
that server so the times may be slower because of that. Also we have
n=76.

Answer
======
The n=76 count is new: H(76) = 28,772,434,214,332,904,622. It's 3.12 times H(75), in line with recent ratios (2.0–4.2). But all three Linux runs used the old v7 ordering, not the edges ordering. The file names say `-edge`, but each log header says `ordering=kpw-dag(v7)`.

For n=75 that means two things:
- **Same work as before.** The ordering is identical to the November v7 run (the vertex sequence hashes match). Peak states (1.37 G) and edges (42.9 G) are the same, and the time differs only by load (1010 s vs 963 s).
- **Neither run is a cross-check.** Re-running the same ordering checks almost nothing. The laptop run used the different edges ordering, so that is the one that independently confirms H(75).

| run | ordering | peak states | edges | DP time |
|---|---|---|---|---|
| n=71 Linux | v7 | 0.28 G | 9.5 G | 249 s (64 thr) |
| n=71 M3 Pro | edges | 0.22 G | 6.1 G | 554 s (6 thr) |
| n=75 Linux | v7 | 1.37 G | 42.9 G | 1010 s (64 thr) |
| n=75 M3 Pro | edges | 0.90 G | 23.9 G | 2786 s (6 thr) |
| n=76 Linux | v7 | 1.75 G | 67.1 G | 1545 s (64 thr) |

So the Linux server is running stale code, or an explicit `--kpw-cost v7` is in your run script or command line. The repo's `ham_count.py` defaults to edges, and nothing in the machine yaml sets the cost. Pulling the current hamiltonian and kobayashi-pw there should fix it. Running `--kpw-cost edges` explicitly is a quick check that it took.

The load on the server shows: it does each edge about twice as slowly per thread as the laptop (about 1500 ns per edge per thread against 700). Some of that is contention from the other users.

**What I'd suggest for n=76:**
- **Re-run with the edges ordering.** If n=75 is any guide, it should need about 40% fewer edges and peak states of maybe 1.2 G. Because it traverses a different ordering, a matching count would be a real independent confirmation.
- **Hold off before adding it to `b071983.txt`.** It comes from a single run, so I'd add it, and to the talk and the paper, only after a second run agrees.
- **The laptop.** n=76 might just fit on the M3 Pro with the edges
  ordering. Peak states would be up about 35% over n=75, with heavier
  spilling, so expect something like 1.5–2 hours.
  
Question
========
I did a git pull of the new code and a `uv sync --upgrade` , but it
still doesn't use `edge` as the default.

Answer
======
The new default isn't the problem. Your server runs are choosing v7 explicitly, and there are two separate issues.

**1. Timing.** The commit that makes edges the default ("Use edge bound", 6b23fae) was made at 14:23:25 today, a minute before your message. The three Linux logs date from 13:05–13:59, so they ran on older code. If your pull was before 14:23, you got 2486dfc, which adds the edges option but still defaults to `work`.

**2. Something passes `v7` explicitly.** No commit ever defaulted to v7: it was `work` in 9e9bce8 and 2486dfc, and is `edges` now. Yet all three logs say `ordering=kpw-dag(v7)`. So the v7 comes from the command line or from a `--config` YAML. That is presumably the same invocation you used for the Nov 27 `-v7` run. Any `--kpw-cost` on the command line or in the config overrides the default, so pulling won't change it. Nothing in your local checkout sets it: no yaml, shell script or Makefile mentions `kpw_cost`. So it's on the server side: your shell history, a run script, or a config file there.

To check on the server:
```
git log -1 --format='%h %ci'                         # should be 10a254f
grep -n '"--kpw-cost"' hamiltonian/claude/ham_count.py   # should say default="edges"
grep -rn 'kpw.cost' <your run script / config yaml>
```
Then rerun with v7 removed from the command or config, or with `--kpw-cost edges` added explicitly. The log header should then read `ordering=kpw-dag(edges)` and show `opt(edges,DSL-c)`.

The kobayashi-pw side is fine. Its master (9ad10ee, "Added the edge
optimization") is pushed and has `make_model_edges`. The run would
fail with an import error, not fall back to v7, if the server had a
stale kobayashi-pw.

Question
========
The file `data/linux_data/new_75_sm_new_pruned-xedge.txt` has the run
on the linux server with `--kpw-cost edges`

Answer
======
The edges ordering works on the Linux server as well. It gives the same H(75), and the DP is 1.77× faster than the v7 run from earlier today: 572 s against 1010 s.

| run | ordering | peak states | edges | DP time | ns·thread per edge |
|---|---|---|---|---|---|
| Linux, 64 thr | v7 | 1.37 G | 42.9 G | 1010 s | 1508 |
| Linux, 64 thr | edges | 0.90 G | 23.9 G | 572 s | 1528 |
| M3 Pro, 6 thr | edges | 0.90 G | 23.9 G | 2786 s | 698 |

- **Time is proportional to edges.** On the server the cost per edge per thread is almost the same for both orderings (about 1500 ns). The speedup, 1.77×, matches the ratio of edges, 42.9/23.9 = 1.79. So the edge count really is the work measure, not merely something that correlates with it.
- **Both machines got the same ordering.** The ordering search is deterministic, so the server and the laptop produced the same vertex order and identical state and edge counts. So these two runs don't check each other. The independent confirmation of H(75) is the v7 run against the edges run, and those agree.
- **Per thread, the server is still about 2× slower than the M3 Pro.** That's true for both orderings, so it's a property of the machine and its load, not of the ordering.

For n=76 the v7 run needed 67.1 G edges. If the edges ordering gives
about the same saving it did at n=75 (0.56×), that's roughly 37 G
edges, or about 15 minutes on the server at today's load. A matching
count from that run would be the independent check you need before
adding H(76) to the b-file.

Question
========
The file `data/linux_data/new_76_sm_new_pruned-xedge.txt` has the new
n=76 run on the linux server.

Answer
======
H(76) = 28,772,434,214,332,904,622 is confirmed. The edges-ordering run gives the same count as this afternoon's v7 run, and the two used different vertex orderings, so it's a genuine independent check.

| n=76, Linux, 64 thr | peak states | total states | edges | DP time |
|---|---|---|---|---|
| v7 | 1.75 G | 23.7 G | 67.1 G | 1545 s |
| edges | 1.27 G | 16.4 G | 45.4 G | 1036 s |

- **The saving is smaller than at n=75.** The edges ordering needs 0.68× the edges of v7, against 0.56× at n=75. So my estimate of about 37 G edges and 15 minutes was optimistic; it took 45.4 G edges and 17 minutes.
- **Time still tracks edges exactly.** The cost is about 1460–1470 ns per edge per thread for both orderings, and the speedup (1.49×) matches the edge ratio (1.48×).
- **Growth from n=75 to 76.** At the same width, 15, the edges ordering needs 1.9× the edges of n=75 (45.4 G against 23.9 G).
- **The M3 Pro.** A peak of 1.27 G states is about 40% above n=75's 0.90 G. It would spill heavily, but it is probably still feasible in a few hours.

I'd add n=76 to `b071983.txt` now. I can also add it to talk1 (the
values table, the final slide, and the graph slide) and change "n ≤
75" to "n ≤ 76" in the papers. Note that this is past what the bounds
paper's r(n) residual table and its fit cover. Shall I go ahead?

Question
========
Yes

Answer
======
Now the edits across all files.

n=76 is now in the data file, both talks and all three papers. Everything compiles with no errors or undefined references, and the edits add no new overfull boxes. The rebuilt PDFs, including both sets of speaker notes, are in `doc/Papers` and `doc/Talks`.

- **Data:** `data/b071983.txt` now ends with `76 28772434214332904622`.

- **Talk 1:**
  - "n ≤ 76" throughout.
  - Both value tables gain a highlighted n=76 row. In the main New Values table I dropped the n=57 row to keep it on the slide.
  - The final slide now gives H(76).
  - The Checks block says both n=75 and n=76 were confirmed by two orderings.
  - The cascade box now reads: "Engineering plus pruning: n=76 in 17 min on 64 cores; n=75 on an 18 GB laptop."
  - The speaker notes are updated too.

- **Talk 2:**
  - The results slide gains an n=76 row (1036 s), with a footnote: "edge-count ordering; V₇ (1545 s) agrees".
  - The confirmation box now covers n=75 and 76, and the other "n ≤ 75" mentions say 76.
  - To fit the slide I removed a bullet I had added and shortened the n=75 scale bullet.

- **Hampath paper:**
  - "n ≤ 76" throughout, plus a table row for n=76.
  - A new paragraph, "The value for n=76", gives both orderings' peak states, contributions and times. It also notes that the server was shared, so the times are upper bounds, though their ratio still reflects the work.
  - I fixed a small existing inconsistency: the text said the runs for 62 ≤ n ≤ 75 were made without pruning, but the n=75 row says it was pruned. It now says 62 ≤ n ≤ 74.
  - I corrected n=75's scaling residual from +1.99 to +2.00, to match the companion paper.

- **Bounds paper (short and long):**
  - "n ≤ 76" throughout.
  - The r(n) table gains n=76 with r(76) = −0.25.
  - I recomputed the caption statistics for 40 ≤ n ≤ 76: the mean is −0.67 and the standard deviation 0.70. The least-squares slope drops from about −0.9 to about −0.7, so the "extra −log n" reading is a little weaker.
  - A sentence after the n=75 remark gives H(76), the ratio H(76)/H(75) ≈ 3.12, and r(76).
  - In the long version, `app_data.tex` was regenerated by `long_data.py`. I made the script take the largest n from the b-file instead of hard-coding 75.
  - The scaling residual at n=76 is +2.00, a change of 0.01 from n=75. `sec_deterministic.tex` now says so, and notes that its 31 ≤ n ≤ 75 statistics are unchanged to two decimals when 76 is included.

I left the predictor figure (31 ≤ n ≤ 75) alone, along with other
statements that describe specific earlier computations, such as the
n=75 ordering times; they are still correct as written. You'll need to
commit and push these changes.

Question
========
I tried running n=77 on the linux server, but it aborted because it
said that it needed 17 frontier slots. Is it possible that the
pathwidth could jump by 2?

Answer
======
No, it can't jump by 2. Adding one vertex raises the pathwidth by at most 1: put the new vertex 77 into every bag of an optimal path decomposition of G₇₆, which gives a decomposition of G₇₇ with width at most pw(G₇₆)+1. G₇₆ is an induced subgraph of G₇₇, so pathwidth can't drop either. So

  15 = pw(G₇₆) ≤ pw(G₇₇) ≤ 16.

The 17 slots mean the width went from 15 to 16, a jump of only 1. A frontier of width w needs w+1 slots during a step, because the vertex being introduced sits alongside the w frontier vertices. That's the same off-by-one as at n=75, where width 15 needed 16 slots and overran the old 15-slot key. The run log should confirm it: the `kpw:` line near the top should say `pw=16`. I tried to compute pw(G₇₇) here, but the VM's pure-Python path took 160 s even for n=76 and the n=77 job died without output, so I don't have an independent confirmation.

So n=77 is the first width-16 case, and two things get harder:

- **The key no longer fits.** `key16` packs 16 slots of 4 bits into a 64-bit word, and 17 slots need 68 bits. You'd need a wider key, either 128 bits or a packed 80- or 96-bit layout. That makes every table entry bigger and changes hashing, sorting, radix passes and the spill format throughout `ham_dp_c.c`. Since the previous change of key layout produced the wrong value of H(75), I'd write a design note first. The new key should also be tested against Held–Karp on random graphs whose orderings need exactly 17 slots, as was done for 16.
- **More states.** At width 15, n=76 peaked at 1.27 G states with the edges ordering. One more unit of width has typically cost about 5× in states, so expect something like 5–8 G peak states. Entries will also be bigger with the wider key. It should fit in 768 GB, but it won't fit on the laptop.

Shall I write the design note for a 17-slot (or general-width) key?

Question
========
Yes. And n=76 on the M3Pro/18GB finished. It's in
`data/m3pro/new_76_prune_edges.txt`

Answer
======
The laptop's n=76 run gives the same H(76) = 28,772,434,214,332,904,622. It used the same edges ordering as the server run, with identical work (peak 1.27 G states, 45.4 G edges), so it's a third run rather than a further independent check. It took 7815 s, about 2 h 10 min on 6 threads. It peaked at 12 GB of RAM and spilled 65 GB to SSD.

I've written the design note as `doc/key17_design.md`. Nothing is implemented yet. In short:

- **What needs to change.** pw(G₇₇) = 16 means 17 slots of 4 bits, which is 68 bits and no longer fits the 64-bit key.
- **Proposal: a wide key inside a step, a packed 64-bit key in storage.**
  - The slot operations use a 128-bit working key with the same 4-bit layout.
  - Everything stored keeps a 64-bit key: tables, runs, spill files, snapshots, hashing, radix sort and merges. Entries stay 16 bytes.
  - The stored key is a reversible code of the working key: slots 0–14 in five triples of 11 bits each, plus two 4-bit slots, 63 bits in all. Packing and unpacking are a few table lookups each.
  - Keys are converted only where an input state is read and where an output is emitted. The storage code, where the earlier key bugs were, doesn't change at all.
- **Why the code fits.** A slot needs only 12 symbols, because a state that can still be completed has at most 9 segment labels. It has at most 2 dangling ends (ends of the Hamiltonian path), so the label count L satisfies 2L − 2 ≤ 17.
- **Something I found while checking that argument.** The current code doesn't enforce "at most 2 dangling ends". `apply_elim_seq` keeps such dead states, and only the completability prune (test D, when it is active) removes them. That's still correct, since they never complete. But in the new variant I propose discarding a state at elimination when a third dangling end appears. That way the label bound holds by construction, whatever the prune mode.
- **A separate variant, chosen automatically.** `key17` sits beside `key16`, and is used only when an ordering needs 17 slots. All values for n ≤ 76 stay on `key16`. It covers the server's sort–merge path only.
- **Tests before any n=77 run:**
  - exhaustive pack/unpack checks;
  - Held–Karp on random graphs whose orderings need exactly 17 slots (the test that caught the 16-slot bug);
  - G₃₆–G₄₀ with deliberately wide orderings, against the known counts;
  - agreement with `key16` on n = 50–70, which also gives a timing comparison;
  - an instrumented check that labels never exceed 9.
- **Expected cost at n=77.** The state bound grows about 5.3× per unit of width. A rough guess is 5–8 G peak states (100–130 GB per table) and 200–350 G edges. That's about 1.5–2.5 h on the shared 64-core server, plus a CRT replay, since H(77) is about 10²⁰ > 2⁶⁴.
- **Beyond 17 slots.** Width 17 (18 slots) won't fit this simple code. It will need 128-bit storage keys or a cleverer encoding. The 128-bit working key built here is needed in either case.

Two decisions are yours: whether the dangling-end discard should be
unconditional (and whether `key16` should get it too, for
consistency), and whether you're happy with automatic variant
selection plus a `--dp-variant` override. If so, I'll implement it.

Question
========
It sounds like the dangling end should be unconditional. What would be
the downside? On the other hand it would be good to keep the existing
code with an option.

Answer
======
Agreed: the check is on by default, and `--no-dangling-check` turns it off. That's now §2a of `doc/key17_design.md`. It applies in both `key16` and `key17`. The flag can also go in your config file, and it reaches the C code through a setter (`sm_set_dangling_check`), the same way the prune mode does, not through an environment variable. The log header will print which setting was used.

The check runs at the only place a dangling end can be created: when a labelled vertex leaves the frontier and its partner is still there. If the result then has more than 2 single-occurrence labels, the state is discarded. It costs one scan of at most 17 slots, on that branch only.

The downsides are modest:

- **A bug in it would silently drop live states.** That's the real risk, since the result would be a wrong count with nothing flagged. The tests guard against it:
  - counts for n = 40–60 with the check on and off must agree;
  - Held–Karp on random graphs with the check on.
- **Per-step state counts change, but only when pruning is off** (or at steps where the prune isn't active). With pruning on, which is the default, test (D) already drops these states a little later. So the stored tables should be identical at every step where the prune is active, and the test checks that too. With pruning off, the tables get smaller and won't match old logs; the header line is there so comparisons say which setting was used.
- **The prune report (mode 1) will show fewer (D) drops,** because some are now caught earlier.

It can't change a count, since it only discards states that can never be completed.

The note covers the whole `key17` plan. Shall I start implementing?

Question
========
Yes

Answer
======
Now the core edits to the C source.

Now the Python plumbing.

`key17` and the dangling-end check are both implemented and tested. Your n=77 command should now run unchanged: the sort–merge DP sees that the ordering needs 17 slots during a step and switches to `key17` automatically. Everything passes in the VM: the full existing test suite plus the new `tests/test_key17.py`. It's written up as §9 of `doc/key17_design.md`.

**What changed**
- **`key17` is the same source compiled with `-DHAM_KEY17`, not a copied file.** That departs from the design note, to avoid two 4,700-line copies drifting apart.
  - The working key is 128 bits with 17 slots. Stored keys stay 64 bits, packed into 63 bits, so tables, runs, spill files, merges, hashing and CRT snapshots are untouched.
  - Labels are capped at 9 in this build, so every `key17` run checks the label bound as it goes and aborts if it's ever exceeded.
  - The EH/PEH paths aren't available in this build; they refuse with a message.
- **Choosing a variant.** It's automatic for the sort–merge DP: `key16` up to 16 slots, `key17` at 17. `--dp-variant` pins one; a pinned `key16` still refuses 17 slots.
- **The dangling check** is on by default in both variants; `--no-dangling-check` turns it off. With `--verbose` or `--instrument`, the `# sort-merge:` line shows the variant and the dangling setting.

**Tests**
- Packing and unpacking: exhaustive over the lookup tables, plus 200,000 random 17-slot keys checked for exact round trips and no collisions.
- Held–Karp on 3 random graphs whose ordering needs exactly 17 slots, with pruning on and off, and the dangling check on and off.
- G₃₆ with orderings that need 17 slots gives the right counts, paths and cycles.
- `key17` and `key16` agree on G₄₀ and G₄₄: counts, cycles and every per-step state count.
- The CRT replay under `key17`, with emulated small words.
- Dangling check on vs off on G₄₀ and G₄₆:
  - the counts agree;
  - with pruning on, the per-step tables are identical;
  - with pruning off, the tables are never larger and are smaller in total.
- Two existing tests are calibrated on unpruned tables (`test_sm_crt`, `test_sm_merge`). The CRT test failed once the check changed those tables, so both now pass `dangling_check=False`.

**Still to check on the server**
- **The cost of `key17`.** On G₄₆ in the VM, `key17` took 5.0–6.2 s against 4.7 s for `key16`, but that's too small and noisy to mean much. To measure it properly, rerun n=70 or 71 with `--dp-variant key17` and compare with your `key16` time. The same run tests the label bound at real sizes.
- **Confirmation at n=77.** Plan on two runs with different optimal orderings (edges and V₇), as for n=75 and 76.

You committed while I was working, so all of this is in HEAD except my last test edits (`tests/test_key17.py`, `test_sm_crt.py`, `test_sm_merge.py`). Also, `doc/Papers/app_expansion.tex` and `pathwidth_linear.tex` are still untracked. `square_sum_bounds.tex` inputs `app_expansion.tex`, so a fresh checkout won't compile until you add it.


Question
========
n=77 is now running on the M3Pro. Getting back to the rate of increase
of the pathwidth, how hard would it be to get non-trivial upper
bounds - ideally something close to the proved lower bounds.

Answer
======
A non-trivial upper bound turns out to be easy, and I proved one this session: **pw(G_n) ≤ n/3 + 32**. An upper bound close to the proved lower bound of 0.026n is not possible, though. The evidence says the true constant is about 0.32, so the real gap is on the lower-bound side.

**The upper bound**

Let H_q be the graph on Z/q with r ~ s whenever r + s is a square mod q. Then G_n sits inside the blow-up of H_q: replace each residue class by its ⌈n/q⌉ members, since an edge x + y = k² forces x + y ≡ k² (mod q).

Take any ordering of H_q and list the residue classes of G_n in that order, the vertices within each class in any order. At any moment the placed set is some complete classes plus part of the current one. A complete class all of whose H_q-neighbours are complete has no unplaced neighbours. So at most vs(H_q) complete classes are still open, plus the partial class. That gives

  **pw(G_n) ≤ ⌈n/q⌉ · (pw(H_q) + 1)** for every q.

- **q = 4, by hand.** Squares mod 4 are {0,1}, so H₄ is the path 0 – 1 – 3 – 2 with loops at 0 and 2. Its pathwidth is 1, which gives pw(G_n) ≤ 2⌈n/4⌉ ≈ n/2.
- **Exact pw(H_q) for larger q** (computed with the Kobayashi solver):

| q | 4 | 8 | 16 | 32 | 36 | 48 | 64 | 80 | **96** | 128 |
|---|---|---|---|---|---|---|---|---|---|---|
| pw(H_q) | 1 | 3 | 5 | 11 | 12 | 16 | 21 | 27 | **31** | 43 |
| (pw+1)/q | .500 | .500 | .375 | .375 | .361 | .354 | .344 | .350 | **.333** | .344 |

  At q = 96 this gives pw(G_n) ≤ 32⌈n/96⌉. The proof needs only an ordering of H₉₆ with vertex separation 31, which is a checkable certificate. I checked it with a separate script. One trap: `kpw2` prints the reverse of a vertex-separation ordering, which is why my first test appeared to violate the bound.

**What the true constant probably is**

- **The bound is nearly tight for these orderings.** Built directly on G_n, the q = 96 ordering has width 0.324n at n = 500 and 0.331n at n = 20,000.
- **The order inside each class doesn't matter.** Increasing or decreasing order within classes changes the width by under 0.1%. That fits the limit object: the continuous part κ(x,y) = 1/(2√(x+y)) is positive everywhere, so every vertex's neighbours are spread over the whole range [1, n] in value. Only the residue structure can be exploited.
- **A greedy ordering does slightly worse,** about 0.33–0.35n for n ≤ 400.
- **The exact values for n ≤ 76 sit lower,** pw/n ≈ 0.17–0.20, but they are creeping up. At these sizes degrees are only 3–9, so it's plausible they're still approaching the asymptotic value from below.

So my conjecture is lim pw(G_n)/n = ρ_∞, a "fractional vertex separation" of the profinite sum graph, with ρ_∞ ≈ 0.32. It is decreasing along q | q′, so the limit over q exists. The proved range is 0.026 ≤ pw/n ≤ 1/3 + o(1).

**Closing the gap from below is hard**

The lower bound loses in two places: the cut bound (0.104 against the true 0.276 for the mod-4 halves), and dividing by the maximum degree. A sharp lower bound has to argue about vertices directly: a placed vertex x is "closed" only when all ≈√n of its neighbours k² − x are placed.

- **What the circle method gives.** The same method can be pushed to show that edge counts between arbitrary sets are governed by the major arcs, i.e. by residues mod small q, plus a minor-arc error. That suggests a route: for sets A, B that are dense inside two adjacent residue classes, show A has neighbours in all but a small part of B. Then any ordering would behave like a fractional ordering of some H_q.
- **The obstruction.** The structure lives at every modulus scale at once. Fixing a level L leaves moduli between L and n^δ. Their contribution is at most about L^{−1/2} relative to the full edge count, but the residue classes at level L have size n/lcm(1..L), which is exponentially small in L, so that error swamps the main term. I don't see a quick way around it.
- **More modest targets.** Improving the 0.026 constant itself, for example with a vertex-isoperimetric version of the mod-4 argument, looks feasible.

I can add the upper bound to the bounds paper: the q = 4 proof in the
text, a table like the one above, the q = 96 certificate in the data
appendix, and the conjecture with this evidence. The scratch scripts
are in the VM, under `~/pwub`.

Question
========
Add the upper bound to the paper. As far as the profinite graph, since
Z-hat is compact (but totally disconnected), can we do analysis on
that to perhaps construct some sort of analytic function? Something
like this is described in
`/Users/victorsmiller/Mathematics/Files/lenstra/Cantor.dvi`

Also `/Users/victorsmiller/Mathematics/Files/lenstra/fibo.pdf`

Answer
======
The upper bound is in the bounds paper, short and long versions, and both compile cleanly; I've updated the PDFs.

**Paper changes**
- **Proposition 4.7** (new, in §4.2): pw(G(n)) ≤ ⌈n/q⌉(pw(H_q)+1) for every q. Here H_q is the graph on Z/q with r ~ s when r + s is a square mod q. In particular:
  - pw ≤ 2⌈n/4⌉, by hand: H₄ is the path 0–1–3–2.
  - pw ≤ 32⌈n/96⌉ ≤ n/3 + 32, computer-verified.

  The text now states the proved range: 0.0259n(1 − o(1)) ≤ pw ≤ n/3 + 32.
- **Table 2**: exact pw(H_q) for q = 4 to 128. Its caption notes that odd moduli do worse, because squares are dense mod an odd prime and sparse mod 2^k.
- **Remark 4.8**, on the right constant:
  - With q = 96 the residue-class orderings have width 0.324n–0.331n on G(n) itself, for n = 500 to 20,000, and the order within each class makes no difference.
  - The conjectured limit is about 0.32.
  - It says what a matching lower bound would need: vertex isoperimetry at every residue scale.
- **Appendix C** (new): the proof of Proposition 4.7, with the H₉₆ ordering printed as the certificate.
- **Checker**: `hamiltonian/bounds/pw_upper.py` verifies the certificate and evaluates the orderings on G(n). The certificate itself is stored in `data/bounds/pw_upper_h96.txt`.
- **Also updated**: the intro's Results list and the pathwidth remark both mention the upper bound.
- **Cleanup**: the appendix still had the standalone note's old remarks. They contained claims I couldn't back up: "no set we tried was smaller", "most of the loss is the degree", "about 20%", and "an O(n) upper bound is trivial". I removed them from the appendix, since the main text covers the same ground correctly. I fixed the same remarks in `pathwidth_linear.tex` as well; it now cites the bounds paper for the n/3 bound, via a new `MillerBounds` bib entry.

**Lenstra's notes and analysis on Ẑ**

`Cantor.dvi` and `fibo.pdf` treat Ẑ in factorial digits. Functions like s ↦ 2^s and s ↦ F_s extend from ℕ by continuity and are *locally analytic*: around each s₀ they have power series with profinite-integer coefficients. That lets Newton/Hensel iteration solve 2^x = x (one solution) and F_s = s (eleven solutions). Here is how I think that relates to our profinite graph.

- **Harmonic analysis on Ẑ gives a genuine analytic function, though not of Lenstra's kind.** Write Ĝ(ξ) = G(a,q)/q for ξ = a/q, the normalized Gauss sum.
  - The profinite adjacency operator f ↦ E_k f(k² − α) sends the character e(ξα) to Ĝ(ξ)e(−ξα).
  - The Gauss sums factor over primes, so its "spectral zeta function" is an Euler product:

    **Z(s) = Σ_{ξ∈ℚ/ℤ} |Ĝ(ξ)|^{2s} = ζ(s−1) / ((1 − 2^{−s}) ζ(s))**, valid for Re s > 2.

    The odd part is Σ_{q odd} φ(q) q^{−s}, because |G(a,q)|² = q for odd q. The 2-adic factor is 1/(1 − 2^{1−s}), because G(a,2) = 0 and |Ĝ| = 2^{(1−k)/2} at 2^k. I checked the formula numerically: summing q ≤ 300 gives 1.5599 at s = 3 against the formula's 1.5639 (the tail accounts for the gap), and 1.18466 against 1.18467 at s = 4.
  - **What it measures.** Z(s) collects the singular-series constants of the closed-walk counts. The pole at s = 2 is the profinite shadow of a known fact: x+y, y+z, z+w, w+x all squares forces a² + c² = b² + d². Sums of two squares have average multiplicity of order log, so I'd expect 4-cycles in G(n) to grow like n² log n rather than n². I haven't checked that count numerically.
  - **Its limits.** It's about spectra, so it reproduces edge-isoperimetry (the 1 − 1/√2 gap is max_{ξ≠0} |Ĝ(ξ)|) but not pathwidth.
- **Where pathwidth lives in the limit.** A placed vertex α is closed once its whole neighbourhood Sq − α is placed. So the limiting problem is isoperimetric: for a set A ⊂ Ẑ of Haar measure t, how small can μ(Sq − A) be? Call that profile Φ(t); a profile like it should determine ρ_∞ ≈ 0.32. That is a Kneser-type sumset problem on a compact group. It is measure-theoretic rather than analytic, and the CRT splits Sq into a product over primes, which may help. I don't see a Lenstra-style analytic function that computes Φ.
- **The hard part is the transfer, not the limit.** In G(n) a vertex closes when its √n specific neighbours k² − x are placed, not the whole of Sq − x. Making finite n inherit the limit's constraint needs the equidistribution of those neighbourhoods at every modulus up to n^δ. That is the obstruction I described last time.

Where Lenstra-style local analyticity might genuinely enter is the
Ẑ-adic interpolation of quantities like the density of σ, the
pushforward of Haar measure under squaring. Locally it looks like ∏_p
(1 + (x/p)), which is singular as a measure. I'd treat that as
speculative.

Question
========
n=77 finished on the linux machine:
`data/linux_data/new_77_sm_new_pruned-xedge.txt`

Answer
======
The first n=77 run finished: **H(77) = 98,510,838,812,245,048,911**. It needs a confirming run before it goes into the b-file.

- **The new code worked as intended.** The ordering search found pw = 16. The DP then switched itself to `key17` ("in-step width 17: using variant key17"), with pruning and the dangling check on. Labels never exceeded 9, which `key17` enforces by aborting, so the bound from §2 of the design note held at full size.
- **The count needed one CRT step.** H(77) is about 9.9·10¹⁹, above 2⁶⁴. Counts first wrapped at step 75, so the run replayed steps 75–76 modulo the prime 2⁶¹ − 1. The two residues determine the count uniquely because the Bregman bound, 2^120.6, is below the combined modulus 2^125.
- **It fits the predictions.**
  - H(77)/H(76) ≈ 3.42; recent ratios have run 2.0–4.2.
  - Against the constant-C formula the residual is −0.07; it was −0.25 at n=76.
  - Against the scaling predictor it is +2.05; it was +2.00 at n=76.
- **It was cheaper than I estimated.**

| | n=76 (width 15) | n=77 (width 16) |
|---|---|---|
| peak states | 1.27 G | 3.64 G |
| total states | 16.4 G | 39.0 G |
| edges | 45.4 G | 110.9 G |
| DP time (64 threads) | 1036 s | 2784 s (46 min) |
| ns per edge per thread | ≈1460 | ≈1610 |

  I had guessed 5–8 G peak states and 1.5–2.5 h; it peaked at 3.64 G and took 46 minutes. One more unit of width cost 2.9× in peak states and 2.4× in edges, well under the ≈5.3× growth of the state bound.
- **`key17` costs roughly 10% more per edge.** The cost per edge is about 10% above the `key16` runs at n=75–76. The server load differed between the runs, so treat that as approximate.

To confirm the count, run n=77 again with `--kpw-cost v7`. It has to
be on the Linux machine: a 3.6 G-state peak is about 58 GB per
table. Once the two counts agree, I'll add H(77) everywhere I added
H(76): the b-file, both talks, the papers and the r(n) table.

Question
========
There's a problem with `--kpw-cost v7` :
`data/linux_data/new_77_sm_new_pruned-v7.txt`

Answer
======
The v7 failure at n=77 was a bug in the V7 cost used to cross-check the ordering, not in the ordering search itself. It's fixed and tested.

**Cause.** `kpw_order(cost="v7")` checks the ordering solver's V7 value against `_dp_cost` in `ham_ordering.py`, and the two disagreed. V7 uses Bell numbers of the frontier width and of its component sizes. `_dp_cost` had a table that stopped at Bell(15) and silently used Bell(15) for anything larger, while kobayashi-pw's V7 has exact values up to Bell(20). At n=77 the frontier reaches width 16, so `_dp_cost` was wrong and the check fired, as it should.

**Effect on earlier results: none.** Every ordering for n ≤ 76 has frontier width ≤ 15, below the point where the table stopped. The edges cost that produced the first H(77) run doesn't use Bell numbers at all.

**Fix**
- **hamiltonian (this is what the v7 run needs).** `_dp_cost` now uses exact Bell numbers computed on demand (`bell_number()` in `ham_ordering.py`). A new test in `tests/test_kpw.py` checks that they match kobayashi-pw's table. It also runs `kpw_order(cost="v7")` on a random graph with n = 40 and pathwidth 20. Before the fix this reproduced your error (V7 mismatch, 5.7·10¹⁴ vs 2.2·10²⁰); now it passes, and so does all of `test_kpw.py`.
- **kobayashi-pw (a latent problem, not this one).** Its tables stopped at Bell(20): the `BELL` list in `orders.py`, which the DSL also uses, and `kopt.c`. They now go to Bell(64), in Python as exact integers and in C as logarithms computed at startup.
  - The kopt, orders, edges-cost and most DSL tests pass in the VM.
  - I skipped two slow pure-Python DSL cases (eager-25/30), and `test_native.py`, which needs Python 3.11's `tomllib` (the VM has 3.10).

You'll need to commit and push both repos. For the v7 run itself,
pulling hamiltonian on the server is enough: n=77 has frontier width
16, within kobayashi-pw's current tables. Then rerun with `--kpw-cost
v7`.

Question
========
The v7 run for n=77 failed:
`data/linux_data/new_77_sm_new_pruned-v7-failed.txt` I did a df /tmp
but it was only 88% full.

Answer
======
The v7 run died because /tmp ran out of space while spilling. Your `df` afterwards couldn't show it: each spill file is unlinked as soon as it is created, so its space is freed the moment the process dies.

**What happened**
- Up to step 60 everything fit in RAM: 5.09 G states, 256 runs, 125 GB of runs in memory, nothing spilled.
- Step 61 is a wide step. Its runs went past the in-memory limit of about 600 GB, so workers started writing runs to /tmp.
- Three workers then failed to write, and the run aborted. One worker's spill file had already reached 39 GB. With 64 workers, step 61 needed somewhere in the high hundreds of GB to a few TB of spill.
- So "88% full" means 12% free once the files were gone. That clearly wasn't enough.

**The v7 ordering is also the most expensive of the three.** I recomputed the optimal orderings for G₇₇ and evaluated each one's state-graph edge bound:

| ordering | edge bound | relative | positions differing from the edges ordering |
|---|---|---|---|
| edges (the first run) | 5.5·10¹¹ | 1 | — |
| **v2** | 1.0·10¹² | 1.9× | 77 of 77 |
| v7 | 1.6·10¹² | 2.9× | 76 of 77 |

The first run did 111 G edges and peaked at 3.6 G states. On these bounds the v7 ordering needs roughly 3× that, which matches it already holding 5.1 G states by step 60. The v2 ordering differs from the edges ordering in every position, so it's just as independent a check. On the bound it's 1.9× the work rather than 2.9×.

**Suggestion:** confirm H(77) with `--kpw-cost v2`, and add `--spill-dir` pointing at the largest local disk on the server, since even v2 may spill at its peak. `df -h` on candidate filesystems before starting would tell us how much headroom there is. If you'd rather keep v7, it needs a spill directory with a few TB free.

**A diagnostic gap.** The FATAL message doesn't say why the write
failed: no `strerror(errno)`, and no distinction between disk-full and
other errors. It also doesn't check free space in the spill directory
before a step. Both are small changes. Shall I write a short design
note for them?

Question
========
Write a short design note for them.

Answer
======
I've written the design note as `doc/spill_space_design.md`; nothing is implemented yet. It proposes:

1. **Say why a spill write failed.** The FATAL message would give:
   - the system's error text (e.g. "No space left on device"), or "no progress (disk full?)" when the write simply stops without an error;
   - the step, and how much has been spilled by this worker and by all workers together;
   - the free space in the spill directory at that moment;
   - a reminder that spill files are unlinked as they're created, so `df` afterwards shows the space as free, and a pointer to `--spill-dir`.

   One thread prints the full message and the others abort quietly, instead of three truncated lines. The same applies when the spill file can't be created at all.

2. **Check free space before each step's sweep.** The code already predicts each step's output, and knows how much the runs may keep in RAM. From those, the predicted spill is roughly (predicted output, reduced by the previous step's deduplication ratio, × 16 bytes) minus the RAM allowed for runs. It's compared with the free space in the spill directory:
   - predicted ≤ 0.8 × free: proceed;
   - up to 1.5 × free: proceed with a warning, since the estimate can run high;
   - above 1.5 × free: stop before the sweep.

   For your v7 run, that would have stopped at the start of step 61 instead of during its sweep. `--spill-check {stop,warn,off}` controls this, as a CLI flag and config key (no environment variable). The per-step `[inst] runs:` line also gains the predicted spill and the free space, and the run header prints the spill directory and its free space once.

3. **Tests:**
   - a test-only setting that makes spill writes fail with "disk full" after a set number of bytes, run in a subprocess, to check the message;
   - a test-only fake free-space value, to check the stop/warn decision;
   - `test_sm_merge.py`, which already forces spills, should pass unchanged.

What the check can't catch is other jobs filling the disk during a
step. The CRT snapshot, which writes to the same directory, is added
to the prediction at the steps where one is taken. I left out choosing
the spill directory automatically, since it could put hundreds of GB
on a disk you didn't intend.

Question
========
In trying to track down the timing differences between the M3 and the
M3Pro, the memory transfer speed is certainly important. Is it
possible to write a program (perhaps a modification to cacheprobe)
that will determine the speed of transfer between the various cache
levels?

Answer
======
Yes, cacheprobe can be extended to do this. It measures cache sizes and latencies but not bandwidth: how many bytes per second each level delivers, to one core and to several at once. I've written the design note as `doc/bandwidth_probe_design.md`; nothing is implemented yet.

- **What it measures.** For each access pattern, thread count T and per-thread working-set size W (4 KiB up to DRAM sizes), it reports total GB/s.
  - Each thread has its own buffer. That separates per-core limits (L1) from limits shared between cores (the cluster L2 on Apple, the SLC or L3, DRAM).
  - On the Macs, T steps through powers of 2 and hits the P-core count exactly, so you can see what happens when threads spill onto E-cores. On Linux, threads are pinned to distinct physical cores first.
  - From the curves it extracts one bandwidth per cache level, at 1 thread, at all P-cores (or all physical cores) and at the best thread count.
- **Access patterns:**
  - generic ones as in STREAM (read, write, copy, read-modify-write), plus `memcpy` measured separately;
  - two that mimic the DP: the radix scatter of 16-byte entries into 256 buckets, and a merge reading K streams in turn (K = 16 to 1024).
- **Pitfalls the design handles:**
  - Stores usually read the line before writing it. Write and copy rates at DRAM sizes therefore understate the real bus traffic, by up to 2× for writes. The output says so, and non-allocating store variants are measured alongside for comparison.
  - The compiler could vectorise differently on each machine or replace the loops with library calls. The loops use portable vector types and are compiled with `-fno-builtin`.
  - Buffers are warmed up first, so page faults and macOS memory compression aren't measured.
  - Each point is measured 5 times, and both best and median are reported.
- **Integration.** It's a new `cacheprobe --bandwidth` mode, so existing runs and `tune_params.py` are unchanged. The results go in a separate YAML per host, not into `machine.yaml`. A plotting script overlays two machines.
- **What it should settle for the M3 vs the M3 Pro:**
  - the thread count at which DRAM bandwidth saturates, which would explain your 39 s at both 4 and 8 threads;
  - whether a shared cache level, rather than DRAM, is the bottleneck;
  - what the E-cores cost;
  - whether the radix scatter is limited by bandwidth or by the number of streams the hardware can track.

  With the per-level bandwidths, each DP phase's bytes moved can be turned into a minimum time for that phase on each machine.

Rough cost: a few hundred lines of C added to cacheprobe, plus the
plotting script. A full probe should take a minute or two per
machine. Shall I implement it?

Question
========
Yes, implement it. Also write a short design note which will help me to understand the method.

Answer
======
Now the bandwidth code itself.

The bandwidth probe is implemented as a new `--bandwidth` mode of cacheprobe. You run it with `tune_params.py --bandwidth`, which writes `bandwidth_<host>.yaml`. I've only smoke-tested it on Linux VMs (GCC, ARM and x86). It hasn't been compiled with Apple's clang or run on either Mac, so the first M3 run may need a small fix.

**What it does**
- **Measurements.** For each access pattern, thread count T and working-set size W per thread (4 KiB up to hundreds of MB), T threads loop over private buffers. It records the total GB/s, best and median of 5 runs.
- **Access patterns:**
  - read, write, write with non-temporal stores (clang only), copy, `memcpy`, and in-place read-modify-write;
  - two that mimic the DP: the 256-bucket radix scatter of 16-byte entries, and a 256-stream round-robin read like the merge.
- **Output.** Full curves, plus one plateau per cache level for each thread count, with the core counts (P/E on Apple) and the cache sizes it used.
- **Plotting.** `python -m hamiltonian.claude.bandwidth_plot bandwidth_m3.yaml bandwidth_m3pro.yaml -o bw.pdf` draws one page per access pattern. The two machines get different line styles, and it prints the plateaus side by side.
- **Run it on an idle machine.** Other load shows up directly in the numbers.

**Usage**
```
python hamiltonian/claude/tune_params.py --bandwidth            # full: minutes
python hamiltonian/claude/tune_params.py --bandwidth --quick    # ~30 s
```

**Changes to the existing code:** two flags (`--bandwidth` in cacheprobe and in `tune_params.py`), and `-lm` on the geometry probe's compile line, which it now needs. Normal cacheprobe and `tune_params.py` runs are otherwise unchanged.

**Something I found while testing:** a portable 32-byte vector type compiles badly with GCC on ARM. The compiler routes it through memory, and the read loop ran 3× slower; it would have measured the compiler, not the memory. The kernels now use the native width, 16 bytes on ARM or 32 bytes with AVX2. With that fixed, the smoke tests gave plausible shapes. The VM numbers are not meaningful hardware results.

**Docs:**
- `doc/bandwidth_probe_method.md` (new) explains the method and how to read the output.
- `doc/bandwidth_probe_design.md` is now marked implemented, with the changes from the proposal listed.

Two caveats from the method note:
- Write and copy rates count the bytes the loop asks for. Stores usually read a line before writing it, so real DRAM traffic can be up to twice that.
- macOS doesn't report the SLC size, so on the Macs the curves are
  more reliable than the plateau assignments between L2 and DRAM.

Question
========
In `doc/talk/square_sum_talk.tex` the pdf wasn't up to date. I tried
to run latex, but first it wanted to input `../figs/gluing.tex` I
changed it to `./figs/gluing.tex`because the `figs` directory is a
subdirectory, but then there's no file `gluing.tex`. Can you restore
that file to the `figs` directory.

Answer
======
I've restored `gluing.tex` to `doc/talk/figs`, copied from `doc/Papers/figs/gluing.tex`. That's the paper's copy, which has been in git since the "Relevant files in doc" commit, and git shows no other version of it in either `figs` directory. It's a self-contained TikZ figure with no inputs of its own, so the `./figs/gluing.tex` path you set works as is.

The talk now compiles with no errors or undefined references. I put the rebuilt `square_sum_talk.pdf` in `doc/talk`. There is one small overfull box in the log, which I didn't track down.

The figure now exists in two places, `doc/Papers/figs` and
`doc/talk/figs`. A future edit to one won't reach the other; if you'd
rather have a single source, the talk could input
`../Papers/figs/gluing.tex` instead.
  
Question
========
It probably makes sense to put everything in the Talks directory. I'll
move things there, and consolidate figs.

Answer
======
I've moved things. I also changed talk_notes.md to
square_sum_talk_notes.md. I'd also like similar speaker notes for
talk1 and talk2. Perhaps instead of talk1.tex and talk2.tex they
should be given more informative names such as counting_hamiltonian
for talk1 and engineering_hamiltonian for talk2. In addition it would
be useful to have a Makefile which will build them, and also have a
`make tempclean` option to clean up the intermediary files (except for
the output pdf).

Question
========
I've moved things. I also changed talk_notes.md to
square_sum_talk_notes.md. I'd also like similar speaker notes for
talk1 and talk2. Perhaps instead of talk1.tex and talk2.tex they
should be given more informative names such as counting_hamiltonian
for talk1 and engineering_hamiltonian for talk2. In addition it would
be useful to have a Makefile which will build them, and also have a
`make tempclean` option to clean up the intermediary files (except for
the output pdf).

Answer
======
Now the notes files.

Everything you asked for is done and builds; I checked it with `make` here.

**Renamed** (with plain `mv`)
- `talk1.tex` is now `counting_hamiltonian.tex`, and `talk2.tex` is now `engineering_hamiltonian.tex`.
- I couldn't use `git mv`, because git can't remove its own lock files under my folder permissions. Run `git add doc/Talks` and `git rm --cached doc/Talks/talk1.tex doc/Talks/talk2.tex`, or commit with `git add -A doc/Talks`.
- The old talk1/talk2 PDFs and intermediate files are in `doc/Talks/_to_delete/`, for you to delete.

**`doc/Talks/Makefile`**
- `make` builds every talk's slides plus the speaker-notes PDFs.
- `make slides` and `make notes` do one half. `make counting_hamiltonian.pdf` or `make counting_hamiltonian_notes.pdf` builds a single file.
- `make tempclean` removes the intermediate files (.aux, .log, .nav, .out, .snm, .toc, .vrb, .bbl, .blg, .fls, .fdb_latexmk, .synctex.gz) and keeps the PDFs. `make clean` also removes the PDFs.
- Each file gets two pdflatex runs. On an error, make prints the end of the log and stops.
- A talk is rebuilt when its `.tex` or anything in `figs/` changes.
- `make tempclean` is the one target I couldn't test, since I can't delete files here.

**Speaker notes**
- `counting_hamiltonian_notes.md` and `engineering_hamiltonian_notes.md` follow the format of `square_sum_talk_notes.md`. Each has a table per part (slides, minutes, the point to land) and a few audience notes.
- They come from the `\note{}` blocks already in the slides, so they match the notes PDFs.
- I checked every slide range against the compiled PDFs (24 and 32 slides); they're correct. The time budgets add up to 48 minutes for each talk.

**Paths fixed after your move**
- `hamiltonian/bounds/talk_figures.py` was still writing to `doc/talk/figs`. It now writes to `doc/Talks/figs`.
- `square_sum_bounds.tex` had `\input{../figs/gluing.tex}`. It's now `./figs/gluing.tex`, consistent with the long version and with `doc/Papers/figs`.
- `square_sum_talk_notes.md` now mentions `make`.

`doc/talk` is now an empty directory, which you can delete.

Question
========
`make tempclean` works properly.  It would make sense to have a
similar Makefile in the Papers directory. And, does it make sense to
only have one directory for all the latex files, whether they be talks
or the papers. That way there would only be one figs directory. If
that sounds reasonable can you consolidate them into the Papers
directory?

Answer
======
Now move the talks in and write the combined Makefile.

All the papers and talks now live in `doc/Papers`, with one `figs` directory and one Makefile. I built every document with it to check.

**What moved**
- **Talks:** the three talk sources, their notes files (`*_notes.md`) and their PDFs are now in `doc/Papers`.
- **Figures:** the talk figures (`adjacency.pdf`, `blocks_mod4.pdf`, `counts.pdf`, `kernel.pdf`) joined `doc/Papers/figs`, next to `gluing.tex` and `predictor.pdf`. The two copies of `gluing.tex` were identical.
- **Old copies:** the old Talks Makefile and the duplicate `gluing.tex` are in `doc/Papers/_to_delete/old_Talks/`.
- **Left over:** `doc/Talks` only has an empty `figs/` (plus a `.DS_Store`), so it can go.
- **Script:** `hamiltonian/bounds/talk_figures.py` now writes the talk figures to `doc/Papers/figs`.

**`doc/Papers/Makefile`**
- **Targets:**
  - `make` builds everything: 4 papers, 3 talks and 2 speaker-notes PDFs.
  - `make papers`, `make talks` and `make notes` build one group; `make NAME.pdf` builds a single document.
  - `make tempclean` and `make clean` work as before.
- **Papers** get pdflatex, then bibtex on `square_sum.bib`, then pdflatex twice. bibtex reports warnings, such as the two "missing pages" entries in the bib file, through its exit status, so the Makefile treats warnings as success and stops only on real errors.
- **Rebuilds:** the bounds papers also rebuild when a file they `\input` changes, such as the appendices and `sec_deterministic.tex`.
- **Packages:** the Makefile comment notes that the long bounds paper needs `algorithm.sty`, and the hampath paper the CJK package.

**Tested**
- **Built with the Makefile:** `square_sum_bounds` and `pathwidth_linear`, all three talks and both notes PDFs.
- **Built on a separate copy** (this VM lacks the two packages above): `hampath_paper_full` and `square_sum_bounds_long`.
- `tempclean` left only sources and PDFs.
- No errors anywhere.

Your `doc/Papers` still has intermediate files from earlier runs, so
run `make tempclean` once there.

Question
========
Here's the n=77 run on linux with v2:
`data/linux_data/new_77_sm_new_pruned-v2.txt`

Answer
======
H(77) = 98,510,838,812,245,048,911 is confirmed: the v2 run gives the same count as the edges run. The two orderings differ in all 77 positions, so this is an independent check. I've added n=77 everywhere n=76 went.

**The two runs**

| n=77 | edges ordering | v2 ordering |
|---|---|---|
| peak states | 3.64 G | 6.25 G |
| total states | 39.0 G | 66.4 G |
| edges | 111 G | 179 G |
| DP time (64 threads) | 2784 s | 5093 s |
| spilled | 0 | 0 |

- **The v2 run needed 1.6× the edges**, a little better than the 1.9× its edge bound predicted.
- **Both runs needed the CRT.** Counts first wrapped at step 75 and were recovered by one replay modulo 2⁶¹ − 1. That suffices because the Bregman bound, 2^120.6, is below the combined modulus 2¹²⁵.

**Updated**
- **`data/b071983.txt`**: now has n=77.
- **Talks** (`counting_hamiltonian`, `engineering_hamiltonian`): n ≤ 77 throughout, and an n=77 row in each table.
  - The counting talk notes that pathwidth rises to 16 at n=77. Its final slide now gives H(77), and the cascade box gives "n=77 in 46 min on 64 cores; n=76 on an 18 GB laptop".
  - To keep the tables on their slides, I dropped row 58 in the counting talk and rows 62–63 in the engineering talk.
  - The speaker notes, both the `.md` files and the `\note`s, are updated too.
- **Hampath paper:** a table row and a new paragraph, "The value for n=77".
  - It covers the 17-slot key (a 128-bit working key, packed into 63 bits when stored, and why that's possible), both runs, the V7 run that ran out of spill space, the CRT recovery and the residuals.
- **Bounds paper, short and long:** n ≤ 77 throughout, and a remark sentence giving H(77)/H(76) ≈ 3.42 and r(77) = −0.07. The r(n) table has an n=77 column, and its caption statistics are recomputed for 40 ≤ n ≤ 77:

| | 40 ≤ n ≤ 75 | 40 ≤ n ≤ 76 | 40 ≤ n ≤ 77 |
|---|---|---|---|
| mean of r(n) | −0.69 | −0.67 | −0.66 |
| standard deviation | 0.71 | 0.70 | 0.70 |
| least-squares slope a | −0.9 | −0.7 | −0.55 |

  The slope keeps shrinking as values are added, so the "extra −log n" reading is getting weaker. The caption already says the range is short.
- **Generated appendix** (`app_data.tex`): regenerated with `long_data.py`; the scaling-predictor residual at n=77 is +2.05. The deterministic section and the algorithms appendix also mention n=77.
- **All four papers and both talks build cleanly.**

**A correction to my earlier n=76 text.** The hampath paper said the
n=76 counts "wrapped" and were recovered by CRT. That was wrong. No
per-state count wrapped at n=76; the final total is accumulated in 128
bits, which is how H(76) > 2⁶⁴ came out without a replay. n=77 is the
first case that actually needed the CRT. The paper now says this
correctly.

Question
========
For the timing table, I'll rerun things from 58-75 on the m3pro, and
70-75 on linux with edge ordering. A lot of the timing values in table
are from old runs (probably even using extendible hashing instead of
sort-merge). A few cleanups: (1) right now the `[prune]` lines are
printed even if verbose isn't chosen. (2) I think that sort-merge
should now be the default, since it's uniformly better.

By way of comparison it's good to mention the original 97 minute run
for n=60. I just reran it with sort-merge and edge ordering on the
m3pro, and it was 44 seconds.

Answer
======
Both cleanups are in. I checked them on G₄₀, where every mode gives 39550 paths.

1. **`[prune]` lines.** The per-step `[prune]` lines in the default `drop` mode now print only with `-v` or `--profile`. Until now `--instrument` alone also printed them, which is why they turned up in your logs. `--prune report` still prints its dead-state counts whatever you choose, since that output is the point of that mode. On G₄₀ there are no `[prune]` lines with no flags or with `--instrument`, and 39 with `-v`.
2. **Sort-merge is the default backend.**
   - `--eh` selects the old single-threaded extendible-hashing backend.
   - `--sort-merge` is still accepted, so existing command lines and scripts keep working; it now does nothing extra. Combining it with `--eh` is an error.
   - Only the EH backend checkpoints. `ham_count` used to set an automatic checkpoint path for n ≥ 50, so every sort-merge run would have printed the "checkpoint_path ignored" warning. It now sets one only with `--eh`. An explicit `--checkpoint` with sort-merge still warns.

On the n=60 comparison: everything we've written
(`hampath_paper_full.tex`, the engineering talk, `app_algorithms.tex`)
says the 97-minute EH laptop run was **n = 61**: "n = 61 in 97 minutes
in under 2 GB". Your 44 s rerun is n = 60, so the two numbers aren't
for the same graph. Is the 97 minutes really n = 60, or should we
rerun n = 61 with sort-merge and the edge ordering on the M3 Pro? Once
I know which, I'll add the before/after comparison to the paper and to
the engineering talk's results.

Question
========
I just ran n=61 on the m3pro: `data/m3pro/m3pro_61_edge.txt`

Answer
======
On the M3 Pro, n=61 now takes **95 s**, against 97 minutes for the original extendible-hashing run on the same laptop: about 60× faster. The count matches the b-file (3,711,439,128,718). It used 6 threads, peaked at 5.5·10⁷ states and 5.9 GB resident memory, and the ordering took 1.75 s.

Memory went the other way: under 2 GB before, 5.9 GB now. Fewer states, but the parallel sort–merge keeps per-worker buffers and runs. The paper gives both figures.

I've added the comparison here:
- **Engineering talk:**
  - the outline now says "n=61 on a laptop: 97 min (EH) → 95 s now";
  - the "same algorithm, two machines" bullet now compares the laptop's EH and sort–merge times;
  - the closing slide says "n=61 on a laptop: 97 min, now 95 s".
- **Counting talk:** the slide that said "Now, with pruning: 282 s" now says 95 s, with sort–merge, pruning and the edge-count ordering. The 1177 s → 282 s pruning comparison is still on its own slide.
- **Hampath paper:** after the 699 s Linux figure, a new sentence gives n=61 in 95 s on the laptop, with peak states and memory, and n=60 in 44 s.
- **Bounds paper's algorithms appendix:** after the 97-minute sentence, a new sentence gives the current 95 s.

The 95 s combines everything since the 97-minute run: the sort–merge rewrite, pruning and the better ordering. The text says that, rather than attributing the speedup to any one change.

The talks, the hampath paper and the long bounds paper are rebuilt. The notes PDFs aren't; `make` will rebuild them from the updated sources.

Your log still shows the "checkpoint_path ignored" warning because the
Mac hasn't pulled this morning's change yet.

Question
========
For the algorithms in kobayashi-pw we created a DSL which allowed us
to specify the overall algorithm quite concisely. This allowed a
formal high level specification, along with data structure
annotations. Can we do the same thing for DP algorithms like the ones
in this repo?

Answer
======
Yes. The frontier DPs here fit the same pattern, though the abstraction is different from kpw's. The kobayashi-pw DSL describes searches over vertex *sets*, where a state is the set S of vertices placed so far. Here a state is a labelled boundary: a value for each frontier vertex, plus a pairing of the path ends. So it would be a second DSL with the same three-layer design, not an extension of the first.

**What would carry over unchanged**
- **Layer P, the problem.** P is a mathematical specification. Every value-preserving reduction is tied to a named lemma.
- **Layer D, the data choices.** D holds annotations that can change the running time, never the answer.
- **The engine.** It is written once and proved once, against an abstract interface.

**What P would describe.** The setting is the frontier DP along an ordering, over a semiring. A step introduces v, chooses which of v's back-edges to use, eliminates the vertices that are finished, canonicalises the state, prunes it, and adds its count to the entry with the same key. The Hamiltonian-path instance would read roughly like this:

```python
P = FrontierDP("ham_paths", semiring=Count())          # Count | Mod(p) | MinPlus | Bool | Poly
P.vertex_attr("deg", range(3))                          # path-degree so far, at most 2
P.partition("chain", acyclic=True)                      # which frontier ends are joined
P.edge_rule(lambda u, v: deg[u] < 2 and deg[v] < 2 and not same_chain(u, v))
P.eliminate(require=deg >= 1)                           # deg 1 on leaving: a path end
P.accept(global_ends <= 2, chains == 1, by=lemma.path_shape)
P.prune(forced_ends > 2, by=lemma.dead_D)               # Du's (D), and the dangling-end rule
P.prune(disconnected_rest, by=lemma.dead_C)             # Du's (C)
P.variant("cycles", close_only_at_last_step=True)
P.impl(key=Packed(bits_per_slot=4, slots="pw+1", pack="base12-triples"),
       values=U64(crt="auto"), table=SortMerge(), threads="auto", spill_dir=...)
```

**Many problems differ only in their constraints.** Per-vertex degree bounds plus a connectivity partition is the "frontier-based search" setting of Minato's group: Graphillion, and the TdZdd library, whose "spec" interface is the nearest existing thing to this proposal. Within that setting:
- Hamiltonian cycles: every vertex ends with degree 2, and there is one component.
- Spanning trees and forests: acyclic, connected or not.
- Path covers: degree ≤ 2, acyclic.
- Matchings and perfect matchings: degree ≤ 1, no partition needed.
- k-factors and Steiner trees follow the same way.

What TdZdd and Graphillion don't have, as far as I know, are proof obligations, data-layer refinements, or counting at our scale (sort–merge, spill, CRT). I'd want to check the literature properly before claiming that in writing.

**The proof obligations**, the analogue of O1–O4 for kpw:
- **O1, congruence.** The number of completions depends only on the boundary datum. This is the "completions depend only on β" lemma in the hampath paper. It's one lemma per constraint family, not one per problem.
- **O2, exact transitions.** Each partial solution, extended by one chosen edge set, gives exactly one output state.
- **O3, canonical key.** The key is injective on states, i.e. the canonical relabelling is correct.
- **O4, pruning.** Every pruned state has no completions.
- **O5, encoding capacity** (new). Slots ≥ in-step width, labels ≤ the alphabet, back-edges ≤ the subset limit.

O5 is where the DSL would have paid for itself. All three serious bugs this project has had were capacity violations in hand-written code: back-edges silently capped at 8, the 16th slot overlapping the flag bits, and the 17-slot key. In a DSL these become checked facts derived from P plus the ordering's width, not comments.

**Other things it would give**
- **A test oracle.** An automatic check of every spec against brute force on small random graphs, the Held–Karp tests we wrote by hand for each change.
- **Derived bounds.** State-count bounds like S(w), and the edge-count ordering cost, could be derived from the alphabet automatically instead of worked out per problem. That ties the DSL back to kobayashi-pw's secondary costs, so the spec would choose its own ordering cost.

**What's harder than for kpw**
- **Speed.** The hot loop in `ham_dp_c.c` is hand-tuned: only the edge subsets of size ≤ 2 are enumerated, keys are nibble-packed, and pruning is fused into the sweep. Generated code would have to match it. kobayashi-pw's `dsl_codegen_perf.md` says what parity cost there.
- **Checking O1.** Congruence can't be checked mechanically in general. The realistic approach is the one kpw uses: a library of lemmas for the supported constraint families, plus randomized brute-force checks, not a theorem prover.

**A sensible order**
1. **An interpreter.** An eager Python interpreter of P, with the brute-force oracle, reproducing the Hamiltonian path and cycle counts on small graphs. About as big as kobayashi-pw's milestone 1.
2. **Code generation.** Lowering to the existing sort–merge engine, so P generates the sweep kernel and the key codec while the storage layer stays as it is. Done when it matches the current code on n = 58–61.
3. **Other problems.** Spanning trees, path covers and matchings, to show the generality.

Shall I write the design note, `doc/frontier_dsl_design.md`, in the
style of kobayashi-pw's `dsl_design.md`?

Question
========
Write a design note in the style of kobayashi-pw.

Answer
======
I've written the design note: `doc/frontier_dsl_design.md`. It follows the section structure of kobayashi-pw's `dsl_design.md`, from the abstract model and its proof obligations through to the open decisions. Nothing is implemented yet.

- **§0, why it's one algorithm.** The counting programs are one frontier sweep over an ordering. They differ only in the boundary datum (a value per frontier vertex, a partition, bounded counters) and three local rules: what an edge does, what leaving the frontier requires, and what is accepted at the end. A table instantiates this for Hamiltonian paths and cycles, path covers, spanning trees, perfect matchings and others.
- **§1, the abstract model and its obligations.**
  - O1: the datum is a congruence (completions depend only on it).
  - O2: the transitions are exact.
  - O3: the canonical key is correct.
  - O4: pruning is sound.
  - O5: **capacity**, checked when the run is planned.
  - O6: the acceptance test is correct.

  It also gives the engine in pseudocode, and Theorem E: under O1–O6, the engine returns the exact count. That's the hampath paper's §3 argument, proved once for every problem. The note points out that our three serious bugs (the back-edge cap, the 16th slot, the 17th slot) were all O5 violations, which the DSL would catch before any state is generated.
- **§§2–3, the syntax of both layers.** The problem layer has a lemma library: degree and connectivity congruence, path and cycle shape, small subsets, first-occurrence canonical labels, the dangling-end bound, Du's (D) and (C), and the CRT bound. The data layer (key encoding, value arithmetic, table, sweep, ordering cost) comes with a refinement condition for each annotation.
- **§4, Hamiltonian paths in the DSL.** About 15 lines for the problem and 8 for the data. Three things the current code works out by hand fall out of the spec:
  - the 9-label bound that justified key17;
  - only enumerating edge subsets of size ≤ 2;
  - the dangling-end check, which becomes overflow of a counter bounded by 2.
- **§5, generality.** Each problem comes with an exact test oracle. Spanning trees are the strongest test: the matrix-tree theorem gives exact counts at any size, and they exercise a partition over all frontier vertices.
- **§6, out of scope.** Held–Karp, which is a set-based DP and so belongs to kobayashi-pw's family, and tree-decomposition DPs.
- **§7, what it buys and what it doesn't.** The state-count bound and the edge-count ordering cost can be derived from any spec and handed to kobayashi-pw as its secondary cost. O1 still rests on lemmas plus randomized checks, not a prover, and speed isn't guaranteed.
- **§8, implementation in four milestones:**
  1. an interpreter with test oracles;
  2. C kernels generated per spec, plugged into the existing sort–merge storage layer (which stays hand-written);
  3. parity with `ham_dp_c.c`: identical per-step state counts, and within 10% on time;
  4. spanning trees, path covers and matchings.
- **§9, open decisions.**
  - Where it lives: `hamiltonian/fdp/`, or beside kobayashi-pw.
  - Whether generated kernels replace or sit beside `ham_dp_c.c`.
  - Which semirings to support first; I suggest plain counts and counts mod p.
  - Whether the derived ordering cost should feed kobayashi-pw automatically.

One claim needs checking before it goes into anything public. As far
as I know, the existing frontier-based ZDD frameworks (Graphillion,
TdZdd) lack proof obligations, a data layer and counting at this
scale. The note marks this as unverified.

Question
========
As far as ZDD frameworks, I'm guessing that you're correct. To confirm
this you'd have to look through the papers produced by Minato's group.

Answer
======
Now update the DSL note's prior-work paragraph.

Mostly yes, but one part of my claim was wrong. I checked the frontier-based search paper and the group's grid-counting report.

**Confirmed: no proof obligations.** The frontier-based search paper is a real generalisation and covers much of what my design's §0 table does. The user supplies constraint parameters: D (allowed degree values per vertex), P (vertex pairs that must share a component), S (pairs that must not), C (allowed component counts), Q (allowed cycle status), and T (allowed edge counts). Section 3.2 and Table 1 express s-t paths, spanning trees, Steiner trees, matchings, cycles, and other subgraph types as parameter settings. But it gives no general correctness theorem for user-defined constraints and no formal proof obligations. Its reasoning is informal, drawing on the Simpath analysis in Section 2.2. Within that framework, parallelism is not mentioned. Overflow handling and modular arithmetic are not mentioned.

**Wrong: "counting at scale" is not new.** Iwashita, Nakazawa, Kawahara, Uno and Minato's grid-path program did it in 2013. For the n=25 result, the authors used a "64-bit modular arithmetic version" of their parallel program and combined results with the Chinese Remainder Theorem. They ran 9 times with coprime moduli and then reconstructed the exact answer. It was parallel too: the n=25 runs used 30 cores. It was not a general framework, though: the method is specialized to square grid graphs. The state compression relies on the graph being planar. Pettersson, already cited, also used CRT.

So what is actually new in the DSL proposal is narrower:
- proof obligations with a lemma library, above all the capacity check;
- separating the specification from the data layer, with refinement conditions for sort–merge, spilling, and CRT replay from a snapshot rather than whole runs;
- deriving the ordering cost from the specification and optimising exactly over pathwidth-optimal orderings.

I found no exact ordering optimisation in the frontier-based search papers I read. That is the weakest of these claims, because I didn't read every follow-up.

**What I changed**
- **`doc/frontier_dsl_design.md`**: the prior-work paragraph now records these findings, including the correction.
- **`hampath_paper_full.tex`, the paragraph after Pettersson**: it now says Minato's group developed the same idea as frontier-based search, a framework for degree, connectivity and cycle constraints, with citation `KawaharaFBS17`. It also says the grid-path counts used modular arithmetic and CRT, citing `IwashitaGrid13`.
- **`hampath_paper_full.tex`, Safeguards section**: it still said the driver "raises an error" when a count wraps. It now describes the CRT replay.
- **A bibliography error:**
  - the `graphillion` entry had the author list of a different paper, on distribution-loss minimisation;
  - it now cites Inoue, Iwashita, Kawahara and Minato, *Int. J. Softw. Tools Technol. Transf.* 18(1) (2016) 57–66, which I checked against Springer;
  - I also added a bib entry for the TdZdd report (`IwashitaTdZdd13`).
- **Build**: the hampath paper rebuilds with no undefined references.

Question
========
I've skimmed the design note. It seems good.  The location
`hamiltonian/fdp` sounds reasonable. For now the generated kernels
should stand beside the ones that have been previously
constructed. The semirings should be Count and Mod(p) for now, the
others later.  Ultimately it would be good to emit the ordering costs
to kobayashi-pw automatically. Why don't we have that available as an
option. Also, I like the "pretty printed" versions that you
give. Right now, as far as I understand, they are generated by the
python code. Ultimately I'd like to be able to write them that way,
and have a compiler translate them.

Answer
======
I've recorded your decisions in `doc/frontier_dsl_design.md` and added a new §10 on writing specs as text and compiling them. Nothing is implemented yet.

**§9 Decisions (now settled)**
1. The code lives in `hamiltonian/fdp/`.
2. The generated kernels sit beside the hand-written ones (`key16`, `key17`), as a separate backend you choose explicitly (`ham_count --backend fdp:NAME`). A comparison test runs both on the same orderings.
3. The semirings are Count and Mod(p) for now. Mod(p) is the arithmetic the CRT replays already use, so the generated kernels can reuse the overflow handling. The internal representation keeps the semiring abstract, so MinPlus and Poly can be added later without touching the front end.
4. The ordering cost is an option, `--kpw-cost derived` or `cost = derived` in the impl block. The compiler derives the edge-count bound from the spec and writes it in a form kobayashi-pw can use. The hand-chosen costs stay the default. A new milestone 5 accepts the derived cost once two things hold:
   - for Hamiltonian paths it reproduces today's `edges` cost exactly;
   - it gives a working cost for spanning trees, which have none now.

**§10 The textual language and its compiler**
- **Pipeline:** `NAME.fdp` → parser → name resolution and type checking → the same internal representation the embedded Python API builds → lemma checks → interpreter or C generator. The Python API stays, for programmatic use and tests.
- **Parser:** hand-written recursive descent, roughly 400–600 lines with no dependencies, chosen for good error messages. Every error, including capacity failures, points at a line and column of the `.fdp` file.
- **Syntax:** exactly the pretty-printed forms in the note, with a formal grammar to be written in `hamiltonian/fdp/grammar.md`.
  - Every Unicode operator has an ASCII spelling (`∧`/`and`, `≤`/`<=`, `∈`/`in`, …), so specs can be typed on any keyboard.
  - Comments start with `--`.
  - Variants override named clauses and inherit the rest.
- **Round-trip tests keep the printer and the parser equivalent:** parse(pretty(x)) = x for anything the Python API can build, and pretty(parse(src)) = the normalised src.
- **Command line:** `python -m hamiltonian.fdp check | pretty | run | cost`.
- **Later:** the same front end could take a second grammar for kobayashi-pw's DSL, whose specs are also Python today. That would be a separate change in that repository.

**Milestones:** the parser comes first (milestone 0), so the specs are `.fdp` files from the start. The interpreter with its test oracles is milestone 1.

Shall I start on milestone 0 (the grammar, then the parser, type
checker and pretty-printer) together with milestone 1?

Question
========
Start on milestone 0 together with 1.

Answer
======
Eager dict evaluation; fix with a conditional.

Passes under Python 3.10 too. Now cross-check the cycle counts against the hand-written C kernel.

I've finished milestones 0 and 1. The new package is in `hamiltonian/fdp/` and the tests are in `tests/test_fdp.py`; you'll need to commit both.

**Test results.** `tests/test_fdp.py` gives 92 passed and 13 skipped, about 70 s under Python 3.10 in the VM. The 13 skips are n < 15, where the b-file has no entries.
- **Round trip:** parsing a pretty-printed spec gives back the same spec, for every spec file in both the Unicode and ASCII spellings. Printing that again gives the same text.
- **Errors:** 13 malformed specs each give the expected `file:line:col` error.
- **Embedded API:** building `perfect_matchings` through the Python builder gives the same result as parsing the text file.
- **Oracles:** each problem was compared with an independent count on 25 random graphs of up to 10 vertices. Odd-numbered trials use random orders, so wide frontiers are covered, and every case was run with and without the prunes. The comparisons are Held–Karp for paths and cycles, the matrix-tree theorem for spanning trees, and brute force for matchings and path covers.
- **Mod(p):** agrees with the exact count reduced mod p, both when p is given on the command line and when it is declared in the spec.
- **G_n paths:** match the b-file for every n ≤ 35 in the suite. I also ran n = 36, 38 and 40 by hand; they match, and n = 40 takes 39 s in pure Python. I didn't run 37 or 39, so "every n ≤ 40" isn't yet checked.
- **G_n cycles:** these agree exactly with `ham_dp_c` (`count_cycles=True`) for 30 ≤ n ≤ 41, using the same ordering. The comparison ran out of time after n = 41. For example, n = 32, 33, 34, 35 give 1, 1, 11, 57.
- **Prunes:** both `dead_D` and `dead_C` fire on G_20, and on G_30 they reduce the total number of states.

**What's new:**
- **`parser.py`:** the parser itself, with Unicode and ASCII spellings of every operator.
- **`resolve.py`:** checks types and names. It also checks that each cited lemma exists and that each prune's required declarations are present, and it checks each variant as applied.
- **`lemmas.py`:** the lemma library.
- **`pretty.py`:** the printer, with an `--ascii` option.
- **`api.py`:** the embedded builder.
- **`interp.py` and `prunes.py`:** engine E, plus Du's two prune tests (`dead_D`, `dead_C`).
- **`oracles.py`:** the independent counts.
- **`grammar.md`:** the EBNF grammar, the static checks and the event semantics.
- **Command line:** `python -m hamiltonian.fdp check | pretty [--ascii] | run FILE --gn N [--problem ham_paths.cycles] [--mod P] [--oracle] [--stats]`.
- **`specs/`:** `ham_paths` (with a `cycles` variant), `path_covers`, `spanning_trees` and `perfect_matchings`. `ham_paths.fdp` also contains an `impl` block, which is parsed and checked but does nothing until milestone 2.

**Changes from the draft syntax, now recorded in §4 of the design note:**
- **End of a path:** the path's end is now a `close chain` event, which fires when a block loses its last member. It is counted by a `closed` counter and only allowed at the last step. This replaces the draft's acceptance test on the number of blocks, which was awkward to state.
- **Closing a cycle:** the `cycles` variant makes the partition non-acyclic, so a cycle closes when an edge joins two vertices already in one block. The edge rule no longer needs a `last_step` case.
- **The dangling bound** is now just the `ends : 0..2` counter going out of range, as the design note intended.

I also added a status section (§8.2a) to the design note and updated the `run` example in §10.4.

**What is assumed rather than proved:**
- **Lemma hypotheses:** the checker confirms that each cited lemma exists, but it doesn't verify the lemma's hypotheses. `check` lists each one as "assumes: …".
- **Prune soundness:** I've argued it informally in the `prunes.py` docstring (on what condition each prune is valid). Beyond that, the only evidence is the oracle comparisons, which include runs with the prunes off.

Sources:
- [A071983
  b-file](computer:///Users/victorsmiller/Programming/Combinatorics/hamiltonian/data/b071983.txt)
  (G_n path counts used in the tests)
  
Question
========
Good. As far as the assumptions, can you formalize them in Lean (or
Rocq - your choice) and produce a proof?

Answer
======
I'll start by checking what Lean setup you already have on your machine, then decide the scope of the formalization.

Now Mathlib, in chunks by top-level directory.

The engine file compiles with no `sorry`. Next are the graph lemmas: reachability and acyclicity after adding one edge, and degree bookkeeping.

Next is the model of the `ham_paths` spec and its `cycles` variant. Each sub-step mirrors one rule of `interp.py`: intro, edge (including `join` and the `close` event), and leave.

Both prunes are now proved sound. The last pieces are the bijection between choice sequences and subgraphs `X ≤ G`, and the count theorems.

Every file now compiles with no `sorry`. Next I'll add the root module, the axiom audit and the project files.

I've formalized and proved the assumptions for `ham_paths` and its `cycles` variant in Lean 4 with Mathlib. That covers the lemmas `path-shape`, `cycle-shape`, `dead-D`, `dead-C`, `canon-first-occurrence`, and the two congruence lemmas. It's about 2,500 lines in a new `lean/` folder of the hamiltonian repo, with no `sorry`. The axiom audit shows only `propext`, `Classical.choice` and `Quot.sound`.

I haven't built it with `lake` on your Mac: your Mac's Lean language server can't find `lake` on its PATH. I compiled every file in the Linux VM with Lean 4.36 against the Mathlib already built in `kobayashi-pw/lean`, and a clean rebuild passes. Please run `cd lean && lake exe cache get && lake build` on the Mac. The files are Lean modules (`module`, `public import`), which loading that prebuilt Mathlib in the VM required.

**The headline theorem.** `FDP.Ham.ham_paths_count`: for any graph `G` on `Fin n` with `n ≥ 2`, the engine's final table on `ham_paths` has as many accepted entries as `G` has subgraphs `X` that are spanning trees with all degrees ≤ 2. "The engine" here means the spec as written: `close` only at the last step, plus both prunes. `ham_cycles_count` is the same statement for the variant, with `X` connected and 2-regular. Since `G` is arbitrary, renumbering vertices by the engine's order loses nothing.

**How the pieces fit:**
- **Table and merging:** the table of key counts is modelled as a multiset of keys. I proved that it equals the results of all runs, one run per choice of back edges, and that a prune never firing on an accepted run leaves the count unchanged.
- **Simulation:** each sub-step (introduce, add an edge, leave) maps the datum to the one determined by the edges chosen so far, or fails exactly when an invariant breaks. At the end, acceptance holds exactly when `X` is a Hamiltonian path (or cycle).
- **Closing only at the last step:** for a Hamiltonian path or cycle, no component is finished early, so this requirement never rejects a valid edge set.
- **Prunes:** both are proved never to fire on a Hamiltonian path; `dead_C` also never fires on a Hamiltonian cycle.

**Link to the Python side.** `python -m hamiltonian.fdp check` now prints "proved in Lean: …" for these lemma uses. It does so only while the spec text still matches what I transcribed into Lean, checked by a stored hash. A new test, `test_lean_model_fingerprints`, fails if `ham_paths.fdp` is edited. The test suite passes (93 passed, 13 skipped).

**What is still not proved:**
- **The model is a hand transcription.** `Ham/Model.lean` mirrors `interp.py` rule by rule, but nothing proves `interp.py` behaves as modelled. The oracle tests are the evidence for that.
- **`dead_C`'s union-find** in `prunes.py` matches the Lean predicate by inspection only.
- **Definition of Hamiltonian path.** It is "spanning tree with maximum degree ≤ 2". Its equivalence with Mathlib's `Walk.IsHamiltonian` is classical but not proved here.
- **Other specs and lemmas.** `path_covers`, `spanning_trees` and `perfect_matchings` aren't done. Neither are `small-subsets`, `crt-bound` (which is about the C kernel) and `Mod(p)`.

**One discrepancy found.** For `n = 1` the spec counts 0 paths, because the lone vertex leaves with degree 0. The oracle in `oracles.py` counts 1. The tests never use `n = 1` and the b-file starts at 15, but that's why the theorem assumes `n ≥ 2`.

I added a status paragraph to `doc/frontier_dsl_design.md`. Both repos are ready for you to commit.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- lean/README.md
- lean/lakefile.toml
- lean/lean-toolchain
- lean/.gitignore
- lean/FrontierDP.lean
- lean/FrontierDP/Engine.lean
- lean/FrontierDP/Canon.lean
- lean/FrontierDP/Graph.lean
- lean/FrontierDP/Axioms.lean
- lean/FrontierDP/Ham/Model.lean
- lean/FrontierDP/Ham/Sim.lean
- lean/FrontierDP/Ham/Run.lean
- lean/FrontierDP/Ham/Strict.lean
- lean/FrontierDP/Ham/Prunes.lean
- lean/FrontierDP/Ham/Count.lean
- hamiltonian/fdp/lemmas.py
- hamiltonian/fdp/__main__.py
- tests/test_fdp.py
- doc/frontier_dsl_design.md

Question
========
You can find `lake` in `/Users/victorsmiller/.elan/bin` . I have new
run data in `data/m3pro/m3pro_58-67_edge.txt` for the m3pro and
`data/linux_data/linux_58-74_edges.txt` I'm running 68-75 on the m3pro
now.

Answer
======
I can't use that path directly: the Lean tool that runs on your Mac starts with its own PATH, which doesn't include `~/.elan/bin`, and my shell runs in a Linux VM. I'll mention the fix at the end. First, the new runs: I'll read both files and the timing tables they replace.

All 27 counts match the b-file: 58–67 from the M3 Pro and 58–74 from Linux. Now I'll find the timing tables these runs replace.

I've updated the timing tables in the paper and the engineering talk with the new runs. All 27 counts match the b-file: 58–67 on the M3 Pro and 58–74 on Linux.

**Paper (`hampath_paper_full.tex`, Table 6)** now has two DP-time columns, Linux and M3 Pro. Every time is current code with the edge-count ordering. The M3 Pro cells for 68–77 are empty, waiting for the run you have going. The new Linux times replace the April-code ones:

| n | Linux (s), was April code | Linux (s), now | M3 Pro (s), now |
|---|---|---|---|
| 61 | 699 | 46.4 | 96.9 |
| 66 | 1858 | 147 | 459 |
| 74 | 3449 | 309 | — |
| 75 | 1047 | 572 | — |

- **n = 75:** the table now shows 572 s, from your earlier Linux run with the edge-count ordering (`new_75_sm_new_pruned-xedge.txt`). The two earlier runs (1047 s and 963 s with other orderings) are kept in the n = 75 paragraph.
- **n = 76, 77:** unchanged at 1036 s and 2784 s.
- **Text above the table:** I rewrote it. It now says all values were recomputed with the current code and agree with the first computations. It also says ordering takes at most 7 s now (the text said 5–37 minutes).
- **Laptop vs server:** the laptop matches the 64-core machine up to n = 59. The server's advantage then grows, to about 3× from n = 62 on (62–67: 3.0–3.2×).
- **History kept:** the breakdown of where the April code's 2500 s went for n = 74 is still there, shortened.

**Engineering talk:** the DP-time column on the "Sort–Merge Results" slide uses the new Linux times, and the footnote gives the April range (699–3449 s) for comparison. The slide still fits. One bullet on that slide compares sort–merge (317 s) with extendible hashing (385 s) at n = 59 on the M3 Pro. Those are old-code times, so they now look odd next to today's 17 s; I left the bullet alone.

Both documents build cleanly in the VM, but that LaTeX has no `CJKutf8`, so I built a copy with the Chinese names stubbed out. Please do the real build with `make` on your Mac. I'll fill in the M3 Pro cells when 68–75 finish.

**Lake:** knowing where `lake` lives doesn't help me directly. My shell runs in a Linux VM, and the Lean tool that runs on your Mac starts with its own PATH, without `~/.elan/bin`. Two ways forward:
- **You build it:** run `cd ~/Programming/Combinatorics/hamiltonian/lean && lake exe cache get && lake build`.
- **Let me build it:** add `/Users/victorsmiller/.elan/bin` to the PATH in the Lean server's MCP configuration in the Claude desktop app, and restart the app. Then I can run `lake build` there myself.

Files are in `~/Programming/Combinatorics/hamiltonian/doc/Papers`:
- hampath_paper_full.tex
- engineering_hamiltonian.tex

Question
========
The run for n=68-75 on the m3pro has finished:
`data/m3pro/m3pro_68-75_edge.txt`

Answer
======
All eight counts match the b-file, including H(75). I'll fill in the M3 Pro column.

Table 6 in the paper now has every M3 Pro time from 58 to 75, and all eight new counts match the b-file. The paper builds without errors; that build again stubbed out the Chinese names because the VM has no `CJKutf8`.

| n | Linux (s) | M3 Pro (s) | ratio |
|---|---|---|---|
| 68 | 158 | 474 | 3.0 |
| 71 | 175 | 527 | 3.0 |
| 72 | 206 | 675 | 3.3 |
| 73 | 237 | 800 | 3.4 |
| 74 | 309 | 1136 | 3.7 |
| 75 | 572 | 2750 | 4.8 |

Changes to the text:
- **Range:** the laptop runs are now described as covering 58–75.
- **Speed comparison:** the 64-core machine is about three times faster for 62 ≤ n ≤ 71, and the gap grows to 3.7 at n = 74 and 4.8 at n = 75.
- **The n = 75 paragraph:** a new sentence says the edge-count run was repeated on the laptop (2750 s, 18 GB) with the same count. The ordering cost is the same on both machines, so this checks a second compiler and instruction set (clang on ARM rather than gcc on x86), not a second ordering.

I left the engineering talk alone. Its timing slide lists Linux times only, and there's room on the right for one line: n = 75 now runs on the 18 GB laptop in 46 minutes.

The file is in `~/Programming/Combinatorics/hamiltonian/doc/Papers`:
- hampath_paper_full.tex

Question
========
The recent logs also contain the hamiltonian cycle counts. We should
make up a b-file for them too, and perhaps add a column to the counts
in the paper and talks.

Answer
======
The paper table works. Next, the counting talk's "New Values" slide.

I've made the b-file for Hamiltonian cycles and added a cycles column to the paper's count table and to the counting talk.

**The b-file** is `data/b071984.txt`, named for the OEIS sequence A071984 ("square loops"). It covers n = 32–75, starting where the OEIS b-file does; there are no cycles below 32.
- **32–57:** I recomputed these in the VM, and all agree with OEIS.
- **58–67:** from your M3 Pro logs, also agreeing with OEIS.
- **68–75:** new values, one run each. H(75) cycles = 7,547,554,228,714,007.
- **76 and 77 are missing** because the Linux runs didn't use `--cycles`. Adding them would mean rerunning both there with `--cycles` (the previous runs took about 17 and 46 minutes).

**Paper (Table 6):** there's a new |HC(Gₙ)| column for 56–75, left blank for 76–77 with the caption saying why. A new paragraph says:
- how the program counts cycles: at the last step, an edge that joins the two ends of the one remaining chain is counted as a cycle instead of discarded, so it costs nothing extra;
- that the counts agree with OEIS through 67 and extend it to 75;
- that 68–75 come from one run each.

The table still fits on the page.

**Counting talk:** the "New Values" slide now has the cycles column, with "–" for 76–77 and the title "New Values: Hamiltonian Paths and Cycles, n ≤ 77". The table column is wider and the right column narrower; it fits. I added a line to that talk's speaker notes.

**Not changed:**
- **Engineering talk:** its results slide already has a timing column and has no room for another.
- **Bounds paper (`square_sum_bounds_long`):** its count appendix is generated by `long_data.py` and is about H(n) only. Adding cycles there would mean changing the generator; I can do that if you want it.

I recompiled the paper and the counting talk with no errors; the Chinese names were again stubbed out in that build.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- data/b071984.txt
- doc/Papers/hampath_paper_full.tex
- doc/Papers/counting_hamiltonian.tex
- doc/Papers/counting_hamiltonian_notes.md

Question
========
In `graphillion` the set of of subsets of the nodes of the graph is
used (as far as I can tell) to represent the frontiers as a ZDD, which
is a DAG. Minato told me that a good order to use with the ZDD was a
minimal pathwidth order. Once you have a DAG whose nodes are valued in
a semiring, you can evaluate the whole sum-product in a linear scan of
the nodes in some topological order. This is essentially the same
thing that we do with the (S,v) graph, except that we generate the
latter dynamically. The actual graph that we're interested in consists
of the live nodes, but those are too hard to determine precisely, so
we content ourselves with criteria for trimming nodes that we can
prove arent' live. My question is: how does the DAG used by
graphillion relate to the (S,v) DAG? I am guessing that one reason for
graphillion being much slower is that it explicitly materialize the
whole DAG, instead of generating it dynamically, and it also pays a
price for not having good cache performance.

Answer
======
I'll check how `ham_graphillion.py` actually calls Graphillion, so the comparison rests on what we ran rather than on memory.

Your picture is right in outline, with one correction and one finding that may explain much of the slowdown. Below, I read "(S,v) DAG" as our state graph: one layer per step, each node a stored key (frontier datum, counters). With a fixed ordering, the prefix set S is determined by the step.

**What graphillion's ZDD is.** It represents a family of edge subsets, not vertex subsets. Its levels are edges, in the "universe" order, and each node has a 0-child and a 1-child for "leave this edge out / put it in". It is built top-down by frontier-based search (Kawahara et al.): a node at a given level is identified by its frontier state, the same kind of datum as our key. Afterwards the diagram is reduced, which merges nodes with identical sub-diagrams and drops nodes whose 1-child is the 0-terminal. Minato's advice fits this: with edges ordered from a vertex ordering, the frontier never has more than vertex separation + 1 vertices.

**How the two DAGs relate.** `ham_graphillion.py` sorts edges by (position of later endpoint, position of earlier endpoint). That groups the edge levels into blocks, one per vertex, each holding that vertex's back edges, which are exactly what our step i chooses among.
- **Same nodes at block boundaries.** The ZDD's nodes there are our layer i: the same frontier states, up to encoding and differences in pruning.
- **Different inside a block.** The ZDD has one level per back edge and merges equal states after every edge. Our step walks those intermediate states depth-first, rejects bad prefixes early, and merges only at the vertex boundary. So our DAG is the unreduced ZDD with each block contracted to arcs labelled by back-edge subsets. In G_n a vertex has few back edges, so per-edge merging should gain little.
- **Leaving.** A vertex leaving the frontier is a separate event for us; in the ZDD it happens implicitly at its last edge. The checks are the same.

**The reduced ZDD is your "live nodes" graph.** For a fixed edge order, the fully reduced ZDD is the minimal DAG. Two partial edge sets share a node exactly when they have the same set of completions. All dead states collapse into the 0-terminal, and live states with identical futures merge as well, so it is even coarser than "the live nodes". Graphillion gets there only after the fact, by building the unreduced diagram and reducing it bottom-up. During construction the only pruning is whatever the spec rejects early, so it pays for the unreduced size just as we do. I haven't checked whether its Hamiltonian-path spec has anything like Du's `dead_C`/`dead_D` tests.

**Why it is slower, roughly in order of my confidence:**

1. **Our wrapper probably threw the ordering away.** It calls `GraphSet.set_universe(edges)` with no traversal argument. In graphillion's current source, the default traversal is 'greedy', a best-first search from the source by the number of unused incident edges. Only 'as-is' uses the order of the universe list. So the runs likely used graphillion's greedy edge order, not our BFS/pathwidth order. Caveat: we pin v2.0rc0, and I read master, so this needs checking against the pinned version.
2. **It materializes every level.** The ZDD keeps every level's nodes, about one level per edge of G_n, because it supports later set operations and sampling. We keep two layers. For counting alone that storage is pure overhead. The count itself, a sum over the stored DAG in topological order, is cheap next to construction.
3. **Cache behaviour.** Building level by level through a unique table is random-access hashing, the pattern we moved away from with sort–merge. I'd call this a plausible contributor, not a measured one.
4. **A different spec.** `is_hamilton` never reaches C++ as such: with no terminals it builds a degree distribution of {1: 2, 2: any} and calls `degree_distribution_graphs`. Its state therefore differs somewhat from our chain partition plus ends counter.

**A cheap experiment to separate these.** Rerun graphillion for n ≈
45–56 with `traversal='as-is'` and our sorted edge list, then compare
its time and node counts with our per-step state counts under the same
ordering. If the default ordering is the main culprit, the gap should
shrink sharply; whatever remains measures materialization and
hashing. I can set that up if you'd like.

Question
========
Set that up.

Answer
======
I'll first check whether graphillion can be installed in the Linux VM, so the comparison can run there.

The build takes longer than one shell call allows, so I'll compile it incrementally from a local clone.

The script works: all three methods agree on every count from 30 to 36. With greedy traversal graphillion's frontier is already up to twice as wide by n = 35 (12 against 6). Next, larger n.

I've set up the comparison and run it in the Linux VM for n = 30–55. The script is `hamiltonian/claude/graphillion_compare.py`. Every completed run gave the same count from all methods, and the leftover-ordering hypothesis is confirmed. Graphillion's default traversal (`'greedy'`) reorders the edges even in the pinned v2.0rc0, so our old wrapper never used the pathwidth order.

Each n gets one vertex ordering: kobayashi-pw minimising the edge-count cost, or best BFS with `--ordering bfs`. Three methods then run on it, each in its own process with a time limit:
- **ours:** the sort–merge frontier DP.
- **as-is:** graphillion, with our edge list passed with `traversal='as-is'`.
- **greedy:** the same list with graphillion's default traversal.

For graphillion "size" is the node count of the final (reduced) ZDD. For us it is the peak and the total number of stored states across all steps. Times and memory below are from the VM run (4 cores, 3.9 GB RAM):

| n | ours (s) | as-is (s) | greedy (s) | ours (MB) | as-is (MB) | ZDD nodes | our peak | our total |
|---|---|---|---|---|---|---|---|---|
| 40 | 0.5 | 0.2 | 1.6 | 35 | 34 | 11,007 | 1,666 | 21,704 |
| 44 | 0.9 | 1.6 | >40 | 54 | 103 | 155,367 | 28,341 | 245,326 |
| 48 | 3.8 | 5.8 | — | 45 | 298 | 322,028 | 37,487 | 382,700 |
| 52 | 3.1 | 10.6 | — | 38 | 360 | 544,192 | 52,908 | 554,262 |
| 54 | 4.1 | 23.2 | — | 43 | 775 | 1,426,799 | 92,428 | 1,324,469 |
| 55 | 6.4 | >150 | — | 68 | — | — | 355,515 | 3,330,943 |

- **Ordering is the first-order effect.** Greedy widens the frontier from 10 to 13 by n = 42, and it is already 6–10× slower than as-is by n = 41. At n = 44 it took over 40 s against 1.6 s for as-is.
- **With the same order, the stored ZDD is about the sum of all our layers.** Its node count is 0.85–1.08 times our total stored states. We only ever hold about the peak layer, which is 7–14% of the total. That fits graphillion's memory growing to 18 times ours at n = 54 while ours stays flat.
- **The time gap widens with n:** 1.5× at n = 48, 3.4× at 52, 5.6× at 54. At n = 55 as-is ran past 150 s against 6.4 s for us.

**Caveats:**
- **Threads.** Our DP used 4 threads; I haven't checked whether graphillion's `paths` is multi-threaded.
- **Fixed overhead.** Our small-n times include about 0.3 s of library loading, which is why graphillion wins below n ≈ 42.
- **The n = 55 timeout** may come partly from the VM's 3.9 GB of RAM, since graphillion's memory roughly doubles per step in n.
- **Construction peak.** The ZDD count is the reduced result. The unreduced diagram graphillion holds while building it is not measured.

To separate threading and memory from the representation itself, run it on the M3 Pro, where graphillion from `uv sync` is the same v2.0rc0:
```
uv run python -m hamiltonian.claude.graphillion_compare 45 60 --methods ours as-is --timeout 3600 --csv data/m3pro/graphillion_compare.csv
```

I also changed `ham_graphillion.py` to pass `traversal='as-is'`, so the old wrapper now uses the order it computes. Graphillion is built only in the VM, under `~/gln`, outside your repo.

Files are in `~/Programming/Combinatorics/hamiltonian`:
- hamiltonian/claude/graphillion_compare.py
- hamiltonian/claude/ham_graphillion.py
- data/graphillion_compare_vm.csv

Question
========
I'm running it right now on the m3pro. It seems to be hung up using
graphillion on n=58. It has a virtual memory of 58GB so it's probably
heavily thrashing.

Answer
======
It's almost certainly memory, not a hang. In the VM graphillion's footprint grew about 2–3× per step in n (360 MB at n = 52, 775 MB at 54), and continuing that trend puts n = 58 in the tens of GB, beyond the M3 Pro's 18 GB, so it's swapping. I'd kill that child process now; otherwise it will sit there until the one-hour timeout. Rows already finished are safe, because the script flushes the CSV after every run.

I'll add a resident-memory cap per run, and have the script stop trying a method once it has failed, so the larger n aren't each attempted in turn.

I've added a memory cap, and the script now stops trying a method once it has failed. Neither change affects the run you have going, since the changed script is only picked up when you start a new run.

- **Memory cap:** a new `--max-rss-gb` option kills any run whose resident memory exceeds the cap, checked every second. The default is 80% of RAM, about 14 GB on the M3 Pro. The kill shows up in the table and the CSV as `killed: rss>…GB`.
- **Stop after a failure:** once a method times out or is killed, the script skips it at larger n while still running the other methods. Pass `--keep-going` to keep trying it anyway.

I tested the kill in the VM with a 0.33 GB cap: graphillion at n = 52 was stopped cleanly and our DP carried on.

To recover now:
1. Kill the current n = 58 graphillion child, or the whole script if that's easier. The CSV is flushed after every row, so everything that finished is already saved.
2. Restart from n = 58 so our DP's times still get recorded:
   ```
   uv run python -m hamiltonian.claude.graphillion_compare 58 67 --methods ours as-is --timeout 3600 --csv data/m3pro/graphillion_compare.csv
   ```

On 58 GB of virtual memory: that figure is reservations, not memory in use. Resident memory is what triggers swapping on the 18 GB machine, so the cap tests resident memory. At this point the useful numbers are graphillion's last completed n and its peak memory there, set against our DP's flat ~45 MB.

The file is in `~/Programming/Combinatorics/hamiltonian`:
- hamiltonian/claude/graphillion_compare.py

Question
========
We should also add this to the bibliography:
`/Users/victorsmiller/Mathematics/Files/knuth/Fascicles/fasc8a.ps`
It's also available at `https://cs.stanford.edu/~knuth/fasc8a.ps`
especially the section on dynamic enumeration starting at page 21. We
should compare that algorithm with ours.

Answer
======
I'll get the fascicle into the VM and convert it to text, first by trying the Stanford URL.

Algorithm E has no pruning of hopeless classes: a class is dropped only when a transition fails. Next I'll check the bibliography and the paper's related-work paragraph.

I've added Knuth's draft to the bibliography and a paragraph to the paper comparing his Algorithm E (and E+) with our DP. It's essentially the same method, organized from the other side of the cut. The real differences are engineering and pruning, plus one capability we don't have.

**What Algorithm E does (pp. 21–29).**
- **Step.** Vertices are processed in the order 1, …, n. At step m, Algorithm E decides all of vertex m's edges to later vertices at once, giving m 0, 1 or 2 new edges.
- **Frontier.** The frontier is the set of later vertices with an earlier neighbour, plus vertex m + 1.
- **States.** A state ("m-class") is named by a marked involution. Each frontier vertex is inner, bare, or an outer end paired with its mate, with labels numbered by first occurrence.
- **Classes.** Each class's weight is the number of partial edge sets it stands for.
- **Cycles.** These are counted when they close.

**How it relates to ours.**
- **Frontier side.** Ours is the dual formulation, the one Knuth attributes to Pettersson. We keep the processed vertices that still have unprocessed neighbours, and choose edges when their later endpoint arrives.
- **Width.** For an ordering σ, Algorithm E's frontier is exactly our frontier for σ reversed. So the best achievable width is the pathwidth in both cases, and our kobayashi-pw orderings would serve Algorithm E if reversed.
- **States.** Knuth's class names carry the same information as our datum: degree 0/1/2 plus the pairing of chain ends, canonically labelled. The `canon-first-occurrence` lemma we proved in Lean is the fact his naming relies on.

**Differences:**

1. **Every prefix at once.** Algorithm E counts the cycles of every induced subgraph G|{1..m} in one run. E+ counts paths by adding a vertex ∞ adjacent to everything, which puts one extra vertex in every frontier. For square-sum graphs G|{1..m} = G_m, so E+ in the natural order would give every H(m) up to n in one run. That doesn't help us: at n = 77 the natural order has frontier width about 60, against pathwidth 16. We handle path ends inside the state rather than with an extra vertex, which matters when keys are tight (16–17 slots).
2. **Storage.** Algorithm E keeps each step's classes in a trie with bignum weights, and its exercises compress the old trie to a few bits per node. Reading the old trie is in lexicographic order, but inserting into the new one is pointer-chasing. We sort and merge packed 64-bit keys with 64-bit counts plus CRT recovery, with streaming runs, spill to disk, and threads.
3. **Pruning.** Algorithm E drops a class only when a transition fails. It has nothing like Du's connectivity and forced-end tests, which cut our state count 4.4× at n = 61.

For scale, Knuth's 8×32 closed knight's tours had frontiers of 16–17 vertices, at most 8.3·10⁸ classes per step, and 128 GB per trie. The open tours took 33 days on a 2 TB machine. Our n = 76 run had a width-15 ordering (16 slots during a step), a peak of 1.27·10⁹ states, and took about 17 minutes on the 64-core machine.

The paper builds without warnings. The Chinese names were again stubbed out because the VM has no `CJKutf8`.

His historical notes credit Yi Yang and Zhao Hui Du (2011) with essentially Algorithm E for knight's tours. That's the same Du whose pruning we use, so we may want to cite that work too, if you can track down the reference.

Files are in `~/Programming/Combinatorics/hamiltonian/doc/Papers`:
- square_sum.bib
- hampath_paper_full.tex

Question
========
Good. It's interesting that he doesn't know about the pruning from
Zhao Hui Du. I got an answer from my email to him which sent the
annotated `path4.cpp`. He said that there's nothing else written down,
and that he needed help from AI to understand his own code. Did the
n=77 run have pathwidth 16 - which is the same as the 8xn knight's
graphs?

Answer
======
Yes. The n = 77 run had pathwidth exactly 16: kobayashi-pw reported `pw=16`, and kobayashi-pw computes the exact optimum. That matches the 8×n knight graphs in Knuth's draft, including the extra slot during a step:

| | Knuth, 8×32 knight graph | us, G₇₇ |
|---|---|---|
| Width | frontier at most 16 (column-by-column order) | pathwidth 16 |
| During a step | extended frontier ("frontier + 1"): 16 or 17 vertices | 17 slots, hence the `key17` variant |
| Time at the maximum width | about 230 of 256 steps at 16 or 17 | 4 of 77 steps at 16 (23 at 15, 16 at 14) |
| Largest table | 8.3·10⁸ classes (cycles); about 8.6× larger tries for open tours | 3.64·10⁹ states, at step 37 |
| Run | cycles: 66.5 teramems, 128 GB per trie; open tours: 33 days on 2 TB | 46 minutes, 64 cores |

Two caveats on comparing them:
- **Is 16 the knight graph's pathwidth?** For the knight graph, 16 is the width of his column-by-column order, and I don't know whether it is the true pathwidth. It's plausible for long boards: a knight jumps up to two columns, so cutting the board needs about two full columns, which is 16 vertices. I haven't proved it.
- **The workloads differ.** His graph sits at width 16–17 for nearly the whole run, while G₇₇ touches 16 only briefly. So the table shows two width-16 computations, not a speed comparison.

That suggests a good benchmark. Open 8×n knight's tours are Hamiltonian paths, which is exactly what our engine counts. Running it on the 8×n knight graph would show directly what Du's pruning and sort–merge buy against Algorithm E+. We'd use kobayashi-pw's ordering, or simply his column order reversed. The 8×8 count, 9,795,914,085,489,952, is a check value. 8×32 is probably out of reach without a lot of spilling to disk, but a range like 8×10 to 8×16 would already be informative. I can set that up if you'd like.

Du's reply is worth a footnote. The pruning lives only in his code, so
the paper and the annotated `path4.cpp` are effectively its written
record. Knuth may want to know about it for the fascicle, since he
asks readers to report omissions.

Question
========
Knuth gave a lecture last night, which I watched. He said that he's
putting a moratorium on reports for TAOCP since he's being overwhelmed
with those produced by AI. I'm hoping to give at least one of these
talks at the Stanford CS department, and that the topic will lure
Knuth to attend. I'm running the 8x8 knight's tour now (and
kobayashi-pw report pw=16).

Answer
======
A talk is a much better way to reach him than a report, given the moratorium, and the knight's-tour comparison would make a strong hook: same problem class, same width, plus pruning he doesn't have.

One correction to what I told you, prompted by your pw = 16. I said Knuth's column-by-column order has frontier at most 16 and that the 17 was only the "+1 during a step". That's wrong. His listed frontier for m = 10 (written F̂₁₀ in the fascicle) has 17 vertices, and its first vertex (21) is already adjacent to an earlier vertex (00). So even his plain frontier reaches 17, and his order has width 17.

Your kobayashi-pw result then gives a clean statement:
- **Lower bound:** pathwidth can't go up when you pass to a subgraph, and every 8×n board with n ≥ 8 contains the 8×8 knight graph. So pw(8×n) ≥ 16.
- **Knuth's order:** his column order achieves 17.
- **What's open:** whether 16 is achievable for long boards. kobayashi-pw on 8×10, 8×12 and so on would settle it quickly.

If 16 holds, our DP on 8×n runs one width lower than Algorithm E+. That's roughly a factor of 3–4 in the bound on the number of states, before Du's pruning. That is worth showing him.

For your 8×8 run, the open-tour count to check against is
9,795,914,085,489,952 (Chernov–Stertenbrink, confirmed by Knuth's
E+). Send me the log when it finishes and I'll put the numbers next to
his.

Question
========
It would be useful to have a utility that would take as input the
verbose output of a run and produce informative graphs which could
include the saving from pruning.

Answer
======
I'll look at what a verbose log contains, in particular the `[prune]` lines, before deciding what the plots can show.

The older n = 61 logs were run with `--instrument` but without
`--verbose`, so they have no per-step lines. I'll make the parser fall
back to the `[inst]` blocks in that case.

Question
========
It would also be good to be able to handle the `--instrument` output
in an informative graph, which could illustrate the effectiveness of
using a hash function to even out the work.

Answer
======
I've extended `run_plots` to plot the `--instrument` output, including per-worker load balance. One limit up front: the logs show how evenly the work ended up spread, but they cannot show what the hash buys, because there is no run without it to compare against. The new parser test passes, and I ran it on the full M3 Pro 68–75 and Linux 58–74 logs.

```
uv run python -m hamiltonian.claude.run_plots LOG... --out DIR [--heavy SEC] [--no-balance] [--format pdf]
```

**What the hash does in the code.** Worker *i* sweeps a fixed contiguous slice of the input table, and the table comes out of the previous merge sorted by `eh_hash(key)` (fmix64). Introduce changes keys in place without reordering them. So each slice is, in effect, a random sample of the states, rather than a block of similar frontier patterns with similar fan-out and prune rates. The work-stealing queue in `ham_dp_c.c` (`SMWorkQueue`, `sm_wq_claim`) is never used, so the hash is the only thing balancing the sweep.

**New figure, `<run>_balance`, four panels:**
- **Time per step:** the mean worker time, with the extra time the slowest worker took stacked on top as time lost to imbalance.
- **Max/mean per step:** separately for compute, for flush (sorting the runs), and for both together. A dashed line shows the imbalance the data alone would cause if the slices really were random samples. It is an estimate from a simple model, not a proof: each state's output count is between 0 and 2^n_back, which caps how much slices can differ.
- **Heat map:** each worker's time divided by the step mean, for steps with a mean of at least `--heavy` seconds.
- **Per-worker averages over those steps:** if the same workers are slow at every step, the cause is the machine; if not, it varies from step to step.

`across_n` has a fourth panel, the share of DP time lost to imbalance. `summary.md` has new columns `workers`, `imbalance_loss_s` and `sweep_eff`. I also fixed the half-integer n ticks.

**Results:**
- **M3 Pro, 6 workers:** almost perfect balance. At n=75, 36 s of 2750 s is lost (98.2% efficiency); for n=68–74 it is 1–3 s.
- **Linux, 64 workers:** a real loss.
  - About 81% efficiency.
  - From n=62 on, 14–15% of DP time is lost (n=74: 44 s of 309 s).
  - At n=74, compute max/mean is about 1.25 and flush max/mean about 1.5–2.8.
  - The data-only estimate is about 1.00, and the step-to-step correlation is 0.05.
  - So random slices of 3M+ states should be almost perfectly even, and the slow workers change from step to step. That points to machine effects, such as hyperthreads sharing a core or memory-bandwidth contention in the radix sort, rather than to uneven data.
  - There is also a weak drift: higher-numbered workers tend to be a little faster. I can't explain it from the log.

**To actually show the hash's effect,** I propose two small C additions under `--instrument`, written up in `doc/run_plots_design.md`. I haven't made either change.
1. Print each worker's output count and pruned count. The last three fields of the worker line are always 0 under the A1 merge, so they can be replaced. This would separate uneven data from uneven machine.
2. Simulate the no-hash case from the 65,536-state sample the cap predictor already takes. Sort it by raw key, cut it into P slices, and print the max/mean fan-out next to the same figure for hash order. The cost is negligible, and the sampling noise is about 3%.

Shall I implement them?

**Files:**
- `hamiltonian/claude/run_plots.py` (extended)
- `tests/test_run_plots.py` (new)
- `doc/run_plots_design.md` (new load-balance section)

Sample figures are in `_to_delete/rp/` in your hamiltonian repo. Both
repos are ready for you to commit.

Question
========
Yes, implement them

The code for Knuth's algorithm "E+" is in the file
`/Users/victorsmiller/Mathematics/Files/knuth/Programs/dynahamp.w`
. It requires the Stanford Graph Base. I should make a comparison with
it. And the talk that I intend to give at Stanford should be a little
different than the two previous talks that we outlined. In particular
it should compare things to E+, mention the pathwidth optimizations
based on kobayashi, especially the ability to optimize over all
minimal pathwidth orderings, and then emphasize the engineering
aspects as it relates to cache performance.


Answer
======
Meanwhile, the design note for the E+ comparison and the Stanford talk outline.

Now test gen/script/parse with a synthetic E+ output.

Both diagnostics are in the C code and work. Without the hash, the busiest worker would have had 1.1–1.7× its share of the work; with it, 1.04–1.08, which is just sampling noise. For Knuth's E+ I've written the comparison tool and a talk outline, but the E+ runs themselves have to be done on your Mac.

**The two C additions (`ham_dp_c.c`)**
- **Per-worker counts:** each worker line now ends with `out=… pruned=…`, the outputs it wrote and the ones it dropped as dead. The old fields are kept, so older logs and parsers still work.
- **Simulated no-hash split:** with `--instrument`, each step prints `[inst] shard_sim: … out_key= out_hash= gen_key= gen_hash=`. It reuses the 65,536 states the buffer-size estimate already samples and compares cutting them into P slices by raw key and by hash. The extra cost is one sort of that sample per step.
- **Check, n = 52 with 64 threads on the VM:** the path count matches b071983.
  - On the heavy steps, the max/mean of outputs per worker is 1.1–1.7 in raw-key order and 1.04–1.08 in hash order.
  - The actual workers match the hash-order figure.
  - So the hash does even out the data. The 19% loss we saw on the 64-thread Linux runs must come from the machine, not the work split.
- **Tests:** `test_dp_correctness`, `test_sm_merge`, `test_worker_cap` and `test_sm_crt` pass.

`run_plots` now reads both new lines. The balance figure has a third column: outputs per worker in raw-key order, in hash order, and for the actual workers, plus a scatter of worker time against worker outputs. `summary.md` gains `sim_out_key` and `sim_out_hash`.

**E+ comparison (`hamiltonian/claude/eplus_compare.py`, design in `doc/eplus_compare_design.md`)**
- **E+ is our DP run backwards.** E+ keeps the unprocessed vertices next to processed ones; we keep the processed vertices with unprocessed neighbours. Under the reversed ordering these are the same sets, so the best ordering for E+ is the reverse of our kobayashi-pw ordering, with largest frontier pw + 1 (the +1 is Knuth's extra vertex). I checked this at n = 30–60, and a new test (`tests/test_eplus_compare.py`) checks the duality and the output parser.
- **The natural order 1..n doesn't scale for E+.** It gives the counts for every smaller n in one run, but its frontier grows linearly: 20 at n = 30, 28 at n = 40, 46 at n = 60. So that feature is usable only up to about n = 30.
- **E+ has fixed table sizes.** About 24 GB of trie pointers and room for 10⁹ classes are allocated up front, which may cap n unless you recompile with larger constants.

**Running it on the Mac**
1. Build `makegraph` from `makegraph.w`; your Programs folder has only the source. The VM has no Stanford GraphBase, and I didn't build it from a downloaded copy.
2. Generate the inputs and the run script:
```
uv run python -m hamiltonian.claude.eplus_compare gen 40 56 --out eplus_runs --base-yaml config/m3pro.yaml
uv run python -m hamiltonian.claude.eplus_compare script eplus_runs \
    --dynahamp ~/Mathematics/Files/knuth/Programs/dynahamp \
    --makegraph ~/Mathematics/Files/knuth/Programs/makegraph
sh eplus_runs/run_eplus.sh
uv run python -m hamiltonian.claude.eplus_compare parse eplus_runs
```
For each n the script runs E+ with the reversed ordering, plus ours with no pruning on 1 thread, pruning on 1 thread, and pruning on all threads, all under `/usr/bin/time`. You can rerun it; runs that finished are skipped. `parse` checks every count against b071983 and writes a summary, a CSV and plots. Adding `--orders rkpw natural` to `gen` also runs the natural order for n ≤ 30.

**Stanford talk (`doc/Papers/stanford_talk_outline.md`)** has an outline for review, with time and main message per part. The structure:
1. The problem in E+'s own terms, with the backwards-run result.
2. Zhao Hui Du (杜朝晖)'s pruning, which E+ doesn't have.
3. Orderings, in depth: why the natural order fails, then the Kobayashi DAG and the secondary-cost optimisation. I kept the caveat that the DAG is a strict subset of all optimal orderings (it costs 0.3–1.7% at small n), so it optimises over a very large family of them rather than all.
4. The longest part, engineering organised around the cache: E+ does a trie lookup per contribution, which is a chain of pointer loads; ours streams through radix sorts and merges sized to L1/L2; then the hash and load-balance results.
5. Correctness: the Lean proof and the CRT checks.
6. Results and open problems.

The headline slide would be nanoseconds per contribution for E+ against ours, which needs your runs. Shall I write the Beamer file once you're happy with the outline?

Both repos are ready for you to commit.

Question
========
The results were run on the m3 (not the m3pro) and are in
`eplus_runs`. So it looks like E+ did better up through n=56, but
perhaps our gain will come at bigger n. One notable thing is that it
used a lot less memory.

Answer
======
Your numbers check out: E+ is faster at every n from 40 to 56. But these graphs are too small to test the cache argument, and the gap comes from two other sources. One of them is a real problem in our code that also costs us at n = 75.

All 68 counts match b071983. I added a `cpu_s` column (user + sys CPU) to the summary. Wall time is unreliable in these runs: for E+ at n = 56 it was 11.05 s against 7.37 s of CPU, which suggests something else was running on the M3. The comparison below uses CPU time.

| n | E+ | ours, prune none, 1 thread | ours, prune drop, 1 thread | contributions (E+ / ours drop) |
|---|---|---|---|---|
| 52 | 0.72 s | 2.66 s | 2.78 s | 1.2 M / 1.1 M |
| 56 | 7.37 s | 9.81 s | 12.29 s | 15.0 M / 14.1 M |

**Why E+ wins here**

1. **Start-up cost.** Our run starts Python, loads the C library and computes the ordering, which is about 1.1 s of CPU before the DP starts. At n = 40 the DP itself takes 0.28 s.
2. **Our per-contribution cost is high.** Both programs spend roughly 500 ns per contribution: E+ about 490 ns, ours 450–800 ns. I measured ours in isolation with a small benchmark in the VM, on random keys:
   - `canon()` (key relabelling) takes about 59 ns per call, and `dangling_ends()` about 56 ns. These are loops over the 16 key slots whose branches the CPU mispredicts on varied keys.
   - Each contribution that survives calls them about 4–6 times, so these two routines alone account for roughly 300 ns.
   - This is not specific to small n. At n = 75 on the M3 Pro, compute is about 516 ns per contribution, about 65% of the step time (step 44: compute 214 s, merge 93 s, flush 10 s). So at scale our dominant cost is this arithmetic, not memory traffic.
3. **The tables fit in cache.** At n = 56, E+'s largest table holds 410k classes in about 13 MB, which is within the M3's on-chip caches. Pointer-chasing in a trie only becomes expensive once the trie spills out of cache. We need E+ runs at n ≈ 58–62 to see whether a crossover exists.
4. **Pruning costs more than it saves at these sizes.** Without pruning we use less CPU than with it (9.8 s vs 12.3 s at n = 56). At n = 61 pruning made the run 4.2× faster.

**Memory.** At these sizes both runs are tiny (50–100 MB), and ours is mostly the Python interpreter. Structurally, though, you're right that E+ is leaner:
- E+ adds each contribution into its trie as it goes, so memory grows with the number of distinct classes: about 31 bytes per class at n = 56. It also compresses the previous step's trie to a few bits per pointer.
- We keep every contribution (16 bytes each, roughly twice the number of states) until the sort and merge, plus the input table.
- That is the price of turning random lookups into sequential passes, which we pay back by spilling to SSD.
- Against that, E+ has no pruning. At n = 75 it would need several times more classes than our 0.9 billion states, beyond its built-in limit of 10⁹ classes.

This deserves an honest slide in the talk.

**What I'd do next**
1. **Larger E+ runs:** n = 57–62 on an otherwise idle machine. Regenerate with `--base-yaml config/m3.yaml`; this run used the M3 Pro settings, so the "all threads" run used 4 threads.
2. **A faster transition step**, which is the biggest win for the production runs too:
   - versions of `canon` and `dangling_ends` that avoid data-dependent branches;
   - relabelling once per contribution instead of after every edge and elimination;
   - sharing the first edge's work between the one-edge and two-edge choices.

   My guess is a few times faster on compute, but that is not yet measured. As usual, I'd write the design note first.

Shall I start on the faster transition step?

Question
========
So the number of states is roughly comparable though I noticed that E+
still had slightly fewer states than even the pruned run. So does E+
have another idea that we haven't used?

Answer
======
E+ has no extra pruning idea. It does the same frontier DP but enumerates the other side of each cut, and on these graphs that side is sometimes smaller. It also isn't uniformly ahead: against our pruned run it has more states for n = 40–54, and fewer only at n = 55 and 56.

**Total states over all steps**

| n | E+ | ours, no pruning | ours, pruning | E+ / ours (no pruning) | E+ / ours (pruning) |
|---|---|---|---|---|---|
| 40 | 37k | 35k | 22k | 1.06 | 1.71 |
| 46 | 423k | 356k | 266k | 1.19 | 1.59 |
| 52 | 556k | 688k | 554k | 0.81 | 1.00 |
| 54 | 1.67M | 1.60M | 1.32M | 1.04 | 1.26 |
| 55 | 2.73M | 4.05M | 3.33M | 0.67 | 0.82 |
| 56 | 6.55M | 8.67M | 6.78M | 0.76 | 0.97 |

The fair comparison is with our unpruned run, since E+ has no pruning. There the ratio ranges from 0.67 to 1.19.

**Where the difference comes from.** Take a cut of our ordering π into the processed vertices P and the rest Q. Our frontier is the set of vertices in P that have a neighbour in Q. E+ run on the reverse ordering reaches the same cut from the other end, and its frontier is that same set of vertices. The two programs therefore pass through the same sequence of separators, but:
- a state of ours records how a partial solution on P meets the separator;
- a class of E+ records how a partial solution on Q, together with the edges crossing the cut, meets it.

The number of distinct states at a cut depends on which side has been built up. At n = 56 the step-by-step profiles mirror each other:
- **Early cuts (P small):** we have 1 to 44k states while E+ has 6 to 119k.
- **Late cuts (Q small):** we have up to 617k while E+ has 235k down to 1.

Whoever reaches the bulky part of the graph later comes out ahead. With this ordering, E+ is ahead for most n ≥ 47 (10–33% unpruned).

**What we could take from this**
1. **Treat direction as part of the ordering choice.** Our ordering cost optimises only our own direction. Implementing the E+ formulation (each vertex's edges are all decided when it is processed) in our engine, with Du's pruning, would let us run whichever direction the cost model predicts is cheaper, and optimise the ordering for that direction. At n = 55 the unpruned gap is 1.5×. With pruning in both, the gain is unknown until measured.
2. **Meet in the middle.** Run forward to some cut, run E+-style backward to the same cut, and join by counting compatible pairs of states. Computed from these logs, the best cut gives 15–25% fewer states than the better of the two directions, and sometimes halves the peak (n = 56: 311k against 410k). The cost of the join is not included, so as a speed-up it is marginal.

   The join has another use: a forward state with no compatible backward class can never be completed. So the backward table is an exact completability test, whereas Du's test only checks necessary conditions. Plain sentence for the talk: "the two sides of a cut, and an exact test for whether a partial path can be finished."

Neither changes the exponential term; both are constant factors. For
the talk, the honest framing is that E+ and our DP are mirror images
over the same separators: E+ gets the prefix series and lower memory,
while we have pruning, a faster table in large memory, and
threads. Option 1 is the one worth trying. Shall I write the design
note for it?

Question
========
I'm running 57-60 right now. At those sizes we may see a difference.

Answer
======
That's the range to watch. Peak state counts are already about 27M at n = 60 (our pruned Linux run), so a few hundred MB of table, well beyond the M3's on-chip caches. If trie lookups start missing cache, it should show here.

When the runs finish, `parse` will pick them up:

```
uv run python -m hamiltonian.claude.eplus_compare parse eplus_runs
```

The signals I'll look for:
- **CPU time per contribution (`ns_per_contrib`, from `cpu_s`).** E+ was flat at about 490 ns through n = 56. If it climbs at 58–60 while ours stays near 500–700 ns, that is the cache effect. If both stay flat, the cost is still dominated by computing the new states (relabelling keys), not by memory, at these sizes.
- **Memory.** E+ should need roughly 1–2 GB of real memory at n = 60, about 31 bytes per class. Its fixed 24 GB allocation is virtual and is touched only as needed, so it should fit unless the machine has little RAM. Ours will be higher for the reasons we discussed.
- **Step profiles (`eplus_steps_n58.png` … `n60.png`).** These show whether the mirror-image pattern holds and which direction comes out ahead.

Since wall time looked inflated by other load last time, the `cpu_s`
column is the one to trust if anything else is running.

Question
========
I ran all the steps for 57-60 through `sh eplus_runs/run_eplus.sh` It
generated the raw files for 57-60 in the `eplus_runs` directory, but
`uv run python -m hamiltonian.claude.eplus_compare parse eplus_runs`
didn't produce an updated report.

My mistake. I thought that I had run the last step. I didn't

Answer
======
No harm done; your 57–60 results are all there and every count matches b071983. I ran `parse` myself while checking, and the report now covers 57–60 only. When you ran `gen 57 60` it replaced the manifest, which then listed only those n, so the 40–56 runs dropped out of the report.

I changed `gen` so it merges into an existing manifest instead of replacing it; that edit went in before you stopped me. To get one report for 40–60, run:

```
uv run python -m hamiltonian.claude.eplus_compare gen 40 56 --out eplus_runs
uv run python -m hamiltonian.claude.eplus_compare parse eplus_runs
```

Leave out `--base-yaml` so the existing `t1.yaml` and `tall.yaml` are kept. The rerun of `gen` also rewrites the 40–56 graph files. The ordering should be deterministic, so they should come out identical; I was checking that when you interrupted, so it isn't verified yet.

**The crossover is at n = 58.** CPU seconds (user + sys) from the M3:

| n | E+ | ours, no pruning, 1 thread | ours, pruning, 1 thread | ours, pruning, 4 threads (wall) | E+ peak classes | our peak states (pruning) |
|---|---|---|---|---|---|---|
| 57 | **18.7** | 25.4 | 31.3 | 19.2 | 1.26M | 1.83M |
| 58 | 56.0 | 52.9 | **51.2** | 24.2 | 5.80M | 6.90M |
| 59 | 183 | **76.7** | 88.1 | 38.2 | 26.7M | 10.6M |
| 60 | 291 | 222 | **206** | 91.9 | 36.1M | 27.4M |

- **E+'s cost per contribution is rising.** In CPU time it goes from about 490 ns at n ≤ 56 to 590 ns at 58 and 650 ns at 60. Ours goes the other way, from about 500–700 ns to 350–460 ns, as the fixed start-up cost is spread over more work. That fits the trie starting to miss cache while our sequential passes do not. Strictly it is consistent with the cache explanation, not proof of it; a cache-miss count would settle it.
- **n = 59 is unfavourable for E+.** With the reversed ordering it holds 26.7M classes at its peak, against our 10.6M. That is the which-side-of-the-cut effect again, this time against E+, and it accounts for most of the 2.4× there.
- **Memory has turned.** At n = 60 E+ peaks at 1.51 GB, against 1.09 GB for ours with pruning on 1 thread, and 2.30 GB with 4 threads, because each thread has its own buffers.
- **Pruning still barely pays at 1 thread.** It cuts peak states 1.6× at n = 60 but saves only 7% of CPU. Its benefit grows with n; it was 4.2× at n = 61 in earlier runs.
- **Threads cost CPU time.** The 4-thread runs use more total CPU than 1 thread, and give a 2.2–2.4× speed-up in wall time.

For the talk this is a clean story. E+ wins while everything fits in
cache, and we win from n ≈ 58 on, by 2.4× at n = 59 and 1.4× at n = 60
on one core, before threads. Running 61–62 would show whether the gap
keeps widening.

Question
========
I've run the test through n=63. With "tall" (is that all pruning) it
seems best.

Answer
======
"tall" is our pruning run on all threads; for this machine that config says 4. "t1" is the same pruning on 1 thread, and "none" turns pruning off. It is the fastest by wall clock through n = 63, but from n = 61 on that lead comes from E+ running out of RAM, not from faster computation. All counts through n = 63 match b071983.

| n | E+ wall | E+ CPU | E+ memory | ours, pruning, 4 threads (wall) | ours, pruning, 1 thread (CPU) |
|---|---|---|---|---|---|
| 60 | 435 s | 291 s | 3.9 GB | 92 s | 206 s |
| 61 | 1,302 s | 469 s | 9.1 GB | 213 s | 489 s |
| 62 | 7,533 s | 1,696 s | 18.1 GB | 697 s | 1,702 s |
| 63 | 4,039 s | 1,057 s | 16.3 GB | 2,244 s | 3,654 s |

- **E+ outgrew RAM.** The "maximum resident set size" that `/usr/bin/time` reports understates E+: it leaves out memory macOS has compressed. macOS's "peak memory footprint" counts it. It was 9.1 GB at n = 61, 18.1 GB at n = 62 and 16.3 GB at n = 63, on a 16 GB machine. At n = 62 E+ spent 972 s in the kernel against 724 s of its own computation, and its wall time was 4.4× its CPU time. That is the cost of compressing and decompressing memory. I've added the footprint as a column in the report.
- **Ours stayed within its memory budget.** The M3's machine settings give us a 12 GB budget; it spilled under 1 GB at n = 63, so the 4-thread runs got wall time close to their CPU time divided by the threads. The win at n = 62–63 is real, but it is about memory behaviour, not per-core speed.
- **On CPU time E+ is competitive, and ahead at n = 63.** It used 1,057 s against our 3,654 s. Part of this is the side-of-the-cut effect: with this ordering E+ holds fewer states at n = 63 (145M peak against our 201M, and 3.2G contributions against our 4.1G). At n = 59 it went the other way.
- **n = 63 looks distorted for both programs.** Our CPU time per contribution jumped from about 480 ns at n = 62 to about 790 ns at n = 63, with no change in the algorithm. E+'s user time per contribution moved the other way, which I can't explain. Both point to the machine: memory pressure from the 12 GB budget on a 16 GB laptop, other load, or throttling on a long run if this M3 is a fanless Air. I'd treat n = 63 as indicative only.

For the talk, the honest summary is:
- On a 16 GB laptop, E+ is cheaper in CPU while everything fits in cache and RAM.
- From n ≈ 61 on, E+'s memory, which grows with the number of classes, exceeds RAM, and its wall time explodes. Ours streams within a fixed budget.
- With 4 threads we are 2–11× faster in wall time at n = 60–63.

Our per-contribution cost (relabelling keys, about 500 ns) is now the
clearest remaining lever. If you'd like that fixed, I'll write the
design note for the faster transition step next.

Question
========
Write the design note

Answer
======
I've written the design note, `doc/fast_transition_design.md`; it's in your repo and attached. It proposes making the step that computes new states about 2–3× cheaper while keeping every output bit-identical; that speed-up is an estimate, not yet measured. Nothing is implemented yet.

**What the M3 logs show.** On one core, computing new states takes 65–90% of DP time: about 270 ns per candidate output with pruning off, and 320–360 ns with it on. Sorting runs costs 30–50 ns per output and merging 10–120 ns.

**Where the time goes.** I measured the pieces with small throwaway benchmarks in the VM, outside the repo:
- `canon()` (relabelling a key into standard form) costs about 50 ns per call. It runs after every edge and every elimination, roughly 3–5 times per output.
- `dangling_ends()` costs about 40–55 ns per call.
- A version of `canon` that simply removes the branches was slower, at 73–87 ns. So the fix has to cut the work per call and the number of calls, not just the branches.

**The proposed changes:**
1. **Bit-parallel versions of the key operations.** Tested against the current code on 2 million keys with identical results: `canon` goes from about 50 to 27 ns, and `dangling_ends` from about 40 to 16 ns.
2. **Relabel once per output instead of after every operation.** This relies on a lemma, with a proof sketch in the note: every step of the computation is unaffected by renaming labels, as long as a new chain gets an unused label rather than max + 1.
3. **Check the dangling-end limit once per output.** Within a step the number of dangling ends never decreases, so checking only at the end gives the same outputs; the note proves this case by case.
4. **Share the first edge's result between the two-edge choices,** and **reject a whole input state with one test** when a vertex leaving at this step has no edges and none can reach it.
5. **A faster prune test.** Moving the test to after deduplication, or caching its results, would only be adopted if measurements justify it.

**Verification:**
- The current code stays as a reference, selectable with a CLI flag `--sm-kernel fast|ref`.
- Exhaustive C tests for all valid keys with up to 8 slots, including random sequences of operations, which checks the relabelling lemma directly.
- Per-step checksums compared between the two versions for n = 30–56, with and without pruning, in both key builds.
- The existing test suite, plus the counts for n ≤ 60 against the b-files.

**Expected effect (estimate):** compute falls from about 270 ns to 80–120 ns per candidate. That would make a step about 1.8–2.5× faster on one core, and about 1.4–1.7× at n = 75 on the M3 Pro. The work comes in five phases, each ending with the tests and a timing table. The 17-slot key build used for n = 77 is the last phase and stays on the current code until then.

Shall I start on phase 1?

Question
========
Yes

Answer
======
Phase 1 is done and on by default. Without pruning it halves the cost of computing new states (VM, n = 56); with pruning the gain is 1.3×, because the prune test is now the largest cost. Counts are unchanged.

**What changed** (`ham_dp_c.c`, regular build only):
- Bit-parallel versions of the four key routines: relabelling into standard form (`canon`), counting dangling ends, counting a label's slots, and renaming a label. Every existing call site goes through them, so it all speeds up without other code changes.
- The original routines are kept as references, selectable with `ham_count --sm-kernel fast|ref`.
- The 17-slot build used for n = 77 still uses the original routines, as planned.

**Checks**
- **Exhaustive comparison in C:** the new routines agree with the originals on every valid key of up to 8 slots (6.7 million keys), every key of up to 6 slots with all 13 labels (12 million), and 20 million random keys of 9–16 slots. There were no disagreements.
- **Step by step:** the DP tables are identical at every step, by checksum, for n = 34 and 45 without pruning and n = 40 and 45 with it. The new test file is `tests/test_fast_kernel.py`.
- **Existing tests:** all the C-backend tests pass, including the 16- and 17-slot random-graph tests.

**Speed:** VM, 1 thread, n = 56, same count in every run:

| pruning | kernel | DP | computing new states | per candidate |
|---|---|---|---|---|
| none | ref | 15.9 s | 9.3 s | 507 ns |
| none | fast | 9.9 s | 4.5 s | 245 ns |
| drop | ref | 18.0 s | 11.6 s | 695 ns |
| drop | fast | 14.8 s | 8.9 s | 531 ns |

With pruning on, the prune test now costs about 290 ns per candidate. So I'd do the prune-test work (phase 4) before sharing work between subsets (phase 3), and the design note now says so. The microbenchmark `src/C/bench_transition.c` shows the relabelling routine going from 78–97 ns to about 30 ns per call. VM timings are noisy, so the M3 figures will be the real ones; the build command is in the file's header.

To measure on the M3, rerun the `eplus_compare` script with
`--sm-kernel ref` and with `fast`. Phase 1 results are in §6 of
`doc/fast_transition_design.md`. Nothing is committed yet; that's for
you.

Question
========
I'm running tune_params on both the m3 and m3pro. Running the full
program on the m3pro takes only 30 seconds, but on the m3, it's been
running for almost 10 minutes and still hasn't finished. I'm trying to
track down why n=58 takes 9 seconds on the m3pro and 56 seconds on the
m3.

Answer
======
I can't measure the M3 from here, but the logs we already have narrow it down. On Dec 5 the M3 was as fast per core as the M3 Pro, so a 6× gap at n = 58 means either fewer threads or a slower machine today, not a slower DP.

**What the existing n = 58 logs show** (same ordering, about 110M outputs written):

| run | threads | DP time | total worker time ÷ candidates |
|---|---|---|---|
| M3 Pro (`m3pro_58-67_edge.txt`) | 6 | 11.3 s | 333 ns per core |
| M3, Dec 5 (`eplus_runs/ours58_drop_t1.txt`) | 1 | 50.9 s | 355 ns per core |
| M3, Dec 5 (`eplus_runs/ours58_drop_tall.txt`) | 4 | 22.2 s | 509 ns per core |

- **Per-core speed is the same on both machines** (333 vs 355 ns).
- **Your 56 s is almost exactly the 1-thread run's 51 s.** 9 s on the M3 Pro is in line with 6 threads.
- **Threads help less on the M3:** with 4 threads each core is about 1.4× slower than alone. Its four performance cores share one L2 cache, and threads may land on efficiency cores. That accounts for at most about 2.3×, not 6×.

**Most likely causes, in order:**
1. **The run used 1 thread.**
   - The header line `# ham_dp_c: SM_NTHREADS=…` in the M3 output will say, and `# machine.yaml: …` shows which config was loaded.
   - A `machine.yaml` in the current directory is picked up automatically. `eplus_runs/t1.yaml` has `SM_NTHREADS: 1`, so check whether a copy of it, or a 1-thread `machine.yaml`, is in the directory you're running from.
2. **The machine is busy or slowed down.** This would also explain `tune_params` taking 10 minutes against 30 s, since its sweeps time small kernels and are sensitive to load and clock speed. Is the 8×8 knight's-tour run still going on the M3? To check:
   - `uptime` and `top -o cpu -l 1 | head -20` for load;
   - `pmset -g | grep -i lowpower` for Low Power Mode, which cuts clock speeds sharply;
   - `pmset -g therm` for thermal throttling.

**One run to settle it.** On the M3, from the repo root:
```
uv run count 58 --verbose --instrument > m3_58_now.txt 2>&1
```
Then:
```
uv run python -m hamiltonian.claude.run_plots m3_58_now.txt data/m3pro/m3pro_58-67_edge.txt --out plots/m3_vs_m3pro
```
Send me the file, or just its header lines and the `sweep:` line the
tool prints. If the threads are right but per-core time is well above
350 ns, the machine is slowed or loaded. If it reports 1 worker, it's
the config. The `_balance` figure will also show whether some threads
are consistently slow, which would mean efficiency cores.

Question
========
A big part of the problem was that I had firefox with a lot of tabs
open (and preview also). After I quite those, the n=58 on the m3 took
12 seconds. I should remember to quit the other hogs.

Answer
======
That fits. 12 s on the M3 against 9 s on the M3 Pro is about what the hardware predicts: 4 performance cores sharing one L2 against 6, at the same per-core speed.

Some results from runs with those apps open may be off:
- **tune_params on the M3:** rerun it now. Its sweeps time small kernels, so the buffer sizes and thread count it picked under load may be wrong. Compare the new `machine.yaml` with the old one before trusting either.
- **The E+ comparison runs on the M3:** where wall time was well above CPU time (n = 56, and n = 61–63), other load probably inflated the wall times. The `cpu_s` column is less affected, so the CPU-time comparisons stand better. But some of E+'s memory pressure at n = 62–63 may have been Firefox's share of the 16 GB, not E+ alone. If you want clean numbers for the Stanford talk, rerun n = 58–63 with nothing else open.

To make this harder to miss, `ham_count` could print the system load
average and free memory at startup, and warn if the load is above
about 1 before the run starts. It's a few lines. Want me to add it?

Question
========
Yes, add that. Also could you rewrite tune_params so that its
processing is inside a `main` function so that I can add it as command
to pyproject? And the output argument is a little confusing.  It
should just point to a file. Right now, from reading the code, it
points to a file, finds its parent directory and always writes
`machine.yaml` in that directory, ignoring the name of the file
completely. Change it so that the it's really the output file (so that
if it's a directory, it should bail).

Answer
======
Both changes are in, and the design note is `doc/tune_params_and_load_check.md`.

**Load check in `ham_count`.** Every run now starts with one line like:
```
# system: load 1.84 (1 min) on 8 CPUs; memory available 5.2 of 16.0 GB (32%)
```
- **Warnings:** it adds a `# WARNING:` line if the 1-minute load average is above 1.0 before the run starts, or if under 25% of RAM is available. The warning names the three heaviest programs, by CPU or by memory, with all of a browser's processes added together.
- **Sources:** on macOS, available memory is `kern.memorystatus_level`, the figure macOS uses for memory pressure; on Linux it is `MemAvailable`.
- **Never stops a run.** `--no-load-check` turns it off; the code is in the new file `hamiltonian/claude/sysload.py`.
- **Caveat:** Firefox with many tabs will mostly show up as low available memory rather than high load. The load average also lags by about a minute.

**`tune_params`**
- **It's now a command.** Everything runs inside `main()`, and `pyproject.toml` has `tune-params = "hamiltonian.claude.tune_params:main"`. After `uv sync`, run it as `uv run tune-params …`; `python -m hamiltonian.claude.tune_params` still works. The stages and recommendations are unchanged; I only moved code.
- **`--output FILE` is now the file written.**
  - If FILE is a directory, or its directory doesn't exist, it stops with an error before any benchmark runs.
  - `--probe-only` updates FILE in place, keeping its other keys (default `./machine.yaml`).
  - `--bandwidth` still writes `bandwidth_<host>.yaml` beside FILE, as a separate file. The new `--bandwidth-output FILE` names it directly.
- **Final message:** it now prints `ham_count ... --machine-yaml FILE`. The old one said `ham_dp_c.py` would pick the values up automatically, which is only true for a `machine.yaml` in the current directory.

I tested both error cases and a full `--quick --no-probe --output
/tmp/tp_test.yaml` run in the VM. I haven't run `uv run tune-params`
itself, since that needs `uv sync` on your side. Nothing is committed
yet.

Question
========
I ran n=70 with the new code on the m3 and m3pro. The outputs are in
`data/m3pro/new_70_m3pro.txt` for the m3pro and
`data/m3/m3_70_newy.txt` For smaller n=60, the m3 was only about 30%
slower (45 seconds for m3 versus 34 for m3pro), but for 70 m3 was over
2x slower. Part of it may have been the spilling, but does that
account for it all?

Answer
======
No: spilling accounts for at most about 50 s of the 419 s gap (789 s on the M3 against 370 s on the M3 Pro). Two other causes account for most of it: the M3 has 4 workers against 6, and each M3 core runs slower as the run goes on.

**Where the 419 s goes**

| phase | M3 Pro | M3 | difference |
|---|---|---|---|
| compute (wall) | 259 s | 541 s | **282 s** |
| merge | 68 s | 153 s | 85 s |
| flush (sorting runs) | 39 s | 92 s | 53 s |

- **Compute splits into two parts.**
  - **4 workers against 6:** about 130 s. Both machines balance their workers almost perfectly (99.5% efficiency), so the M3 Pro's two extra workers are worth a straight 1.5×.
  - **Each M3 core is slower, and increasingly so:** the other ~150 s. Comparing total CPU per step across all workers, the M3 starts level with the M3 Pro (ratio 0.96–1.02 at steps 34–36). It climbs to 1.5 at the peak (steps 42–45) and stays near 1.4 to the end, even after the tables shrink back to 40–50M states. At step 35 (33M states) the ratio was 1.0. So it isn't just table size: something degrades during the run and doesn't recover.
- **Merge: spilling is only part of it.**
  - Spilling happened only at steps 43–44 on the M3 (6.8 GB) and step 43 on the M3 Pro (3.5 GB). The extra merge time there is about 48 s.
  - At steps 41–42 the M3 didn't spill, yet its merges were 2.8–3.5× slower. Those steps were predicted to need up to 12 GB (`pred_peak`), while the M3's resident memory stayed at 7.4 GB.

**Likely causes.** Both need confirming.
1. **Memory pressure below our spill threshold.** At the start the M3 had only 7.4 GB of its 16 GB available. Our memory budget is 12 GB, because it's computed from total RAM, not available RAM. So at the large steps macOS was compressing our pages rather than our code spilling them in an orderly way. That slows the merge, and the compute too, since workers read the input table and fill buffers through compressed memory. It would also explain why the slowdown lingers: compressed pages from the peak stay compressed. The load check also flagged a load of 2.18 at the start.
2. **Thermal throttling of the M3 iMac** under a 13-minute all-core run would show the same pattern: a per-core slowdown that rises with time and doesn't recover.

**How to tell them apart.** On the M3, close everything else, then run `pmset -g therm` and `sudo powermetrics --samplers cpu_power -i 10000 -n 60 > m3_power.txt` in another terminal during an n = 70 run. Falling P-core frequency in that log means heat. Steady frequency with the slowdown still there means memory.

**A fix for cause 1** that is worth making either way: compute the
merge budget from memory available at the start, as the new load check
already reads it, rather than total RAM minus 4 GB. Then the M3 would
spill in an orderly way to SSD instead of being squeezed by
macOS. Should I write that up?

Question
========
In `data/m3` you can find `m3_power.txt` and `m3_70_newz.txt` I quit
most everything except for claude and emacs. And now the n=70 run is
even slower.

Answer
======
The power log points to throttling, not memory. Something else was also competing for the chip: the load line at the start shows `IDriveDaemon 84%`, so the IDrive backup was running throughout.

**What `m3_power.txt` shows** (every 40 s, from 10:04, sampled every 10 s):

| time | P-cluster frequency | E-cluster busy | CPU power |
|---|---|---|---|
| 10:04:06 | 3500 MHz | 64% | 13.9 W |
| 10:04:46 | 2930 MHz | 23% | 9.7 W |
| 10:06:06 | 2524 MHz | 80% | 8.2 W |
| 10:07:26 | 2329 MHz | 97% | 8.2 W |
| 10:10:46 | 2215 MHz | 99% | 7.6 W |
| 10:12:47 | 2158 MHz | 100% | 7.5 W |

- **The performance cores are capped.** They start near full speed (31% of the first sample at 4.06 GHz) and within about two minutes settle at 2.2–2.7 GHz. Total CPU power falls from 13.9 W to about 7.5 W and stays there. That looks like the iMac's sustained power or thermal limit. This log has only power and frequency, so I can't say which of the two.
- **This explains the per-core slowdown from the n = 70 comparison.** Frequency dropping to about 2.4 GHz from roughly 3.5–4 GHz is a 1.4–1.6× slowdown. It matches the per-core ratio against the M3 Pro: 1.0 at the start of the run, rising to about 1.5, and never recovering even when the tables shrink.
- **The backup made it worse.** The efficiency cores, where background work like IDrive runs, were 75–100% busy throughout. They draw from the same chip-wide power budget, so whatever IDrive uses comes out of the performance cores. That's probably why this run (817 s) was slower than yesterday's (789 s), despite fewer apps open.

**What follows**
- **Pause IDrive** (or any backup or indexing) during timing runs. The new load check caught it; heed it when it names something.
- **The iMac can't sustain all-core speed.** At n = 58–60, where a run lasts well under a minute, most of it runs before the clocks drop, which is why the M3 was only about 30% slower there. Long runs will always see roughly 2.2–2.7 GHz on this machine. For timing tables in the paper or talk, use the M3 Pro or the Linux box, or report the M3's sustained clock alongside its times.
- **Memory pressure is now a secondary cause.** Available memory was 8.2 GB at the start against a 12 GB budget, so it may still add some merge time at the peak steps. I'd still make the merge budget follow available memory, but it won't fix the M3 gap.
- **Next power log:** `sudo powermetrics --samplers cpu_power,thermal -i 10000` adds the thermal-pressure level, which would show whether it's heat or a power limit.

One useful consequence: on a power-limited machine, time tracks energy
per output. So the remaining kernel phases, which cut instructions per
candidate, will help the M3 more than the fan-cooled machines.

Question
========
That's strange about iDrive. Its backups are scheduled at 19:00 and
01:00, so it should have been quiescent.

Answer
======
The load line shows IDrive only at the start of the run. The power log shows the efficiency cores 75–100% busy for the rest of it, but it doesn't say which process was busy, so IDrive is likely but not proven for the whole run.

Ways it could be active outside the scheduled times:
- **Continuous backup.** IDrive for Mac has a "Continuous Data Protection" option that backs up changed files every few minutes, independent of the schedule. If it's on and the repo or the home folder is in the backup set, each run triggers it. A run writes logs, the compiled C library cache and the `uv` cache, and some runs also write larger output or plot files. Spill files are deleted as soon as they're created, so IDrive can't back them up, but macOS still reports the writes to apps watching for changes.
- **Catch-up after a missed backup.** If the Mac was asleep at 01:00, IDrive may run that backup at the next wake or login.
- **Scanning or upkeep.** Backup clients periodically rescan the backup set to find changes and verify the remote copy. On a large home folder that's CPU-heavy.

To find out:
- **What it's doing:** the IDrive app's Logs, or its activity view, for around 10:00 today.
- **Which files it touches:** `sudo fs_usage -w -f filesys IDriveDaemon | head -50` while it's active.
- **Whether it's busy during a run:** `top -l 0 -s 30 -o cpu -stats pid,command,cpu -n 5 > m3_top.txt` alongside the next timing run. Unlike the 1-minute snapshot at the start, it records the busiest processes every 30 s.
- **Workaround:** if continuous protection is on, exclude the repo (or `data/` and the build-cache directory), or pause IDrive during long runs.

Either way it's a secondary factor. Even an idle M3 settles at about
2.2–2.7 GHz on long all-core runs, and that throttling accounts for
most of the gap to the M3 Pro.

Question
========
Work on your fix for cause 1. First write up a design, and then do
it. Also, I'm going to move all of the design docs into a subdirectory
of doc called `Designs`. So use that subdirectory in the future.

Answer
======
The fix is in, and every test I ran passes. The sort–merge backend now plans its memory budget (the limit it plans each step's memory and spilling against) from the memory available when the DP starts, not from total RAM. Counts are unchanged. The design note is `doc/Designs/memory_budget_design.md`; I'll put future design notes in `doc/Designs` too.

**The rule**
- The budget is available memory minus a margin. The margin is 10% of available, but at least 0.5 GB and at most 4 GB.
- The budget is never more than total RAM minus 1 GB, and never less than 1 GB.
- It is passed to the C code through the existing RAM value, so there's no C change. The spill limit, the merge plan, the worker buffer size and the default CRT snapshot size all follow from it.
- `--mem-reserve-gb` still applies on top. An explicit `ram_bytes`, as the tests use, is honoured as before.
- `--memory-budget total` gives the old behaviour.

I changed the margin rule from my first draft (the design note records this):
- **The 4 GB cap on the margin** keeps the 768 GB machine's budget near where it was: about 736 GB with 740 GB available, against 764 GB before.
- **No second 4 GB OS reserve.** Available memory already excludes the OS and other programs. Under the old rule the 3.8 GB VM had a budget of zero and spilled every run.

For the M3 with 7.4 GB available, the budget is now 6.7 GB instead of 12 GB, so the peak steps should spill to SSD in orderly runs instead of being compressed by macOS. Each run reports this at the start:
```
# memory budget: 16.0 GB total, 7.4 GB available at start -> planning with 6.7 GB (--memory-budget available)
```

**Checks**
- **New tests** (`tests/test_memory_budget.py`) cover the arithmetic: the M3 example, the clamps and cap, the fallback when available memory is unknown, and a bad option value. They also check that a real n = 40 run with each setting reports the budget and gets the right count.
- **Existing tests:** the sort–merge tests (`test_sm_merge`, `test_worker_cap`, `test_sm_crt`), `test_fast_kernel`, `test_hamiltonian` and `test_dp_correctness` all pass.
- **Side effect:** in the VM the C tests now run about 3× faster, because they no longer spill everything.

**Limits.** Available memory is measured once, so programs that grow during the run aren't tracked. Re-checking it at every step is a possible follow-up. The note also flags something to watch in the next M3 run: at the largest steps the merge plan's predicted peak can exceed the budget (17.4 GB against 12 at step 43), and a smaller budget makes that more frequent.

To check the effect, rerun n = 70 on the M3 with nothing else
open. The `[inst]` lines should show more spilling at steps 41–44, and
the merge times should fall to roughly the thread-count ratio of the
M3 Pro's instead of 3×.

Question
========
In `data/linux_data/bigrun.txt` is a new run for n=60 through 76 on
the linux machine. We should update the run times in the paper and the
talk slides.

Answer
======
I've updated the run times in the paper and the engineering talk to the new Linux run, and both compile. All 17 counts from `bigrun.txt` (n = 60–76) match b071983, and no step spilled to SSD. The other talk (`counting_hamiltonian.tex`) has no run times, so it needed nothing.

**Paper (`hampath_paper_full.tex`)**
- **Table 6:** the Linux column for n = 60–76 now has the new times. The three Linux times not in this run (n = 58, 59, 77) are marked * as coming from the earlier build, with a footnote, and the caption says so. The M3 Pro column is unchanged and is also labelled as the earlier build.
- **Text after the table:**
  - n = 74 now reads 309 s before the fast kernel and 200 s now.
  - The new speed-ups: 1.15× at n = 60, 1.36× at n = 61, 1.40–1.57× for n = 62–76, and 572 → 392 s at n = 75.
  - How the fast kernel was checked: it agrees with the old code on every key of up to eight slots and on 20 million random keys, the per-step tables agree for n ≤ 45, and all counts agree.
  - The run conditions: the machine was shared (1-minute load about 6 at start), with 321 of 756 GB available, giving a 312 GB budget.
  - The laptop-versus-Linux ratios (3× and so on) are now stated as being for the earlier build on both machines. The M3 Pro hasn't been rerun with the new code.
- **The n = 75 and n = 76 paragraphs** each gain the current-code time: 392 s and 742 s.

**Talk (`engineering_hamiltonian.tex`, "Sort–Merge Results" slide)**
- The times for n = 61–76 are the new ones; n = 77 (2784 s) is marked as the earlier build.
- The footnote and the "Scale" bullets are updated. The peak state counts on the slide were stale: they are now 2–3.6·10⁸ at width 14, and 9.1·10⁸ / 1.3·10⁹ at n = 75 / 76. The slide also notes that no step spilled to SSD.
- My first edit overflowed the slide. I shortened it, and the rendered page now fits.
- `engineering_hamiltonian_notes.md` now says where the times come from.

Two caveats:
- The run was on a shared machine. The load check warned at the start: another user's `utlz` process was at 91% of one core, out of 64. The effect on these times should be small, but they are upper bounds.
- The n = 77 time still comes from the earlier build. If you rerun n = 77 with the current code, I can replace the last starred entries.

I built both PDFs in my scratch copy with the Chinese-character
package stubbed out. Nothing in your repo is committed yet.

Question
========
I've updated the run times in the paper and the engineering talk to the new Linux run, and both compile. All 17 counts from `bigrun.txt` (n = 60–76) match b071983, and no step spilled to SSD. The other talk (`counting_hamiltonian.tex`) has no run times, so it needed nothing.

**Paper (`hampath_paper_full.tex`)**
- **Table 6:** the Linux column for n = 60–76 now has the new times. The three Linux times not in this run (n = 58, 59, 77) are marked * as coming from the earlier build, with a footnote, and the caption says so. The M3 Pro column is unchanged and is also labelled as the earlier build.
- **Text after the table:**
  - n = 74 now reads 309 s before the fast kernel and 200 s now.
  - The new speed-ups: 1.15× at n = 60, 1.36× at n = 61, 1.40–1.57× for n = 62–76, and 572 → 392 s at n = 75.
  - How the fast kernel was checked: it agrees with the old code on every key of up to eight slots and on 20 million random keys, the per-step tables agree for n ≤ 45, and all counts agree.
  - The run conditions: the machine was shared (1-minute load about 6 at start), with 321 of 756 GB available, giving a 312 GB budget.
  - The laptop-versus-Linux ratios (3× and so on) are now stated as being for the earlier build on both machines. The M3 Pro hasn't been rerun with the new code.
- **The n = 75 and n = 76 paragraphs** each gain the current-code time: 392 s and 742 s.

**Talk (`engineering_hamiltonian.tex`, "Sort–Merge Results" slide)**
- The times for n = 61–76 are the new ones; n = 77 (2784 s) is marked as the earlier build.
- The footnote and the "Scale" bullets are updated. The peak state counts on the slide were stale: they are now 2–3.6·10⁸ at width 14, and 9.1·10⁸ / 1.3·10⁹ at n = 75 / 76. The slide also notes that no step spilled to SSD.
- My first edit overflowed the slide. I shortened it, and the rendered page now fits.
- `engineering_hamiltonian_notes.md` now says where the times come from.

Two caveats:
- The run was on a shared machine. The load check warned at the start: another user's `utlz` process was at 91% of one core, out of 64. The effect on these times should be small, but they are upper bounds.
- The n = 77 time still comes from the earlier build. If you rerun n = 77 with the current code, I can replace the last starred entries.

I built both PDFs in my scratch copy with the Chinese-character
package stubbed out. Nothing in your repo is committed yet.

Question
========
I will also rerun these on the m2pro machine. Even though that has a
slower processor than the m3 and m3pro, it has 32GB of RAM so ends up
running faster than those on the large n runs.

Answer
======
It may not be only the RAM. If it's the 12-core M2 Pro, it has 8 performance cores against the M3 Pro's 6 and the M3's 4. At n = 70 we saw the workers on both newer machines kept almost perfectly balanced, so DP time is close to total work divided by performance cores. Two more cores can offset slower cores, and a laptop with a fan should also hold its clock better than the iMac. The 32 GB matters most at n ≥ 74. At n = 76 the largest table alone is about 20 GB (1.27·10⁹ states × 16 bytes). On the 18 GB and 16 GB machines that means spilling to SSD, or macOS compressing memory, at the peak steps; 32 GB should hold more of it in RAM.

To make the M2 Pro runs comparable with the others:
1. **Tune first:** `uv run tune-params --output config/m2pro.yaml`, with Firefox and backups closed, then pass `--machine-yaml config/m2pro.yaml` to each run.
2. **Use `--verbose --instrument`**, so `run_plots` can break each step into compute, flush and merge. It can then compare per-core speed and spilling with the M3 Pro and Linux runs.
3. **Check the header lines** in each log. The load line should show no warning. The memory budget line should say how much of the 32 GB was available; if it's well under 32 GB, something else is holding memory.

When the log is in `data/`, I'll check the counts against b071983. I
can then add an M2 Pro column to Table 6, which would also replace the
current M3 Pro column's earlier-build times with a same-build
comparison against Linux.

Question
========
I'd like to give a talk in which I try to motivate looking at
pathwidth starting with the DAG whose nodes are "pointed sets" - pairs
(S,v) where S is a subset of [1,...,n] and v is an element of S. The
directed edge goes from (S,v) to (S union {w}, w), where (v,w) is an
edge of the original graph and w not in S. If we put a source node
with edges to all nodes of the form ({v},v) and a sink node with edges
from all of the nodes of the form ([n],v) then there is a 1-1
correspondence between directed hamiltonian paths in G and source to
sink paths in the DAG (that's why we have to divide by 2 at the
end). Whenever we have a DAG with a unique source and unique sink, we
can count the number of source to sink paths by first making a
topological order of the graph, and then propagating counts.  If one
looks at that, one can ask for a topological order that needs the
smallest "working set" - the set of vertices so far that are connected
to a vertex further along in the order. As before, I spoke of live
vertices - ones that actually have a path to the sink. As you pointed
out, to do that completely is too hard, since it essentially requires
one to determine if there's a Hamiltonian path. However I think that
using minimal pathwidth can be motivated by looking for an order that
allows us cheap rejection of nodes (i.e. nodes that are not live).  As
a secondary improvement, is the Zhao Hui Du pruning, which, I think,
is a short look ahead. Can you organize a talk around those ideas?

Answer
======
I've organized the talk around your ideas, with one twist: the reason for leaving the pointed-set DAG turns out to make the pathwidth motivation sharper. The outline is in `doc/Papers/pointed_set_talk_outline.md` (attached), about 50 minutes, with time and main message for each part.

**The observation that drives the talk.** In the pointed-set DAG, two live nodes with different S never have the same set of completions, because their completions use different vertex sets. So that DAG can't be shrunk by merging nodes with equal futures, except among nodes with the same S. The only saving left is rejecting dead nodes, and deciding liveness exactly is as hard as the original problem. That makes the jump to a different formulation necessary rather than just clever.

**How pathwidth follows from "cheap rejection".** Process the vertices of G in an order σ, deciding each edge when its later endpoint arrives:
- A vertex whose neighbours have all been processed is **closed**. Its degree can't change any more, so it can be checked exactly in constant time and then forgotten.
- The processed vertices that aren't yet closed form the frontier. That is exactly what must be remembered, and the future of a partial solution depends only on the frontier pattern, so partial solutions with the same pattern merge.
- The largest frontier over the run is the vertex separation of σ, and its minimum over σ is the pathwidth. So the minimum-pathwidth order is the one that lets every vertex be checked and forgotten as early as possible.
- It's also the same "working set" idea, applied to G instead of to the DAG.

**Du's pruning** comes in as you suggested, as a short look-ahead. Frontier states can still be dead before any vertex closes. Du's connectivity and forced-endpoint tests are necessary conditions on the unprocessed part, so they're a cheap relaxation of exact liveness. At n = 61 they give 4.8× fewer peak states and a 4.2× speed-up.

**The parts:**
0. The problem
1. Counting paths in a DAG, and the working set
2. The pointed-set DAG, as Held–Karp
3. Live and dead nodes, with the observation above
4. Orders on G, and pathwidth
5. Du's pruning as look-ahead
6. Choosing among optimal orders: the Kobayashi DAG, and the E+ mirror-image aside
7. Results and open questions

The outline also lists six figures to draw, which existing slides can be reused, and claims to state carefully:
- the bijection is with directed paths, which is why the factor 2 needs n ≥ 2;
- NP-completeness is for general graphs;
- pathwidth bounds the exponent, not the constant (state counts still vary 1.4–3× among optimal orders);
- Du's tests are a relaxation and can be net negative at small n.

Shall I write the Beamer file with speaker notes next?

Question
========
Yes. Write the Beamer file and speaker notes.

Answer
======
The talk is written and both PDFs build: `pointed_set_talk.pdf` (29 slides) and `pointed_set_talk_notes.pdf`, both attached. The source is `doc/Papers/pointed_set_talk.tex`. I've added it to the Makefile's talk and notes lists, so `make pointed_set_talk.pdf pointed_set_talk_notes.pdf` builds both. The attached copies were built in the VM, which has no Chinese font package, so Du's characters are left out there; your Mac build will include them.

It follows the outline. Each part has a speaker note with its time and main message, and the first note gives the timing for the whole talk (about 50 minutes) and what to cut if short.

The figures are all TikZ, so no image files are needed:
- the pointed-set DAG for the path a–b–c, with its dead nodes greyed out;
- a small DAG with the working set marked at one step;
- the closed / frontier / unprocessed picture on a ladder;
- the n = 61 states-per-step curves with and without Du's tests.

One change from the outline: the merging slide (16) now has a small example where two different partial forests, A and B, have the same frontier pattern. They become one state with count 2, while a third forest, C, is rejected by the closed-vertex test. On the ladder graph from slide 14 I couldn't find two forests that merge.

Numbers worth knowing before you give it:
- **Slide 19, n = 61 peak states:** these use the edge-count ordering. Without pruning the peak is 9.6·10⁷ (M3 run), with pruning 5.5·10⁷ (64-core run), only 1.75× apart. The 4.8× on slide 23 is with the work-model ordering. The note to slide 19 says so: how much Du's tests help depends on the ordering.
- **Slide 23:** the 4.8× fewer peak states, 4.3× fewer total states and 4.2× faster are from the earlier build on the M3 Pro, with the same ordering in both runs.
- **Slide 26:** the times are from the 14 December run, and n = 77 is starred as the earlier build.
- **Slide 9:** I didn't claim a lower bound on the working set over all topological orders. It says only that every order creates all the reachable nodes, so the number of nodes is the real problem.
- **The references slide** is a plain list, like your other talks; the
  full entries are in `square_sum.bib`.
  
Question
========
So Zhao Hui Du's pruning idea is essentially a lookahead by 1. Is
there anything to be gained by looking ahead by more than 1? The work
would go up exponentially in the size of the lookahead, but perhaps
there's some more intelligent dynamic lookahead. It's not clear if it
would be worth it, even in the specific case of the square sum graphs.

Answer
======
Two clarifications change the answer. Du's tests aren't really a lookahead by one step. And a literal k-step lookahead can't beat the DP itself. Stronger tests can still pay, though, and there is a cheap experiment that bounds how much any of them could gain.

**Du's tests are relaxations, not a short lookahead.**
- (D) is local: it checks each vertex's remaining degree against the degree it still needs.
- (C) is global: it asks whether the whole unprocessed graph, together with the frontier chains, is connected.
- Both are necessary conditions for the real question: can the boundary pattern be completed to a Hamiltonian path in the remaining graph?
- So "look further ahead" really means "use a tighter relaxation of that completion problem".

**Why simulating k more steps doesn't help.** Expanding a state's next k steps to see whether all its descendants die is exactly the work the DP does in those steps anyway, with one disadvantage: inside a per-state lookahead, descendants of different states don't merge, while in the DP they do. The only saving would be the storage and sorting of dead states in the meantime. So depth-k simulation is dominated by the DP itself.

**What could pay: stronger tests, made cheap per state.** Most of the remaining graph is fixed within a step; only the frontier pattern varies from state to state. So the expensive part of a test can be computed once per step, leaving bit operations or a table lookup per state.
1. **Cut-vertex tests.** Removing one vertex x from a graph with a Hamiltonian path leaves at most 2 components. With the frontier's path ends and chain links added, this generalises Du's connectivity test, which is the case with no vertex removed. The cut vertices of the unprocessed graph and the frontier vertices attached to each piece can be computed once per step, so the per-state check is a few mask operations. Sets of two removed vertices are possible, at quadratic cost per step.
2. **Degree-constrained subgraph test.** Drop the "connected" and "no cycles" requirements. What remains is: does the remaining graph have a subgraph in which each vertex has the degree it still needs (2, or 1 for at most two path ends)? That is an f-factor problem, solvable in polynomial time by reduction to matching. It catches obstructions that Du's vertex-by-vertex test (D) misses, such as a set of unprocessed vertices that together have too few neighbours. It is too slow to run per state as it stands, but it may be precomputable for the vertices leaving soon.
3. **Windowed exact lookahead, by table.** Take the frontier vertices that will be eliminated within the next k steps, and the next k vertices of σ. All of their remaining degree must come from a small known set of edges. Once per step, enumerate which patterns of those few slots can be completed within the window. Ignoring the pairing makes it a relaxation, so it stays sound. Then each state needs one table lookup indexed by its window slots. This is the "dynamic" version you're describing: the cost grows exponentially in the window per step, not per state, and the window can be chosen per step.

Separately, any expensive test should run on deduplicated states, after the merge, not on every candidate in the workers. The final deduplication is 1.4–2.7×, so the test gets that much cheaper, at the cost of storing a few more dead contributions until the merge.

**Is it worth it? Measure the headroom first.** For n up to about 50, compute exactly which states are live:
- run the DP forward and keep every step's states;
- sweep backward, marking a state live if any of its successors is live.

For each step this gives the number of states, the number still dead after Du's tests, and how many steps those dead states survive. That bounds the gain from any further pruning: total states over total live states. It also tells which test to try. If the surviving dead states die within a step or two, each costs little and the headroom is small. If they survive many steps and spawn large subtrees, a stronger test could pay. Classifying them by which of tests 1–3 would have caught them estimates each test's yield before any of it is built. The forward-and-backward pass is the same join as the meet-in-the-middle idea from the E+ discussion.

I honestly can't say yet whether it's worth it for the square-sum
graphs. Du's tests already drop 12–21% of contributions per step, and
at small n they cost more than they save, so any new test must be
cheaper per state or run after deduplication. The headroom measurement
would settle it cheaply. Shall I write the design note for it in
`doc/Designs`?

Question
========
Write a design note. Right now I think that we have the square sum
graphs well in hand. More difficult graphs are things like the nxn
knight's tour.

Answer
======
Fixed: run `make pointed_set_talk.pdf` again; the fix is already in your copy of the file.

The cause was the Chinese-name macro. I had defined `\zh` inside the argument of `\IfFileExists`, and TeX doesn't allow the `#1` of a macro definition inside another command's argument. It only failed on your Mac because the VM doesn't have the `CJKutf8` package, so its build never took the branch containing `#1`. The test now just sets a flag, and `\zh` is defined outside it.

Checks in the VM:
- Without `CJKutf8`, the talk builds as before (29 pages).
- With a dummy `CJKutf8.sty`, the old error is gone. It only stops at the Chinese characters themselves, because the dummy has no Chinese font; your real `CJKutf8` does.

The design note you asked for is `doc/Designs/liveness_headroom_design.md`, attached, written with knight graphs as the main target and the square-sum graphs as a control. Its plan is to measure, before building anything, how much a stronger test could possibly gain:
1. **Measure first.** For small boards, compute exactly which states can still be completed: run the DP forward, then sweep backward. That gives, per step, how many states survive Du's tests but are dead, how long they last, and how much work they cause. The total is an upper bound on what any further pruning can save. Cheap Python prototype first, on knight 5×5 and 6×6 and G_30/G_40, then the C kernel for 6×6, strips and G_50.
2. **Candidate tests,** each first scored against exact liveness, and none allowed to reject a live state:
   - **Cut sets:** removing any set X of remaining vertices must leave at most |X| + 1 pieces. Du's connectivity test is the case of no vertex removed.
   - **Colour balance, for knight graphs:** every remaining edge joins black to white. So the remaining degree needed on each colour, adjusted for the 2 − f path ends still unplaced (f = ends already fixed), must balance: |D| ≤ 2 − f and D ≡ f (mod 2). It costs two bit counts per state, and Du's tests don't see it.
   - **Degree-constrained subgraph (f-factor) test:** the exact degree condition, solvable by matching or flow but too slow per state. It's only used to measure how much a local version could catch.
   - **Window tables:** the "intelligent lookahead". Once per step, enumerate which patterns of the slots leaving in the next few steps are still feasible; each state then needs one table lookup. The cost grows exponentially in the window, but per step, not per state.
3. **How they'd be deployed:** cheap tests on every candidate in the workers, expensive ones only on the deduplicated states after the merge. Each test is enabled per step only when its measured yield on a sample pays for its cost.

The knight section also records:
- **Widths:** 8×8 needs width 16, so it fits the 17-slot key build; 9×9 and larger would need a wider key.
- **Reference counts** to validate against: 864, 3,318,960, 82,787,609,160 (which our earlier 7×7 run matches) and 9,795,914,085,489,952 for 8×8.
- **A baseline to run first:** knight 6×6 and 7×7 with and without
  Du's tests.
  
Question
========
The slides for the talk are good. One minor point - we managed to
improve Kobayashi's algorithm. Recall that his algorithm just gave a
test if the pathwidth was <= k. We (mostly you) improved it greatly by
using Dijkstra and seeing that we could actually encode most of the
minimal pathwidth orders that we could then optimize over. That's the
essential contents of the other paper/talk. So you should just add a
short comment about the improvement of the algorithm inspired by
Kobayashi.

Answer
======
I've added the improvement to slide 24, and the slides still build (29 pages, nothing overflowing). The slide now reads:
- Kobayashi's relevant-set DP (2015) only decides whether pw ≤ k.
- **Our improvement:** a step's cost doesn't depend on k, so the pathwidth is a min-bottleneck path in the DAG of vertex sets. One Dijkstra-style search finds it, without supplying k.
- Keeping the whole optimal layer gives a DAG whose source-to-sink paths are pw-optimal orders.
- The secondary-cost optimisation over that DAG, and the caveat that it is a strict subfamily of the optimal orders, stay as before.

The speaker note now has one sentence for this, and points to the pathwidth paper and talk for the details.

While checking this I also corrected a number. The slide had said "≥
10²⁶ optimal orders for n = 75", which I can't support. The Kobayashi
slide in your counting talk gives 1.6·10²⁶ for n = 57 and 2.2·10³³ for
n = 61, so the slide now cites the n = 61 figure.

Question
========
The audience of the talk might not be familiar with pathwidth or
treewidth. The reference to them needn't be long. Something like:
Robertson and Seymour gave a description of a graph which showed how
pathlike (pathwidth) or treelike (treewidth) the graph was by covering
the nodes by subsets (bags). You needn't use exatctly that, but, since
we've gone through the trouble of being very explicit about the
meaning of vertex separation (which, I think, historically predates
Robertson and Seymour), the fact that Kinnersley proved that vertex
separation was the same as pathwidth unifies things.

Answer
======
I've added a one-slide introduction to pathwidth and treewidth, right after the vertex-separation slide. The talk is now 30 slides, and both PDFs still build with nothing overflowing.

**The new slide 18, "Pathwidth and Treewidth in One Slide":**
- Robertson and Seymour (Graph Minors I and II) measure how path-like or tree-like a graph is by covering its vertices with bags.
- **Path decomposition:** bags in a row, every edge inside some bag, and the bags containing a vertex consecutive. The width is the largest bag size minus one, and pw(G) is the least width.
- **Tree decomposition:** the same with the bags on a tree, so treewidth is never larger than pathwidth.
- **The link to the talk:** from an order σ, bag k is the frontier just before step k plus the vertex being introduced. That gives a path decomposition of width vs(σ), and Kinnersley (1992) shows the best widths agree.
- **A small picture:** the bags for the ladder of slide 14, width 2.
- **One closing line:** vertex separation, from linear layouts (Lengauer 1981, pebbling and VLSI), is the older notion, and Kinnersley's theorem unifies the two.

The speaker note gives it 1.5 minutes. It adds that the bag-equals-frontier-plus-one picture is why the code needs pw + 1 slots during a step, and that treewidth is smaller for G_n, which links to the open question.

**Other changes:**
- The vertex-separation slide now points forward to the new slide.
- I added Robertson–Seymour (Graph Minors I, II) and Lengauer (1981) to the references slide.
- Every "slide N" reference after the insertion is renumbered.
- The timing plan is adjusted: Part IV goes from 12 to 13.5 minutes and Part VI from 4 to 3, about 51 minutes in total.

**To check:** I gave Lengauer's 1981 paper on pebbling and graph
separation as an example of the earlier vertex-separation literature
from memory, without looking it up. Please check it before the talk.

Question
========
I just glanced at the Lengauer reference. That is exactly relevant. In
fact his pebbling of a DAG is essentially the problem that we
outline - the vertex order gives the pebbling.

Answer
======
That makes his paper a better citation than the passing mention I gave it. The working set on slide 5 is exactly the pebble count in the black pebble game on the DAG, under one restriction. In that game you may place a pebble on a node once all its predecessors carry pebbles, and remove a pebble at any time. Computing each node once, in a topological order, and keeping its count until its last successor is done, never recomputes anything. That uses the working set plus one pebble, for the node being computed. So the least working set over topological orders is the fewest pebbles needed without recomputation.

The general game also allows recomputation: a node can be pebbled again after its pebble is removed. That trades time for space. Counting paths allows it too, since a count can simply be recomputed, at a cost in time. So slide 9's "every order creates all the nodes and uses every edge once" is the case without recomputation. It is the right case for us, because time is already the binding cost.

I'd change two places, plus a line of speaker notes for each:
- **Slide 5 (the working set):** add one line saying that this is the black pebble game played without recomputation, and that Lengauer (1981) relates pebbling to vertex separation. The same notion then appears at both levels of the talk: pebbling the DAG of states, and vertex separation of G.
- **Slide 18 (pathwidth and treewidth):** reword the closing line, so that it says vertex separation comes from linear layouts and pebbling.

I've only seen his title, not the paper itself, so I'd keep the slides to the pebble-game facts above and cite him for the connection. If you'd like his specific theorem on the slide, tell me what it says and I'll phrase it.

Shall I make these edits to the slides?

Question
========
His paper is in `literature/BF00264496.pdf`

Answer
======
I read the paper (Acta Informatica 16, 1981, pp. 465–475) and tied it into the talk. It's an even closer fit than "relevant": the pebbling order in his game is exactly the processing order σ in ours, so his cut is a frontier in our sense.

**What he proves**
- **The pebble game:** in the progressive black–white pebble game each node is pebbled exactly once, so there is no recomputation. White pebbles are guesses, verified later.
- **His vertex separator game:** an undirected graph's vertices are pebbled in some order. After each move the cut is the set of unpebbled vertices adjacent to pebbled ones, and the cost is the largest cut.
- **Theorem 2:** a DAG G can be pebbled progressively with K black–white pebbles exactly when his game on G_u costs at most K − 1. G_u is the undirected graph obtained by joining the immediate predecessors of every node into a clique and dropping directions. He shows both problems are NP-complete.

**Two connections to our material**
- His cut, the unpebbled vertices next to pebbled ones, is the frontier seen from the unprocessed side. That is Knuth's E+ frontier, not ours.
- He notes that reversing the order changes the cost in general, which matches our mirror-image observation about E+.

**Slide changes** (both PDFs build, 30 pages, nothing overflowing)
- **Slide 5 (the working set):** a new bullet says that computing each node once, without recomputation, is a progressive pebbling using the largest working set plus one pebbles. The speaker note states the pebble-game rules, and says recomputation could save pebbles but costs time, which for counting is already the binding cost. To fit it I dropped the "vertex separation, more on this name later" bullet.
- **Slide 18 (pathwidth and treewidth):** the closing line now says that vertex separation is the older notion. Lengauer shows that pebbling a DAG without recomputation is a vertex-separation game, and Kinnersley identifies vertex separation with pathwidth. The speaker note gives Theorem 2 precisely, as above, including his remarks on reversal and NP-completeness.
- **Slide 26 (E+ aside):** the note adds that Knuth's frontier is the cut of Lengauer's game.
- **References:** Lengauer's entry now has the page numbers.

**One caveat:** his equivalence is stated for black–white
pebbling. Our counting DP uses only black pebbles, since every count
is computed, never guessed. So the slides say only "a
vertex-separation game", not that our working set is exactly his
game's cost.

Question
========
We never produced the slides for the stanford talk. One thing that you
mentioned in the notes, is to measure cache misses.  Does mac os not
have a way to do that? If I run it on the linux machine, since I'm
sharing it with another user who's doing a lot of computation wouldn't
that obscure the right answer?

Answer
======
Yes, macOS can count cache misses. And on the shared Linux machine the counts would be your process's own, but the other user's job would inflate them, so the Mac is the better place to measure.

**On the Mac**
- **Instruments' "CPU Counters" template** reads the hardware performance counters on Apple Silicon. It runs from the command line too:
  ```
  xctrace record --template 'CPU Counters' --launch -- <command>
  ```
  You choose the events in the template. The useful ones are load and store misses in the L1 data cache, and misses in the address-translation cache (TLB). The full event list for each chip is in `/usr/share/kpep/<chip>.plist`. Apple documents only part of it, so check whether L2 or system-level cache miss events exist for the M3 before planning around them; I'm not sure they do.
- **`/usr/bin/time -l`** already gives instructions retired and cycles, as in the E+ logs. Instructions per cycle is a cheap first indicator: a program stalled on memory has low IPC.
- **For the talk's comparison,** E+ (single-threaded) against ours with 1 thread, at a few n on both sides of the crossover we saw near n = 58. Report misses per contribution, so the counts are comparable across programs and sizes. With the machine otherwise idle (no Firefox, no IDrive), that measures the cache argument directly.

**On the shared Linux machine**
- **Your counts stay yours.** `perf stat` virtualizes the counters per process (or per thread), so it never counts the other user's events.
- **But the values are distorted:**
  - The last-level cache is shared by all cores. Their job evicts your data, so your last-level misses go up. That's exactly the quantity you'd want to compare.
  - Memory bandwidth is shared too, so stall cycles and time are inflated.
  - The L1 and L2 caches are private to a core, so those miss counts are mostly clean. The exception is a hyperthread sharing your physical core with one of their threads: then even L1 and L2 are contended.
- **Mitigations,** if you must measure there:
  - pin the runs with `taskset` to cores the other job isn't using (check with `top` or `htop` first);
  - repeat each measurement a few times and look at the spread;
  - treat last-level-cache numbers as upper bounds.

  Better still, use a time when the machine is idle.

**The Stanford slides.** Right, I wrote only the outline
(`doc/Papers/stanford_talk_outline.md`), not the slides. Its material
has moved on since: the E+ crossover near n = 58, E+'s memory blow-up
on the 16 GB machine, the fast kernel, the load-balance results, and
now Lengauer and the pointed-set framing. I can write the Beamer file
and speaker notes now from the outline plus those results, reusing
slides from the other three talks, with the cache-miss slide left as a
placeholder until you've run the Mac measurement. Shall I start?

Question
========
Yes start. We can always edit them later.

Answer
======
The Stanford talk is written: 29 slides with speaker notes, attached as `stanford_talk.pdf` and `stanford_talk_notes.pdf`. The source is `doc/Papers/stanford_talk.tex`, and it's in the Makefile's talk and notes lists. One sentence in a narrow column on slide 17 runs about 4 mm into the margin; otherwise nothing overflows.

It follows the outline, about 50 minutes, with each part's time and main message in the notes:

0. **Opening:** the three ingredients (the order, the pruning, the storage) and E+ as the baseline.
1. **E+'s own language:** configs, classes and frontier. Then the lemma that our DP is E+ run backwards, with its one-line proof and the frontier-size table, and a table comparing the two designs.
2. **Du's tests:** soundness in Lean, and the n = 61 states-per-step plot.
3. **Orderings:**
   - pathwidth for each n;
   - one slide on bags, Kinnersley and Lengauer;
   - the bottleneck-search improvement to Kobayashi's algorithm and the DAG of optimal orders;
   - which side of the cut has fewer states, with numbers from the E+ runs.
4. **Memory hierarchy, the core (12 slides):**
   - a step is a map plus a reduce, and why lookups lose at scale;
   - what we tried first, then generate → sort → merge;
   - buffer sizes for the M3 Pro and Linux, taken from the actual run headers;
   - balancing by hashing, with the shard simulation;
   - memory: planning against available memory, the iMac case, and the macOS `free()` trap;
   - the bit-parallel key operations;
   - E+ versus ours on the M3, as a table and a cost-per-contribution plot;
   - the cache-miss slide, and lessons.
5. **Correctness:** CRT recovery, confirmation by a second order, and the withdrawn n = 75 value.
6. **Results, open questions** (knight's tours included), summary and references.

The E+ comparison slides (21 and 22) need care when you present them:
- Our runs there used the earlier build, before the bit-parallel kernel, which would cut our CPU time about 1.5×.
- E+'s memory column is macOS's peak footprint, which includes compressed pages.
- From n = 61 on, both programs' times are distorted by memory pressure and the iMac's power limit.
- The two "per contribution" figures don't count quite the same thing: E+ counts all its contributions, ours counts only those written after pruning. The slide says so.
- The slides state the honest conclusion. E+ wins while everything fits in memory, ours wins wall time from about n = 58, and on CPU alone E+ is ahead at n = 63.

Slide 23 (cache misses) is a placeholder. It lists the planned measurement on the M3 Pro: `xctrace` CPU counters plus `/usr/bin/time -l`, E+ against ours on 1 thread at n = 56, 58 and 60. The timing note says to skip it until the numbers exist.

Rerunning the E+ comparison on an idle machine with the current build
would replace the most caveated numbers in the talk. The M3 Pro is the
better machine for it: it has a fan, and it's the one the cache-miss
plan uses.

Question
========
In `data/linux_data/linux_new77.txt` is the latest run with the latest
code on the 64 core linux. The time is much better. Though the fact
that pw=17 means that it's using a different data structure which
might make things less efficient.

Answer
======
By my reading this run isn't faster than the best earlier n = 77 run, but your hunch about the 17-slot keys is right, and it's the main cost. The count is correct: 98,510,838,812,245,048,911, matching b071983. The CRT recovery at steps 75–76 took seconds.

**Times.** This run's DP took 3149 s. The earlier runs in `data/linux_data` are:
- `new_77_sm_new_pruned-v2.txt` (the V₂ order): 5093 s;
- the edge-count-order run (2784 s), whose time is in the paper's table.

So it's 1.6× faster than the V₂ run, and 13% slower than the earlier edge-count run, which used the same order. If the V₂ run is what you're comparing against, the improvement is real but comes from the order.

**What the 17-slot build costs.** The ordering's pathwidth is still 16 (`kpw: pw=16`). During a step the frontier holds one more vertex, so it needs 17 slots, and the code switches to the 17-slot key build (`using variant key17`). Total CPU time per candidate output, across all workers:

| run | key build | CPU per candidate | DP time |
|---|---|---|---|
| n = 75 (14 Dec) | 16-slot, fast kernel | 446 ns | 392 s |
| n = 76 (14 Dec) | 16-slot, fast kernel | 449 ns | 742 s |
| n = 77 (this run) | 17-slot | **1104 ns** | 3149 s |

Each candidate costs about 2.5× as much. Computing new states is 80% of the DP time here (2523 of 3149 s); the merge (352 s) and sorting (296 s) are small. Two reasons for the 2.5×, in likely order of size:
1. **The fast kernel isn't in the 17-slot build.** The run reports `kernel=fast`, but that build still uses the original loops. I deferred it as the last phase of the design, and the header line is misleading on this point; I'll fix the reporting.
2. **The 17-slot key is 128 bits wide.** Every slot read and write in those loops is a variable shift on a 128-bit integer, which costs several instructions with a branch on the shift amount. Each output is also packed back into 64 bits for storage, with table lookups.

**The machine was busy.** At the start the load was 9.2, and `sglang` was using about 8 cores. Only 301 of 756 GB was available. The workers still balanced at 89% efficiency, the same as the 14 December run. So the 13% against the earlier run is plausibly load, and this isn't a regression. Peak 3.6·10⁹ states, no spilling.

**What a 17-slot fast kernel would give** (estimate, not measured):
- Keep slots 0–15 in a 64-bit word, handled by the existing bit-parallel code, and treat slot 16 separately as a scalar.
- That should bring the cost per candidate close to the 16-slot figure. If it reached 450 ns, computing would fall from about 2500 s to about 1000 s, and n = 77 would take roughly 1600–1700 s.
- It matters beyond n = 77: the 8×8 knight's tour has pathwidth 16, so it also needs 17 slots and would run at this slower rate.

Should I write the design note for the 17-slot fast kernel in
`doc/Designs` and then implement it? That's phase 5 of the
fast-transition design. Meanwhile I'd leave the paper's n = 77 entry
at 2784 s, since this run is slower and was on a busier machine.

Question
========
Write the design note for the 17-slot fast kernel and then implement
it. If I want to try n=78 (or maybe higher) that would really be
necessary.

In about 2 weeks I'm going to have new big machine all to myself - an
m5pro mac mini with 24 cores and 48GB memory. I hope that things will
run really fast on that.

Also, for reference, I ran Zhao Hui Du's path4 for n=50 on my M3. The
time is here: `doc/contrib/path4_50.txt`

Answer
======
The 17-slot fast kernel is in, and every test I ran passes. The design note is `doc/Designs/key17_fast_kernel_design.md`. In the VM it makes the 17-slot build 1.9× faster, but that build is still 1.7× slower than the 16-slot one.

**What changed (`ham_dp_c.c`)**
- The bit-parallel key operations are now written once and work for both the 64-bit key (16 slots) and the 128-bit key (17 slots), so the 17-slot build actually uses the fast kernel. The `kernel=fast` line in the log is now true for both.
- New: a fast `label_max`, the operation that picks a new chain label.
- Two small tweaks avoid 128-bit multiplies inside these operations.

**Checks**
- **Self-test:** fast and reference code agree in both builds on 21 million keys each: exhaustive up to 7 slots, plus random keys of up to 16 or 17 slots.
- **Step by step:** with the 17-slot build forced, the per-step checksums are identical between fast and reference at n = 34 and 45.
- **Existing tests:** all pass, including the 17-slot random graphs checked against Held–Karp, which now run with the fast kernel.

**Speed** (VM, 1 thread, n = 56, compute time per candidate output):

| build | reference | fast |
|---|---|---|
| 16-slot | 160 ns | 59 ns |
| 17-slot | 198 ns | 103 ns |

The individual operations on the 128-bit key are now only slightly slower: canonicalising a 16-slot key takes 32 ns against 26 ns, and converting to and from the 64-bit stored form costs about 2 ns. So the remaining 1.7× is spread over all the 128-bit slot handling, with no single fix. Scaled to the Linux run, n = 77 should take about 1900–2000 s instead of 3149 s. That's an estimate; your next run will tell.

**n = 78:**
- Its pathwidth is 16 (I computed it in the VM: 61 s), so the 17-slot build is enough.
- Going by 0.9, 1.3 and 3.6·10⁹ peak states for n = 75–77, expect a largest table of several billion states, 100 GB or more. With about 300 GB free on the Linux box, some steps will spill to SSD.
- If 17-slot runs become the norm, keeping slots 0–15 in a 64-bit word and slot 16 separately should close most of the remaining gap. The 8×8 knight graph would benefit too. The design note describes this option.
- A larger n with pathwidth 17 would need 18 slots, which no longer fit the 64-bit stored key: a separate design.

**The M5 Pro Mac mini**
- **Memory is the limit, not cores.** 48 GB is less than the largest table at n = 77 alone (3.6·10⁹ states × 16 B = 58 GB), so n ≥ 77 will spill heavily. The Linux machine stays the place for n ≥ 77. For n ≤ 76, and for E+ comparisons and cache-miss measurements, a quiet machine of your own is ideal.
- **Workers should run on the performance cores only.** Each worker gets a fixed slice of every step's work, so a worker on an efficiency core makes the whole step wait. `tune-params` already picks the performance-core count; run it first and use its YAML.

**Du's `path4` at n = 50:** the count 204,853,870 matches the
b-file. It took 155 minutes on the M3, against about 1 s of DP time
for ours (0.76–1.3 s in the E+ comparison runs). The difference is
almost entirely the order: it processes the vertices n, n−1, …, 1. For
that order the frontier gets to the mid-30s at n = 50 (36 in our
frontier table, counting Knuth's extra vertex), against 9 for the
optimal one. That makes a good one-line illustration for the talks of
why the order matters more than the code.
