# The pathwidth of the square-sum graph grows linearly (proof sketch, 2026-12-01)

G_n has vertices 1, …, n, with i ~ j iff i + j is a perfect square.

**Claim.** pw(G_n) ≥ (c − o(1))·n, with c = (1 − 1/√2)/(8√2) ≈ 0.0259.

**Status (updated 2026-12-01).** The complete proof is in `doc/Papers/pathwidth_linear.tex` (and `.pdf`), with explicit error terms O(n^{2−δ}) for any δ < 1/40. It cites only Weyl's inequality (Vaughan, *The Hardy–Littlewood Method*, Lemma 2.4) and the large sieve (Montgomery–Vaughan 1973). The final proof differs from the sketch below in two places:
- it writes 1_A·1_{A^c} = 1/4 + (antisymmetric part) − u⊗u with u = 1_A − 1/2, which reduces everything to a quadratic form whose q = 1 term vanishes;
- it handles the tails of the major arcs with an exact identity plus a Farey-spacing bound. The constant is far from the observed one: pw/n ≈ 0.18–0.23 for 50 ≤ n ≤ 75. The point is linearity.

## 1. From edge expansion to pathwidth

Let σ be any ordering, and let S be its prefix of size ⌊n/2⌋. The frontier F consists of the vertices of S that have a neighbour outside S. It has size at most pw(G_n) for an optimal σ. Each edge from S to its complement S^c has its S-end in F, and each vertex has degree at most Δ = max_x #{k : x < k² ≤ x + n} ≤ √n + 1. So

  pw(G_n) ≥ |F| ≥ e(S, S^c)/Δ.

It therefore suffices to show e(A, A^c) ≥ (c' − o(1))·n^{3/2} for **every** A ⊆ [n] with |A| = ⌊n/2⌋, where c' = (1 − 1/√2)/(8√2).

## 2. A weighted count

Let K = ⌊√(2n)⌋, and let h(s) = #{(x, y) : x ∈ A, y ∈ A^c, x + y = s}, which is supported on [2, 2n]. Then

  e(A, A^c) = Σ_{k ≤ K} h(k²) ≥ (1/(2K))·Σ_{k ≤ K} 2k·h(k²),

since 2k ≤ 2K. The weight 2k makes the squares have density about 1. Write T(θ) = Σ_{k≤K} 2k·e(k²θ), F(θ) = Σ_{x∈A} e(−xθ) and Ḡ(θ) = Σ_{y∉A, y≤n} e(−yθ). Then

  Σ_k 2k·h(k²) = ∫₀¹ F(θ)·Ḡ(θ)·T(θ) dθ.

## 3. Circle method

Take major arcs 𝔐 around a/q with q ≤ Q and |θ − a/q| ≤ Q/K², where Q → ∞ slowly (for example Q = log n).

- **Major arcs.** On the arc around a/q, T(θ) = (G(a, q)/q)·V(θ − a/q) + O(Q²), where G(a, q) = Σ_{k mod q} e(ak²/q) is the Gauss sum and V(β) = Σ_{s ≤ K²} e(sβ).
- **Minor arcs.** By Dirichlet, every θ is within 1/(qK²/Q) of some a/q with q ≤ K²/Q. Off 𝔐 we have q > Q, and then Weyl's inequality with partial summation gives |T(θ)| ≪ K²·(log K)/√Q = o(n).

The minor arcs contribute at most sup_𝔪 |T|·∫|F Ḡ| ≤ o(n)·√(|A||A^c|) = o(n²), by Cauchy–Schwarz and Parseval.

On the major arcs the contribution is (up to o(n²))

  Σ_{q ≤ Q} Σ_{(a,q)=1} (G(a, q)/q)·Σ_{x∈A, y∈A^c} e(−(x+y)a/q)
  = |A||A^c| + Σ_{2 ≤ q ≤ Q} Σ_a (G(a, q)/q)·F(a/q)·Ḡ(a/q).

## 4. The key inequality (spectral gap of the profinite part)

Write Ḡ = I − F, where I(θ) = Σ_{y ≤ n} e(−yθ), so that |I(a/q)| ≤ q for q ≥ 2. The cross terms F·I contribute O(Q³·n) = o(n²). The remaining terms are −Σ_{q≥2} Σ_a (G(a, q)/q)·F(a/q)². Two facts bound them:

- **Gauss sums:** |G(a, q)|/q ≤ 1/√2 for all q ≥ 2 and (a, q) = 1. The values are q = 2: 0; q = 3: 1/√3; q = 4: |1 + i + 1 + i|/4 = 1/√2; q ≥ 5: at most √(2/q) < 1/√2.
- **Large sieve:** Σ_{q≤Q} Σ_{(a,q)=1} |F(a/q)|² ≤ (n + Q²)·|A|. Removing the q = 1 term, |F(0)|² = |A|², leaves Σ_{2≤q≤Q} Σ_a |F(a/q)|² ≤ |A|(n − |A|) + Q²|A| = |A||A^c| + o(n²).

Hence

  Σ_k 2k·h(k²) ≥ |A||A^c| − (1/√2)·|A||A^c| − o(n²) = (1 − 1/√2)·|A||A^c| − o(n²).

With |A| = n/2 this gives e(A, A^c) ≥ (1/(2√(2n)))·(1 − 1/√2)·n²/4·(1 − o(1)) = c'·n^{3/2}·(1 − o(1)), and dividing by Δ ≤ √n + 1 gives the claim.

**Interpretation.** The factor 1 − 1/√2 is exactly the spectral gap of the profinite part of the graphop limit, α ~ s − α with s a Haar-random square. Its largest nontrivial Fourier coefficient is the Gauss sum value 1/√2 at q = 4. The archimedean part of the kernel, κ(x, y) = 1/(2√(x+y)), is bounded below on [0, 1]², and the weight 2k with K = √(2n) lower-bounds it.

## 5. Numerical checks (n = 20000)

Ratio e(A, A^c)/(μ(1 − μ)·n^{3/2}); the proof's bound is 0.1036.

| A | ratio |
|---|---|
| random half | 0.552 (= the average) |
| [1, n/2] | 0.508 |
| 1, 2 mod 4 | 0.828 |
| **0, 1 mod 4** (and 2, 3 mod 4) | **0.276**, the smallest found |
| 2, 3 mod 5 | 0.368 |
| 1 mod 3 | 0.828 |

The smallest cuts come from residue classes mod 4, where the Gauss sum attains 1/√2, as the proof predicts. The maximum degree is 140 = ⌊√(n+1)⌋.

## 6. How the constant could be improved

- **The weight.** Replacing 2k ≤ 2K by the true weight gives the archimedean kernel instead of its minimum.
- **Frontier degrees.** Dividing by Δ ≈ √n is crude, because frontier vertices usually have only a few neighbours outside S.
- **The exact profinite cut.** The minimum over A of the profinite cut appears to be attained by unions of residue classes mod 4, with ratio 1/2 of the average, not 1 − 1/√2. If that is true, the factor improves from 0.293 to 0.5.

Even then the bound would stay well below 0.2n. The upper side, an ordering with frontier ≤ c''·n for large n, is open. The kpw data suggest c'' ≈ 0.2 for n ≤ 75.

## 7. Consequence for the DP

With pw ≥ c·n, the state bound gives log S_D(pw) ~ (pw/2) log pw ≥ (c/2)·n log n·(1 + o(1)). This holds for **every** ordering, because any ordering has a step with frontier ≥ pw. Any frontier DP of this kind therefore needs work exp(Ω(n log n)), provided the tables stay a constant fraction full, as observed (E/U ≈ 0.2). That last hypothesis is empirical; the lower bound on the width is not.
