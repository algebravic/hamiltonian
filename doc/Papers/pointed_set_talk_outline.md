# Talk outline: From counting paths in a DAG to pathwidth

Working title: **Counting Hamiltonian paths: what to remember, and when you can reject**

About 50 minutes plus questions. For a 30-minute version, drop Part VI and shorten Part II.

## The arc in one paragraph

Counting Hamiltonian paths is counting source–sink paths in a DAG: the DAG of pointed sets (S, v). Counting paths in any DAG is easy once a topological order is fixed. The cost is the number of edges, and the memory is the *working set*: nodes already finished that still have a successor ahead. Only *live* nodes, those on some source–sink path, matter. Deciding liveness exactly is as hard as the problem itself. In the pointed-set DAG this is the whole story: live nodes with different S never share a future, so rejecting dead nodes is essentially the only saving available.

The way out is to change what a node means. Build the path's edge set by processing the vertices of G in an order σ, instead of building the path in the order it is walked. Then a vertex can be checked exactly and cheaply as soon as its last neighbour has been processed. Until then it must be remembered. The vertices that are processed but not yet checkable form the frontier, and its largest size over the run is the vertex separation of σ, i.e. the pathwidth when σ is optimal.

So minimal pathwidth is the order that makes cheap exact rejection possible as early as possible. Zhao Hui Du (杜朝晖)'s pruning then adds a short look-ahead: necessary conditions on the unprocessed part that reject some dead states before the local test can.

## Structure

| Part | Slides | Min | Main message |
|---|---|---|---|
| 0. The problem | 1–2 | 3 | The square-sum graph G_n (i ~ j iff i + j is a square). Count its Hamiltonian paths: OEIS A071983, now to n = 77, about 9.9·10¹⁹. Brute force over orderings (77! ≈ 10¹¹³) and Held–Karp (77·2⁷⁶ ≈ 6·10²⁴ states) are both hopeless. What makes it feasible is the subject of the talk. |
| I. Counting paths in a DAG | 3–5 | 6 | For a DAG with one source and one sink, take a topological order and set count(x) = Σ count(p) over the predecessors p. Cost: O(edges). Memory: at time t, the finished nodes with an edge to a node after t, the *working set*. Its maximum over t is the memory needed; it depends on the order chosen. A small example on screen. |
| II. The pointed-set DAG | 6–9 | 8 | Nodes (S, v) with v ∈ S ⊆ [n]. An edge (S, v) → (S ∪ {w}, w) for each edge vw of G with w ∉ S. Add a source joined to every ({v}, v), and a sink joined from every ([n], v). Source–sink paths correspond one-to-one to directed Hamiltonian paths, and each undirected path is counted twice (n ≥ 2), hence the division by 2. The order by \|S\| is Held–Karp (Bellman 1962; Held and Karp 1962): n·2ⁿ⁻¹ nodes, and its working set is about a whole layer: layer k has k·C(n, k) nodes, so about (n/2)·C(n, n/2) at the middle. |
| III. Live and dead nodes | 10–12 | 7 | (S, v) is *live* iff G[(V∖S) ∪ {v}] has a Hamiltonian path starting at v. Only live nodes contribute. Exact liveness is as hard as the problem: some ({v}, v) is live iff G has a Hamiltonian path, which is NP-complete for general graphs. **Key observation:** two live nodes with different S have different sets of completions, since their completions run over different vertex sets. So the DAG cannot be shrunk by merging nodes with the same future, except among nodes with the same S. In this formulation, saving means rejecting dead nodes, and that is hard. Cheap partial tests do exist (preview of Part V): the remaining graph must be connected, and at most one vertex other than v may have degree 1 in it. |
| IV. Change what a node means: orders on G | 13–19 | 12 | **The key part.** Fix an order σ of the vertices of G. Process the vertices in that order, deciding each edge when its later endpoint arrives. After k vertices a partial solution is a set of disjoint paths on the processed vertices. A processed vertex u is **closed** once all its neighbours have been processed: its degree can no longer change, so it can be checked *exactly and in O(1)* (2, or 1 for one of at most two ends) and then forgotten. The processed vertices that are not yet closed form the **frontier**. The future of a partial solution depends only on the frontier pattern (each frontier vertex bare, interior, or an end paired with another end), so partial solutions with the same pattern merge: huge savings, unlike Part III. The working set of σ on G, max over k of the frontier size, is the vertex separation of σ. Its minimum over σ is the pathwidth (Kinnersley 1992). The number of states at a step is exponential in the frontier size, not in n. **Message: a minimum-pathwidth order is the order that lets every vertex be checked, and forgotten, as soon as possible.** For G_n the pathwidth is 13 at n = 60, 14 at 61, 15 at 75 and 16 at 77, about n/5, against n for Held–Karp. The working set of the state DAG is then bounded by a function of the working set of σ on G: the same notion, one level down. The reduced ZDD of Minato and graphillion is the same state DAG after merging all nodes with equal futures. |
| V. A short look-ahead: Du's pruning | 20–23 | 8 | Frontier states can still be dead: the local test only fires when a vertex closes. Du's tests look ahead into the unprocessed part, using only the pattern and the fixed remaining graph. (C) The graph formed by the unprocessed vertices, the non-interior frontier vertices and one link per frontier chain must be connected. (D) At most two vertices may be forced to be path ends, and every unprocessed vertex needs a usable neighbour. These are necessary conditions, so dropping a failing state never changes the count. The soundness is proved (and formalised in Lean). Exact liveness would be the full look-ahead (Part III); Du's tests are a cheap relaxation of it. Effect at n = 61: 4.8× fewer peak states, 4.3× fewer states in total, 4.2× faster. At small n they cost more than they save. Knuth's Algorithm E+ (pre-fascicle 8a) uses the same frontier states without such pruning. |
| VI. Choosing among good orders | 24–26 | 4 | Many orders are optimal in width, and their state counts still differ 1.4–3×. Kobayashi's algorithm finds the pathwidth exactly in seconds, and its search yields a DAG of optimal orders (≥ 10²⁶ for n = 75). A second cost, such as the number of DP edges, can be minimised exactly over that DAG. Aside: E+ walks the same separators from the other end, and which side is cheaper depends on the graph. |
| VII. Results and open questions | 27–29 | 4 | The counts to n = 77, with Hamiltonian cycles to n = 75, and times (n = 76: 742 s on 64 cores). Open questions: cheaper and stronger liveness tests (degree-sequence or 2-factor relaxations?); treewidth DPs whose join step pays for these graphs; the growth rate of \|Ham(G_n)\|. |

## Points to state carefully

- **The bijection** is with *directed* Hamiltonian paths. The factor 2 needs n ≥ 2.
- **"NP-complete"** is for general graphs. For square-sum graphs, existence has been checked by computer far beyond the range of this talk, so the hard part is not existence for G itself. Liveness is still the hard part, because it is asked for each node, i.e. for a subgraph.
- **The key observation in III** is a property of this formulation, not of the problem. It is what forces the change of formulation in IV.
- **Pathwidth bounds the exponent, not the constant.** Among optimal orders the state counts still vary 1.4–3×. For these graphs each unit of width costs a factor of about 5–5.5 in states (empirical).
- **Du's tests are a relaxation.** They reject only some dead states. Their value depends on the step and on the order; they can be net negative for small n.
- **Bellman's 1962 paper and Held and Karp's** are the DP over subsets for the travelling salesman problem. The path-counting version is the same recurrence.

## Figures to draw

1. The pointed-set DAG for a 4-vertex path or cycle: four layers, with the source, the sink and the two directed Hamiltonian paths highlighted.
2. A topological order with the working set shaded at one time t.
3. The same graph processed in an order σ: processed vertices, frontier and closed vertices coloured, with one partial forest.
4. Two partial forests that differ inside the processed region but have the same frontier pattern, so they merge.
5. A dead frontier state that Du's test (C) rejects before any vertex closes.
6. The table of pathwidth against n for G_n, and the n = 61 states-per-step curve with and without pruning (from `run_plots`).

## Material that can be reused

- `counting_hamiltonian.tex`: G_n, the frontier table structure, the pruning slide, vertex separation, the Kobayashi DAG slide, the new-values table.
- `engineering_hamiltonian.tex`: the results slide (now with the 14 Dec 2026 times).
- `doc/Papers/stanford_talk_outline.md`: the E+ comparison and the mirror-image separator argument, for Part VI.
