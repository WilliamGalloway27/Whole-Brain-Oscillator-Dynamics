# Project 3 — networks of coupled Stuart-Landau oscillators

Started 6 December 2026. Derivations, decisions and success criteria. Every
analytic result below was checked numerically before being written here; the
check and its worst error are given beside each one.

## Where this sits

Project 2 was one Stuart-Landau oscillator. The paper's model is thousands of
them, coupled on a graph, and everything it computes comes from one matrix:
the network Jacobian. This project builds that Jacobian and validates it
exactly on small graphs. Project 4 uses the same matrix at scale (2M × 2M,
M = regions × 40) to get functional connectivity from a Lyapunov equation, so
a mistake here would pass silently into every later result.

It also builds the paper's local graph (k-regular, pruned) and measures its
spectral gap at p_local = 0.2 and 0.8, a preview of project 5.

---

## 1. The model

    dz_j/dt = (a_j + i ω_j) z_j − |z_j|² z_j + G Σ_k C_jk (z_k − z_j) + η_j

- z_j = x_j + i y_j. x_j stands in for the BOLD signal.
- η_j: independent Gaussian noise of strength σ on each of x_j and y_j, as in
  project 2.
- **Direction convention: C_jk is the weight of the edge k → j.** Row j of C
  lists the inputs to node j. This follows directly from the equation, where
  z_k is what node j feels.
- S_j = Σ_k C_jk (row sums, i.e. in-strength). L = diag(S) − C is the graph
  Laplacian. The coupling term is then −G (L z)_j, or in code
  `G * (C @ z - S * z)`.

Source: Deco et al. (2026), *Advanced Science*, Eq. 5, read from the open-access
text (PMC13484735). The preprint's own equations are images and could not be
read as text; the Perspective presents the same model.

## 2. Linearisation about the origin

Order the real state as X = (x_1 … x_M, y_1 … y_M). Then dX/dt = J X with

    Jxx = Jyy = diag(a) − G L        Jxy = −diag(ω)        Jyx = +diag(ω)

**ω sign convention.** This is project 2's convention (single oscillator:
J = [[a, −ω], [ω, a]]). The paper writes Jxy = −Jyx = +diag(ω), the opposite
rotation sense. Flipping the sign of every ω leaves K_xx (the FC block)
exactly unchanged and flips the sign of K_xy, so FC is unaffected. We keep
project 2's convention throughout.

With G folded into C, diag(a) − G L = diag(a − S) + C, which is the paper's
form.

## 3. Exact results (test targets)

All checked numerically on 6 Dec in a scratch script; worst errors in brackets.

1. **Ring with k neighbours on each side (undirected).** Laplacian eigenvalues
   μ_m = 2k − 2 Σ_{d=1..k} cos(2π m d / N), m = 0 … N−1. [4e-15]
2. **Directed circulant, node j takes input from j+1 … j+k (mod N).**
   Eigenvectors e^{2πi m j/N}, eigenvalues λ_m = k − Σ_{d=1..k} e^{2πi m d/N},
   complex in general. [3e-14]
3. **Identical oscillators (same a and ω everywhere).** The eigenvalues of J
   are a + iω − G λ_m and their complex conjugates, where λ_m runs over the
   Laplacian's eigenvalues. Holds for undirected and directed graphs.
   [8e-15] So each mode's decay rate, a − G·Re(λ_m), comes from the graph
   alone.
4. **The uniform mode.** L·1 = 0 for any C, so λ = 0 is always an eigenvalue:
   the in-phase mode decays at exactly a, whatever G is. With identical
   oscillators, diffusive coupling cannot destabilise the origin. [7e-16]
5. **General case: J equals a finite-difference derivative of the full
   right-hand side** at the origin, with different a_j and ω_j at each node and
   a weighted, directed C. [1e-14] Passing Cᵀ instead of C changes J by 2.5 on
   the same example, so this test catches a transposed C. This is the only
   test of the five that does not need identical oscillators.
6. **Mode decay in the full nonlinear system.** Start at amplitude 1e-4 along
   Laplacian eigenvector m; the norm decays at rate a − G μ_m. Checked with a
   tight-tolerance integrator. [5e-9] The cubic term is ~1e-8 at this
   amplitude, which sets the floor.
7. **Uncoupled limit.** C = 0 reproduces project 2: K = σ²/(2|a|) I. [3e-17]
8. **Closed-form covariance: identical ω, symmetric C, a may differ per node.**
   With A = diag(a) − G L negative definite:
   K_xx = K_yy = (σ²/2)(−A)⁻¹ and K_xy = 0. [3e-15 relative] Reduces to item 7
   at C = 0. Reason: iω I commutes with A, so the rotation drops out.
9. **Different ω per node breaks item 8.** [3.7% error on a 12-node example]
   That is why project 4 needs the Lyapunov solver, not a formula.
10. **When a transposed Jacobian is invisible.** Passing Jᵀ instead of J to the
    Lyapunov solver:
    - with **symmetric C**, even with different ω per node, K_xx is **exactly
      unchanged** and K_xy flips sign exactly [0.0 and 0.0];
    - with **directed C** and different ω, K_xx changes [5.5% on a 12-node
      example].

    Consequence: the paper's local graphs are undirected (decision D2), so a
    transposed matrix would never show up in FC. **Tests that pin the
    convention must use a directed C and different ω per node.** (Project 2's
    handover said the error is invisible with identical ω and symmetric C;
    symmetric C alone is enough.)
11. **Euler-Maruyama stability on a network.** The linearised map is
    X ← (I + J dt) X, stable if and only if |1 + λ dt| < 1 for every eigenvalue
    λ of J, i.e. dt < min over λ of 2|Re λ| / |λ|². [spectral radius 0.9988 at
    0.98 × the bound, 1.0011 at 1.02 ×] Choose dt from J's spectrum, not by
    habit.
12. **Regular graphs: the adjacency gap equals the Laplacian's smallest
    non-zero eigenvalue.** For a k-regular graph, L = kI − A, so
    λ_0 = k and λ_0 − λ_1 = μ_1. [1e-14] Dynamically, the spectral gap is
    then (per unit G) how much faster the slowest non-uniform mode decays than
    the uniform one. **After pruning the graph is no longer regular and this
    identity fails**, so the two must be computed separately.
13. **Bounds on λ_0 for any undirected graph:** mean degree ≤ λ_0 ≤ max
    degree. [0 violations in 200 pruned graphs] Useful as a test of the
    pruned-graph builder.

Above the bifurcation (a > 0, identical a and ω), z_j = √a e^{i(ωt+φ)} for
every j is an exact solution for any C, since diffusive coupling vanishes when
all nodes are equal. Its stability with G > 0 has **not** been derived or
checked; nothing here relies on it.

---

## 4. Decisions about the paper's local graph

The preprint leaves four things unstated or inconsistent. Each choice below was
made on 6 Dec, **before any results were computed**, and is a reconstruction,
not a value taken from the paper. They will be flagged as such in the README.
If the authors reply, these get revisited.

Sources:
- [P] Deco, Sanz Perl, Greenstein, Chandaria, Scholes & Kringelbach (2025),
  "Quantum-like dynamics in the human brain", bioRxiv 10.1101/2025.10.02.680057.
- [Q] Deco et al. (2026), Perspective, *Advanced Science* 13:e77103,
  PMC13484735.
- [S24] Scholes (2024), "Quantum-like states on complex synchronized
  networks", *Proc. R. Soc. A* 480:20240209, arXiv 2405.07950.
- [S23] Scholes (2023), "Large coherent states formed from disordered
  k-regular random graphs", *Entropy* 25:1519.

### D1. Degree k = 20

- [P] says only "n = 40 and m = 20" and never gives k.
- In [S23] and [S24], m is the **number of edges**. A k-regular graph on 40
  nodes has 20k edges, so m = 20 would mean k = 1: a set of disconnected pairs
  with no spectral gap to speak of. Read literally, it cannot be right.
- [S24], the paper this construction comes from, has a worked example with
  exactly **n = 40, k = 20** (400 edges), from which 20, 100 and 300 edges are
  removed.
- So "m = 20" is most likely k = 20 written under the wrong letter (or the
  20 removed edges of that example). **We take k = 20.** Each node then
  connects to 20 of the other 39.

### D2. Undirected local graph

- [P] says "directed graphs with no loops and no multiple edges".
- [S24], the source of the construction, uses **undirected** graphs ("when an
  undirected edge joins vertices i and j").
- [P] itself orders the eigenvalues λ_0 ≥ λ_1 ≥ … ≥ λ_{n−1} with λ_0 = k. That
  ordering needs real eigenvalues, which essentially means a symmetric matrix.
  A directed graph generally has complex eigenvalues, and "largest" would be
  undefined.
- The counting in [S23]/[S24] (kn/2 edges) is also the undirected count.
- **We use undirected (symmetric) graphs.** "Directed" in [P] is most likely a
  slip. Consequence: directed graphs remain in the **tests only**, because
  they are needed to catch a transposed matrix (result 10).
- Generated with `networkx.random_regular_graph(20, 40, seed)`, no self-loops,
  no multiple edges. Local edge weight 1, as stated in [Q].

### D3. Pruning: each edge removed independently with probability p_local

- [P]/[Q]: "QL effects emerge for low levels of pruning (p_local = 0.2), and
  disappear for high levels of pruning (p_local = 0.8)." Low pruning is the
  quantum-like case, so p_local is the probability that an edge is
  **removed**.
- [S23]/[S24] remove fixed numbers of edges, not a probability, so the
  per-edge rule is [P]'s own. **Each undirected edge is removed independently
  with probability p_local**, both directions together, so the graph stays
  symmetric. p_local = 0.2 keeps about 80% of edges.
- **Open oddity, noted for the authors:** in [S24], 0.2 and 0.8 are the
  probabilities that an edge is made *negative* (signed graphs), not removed.
  [P] says pruning explicitly, so we follow [P].

### D4. Spectral gap = λ_0 − λ_1 of the local adjacency matrix

- [P]/[Q]: "the difference between the largest eigenvalue and the second
  largest eigenvalue", of the connectivity matrix of the local graph. [S24]:
  adjacency matrix, λ_0 = k.
- With D2 the matrix is symmetric, so the eigenvalues are real and the
  "real part or magnitude" question does not arise.
- **Not resolved, and not needed until project 5:** [P] sums gaps "between
  eigenvalues larger than the red line (threshold)", and the threshold value
  appears only in a figure. That belongs to the whole-brain measure, not to a
  single 40-node graph.

### D5. Disconnected or isolated nodes after pruning are kept

Pruning can isolate nodes or split the graph. Such realisations are **kept, not
redrawn**: redrawing would quietly bias the ensemble towards well-connected
graphs. The fraction of disconnected realisations is reported alongside the
gap.

---

## 5. How the spectral gap is measured, fixed before computing

Written before any gap has been computed. No prediction about the outcome is
made here.

- Base graph: a fresh `random_regular_graph(20, 40)` for every realisation, so
  that both the base graph and the pruning vary.
- p_local ∈ {0.2, 0.8} compared directly, plus a sweep from 0 to 0.9 in steps
  of 0.1 for context.
- **1000 realisations per p_local** (the ensemble size [S23] used). A 40 × 40
  eigenvalue problem is cheap.
- Recorded per realisation:
  - primary: λ_0 − λ_1 of the adjacency matrix (the paper's measure);
  - secondary: (λ_0 − λ_1)/λ_0. Pruning lowers λ_0 itself (result 13), so the
    raw gap can shrink for that reason alone;
  - supplementary: μ_1 of the Laplacian, the quantity the dynamics actually
    see (result 12), which differs from the adjacency gap once the graph is
    irregular;
  - whether the graph is connected.
- Reported: median and 5th–95th percentile range of each, per p_local. Never a
  single realisation (project 1's lesson). Seeds fixed and recorded.

---

## 6. Numerical plan

- One state array z of length M (complex). Coupling `G * (C @ z - S * z)`;
  no loops over pairs.
- Dense matrices are fine here (n = 40). Sparse matrices are for projects 4/6.
- RK4 for deterministic runs, reusing project 2's step structure; Euler-Maruyama
  for noise, with dt chosen from J's spectrum (result 11).
- Integrators record every n-th step rather than the whole trajectory: project
  2's full-trajectory storage would need ~4 GB at whole-brain scale.
- Functions are rewritten as network versions inside this folder, not imported
  from project 2. One test checks that C = 0 reproduces project 2 exactly.
- Figures save to `p3_SL_Networks/figures/`, relative to each script's own
  location.

## 7. Scope

| item | status |
|---|---|
| Network derivative, Laplacian, Jacobian, validated against results 1–11 | required |
| k-regular builder with pruning; spectral gap at p_local = 0.2 vs 0.8 | required |
| One comparison topology at matched density | **to choose** |
| Nested structure (many regions × 40 nodes) | proposed: leave to project 6 |
| Synchronisation regimes, metastability, chimeras, communities | cut |

## 8. Success criteria

- [ ] Network derivative matches an explicit double loop over pairs.
- [ ] C = 0 reproduces project 2 (derivative, RK4 decay, covariance).
- [ ] Ring and directed-circulant Laplacian eigenvalues match results 1–2.
- [ ] J's eigenvalues match result 3 for identical oscillators, both graph types.
- [ ] J matches a finite-difference derivative with different a, ω and a
      directed weighted C (result 5).
- [ ] RK4 decay along Laplacian eigenmodes matches a − G μ_m (result 6).
- [ ] Lyapunov covariance matches the closed form (result 8), and a test with
      directed C and different ω pins the J vs Jᵀ convention (result 10).
- [ ] Pruned graphs: symmetric, no self-loops, mean degree ≤ λ_0 ≤ max degree,
      edge count consistent with p_local.
- [ ] Spectral-gap ensemble at p_local = 0.2 vs 0.8 measured as in section 5,
      with a figure.

## 9. Carried forward to project 4

- [Q] quotes noise variance σ² = 0.02 (for its individualised fits). Project 2
  found the linear approximation already ~50% off for a single oscillator at
  a = −0.02 with σ = 0.02, and σ² = 0.02 means σ ≈ 0.14. Coupling makes modes
  decay faster, which helps. Project 4 must check this, mode by mode, rather
  than assume it either way.

## 10. Questions for the authors (if emailed)

1. What is k for the local k-regular graphs? (We assumed 20.)
2. Are the local graphs directed or undirected? (We assumed undirected.)
3. Does p_local remove edges, or set their sign as in Scholes (2024)? (We
   assumed removal.)
4. What threshold value defines the summed spectral gap?
