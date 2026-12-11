# Project 4 — the linear noise approximation at whole-brain scale

Started 8 December 2026. Derivations, decisions and success criteria. Every
result below was checked numerically before being written here; the check and
its worst error are given beside it.

## Where this sits

Project 3 built the network Jacobian J and checked it against graph theory on
graphs of a few dozen nodes. The paper's model is the same J at a size of
thousands of nodes, built from a particular two-level connectivity (oscillators
inside regions, regions joined by structural connectivity). Its functional
connectivity (FC) comes from one Lyapunov equation. This project builds that
pipeline, checks it exactly, and measures how long it takes:

    SC  ->  nested connectivity C  ->  J  ->  covariance K  ->  region covariance  ->  model FC

Project 7 fits one number, G, by running this pipeline many times and comparing
its FC with measured FC. Anything wrong here is wrong in every later result.

---

## 1. Model and conventions (unchanged from project 3)

    dz_j = [ (a_j + i ω_j) z_j − |z_j|² z_j + G Σ_k C_jk (z_k − z_j) ] dt + σ dW_j

- M = N × n nodes: N regions of n oscillators. Node i is in region i // n.
- C_jk is the weight of the edge k → j (row j = inputs to j). L = diag(S) − C,
  S the row sums.
- X = (x_1 … x_M, y_1 … y_M); J = [[A, −W], [W, A]], A = diag(a) − G L,
  W = diag(ω). Project 2's ω sign; the paper writes the opposite, which leaves
  FC unchanged (project 3, result 10).
- Covariance equation: J K + K Jᵀ + σ² I = 0.

## 2. The nested connectivity

For each region I, its n × n diagonal block of C is a pruned k-regular graph
with weights 1 (project 3, decisions D1–D3: k = 20, undirected, each edge
removed independently with probability p_local). Every pair of nodes in
different regions is joined with probability p_inter, with weight SC[I, J].

The random draws happen in a fixed order (stated in `nested_connectivity`'s
docstring), so a seed gives the same network on any machine.

### Decisions D6–D10 (CONFIRMED 11 Dec, after an external review; additions below)

Additions made on 11 Dec, each checked numerically where it is a claim:
- D6: scaling SC is absorbed by G only at n = 1 (measured difference 0.0).
  In the nested model it is not: FC(SC, G) vs FC(2·SC, G/2) differed by
  0.004 on a 48-node test network. Record SC's max/median off-diagonal ratio
  when real data arrives (made-up SC: 23 at 68 regions, 42 at 86). If it is
  extreme, repeat with mean-normalisation as a robustness check.
- D7: limitation stated: undirected reflects what diffusion MRI can measure,
  not a claim about anatomy (real cortical connections are often asymmetric).
  The rule is uniform probability p_inter per node pair with weight SC[I, J];
  a probability proportional to SC would be a different model.
- D8: expected per-node strength, paper settings: local k(1 − p_local) = 16;
  inter-region p_inter · n · Σ_J SC[I, J], median 18.6 (68 regions) and 13.2
  (86 regions) on made-up SC, a ratio of about 1. Rule fixed now: compute the
  ratio on real SC in project 6; beyond 10:1 either way, add a split
  G_local / G_global check as an extension. The single-G replication stays
  the main result.
- D9: max Re λ equals a only when ω is identical everywhere; with different
  ω per region it is strictly below (measured −0.0242 at a = −0.02). The
  section 6 bound is what guarantees stability. Simulations (stage 6) need
  burn-in ≥ 10 / 0.02 = 500 time units. Identical ω within a region partly
  builds in local coherence; a few-percent ω jitter within regions is an
  optional robustness check (model_fc already accepts per-node ω).
- D10: the signal is x = Re z, the paper's BOLD proxy (ω is itself the BOLD
  frequency). The amplitude |z| is the MEG/EEG convention and is not
  available from the LNA, which is linear in z.

The preprint does not state these. Each was chosen before any result was
computed and is flagged as a reconstruction.

- **D6. SC normalised so its largest entry is 1.** The paper says "normalised
  to 1" without saying how. Note what this choice does and does not matter
  for: with **n = 1** any overall scaling of SC is absorbed into G (C → cC and
  G → G/c give the same J), so max-normalising and total-normalising are the
  same model with a different fitted G. In the **nested** model they are not:
  local edges have weight 1, so scaling SC changes the balance between local
  and inter-region coupling. Row-sum normalisation is a genuinely different
  choice in both cases (it changes relative weights). The SC diagonal is set
  to zero.
- **D7. Inter-region edges are undirected: one draw per node pair**, weight
  SC[I, J] in both directions. SC from tractography is undirected, so C is
  symmetric. Consequence: the stability result in section 6 applies to every
  network the model builds.
- **D8. One G scales local and inter-region edges alike.** The paper's Eq. 5
  has a single G over the whole C.
- **D9. Every node in a region has that region's ω** (from its BOLD peak);
  a = −0.02 at every node.
- **D10. A region's signal is the mean of its nodes' x, and region FC is the
  correlation of those signals.** The other reading of "average the real-part
  block within regions" is to correlate nodes first and then average the
  correlations. The two differ. D10 is the one that corresponds to a
  measurement: a voxel-averaged BOLD signal is a mean of activity, not a mean
  of correlations.

## 3. Two ways to solve the Lyapunov equation

**Bartels–Stewart** (`scipy.linalg.solve_continuous_lyapunov`): reduce J to
Schur form, then solve a triangular system. Works for any stable J. Used in
projects 2 and 3.

**Eigendecomposition** (the method the paper names, its Eq. 10). If
J = V Λ V⁻¹, write K = V X Vᴴ. Substituting into J K + K Jᵀ + σ² I = 0 and
multiplying by V⁻¹ on the left and V⁻ᴴ on the right gives

    Λ X + X Λᴴ = −σ² V⁻¹ V⁻ᴴ

Λ is diagonal, so this separates entry by entry:
(λ_i + conj λ_j) X_ij = −Q_ij with Q = σ² V⁻¹ V⁻ᴴ. Every denominator has real
part Re λ_i + Re λ_j < 0 for a stable J, so none is zero.

Why build both:
1. **Each checks the other.** The eigen method agrees with Bartels–Stewart to
   1.7e-14 (relative) on a 48-node nested network, and to 1.9e-14 at 2M = 2400.
2. **Speed decides project 7.** On the agent's 2-core sandbox the eigen method
   was about 2× faster at every size measured (table in section 8).
3. **The eigen method's weak point is known in advance:** its accuracy depends
   on how well-conditioned V is. If eigenvectors become nearly parallel
   (possible at strong coupling), V⁻¹ amplifies rounding. Bartels–Stewart uses
   orthogonal transformations only and does not have this problem. Comparing
   the two at the fitted G in project 7 is the check.

A J that cannot be diagonalised at all (a defective matrix) is non-generic and
has not been seen; if it occurs, Bartels–Stewart still works.

## 4. From nodes to regions: an exact identity

With region signal X_I = (1/n) Σ_{i∈I} x_i (D10), linearity gives

    Cov(X_I, X_J) = (1/n²) Σ_{i∈I} Σ_{j∈J} K_xx[i, j]

exactly: the mean of the n × n block of K_xx linking the two regions. In
matrix form, with P the N × M averaging matrix (row I has 1/n on region I's
nodes), the region covariance is P K_xx Pᵀ. Model FC is that matrix
normalised to correlations. With n = 1, P = I and this is project 3's FC.

Checked against a simulation of averaged signals (the stochastic test): a
linearised Euler–Maruyama run on a 12-node nested network, 64 copies, agrees
with the exact discrete-map target to within 0.016 of the largest entry over
12 seeds (limit 0.05). The map-vs-continuous difference is about 0.07 there,
so the test can tell the two targets apart.

## 5. FC does not depend on σ (in the linear theory)

K is proportional to σ² (the equation is linear in K and σ² I), and a
correlation divides σ² out. So the LNA's FC is the same at any noise level
[checked: 5.6e-16 between σ = 0.01 and 0.3]. This is why the paper can fit one
parameter, G. It is also why the LNA's *validity* is a separate question
(section 9): the real nonlinear system's FC can depend on σ even though the
linear theory's cannot.

## 6. Stability for symmetric C

**Claim: if C is symmetric with non-negative weights and G ≥ 0, every
eigenvalue of J has Re λ ≤ max_j a_j.** So with a < 0 everywhere, the
network is always stable and every mode decays at least as fast as the
slowest single node.

Proof. A = diag(a) − G L is symmetric, and W is diagonal, so
Jᵀ = [[A, W], [−W, A]] and J + Jᵀ = 2 · blockdiag(A, A). For an eigenpair
J v = λ v, Re λ = vᴴ ((J + Jᵀ)/2) v / vᴴv ≤ largest eigenvalue of A. L is
positive semidefinite for symmetric non-negative C, so −G L only lowers
eigenvalues, and the largest eigenvalue of A is at most max_j a_j.

[Checked: 200 random nested networks with random a ∈ (−1, −0.01),
ω ∈ (0, 2), G ∈ (0, 5), p_local, p_inter: no violation.]

Consequence for the paper's working point: with a = −0.02 everywhere, no mode
decays slower than 0.02. Coupling can only make modes decay faster. That is the
precise version of "coupling helps the LNA" from project 2.

The bound is about directed C only by its absence: with directed C, J + Jᵀ is
no longer block-diagonal in this way and the proof fails.

## 7. Other exact results used as tests

1. **K_yy = K_xx and K_xy is antisymmetric**, for any C and any ω
   [1.9e-15, 1.6e-15 on a directed heterogeneous example]. Reason: J commutes
   with the rotation (x, y) → (−y, x), and so does the noise. Consequence:
   reading FC from the y-block instead of the x-block would give the same
   answer, so no test can or needs to tell them apart.
2. **No inter-region edges (p_inter = 0) or no coupling (G = 0): FC is the
   identity.** Regions are then independent [2.4e-15].
3. **n = 1, k = 0, p_inter = 1: C is SC itself** (zero diagonal). That is the
   classic one-oscillator-per-region Hopf model, project 7's committed
   deliverable.
4. **Identical ω, symmetric C: closed form.** K_xx = (σ²/2)(−A)⁻¹ (project 3,
   result 8) [3.7e-15], and region FC follows by section 4.
5. **Transpose check.** On the test suite's directed example (8 nodes,
   different ω), solving with Jᵀ changes K by 28% of its largest entry; the
   test requires more than 5%. Any transposition is caught.

## 8. Compute

Measured on the agent's sandbox (2 cores, OpenBLAS), paper-shaped networks
(n = 40, k = 20, p_local = 0.2, p_inter = 0.1, a = −0.02, G = 0.05):

| regions | 2M | Bartels–Stewart | eigen | max rel. difference |
|---|---|---|---|---|
| 10 | 800 | 1.9 s | 1.1 s | 1.9e-14 |
| 20 | 1600 | 14.3 s | 7.2 s | 1.2e-14 |
| 30 | 2400 | 50.7 s | 23.7 s | 1.9e-14 |

(8 Dec, `run_timing.py` with the reference implementation. The handover's
6 Dec numbers agree: 1.3/1.0, 15.4/7.3, 53.4/20.7 s.) At 40 regions
Bartels–Stewart took 326 s on 6 Dec, 6× the 30-region time where cubic growth
predicts 2.4×, so **brain scale (2M = 5440 to 6880) must be measured, not
extrapolated.** The user's machine has been 1.5–3× slower than the sandbox.

**Measured on the user's machine, 11 Dec** (same networks, same seeds):

| regions | 2M | Bartels–Stewart | eigen | max rel. difference |
|---|---|---|---|---|
| 10 | 800 | 1.3 s | 0.8 s | 1.8e-14 |
| 20 | 1600 | 26.7 s | 2.6 s | 1.7e-14 |
| 30 | 2400 | 122.2 s | 8.8 s | 2.0e-14 |
| 68 | 5440 | not run | 97.4 s | — |
| 86 | 6880 | not run | 188.7 s | — |

The eigen method is 14× faster at 30 regions there (2× in the sandbox;
presumably multithreaded eigendecomposition against a largely serial
Bartels–Stewart — not checked). It grows as the cube of 2M (30 → 68 regions:
11.1×, cubic predicts 11.6×; 68 → 86: 1.94×, cubic 2.02×). The largest entry
of K at 68 regions, 0.6926, is identical on both machines, so the whole
pipeline reproduces the reference, not only its tests.

**Decision (11 Dec): project 7 uses `covariance_eigen`**, with one
Bartels–Stewart comparison at the fitted G as a conditioning check. Budget: a
30-value G sweep is about 50 min at 68 regions and 95 min at 86. Compute does
not decide 68 vs 86 regions; the data will.

Memory for a dense J: 2M = 5440 → 0.24 GB; 6880 → 0.38 GB. The eigen method
also holds complex V, V⁻¹ and X: about 3 × (2M)² × 16 bytes = 2.3 GB at 6880.

## 9. Open: is the linear approximation valid at the paper's noise?

The Perspective quotes σ² = 0.02 (σ ≈ 0.14) for its fits. For one uncoupled
oscillator at a = −0.02 that is far outside the LNA's range (project 2: 5%
accuracy needs σ < 0.0034). Section 6 shows coupling makes every mode decay
faster, which helps, but by how much at the fitted G is unknown.

**Nothing is claimed here.** The plan, fixed before measuring: simulate the
full nonlinear model (project 3's Euler–Maruyama, with σ²/(rate)² checked) on
a small nested network at the paper's σ, compute region FC from the simulated
signals, and compare it with `model_fc`. Report the difference, whatever it
is. This is stage 6 of the plan; its script is written after stages 1–5 pass.

## 10. Success criteria

- [ ] TODO1–3: project 3 code copied; laplacian, Jacobian, pruning tests pass.
- [ ] Nested connectivity: symmetric, zero diagonal, k-regular local blocks
      before pruning, own graph per region, pruned at rate p_local, inter-edges
      at rate p_inter with weight SC[I, J], n = 1 gives SC (12 tests).
- [ ] Stability bound of section 6 holds on random nested networks.
- [ ] Bartels–Stewart: hand example, residual, single oscillator, refuses
      unstable J.
- [ ] Eigen method: hand example, real and symmetric, residual, agrees with
      Bartels–Stewart on a directed network (where a transpose would show) and
      on a nested network at a = −0.02, matches the closed form.
- [ ] Region covariance: hand example, n = 1, explicit loop, simulation of
      averaged signals.
- [ ] model_fc: a correlation matrix; identity without inter-region edges or
      without coupling; independent of σ; same by both methods; closed form;
      n = 1 case.
- [x] Timing table from the user's machine at 10, 20, 30 regions, and the
      eigen method at 68 and 86; solver chosen for project 7 (section 8).
- [ ] LNA validity at the paper's σ measured (section 9).
- [ ] D6–D10 confirmed or changed by the user.

## 11. Files

| file | written by | what it is |
|---|---|---|
| `NOTES.md` | Claude | this file |
| `START_HERE.md` | Claude | the plan, step by step, and how to work through it; deleted at cleanup |
| `lna.py` | **you** (TODO1–8), Claude (the rest) | connectivity, both solvers, region FC; helpers and analytic references given |
| `test_lna.py` | Claude | 41 tests, each an exact result or a hand-worked example |
| `conftest.py` | Claude | registers the `stochastic` marker |
| `run_timing.py` | Claude | times both solvers at increasing size |
| `README.md` | **you** | not yet written |

How the test suite was checked before it was handed over (8 Dec):
- All 41 tests pass against a private reference built by filling the
  skeleton's TODOs, so the given code is identical to what you received.
- 36 deliberately wrong implementations were all caught: transposed C, column
  sums, ω blocks swapped, one local graph reused for every region, no pruning,
  inter weight 1 instead of SC, SC diagonal used, Q sign, Jᵀ to either solver,
  missing conjugate in the eigen denominator, Vᵀ for Vᴴ, complex output,
  averaging by n instead of n², averaging correlations instead of covariances,
  cross-block instead of x-block, unknown method silently accepted, and others.
- Each statistical assertion was run over 12 seeds; every limit is at least
  3× the worst value seen.
- Counts per TODO were taken from partially filled copies (TODO1..n only), not
  from the finished reference.
