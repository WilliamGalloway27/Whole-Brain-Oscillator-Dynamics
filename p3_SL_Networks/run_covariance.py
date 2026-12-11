"""
Three-way agreement for the stationary covariance of a network: project 2's
headline figure, at network scale and with a directed C and a different omega
at every node (the case with no closed form, NOTES.md result 9).

  1. Lyapunov solver:  J K + K J^T + sigma^2 I = 0          (continuous time)
  2. exact discrete map: K = B K B^T + sigma^2 dt I, B = I + J dt   (Euler-Maruyama at this dt)
  3. simulation: Euler-Maruyama, 64 copies of the network run side by side

The simulation should match 2 at every dt, and 2 should approach 1 as dt -> 0,
with a gap proportional to dt (project 2, section 7.4a, now mode by mode).
sigma is small, so the cubic term changes the variance by well under 1%.

Left: how far the simulated covariance has moved away from the solver's
answer, measured along the direction the exact map predicts (a linear measure,
so its error bars are honest), against dt. Right: the model's FC (correlations
of the x parts) from the simulation at the smallest dt against the solver.

The figure is one run with a fixed seed, so its points scatter about the line
by roughly their error bars (on 6 Dec: 1.5, 2.7, 1.6 and 0.8 error bars at the
four dt values). Checked separately, averaging 30 independent seeds of 300
time units each: dt = 0.16 gave 0.4086 +- 0.0024 (predicted 0.4112), dt = 0.08
gave 0.1683 +- 0.0021 (0.1688), dt = 0.02 gave 0.0358 +- 0.0016 (0.0373); all
within 1.1 standard errors, and unchanged at sigma = 0.002, so the cubic term
plays no part. The seed was not chosen to make the figure look good.

Uses your network_jacobian, simulate_network_em and stationary_covariance_network.
Output: figures/p3_covariance.png      Runtime: about a minute here; several on a slower machine.
"""

import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

import plotstyle as ps
from sl_network import (
    network_jacobian, simulate_network_em, stationary_covariance_network,
    covariance_euler_maruyama, em_stability_limit, correlation_from_covariance,
)

M = 6                  # nodes in the network
COPIES = 64            # independent copies simulated side by side
G, SIGMA = 1.0, 0.02
DTS = [0.16, 0.08, 0.04, 0.02]   # gap to the solver is 2-17x the sampling noise here
T_MAX = 1500.0
T_DROP = 10.0          # discarded start, several times the slowest decay time
BATCHES = 16           # copies are split into batches for error bars (8 underestimated them)


def make_network():
    r = np.random.default_rng(7)
    a = -r.uniform(0.3, 0.6, M)
    omega = r.uniform(0.2, 2.5, M)
    C = r.uniform(0.2, 1.5, (M, M)) * (r.random((M, M)) < 0.6)
    np.fill_diagonal(C, 0.0)
    return a, omega, C


def pooled_covariance(z, copies):
    """(x, y) covariance pooled over copies; z has shape (records, copies * M)."""
    z = z.reshape(z.shape[0], copies, M).reshape(-1, M)
    X = np.concatenate([z.real, z.imag], axis=1)
    return X.T @ X / X.shape[0]


def main():
    ps.apply()
    a, omega, C = make_network()
    J = network_jacobian(a, omega, G, C)
    K_cont = stationary_covariance_network(a, omega, G, C, SIGMA)
    scale = np.max(np.abs(K_cont))
    slowest = -np.max(np.linalg.eigvals(J).real)
    print(f"{M} nodes, directed C, omega from {omega.min():.2f} to {omega.max():.2f}, G = {G}, sigma = {SIGMA}")
    print(f"slowest decay rate {slowest:.3f} (sigma^2/rate^2 = {SIGMA**2 / slowest**2:.1e}); "
          f"Euler-Maruyama stable for dt < {em_stability_limit(J):.3f}")

    big_C = np.kron(np.eye(COPIES), C)
    big_a, big_omega = np.tile(a, COPIES), np.tile(omega, COPIES)
    rng = np.random.default_rng(2026)

    print(f"\n{'dt':>7s} {'predicted shift':>16s} {'measured shift':>22s} {'worst entry, sim vs map':>25s}")
    print(f"{'':7s} {'(exact map)':>16s} {'(simulation)':>22s} {'(max |diff| / max |K|)':>25s}")
    rows, last = [], None
    norm = np.linalg.norm(K_cont)
    for dt in DTS:
        t0 = time.time()
        record_every = max(1, int(round(0.1 / dt)))
        _, z = simulate_network_em(np.zeros(M * COPIES), big_a, big_omega, G, big_C, SIGMA, dt,
                                   T_MAX, record_every=record_every, rng=rng)
        z = z[int(round(T_DROP / (record_every * dt))):]
        K_map = covariance_euler_maruyama(J, SIGMA, dt)
        D = K_map - K_cont                       # the predicted discretisation error
        direction = D / np.linalg.norm(D)

        def shift(K):                            # departure from the solver, along D, relative to |K|
            return np.sum((K - K_cont) * direction) / norm

        K_sim = pooled_covariance(z, COPIES)
        per_batch = COPIES // BATCHES
        batch = [shift(pooled_covariance(z[:, b * per_batch * M:(b + 1) * per_batch * M], per_batch))
                 for b in range(BATCHES)]
        err = np.std(batch, ddof=1) / np.sqrt(BATCHES)
        predicted, measured = shift(K_map), shift(K_sim)
        worst = np.max(np.abs(K_sim - K_map)) / scale
        rows.append((dt, predicted, measured, err))
        print(f"{dt:7.3f} {predicted:16.4f} {measured:14.4f} ± {err:.4f} {worst:25.4f}"
              f"   ({time.time() - t0:.0f} s)")
        last = K_sim
    within = [abs(m - p) / e for _, p, m, e in rows]
    print(f"simulation minus prediction, in error bars: " + ", ".join(f"{w:.1f}" for w in within))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    dts = np.array([r[0] for r in rows])
    fine = np.geomspace(dts.min() * 0.8, dts.max() * 1.2, 60)
    ax1.plot(fine, [np.linalg.norm(covariance_euler_maruyama(J, SIGMA, d) - K_cont) / norm for d in fine],
             color=ps.THEORY, linestyle="--", linewidth=1.4, label="exact discrete map (2)")
    ax1.errorbar(dts, [r[2] for r in rows], yerr=[r[3] for r in rows], fmt="o", color=ps.BLUE,
                 markersize=7, capsize=3, label=f"simulation (3), error bars from {BATCHES} batches")
    ax1.set_xscale("log"); ax1.set_yscale("log")
    ax1.set_xticks(DTS); ax1.set_xticklabels([f"{d:g}" for d in DTS])
    ax1.xaxis.set_minor_formatter(NullFormatter())
    yt = [0.02, 0.05, 0.1, 0.2, 0.5]
    ax1.set_yticks(yt); ax1.set_yticklabels([f"{v:g}" for v in yt])
    ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_xlabel("time step dt")
    ax1.set_ylabel("shift away from the solver (1),\nrelative to |K|")
    ax1.set_title("Simulation follows the scheme's own answer,\nwhich converges to the solver as dt → 0",
                  loc="left")
    ax1.legend(loc="upper left")

    fc_solver = correlation_from_covariance(K_cont[:M, :M])
    fc_sim = correlation_from_covariance(last[:M, :M])
    iu = np.triu_indices(M, 1)
    worst = np.max(np.abs(fc_sim[iu] - fc_solver[iu]))
    lo = min(fc_solver[iu].min(), fc_sim[iu].min()) - 0.05
    hi = max(fc_solver[iu].max(), fc_sim[iu].max()) + 0.05
    ax2.plot([lo, hi], [lo, hi], color=ps.THEORY, linestyle="--", linewidth=1.2, label="equal")
    ax2.scatter(fc_solver[iu], fc_sim[iu], s=40, color=ps.BLUE, zorder=3,
                label=f"node pairs ({iu[0].size})")
    ax2.set_xlabel("FC from the Lyapunov solver")
    ax2.set_ylabel(f"FC from simulation, dt = {DTS[-1]}")
    ax2.set_title(f"Functional connectivity: worst |difference| = {worst:.3f}", loc="left")
    ax2.legend(loc="upper left")

    fig.suptitle(f"Stationary covariance of a {M}-node directed network with a different ω at every node "
                 f"(σ = {SIGMA}, G = {G}, {COPIES} copies × {T_MAX:g} time units per dt)",
                 x=0.01, ha="left", fontsize=10.5, color=ps.TEXT)
    fig.tight_layout()
    print(f"\nFC, simulation at dt = {DTS[-1]} vs solver: worst |difference| over node pairs = {worst:.4f}")
    ps.save(fig, "p3_covariance.png")


if __name__ == "__main__":
    main()
