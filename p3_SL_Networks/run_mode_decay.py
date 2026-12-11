"""
Mode decay in the full nonlinear network (NOTES.md, result 6).

Start the network at small amplitude along one Laplacian eigenvector and
integrate the full equation with RK4. The size of the state decays at exactly
a - G * Re(lambda_m), so every mode's lifetime is set by the graph alone.

Left: the decay of five modes of an undirected ring, with the predicted
slopes. Right: measured against predicted rate for every mode of the ring and
of a directed circulant (40 modes).

Uses your network_derivative and simulate_network_rk4.
Output: figures/p3_mode_decay.png      Runtime: under a minute.
"""

import numpy as np
import matplotlib.pyplot as plt

import plotstyle as ps
from sl_network import (
    simulate_network_rk4, ring_graph, directed_circulant_graph,
    ring_laplacian_eigenvalues, directed_circulant_laplacian_eigenvalues,
)

N, K_NEIGHBOURS = 20, 3
A, OMEGA, G = -0.3, 1.2, 0.25
AMPLITUDE, DT, T_MAX = 1e-4, 0.01, 8.0


def decay(C, v, record_every=10):
    z0 = AMPLITUDE * v / np.linalg.norm(v)
    t, z = simulate_network_rk4(z0, A, OMEGA, G, C, DT, T_MAX, record_every=record_every)
    log_size = np.log(np.linalg.norm(z, axis=1) / np.linalg.norm(z0))
    return t, log_size


def main():
    ps.apply()
    j = np.arange(N)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # left: a few ring modes over time
    ring = ring_graph(N, K_NEIGHBOURS)
    lam_ring = ring_laplacian_eigenvalues(N, K_NEIGHBOURS)
    shown = [0, 1, 3, 6, 10]
    # one colour: each curve is named by its direct label, and the markers differ
    styles = [(ps.BLUE, "o"), (ps.BLUE, "s"), (ps.BLUE, "^"), (ps.BLUE, "D"), (ps.BLUE, "v")]
    for (m, (colour, marker)) in zip(shown, styles):
        t, log_size = decay(ring, np.cos(2 * np.pi * m * j / N))
        rate = A - G * lam_ring[m]
        ax1.plot(t, rate * t, color=ps.THEORY, linestyle="--", linewidth=1.2, zorder=1)
        ax1.plot(t[::5], log_size[::5], linestyle="none", marker=marker, color=colour,
                 markersize=5, zorder=2)
        ax1.annotate(f"m = {m}", (t[-1], log_size[-1]), xytext=(4, 0),
                     textcoords="offset points", va="center", fontsize=8.5, color=ps.TEXT)
    ax1.plot([], [], color=ps.THEORY, linestyle="--", linewidth=1.2, label="predicted: a − G·μ_m")
    ax1.plot([], [], color=ps.MUTED, marker="o", linestyle="none", label="RK4, full nonlinear")
    ax1.set_xlim(0, T_MAX * 1.12)
    ax1.set_xlabel("time")
    ax1.set_ylabel("log( |z(t)| / |z(0)| )")
    ax1.set_title(f"Undirected ring: five modes", loc="left")
    ax1.legend(loc="lower left")

    # right: every mode of both graphs
    rows = []
    circ = directed_circulant_graph(N, K_NEIGHBOURS)
    lam_circ = directed_circulant_laplacian_eigenvalues(N, K_NEIGHBOURS)
    for name, C, lam, mode in [("ring", ring, lam_ring, lambda m: np.cos(2 * np.pi * m * j / N)),
                               ("circulant", circ, lam_circ, lambda m: np.exp(2j * np.pi * m * j / N))]:
        for m in range(N):
            t, log_size = decay(C, mode(m), record_every=int(round(T_MAX / DT)))
            rows.append((name, m, log_size[-1] / T_MAX, A - G * lam[m].real))
    measured = np.array([r[2] for r in rows])
    predicted = np.array([r[3] for r in rows])
    worst = np.max(np.abs(measured - predicted))
    lo, hi = predicted.min() - 0.1, predicted.max() + 0.1
    ax2.plot([lo, hi], [lo, hi], color=ps.THEORY, linestyle="--", linewidth=1.2, label="measured = predicted")
    is_ring = np.array([r[0] == "ring" for r in rows])
    ax2.scatter(predicted[is_ring], measured[is_ring], s=40, facecolors="none", edgecolors=ps.BLUE,
                linewidths=1.4, marker="o", label="undirected ring", zorder=3)
    ax2.scatter(predicted[~is_ring], measured[~is_ring], s=22, color=ps.ORANGE, marker="s",
                label="directed circulant", zorder=2)
    ax2.set_xlabel("predicted rate  a − G·Re(λ_m)")
    ax2.set_ylabel("measured rate")
    ax2.set_title(f"All 40 modes: worst |measured − predicted| = {worst:.1e}", loc="left")
    ax2.legend(loc="upper left")

    fig.suptitle(f"Mode decay is set by the graph (N = {N}, k = {K_NEIGHBOURS}, a = {A}, ω = {OMEGA}, "
                 f"G = {G}, amplitude {AMPLITUDE:g}, RK4 dt = {DT})",
                 x=0.01, ha="left", fontsize=10.5, color=ps.TEXT)
    fig.tight_layout()

    print(f"{'graph':10s} {'m':>3s} {'measured':>12s} {'predicted':>12s} {'difference':>12s}")
    for name, m, meas, pred in rows:
        if m in (0, 1, 3, 6, 10):
            print(f"{name:10s} {m:3d} {meas:12.8f} {pred:12.8f} {meas - pred:12.2e}")
    print(f"worst |measured - predicted| over all 40 modes: {worst:.2e}")
    ps.save(fig, "p3_mode_decay.png")


if __name__ == "__main__":
    main()
