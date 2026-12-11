"""
The network Jacobian's eigenvalues against graph theory (NOTES.md, result 3).

With the same a and omega at every node, every eigenvalue of J is
a + i*omega - G*lambda_m or its conjugate, where lambda_m are the Laplacian's
eigenvalues. Shown for an undirected ring (real lambda_m) and a directed
circulant (complex lambda_m). The vertical line at Re = a is the uniform
mode, which coupling cannot move (result 4).

Uses your laplacian and network_jacobian.
Output: figures/p3_jacobian_spectrum.png      Runtime: a few seconds.
"""

import numpy as np
import matplotlib.pyplot as plt

import plotstyle as ps
from sl_network import (
    network_jacobian, ring_graph, directed_circulant_graph,
    ring_laplacian_eigenvalues, directed_circulant_laplacian_eigenvalues,
    identical_oscillator_eigenvalues,
)

N, K_NEIGHBOURS = 20, 3
A, OMEGA, G = -0.3, 1.2, 0.25


def worst_mismatch(numeric, predicted):
    d = np.abs(numeric[:, None] - predicted[None, :])
    return max(d.min(axis=1).max(), d.min(axis=0).max())


def main():
    ps.apply()
    cases = [
        ("undirected ring", ring_graph(N, K_NEIGHBOURS), ring_laplacian_eigenvalues(N, K_NEIGHBOURS)),
        ("directed circulant", directed_circulant_graph(N, K_NEIGHBOURS),
         directed_circulant_laplacian_eigenvalues(N, K_NEIGHBOURS)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    print(f"N = {N}, k = {K_NEIGHBOURS}, a = {A}, omega = {OMEGA}, G = {G}")
    for ax, (name, C, lam) in zip(axes, cases):
        numeric = np.linalg.eigvals(network_jacobian(A, OMEGA, G, C))
        predicted = identical_oscillator_eigenvalues(A, OMEGA, G, lam)
        err = worst_mismatch(numeric, predicted)
        print(f"{name:20s} worst |numeric - predicted| = {err:.2e}")

        ax.axvline(A, color=ps.MUTED, linestyle=":", linewidth=1.2)
        ax.text(A, 0.5, "uniform mode, Re = a  ", transform=ax.get_xaxis_transform(),
                color=ps.MUTED, fontsize=8.5, ha="right", va="center", rotation=90)
        ax.scatter(predicted.real, predicted.imag, s=90, facecolors="none",
                   edgecolors=ps.THEORY, linewidths=1.4, label="predicted from the graph", zorder=2)
        ax.scatter(numeric.real, numeric.imag, s=14, color=ps.BLUE,
                   label="eigenvalues of J", zorder=3)
        ax.set_title(f"{name}: worst mismatch {err:.1e}", loc="left")
        ax.set_xlabel("Re λ  (decay rate)")
    axes[0].set_ylabel("Im λ  (frequency)")
    axes[0].legend(loc="center left")
    fig.suptitle(f"Network Jacobian, identical oscillators: λ = a ± iω − G·(Laplacian eigenvalue)"
                 f"   (N = {N}, k = {K_NEIGHBOURS}, a = {A}, ω = {OMEGA}, G = {G})",
                 x=0.01, ha="left", fontsize=10.5, color=ps.TEXT)
    fig.tight_layout()
    ps.save(fig, "p3_jacobian_spectrum.png")


if __name__ == "__main__":
    main()
