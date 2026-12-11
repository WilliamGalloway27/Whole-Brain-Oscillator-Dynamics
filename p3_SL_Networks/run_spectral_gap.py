"""
Spectral gap of the paper's local graph against pruning: the measurement
fixed in NOTES.md, section 5, before it was run.

Local graph: random undirected 20-regular graph on 40 nodes (decisions D1-D2),
each edge removed with probability p_local (D3), disconnected results kept
(D5). Gap = lambda_0 - lambda_1 of the adjacency matrix (D4).

Comparison: Erdos-Renyi graphs at matched density (expected mean degree
20(1 - p_local)).

1000 realisations per p_local; realisation i prunes the same base graph at
every p_local (paired design). Reported as median and 5th-95th percentiles,
never one realisation.

Figure panels:
  A  eigenvalue histograms of pruned graphs at p_local = 0.2 and 0.8
  B  gap lambda_0 - lambda_1 against p_local (the paper's measure)
  C  relative gap (lambda_0 - lambda_1) / lambda_0
  D  Laplacian mu_1 (what the dynamics see) and the fraction of connected graphs

Uses your prune_edges, spectral_gap and laplacian.
Output: figures/p3_spectral_gap.png      Runtime: about a minute here; several on a slower machine.
"""

import time

import numpy as np
import matplotlib.pyplot as plt

import plotstyle as ps
from sl_network import (
    prune_edges, spectral_gap, laplacian, k_regular_graph, erdos_renyi_graph, is_connected,
)

N_NODES, K_DEGREE = 40, 20
P_LOCAL = np.round(np.arange(0.0, 0.91, 0.1), 2)
REALISATIONS = 1000
SEED = 20261206
HIST_P = (0.2, 0.8)


def measures(A):
    ev = np.sort(np.linalg.eigvalsh(A))[::-1]
    gap = spectral_gap(A)
    mu = np.sort(np.linalg.eigvalsh(laplacian(A)))
    mu1 = 0.0 if abs(mu[1]) < 1e-10 else mu[1]     # exact zero for a disconnected graph, up to rounding
    return dict(gap=gap, rel=gap / ev[0] if ev[0] > 0 else np.nan, lam0=ev[0], mu1=mu1,
                connected=is_connected(A)), ev


def main():
    ps.apply()
    rng = np.random.default_rng(SEED)
    names = ("gap", "rel", "lam0", "mu1", "connected")
    res = {topo: {n: np.empty((P_LOCAL.size, REALISATIONS)) for n in names} for topo in ("kreg", "er")}
    spectra = {p: [] for p in HIST_P}

    t0 = time.time()
    for i in range(REALISATIONS):
        base = k_regular_graph(N_NODES, K_DEGREE, rng)
        for ip, p in enumerate(P_LOCAL):
            m, ev = measures(prune_edges(base, p, rng))
            for n in names:
                res["kreg"][n][ip, i] = m[n]
            if p in HIST_P:
                spectra[p].append(ev)
            m, _ = measures(erdos_renyi_graph(N_NODES, K_DEGREE * (1 - p) / (N_NODES - 1), rng))
            for n in names:
                res["er"][n][ip, i] = m[n]
        if (i + 1) % 200 == 0:
            print(f"  {i + 1} / {REALISATIONS} realisations  ({time.time() - t0:.0f} s)")

    def summary(x):
        return np.nanmedian(x, axis=1), np.nanpercentile(x, 5, axis=1), np.nanpercentile(x, 95, axis=1)

    print(f"\n{N_NODES} nodes, k = {K_DEGREE}, {REALISATIONS} realisations per p_local, seed {SEED}")
    print("median [5th - 95th percentile]")
    print(f"{'':10s}{'p_local':>8s} {'gap':>24s} {'relative gap':>24s} {'Laplacian mu_1':>24s} {'connected':>10s}")
    for topo, label in (("kreg", "k-regular"), ("er", "ER")):
        for p in HIST_P:
            ip = int(np.flatnonzero(P_LOCAL == p)[0])
            cells = []
            for n in ("gap", "rel", "mu1"):
                x = res[topo][n][ip]
                cells.append(f"{np.nanmedian(x):7.3f} [{np.nanpercentile(x, 5):6.3f} - {np.nanpercentile(x, 95):6.3f}]")
            print(f"{label:10s}{p:8.1f} " + " ".join(f"{c:>24s}" for c in cells)
                  + f" {np.mean(res[topo]['connected'][ip]):10.3f}")

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2))
    (axA, axB), (axC, axD) = axes

    bins = np.linspace(-8, 21, 117)
    for p, colour, hatch in ((0.2, ps.BLUE, None), (0.8, ps.ORANGE, None)):
        ev = np.concatenate(spectra[p])
        axA.hist(ev, bins=bins, density=True, color=colour, alpha=0.55,
                 label=f"p_local = {p}  (mean degree ≈ {K_DEGREE * (1 - p):.0f})")
        axA.hist(ev, bins=bins, density=True, histtype="step", color=colour, linewidth=1.2)
    axA.axvline(K_DEGREE, color=ps.MUTED, linestyle=":", linewidth=1.2)
    axA.text(K_DEGREE, 0.98, " k = 20 (unpruned λ₀)", transform=axA.get_xaxis_transform(),
             color=ps.MUTED, fontsize=8.5, va="top", ha="right")
    axA.set_xlabel("adjacency eigenvalue")
    axA.set_ylabel("density (all eigenvalues, all realisations)")
    axA.set_title("A  Eigenvalues of pruned 20-regular graphs", loc="left")
    axA.legend(loc="center right", bbox_to_anchor=(1.0, 0.62))

    def band(ax, key, ylabel, title):
        for topo, colour, marker, label in (("kreg", ps.BLUE, "o", "pruned 20-regular"),
                                            ("er", ps.ORANGE, "s", "Erdős–Rényi, matched density")):
            med, lo, hi = summary(res[topo][key])
            ax.fill_between(P_LOCAL, lo, hi, color=colour, alpha=0.18, linewidth=0)
            ax.plot(P_LOCAL, med, color=colour, marker=marker, label=label)
        for p in HIST_P:
            ax.axvline(p, color=ps.MUTED, linestyle=":", linewidth=1.0)
        ax.set_xlabel("p_local (probability an edge is removed)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left")
        ax.set_xticks(P_LOCAL)

    band(axB, "gap", "λ₀ − λ₁", "B  Spectral gap (the paper's measure)")
    axB.legend(loc="upper right", title="median, band = 5th–95th percentile", title_fontsize=8.5)
    band(axC, "rel", "(λ₀ − λ₁) / λ₀", "C  Relative gap")
    band(axD, "mu1", "Laplacian μ₁", "D  Laplacian μ₁, and fraction of graphs connected")
    ax_frac = axD.inset_axes([0.56, 0.52, 0.4, 0.42])
    ax_frac.set_facecolor("white")
    ax_frac.set_zorder(5)
    for topo, colour, marker in (("kreg", ps.BLUE, "o"), ("er", ps.ORANGE, "s")):
        ax_frac.plot(P_LOCAL, res[topo]["connected"].mean(axis=1), color=colour, marker=marker,
                     markersize=3.5, linewidth=1.2)
    ax_frac.set_ylim(-0.05, 1.05)
    ax_frac.set_title("fraction connected", fontsize=8.5, loc="left")
    ax_frac.tick_params(labelsize=7.5)
    ax_frac.set_xticks([0, 0.4, 0.8])

    fig.suptitle(f"Local graph of the model: {N_NODES} nodes, k = {K_DEGREE}, each edge removed with probability "
                 f"p_local; {REALISATIONS} realisations per point (paired), seed {SEED}",
                 x=0.01, ha="left", fontsize=10.5, color=ps.TEXT)
    fig.tight_layout()
    ps.save(fig, "p3_spectral_gap.png")


if __name__ == "__main__":
    main()
