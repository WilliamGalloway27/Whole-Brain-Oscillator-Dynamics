"""The regime the brain model actually uses: below the bifurcation, noise-driven.

At a < 0 there is no limit cycle. Every oscillator sits at a stable fixed point
and would be silent if left alone; noise is what keeps it alive. The linearised
stationary variance is sigma^2/(2|a|) per component, independent of omega.

Figure: figures/p2_noise.png
    (a) a sample trace, x(t), at a = -0.02 -- the target paper's working point
    (b) measured stationary variance against 1/(2|a|)
    (c) the apparent omega-dependence of the variance, and that it is dt

Panel (c) is the point of this script. Euler-Maruyama's stationary variance is
inflated by a relative (a^2 + omega^2) dt / (2|a|), so a simulation shows a
frequency dependence that the equation does not have. Measuring it and watching
it vanish with dt is the difference between knowing that and believing it.

Run:  python "C:\\Python-Deco-Project\\p2_stuart_landau\\run_noise.py"
"""

import numpy as np

from plotstyle import apply_style, save, SERIES, MUTED, TEXT
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from stuart_landau import (
    simulate_euler_maruyama,
    stationary_variance_analytic,
    stationary_variance_nonlinear,
    stationary_variance_euler_maruyama,
)


def measure_variance(a, omega, sigma, dt, n_osc, t_max, burn, seed, n_batches=1):
    """Per-component stationary variance, accumulated over independent batches.

    Batching rather than one long run keeps the peak memory bounded: the
    returned trajectory is (n_steps + 1) x n_osc complex128, so a single run
    long enough to beat down the sampling noise would be gigabytes. Here each
    batch is discarded once its second moment has been added in.

    The stationary mean is exactly zero by symmetry, so the raw second moment
    is the variance -- no mean subtraction, and no bias from estimating it.
    """
    total, count = 0.0, 0
    for b in range(n_batches):
        rng = np.random.default_rng(seed + 10_000 * b)
        t, z = simulate_euler_maruyama(np.zeros(n_osc, dtype=complex),
                                       a, omega, sigma, dt, t_max, rng)
        kept = z[t >= burn]
        total += float(np.sum(kept.real ** 2) + np.sum(kept.imag ** 2))
        count += 2 * kept.size
    return total / count


def main():
    apply_style()
    fig = plt.figure(figsize=(10.5, 3.6))
    gs = fig.add_gridspec(1, 3, wspace=0.32)

    # (a) a sample trace at the paper's working point
    ax = fig.add_subplot(gs[0, 0])
    a_paper, omega_paper, sigma_paper = -0.02, 0.05, 0.002
    rng = np.random.default_rng(0)
    t, z = simulate_euler_maruyama(0j, a_paper, omega_paper, sigma_paper, 0.05, 1200.0, rng)
    ax.plot(t, z.real, color=SERIES[0], lw=0.9)
    sd = np.sqrt(stationary_variance_analytic(a_paper, sigma_paper))
    for s in (-1, 1):
        ax.axhline(s * sd, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=3)
    ax.text(0.99, 0.97, r"dashed: $\pm\sqrt{\sigma^2/2|a|}$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7.5, color=MUTED)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("$x(t)$")
    ax.set_title(f"(a)  $a={a_paper}$, noise-sustained", color=TEXT)

    # (b) variance against 1/(2|a|)
    ax = fig.add_subplot(gs[0, 1])
    sigma, dt = 0.02, 0.005
    # |a| kept at or above 0.25 so that the correlation time 1/|a| is at most
    # 4 and a burn-in of 20 is at least five of them. At a = -0.125 the sampling
    # error alone is ~2.5% and the point says nothing. The near-bifurcation
    # behaviour is covered properly, and exactly, in run_lna_validity.py.
    a_list = np.array([-4.0, -2.0, -1.0, -0.5, -0.25])
    meas = np.array([measure_variance(a, 0.5, sigma, dt, 64, 120.0, 20.0,
                                      seed=10, n_batches=4) for a in a_list])
    inv = 1.0 / (2.0 * np.abs(a_list))
    a_grid = -1.0 / (2.0 * np.linspace(inv.min() * 0.92, inv.max() * 1.06, 120))
    inv_grid = 1.0 / (2.0 * np.abs(a_grid))
    ax.plot(inv_grid, sigma ** 2 * inv_grid, color=MUTED, lw=1.6, ls=(0, (4, 3)),
            zorder=2, label=r"linearised, $\sigma^2/2|a|$")
    ax.plot(inv_grid, [stationary_variance_nonlinear(a_, sigma) for a_ in a_grid],
            color=SERIES[0], lw=1.8, zorder=3, label="exact (nonlinear)")
    ax.plot(inv, meas, "o", color=SERIES[1], mec="white", mew=0.7, ms=6,
            ls="none", zorder=4, label="measured")
    ax.set_xlabel(r"$1/(2|a|)$")
    ax.set_ylabel("stationary variance per component")
    ax.set_title("(b)  variance diverges at the Hopf point", color=TEXT)
    ax.legend(loc="upper left")
    ax.text(0.98, 0.04, "indistinguishable here; they part\ncompany as $a \\to 0$"
            "\n(see run_lna_validity.py)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=MUTED)

    # (c) the apparent omega-dependence is discretisation
    ax = fig.add_subplot(gs[0, 2])
    a, sigma = -1.0, 0.02
    continuum = stationary_variance_analytic(a, sigma)
    dts = np.array([0.04, 0.02, 0.01, 0.005])
    table = {}
    for omega, colour in ((1.0, SERIES[0]), (4.0, SERIES[1])):
        measured, predicted = [], []
        for d in dts:
            measured.append(measure_variance(a, omega, sigma, d, 64, 120.0, 20.0,
                                             seed=20 + int(1 / d), n_batches=8)
                            / continuum - 1.0)
            predicted.append(stationary_variance_euler_maruyama(a, omega, sigma, d)
                             / continuum - 1.0)
        table[omega] = (np.array(measured), np.array(predicted))
        ax.plot(dts, predicted, color=colour, lw=1.8,
                label=rf"exact map, $\omega={omega}$")
        ax.plot(dts, measured, "o", color=colour, mec="white", mew=0.7, ms=5.5,
                ls="none", label=rf"measured, $\omega={omega}$")
    ax.axhline(0.0, color=MUTED, lw=0.9, ls=(0, (1, 3)))
    ax.set_xscale("log")
    ax.set_xticks(dts)
    ax.set_xticklabels([f"{d:g}" for d in dts])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("timestep $dt$")
    ax.set_ylabel("relative excess over $\\sigma^2/2|a|$")
    ax.set_title("(c)  the $\\omega$-dependence is $dt$", color=TEXT)
    ax.legend(loc="upper left", ncol=1)

    save(fig, "p2_noise.png")

    print(f"(b) sigma={sigma}, dt={dt}")
    for a_, m in zip(a_list, meas):
        lin = stationary_variance_analytic(a_, sigma)
        nl = stationary_variance_nonlinear(a_, sigma)
        print(f"    a={a_:<7} measured={m:.6e}  linear={lin:.6e} (ratio {m/lin:.4f})"
              f"  exact={nl:.6e} (ratio {m/nl:.4f})")
    print("\n(c) relative excess over the continuum variance:")
    print(f"    {'dt':>8}  {'w=1 meas':>10} {'w=1 exact':>10}  {'w=4 meas':>10} {'w=4 exact':>10}")
    for i, d in enumerate(dts):
        m1, p1 = table[1.0][0][i], table[1.0][1][i]
        m4, p4 = table[4.0][0][i], table[4.0][1][i]
        print(f"    {d:>8}  {m1:>+10.4f} {p1:>+10.4f}  {m4:>+10.4f} {p4:>+10.4f}")
    print("\n    Stability limit dt < 2|a|/(a^2+omega^2):")
    for omega in (1.0, 4.0):
        print(f"      omega={omega}: dt < {2*abs(a)/(a**2+omega**2):.5f}")


if __name__ == "__main__":
    main()
