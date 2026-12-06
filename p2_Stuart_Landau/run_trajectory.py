"""RK4 against the exact solution of the radial equation.

The radial equation dr/dt = (a - r^2)r is exactly solvable, so the integrator
can be checked along a whole trajectory rather than at a single steady state.

Figure: figures/p2_trajectory.png
    (a) r(t), numerics over the closed form, for a < 0, a = 0 and a > 0
    (b) absolute error against the closed form, same runs
    (c) max error against timestep, with a dt^4 guide

Note (b) and (c) are separate panels rather than a second y-axis on (a):
two scales on one frame invites the reader to compare quantities that are not
comparable.

Run:  python "C:\\Python-Deco-Project\\p2_stuart_landau\\run_trajectory.py"
"""

import numpy as np

from plotstyle import apply_style, save, SERIES, MUTED, TEXT
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

from stuart_landau import simulate_rk4, radius_analytic

OMEGA = 2.0
CASES = [
    (0.5, 0.05, "$a=+0.5$, growth onto the cycle"),
    (0.5, 1.40, "$a=+0.5$, decay onto the cycle"),
    (-0.3, 1.50, "$a=-0.3$, collapse to the origin"),
    (0.0, 1.00, "$a=0$, power-law decay"),
]


def main():
    apply_style()
    fig = plt.figure(figsize=(10.5, 3.6))
    gs = fig.add_gridspec(1, 3, wspace=0.30)
    ax_r = fig.add_subplot(gs[0, 0])
    ax_e = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])

    dt = 0.005
    t_max = 25.0
    worst = {}
    for (a, r0, label), colour in zip(CASES, SERIES):
        t, z = simulate_rk4(r0 + 0j, a, OMEGA, dt, t_max)
        exact = radius_analytic(t, r0, a)
        err = np.abs(np.abs(z) - exact)
        worst[label] = err.max()

        ax_r.plot(t, exact, color=colour, lw=3.2, alpha=0.30, zorder=2)
        ax_r.plot(t[::200], np.abs(z[::200]), "o", color=colour, mec="white",
                  mew=0.6, ms=4.5, zorder=3, label=label)
        ax_e.semilogy(t[1:], np.maximum(err[1:], 1e-18), color=colour, lw=1.4, label=label)

    ax_r.set_xlabel("time $t$")
    ax_r.set_ylabel("radius $r(t)$")
    ax_r.set_title("(a)  RK4 vs closed form", color=TEXT)
    ax_r.text(0.97, 0.97, "pale line: exact\nmarkers: RK4", transform=ax_r.transAxes,
              ha="right", va="top", fontsize=7.5, color=MUTED)

    ax_e.set_xlabel("time $t$")
    ax_e.set_ylabel("absolute error in $r$")
    ax_e.set_title(f"(b)  error, $dt={dt}$", color=TEXT)

    # one legend for the whole figure: (a) and (b) show the same four runs in
    # the same colours, so two legends would be two chances to disagree.
    handles, labels = ax_r.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.10), frameon=False, fontsize=8)

    # convergence: max error against dt, with a dt^4 guide
    dts = np.array([0.08, 0.04, 0.02, 0.01, 0.005])
    errs = []
    for d in dts:
        t, z = simulate_rk4(0.1 + 0j, 0.5, OMEGA, d, 10.0)
        errs.append(np.max(np.abs(np.abs(z) - radius_analytic(t, 0.1, 0.5))))
    errs = np.array(errs)
    ax_c.loglog(dts, errs, "o-", color=SERIES[0], mec="white", mew=0.7, ms=5.5,
                label="measured")
    guide = errs[0] * (dts / dts[0]) ** 4
    ax_c.loglog(dts, guide, color=MUTED, lw=1.4, ls=(0, (4, 3)), label=r"$\propto dt^4$")
    ax_c.set_xticks(dts)
    ax_c.set_xticklabels([f"{d:g}" for d in dts])
    ax_c.xaxis.set_minor_formatter(NullFormatter())
    ax_c.set_xlabel("timestep $dt$")
    ax_c.set_ylabel("max absolute error")
    ax_c.set_title("(c)  fourth-order convergence", color=TEXT)
    ax_c.legend(loc="lower right")

    save(fig, "p2_trajectory.png")

    print("worst absolute error along each trajectory:")
    for k, v in worst.items():
        print(f"  {k:42s} {v:.3e}")
    print("\nconvergence (halving dt should cut the error ~16x):")
    for d, e in zip(dts, errs):
        print(f"  dt={d:<7} max error={e:.4e}")
    print("  ratios:", "  ".join(f"{c/f:.2f}" for c, f in zip(errs[:-1], errs[1:])))


if __name__ == "__main__":
    main()
