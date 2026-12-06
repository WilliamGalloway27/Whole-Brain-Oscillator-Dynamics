"""The supercritical Hopf bifurcation: a stable point becomes a limit cycle.

Figure: figures/p2_bifurcation.png
    (a) measured attractor amplitude against the analytic sqrt(a) branch,
        with the origin drawn solid where stable and dashed where unstable
    (b) phase portraits either side of the bifurcation

Run:  python "C:\\Python-Deco-Project\\p2_stuart_landau\\run_bifurcation.py"
"""

import numpy as np

from plotstyle import apply_style, save, BLUE, ORANGE, AQUA, MUTED, TEXT
import matplotlib.pyplot as plt

from stuart_landau import simulate_rk4, limit_cycle_radius

OMEGA = 1.0
DT = 0.005
T_MAX = 300.0


def measure_attractor_amplitude(a, r0=0.01):
    """Mean |z| over the last few time units, after transients have died."""
    _, z = simulate_rk4(r0 + 0j, a, OMEGA, DT, T_MAX)
    return float(np.mean(np.abs(z[-400:])))


def main():
    apply_style()

    a_values = np.concatenate([np.linspace(-0.6, -0.02, 12), np.linspace(0.02, 1.2, 22)])
    measured = np.array([measure_attractor_amplitude(a) for a in a_values])

    fig = plt.figure(figsize=(10.0, 4.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.32)
    ax = fig.add_subplot(gs[0, 0])

    a_fine = np.linspace(-0.6, 1.2, 400)
    ax.plot(a_fine, limit_cycle_radius(a_fine), color=BLUE, lw=2.4, zorder=2,
            label=r"stable limit cycle, $r=\sqrt{a}$")
    ax.plot(a_fine[a_fine <= 0], np.zeros((a_fine <= 0).sum()), color=AQUA, lw=2.4,
            zorder=2, label="origin, stable")
    ax.plot(a_fine[a_fine > 0], np.zeros((a_fine > 0).sum()), color=AQUA, lw=2.0,
            ls=(0, (3, 3)), zorder=2, label="origin, unstable")
    ax.plot(a_values, measured, "o", color=ORANGE, mec="white", mew=0.7, ms=5.5,
            zorder=3, label="measured (RK4)")

    ax.axvline(0.0, color=MUTED, lw=0.8, ls=(0, (1, 3)), zorder=1)
    ax.set_xlabel("bifurcation parameter $a$")
    ax.set_ylabel(r"attractor amplitude $|z|$")
    ax.set_title("(a)  amplitude grows as $\\sqrt{a}$", color=TEXT)
    ax.legend(loc="upper left")

    # worst deviation above the bifurcation, printed on the figure
    above = a_values > 0
    worst = np.max(np.abs(measured[above] - np.sqrt(a_values[above])))
    ax.text(0.98, 0.16, f"worst deviation above $a=0$: {worst:.1e}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=MUTED)

    # phase portraits
    for col, a, label in ((1, -0.3, "(b)  $a=-0.3$: spiral into the origin"),
                          (2, 0.5, "(c)  $a=+0.5$: spiral onto the cycle")):
        axp = fig.add_subplot(gs[0, col])
        for r0, theta0 in ((1.25, 0.0), (1.25, 2.2), (1.25, 4.4), (0.08, 1.0), (0.08, 3.9)):
            z0 = r0 * np.exp(1j * theta0)
            _, z = simulate_rk4(z0, a, OMEGA, 0.002, 30.0)
            axp.plot(z.real, z.imag, color=BLUE, lw=1.1, alpha=0.75, zorder=2)
        if a > 0:
            th = np.linspace(0, 2 * np.pi, 400)
            axp.plot(np.sqrt(a) * np.cos(th), np.sqrt(a) * np.sin(th),
                     color=ORANGE, lw=2.2, ls=(0, (4, 2)), zorder=3,
                     label=r"$r=\sqrt{a}$")
            axp.legend(loc="upper right")
        axp.plot([0], [0], "o", color=AQUA, mec="white", mew=0.8, ms=6, zorder=4)
        axp.set_aspect("equal")
        axp.set_xlim(-1.4, 1.4)
        axp.set_ylim(-1.4, 1.4)
        axp.set_xlabel("$x$")
        axp.set_ylabel("$y$")
        axp.set_title(label, color=TEXT, fontsize=9)

    save(fig, "p2_bifurcation.png")

    print(f"a values tested: {len(a_values)}")
    print(f"worst |measured - sqrt(a)| for a > 0: {worst:.3e}")
    below = ~above
    print(f"max |z| at the attractor for a < 0:    {np.max(measured[below]):.3e}")


if __name__ == "__main__":
    main()
