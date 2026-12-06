"""When is the linear noise approximation allowed? -- the project 4 question.

The target paper's whole numerical method is a linear noise approximation about
the origin: build the Jacobian, solve a Lyapunov equation, read functional
connectivity off the stationary covariance. That drops the cubic term, so it is
only valid while |z|^2 stays small compared with |a|.

The full nonlinear system has an exact stationary density (the drift is a
gradient flow plus a rotation that leaves the density alone), so the cost of
dropping the cubic term can be computed rather than guessed. It depends on one
dimensionless number:

    epsilon = sigma^2 / a^2

Figure: figures/p2_lna_validity.png
    (a) exact variance / linearised variance against epsilon, with simulation
        points on top and the paper's working point a = -0.02 marked for
        several noise amplitudes
    (b) the same thing as the error you would make in the standard deviation

Run:  python "C:\\Python-Deco-Project\\p2_stuart_landau\\run_lna_validity.py"
"""

import numpy as np

from plotstyle import apply_style, save, SERIES, MUTED, TEXT
import matplotlib.pyplot as plt

from stuart_landau import (
    simulate_euler_maruyama,
    stationary_variance_analytic,
    stationary_variance_nonlinear,
    linear_noise_validity,
)


def measure_variance(a, omega, sigma, dt, n_osc, t_max, burn, seed):
    rng = np.random.default_rng(seed)
    t, z = simulate_euler_maruyama(np.zeros(n_osc, dtype=complex),
                                   a, omega, sigma, dt, t_max, rng)
    kept = z[t >= burn]
    return 0.5 * (np.var(kept.real) + np.var(kept.imag))


def main():
    apply_style()

    eps = np.logspace(-4, 1.0, 120)
    ratio = np.array([linear_noise_validity(-1.0, np.sqrt(e)) for e in eps])

    # confirm the universal curve with direct simulation at a few points
    sim_eps, sim_ratio = [], []
    for a, sigma, dt in ((-1.0, 0.1, 0.002), (-1.0, 0.3, 0.002),
                         (-1.0, 0.5, 0.001), (-0.5, 0.3, 0.001)):
        m = measure_variance(a, 0.5, sigma, dt, 32, 90.0, 10.0, seed=77)
        sim_eps.append(sigma ** 2 / a ** 2)
        sim_ratio.append(m / stationary_variance_analytic(a, sigma))

    fig = plt.figure(figsize=(9.6, 3.8))
    gs = fig.add_gridspec(1, 2, wspace=0.28)

    ax = fig.add_subplot(gs[0, 0])
    ax.semilogx(eps, ratio, color=SERIES[0], lw=2.2, zorder=2,
                label="exact / linearised")
    ax.plot(sim_eps, sim_ratio, "o", color=SERIES[1], mec="white", mew=0.7, ms=6,
            ls="none", zorder=4, label="Euler-Maruyama")
    ax.axhline(1.0, color=MUTED, lw=0.9, ls=(0, (1, 3)), zorder=1)
    ax.axhline(0.95, color=SERIES[3], lw=1.4, ls=(0, (4, 3)), zorder=3,
               label="5% error")
    ax.set_xlabel(r"$\epsilon = \sigma^2 / a^2$")
    ax.set_ylabel("variance ratio, exact / linearised")
    ax.set_ylim(0, 1.08)
    ax.set_title("(a)  the cost of dropping the cubic term", color=TEXT)
    ax.legend(loc="lower left")

    # where does 5% sit?
    eps_5pc = float(np.interp(-0.95, -ratio, eps))
    ax.text(0.97, 0.30, f"5% error at $\\epsilon \\approx {eps_5pc:.3f}$\n"
            "markers carry ~1% Euler-Maruyama\ndiscretisation bias",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=MUTED)

    ax = fig.add_subplot(gs[0, 1])
    a_paper = -0.02
    sigmas = np.logspace(-4, -1.2, 60)
    r_paper = np.array([linear_noise_validity(a_paper, s) for s in sigmas])
    ax.semilogx(sigmas, r_paper, color=SERIES[0], lw=2.2, zorder=2,
                label=r"$a=-0.02$ (paper's working point)")
    ax.axhline(0.95, color=SERIES[3], lw=1.4, ls=(0, (4, 3)), zorder=3, label="5% error")
    sigma_5pc = float(np.interp(-0.95, -r_paper, sigmas))
    ax.axvline(sigma_5pc, color=MUTED, lw=1.0, ls=(0, (1, 3)), zorder=1)
    ax.annotate(rf"$\sigma \approx {sigma_5pc:.4f}$", xy=(sigma_5pc, 0.5),
                xytext=(6, 0), textcoords="offset points", fontsize=7.5,
                color=MUTED, va="center")
    ax.set_xlabel(r"noise amplitude $\sigma$")
    ax.set_ylabel("variance ratio, exact / linearised")
    ax.set_ylim(0, 1.08)
    ax.set_title("(b)  how small must $\\sigma$ be at $a=-0.02$?", color=TEXT)
    ax.legend(loc="lower left")

    save(fig, "p2_lna_validity.png")

    print("Universal curve: the ratio depends only on epsilon = sigma^2/a^2.")
    print(f"  5% error at epsilon ~ {eps_5pc:.4f}")
    print(f"  at a = -0.02 that means sigma < {sigma_5pc:.5f}\n")
    print("Simulation check of the universal curve:")
    for (a, sigma, _), e, r in zip(
            ((-1.0, 0.1, 0), (-1.0, 0.3, 0), (-1.0, 0.5, 0), (-0.5, 0.3, 0)),
            sim_eps, sim_ratio):
        print(f"  a={a:<6} sigma={sigma:<5} eps={e:<8.4f} measured ratio={r:.4f} "
              f"exact={linear_noise_validity(a, sigma):.4f}")
    print("\nThe paper's working point, a = -0.02, for a range of sigma:")
    for s in (0.02, 0.01, 0.004, 0.002, 0.001):
        print(f"  sigma={s:<7} eps={s**2/a_paper**2:<9.4f} "
              f"linear={stationary_variance_analytic(a_paper, s):.4e} "
              f"exact={stationary_variance_nonlinear(a_paper, s):.4e} "
              f"ratio={linear_noise_validity(a_paper, s):.4f}")
    print("\nNOTE: in the network model the diagonal of the Jacobian is a - S_i,")
    print("not a, so the effective decay rate is larger and the approximation is")
    print("correspondingly safer. Check that before concluding anything about the")
    print("paper -- this single-oscillator bound is the pessimistic case.")


if __name__ == "__main__":
    main()
