"""THE HEADLINE RESULT OF PROJECT 2: three routes to the same number.

Below the bifurcation the oscillator sits at a stable fixed point and is kept
alive by noise. Its stationary variance can be obtained three completely
different ways:

    1. BY HAND      -- solve J K + K J^T + sigma^2 I = 0 algebraically.
                       Because J + J^T = 2a I, the answer is K = sigma^2/(2|a|) I.
    2. BY SOLVER    -- hand the same Lyapunov equation to scipy and let it
                       factorise its way to K numerically.
    3. BY SIMULATION-- integrate the SDE with Euler-Maruyama and just measure
                       the variance of the resulting trajectories.

If all three agree, then the method the target paper uses is verified at N = 1,
and project 4 is the same equation at 2M x 2M -- more bookkeeping, no new idea.

The two levels of agreement in panel (b) are the point. The solver reproduces
the closed form to MACHINE PRECISION, because they are the same equation solved
two ways. The simulation agrees only to SAMPLING ACCURACY, roughly a percent,
because it is an independent physical check with finite statistics. Confusing
those two kinds of agreement is how people fool themselves.

Figure: figures/p2_lyapunov_agreement.png
Run:  python "C:\\Python-Deco-Project\\p2_stuart_landau\\run_lyapunov_agreement.py"
"""

import numpy as np

from plotstyle import apply_style, save, SERIES, MUTED, TEXT
import matplotlib.pyplot as plt

from stuart_landau import (
    simulate_euler_maruyama,
    stationary_covariance_lyapunov,
    stationary_variance_analytic,
    stationary_variance_euler_maruyama,
)

OMEGA = 0.5
SIGMA = 0.02
A_VALUES = (-4.0, -2.0, -1.0, -0.5)
N_OSC = 32
N_BATCHES = 4
TARGET_BIAS = 0.003      # choose dt so the scheme's own bias is ~0.3%


def timestep_for(a, omega, target_bias=TARGET_BIAS):
    """Pick dt so Euler-Maruyama's relative variance bias is about target_bias.

    The bias is (a^2 + omega^2) dt / (2|a|), so invert that. Using a fixed dt
    for every a would make the fast-decaying runs accurate and the slow ones
    biased, or waste enormous effort on the fast ones.
    """
    return target_bias * 2.0 * abs(a) / (a ** 2 + omega ** 2)


def measure_variance(a, omega, sigma, dt, n_osc, t_max, burn, seed, n_batches):
    """Return (mean, standard error) of the per-component stationary variance.

    One variance estimate per batch, then the scatter across batches gives an
    honest error bar -- rather than quoting an error from a formula that
    assumes samples are independent when consecutive timesteps plainly are not.
    """
    estimates = []
    for b in range(n_batches):
        rng = np.random.default_rng(seed + 10_000 * b)
        t, z = simulate_euler_maruyama(np.zeros(n_osc, dtype=complex),
                                       a, omega, sigma, dt, t_max, rng)
        kept = z[t >= burn]
        estimates.append(0.5 * float(np.mean(kept.real ** 2) + np.mean(kept.imag ** 2)))
    estimates = np.array(estimates)
    return estimates.mean(), estimates.std(ddof=1) / np.sqrt(n_batches)


def main():
    apply_style()

    closed, solver, measured, errors, dts = [], [], [], [], []
    for a in A_VALUES:
        tau = 1.0 / abs(a)                      # correlation time
        dt = timestep_for(a, OMEGA)
        burn, span = 8.0 * tau, 120.0 * tau
        m, e = measure_variance(a, OMEGA, SIGMA, dt, N_OSC, burn + span, burn,
                                seed=4242, n_batches=N_BATCHES)
        closed.append(stationary_variance_analytic(a, SIGMA))
        solver.append(stationary_covariance_lyapunov(a, OMEGA, SIGMA)[0, 0])
        measured.append(m)
        errors.append(e)
        dts.append(dt)

    closed = np.array(closed); solver = np.array(solver)
    measured = np.array(measured); errors = np.array(errors)
    mod_a = np.abs(np.array(A_VALUES))

    fig = plt.figure(figsize=(9.6, 3.9))
    gs = fig.add_gridspec(1, 2, wspace=0.30)

    # (a) all three, on top of each other
    ax = fig.add_subplot(gs[0, 0])
    grid = np.linspace(mod_a.min() * 0.85, mod_a.max() * 1.15, 200)
    ax.plot(grid, SIGMA ** 2 / (2 * grid), color=MUTED, lw=1.6, ls=(0, (4, 3)),
            zorder=2, label=r"1. by hand, $\sigma^2/2|a|$")
    ax.plot(mod_a, solver, "s", color=SERIES[0], mec="white", mew=0.8, ms=9,
            ls="none", zorder=3, label="2. scipy Lyapunov solver")
    ax.errorbar(mod_a, measured, yerr=errors, fmt="o", color=SERIES[1],
                mec="white", mew=0.7, ms=5.5, elinewidth=1.4, capsize=3,
                zorder=4, label="3. stochastic simulation")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(mod_a); ax.set_xticklabels([f"{v:g}" for v in mod_a])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_xlabel(r"$|a|$  (distance below the bifurcation)")
    ax.set_ylabel("stationary variance per component")
    ax.set_title("(a)  three methods, one answer", color=TEXT)
    ax.legend(loc="upper right")

    # (b) how well each agrees, and why they differ
    ax = fig.add_subplot(gs[0, 1])
    dev_solver = np.maximum(np.abs(solver / closed - 1.0), 1e-17)
    dev_sim = np.abs(measured / closed - 1.0)
    ax.plot(mod_a, dev_solver, "s-", color=SERIES[0], mec="white", mew=0.8,
            ms=9, lw=1.6, zorder=3, label="solver vs closed form")
    ax.plot(mod_a, dev_sim, "o-", color=SERIES[1], mec="white", mew=0.7,
            ms=5.5, lw=1.6, zorder=3, label="simulation vs closed form")
    ax.plot(mod_a, errors / closed, color=MUTED, lw=1.4, ls=(0, (4, 3)),
            zorder=2, label="simulation's own error bar")
    ax.axhline(2.2e-16, color=MUTED, lw=0.9, ls=(0, (1, 3)), zorder=1)
    ax.text(mod_a.max(), 3e-16, "double precision", ha="right", va="bottom",
            fontsize=7.5, color=MUTED)
    # the solver's deviation is genuinely 0.0 at most points, which cannot be
    # drawn on a log axis -- say so rather than letting it look like 1e-17
    ax.text(mod_a.min(), 2.2e-17, "solver deviation is exactly zero;\n"
            "drawn at the axis floor", ha="left", va="bottom",
            fontsize=7.5, color=MUTED)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(mod_a); ax.set_xticklabels([f"{v:g}" for v in mod_a])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(1e-17, 1.0)
    ax.set_xlabel(r"$|a|$")
    ax.set_ylabel("relative deviation from closed form")
    ax.set_title("(b)  exact agreement vs statistical agreement", color=TEXT)
    ax.legend(loc="center right")

    save(fig, "p2_lyapunov_agreement.png")

    print(f"omega = {OMEGA}, sigma = {SIGMA}, "
          f"{N_BATCHES} batches of {N_OSC} oscillators each\n")
    print(f"{'a':>6} {'dt':>9} {'1. by hand':>13} {'2. solver':>13} "
          f"{'3. simulation':>15} {'2 vs 1':>10} {'3 vs 1':>9}")
    for i, a in enumerate(A_VALUES):
        print(f"{a:>6.2f} {dts[i]:>9.5f} {closed[i]:>13.6e} {solver[i]:>13.6e} "
              f"{measured[i]:>9.6e}+-{errors[i]:.0e} "
              f"{solver[i]/closed[i]-1:>10.1e} {measured[i]/closed[i]-1:>+9.4f}")

    print("\nThe solver agrees with the hand calculation to machine precision:")
    print(f"  worst relative deviation {np.max(dev_solver):.2e}")
    print("They are the same equation, so anything else would be a bug.\n")
    print("The simulation agrees to within its sampling error:")
    for i, a in enumerate(A_VALUES):
        n_sigma = abs(measured[i] - closed[i]) / errors[i]
        print(f"  a={a:<6} deviation {measured[i]/closed[i]-1:+.4f}, "
              f"error bar {errors[i]/closed[i]:.4f}  ->  {n_sigma:.1f} sigma")
    print("\nResidual bias is expected and known: Euler-Maruyama's own stationary")
    print("variance sits above the continuum one by (a^2+omega^2)dt/(2|a|), which")
    print("dt was chosen to hold near {:.1%}:".format(TARGET_BIAS))
    for i, a in enumerate(A_VALUES):
        pred = stationary_variance_euler_maruyama(a, OMEGA, SIGMA, dts[i])
        print(f"  a={a:<6} scheme variance / continuum = {pred/closed[i]:.5f}")


if __name__ == "__main__":
    main()
