"""Random versus quantile frequency sampling: where the apparent offset went.

With N = 100 oscillators and frequencies drawn at random from the Cauchy
distribution, the measured order parameter scatters about the analytic
r = sqrt(1 - K_c/K) by s.d. ~0.04 from one draw to the next. Worse, each draw's
error is nearly the same at every K, because the same frequencies are used
throughout a sweep. So a handful of draws produces whole curves shifted up or
down together, which reads like a systematic finite-size effect. That is how
the deviation in run_finite_size.py looked real, and it was not: over 300
draws the mean deviation at N = 100 was +0.0007 +/- 0.0023.

Sampling the Cauchy at N evenly spaced quantiles instead,

    omega_j = gamma * tan(pi * (q_j - 1/2)),   q_j = (j + 1/2) / N

gives an empirical distribution that matches the target by construction. The
draw-to-draw scatter is removed by design rather than averaged down, and what
is left is the genuine finite-N error, which is tiny.

Figure: figures/p1_scaling.png
    (a) deviation from theory against K/K_c: each random draw as a faint line,
        quantile sampling at N = 100 and N = 800 on top
    (b) the spread of random draws at one coupling, with the quantile results
        marked

Takes a few minutes; progress is printed as it goes.

Run:  python "C:\\Python-Deco-Project\\p1_Kuramoto\\run_scaling.py"
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from kuramoto import (
    simulate,
    mean_field_r,
    critical_coupling_cauchy,
    sample_frequencies_cauchy,
)

GAMMA = 0.5
K_RATIOS = np.array([1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
K_HIST = 2.5                     # coupling for panel (b); must be in K_RATIOS
N_RANDOM = 100
N_DRAWS_SWEEP = 8                # random draws shown as lines in panel (a)
N_DRAWS_EXTRA = 32               # further draws at K_HIST only, for panel (b)
QUANTILE_NS = (100, 800)
T_RANDOM = 50.0                  # transient and window for random draws: their
                                 # scatter (~0.04) dwarfs any time-averaging error
T_QUANTILE = 100.0               # quantile runs are cheap and precise, so they get
                                 # the full 100 + 100 used for the original result

BLUE, ORANGE, AQUA, RED = "#257de0", "#f47230", "#00b894", "#ec4647"
MUTED = "#666666"
FIGDIR = Path(__file__).resolve().parent / "figures"


def quantile_cauchy(N, gamma):
    """N deterministic Cauchy frequencies at evenly spaced quantiles."""
    q = (np.arange(N) + 0.5) / N
    return gamma * np.tan(np.pi * (q - 0.5))


def deviation(omega, ratio, seed, t):
    """Measured r minus the analytic r, at K = ratio * K_c."""
    K = ratio * critical_coupling_cauchy(GAMMA)
    r = simulate(omega, K, t_transient=t, t_measure=t,
                 rng=np.random.default_rng(seed))
    return r - mean_field_r(K, GAMMA)


def main():
    total = N_DRAWS_SWEEP * len(K_RATIOS) + N_DRAWS_EXTRA + len(QUANTILE_NS) * len(K_RATIOS)
    done = 0

    def tick(label):
        nonlocal done
        done += 1
        print(f"  [{done:3d}/{total}] {label}", flush=True)

    # random draws: one frequency set per draw, reused across the whole sweep
    random_curves = []
    for d in range(N_DRAWS_SWEEP):
        omega = sample_frequencies_cauchy(N_RANDOM, GAMMA, np.random.default_rng(1000 + d))
        curve = []
        for ratio in K_RATIOS:
            curve.append(deviation(omega, ratio, seed=5000 + d, t=T_RANDOM))
            tick(f"random draw {d + 1}, K/K_c = {ratio}")
        random_curves.append(curve)
    random_curves = np.array(random_curves)

    # quantile sampling: one deterministic run per N and K
    quantile_curves = {}
    for N in QUANTILE_NS:
        omega = quantile_cauchy(N, GAMMA)
        curve = []
        for ratio in K_RATIOS:
            curve.append(deviation(omega, ratio, seed=7, t=T_QUANTILE))
            tick(f"quantile N = {N}, K/K_c = {ratio}")
        quantile_curves[N] = np.array(curve)

    # extra random draws at one coupling, for the spread in panel (b)
    i_hist = int(np.argmin(np.abs(K_RATIOS - K_HIST)))
    spread = list(random_curves[:, i_hist])
    for d in range(N_DRAWS_EXTRA):
        omega = sample_frequencies_cauchy(N_RANDOM, GAMMA, np.random.default_rng(2000 + d))
        spread.append(deviation(omega, K_HIST, seed=6000 + d, t=T_RANDOM))
        tick(f"extra random draw {d + 1}, K/K_c = {K_HIST}")
    spread = np.array(spread)

    # ---- figure -------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e4e4e4", "axes.titlelocation": "left",
        "legend.frameon": False, "savefig.dpi": 130, "savefig.bbox": "tight",
    })
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(10.2, 3.9),
                                     gridspec_kw={"wspace": 0.28})

    for k, curve in enumerate(random_curves):
        ax_a.plot(K_RATIOS, curve, color=MUTED, lw=1.0, alpha=0.45,
                  label=f"random draws, N = {N_RANDOM} (one line each)" if k == 0 else None)
    for N, colour, marker in ((100, ORANGE, "s"), (800, BLUE, "o")):
        ax_a.plot(K_RATIOS, quantile_curves[N], marker=marker, color=colour,
                  mec="white", mew=0.7, ms=6, lw=1.8, label=f"quantile sampling, N = {N}")
    ax_a.axhline(0.0, color=RED, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax_a.set_xlabel(r"coupling $K/K_c$")
    ax_a.set_ylabel(r"$r_{\mathrm{measured}} - r_{\mathrm{theory}}$")
    ax_a.set_title("(a)  each random draw shifts the whole curve")
    ax_a.legend(loc="upper right")

    bins = np.linspace(-0.12, 0.12, 25)
    ax_b.hist(spread, bins=bins, color=MUTED, alpha=0.55, edgecolor="white",
              label=f"{len(spread)} random draws")
    for N, colour, ls in ((100, ORANGE, "-"), (800, BLUE, (0, (4, 2)))):
        ax_b.axvline(quantile_curves[N][i_hist], color=colour, lw=2.2, ls=ls,
                     label=f"quantile, N = {N}")
    ax_b.set_xlabel(r"$r_{\mathrm{measured}} - r_{\mathrm{theory}}$  at  $K/K_c = $" + f"{K_HIST}")
    ax_b.set_ylabel("number of draws")
    ax_b.set_title("(b)  scatter removed by design, not by averaging")
    ax_b.legend(loc="upper right")
    ax_b.text(0.02, 0.97, f"random draws, N = {N_RANDOM}\n"
                          f"mean {spread.mean():+.4f}\n"
                          f"s.d. {spread.std(ddof=1):.4f}",
              transform=ax_b.transAxes, ha="left", va="top", fontsize=8, color=MUTED)

    FIGDIR.mkdir(exist_ok=True)
    path = FIGDIR / "p1_scaling.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"\nwrote {path}\n")

    # ---- printed summary ----------------------------------------------------
    print(f"{'K/K_c':>6} | {'range of ' + str(N_DRAWS_SWEEP) + ' random draws':^19} | "
          f"{'quantile N=100':>14} {'quantile N=800':>14}")
    for i, ratio in enumerate(K_RATIOS):
        col = random_curves[:, i]
        print(f"{ratio:>6} | {col.min():>+8.4f} to {col.max():>+7.4f} | "
              f"{quantile_curves[100][i]:>+14.5f} {quantile_curves[800][i]:>+14.5f}")
    corr = np.mean([np.corrcoef(random_curves[:, i], random_curves[:, j])[0, 1]
                    for i in range(len(K_RATIOS)) for j in range(i + 1, len(K_RATIOS))])
    print("\nThe range is the point of that column. A mean over 8 draws is not")
    print("worth quoting: with s.d. ~0.05 and errors correlated across K it is the")
    print("same trap as the 6-draw figure in run_finite_size.py.")
    print(f"\nRandom draws at K/K_c = {K_HIST}: mean {spread.mean():+.4f}, "
          f"s.d. {spread.std(ddof=1):.4f}, s.e.m. {spread.std(ddof=1) / np.sqrt(len(spread)):.4f}")
    print(f"Average correlation of a draw's error between two couplings: {corr:.2f}")
    print("  (close to 1 means a draw shifts the whole curve together, which is")
    print("   what made six draws look like a systematic offset)")
    worst_800 = np.max(np.abs(quantile_curves[800][K_RATIOS >= 1.5]))
    print(f"Quantile N = 800, worst |deviation| for K/K_c >= 1.5: {worst_800:.5f}")


if __name__ == "__main__":
    main()
