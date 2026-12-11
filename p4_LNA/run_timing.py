"""
How long does one Lyapunov solve take on this machine, and which method is
faster? Project 7 will repeat this solve many times while it fits G, so the
answer decides how that fit is designed.

Builds the paper-shaped nested network (n = 40 nodes per region, k = 20,
p_local = 0.2, p_inter = 0.1, a = -0.02, omega in 0.008-0.08 Hz, G = 0.05) on
a made-up SC, at increasing numbers of regions, and times both solvers from
lna.py. Also prints how far apart their answers are.

    python "C:\\Python-Deco-Project\\p4_LNA\\run_timing.py"          # 10, 20, 30 regions
    python "C:\\Python-Deco-Project\\p4_LNA\\run_timing.py" --big    # adds 40 regions (slow)
    python "C:\\Python-Deco-Project\\p4_LNA\\run_timing.py" --eigen-only --regions 68 86
                                      # brain scale, eigen method only

Nothing is saved; paste the printed table back into the chat.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lna  # noqa: E402

N_NODES, K_DEGREE, P_LOCAL, P_INTER = 40, 20, 0.2, 0.1
A_NODE, G, SIGMA = -0.02, 0.05, 1.0
OMEGA_BAND = (2 * np.pi * 0.008, 2 * np.pi * 0.08)       # rad/s


def build(n_regions, seed):
    rng = np.random.default_rng(seed)
    SC = lna.synthetic_sc(n_regions, rng)
    C = lna.nested_connectivity(SC, N_NODES, K_DEGREE, P_LOCAL, P_INTER, rng)
    omega = lna.expand_to_nodes(rng.uniform(*OMEGA_BAND, n_regions), N_NODES)
    return lna.network_jacobian(A_NODE, omega, G, C)


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - t0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--big", action="store_true", help="also run 40 regions (2M = 3200)")
    parser.add_argument("--eigen-only", action="store_true",
                        help="time only covariance_eigen (Bartels-Stewart is too slow at brain scale)")
    parser.add_argument("--regions", type=int, nargs="+", help="numbers of regions to run")
    args = parser.parse_args()
    sizes = args.regions or ([10, 20, 30] + ([40] if args.big else []))

    if args.eigen_only:
        print("regions    2M   eigen (s)   largest |K| entry   symmetric to")
        for n_regions in sizes:
            J = build(n_regions, seed=20261208 + n_regions)
            print(f"  (solving {n_regions} regions, eigen method only...)", flush=True)
            K, t = timed(lna.covariance_eigen, J, SIGMA)
            asym = np.abs(K - K.T).max() / np.abs(K).max()
            print(f"{n_regions:7d} {J.shape[0]:5d}   {t:9.1f}   {np.abs(K).max():17.4g}   {asym:12.1e}", flush=True)
        return

    print("regions    2M   Bartels-Stewart (s)   eigen (s)   max relative difference")
    for n_regions in sizes:
        J = build(n_regions, seed=20261208 + n_regions)
        print(f"  (solving {n_regions} regions...)", flush=True)
        K_bs, t_bs = timed(lna.covariance_bartels_stewart, J, SIGMA)
        K_eig, t_eig = timed(lna.covariance_eigen, J, SIGMA)
        diff = np.abs(K_eig - K_bs).max() / np.abs(K_bs).max()
        print(f"{n_regions:7d} {J.shape[0]:5d}   {t_bs:19.1f}   {t_eig:9.1f}   {diff:23.1e}", flush=True)


if __name__ == "__main__":
    main()
