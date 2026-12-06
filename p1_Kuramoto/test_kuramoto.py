"""Tests for project 1. Each checks the code against a result known analytically.

    python -m pytest test_kuramoto.py -v      (~2.5 min; the transition tests are slow)
"""

import numpy as np
import pytest

from kuramoto import (
    critical_coupling_cauchy,
    kuramoto_derivative,
    mean_field_r,
    order_parameter,
    quantile_cauchy,
    sample_frequencies_cauchy,
    simulate,
)

# --------------------------------------------------------------------------- #
#  order_parameter
# --------------------------------------------------------------------------- #


def test_order_parameter_identical_phases_gives_r_one():
    theta = np.full(50, 0.7)
    r, psi = order_parameter(theta)
    assert r == pytest.approx(1.0)
    assert psi == pytest.approx(0.7)


def test_order_parameter_antiphase_pair_cancels():
    r, _ = order_parameter(np.array([0.0, np.pi]))
    assert r == pytest.approx(0.0, abs=1e-12)


def test_order_parameter_equally_spaced_cancels():
    N = 64
    theta = np.arange(N) * 2 * np.pi / N
    r, _ = order_parameter(theta)
    assert r == pytest.approx(0.0, abs=1e-12)


def test_order_parameter_known_value():
    # z = (e^{i0} + e^{i pi/2}) / 2 = (1 + i)/2  ->  r = 1/sqrt(2), psi = pi/4
    r, psi = order_parameter(np.array([0.0, np.pi / 2]))
    assert r == pytest.approx(1 / np.sqrt(2))
    assert psi == pytest.approx(np.pi / 4)


def test_order_parameter_is_invariant_to_phase_wrapping():
    rng = np.random.default_rng(0)
    theta = rng.uniform(0, 2 * np.pi, 100)
    r1, psi1 = order_parameter(theta)
    r2, psi2 = order_parameter(theta + 2 * np.pi * rng.integers(-5, 6, 100))
    assert r1 == pytest.approx(r2)
    assert np.cos(psi1 - psi2) == pytest.approx(1.0)


def test_order_parameter_finite_size_floor_scales_as_one_over_sqrt_N():
    """Incoherent r is ~1/sqrt(N), not 0. Check the scaling over a 100x range in N."""
    rng = np.random.default_rng(1)
    for N in (100, 10_000):
        rs = [order_parameter(rng.uniform(0, 2 * np.pi, N))[0] for _ in range(200)]
        # E[r] = sqrt(pi)/(2*sqrt(N)) for a 2D random walk of N unit steps.
        assert np.mean(rs) == pytest.approx(np.sqrt(np.pi) / (2 * np.sqrt(N)), rel=0.15)


# --------------------------------------------------------------------------- #
#  kuramoto_derivative
# --------------------------------------------------------------------------- #


def test_derivative_with_zero_coupling_is_just_omega():
    rng = np.random.default_rng(2)
    theta = rng.uniform(0, 2 * np.pi, 20)
    omega = rng.normal(size=20)
    assert kuramoto_derivative(theta, omega, K=0.0) == pytest.approx(omega)


def test_derivative_vanishes_for_synchronised_identical_oscillators():
    theta = np.full(10, 1.3)
    omega = np.zeros(10)
    assert kuramoto_derivative(theta, omega, K=2.0) == pytest.approx(
        np.zeros(10), abs=1e-12
    )


def test_derivative_matches_explicit_double_sum():
    """The mean-field form must equal the O(N^2) definition exactly.

    This is the test that catches a wrong sign or a missing 1/N.
    """
    rng = np.random.default_rng(3)
    N, K = 40, 1.7
    theta = rng.uniform(0, 2 * np.pi, N)
    omega = rng.normal(size=N)

    brute = omega + (K / N) * np.array(
        [np.sum(np.sin(theta - theta[i])) for i in range(N)]
    )
    assert kuramoto_derivative(theta, omega, K) == pytest.approx(brute)


# --------------------------------------------------------------------------- #
#  simulate
# --------------------------------------------------------------------------- #


def test_simulate_uncoupled_stays_at_finite_size_floor():
    rng = np.random.default_rng(4)
    omega = sample_frequencies_cauchy(500, gamma=1.0, rng=rng)
    r = simulate(omega, K=0.0, t_transient=20.0, t_measure=40.0, rng=rng)
    assert r < 0.15


def test_simulate_strong_coupling_synchronises():
    rng = np.random.default_rng(5)
    omega = sample_frequencies_cauchy(500, gamma=1.0, rng=rng)
    r = simulate(omega, K=20.0, t_transient=20.0, t_measure=40.0, rng=rng)
    assert r > 0.85


def test_simulate_is_converged_in_timestep():
    """Halving dt must not change the answer. Catches an unstable or wrong integrator."""
    rng = np.random.default_rng(6)
    omega = sample_frequencies_cauchy(400, gamma=1.0, rng=rng)
    theta0 = np.random.default_rng(7).uniform(0, 2 * np.pi, 400)
    kw = dict(K=5.0, t_transient=30.0, t_measure=30.0, theta0=theta0)
    assert simulate(omega, dt=0.01, **kw) == pytest.approx(
        simulate(omega, dt=0.005, **kw), abs=2e-3
    )


def test_simulate_reproduces_the_analytic_transition():
    """Measured r(K) matches sqrt(1 - K_c/K) above onset, with random frequencies.

    The tolerance is loose (0.05) because a single random draw scatters r by
    s.d. ~0.04; the quantile test below is the tight version.
    """
    gamma, N = 1.0, 3000
    K_c = critical_coupling_cauchy(gamma)
    rng = np.random.default_rng(8)
    omega = sample_frequencies_cauchy(N, gamma=gamma, rng=rng)

    for ratio in (1.5, 2.0, 3.0, 4.0):
        K = ratio * K_c
        measured = simulate(
            omega, K=K, dt=0.01, t_transient=150.0, t_measure=150.0, rng=rng
        )
        assert measured == pytest.approx(mean_field_r(K, gamma), abs=0.05), (
            f"K/K_c = {ratio}: measured r = {measured:.4f}, "
            f"theory = {mean_field_r(K, gamma):.4f}"
        )


def test_simulate_onset_is_near_K_c():
    """Below onset r sits at the finite-size floor; above it, r grows clearly."""
    gamma, N = 1.0, 3000
    K_c = critical_coupling_cauchy(gamma)
    rng = np.random.default_rng(9)
    omega = sample_frequencies_cauchy(N, gamma=gamma, rng=rng)

    kw = dict(dt=0.01, t_transient=150.0, t_measure=150.0, rng=rng)
    r_below = simulate(omega, K=0.6 * K_c, **kw)
    r_above = simulate(omega, K=1.6 * K_c, **kw)
    assert r_below < 0.15
    assert r_above > 0.5


# --------------------------------------------------------------------------- #
#  quantile sampling
# --------------------------------------------------------------------------- #


def test_quantile_cauchy_hits_the_intended_quantiles():
    """Each frequency sits exactly at its quantile of the Cauchy CDF."""
    gamma, N = 0.7, 50
    omega = quantile_cauchy(N, gamma)
    cdf = 0.5 + np.arctan(omega / gamma) / np.pi
    assert cdf == pytest.approx((np.arange(N) + 0.5) / N)
    assert omega == pytest.approx(-omega[::-1])          # symmetric about zero


def test_simulate_matches_theory_with_quantile_sampling():
    """THE RESULT. With sampling noise removed, agreement is ~25x tighter."""
    gamma, N = 1.0, 800
    K_c = critical_coupling_cauchy(gamma)
    omega = quantile_cauchy(N, gamma)
    for ratio in (1.5, 2.0, 3.5):
        K = ratio * K_c
        measured = simulate(omega, K=K, t_transient=60.0, t_measure=60.0,
                            rng=np.random.default_rng(1))
        assert measured == pytest.approx(mean_field_r(K, gamma), abs=0.002)