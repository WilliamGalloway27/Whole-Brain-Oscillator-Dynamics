"""
Specification for project 2, expressed as tests.

Every test below encodes an analytic result. None of them checks that a plot
looks plausible. Run them with

    python -m pytest "C:\\Python-Deco-Project\\p2_stuart_landau\\test_stuart_landau.py" -v

Groups:

    A  sl_derivative
    B  simulate_rk4, deterministic
    C  jacobian
    D  stationary_covariance_lyapunov
    E  simulate_euler_maruyama, stochastic

Tests marked `stochastic` measure statistics from seeded simulations, so they
are deterministic but slower. Add `-k "not stochastic"` to skip them.
"""

import numpy as np
import pytest

from stuart_landau import (
    sl_derivative,
    simulate_rk4,
    simulate_euler_maruyama,
    jacobian,
    stationary_covariance_lyapunov,
    radius_analytic,
    limit_cycle_radius,
    stationary_variance_analytic,
    stationary_variance_nonlinear,
    stationary_variance_euler_maruyama,
)


# =====================================================================
#  A. The derivative
# =====================================================================

def test_derivative_vanishes_at_the_origin():
    """z = 0 is a fixed point for every a and omega. It never stops being one."""
    for a in (-1.0, 0.0, 1.0):
        for omega in (0.0, 2.0):
            assert sl_derivative(0.0 + 0.0j, a, omega) == pytest.approx(0.0 + 0.0j, abs=1e-15)


def test_derivative_matches_the_cartesian_form():
    """Independent check against
           dx/dt = (a - x^2 - y^2) x - omega y
           dy/dt = (a - x^2 - y^2) y + omega x
    written out separately, so an error in |z|^2 cannot hide.
    """
    a, omega = -0.3, 1.7
    for x, y in ((0.4, -0.9), (1.2, 0.0), (0.0, 2.1), (-0.7, -0.2)):
        got = sl_derivative(complex(x, y), a, omega)
        s = a - x * x - y * y
        assert got.real == pytest.approx(s * x - omega * y, rel=1e-13, abs=1e-15)
        assert got.imag == pytest.approx(s * y + omega * x, rel=1e-13, abs=1e-15)


def test_derivative_splits_into_radial_and_angular_parts():
    """Projecting dz/dt onto z recovers the polar equations exactly:
           Re(conj(z) dz/dt) = r  dr/dt = (a - r^2) r^2
           Im(conj(z) dz/dt) = r^2 dtheta/dt = omega r^2
    This is the decoupling that makes the whole model tractable.
    """
    a, omega = 0.6, 2.3
    for z in (0.3 + 0.4j, -1.1 + 0.2j, 0.05 - 0.05j):
        dz = sl_derivative(z, a, omega)
        r2 = abs(z) ** 2
        assert (np.conj(z) * dz).real == pytest.approx((a - r2) * r2, rel=1e-12, abs=1e-15)
        assert (np.conj(z) * dz).imag == pytest.approx(omega * r2, rel=1e-12, abs=1e-15)


def test_derivative_on_the_limit_cycle_is_pure_rotation():
    """At r = sqrt(a) the radial part is exactly zero, so dz/dt = i*omega*z."""
    for a in (0.25, 1.0, 2.0):
        omega = 1.4
        z = complex(float(limit_cycle_radius(a)), 0.0)
        dz = sl_derivative(z, a, omega)
        assert dz == pytest.approx(1j * omega * z, abs=1e-13)


def test_derivative_vectorises_over_an_array():
    """The same function must handle many oscillators at once, elementwise.
    Project 4 needs this; writing it with np.abs gets it for free.
    """
    a, omega = -0.2, 1.1
    zs = np.array([0.0, 0.3 + 0.1j, -0.8 + 0.6j, 2.0 - 1.0j])
    got = sl_derivative(zs, a, omega)
    assert np.shape(got) == (4,)
    for k, z in enumerate(zs):
        assert got[k] == pytest.approx(sl_derivative(z, a, omega), rel=1e-13, abs=1e-15)


# =====================================================================
#  B. RK4 on the deterministic equation
# =====================================================================

@pytest.mark.parametrize("a, r0", [(0.5, 0.05), (0.5, 1.4), (-0.3, 1.5), (-0.3, 0.02)])
def test_rk4_matches_the_exact_radius_over_the_whole_trajectory(a, r0):
    """The strongest available check: the radial equation has a closed-form
    solution, so compare at every single timestep, not just at the end.
    Starting both below and above the attractor catches sign errors.
    """
    t, z = simulate_rk4(r0 + 0j, a, 2.0, 0.005, 20.0)
    err = np.max(np.abs(np.abs(z) - radius_analytic(t, r0, a)))
    assert err < 1e-8


def test_rk4_matches_the_exact_radius_at_the_bifurcation():
    """At a = 0 exactly, decay is the power law r0/sqrt(1 + 2 r0^2 t), not an
    exponential. Critical slowing down: the one case where the linearisation
    about the origin tells you nothing, because the linear term is gone.
    """
    t, z = simulate_rk4(1.0 + 0j, 0.0, 2.0, 0.005, 40.0)
    err = np.max(np.abs(np.abs(z) - radius_analytic(t, 1.0, 0.0)))
    assert err < 1e-9


def test_rk4_phase_winds_at_omega_whatever_the_amplitude_does():
    """dtheta/dt = omega exactly, independent of a and of r. The unwrapped
    phase must be a straight line of slope omega even while the amplitude is
    still relaxing.
    """
    for a in (0.5, -0.1, 0.0):
        omega = 2.5
        t, z = simulate_rk4(0.3 + 0j, a, omega, 0.001, 10.0)
        phase = np.unwrap(np.angle(z))
        assert np.polyfit(t, phase, 1)[0] == pytest.approx(omega, rel=1e-9)
        assert np.max(np.abs(phase - omega * t)) < 1e-7


def test_rk4_converges_at_fourth_order():
    """Halving dt must cut the error by about 16. This is the test that
    distinguishes a correct RK4 from a correct-looking one: a scheme with the
    weights wrong is still convergent, just not at fourth order.
    """
    errs = []
    for dt in (0.08, 0.04, 0.02):
        t, z = simulate_rk4(0.1 + 0j, 0.5, 2.0, dt, 10.0)
        errs.append(np.max(np.abs(np.abs(z) - radius_analytic(t, 0.1, 0.5))))
    for coarse, fine in zip(errs[:-1], errs[1:]):
        assert 10.0 < coarse / fine < 24.0


@pytest.mark.parametrize("a", [0.05, 0.2, 0.8, 1.5])
def test_limit_cycle_radius_scales_as_sqrt_a(a):
    """The universal signature of a supercritical Hopf. Start well inside the
    cycle and let it grow onto the attractor.
    """
    t, z = simulate_rk4(0.01 + 0j, a, 1.0, 0.005, 300.0)
    assert np.mean(np.abs(z[-200:])) == pytest.approx(np.sqrt(a), rel=1e-5)


def test_period_is_two_pi_over_omega_and_independent_of_a():
    """Measured from upward zero crossings of the real part, with linear
    interpolation between samples. The period of a Stuart-Landau limit cycle
    does not depend on its amplitude -- it is not a nonlinear oscillator in
    that sense.
    """
    omega = 2.0
    for a in (0.3, 1.0, 2.5):
        t, z = simulate_rk4(np.sqrt(a) + 0j, a, omega, 0.001, 30.0)
        x = z.real
        idx = np.nonzero((x[:-1] < 0.0) & (x[1:] >= 0.0))[0]
        frac = -x[idx] / (x[idx + 1] - x[idx])
        crossings = t[idx] + frac * (t[idx + 1] - t[idx])
        periods = np.diff(crossings)
        assert np.mean(periods) == pytest.approx(2.0 * np.pi / omega, rel=1e-6)
        assert np.std(periods) < 1e-6


@pytest.mark.parametrize("a", [-0.2, -1.0])
def test_decay_rate_equals_abs_a_near_the_origin(a):
    """Below the bifurcation and close to the origin the cubic term is
    negligible and r(t) ~ r0 exp(a t). Fitting the log slope recovers a.
    """
    t, z = simulate_rk4(1e-3 + 0j, a, 1.0, 0.001, 5.0)
    assert np.polyfit(t, np.log(np.abs(z)), 1)[0] == pytest.approx(a, rel=1e-5)


def test_origin_changes_stability_as_a_crosses_zero():
    """The bifurcation itself. Below zero every initial condition collapses to
    the origin; above zero an arbitrarily small perturbation grows away from it.
    """
    _, z_below = simulate_rk4(0.5 + 0j, -0.4, 1.0, 0.005, 100.0)
    assert abs(z_below[-1]) < 1e-12

    _, z_above = simulate_rk4(1e-6 + 0j, 0.4, 1.0, 0.005, 200.0)
    assert abs(z_above[-1]) == pytest.approx(np.sqrt(0.4), rel=1e-6)


def test_rk4_runs_many_oscillators_independently():
    """Running K oscillators in one array must give exactly what running them
    one at a time gives. If this fails, a shape or broadcasting bug is mixing
    the oscillators together -- which in project 4 would look like coupling
    that is not in the model.
    """
    a, omega, dt, t_max = 0.5, 1.3, 0.005, 10.0
    z0 = np.array([0.05, 0.5, 1.2, -0.3 + 0.4j])
    t, z_all = simulate_rk4(z0, a, omega, dt, t_max)
    assert z_all.shape == (len(t), 4)
    for k in range(4):
        _, z_one = simulate_rk4(z0[k], a, omega, dt, t_max)
        assert np.max(np.abs(z_all[:, k] - z_one)) < 1e-14


# =====================================================================
#  C. The Jacobian
# =====================================================================

def test_jacobian_entries():
    for a, omega in ((-1.0, 0.5), (-0.02, 0.05), (0.3, 4.0)):
        assert jacobian(a, omega) == pytest.approx(np.array([[a, -omega], [omega, a]]))


def test_jacobian_eigenvalues_are_a_plus_minus_i_omega():
    """A Hopf bifurcation IS a complex-conjugate pair crossing the imaginary
    axis. Real part a sets stability, imaginary part omega sets the frequency.
    """
    for a, omega in ((-1.0, 0.5), (-0.02, 0.05), (0.3, 4.0)):
        ev = np.sort_complex(np.linalg.eigvals(jacobian(a, omega)))
        assert ev == pytest.approx(np.sort_complex(np.array([a - 1j * omega, a + 1j * omega])))


def test_jacobian_matches_a_finite_difference_of_the_full_field():
    """Confirms the Jacobian really is the linearisation of sl_derivative and
    not an independently-typed matrix that happens to look right. The cubic
    term has zero derivative at the origin, so differencing the full field
    there must return J.
    """
    a, omega, h = -0.37, 1.9, 1e-5
    fx_p, fx_m = sl_derivative(h + 0j, a, omega), sl_derivative(-h + 0j, a, omega)
    fy_p, fy_m = sl_derivative(1j * h, a, omega), sl_derivative(-1j * h, a, omega)
    numerical = np.array([
        [(fx_p.real - fx_m.real) / (2 * h), (fy_p.real - fy_m.real) / (2 * h)],
        [(fx_p.imag - fx_m.imag) / (2 * h), (fy_p.imag - fy_m.imag) / (2 * h)],
    ])
    assert numerical == pytest.approx(jacobian(a, omega), abs=1e-8)


def test_jacobian_trace_and_determinant():
    """trace = 2a, det = a^2 + omega^2. Both follow from the eigenvalues, and
    trace < 0 with det > 0 is the stability condition for a 2x2 system.
    """
    for a, omega in ((-1.0, 0.5), (-0.02, 0.05), (0.3, 4.0)):
        J = jacobian(a, omega)
        assert np.trace(J) == pytest.approx(2.0 * a)
        assert np.linalg.det(J) == pytest.approx(a ** 2 + omega ** 2)


# =====================================================================
#  D. The Lyapunov equation -- the method of the paper, at N = 1
# =====================================================================

@pytest.mark.parametrize("a, omega, sigma", [(-1.0, 0.5, 0.1), (-0.02, 0.05, 0.01), (-0.5, 10.0, 0.3)])
def test_lyapunov_solution_satisfies_its_own_equation(a, omega, sigma):
    """Residual of J K + K J^T + sigma^2 I. Checks the solver was driven with
    the right sign convention, independently of any closed form.
    """
    J, K = jacobian(a, omega), stationary_covariance_lyapunov(a, omega, sigma)
    residual = J @ K + K @ J.T + sigma ** 2 * np.eye(2)
    assert np.max(np.abs(residual)) < 1e-14 * max(1.0, sigma ** 2 / abs(a))


@pytest.mark.parametrize("a, omega, sigma", [(-1.0, 0.5, 0.1), (-0.02, 0.05, 0.01), (-0.5, 10.0, 0.3)])
def test_lyapunov_matches_the_closed_form(a, omega, sigma):
    """K must come out as (sigma^2/(2|a|)) I, to machine precision. If the
    numerical solver and the hand algebra disagree at N = 1, do not go anywhere
    near a 2M x 2M Jacobian.
    """
    K = stationary_covariance_lyapunov(a, omega, sigma)
    v = stationary_variance_analytic(a, sigma)
    # abs tolerance must scale with v: the off-diagonals are exactly zero in
    # theory, so their numerical floor is set by rounding in entries of size v,
    # not by any fixed absolute number.
    assert K == pytest.approx(v * np.eye(2), rel=1e-12, abs=1e-12 * v)


def test_lyapunov_covariance_is_isotropic_and_omega_independent():
    """x and y have equal variance and zero covariance, and omega does not
    appear in the answer at all -- even though it appears in J. Worth pausing
    on: the frequency is in the dynamics but not in the stationary statistics.
    """
    a, sigma = -0.8, 0.2
    v = stationary_variance_analytic(a, sigma)
    ref = stationary_covariance_lyapunov(a, 0.0, sigma)
    for omega in (0.1, 1.0, 50.0):
        K = stationary_covariance_lyapunov(a, omega, sigma)
        assert K == pytest.approx(ref, rel=1e-12, abs=1e-12 * v)
        assert K[0, 1] == pytest.approx(0.0, abs=1e-12 * v)
        assert K[0, 0] == pytest.approx(K[1, 1], rel=1e-12)


def test_lyapunov_variance_diverges_as_a_approaches_zero():
    """Variance goes as 1/|a|: halving the distance to the bifurcation doubles
    it. This divergence is the reason whole-brain models are parked just below
    the Hopf point -- it is how small noise buys large fluctuations.
    """
    sigma = 0.1
    prev = None
    for a in (-0.4, -0.2, -0.1, -0.05):
        v = stationary_covariance_lyapunov(a, 1.0, sigma)[0, 0]
        assert v == pytest.approx(sigma ** 2 / (2 * abs(a)), rel=1e-12)
        if prev is not None:
            assert v / prev == pytest.approx(2.0, rel=1e-9)
        prev = v


# =====================================================================
#  E. Euler-Maruyama on the stochastic equation
# =====================================================================

def _measure_variance(a, omega, sigma, dt, n_osc, t_max, burn, seed):
    """Per-component stationary variance, pooled over time and oscillators."""
    rng = np.random.default_rng(seed)
    t, z = simulate_euler_maruyama(np.zeros(n_osc, dtype=complex),
                                   a, omega, sigma, dt, t_max, rng)
    kept = z[t >= burn]
    return 0.5 * (np.var(kept.real) + np.var(kept.imag))


def test_em_is_reproducible_with_a_seeded_generator():
    """Same seed, same trajectory, bit for bit. A failure means noise is drawn
    from somewhere other than `rng`, and none of the tests below mean
    anything.
    """
    kw = dict(a=-1.0, omega=1.0, sigma=0.1, dt=0.01, t_max=5.0)
    _, z1 = simulate_euler_maruyama(0j, rng=np.random.default_rng(7), **kw)
    _, z2 = simulate_euler_maruyama(0j, rng=np.random.default_rng(7), **kw)
    _, z3 = simulate_euler_maruyama(0j, rng=np.random.default_rng(8), **kw)
    assert np.array_equal(z1, z2)
    assert not np.array_equal(z1, z3)


def test_em_with_zero_noise_is_first_order_accurate():
    """Set sigma = 0 and Euler-Maruyama reduces to forward Euler, whose error
    halves when dt halves. Compare with the fourth-order result for RK4 above:
    this is the price of the scheme, and it is why the noisy runs need a much
    smaller timestep than the deterministic ones.
    """
    errs = []
    for dt in (0.02, 0.01, 0.005):
        t, z = simulate_euler_maruyama(0.1 + 0j, 0.5, 2.0, 0.0, dt, 10.0,
                                       np.random.default_rng(0))
        errs.append(np.max(np.abs(np.abs(z) - radius_analytic(t, 0.1, 0.5))))
    for coarse, fine in zip(errs[:-1], errs[1:]):
        assert 1.7 < coarse / fine < 2.4


@pytest.mark.stochastic
@pytest.mark.parametrize("omega", [0.0, 0.5, 3.0])
def test_em_variance_matches_the_exact_discrete_map(omega):
    """The measured variance must match what the Euler-Maruyama MAP has, not
    what the continuum equation has. Those differ by a relative
    (a^2 + omega^2) dt / (2|a|), so the measured variance appears to depend on
    omega even though the true stationary variance does not. Comparing against
    the continuum value would need a loose tolerance; comparing against the
    map's exact value allows a tight one. (Background in NOTES.md.)

    sigma is kept small here so that the cubic term is negligible and the
    linear discrete-map formula is the exact answer.
    """
    a, sigma, dt = -1.0, 0.02, 0.01
    measured = _measure_variance(a, omega, sigma, dt, 96, 120.0, 20.0, seed=1000 + int(omega * 10))
    expected = stationary_variance_euler_maruyama(a, omega, sigma, dt)
    assert measured == pytest.approx(expected, rel=0.06)


@pytest.mark.stochastic
def test_em_apparent_omega_dependence_is_discretisation_and_shrinks_with_dt():
    """Same physics seen from the other side: measured against the CONTINUUM
    variance, the discrepancy at omega = 3 shrinks in proportion to dt. A real
    frequency dependence would not.
    """
    a, omega, sigma = -1.0, 3.0, 0.02
    continuum = stationary_variance_analytic(a, sigma)
    bias = {}
    for dt in (0.04, 0.005):
        measured = _measure_variance(a, omega, sigma, dt, 64, 100.0, 20.0, seed=2000 + int(1 / dt))
        predicted = stationary_variance_euler_maruyama(a, omega, sigma, dt)
        assert measured == pytest.approx(predicted, rel=0.08), f"dt={dt}"
        bias[dt] = measured / continuum - 1.0

    # Predicted biases are +25% at dt = 0.04 and +2.6% at dt = 0.005. The
    # thresholds below are deliberately generous: the point is the trend, and
    # the quantitative claim is already made by the assert inside the loop.
    assert bias[0.04] > 0.15
    assert bias[0.005] < 0.10
    assert bias[0.04] > 2.0 * bias[0.005]


@pytest.mark.stochastic
def test_em_variance_matches_the_exact_nonlinear_density():
    """With sigma large enough that |z|^2 is a decent fraction of |a|, the
    cubic term suppresses the variance well below sigma^2/(2|a|). The exact
    answer comes from the Boltzmann stationary density; see
    `stationary_variance_nonlinear`.

    The tolerance here is tighter than the gap to the linearised value, so this
    test genuinely distinguishes the two. That matters: the target paper's
    whole method is the linear approximation, and this is where you find out
    what it costs.
    """
    a, omega, sigma, dt = -1.0, 0.5, 0.3, 0.002
    measured = _measure_variance(a, omega, sigma, dt, 32, 90.0, 10.0, seed=3001)
    exact = stationary_variance_nonlinear(a, sigma)
    linear = stationary_variance_analytic(a, sigma)
    assert measured == pytest.approx(exact, rel=0.08)
    assert abs(measured / exact - 1.0) < abs(measured / linear - 1.0)


@pytest.mark.stochastic
def test_em_real_and_imaginary_parts_are_uncorrelated():
    """The stationary covariance is isotropic: x and y have equal variance and
    no cross-correlation, whatever omega is doing.
    """
    rng = np.random.default_rng(4242)
    t, z = simulate_euler_maruyama(np.zeros(64, dtype=complex), -1.0, 2.0, 0.05, 0.005, 80.0, rng)
    kept = z[t >= 10.0]
    x, y = kept.real.ravel(), kept.imag.ravel()
    assert np.var(x) == pytest.approx(np.var(y), rel=0.05)
    assert abs(np.corrcoef(x, y)[0, 1]) < 0.05


@pytest.mark.stochastic
def test_em_variance_scales_as_sigma_squared_over_two_abs_a():
    """Two independent scalings of the linearised result: variance doubles when
    sigma^2 doubles, and doubles when |a| halves. Keeps sigma^2/a^2 small
    throughout so the linear formula applies.

    This is also the test that catches `sigma * dt` written in place of
    `sigma * sqrt(dt)`: that error makes the measured variance proportional to
    dt, so it cannot match a dt-free prediction.
    """
    dt = 0.005
    for a, sigma in ((-1.0, 0.02), (-1.0, 0.04), (-0.5, 0.02), (-2.0, 0.02)):
        measured = _measure_variance(a, 0.5, sigma, dt, 64, 100.0, 20.0, seed=5000)
        expected = stationary_variance_euler_maruyama(a, 0.5, sigma, dt)
        assert measured == pytest.approx(expected, rel=0.08), f"a={a}, sigma={sigma}"


def test_lyapunov_solver_convention_is_pinned_on_an_asymmetric_example():
    """Covers the one thing the N = 1 model provably cannot.

    At N = 1 the solution is isotropic, K = k*I, so the Lyapunov equation only
    ever sees J + J^T = 2a*I, which is symmetric. Passing J^T instead of J
    therefore returns exactly the same answer -- the error is invisible, not
    merely unlikely to be caught. (Checked by mutation: transposing J leaves
    every other test in this file passing.)

    It stops being invisible in project 4. There the Jacobian has blocks
    Jxx = Jyy = diag(a - S) + C and Jxy = -Jyx = diag(omega); the omega blocks
    are antisymmetric, so J + J^T loses them, and a transposed J changes the
    answer by several percent.

    So this test pins scipy's convention on a 2x2 asymmetric case with a
    hand-computable answer. For

        A = [[-1, 0], [3, -2]],   A X + X A^T = -I

    writing X = [[p, q], [q, r]] gives -2p = -1, cp - 3q = 0 and 2cq - 4r = -1
    with c = 3, so p = 1/2, q = 1/2, r = 1.
    """
    from scipy.linalg import solve_continuous_lyapunov

    A = np.array([[-1.0, 0.0], [3.0, -2.0]])
    X = solve_continuous_lyapunov(A, -np.eye(2))
    assert X == pytest.approx(np.array([[0.5, 0.5], [0.5, 1.0]]), rel=1e-12, abs=1e-15)
    assert np.max(np.abs(A @ X + X @ A.T + np.eye(2))) < 1e-14

    # ... and the transposed call really does give something else, so the
    # convention is being pinned and not merely restated.
    Y = solve_continuous_lyapunov(A.T, -np.eye(2))
    assert np.max(np.abs(X - Y)) > 0.1