"""Kuramoto model of globally coupled phase oscillators.

Project 1 of a staged replication of a whole-brain oscillator model.
Derivations are in NOTES.md; results and how to reproduce them in README.md.

Validated against Kuramoto's closed-form result for Cauchy-distributed natural
frequencies, r = sqrt(1 - K_c/K) with K_c = 2*gamma. With the frequencies taken
at evenly spaced quantiles (quantile_cauchy), agreement with theory is better
than 3e-4 for K/K_c >= 1.5.
"""

import numpy as np


# --------------------------------------------------------------------------- #
#  Model and integrator
# --------------------------------------------------------------------------- #


def order_parameter(theta):
    """Kuramoto order parameter, z = (1/N) * sum_j exp(i * theta_j) = r * exp(i * psi).

    Parameters
    ----------
    theta : ndarray, shape (N,)
        Phases in radians, wrapped or not.

    Returns
    -------
    r : float
        Modulus of z, in [0, 1]. 1 means all phases identical; random phases
        give r ~ 1/sqrt(N), not 0.
    psi : float
        Argument of z, in (-pi, pi]: the mean phase.
    """
    unit_vectors = np.exp(1j * theta)
    z = np.mean(unit_vectors)
    return np.abs(z), np.angle(z)


def kuramoto_derivative(theta, omega, K):
    """Right-hand side of the Kuramoto equations.

        dtheta_i/dt = omega_i + K * r * sin(psi - theta_i)

    This mean-field form is algebraically identical to the all-to-all sum
    (K/N) * sum_j sin(theta_j - theta_i), but costs O(N) rather than O(N^2).

    Parameters
    ----------
    theta : ndarray, shape (N,)
        Current phases.
    omega : ndarray, shape (N,)
        Natural frequencies.
    K : float
        Global coupling strength.

    Returns
    -------
    dtheta : ndarray, shape (N,)
    """
    r, psi = order_parameter(theta)
    return omega + K * r * np.sin(psi - theta)


def simulate(omega, K, dt=0.01, t_transient=100.0, t_measure=100.0, theta0=None,
             rng=None, return_trace=False):
    """Integrate with fixed-step RK4 and return the time-averaged order parameter.

    The first `t_transient` time units are discarded; r is then averaged over the
    following `t_measure` time units.

    Parameters
    ----------
    omega : ndarray, shape (N,)
        Natural frequencies.
    K : float
        Global coupling strength.
    dt : float
        Timestep.
    t_transient, t_measure : float
        Discarded warm-up, and length of the measurement window.
    theta0 : ndarray, shape (N,), optional
        Initial phases. If None, drawn uniform on [0, 2*pi) from `rng`.
    rng : numpy.random.Generator, optional
        Used only to draw theta0.
    return_trace : bool
        If True, also return r at every measurement step.

    Returns
    -------
    r_mean : float
    r_trace : ndarray, only if return_trace is True

    Notes
    -----
    Phases are not wrapped and grow without bound; sin, cos and exp are periodic,
    so nothing downstream is affected. Step counts use int(round(t / dt)) so that
    floating-point truncation cannot drop a step.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = len(omega)
    if theta0 is None:
        theta = rng.uniform(0, 2 * np.pi, N)
    else:
        theta = np.array(theta0, dtype=float)

    def step(th):
        k1 = kuramoto_derivative(th, omega, K)
        k2 = kuramoto_derivative(th + dt * k1 / 2, omega, K)
        k3 = kuramoto_derivative(th + dt * k2 / 2, omega, K)
        k4 = kuramoto_derivative(th + dt * k3, omega, K)
        return th + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    for _ in range(int(round(t_transient / dt))):
        theta = step(theta)

    n_meas = int(round(t_measure / dt))
    trace = np.empty(n_meas)
    for i in range(n_meas):
        trace[i] = order_parameter(theta)[0]
        theta = step(theta)

    r_mean = float(np.mean(trace))
    return (r_mean, trace) if return_trace else r_mean


# --------------------------------------------------------------------------- #
#  Analytic references and frequency samplers
# --------------------------------------------------------------------------- #


def critical_coupling_cauchy(gamma):
    """Critical coupling for a Cauchy frequency distribution of half-width `gamma`.

    K_c = 2 / (pi * g(0)) with g(0) = 1 / (pi * gamma), hence K_c = 2 * gamma.
    """
    return 2.0 * gamma


def mean_field_r(K, gamma):
    """Exact steady-state order parameter for Cauchy-distributed frequencies.

    r(K) = sqrt(1 - K_c / K) for K > K_c, else 0, with K_c = 2 * gamma.

    Exact in the N -> infinity limit. Finite N is unbiased about this value rather
    than offset from it: over 300 random draws at N=100 the mean deviation is
    +0.0007 +/- 0.0023. Individual draws scatter widely (s.d. 0.040 at N=100),
    which is why quantile_cauchy exists.
    """
    K = np.asarray(K, dtype=float)
    K_c = critical_coupling_cauchy(gamma)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sqrt(np.where(K > K_c, 1.0 - K_c / K, 0.0))
    return r if r.ndim else float(r)


def sample_frequencies_cauchy(N, gamma, rng=None):
    """Draw N natural frequencies at random from Cauchy(0, gamma).

    Heavy-tailed: expect a few extreme outliers that never lock. This is
    physically correct, so do not clip. For comparison against theory, prefer
    quantile_cauchy.
    """
    rng = np.random.default_rng() if rng is None else rng
    return gamma * rng.standard_cauchy(N)


def quantile_cauchy(N, gamma):
    """N deterministic Cauchy(0, gamma) frequencies at evenly spaced quantiles.

    The inverse CDF is gamma * tan(pi * (q - 1/2)); evaluating it at
    q = (j + 1/2)/N for j = 0..N-1 gives a sample whose empirical distribution
    matches the target exactly, with no draw-to-draw variation. Random draws
    scatter r by s.d. 0.040 at N=100; with this sample the residual from theory
    is ~3e-5 at N=800.
    """
    q = (np.arange(N) + 0.5) / N
    return gamma * np.tan(np.pi * (q - 0.5))