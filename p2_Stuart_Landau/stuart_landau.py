"""
The Stuart-Landau oscillator: the normal form of the supercritical Hopf bifurcation.

    dz/dt = (a + i*omega) z - |z|^2 z                        (deterministic)
    dz    = [(a + i*omega) z - |z|^2 z] dt + sigma dW        (stochastic)

For a < 0 the origin is stable; for a > 0 it gives way to a limit cycle of
radius sqrt(a). Below the bifurcation, noise keeps the oscillator moving, and
the linearised stationary covariance solves a Lyapunov equation. That equation
is the whole-brain model's method at N = 1.

Conventions
-----------
* z = x + iy is a complex number, or an array of independent oscillators.
* sigma dW is independent real noise of strength sigma on each of x and y, so
  each step adds sigma * sqrt(dt) * (xi1 + 1j*xi2) with xi1, xi2 ~ N(0, 1).
* Variances are per component: the variance of x, which equals that of y.
* simulate_* return (t, z) with t of shape (n_steps + 1,) and z of shape
  (n_steps + 1,) + np.shape(z0), both including the initial condition.
"""

import numpy as np
from scipy.linalg import solve_continuous_lyapunov


# ---------------------------------------------------------------------------
#  Model and integrators
# ---------------------------------------------------------------------------

def sl_derivative(z, a, omega):
    """Right-hand side dz/dt = (a + i*omega) z - |z|^2 z, elementwise."""
    return (a + 1j * omega) * z - np.abs(z) ** 2 * z


def simulate_rk4(z0, a, omega, dt, t_max):
    """Integrate the deterministic equation with classical fourth-order Runge-Kutta.

    Returns (t, z), with z[0] = z0. A 1-D array z0 runs independent
    oscillators in parallel.
    """
    z0 = np.asarray(z0, dtype=complex)
    n_steps = int(round(t_max / dt))
    t = np.arange(n_steps + 1) * dt
    z = np.empty((n_steps + 1,) + np.shape(z0), dtype=complex)
    z[0] = z0

    def step(zn):
        k1 = sl_derivative(zn, a, omega)
        k2 = sl_derivative(zn + dt * k1 / 2, a, omega)
        k3 = sl_derivative(zn + dt * k2 / 2, a, omega)
        k4 = sl_derivative(zn + dt * k3, a, omega)
        return zn + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    for i in range(n_steps):
        z[i + 1] = step(z[i])

    return t, z


def simulate_euler_maruyama(z0, a, omega, sigma, dt, t_max, rng=None):
    """Integrate the stochastic equation with the Euler-Maruyama scheme.

        z_{n+1} = z_n + f(z_n) dt + sigma * sqrt(dt) * (xi1 + i*xi2)

    RK4 does not carry over to SDEs: a Wiener increment is O(sqrt(dt)), not
    O(dt), so its order conditions no longer hold. The scheme is stable only
    for dt < 2|a| / (a^2 + omega^2); see stationary_variance_euler_maruyama
    for the bias it introduces.

    rng is a numpy Generator; pass a seeded one for reproducible runs.
    """
    if rng is None:
        rng = np.random.default_rng()

    z0 = np.asarray(z0, dtype=complex)
    n_steps = int(round(t_max / dt))
    t = np.arange(n_steps + 1) * dt
    z = np.empty((n_steps + 1,) + np.shape(z0), dtype=complex)
    z[0] = z0

    for i in range(n_steps):
        xi = rng.standard_normal(np.shape(z0)) + 1j * rng.standard_normal(np.shape(z0))
        z[i + 1] = z[i] + sl_derivative(z[i], a, omega) * dt + sigma * np.sqrt(dt) * xi

    return t, z


# ---------------------------------------------------------------------------
#  Linearisation and the Lyapunov equation
# ---------------------------------------------------------------------------

def jacobian(a, omega):
    """Jacobian of the (x, y) system at the origin: [[a, -omega], [omega, a]].

    Eigenvalues a +- i*omega: the real part sets stability, the imaginary part
    the frequency. A Hopf bifurcation is this pair crossing the imaginary axis
    at a = 0.
    """
    return np.array([[ a ,  -omega ], [ omega ,  a ]], dtype=float)


def stationary_covariance_lyapunov(a, omega, sigma):
    """Stationary covariance K of the linearised system, from

        J K + K J^T + sigma^2 I = 0

    scipy's solve_continuous_lyapunov(A, Q) solves A X + X A^H = Q, so
    Q = -sigma^2 I. Because J + J^T = 2a I, the answer is (sigma^2 / 2|a|) I.
    """
    J = jacobian(a, omega)
    return solve_continuous_lyapunov(J, -sigma**2 * np.eye(2))


# ---------------------------------------------------------------------------
#  Analytic results
# ---------------------------------------------------------------------------

def radius_analytic(t, r0, a):
    """Exact solution of the radial equation dr/dt = (a - r^2) r.

    With u = r^2 the equation is logistic, giving

        r(t) = sqrt( a r0^2 e^{2at} / (a + r0^2 (e^{2at} - 1)) )

    and r0 / sqrt(1 + 2 r0^2 t) at a = 0. The form evaluated depends on the
    sign of a, because the direct expression overflows for a > 0 at large t.
    """
    t = np.asarray(t, dtype=float)
    u0 = float(r0) ** 2
    if a == 0.0:
        return float(r0) / np.sqrt(1.0 + 2.0 * u0 * t)
    if a > 0.0:
        # divide numerator and denominator by e^{2at}: stable as t -> inf
        em = np.exp(-2.0 * a * t)
        u = a * u0 / (a * em + u0 * (1.0 - em))
    else:
        # e^{2at} decays for a < 0, so the direct form is already stable
        ep = np.exp(2.0 * a * t)
        u = a * u0 * ep / (a + u0 * (ep - 1.0))
    return np.sqrt(u)


def limit_cycle_radius(a):
    """Attractor radius: sqrt(a) for a > 0, else 0."""
    a = np.asarray(a, dtype=float)
    return np.where(a > 0.0, np.sqrt(np.maximum(a, 0.0)), 0.0)


def stationary_variance_analytic(a, sigma):
    """Linearised stationary variance sigma^2 / (2|a|), for a < 0.

    Independent of omega, and divergent as a -> 0 from below. It is an
    approximation: the cubic term matters once epsilon = sigma^2 / a^2 is not
    small. See stationary_variance_nonlinear and linear_noise_validity.
    """
    if a >= 0.0:
        raise ValueError("stationary_variance_analytic requires a < 0")
    return sigma ** 2 / (2.0 * abs(a))


def stationary_variance_nonlinear(a, sigma, n_grid=400001):
    """Exact stationary variance of the full nonlinear system, by quadrature.

    The drift is -grad V + omega * (-y, x) with V(r) = -a r^2/2 + r^4/4. The
    rotation is divergence-free and orthogonal to grad V, so the stationary
    density is exactly p(x, y) ~ exp(-2V / sigma^2), i.e.

        p(u) ~ exp((a u - u^2/2) / sigma^2),   u = |z|^2

    which contains no omega at all. Returns E[u]/2. Valid for any a.
    """
    s2 = float(sigma) ** 2
    if s2 <= 0.0:
        raise ValueError("sigma must be positive")
    u_scale = max(s2 / abs(a) if a != 0.0 else 0.0, np.sqrt(s2))
    u_max = max(0.0, float(a)) * 3.0 + 60.0 * u_scale
    u = np.linspace(0.0, u_max, n_grid)
    g = (a * u - 0.5 * u * u) / s2
    g -= g.max()                      # shift before exponentiating, or underflow
    w = np.exp(g)
    return 0.5 * np.trapezoid(u * w, u) / np.trapezoid(w, u)


def stationary_variance_euler_maruyama(a, omega, sigma, dt):
    """Exact stationary variance of the linearised Euler-Maruyama map.

    With A = |1 + (a + i*omega) dt|^2, stationarity gives sigma^2 dt / (1 - A).
    This exceeds sigma^2 / (2|a|) by a relative (a^2 + omega^2) dt / (2|a|):
    omega enters the discretisation error but not the true answer. The map is
    unstable, and this raises ValueError, unless dt < 2|a| / (a^2 + omega^2).
    """
    amp2 = (1.0 + a * dt) ** 2 + (omega * dt) ** 2
    if amp2 >= 1.0:
        raise ValueError(
            f"Euler-Maruyama is unstable for a={a}, omega={omega}, dt={dt}: "
            f"need dt < {2.0 * abs(a) / (a ** 2 + omega ** 2):.6g}"
        )
    return sigma ** 2 * dt / (1.0 - amp2)


def linear_noise_validity(a, sigma):
    """Exact / linearised stationary variance. Depends only on sigma^2 / a^2;
    5% error at sigma^2 / a^2 of about 0.028."""
    return stationary_variance_nonlinear(a, sigma) / stationary_variance_analytic(a, sigma)
