"""
Networks of coupled Stuart-Landau oscillators.

    dz_j = [ (a_j + i*omega_j) z_j - |z_j|^2 z_j + G * sum_k C_jk (z_k - z_j) ] dt + sigma dW_j

This is project 2's oscillator at every node, plus diffusive coupling. Below
the bifurcation (a < 0) the linearisation about the origin is the network
Jacobian, and its Lyapunov equation gives the stationary covariance: the
whole-brain model's method, at the size of a small graph.

Conventions (see NOTES.md, sections 1-2)
-----------------------------------------
* z is a complex array of length M, one entry per node.
* C is an (M, M) array. C[j, k] is the weight of the edge k -> j: row j lists
  the inputs to node j. C may be weighted and directed. The diagonal is ignored
  by the coupling (it cancels in z_k - z_j), but graph builders here never put
  anything on it.
* S_j = sum_k C[j, k] (row sums); L = diag(S) - C is the graph Laplacian.
* a and omega may each be a scalar (same at every node) or a length-M array.
* Real ordering for the linearisation: X = (x_1 ... x_M, y_1 ... y_M).
  omega sign convention as project 2: J_xy = -diag(omega), J_yx = +diag(omega).
* sigma dW_j is independent noise of strength sigma on each of x_j and y_j, as
  in project 2: each Euler-Maruyama step adds sigma*sqrt(dt)*(xi1 + 1j*xi2) at
  every node, with fresh xi for every node and every step.
* simulate_* return (t, z): t has shape (n_records,), z has shape
  (n_records, M), recording the initial condition and then every
  record_every-th step.
"""

import numpy as np
import networkx as nx
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov


# ---------------------------------------------------------------------------
#  Small helper (given)
# ---------------------------------------------------------------------------

def node_array(x, M):
    """Return x as a float array of length M: a scalar is repeated M times,
    an array is checked for length and copied."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return np.full(M, float(x))
    if x.shape != (M,):
        raise ValueError(f"expected a scalar or an array of length {M}, got shape {x.shape}")
    return x.copy()


# ---------------------------------------------------------------------------
#  Model
# ---------------------------------------------------------------------------

def laplacian(C):
    """Graph Laplacian L = diag(S) - C, where S_j = sum_k C[j, k] is the sum
    of row j (the total input weight to node j).

    Every row of L sums to zero, so L @ ones = 0 for any C, directed or not.
    Returns a new (M, M) float array.
    """
    # TODO1 -- replace the line below with your implementation of laplacian
    return np.diag(C.sum(axis=1)) - C


def network_derivative(z, a, omega, G, C):
    """Right-hand side of the coupled network, for every node at once.

        f_j = (a_j + i*omega_j) z_j - |z_j|^2 z_j + G * sum_k C[j, k] (z_k - z_j)

    The coupling sum splits into (C @ z)_j - S_j z_j, with S the row sums of C,
    so no loop over pairs is needed.

    z: complex array of length M. a, omega: scalars or length-M arrays.
    Returns a complex array of length M. Must not modify z.
    """
    # TODO2 -- replace the line below with your implementation of network_derivative
    S = C.sum(axis=1)
    return (a + 1j * omega) * z - np.abs(z) ** 2 * z + G * (C @ z - S * z)


def network_jacobian(a, omega, G, C):
    """Jacobian of the real (x, y) system at the origin, shape (2M, 2M).

    With X = (x_1 ... x_M, y_1 ... y_M), A = diag(a) - G * L and W = diag(omega):

        J = [[ A, -W ],
             [ W,  A ]]

    a, omega: scalars or length-M arrays (node_array turns either into an
    array). np.block assembles a matrix from blocks.
    """
    # TODO3 -- replace the line below with your implementation of network_jacobian
    M = C.shape[0]
    A = np.diag(node_array(a, M)) - G * laplacian(C)
    W = np.diag(node_array(omega, M))
    return np.block([[A, -W], [W, A]])


# ---------------------------------------------------------------------------
#  Integrators
# ---------------------------------------------------------------------------

def _recording_setup(z0, dt, t_max, record_every):
    """Shared setup for both integrators (given). Returns
    (z0, n_steps, t, z_rec): z_rec[0] already holds z0."""
    z0 = np.array(z0, dtype=complex)            # a copy: z0 is never modified
    if z0.ndim != 1:
        raise ValueError("z0 must be a 1-D array with one entry per node")
    n_steps = int(round(t_max / dt))
    record_every = int(record_every)
    if record_every < 1 or n_steps % record_every != 0:
        raise ValueError(
            f"record_every={record_every} must be >= 1 and divide the number "
            f"of steps, {n_steps}"
        )
    n_records = n_steps // record_every + 1
    t = np.arange(n_records) * (record_every * dt)
    z_rec = np.empty((n_records, z0.size), dtype=complex)
    z_rec[0] = z0
    return z0, n_steps, t, z_rec


def simulate_network_rk4(z0, a, omega, G, C, dt, t_max, record_every=1):
    """Integrate the deterministic network with classical fourth-order Runge-Kutta.

    Takes n_steps = round(t_max / dt) steps of size dt. After step number s
    (counting from 1), the state is stored in z_rec[s // record_every]
    whenever s is a multiple of record_every. Returns (t, z_rec).

    The setup is written for you. What is left is the same RK4 step as
    project 2, with network_derivative in place of sl_derivative, and the
    loop that stores every record_every-th state.
    """
    z, n_steps, t, z_rec = _recording_setup(z0, dt, t_max, record_every)
    # TODO4 -- replace the line below with your implementation of the RK4 loop
    def step(zn):
        k1 = network_derivative(zn, a, omega, G, C)
        k2 = network_derivative(zn + dt * k1 / 2, a, omega, G, C)
        k3 = network_derivative(zn + dt * k2 / 2, a, omega, G, C)
        k4 = network_derivative(zn + dt * k3, a, omega, G, C)
        return zn + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    for s in range(1, n_steps + 1):
        z = step(z)
        if s % record_every == 0:
            z_rec[s // record_every] = z
    return t, z_rec


def simulate_network_em(z0, a, omega, G, C, sigma, dt, t_max, record_every=1, rng=None):
    """Integrate the stochastic network with the Euler-Maruyama scheme.

        z <- z + f(z) dt + sigma * sqrt(dt) * (xi1 + i*xi2)

    f is network_derivative; xi1 and xi2 are fresh standard normal arrays of
    length M at every step, so every node gets its own noise. Recording works
    exactly as in simulate_network_rk4. rng is a numpy Generator; pass a
    seeded one for reproducible runs.

    Stability needs dt below em_stability_limit(J); the stationary covariance
    of the scheme is covariance_euler_maruyama(J, sigma, dt), not the
    continuous-time answer.
    """
    if rng is None:
        rng = np.random.default_rng()
    z, n_steps, t, z_rec = _recording_setup(z0, dt, t_max, record_every)
    # TODO5 -- replace the line below with your implementation of the Euler-Maruyama loop
    M = z.size

    for s in range(1, n_steps + 1):
        xi = rng.standard_normal(M) + 1j * rng.standard_normal(M)
        z = z + network_derivative(z, a, omega, G, C) * dt + sigma * np.sqrt(dt) * xi
        if s % record_every == 0:
            z_rec[s // record_every] = z
    return t, z_rec


# ---------------------------------------------------------------------------
#  Lyapunov equation
# ---------------------------------------------------------------------------

def stationary_covariance_network(a, omega, G, C, sigma):
    """Stationary covariance K (2M x 2M) of the linearised network, from

        J K + K J^T + sigma^2 I = 0

    with J = network_jacobian(a, omega, G, C). Same scipy call as project 2.

    There is no stationary state unless every eigenvalue of J has a negative
    real part: raise ValueError in that case, before calling the solver.
    """
    # TODO6 -- replace the line below with your implementation of stationary_covariance_network
    J = network_jacobian(a, omega, G, C)
    if np.max(np.linalg.eigvals(J).real) >= 0.0:
        raise ValueError("no stationary state: J has an eigenvalue with Re >= 0")
    return solve_continuous_lyapunov(J, -sigma**2 * np.eye(J.shape[0]))


# ---------------------------------------------------------------------------
#  The paper's local graph: pruning and the spectral gap
# ---------------------------------------------------------------------------

def prune_edges(A, p_local, rng):
    """Remove each undirected edge of A independently with probability p_local.

    A is a symmetric (M, M) adjacency matrix with a zero diagonal (NOTES.md,
    decisions D2-D3). Each edge {i, j}, i < j, is either kept, with
    A[i, j] = A[j, i] unchanged, or removed, with both set to 0. The two
    directions are one edge and share one random draw, so the result is
    symmetric. Isolated or disconnected nodes are allowed (decision D5).

    Returns a new array; A itself must not change. rng is a numpy Generator.
    Hint: np.triu_indices gives the (i, j) pairs above the diagonal.
    """
    # TODO7 -- replace the line below with your implementation of prune_edges
    iu = np.triu_indices(A.shape[0], 1)
    keep = rng.random(iu[0].size) >= p_local
    P = np.zeros_like(A)
    P[iu] = A[iu] * keep
    return P + P.T


def spectral_gap(A):
    """Spectral gap lambda_0 - lambda_1 of a symmetric adjacency matrix: the
    largest eigenvalue minus the second largest (NOTES.md, decision D4).

    Eigenvalues are ordered by value, not by magnitude: a negative eigenvalue
    of large size is not "large". Raise ValueError if A is not symmetric.
    np.linalg.eigvalsh is the eigenvalue routine for symmetric matrices; it
    returns real values in ascending order.
    """
    # TODO8 -- replace the line below with your implementation of spectral_gap
    if not np.allclose(A, A.T):
        raise ValueError("spectral_gap needs a symmetric matrix")
    ev = np.linalg.eigvalsh(A)
    return ev[-1] - ev[-2]


# ---------------------------------------------------------------------------
#  Graph builders (given)
# ---------------------------------------------------------------------------

def ring_graph(N, k):
    """Undirected ring: each node joined to its k nearest neighbours on each side."""
    if not 1 <= k < N / 2:
        raise ValueError("need 1 <= k < N/2")
    C = np.zeros((N, N))
    for j in range(N):
        for d in range(1, k + 1):
            C[j, (j + d) % N] = 1.0
            C[j, (j - d) % N] = 1.0
    return C


def directed_circulant_graph(N, k):
    """Directed circulant: node j takes input from nodes j+1, ..., j+k (mod N).

    C[j, (j+d) % N] = 1 for d = 1..k, and nothing in the other direction.
    """
    if not 1 <= k < N:
        raise ValueError("need 1 <= k < N")
    C = np.zeros((N, N))
    for j in range(N):
        for d in range(1, k + 1):
            C[j, (j + d) % N] = 1.0
    return C


def k_regular_graph(n, k, rng):
    """Random undirected k-regular graph on n nodes, as a dense 0/1 array.

    Uses networkx.random_regular_graph, seeded from rng so results are
    reproducible. No self-loops, no multiple edges. n*k must be even.
    """
    if (n * k) % 2 != 0:
        raise ValueError("n * k must be even for a k-regular graph")
    seed = int(rng.integers(2**31 - 1))
    g = nx.random_regular_graph(k, n, seed=seed)
    return nx.to_numpy_array(g, nodelist=range(n), dtype=float)


def erdos_renyi_graph(n, p, rng):
    """Random undirected graph: each of the n(n-1)/2 possible edges present
    independently with probability p. Symmetric, zero diagonal."""
    iu = np.triu_indices(n, 1)
    present = rng.random(iu[0].size) < p
    A = np.zeros((n, n))
    A[iu[0][present], iu[1][present]] = 1.0
    return A + A.T


def is_connected(A):
    """True if the undirected graph with adjacency A is connected."""
    from scipy.sparse.csgraph import connected_components
    n_comp, _ = connected_components(np.asarray(A) != 0, directed=False)
    return n_comp == 1


# ---------------------------------------------------------------------------
#  Analytic references (given)
# ---------------------------------------------------------------------------

def ring_laplacian_eigenvalues(N, k):
    """Laplacian eigenvalues of ring_graph(N, k), indexed by mode m = 0..N-1:

        mu_m = 2k - 2 * sum_{d=1..k} cos(2 pi m d / N)
    """
    m = np.arange(N)
    return 2.0 * k - 2.0 * sum(np.cos(2 * np.pi * m * d / N) for d in range(1, k + 1))


def directed_circulant_laplacian_eigenvalues(N, k):
    """Laplacian eigenvalues of directed_circulant_graph(N, k), mode m = 0..N-1:

        lambda_m = k - sum_{d=1..k} exp(2 pi i m d / N)

    with eigenvector v_j = exp(2 pi i m j / N). Complex in general.
    """
    m = np.arange(N)
    return k - sum(np.exp(2j * np.pi * m * d / N) for d in range(1, k + 1))


def identical_oscillator_eigenvalues(a, omega, G, laplacian_eigenvalues):
    """Eigenvalues of the network Jacobian when every node has the same a and
    omega: a + i*omega - G*lambda_m for every Laplacian eigenvalue lambda_m,
    together with their complex conjugates (2M values in all)."""
    lam = np.asarray(laplacian_eigenvalues, dtype=complex)
    upper = a + 1j * omega - G * lam
    return np.concatenate([upper, np.conj(upper)])


def covariance_identical_omega(a, G, C, sigma):
    """Closed-form stationary covariance (2M x 2M) when omega is the same at
    every node and C is symmetric (a may differ between nodes):

        K_xx = K_yy = (sigma^2 / 2) (-A)^{-1},  K_xy = K_yx = 0,
        A = diag(a) - G L

    omega drops out entirely. Requires -A to be positive definite.
    """
    C = np.asarray(C, dtype=float)
    if not np.allclose(C, C.T):
        raise ValueError("the closed form needs a symmetric C")
    M = C.shape[0]
    A = np.diag(node_array(a, M)) - G * (np.diag(C.sum(axis=1)) - C)
    if np.max(np.linalg.eigvalsh(A)) >= 0.0:
        raise ValueError("diag(a) - G L must be negative definite")
    Kxx = 0.5 * sigma**2 * np.linalg.inv(-A)
    Z = np.zeros((M, M))
    return np.block([[Kxx, Z], [Z, Kxx]])


def em_stability_limit(J):
    """Largest stable Euler-Maruyama step for dX = J X dt + noise:

        dt < min over eigenvalues lam of J of  2 |Re lam| / |lam|^2

    (the linearised map X <- (I + J dt) X is stable iff |1 + lam dt| < 1 for
    every lam). Requires every Re lam < 0.
    """
    lam = np.linalg.eigvals(J)
    if np.max(lam.real) >= 0.0:
        raise ValueError("J has an eigenvalue with non-negative real part")
    return float(np.min(2.0 * np.abs(lam.real) / np.abs(lam) ** 2))


def covariance_euler_maruyama(J, sigma, dt):
    """Exact stationary covariance of the linearised Euler-Maruyama map

        X_{n+1} = (I + J dt) X_n + sigma sqrt(dt) xi_n

    which solves the discrete Lyapunov equation K = B K B^T + sigma^2 dt I with
    B = I + J dt. It differs from the continuous-time answer by an error of
    order dt (project 2, section 7.4a, generalised mode by mode). This is the
    right target for a simulation at finite dt.
    """
    if dt >= em_stability_limit(J):
        raise ValueError("Euler-Maruyama is unstable at this dt")
    B = np.eye(J.shape[0]) + J * dt
    return solve_discrete_lyapunov(B, sigma**2 * dt * np.eye(J.shape[0]))


def correlation_from_covariance(K):
    """Pearson correlation matrix from a covariance matrix: K_ij / sqrt(K_ii K_jj).
    Applied to the K_xx block this is the model's functional connectivity."""
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def radius_analytic(t, r0, a):
    """Exact radius of one uncoupled oscillator, dr/dt = (a - r^2) r
    (project 2). Used to check that C = 0 reproduces project 2."""
    t = np.asarray(t, dtype=float)
    u0 = float(r0) ** 2
    if a == 0.0:
        return float(r0) / np.sqrt(1.0 + 2.0 * u0 * t)
    if a > 0.0:
        em = np.exp(-2.0 * a * t)
        u = a * u0 / (a * em + u0 * (1.0 - em))
    else:
        ep = np.exp(2.0 * a * t)
        u = a * u0 * ep / (a + u0 * (ep - 1.0))
    return np.sqrt(u)
