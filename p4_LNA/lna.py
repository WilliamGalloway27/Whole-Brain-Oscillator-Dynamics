"""
The linear noise approximation of a whole-brain Stuart-Landau model.

    dz_j = [ (a_j + i*omega_j) z_j - |z_j|^2 z_j + G * sum_k C_jk (z_k - z_j) ] dt + sigma dW_j

The model is project 3's network. What is new here is its size and its
structure: N brain regions, each holding n oscillators on a pruned local
graph, joined to each other through the structural connectivity (SC). Below
the bifurcation, the model's functional connectivity (FC) comes from one
Lyapunov equation instead of a long simulation:

    connectivity C  ->  Jacobian J  ->  covariance K  ->  region covariance  ->  FC

Conventions (the same as project 3; see NOTES.md, section 1)
-----------------------------------------------------------
* M = N * n nodes. Node i belongs to region i // n: region 0 is nodes
  0 .. n-1, region 1 is nodes n .. 2n-1, and so on.
* C is an (M, M) array. C[j, k] is the weight of the edge k -> j: row j lists
  the inputs to node j. S_j = sum_k C[j, k]; L = diag(S) - C.
* a and omega may each be a scalar or a length-M array.
* Real ordering X = (x_1 ... x_M, y_1 ... y_M), and
  J = [[A, -W], [W, A]] with A = diag(a) - G L, W = diag(omega).
* Noise of strength sigma on each of x_j and y_j, independent between nodes:
  the covariance equation is J K + K J^T + sigma^2 I = 0.
* A region's signal is the mean of its nodes' x (decision D10, NOTES.md).
"""

import numpy as np
import networkx as nx
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov


# ---------------------------------------------------------------------------
#  Helpers (given)
# ---------------------------------------------------------------------------

def node_array(x, M):
    """Return x as a float array of length M: a scalar is repeated M times,
    an array is checked for length and copied. (As in project 3.)"""
    x = np.asarray(x, dtype=float)
    if x.ndim == 0:
        return np.full(M, float(x))
    if x.shape != (M,):
        raise ValueError(f"expected a scalar or an array of length {M}, got shape {x.shape}")
    return x.copy()


def region_of_node(N, n):
    """Region index of every node, length N * n: [0]*n + [1]*n + ... + [N-1]*n."""
    return np.repeat(np.arange(N), n)


def expand_to_nodes(region_values, n):
    """Give every node its region's value: a length-N array becomes length N * n.
    Used for omega, which is measured per region (decision D9)."""
    return np.repeat(np.asarray(region_values, dtype=float), n)


def normalise_sc(SC):
    """Structural connectivity scaled so that its largest entry is 1 (decision D6).

    SC must be square, symmetric and non-negative. The diagonal (a region's
    connection to itself) is set to zero: the model has no inter-region edge
    from a region to itself. Returns a new array.
    """
    SC = np.array(SC, dtype=float)
    if SC.ndim != 2 or SC.shape[0] != SC.shape[1]:
        raise ValueError("SC must be a square matrix")
    if not np.allclose(SC, SC.T):
        raise ValueError("SC must be symmetric (symmetrise triangular data first)")
    if np.any(SC < 0):
        raise ValueError("SC must be non-negative")
    np.fill_diagonal(SC, 0.0)
    if SC.max() <= 0:
        raise ValueError("SC has no off-diagonal connections")
    return SC / SC.max()


def synthetic_sc(N, rng):
    """A made-up SC for development and tests: symmetric, zero diagonal,
    log-normal weights (a few strong, many weak, as in real tractography),
    largest entry 1. Not data."""
    W = np.exp(rng.normal(0.0, 1.0, size=(N, N)))
    W = np.triu(W, 1)
    return normalise_sc(W + W.T)


def k_regular_graph(n, k, rng):
    """Random undirected k-regular graph on n nodes, as a dense 0/1 array
    (as in project 3). k = 0 gives an empty graph. n*k must be even."""
    if (n * k) % 2 != 0:
        raise ValueError("n * k must be even for a k-regular graph")
    seed = int(rng.integers(2**31 - 1))
    g = nx.random_regular_graph(k, n, seed=seed)
    return nx.to_numpy_array(g, nodelist=range(n), dtype=float)


# ---------------------------------------------------------------------------
#  From project 3: copy your own code
# ---------------------------------------------------------------------------

def laplacian(C):
    """Graph Laplacian L = diag(S) - C, S_j = sum_k C[j, k] (row sums).
    Copy the body of your project 3 laplacian. Returns a new array."""
    return np.diag(C.sum(axis=1)) - C

def network_jacobian(a, omega, G, C):
    """Jacobian of the real (x, y) system at the origin, shape (2M, 2M):

        J = [[ A, -W ],
             [ W,  A ]],   A = diag(a) - G * L,  W = diag(omega)

    Copy the body of your project 3 network_jacobian."""
    M = C.shape[0]
    A = np.diag(node_array(a, M)) - G * laplacian(C)
    W = np.diag(node_array(omega, M))
    return np.block([[A, -W], [W, A]])


def prune_edges(A, p_local, rng):
    """Remove each undirected edge of the symmetric matrix A independently
    with probability p_local; one random draw per pair i < j. Returns a new
    symmetric array. Copy the body of your project 3 prune_edges."""
    iu = np.triu_indices(A.shape[0], 1)
    keep = rng.random(iu[0].size) >= p_local
    P = np.zeros_like(A)
    P[iu] = A[iu] * keep
    return P + P.T


# ---------------------------------------------------------------------------
#  New: the nested connectivity
# ---------------------------------------------------------------------------

def nested_connectivity(SC, n, k, p_local, p_inter, rng):
    """Node-level connectivity C (M x M, M = N * n) of the nested model.

    Local edges: region I's block, rows and columns I*n .. (I+1)*n - 1, is its
    own pruned k-regular graph with weights 1 (decisions D1-D3).

    Inter-region edges: every pair of nodes i < j in different regions,
    I = region of i, J = region of j, is joined with probability p_inter, and
    then C[i, j] = C[j, i] = SC[I, J] (decision D7). SC is used as given; scale
    it with normalise_sc first.

    The order of random draws is fixed, so a seed gives the same C on any
    machine:
      1. for I = 0, 1, ..., N-1 in turn:
             prune_edges(k_regular_graph(n, k, rng), p_local, rng)
      2. then one draw D = rng.random((M, M)); the pair i < j is joined
         if D[i, j] < p_inter. (Entries of D on or below the diagonal, and for
         pairs in the same region, are drawn but not used.)

    Returns a symmetric (M, M) array with a zero diagonal.
    """
    N = SC.shape[0]
    M = N * n
    A = np.zeros((M, M))

    for I in range(N):
        block = prune_edges(k_regular_graph(n, k, rng), p_local, rng)
        A[I * n:(I + 1) * n, I * n:(I + 1) * n] = block

    reg = region_of_node(N, n)
    D = rng.random((M, M))
    i, j = np.triu_indices(M, 1)
    linked = (reg[i] != reg[j]) & (D[i, j] < p_inter)

    ii = i[linked]
    jj = j[linked]
    w = SC[reg[ii], reg[jj]]
    A[ii, jj] = w
    A[jj, ii] = w

    return A


# ---------------------------------------------------------------------------
#  New: two ways to solve the Lyapunov equation
# ---------------------------------------------------------------------------

def covariance_bartels_stewart(J, sigma):
    """Stationary covariance K (2M x 2M) from J K + K J^T + sigma^2 I = 0,
    with scipy's solver (the Bartels-Stewart algorithm), as in project 3.

    Raise ValueError if any eigenvalue of J has a non-negative real part:
    then there is no stationary state.
    """
    if np.max(np.linalg.eigvals(J).real) >= 0.0:
        raise ValueError("no stationary state: J has an eigenvalue with Re >= 0")
    return solve_continuous_lyapunov(J, -sigma**2 * np.eye(J.shape[0]))


def covariance_eigen(J, sigma):
    """The same K, by diagonalising J (the method the paper names; NOTES.md,
    section 3).

    With J = V diag(lam) V^{-1}, write K = V X V^H. The Lyapunov equation
    becomes, entry by entry,

        X_ij = - Q_ij / (lam_i + conj(lam_j)),   Q = sigma^2 V^{-1} V^{-H}

    (V^H is the conjugate transpose; V^{-H} is the conjugate transpose of
    V^{-1}.) Then K = V X V^H, which is real up to rounding: return its real
    part. Numpy's eig returns lam and V.

    Raise ValueError, as covariance_bartels_stewart does, if any eigenvalue
    has a non-negative real part. Returns a real (2M, 2M) array.
    """
    lam, V = np.linalg.eig(J)
    if np.max(lam.real) >= 0.0:
        raise ValueError("no stationary state: J has an eigenvalue with Re >= 0")
    Vinv = np.linalg.inv(V)
    Q = sigma**2 * Vinv @ Vinv.conj().T
    X = -Q / (lam[:, None] + lam[None, :].conj())
    K = V @ X @ V.conj().T
    return K.real


# ---------------------------------------------------------------------------
#  New: from nodes to regions, and the whole pipeline
# ---------------------------------------------------------------------------

def region_covariance(Kxx, n):
    """Covariance of the region signals, shape (N, N), N = M // n.

    Region I's signal is the mean of x over its n nodes (decision D10). By
    linearity, entry [I, J] is the mean of the n x n block of Kxx that couples
    region I's nodes to region J's nodes (NOTES.md, section 4). With n = 1 the
    answer is Kxx itself.

    Must not modify Kxx. Returns a new (N, N) array.
    """
    Kxx = np.asarray(Kxx, dtype=float)
    N = Kxx.shape[0] // n
    R = np.zeros((N, N))
    for I in range(N):
        for J in range(N):
            block = Kxx[I * n:(I + 1) * n, J * n:(J + 1) * n]
            R[I, J] = block.mean()
    return R


def model_fc(a, omega, G, C, n, sigma=1.0, method="eigen"):
    """The model's region-level FC, shape (N, N): the whole pipeline.

        J = network_jacobian(a, omega, G, C)
        K = covariance_eigen(J, sigma)            if method == "eigen"
            covariance_bartels_stewart(J, sigma)  if method == "bartels-stewart"
        Kxx = the top-left M x M block of K
        FC  = correlation_from_covariance(region_covariance(Kxx, n))

    Any other method raises ValueError. sigma is a parameter only so that the
    tests can show it drops out (NOTES.md, section 5).
    """
    if method == "eigen":
        solver = covariance_eigen
    elif method == "bartels-stewart":
        solver = covariance_bartels_stewart
    else:
        raise ValueError(f"unknown method: {method!r}")

    J = network_jacobian(a, omega, G, C)
    K = solver(J, sigma)
    M = C.shape[0]
    Kxx = K[:M, :M]
    return correlation_from_covariance(region_covariance(Kxx, n))
   


# ---------------------------------------------------------------------------
#  Analytic references (given)
# ---------------------------------------------------------------------------

def correlation_from_covariance(K):
    """Pearson correlation matrix from a covariance matrix: K_ij / sqrt(K_ii K_jj)."""
    K = np.asarray(K, dtype=float)
    d = np.sqrt(np.diag(K))
    return K / np.outer(d, d)


def covariance_identical_omega(a, G, C, sigma):
    """Closed-form stationary covariance (2M x 2M) when omega is the same at
    every node and C is symmetric (a may differ between nodes):

        K_xx = K_yy = (sigma^2 / 2) (-A)^{-1},  K_xy = K_yx = 0,
        A = diag(a) - G L

    (Project 3, result 8.) omega drops out entirely.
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
    """Largest stable Euler-Maruyama step: dt < min over eigenvalues lam of
    2 |Re lam| / |lam|^2 (project 3, result 11)."""
    lam = np.linalg.eigvals(J)
    if np.max(lam.real) >= 0.0:
        raise ValueError("J has an eigenvalue with non-negative real part")
    return float(np.min(2.0 * np.abs(lam.real) / np.abs(lam) ** 2))


def covariance_euler_maruyama(J, sigma, dt):
    """Exact stationary covariance of the linearised Euler-Maruyama map
    X <- (I + J dt) X + sigma sqrt(dt) xi (project 3). The right target for a
    simulation at finite dt."""
    if dt >= em_stability_limit(J):
        raise ValueError("Euler-Maruyama is unstable at this dt")
    B = np.eye(J.shape[0]) + J * dt
    return solve_discrete_lyapunov(B, sigma**2 * dt * np.eye(J.shape[0]))
