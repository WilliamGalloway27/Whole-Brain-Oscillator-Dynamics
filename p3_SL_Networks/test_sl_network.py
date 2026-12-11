"""
Tests for sl_network.py. Each test encodes an exact result (NOTES.md,
section 3) or a small example worked out by hand.

Groups, in the order the TODOs are meant to be done. Run one group with
-k and the full prefix, e.g. -k "test_rk4_" (a bare -k "laplacian" would also
pick up an RK4 test with "laplacian" in its name):

    test_laplacian_    TODO1     test_rk4_        TODO4    test_prune_    TODO7
    test_derivative_   TODO2     test_em_         TODO5    test_gap_      TODO8
    test_jacobian_     TODO3     test_lyapunov_   TODO6    test_graphs_   (given)

Tests marked "stochastic" sample noisy trajectories. They are seeded, so they
always give the same answer, but they are slower; skip them while developing
with  -k "not stochastic".
"""

import numpy as np
import pytest

from sl_network import (
    laplacian, network_derivative, network_jacobian,
    simulate_network_rk4, simulate_network_em,
    stationary_covariance_network, prune_edges, spectral_gap,
    ring_graph, directed_circulant_graph, k_regular_graph, erdos_renyi_graph,
    ring_laplacian_eigenvalues, directed_circulant_laplacian_eigenvalues,
    identical_oscillator_eigenvalues, covariance_identical_omega,
    covariance_euler_maruyama, em_stability_limit, radius_analytic,
)


# ---------------------------------------------------------------------------
#  Shared examples
# ---------------------------------------------------------------------------

def random_directed_weighted(M, density, seed):
    """Weighted, directed, zero-diagonal C. Not symmetric."""
    r = np.random.default_rng(seed)
    C = r.uniform(0.2, 1.5, (M, M)) * (r.random((M, M)) < density)
    np.fill_diagonal(C, 0.0)
    assert not np.allclose(C, C.T)
    return C


def random_symmetric_weighted(M, density, seed):
    r = np.random.default_rng(seed)
    C = r.uniform(0.2, 1.5, (M, M)) * (r.random((M, M)) < density)
    C = np.triu(C, 1)
    return C + C.T


def same_multiset(x, y, tol):
    """Every value of x has a partner in y within tol, and vice versa."""
    x = np.asarray(x); y = np.asarray(y)
    if x.size != y.size:
        return False
    d = np.abs(x[:, None] - y[None, :])
    return d.min(axis=1).max() < tol and d.min(axis=0).max() < tol


def explicit_double_loop(z, a, omega, G, C):
    """The network equation written with explicit loops: slow but unambiguous."""
    M = z.size
    a = np.broadcast_to(a, (M,)); omega = np.broadcast_to(omega, (M,))
    f = np.empty(M, dtype=complex)
    for j in range(M):
        coupling = 0.0
        for k in range(M):
            coupling += C[j, k] * (z[k] - z[j])
        f[j] = (a[j] + 1j * omega[j]) * z[j] - abs(z[j]) ** 2 * z[j] + G * coupling
    return f


# ===========================================================================
#  laplacian (TODO1)
# ===========================================================================

def test_laplacian_matches_a_hand_worked_directed_example():
    C = np.array([[0.0, 2.0, 0.0],
                  [1.0, 0.0, 3.0],
                  [0.0, 0.0, 0.0]])
    expected = np.array([[ 2.0, -2.0,  0.0],
                         [-1.0,  4.0, -3.0],
                         [ 0.0,  0.0,  0.0]])     # row sums on the diagonal
    np.testing.assert_allclose(laplacian(C), expected, atol=1e-15)


def test_laplacian_rows_sum_to_zero_for_any_graph():
    C = random_directed_weighted(15, 0.4, seed=1)
    L = laplacian(C)
    assert np.max(np.abs(L @ np.ones(15))) < 1e-12 * np.max(np.abs(C)) * 15


def test_laplacian_does_not_modify_its_input():
    C = random_directed_weighted(6, 0.5, seed=2)
    C_before = C.copy()
    laplacian(C)
    np.testing.assert_array_equal(C, C_before)


@pytest.mark.parametrize("N, k", [(12, 1), (20, 3), (31, 5)])
def test_laplacian_ring_eigenvalues_match_the_formula(N, k):
    numeric = np.sort(np.linalg.eigvalsh(laplacian(ring_graph(N, k))))
    exact = np.sort(ring_laplacian_eigenvalues(N, k))
    np.testing.assert_allclose(numeric, exact, atol=1e-12 * 4 * k)


def test_laplacian_directed_circulant_eigenvectors_are_fourier_modes():
    N, k = 16, 3
    L = laplacian(directed_circulant_graph(N, k))
    lam = directed_circulant_laplacian_eigenvalues(N, k)
    j = np.arange(N)
    for m in range(N):
        v = np.exp(2j * np.pi * m * j / N)
        np.testing.assert_allclose(L @ v, lam[m] * v, atol=1e-12 * 2 * k)


# ===========================================================================
#  network_derivative (TODO2)
# ===========================================================================

def test_derivative_vanishes_at_the_origin():
    C = random_directed_weighted(8, 0.5, seed=3)
    f = network_derivative(np.zeros(8, dtype=complex), -0.5, 1.0, 0.7, C)
    np.testing.assert_array_equal(f, np.zeros(8))


def test_derivative_direction_convention_on_two_nodes():
    # C[0, 1] = 1: node 0 receives from node 1, node 1 receives nothing.
    C = np.array([[0.0, 1.0],
                  [0.0, 0.0]])
    w = 0.5 + 0.5j
    z = np.array([0.0, w])
    f = network_derivative(z, 0.0, 0.0, 1.0, C)
    # node 0: only coupling, G * C01 * (z1 - z0) = w
    # node 1: no coupling, only the cubic term -|w|^2 w = -0.5 w
    np.testing.assert_allclose(f, [w, -0.5 * w], atol=1e-15)


def test_derivative_matches_an_explicit_double_loop():
    M = 9
    r = np.random.default_rng(4)
    C = random_directed_weighted(M, 0.5, seed=5)
    a = r.uniform(-1.0, 0.5, M)
    omega = r.uniform(0.2, 2.0, M)
    z = r.normal(size=M) + 1j * r.normal(size=M)
    expected = explicit_double_loop(z, a, omega, 0.8, C)
    np.testing.assert_allclose(network_derivative(z, a, omega, 0.8, C), expected,
                               rtol=1e-13, atol=1e-13)


def test_derivative_with_no_coupling_is_project_2_at_every_node():
    M = 7
    r = np.random.default_rng(6)
    a = r.uniform(-1.0, 1.0, M)
    omega = r.uniform(0.0, 3.0, M)
    z = r.normal(size=M) + 1j * r.normal(size=M)
    single = (a + 1j * omega) * z - np.abs(z) ** 2 * z
    C = random_directed_weighted(M, 0.6, seed=7)
    np.testing.assert_allclose(network_derivative(z, a, omega, 0.0, C), single, rtol=1e-14)
    np.testing.assert_allclose(network_derivative(z, a, omega, 0.9, np.zeros((M, M))), single,
                               rtol=1e-14)


def test_derivative_coupling_vanishes_when_all_nodes_are_equal():
    M = 6
    C = random_directed_weighted(M, 0.7, seed=8)
    z = np.full(M, 0.3 - 0.8j)
    single = (-0.2 + 1.1j) * z - np.abs(z) ** 2 * z
    np.testing.assert_allclose(network_derivative(z, -0.2, 1.1, 2.5, C), single, rtol=1e-14)


def test_derivative_coupling_sums_to_zero_over_nodes_for_symmetric_c():
    M = 10
    r = np.random.default_rng(9)
    C = random_symmetric_weighted(M, 0.5, seed=10)
    z = r.normal(size=M) + 1j * r.normal(size=M)
    coupling = network_derivative(z, 0.0, 0.0, 1.3, C) - network_derivative(z, 0.0, 0.0, 0.0, C)
    assert abs(coupling.sum()) < 1e-12 * np.abs(coupling).sum()


def test_derivative_returns_a_complex_array_and_leaves_z_alone():
    M = 5
    z = np.linspace(0.1, 0.5, M) + 0.2j
    z_before = z.copy()
    f = network_derivative(z, -0.3, 0.7, 0.4, ring_graph(M, 1))
    assert f.shape == (M,) and np.iscomplexobj(f)
    np.testing.assert_array_equal(z, z_before)


# ===========================================================================
#  network_jacobian (TODO3)
# ===========================================================================

def test_jacobian_matches_a_hand_worked_two_node_example():
    a = np.array([-1.0, -2.0])
    omega = np.array([3.0, 5.0])
    C = np.array([[0.0, 2.0],
                  [0.0, 0.0]])          # node 0 receives from node 1, weight 2
    # L = [[2, -2], [0, 0]];  A = diag(a) - 0.5 L = [[-2, 1], [0, -2]]
    expected = np.array([[-2.0,  1.0, -3.0,  0.0],
                         [ 0.0, -2.0,  0.0, -5.0],
                         [ 3.0,  0.0, -2.0,  1.0],
                         [ 0.0,  5.0,  0.0, -2.0]])
    np.testing.assert_allclose(network_jacobian(a, omega, 0.5, C), expected, atol=1e-15)


def test_jacobian_without_coupling_is_project_2_block_by_block():
    a = np.array([-0.4, -1.0, 0.3])
    omega = np.array([0.5, 2.0, 7.0])
    J = network_jacobian(a, omega, 1.0, np.zeros((3, 3)))
    for j in range(3):
        block = J[np.ix_([j, j + 3], [j, j + 3])]
        np.testing.assert_allclose(block, [[a[j], -omega[j]], [omega[j], a[j]]], atol=1e-15)
    off = J.copy()
    for j in range(3):
        off[np.ix_([j, j + 3], [j, j + 3])] = 0.0
    assert np.all(off == 0.0)


def test_jacobian_accepts_scalars_and_arrays_alike():
    C = random_directed_weighted(5, 0.5, seed=11)
    J_scalar = network_jacobian(-0.3, 1.2, 0.6, C)
    J_array = network_jacobian(np.full(5, -0.3), np.full(5, 1.2), 0.6, C)
    assert J_scalar.shape == (10, 10)
    np.testing.assert_allclose(J_scalar, J_array, atol=1e-15)


def test_jacobian_matches_a_finite_difference_of_the_full_network():
    # The general case: different a and omega at every node, directed weighted C.
    M = 8
    r = np.random.default_rng(12)
    a = -r.uniform(0.1, 1.0, M)
    omega = r.uniform(0.2, 2.0, M)
    C = random_directed_weighted(M, 0.5, seed=13)
    G = 0.7
    J = network_jacobian(a, omega, G, C)
    h = 1e-7
    J_fd = np.zeros((2 * M, 2 * M))
    for i in range(2 * M):
        dz = np.zeros(M, dtype=complex)
        if i < M:
            dz[i] = h
        else:
            dz[i - M] = 1j * h
        f = network_derivative(dz, a, omega, G, C) - network_derivative(-dz, a, omega, G, C)
        J_fd[:, i] = np.concatenate([f.real, f.imag]) / (2 * h)
    np.testing.assert_allclose(J, J_fd, atol=1e-7)


@pytest.mark.parametrize("graph", ["ring", "directed_circulant"])
def test_jacobian_identical_oscillators_have_the_predicted_spectrum(graph):
    N, k, a, omega, G = 20, 3, -0.3, 1.7, 0.4
    if graph == "ring":
        C, lam = ring_graph(N, k), ring_laplacian_eigenvalues(N, k)
    else:
        C, lam = directed_circulant_graph(N, k), directed_circulant_laplacian_eigenvalues(N, k)
    numeric = np.linalg.eigvals(network_jacobian(a, omega, G, C))
    predicted = identical_oscillator_eigenvalues(a, omega, G, lam)
    assert same_multiset(numeric, predicted, tol=1e-9)


def test_jacobian_uniform_mode_decays_at_a_whatever_the_coupling():
    C = random_directed_weighted(10, 0.5, seed=14)
    a, omega = -0.25, 0.9
    for G in [0.0, 0.5, 5.0]:
        ev = np.linalg.eigvals(network_jacobian(a, omega, G, C))
        for target in [a + 1j * omega, a - 1j * omega]:
            assert np.min(np.abs(ev - target)) < 1e-9 * max(1.0, G * C.sum(axis=1).max())


# ===========================================================================
#  simulate_network_rk4 (TODO4)
# ===========================================================================

def test_rk4_records_the_initial_condition_and_has_the_right_shapes():
    z0 = np.array([0.1, 0.2j, -0.3, 0.05 + 0.05j, 0.0])
    t, z = simulate_network_rk4(z0, -0.2, 1.0, 0.3, ring_graph(5, 1), dt=0.1, t_max=1.0,
                                record_every=2)
    np.testing.assert_allclose(t, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], atol=1e-12)
    assert z.shape == (6, 5)
    np.testing.assert_array_equal(z[0], z0)


def test_rk4_record_every_subsamples_the_full_run():
    r = np.random.default_rng(15)
    z0 = 0.3 * (r.normal(size=6) + 1j * r.normal(size=6))
    C = random_directed_weighted(6, 0.5, seed=16)
    _, z_all = simulate_network_rk4(z0, 0.2, 1.3, 0.5, C, dt=0.01, t_max=2.0, record_every=1)
    _, z_sub = simulate_network_rk4(z0, 0.2, 1.3, 0.5, C, dt=0.01, t_max=2.0, record_every=5)
    np.testing.assert_allclose(z_sub, z_all[::5], rtol=1e-13, atol=1e-15)


def test_rk4_does_not_modify_z0():
    z0 = np.array([0.1 + 0.2j, -0.3, 0.4j])
    z_before = z0.copy()
    simulate_network_rk4(z0, -0.5, 1.0, 0.2, ring_graph(3, 1), dt=0.05, t_max=0.5)
    np.testing.assert_array_equal(z0, z_before)


def test_rk4_without_coupling_matches_the_exact_radius_at_every_node():
    a = np.array([-0.5, 0.0, 0.3, 1.0])
    r0 = np.array([0.8, 0.6, 0.05, 1.7])
    z0 = r0 * np.exp(1j * np.array([0.0, 1.0, 2.0, 3.0]))
    t, z = simulate_network_rk4(z0, a, np.array([1.0, 2.0, 0.5, 3.0]), 1.0, np.zeros((4, 4)),
                                dt=0.005, t_max=10.0, record_every=20)
    for j in range(4):
        np.testing.assert_allclose(np.abs(z[:, j]), radius_analytic(t, r0[j], a[j]), atol=1e-8)


@pytest.mark.parametrize("graph", ["ring", "directed_circulant"])
def test_rk4_laplacian_modes_decay_at_a_minus_g_times_the_eigenvalue(graph):
    # Small amplitude along one mode: the cubic term is ~1e-8 of the linear one.
    N, k, a, omega, G, T = 20, 3, -0.3, 1.2, 0.25, 5.0
    j = np.arange(N)
    if graph == "ring":
        C = ring_graph(N, k)
        lam = ring_laplacian_eigenvalues(N, k)
        modes = [(m, np.cos(2 * np.pi * m * j / N)) for m in [0, 1, 4, 10]]
    else:
        C = directed_circulant_graph(N, k)
        lam = directed_circulant_laplacian_eigenvalues(N, k)
        modes = [(m, np.exp(2j * np.pi * m * j / N)) for m in [0, 1, 4, 10]]
    for m, v in modes:
        z0 = 1e-4 * v / np.linalg.norm(v)
        t, z = simulate_network_rk4(z0, a, omega, G, C, dt=0.01, t_max=T, record_every=500)
        rate = np.log(np.linalg.norm(z[-1]) / np.linalg.norm(z0)) / T
        assert abs(rate - (a - G * lam[m].real)) < 1e-6, (m, rate, a - G * lam[m].real)


def test_rk4_synchronous_limit_cycle_is_exact_for_any_coupling():
    # Above the bifurcation, all nodes equal stays all nodes equal: the
    # coupling vanishes, and each node follows project 2's exact radius.
    C = random_directed_weighted(7, 0.6, seed=17)
    z0 = np.full(7, 0.2 * np.exp(0.4j))
    t, z = simulate_network_rk4(z0, 0.6, 1.3, 0.8, C, dt=0.005, t_max=10.0, record_every=50)
    assert np.max(np.abs(z - z[:, :1])) < 1e-12
    np.testing.assert_allclose(np.abs(z[:, 0]), radius_analytic(t, 0.2, 0.6), atol=1e-8)


def test_rk4_converges_at_fourth_order():
    N = 10
    r = np.random.default_rng(18)
    z0 = 0.5 * (r.normal(size=N) + 1j * r.normal(size=N))
    omega = r.uniform(0.5, 2.0, N)
    C = ring_graph(N, 2)
    T = 4.0
    _, z_ref = simulate_network_rk4(z0, 0.5, omega, 0.3, C, dt=0.00125, t_max=T, record_every=3200)
    errs = []
    for dt in [0.04, 0.02, 0.01]:
        _, z = simulate_network_rk4(z0, 0.5, omega, 0.3, C, dt=dt, t_max=T,
                                    record_every=int(round(T / dt)))
        errs.append(np.max(np.abs(z[-1] - z_ref[-1])))
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    assert all(10.0 < q < 24.0 for q in ratios), ratios


# ===========================================================================
#  simulate_network_em (TODO5)
# ===========================================================================

def test_em_is_reproducible_with_a_seeded_generator():
    C = ring_graph(6, 1)
    kw = dict(z0=np.zeros(6), a=-0.5, omega=1.0, G=0.3, C=C, sigma=0.1, dt=0.01, t_max=1.0)
    _, z1 = simulate_network_em(**kw, rng=np.random.default_rng(19))
    _, z2 = simulate_network_em(**kw, rng=np.random.default_rng(19))
    _, z3 = simulate_network_em(**kw, rng=np.random.default_rng(20))
    np.testing.assert_array_equal(z1, z2)
    assert not np.allclose(z1, z3)


def test_em_records_like_rk4():
    t, z = simulate_network_em(np.zeros(4), -0.5, 1.0, 0.3, ring_graph(4, 1), sigma=0.1,
                               dt=0.01, t_max=1.0, record_every=10,
                               rng=np.random.default_rng(21))
    assert t.shape == (11,) and z.shape == (11, 4)
    np.testing.assert_allclose(t[-1], 1.0)
    assert np.all(z[0] == 0.0)


def test_em_without_noise_is_first_order_accurate():
    N = 8
    r = np.random.default_rng(22)
    z0 = 0.5 * (r.normal(size=N) + 1j * r.normal(size=N))
    C = random_directed_weighted(N, 0.5, seed=23)
    T = 2.0
    _, z_ref = simulate_network_rk4(z0, -0.3, 1.0, 0.4, C, dt=0.001, t_max=T, record_every=2000)
    errs = []
    for dt in [0.02, 0.01, 0.005]:
        _, z = simulate_network_em(z0, -0.3, 1.0, 0.4, C, sigma=0.0, dt=dt, t_max=T,
                                   record_every=int(round(T / dt)),
                                   rng=np.random.default_rng(0))
        errs.append(np.max(np.abs(z[-1] - z_ref[-1])))
    ratios = [errs[0] / errs[1], errs[1] / errs[2]]
    assert all(1.7 < q < 2.4 for q in ratios), ratios


def _pooled_covariance(z_records, R, M):
    """Covariance of (x_1..x_M, y_1..y_M), pooled over R identical copies of an
    M-node network stored side by side (copy r occupies nodes r*M .. r*M+M-1).
    The stationary mean is exactly zero, so it is not subtracted."""
    z = z_records.reshape(-1, R, M).reshape(-1, M)
    X = np.concatenate([z.real, z.imag], axis=1)
    return X.T @ X / X.shape[0]


@pytest.mark.stochastic
def test_em_uncoupled_nodes_have_independent_noise():
    # C = 0: 20 independent copies of project 2's oscillator. Over 780 pairs of
    # components the largest chance correlation is ~0.2 (measured over 12
    # seeds: at most 0.18). Noise shared between nodes gives ~1.
    M = 20
    _, z = simulate_network_em(np.zeros(M), -1.0, np.linspace(0.3, 3.0, M), 0.0,
                               np.zeros((M, M)), sigma=0.02, dt=0.01, t_max=300.0,
                               record_every=10, rng=np.random.default_rng(24))
    K = _pooled_covariance(z[100:], 1, M)
    d = np.sqrt(np.diag(K))
    corr = K / np.outer(d, d)
    off = corr - np.diag(np.diag(corr))
    assert np.max(np.abs(off)) < 0.5, np.max(np.abs(off))


@pytest.mark.stochastic
def test_em_stationary_covariance_matches_the_exact_discrete_map():
    # A 4-node network with directed C and different omega per node, so every
    # block of K matters, including K_xy (27% of the largest entry here), whose
    # sign depends on the rotation sense.
    #
    # 64 independent copies run side by side as one block-diagonal network,
    # which gives 64 times the data for one simulation.
    #
    # Target: the scheme's own stationary covariance at this dt, which differs
    # from the continuous-time answer by 8% of the largest entry. sigma is kept
    # small (sigma^2 / a^2 < 0.001) so the cubic term changes the variance by
    # well under 1% (project 2, section 7.4b). At sigma = 0.2 it would be 13%.
    #
    # Measured over 12 seeds: error at most 0.023 of the largest entry (limit
    # 0.05), at most 0.27 of the map-vs-continuous difference (limit 0.6), K_xy
    # projection 0.97 to 1.03 (limits 0.85 to 1.15; a reversed rotation gives -1).
    M, R = 4, 64
    r = np.random.default_rng(49)
    a = -r.uniform(0.3, 0.6, M)
    omega = r.uniform(0.2, 2.5, M)
    C = random_directed_weighted(M, 0.7, seed=549)
    G, sigma, dt = 1.0, 0.02, 0.02
    J = network_jacobian(a, omega, G, C)
    K_map = covariance_euler_maruyama(J, sigma, dt)
    K_continuous = stationary_covariance_network(a, omega, G, C, sigma)

    _, z = simulate_network_em(np.zeros(M * R), np.tile(a, R), np.tile(omega, R), G,
                               np.kron(np.eye(R), C), sigma, dt, t_max=200.0,
                               record_every=5, rng=np.random.default_rng(27))
    K = _pooled_covariance(z[100:], R, M)          # drop the first 10 time units

    err = np.max(np.abs(K - K_map))
    assert err < 0.05 * np.max(np.abs(K_map)), err / np.max(np.abs(K_map))
    assert err < 0.6 * np.max(np.abs(K_map - K_continuous))
    Kxy, Kxy_map = K[:M, M:], K_map[:M, M:]
    projection = np.sum(Kxy * Kxy_map) / np.sum(Kxy_map ** 2)
    assert 0.85 < projection < 1.15, projection


# ===========================================================================
#  stationary_covariance_network (TODO6)
# ===========================================================================

def test_lyapunov_solution_satisfies_its_own_equation():
    M = 8
    r = np.random.default_rng(28)
    a = -r.uniform(0.3, 1.0, M)
    omega = r.uniform(0.2, 2.0, M)
    C = random_directed_weighted(M, 0.5, seed=29)
    sigma = 0.3
    J = network_jacobian(a, omega, 0.6, C)
    K = stationary_covariance_network(a, omega, 0.6, C, sigma)
    residual = J @ K + K @ J.T + sigma**2 * np.eye(2 * M)
    assert np.max(np.abs(residual)) < 1e-12 * sigma**2 * 2 * M


@pytest.mark.parametrize("seed, G", [(30, 0.2), (31, 1.0), (32, 3.0)])
def test_lyapunov_matches_the_closed_form_for_identical_omega_and_symmetric_c(seed, G):
    M = 10
    r = np.random.default_rng(seed)
    a = -r.uniform(0.1, 1.0, M)
    C = random_symmetric_weighted(M, 0.4, seed=seed + 100)
    K = stationary_covariance_network(a, 1.3, G, C, 0.25)
    K_exact = covariance_identical_omega(a, G, C, 0.25)
    np.testing.assert_allclose(K, K_exact, atol=1e-12 * np.max(np.abs(K_exact)))


def test_lyapunov_without_coupling_is_project_2_at_every_node():
    a = np.array([-0.4, -1.0, -2.5])
    sigma = 0.3
    K = stationary_covariance_network(a, np.array([0.5, 3.0, 9.0]), 1.0, np.zeros((3, 3)), sigma)
    expected = np.diag(np.tile(sigma**2 / (2 * np.abs(a)), 2))
    np.testing.assert_allclose(K, expected, atol=1e-14)


def test_lyapunov_solver_convention_is_pinned_on_a_directed_example():
    # The two-node Jacobian from the jacobian tests, written out by hand, and
    # the Lyapunov equation solved by brute force: (I (x) J + J (x) I) vec K = -sigma^2 vec I.
    # Passing J^T to the solver instead of J changes K here; with a symmetric C
    # it would not (NOTES.md, result 10).
    a, omega, C = np.array([-1.0, -2.0]), np.array([3.0, 5.0]), np.array([[0.0, 2.0], [0.0, 0.0]])
    J = np.array([[-2.0,  1.0, -3.0,  0.0],
                  [ 0.0, -2.0,  0.0, -5.0],
                  [ 3.0,  0.0, -2.0,  1.0],
                  [ 0.0,  5.0,  0.0, -2.0]])
    sigma = 0.5
    I4 = np.eye(4)
    vecK = np.linalg.solve(np.kron(I4, J) + np.kron(J, I4), -sigma**2 * I4.reshape(-1))
    K_exact = vecK.reshape(4, 4)
    K = stationary_covariance_network(a, omega, 0.5, C, sigma)
    np.testing.assert_allclose(K, K_exact, atol=1e-14)


def test_lyapunov_result_is_symmetric_and_positive_definite():
    C = random_directed_weighted(6, 0.5, seed=33)
    K = stationary_covariance_network(-0.5, np.linspace(0.3, 1.8, 6), 0.4, C, 0.2)
    np.testing.assert_allclose(K, K.T, atol=1e-15)
    assert np.min(np.linalg.eigvalsh((K + K.T) / 2)) > 0.0


def test_lyapunov_flipping_every_omega_flips_only_the_cross_block():
    M = 6
    C = random_directed_weighted(M, 0.5, seed=34)
    omega = np.linspace(0.4, 2.0, M)
    K1 = stationary_covariance_network(-0.5, omega, 0.6, C, 0.2)
    K2 = stationary_covariance_network(-0.5, -omega, 0.6, C, 0.2)
    s = np.max(np.abs(K1))
    np.testing.assert_allclose(K2[:M, :M], K1[:M, :M], atol=1e-13 * s)
    np.testing.assert_allclose(K2[:M, M:], -K1[:M, M:], atol=1e-13 * s)


def test_lyapunov_refuses_an_unstable_network():
    with pytest.raises(ValueError):
        stationary_covariance_network(np.array([-0.5, 0.2, -0.5]), 1.0, 0.0,
                                      np.zeros((3, 3)), 0.1)


# ===========================================================================
#  prune_edges (TODO7)
# ===========================================================================

def weighted_k_regular(seed):
    r = np.random.default_rng(seed)
    A = k_regular_graph(40, 20, r)
    W = np.triu(r.uniform(0.5, 2.0, (40, 40)), 1)
    return A * (W + W.T)                       # distinct weights catch "set to 1"


def test_prune_keeps_a_symmetric_subgraph_with_original_weights():
    A = weighted_k_regular(35)
    P = prune_edges(A, 0.4, np.random.default_rng(36))
    np.testing.assert_array_equal(P, P.T)
    assert np.all(np.diag(P) == 0.0)
    assert np.all((P == 0.0) | (P == A))      # every entry kept as is, or removed
    assert 0 < np.count_nonzero(P) < np.count_nonzero(A)


def test_prune_does_not_modify_its_input():
    A = weighted_k_regular(37)
    A_before = A.copy()
    prune_edges(A, 0.5, np.random.default_rng(38))
    np.testing.assert_array_equal(A, A_before)


def test_prune_with_p_zero_keeps_everything_and_p_one_removes_everything():
    A = weighted_k_regular(39)
    np.testing.assert_array_equal(prune_edges(A, 0.0, np.random.default_rng(40)), A)
    np.testing.assert_array_equal(prune_edges(A, 1.0, np.random.default_rng(41)), np.zeros_like(A))


def test_prune_is_reproducible_with_a_seeded_generator():
    A = weighted_k_regular(42)
    P1 = prune_edges(A, 0.3, np.random.default_rng(43))
    P2 = prune_edges(A, 0.3, np.random.default_rng(43))
    P3 = prune_edges(A, 0.3, np.random.default_rng(44))
    np.testing.assert_array_equal(P1, P2)
    assert not np.array_equal(P1, P3)


@pytest.mark.parametrize("p_local", [0.2, 0.8])
def test_prune_removes_each_edge_with_probability_p_local(p_local):
    # 200 graphs x 400 edges. Standard error of the kept fraction ~0.0014.
    A = k_regular_graph(40, 20, np.random.default_rng(45))
    r = np.random.default_rng(46)
    kept = [np.count_nonzero(np.triu(prune_edges(A, p_local, r))) for _ in range(200)]
    fraction = np.mean(kept) / 400
    assert abs(fraction - (1 - p_local)) < 0.01, fraction


def test_prune_draws_every_edge_independently():
    # Independent draws make the kept count binomial: variance 400 p (1 - p).
    # Removing a fixed number, or deciding all edges with one draw, would not.
    A = k_regular_graph(40, 20, np.random.default_rng(47))
    r = np.random.default_rng(48)
    p = 0.3
    kept = np.array([np.count_nonzero(np.triu(prune_edges(A, p, r))) for _ in range(400)])
    ratio = kept.var(ddof=1) / (400 * p * (1 - p))
    assert 0.7 < ratio < 1.4, ratio


# ===========================================================================
#  spectral_gap (TODO8)
# ===========================================================================

@pytest.mark.parametrize("n", [5, 12, 40])
def test_gap_of_a_complete_graph_is_n(n):
    # eigenvalues n - 1 (once) and -1 (n - 1 times)
    A = np.ones((n, n)) - np.eye(n)
    assert spectral_gap(A) == pytest.approx(n, abs=1e-10 * n)


@pytest.mark.parametrize("N", [6, 15, 40])
def test_gap_of_a_cycle(N):
    assert spectral_gap(ring_graph(N, 1)) == pytest.approx(2 - 2 * np.cos(2 * np.pi / N), abs=1e-12)


def test_gap_orders_by_value_not_by_size():
    # Complete bipartite K_{m,m}: eigenvalues m, 0 (2m - 2 times), -m.
    # By value the gap is m - 0 = m. Sorting by size would pair m with -m.
    m = 8
    B = np.ones((m, m))
    A = np.block([[np.zeros((m, m)), B], [B, np.zeros((m, m))]])
    assert spectral_gap(A) == pytest.approx(m, abs=1e-10 * m)


def test_gap_is_zero_when_the_top_eigenvalue_is_repeated():
    # Two separate copies of K_6: lambda_0 = lambda_1 = 5.
    K6 = np.ones((6, 6)) - np.eye(6)
    A = np.block([[K6, np.zeros((6, 6))], [np.zeros((6, 6)), K6]])
    assert spectral_gap(A) == pytest.approx(0.0, abs=1e-12)


def test_gap_of_a_regular_graph_equals_the_laplacian_algebraic_connectivity():
    # NOTES.md, result 12: for a k-regular graph, L = kI - A.
    A = k_regular_graph(40, 20, np.random.default_rng(49))
    mu = np.sort(np.linalg.eigvalsh(np.diag(A.sum(axis=1)) - A))
    assert spectral_gap(A) == pytest.approx(mu[1], abs=1e-10 * 20)


def test_gap_scales_with_the_edge_weights():
    A = k_regular_graph(30, 6, np.random.default_rng(50))
    assert spectral_gap(2.5 * A) == pytest.approx(2.5 * spectral_gap(A), rel=1e-12)


def test_gap_of_an_empty_graph_is_zero():
    assert spectral_gap(np.zeros((10, 10))) == pytest.approx(0.0, abs=1e-15)


def test_gap_refuses_a_directed_matrix():
    with pytest.raises(ValueError):
        spectral_gap(directed_circulant_graph(10, 2))


# ===========================================================================
#  graph builders (given; these check the builders and networkx)
# ===========================================================================

def test_graphs_k_regular_builder():
    A = k_regular_graph(40, 20, np.random.default_rng(51))
    np.testing.assert_array_equal(A, A.T)
    assert np.all(np.diag(A) == 0.0) and set(np.unique(A)) <= {0.0, 1.0}
    assert np.all(A.sum(axis=1) == 20)
    np.testing.assert_array_equal(A, k_regular_graph(40, 20, np.random.default_rng(51)))


def test_graphs_erdos_renyi_builder():
    A = erdos_renyi_graph(40, 0.3, np.random.default_rng(52))
    np.testing.assert_array_equal(A, A.T)
    assert np.all(np.diag(A) == 0.0)
    assert 0.2 < np.count_nonzero(np.triu(A)) / 780 < 0.4
