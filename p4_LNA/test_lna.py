"""
Tests for lna.py. Each one encodes an exact result (NOTES.md) or a small
example worked by hand. Passing them is the success criterion.

Run one group at a time while you work, using the full prefix, e.g.

    python -m pytest "C:\\Python-Deco-Project\\p4_LNA\\test_lna.py" -q -k "test_nested_"

One test is marked stochastic (seeded, so still deterministic, but slower).
"""

import numpy as np
import pytest

import lna


# ---------------------------------------------------------------------------
#  Shared small examples
# ---------------------------------------------------------------------------

def directed_example(M=8, seed=11):
    """Weighted, directed C with different a and omega at every node: the case
    where a transposed matrix changes the answer (project 3, result 10)."""
    rng = np.random.default_rng(seed)
    C = rng.random((M, M)) * (rng.random((M, M)) < 0.5)
    np.fill_diagonal(C, 0.0)
    a = rng.uniform(-1.0, -0.3, M)
    omega = rng.uniform(0.0, 2.0, M)
    return a, omega, 0.8, C


def nested_example(N=4, n=6, k=2, p_local=0.2, p_inter=0.3, seed=5):
    rng = np.random.default_rng(seed)
    SC = lna.synthetic_sc(N, rng)
    C = lna.nested_connectivity(SC, n, k, p_local, p_inter, rng)
    omega = lna.expand_to_nodes(rng.uniform(0.0503, 0.5027, N), n)
    return SC, C, omega


def lyapunov_residual(J, K, sigma):
    R = J @ K + K @ J.T + sigma**2 * np.eye(J.shape[0])
    return np.abs(R).max() / (np.abs(J).max() * np.abs(K).max())


# The scipy convention pinned by hand in project 2: for A = [[-1, 0], [3, -2]],
# A X + X A^T = -I has the solution X = [[0.5, 0.5], [0.5, 1.0]].
A_HAND = np.array([[-1.0, 0.0], [3.0, -2.0]])
X_HAND = np.array([[0.5, 0.5], [0.5, 1.0]])


# ---------------------------------------------------------------------------
#  Given helpers (pass before you write anything)
# ---------------------------------------------------------------------------

def test_given_helpers_expand_and_index_regions():
    assert np.array_equal(lna.region_of_node(3, 2), [0, 0, 1, 1, 2, 2])
    assert np.array_equal(lna.expand_to_nodes([0.1, 0.2], 3), [0.1, 0.1, 0.1, 0.2, 0.2, 0.2])


def test_given_sc_normalisation_and_synthetic_sc():
    SC = np.array([[5.0, 2.0, 4.0], [2.0, 7.0, 1.0], [4.0, 1.0, 9.0]])
    S = lna.normalise_sc(SC)
    assert np.allclose(S, [[0, 0.5, 1.0], [0.5, 0, 0.25], [1.0, 0.25, 0]])
    assert SC[0, 0] == 5.0                                   # input untouched
    with pytest.raises(ValueError):
        lna.normalise_sc(np.triu(SC))                        # triangular storage
    R = lna.synthetic_sc(10, np.random.default_rng(0))
    assert np.allclose(R, R.T) and np.all(np.diag(R) == 0) and R.max() == 1.0


# ---------------------------------------------------------------------------
#  TODO1-3: copied from project 3
# ---------------------------------------------------------------------------

def test_laplacian_matches_a_hand_worked_directed_example():
    C = np.array([[0.0, 2.0, 0.0], [1.0, 0.0, 3.0], [0.0, 0.0, 0.0]])
    expected = np.array([[2.0, -2.0, 0.0], [-1.0, 4.0, -3.0], [0.0, 0.0, 0.0]])
    assert np.allclose(lna.laplacian(C), expected)


def test_jacobian_matches_a_hand_worked_two_node_example():
    # node 0 takes input from node 1 with weight 2; nothing the other way
    C = np.array([[0.0, 2.0], [0.0, 0.0]])
    J = lna.network_jacobian([-1.0, -0.5], [0.3, 0.7], 0.5, C)
    expected = np.array([
        [-2.0,  1.0, -0.3,  0.0],
        [ 0.0, -0.5,  0.0, -0.7],
        [ 0.3,  0.0, -2.0,  1.0],
        [ 0.0,  0.7,  0.0, -0.5],
    ])
    assert np.allclose(J, expected)


def test_jacobian_of_identical_oscillators_has_the_predicted_spectrum():
    # ring of 12 nodes, 2 neighbours each side: mu_m = 2k - 2 sum cos(2 pi m d / N)
    N, k, a, w, G = 12, 2, -0.3, 1.1, 0.4
    C = np.zeros((N, N))
    for j in range(N):
        for d in range(1, k + 1):
            C[j, (j + d) % N] = C[j, (j - d) % N] = 1.0
    m = np.arange(N)
    mu = 2 * k - 2 * sum(np.cos(2 * np.pi * m * d / N) for d in range(1, k + 1))
    predicted = np.concatenate([a + 1j * w - G * mu, a - 1j * w - G * mu])
    got = np.linalg.eigvals(lna.network_jacobian(a, w, G, C))
    key = lambda z: (round(z.real, 9), round(z.imag, 9))
    assert np.allclose(sorted(got, key=key), sorted(predicted, key=key), atol=1e-12)


def test_prune_keeps_a_symmetric_subgraph_and_is_reproducible():
    A = lna.k_regular_graph(20, 6, np.random.default_rng(1))
    A_before = A.copy()
    P1 = lna.prune_edges(A, 0.5, np.random.default_rng(2))
    P2 = lna.prune_edges(A, 0.5, np.random.default_rng(2))
    assert np.array_equal(A, A_before)
    assert np.array_equal(P1, P2)
    assert np.array_equal(P1, P1.T)
    assert np.all((P1 == 0) | (P1 == A))
    assert 0 < P1.sum() < A.sum()
    assert np.array_equal(lna.prune_edges(A, 0.0, np.random.default_rng(3)), A)
    assert not lna.prune_edges(A, 1.0, np.random.default_rng(3)).any()


# ---------------------------------------------------------------------------
#  TODO4: nested connectivity
# ---------------------------------------------------------------------------

def test_nested_is_symmetric_with_a_zero_diagonal_and_the_right_shape():
    SC, C, _ = nested_example()
    assert C.shape == (24, 24)
    assert np.array_equal(C, C.T)
    assert np.all(np.diag(C) == 0)


def test_nested_unpruned_local_blocks_are_k_regular_with_weight_one():
    N, n, k = 5, 10, 4
    rng = np.random.default_rng(3)
    SC = lna.synthetic_sc(N, rng)
    C = lna.nested_connectivity(SC, n, k, 0.0, 0.0, rng)
    for I in range(N):
        block = C[I * n:(I + 1) * n, I * n:(I + 1) * n]
        assert np.all((block == 0) | (block == 1))
        assert np.array_equal(block.sum(axis=1), np.full(n, k))


def test_nested_prunes_each_local_edge_with_probability_p_local():
    # 20 regions of a 4-regular graph on 10 nodes: 400 local edges per graph,
    # 40 graphs. Standard deviation of the removed fraction is about 0.003.
    N, n, k, p = 20, 10, 4, 0.2
    SC = np.ones((N, N)) - np.eye(N)
    rng = np.random.default_rng(20)
    removed = []
    for _ in range(40):
        C = lna.nested_connectivity(SC, n, k, p, 0.0, rng)
        kept_edges = C.sum() / 2
        removed.append(1.0 - kept_edges / (N * n * k / 2))
    assert abs(np.mean(removed) - p) < 0.02


def test_nested_each_region_gets_its_own_local_graph():
    N, n, k = 6, 10, 4
    rng = np.random.default_rng(4)
    C = lna.nested_connectivity(lna.synthetic_sc(N, rng), n, k, 0.2, 0.0, rng)
    blocks = [C[I * n:(I + 1) * n, I * n:(I + 1) * n] for I in range(N)]
    distinct = {b.tobytes() for b in blocks}
    assert len(distinct) == N


def test_nested_with_no_inter_edges_is_block_diagonal():
    N, n = 4, 6
    rng = np.random.default_rng(5)
    C = lna.nested_connectivity(lna.synthetic_sc(N, rng), n, 2, 0.2, 0.0, rng)
    region = lna.region_of_node(N, n)
    assert not C[region[:, None] != region[None, :]].any()


def test_nested_inter_edges_carry_the_sc_weight_of_their_two_regions():
    N, n = 4, 5
    rng = np.random.default_rng(6)
    SC = lna.synthetic_sc(N, rng)
    C = lna.nested_connectivity(SC, n, 2, 0.2, 0.4, rng)
    region = lna.region_of_node(N, n)
    weight = SC[region[:, None], region[None, :]]
    across = region[:, None] != region[None, :]
    assert np.all((C[across] == 0) | (C[across] == weight[across]))
    assert C[across].any()


def test_nested_with_every_inter_edge_present_fills_the_blocks_with_sc():
    N, n = 3, 4
    rng = np.random.default_rng(7)
    SC = lna.synthetic_sc(N, rng)
    C = lna.nested_connectivity(SC, n, 2, 0.0, 1.0, rng)
    for I in range(N):
        for J in range(N):
            if I != J:
                assert np.all(C[I * n:(I + 1) * n, J * n:(J + 1) * n] == SC[I, J])


def test_nested_with_one_node_per_region_is_the_sc_itself():
    # n = 1, k = 0, p_inter = 1: the classic one-oscillator-per-region model
    rng = np.random.default_rng(8)
    SC = lna.synthetic_sc(7, rng)
    C = lna.nested_connectivity(SC, 1, 0, 0.0, 1.0, rng)
    assert np.array_equal(C, SC)


def test_nested_ignores_the_sc_diagonal_and_leaves_sc_alone():
    rng = np.random.default_rng(9)
    SC = lna.synthetic_sc(4, rng)
    SC_diag = SC.copy()
    np.fill_diagonal(SC_diag, 0.7)
    before = SC_diag.copy()
    C1 = lna.nested_connectivity(SC, 5, 2, 0.2, 0.5, np.random.default_rng(10))
    C2 = lna.nested_connectivity(SC_diag, 5, 2, 0.2, 0.5, np.random.default_rng(10))
    assert np.array_equal(C1, C2)
    assert np.array_equal(SC_diag, before)


def test_nested_is_reproducible_with_a_seeded_generator():
    SC = lna.synthetic_sc(4, np.random.default_rng(0))
    C1 = lna.nested_connectivity(SC, 6, 2, 0.2, 0.3, np.random.default_rng(12))
    C2 = lna.nested_connectivity(SC, 6, 2, 0.2, 0.3, np.random.default_rng(12))
    assert np.array_equal(C1, C2)


def test_nested_joins_each_cross_region_pair_with_probability_p_inter():
    # 10 regions x 10 nodes: 4500 cross-region pairs per graph, 20 graphs.
    # Standard deviation of the fraction over 90000 pairs is 0.0015.
    N, n, p = 10, 10, 0.1
    SC = np.ones((N, N)) - np.eye(N)
    rng = np.random.default_rng(13)
    region = lna.region_of_node(N, n)
    iu = np.triu_indices(N * n, 1)
    across = region[iu[0]] != region[iu[1]]
    fractions = []
    for _ in range(20):
        C = lna.nested_connectivity(SC, n, 2, 0.0, p, rng)
        fractions.append((C[iu][across] != 0).mean())
    assert abs(np.mean(fractions) - p) < 0.006


# ---------------------------------------------------------------------------
#  Stability for symmetric C (needs TODO2 and TODO4)
# ---------------------------------------------------------------------------

def test_stability_every_mode_decays_at_least_as_fast_as_the_slowest_node():
    # For symmetric C with non-negative weights: Re(lambda) <= max_j a_j for
    # every eigenvalue of J, whatever omega and G >= 0 are (NOTES.md, section 6)
    rng = np.random.default_rng(14)
    for _ in range(25):
        N, n = 4, 6
        SC = lna.synthetic_sc(N, rng)
        C = lna.nested_connectivity(SC, n, 2, rng.random(), rng.random(), rng)
        M = N * n
        a = rng.uniform(-1.0, -0.01, M)
        omega = rng.uniform(0.0, 2.0, M)
        G = rng.uniform(0.0, 5.0)
        lam = np.linalg.eigvals(lna.network_jacobian(a, omega, G, C))
        assert lam.real.max() <= a.max() + 1e-12


# ---------------------------------------------------------------------------
#  TODO5: Bartels-Stewart (scipy)
# ---------------------------------------------------------------------------

def test_bartels_stewart_matches_the_hand_worked_example():
    assert np.allclose(lna.covariance_bartels_stewart(A_HAND, 1.0), X_HAND, atol=1e-14)


def test_bartels_stewart_satisfies_its_own_equation_on_a_directed_network():
    a, omega, G, C = directed_example()
    J = lna.network_jacobian(a, omega, G, C)
    K = lna.covariance_bartels_stewart(J, 0.3)
    assert lyapunov_residual(J, K, 0.3) < 1e-12


def test_bartels_stewart_for_one_oscillator_is_sigma_squared_over_two_abs_a():
    J = lna.network_jacobian(-0.02, 0.3, 0.0, np.zeros((1, 1)))
    K = lna.covariance_bartels_stewart(J, 0.01)
    v = 0.01**2 / (2 * 0.02)
    assert np.allclose(K, v * np.eye(2), rtol=0, atol=1e-12 * v)


def test_bartels_stewart_refuses_an_unstable_network():
    J = lna.network_jacobian([0.1, -1.0], [0.5, 0.5], 0.0, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        lna.covariance_bartels_stewart(J, 0.1)


# ---------------------------------------------------------------------------
#  TODO6: eigendecomposition
# ---------------------------------------------------------------------------

def test_eigen_matches_the_hand_worked_example():
    K = lna.covariance_eigen(A_HAND, 1.0)
    assert np.allclose(K, X_HAND, atol=1e-14)


def test_eigen_returns_a_real_symmetric_matrix():
    a, omega, G, C = directed_example()
    K = lna.covariance_eigen(lna.network_jacobian(a, omega, G, C), 0.3)
    assert K.dtype == np.float64
    assert np.allclose(K, K.T, rtol=0, atol=1e-13 * np.abs(K).max())


def test_eigen_satisfies_its_own_equation_on_a_directed_network():
    a, omega, G, C = directed_example()
    J = lna.network_jacobian(a, omega, G, C)
    K = lna.covariance_eigen(J, 0.3)
    assert lyapunov_residual(J, K, 0.3) < 1e-12


def test_eigen_agrees_with_bartels_stewart_where_a_transpose_would_show():
    # directed C and different omega per node: J and J^T give K that differ
    a, omega, G, C = directed_example()
    J = lna.network_jacobian(a, omega, G, C)
    K_bs = lna.covariance_bartels_stewart(J, 0.3)
    K_eig = lna.covariance_eigen(J, 0.3)
    assert np.abs(K_eig - K_bs).max() < 1e-12 * np.abs(K_bs).max()
    # ... and this example really does see a transpose
    K_T = lna.covariance_bartels_stewart(J.T, 0.3)
    assert np.abs(K_T - K_bs).max() > 0.05 * np.abs(K_bs).max()


def test_eigen_matches_the_closed_form_for_identical_omega_and_symmetric_c():
    SC, C, _ = nested_example()
    M = C.shape[0]
    a = np.random.default_rng(15).uniform(-0.5, -0.02, M)
    K = lna.covariance_eigen(lna.network_jacobian(a, 0.3, 0.4, C), 0.1)
    K_exact = lna.covariance_identical_omega(a, 0.4, C, 0.1)
    assert np.abs(K - K_exact).max() < 1e-11 * np.abs(K_exact).max()


def test_eigen_matches_bartels_stewart_on_a_nested_network_at_the_working_point():
    # the paper's a = -0.02 with omega in its band: slow modes, the hard case
    SC, C, omega = nested_example(N=5, n=8, k=4)
    J = lna.network_jacobian(-0.02, omega, 0.3, C)
    K_bs = lna.covariance_bartels_stewart(J, 0.05)
    K_eig = lna.covariance_eigen(J, 0.05)
    assert np.abs(K_eig - K_bs).max() < 1e-10 * np.abs(K_bs).max()


def test_eigen_refuses_an_unstable_network():
    J = lna.network_jacobian([0.1, -1.0], [0.5, 0.5], 0.0, np.zeros((2, 2)))
    with pytest.raises(ValueError):
        lna.covariance_eigen(J, 0.1)


# ---------------------------------------------------------------------------
#  TODO7: region covariance
# ---------------------------------------------------------------------------

def test_region_covariance_matches_a_hand_worked_example():
    # two regions of two nodes; region signals (x0+x1)/2 and (x2+x3)/2
    Kxx = np.array([
        [4.0, 2.0, 1.0, 0.0],
        [2.0, 6.0, 0.0, 3.0],
        [1.0, 0.0, 5.0, 1.0],
        [0.0, 3.0, 1.0, 7.0],
    ])
    expected = np.array([
        [(4 + 2 + 2 + 6) / 4, (1 + 0 + 0 + 3) / 4],
        [(1 + 0 + 0 + 3) / 4, (5 + 1 + 1 + 7) / 4],
    ])
    assert np.allclose(lna.region_covariance(Kxx, 2), expected)


def test_region_covariance_with_one_node_per_region_is_kxx():
    rng = np.random.default_rng(16)
    B = rng.normal(size=(6, 6))
    Kxx = B @ B.T
    assert np.allclose(lna.region_covariance(Kxx, 1), Kxx, rtol=1e-14, atol=0)


def test_region_covariance_matches_an_explicit_double_loop():
    rng = np.random.default_rng(17)
    N, n = 3, 5
    B = rng.normal(size=(N * n, N * n))
    Kxx = B @ B.T
    before = Kxx.copy()
    expected = np.empty((N, N))
    for I in range(N):
        for J in range(N):
            total = 0.0
            for i in range(I * n, (I + 1) * n):
                for j in range(J * n, (J + 1) * n):
                    total += Kxx[i, j]
            expected[I, J] = total / n**2
    got = lna.region_covariance(Kxx, n)
    assert got.shape == (N, N)
    assert np.allclose(got, expected, rtol=1e-13, atol=0)
    assert np.array_equal(Kxx, before)


@pytest.mark.stochastic
def test_region_covariance_matches_a_simulation_of_averaged_signals():
    # Simulate the linearised Euler-Maruyama map on a small nested network,
    # 64 independent copies at once, average each region's x, and measure the
    # covariance of those averages. Target: region_covariance of the map's
    # exact covariance (project 3: the right theory at finite dt).
    N, n, sigma, dt = 3, 4, 1.0, 0.05
    rng = np.random.default_rng(18)
    SC = lna.synthetic_sc(N, rng)
    C = lna.nested_connectivity(SC, n, 2, 0.2, 0.5, rng)
    omega = lna.expand_to_nodes([0.4, 0.9, 1.5], n)
    J = lna.network_jacobian(-0.3, omega, 0.5, C)
    M = N * n
    target = lna.region_covariance(lna.covariance_euler_maruyama(J, sigma, dt)[:M, :M], n)

    R, burn, steps = 64, 800, 8000
    B = np.eye(2 * M) + J * dt
    X = np.zeros((2 * M, R))
    S = np.zeros((N, N))
    for s in range(burn + steps):
        X = B @ X + sigma * np.sqrt(dt) * rng.standard_normal((2 * M, R))
        if s >= burn:
            Y = X[:M].reshape(N, n, R).mean(axis=1)       # region signals
            S += Y @ Y.T
    measured = S / (steps * R)
    assert np.abs(measured - target).max() < 0.05 * np.abs(target).max()


# ---------------------------------------------------------------------------
#  TODO8: the pipeline
# ---------------------------------------------------------------------------

def test_model_fc_is_a_correlation_matrix():
    SC, C, omega = nested_example()
    FC = lna.model_fc(-0.02, omega, 0.3, C, 6)
    assert FC.shape == (4, 4)
    assert np.allclose(np.diag(FC), 1.0)
    assert np.allclose(FC, FC.T, atol=1e-12)
    assert np.all(np.abs(FC) <= 1.0 + 1e-12)


def test_model_fc_without_inter_region_edges_is_the_identity():
    N, n = 4, 6
    rng = np.random.default_rng(19)
    C = lna.nested_connectivity(lna.synthetic_sc(N, rng), n, 2, 0.2, 0.0, rng)
    omega = lna.expand_to_nodes(rng.uniform(0.0503, 0.5027, N), n)
    FC = lna.model_fc(-0.02, omega, 0.5, C, n)
    assert np.abs(FC - np.eye(N)).max() < 1e-12


def test_model_fc_without_coupling_is_the_identity():
    SC, C, omega = nested_example()
    FC = lna.model_fc(-0.02, omega, 0.0, C, 6)
    assert np.abs(FC - np.eye(4)).max() < 1e-12


def test_model_fc_does_not_depend_on_sigma():
    SC, C, omega = nested_example()
    FC1 = lna.model_fc(-0.02, omega, 0.3, C, 6, sigma=0.001)
    FC2 = lna.model_fc(-0.02, omega, 0.3, C, 6, sigma=0.5)
    assert np.abs(FC1 - FC2).max() < 1e-12


def test_model_fc_is_the_same_by_either_method():
    SC, C, omega = nested_example()
    FC1 = lna.model_fc(-0.02, omega, 0.3, C, 6, method="eigen")
    FC2 = lna.model_fc(-0.02, omega, 0.3, C, 6, method="bartels-stewart")
    assert np.abs(FC1 - FC2).max() < 1e-10


def test_model_fc_matches_the_closed_form_for_identical_omega():
    SC, C, _ = nested_example()
    M, n = C.shape[0], 6
    K = lna.covariance_identical_omega(-0.05, 0.3, C, 1.0)
    expected = lna.correlation_from_covariance(lna.region_covariance(K[:M, :M], n))
    FC = lna.model_fc(-0.05, 0.25, 0.3, C, n)
    assert np.abs(FC - expected).max() < 1e-11


def test_model_fc_with_one_node_per_region_is_the_node_correlation():
    a, omega, G, C = directed_example()
    M = C.shape[0]
    K = lna.covariance_bartels_stewart(lna.network_jacobian(a, omega, G, C), 1.0)
    expected = lna.correlation_from_covariance(K[:M, :M])
    FC = lna.model_fc(a, omega, G, C, 1)
    assert np.abs(FC - expected).max() < 1e-11


def test_model_fc_refuses_an_unknown_method():
    SC, C, omega = nested_example()
    with pytest.raises(ValueError):
        lna.model_fc(-0.02, omega, 0.3, C, 6, method="simulate")
