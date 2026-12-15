import numpy as np
import pytest
from python.microelasticity import (
    acoustic_tensor,
    cubic_stiffness,
    isotropic_green_operator,
    elastic_kernel,
)


@pytest.fixture
def cubic_C():
    """Illustrative anisotropic cubic stiffness tensor in Pa."""
    return cubic_stiffness(250e9, 150e9, 100e9)


@pytest.fixture
def dilatational_eigenstrain():
    return 0.01 * np.eye(3)


def test_stiffness_symmetries_and_born_stability(cubic_C):
    """1. Verify minor/major symmetries of C_ijkl and positive definiteness."""
    np.testing.assert_allclose(cubic_C, np.swapaxes(cubic_C, 0, 1), atol=1e-6)
    np.testing.assert_allclose(cubic_C, np.swapaxes(cubic_C, 2, 3), atol=1e-6)
    np.testing.assert_allclose(cubic_C, np.transpose(cubic_C, (2, 3, 0, 1)), atol=1e-6)

    C11, C12, C44 = cubic_C[0, 0, 0, 0], cubic_C[0, 0, 1, 1], cubic_C[0, 1, 0, 1]
    assert C11 - C12 > 0.0
    assert C11 + 2 * C12 > 0.0
    assert C44 > 0.0


def test_eigenvalues_100(cubic_C):
    """2. Verify acoustic tensor eigenvalues along <100> in GPa."""
    n = np.array([1.0, 0.0, 0.0])
    Gamma = acoustic_tensor(cubic_C, n)
    eigvals_gpa = np.sort(np.linalg.eigvalsh(Gamma)) / 1e9

    expected = np.array([100.0, 100.0, 250.0])
    np.testing.assert_allclose(eigvals_gpa, expected, rtol=1e-12, atol=1e-12)


def test_eigenvalues_110(cubic_C):
    """3. Verify acoustic tensor eigenvalues along <110> in GPa."""
    n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    Gamma = acoustic_tensor(cubic_C, n)
    eigvals_gpa = np.sort(np.linalg.eigvalsh(Gamma)) / 1e9

    expected = np.array([50.0, 100.0, 300.0])
    np.testing.assert_allclose(eigvals_gpa, expected, rtol=1e-12, atol=1e-12)


def test_eigenvalues_111(cubic_C):
    """4. Verify acoustic tensor eigenvalues along <111> in GPa."""
    n = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    Gamma = acoustic_tensor(cubic_C, n)
    eigvals_gpa = np.sort(np.linalg.eigvalsh(Gamma)) / 1e9

    expected = np.array([200.0 / 3.0, 200.0 / 3.0, 950.0 / 3.0])
    np.testing.assert_allclose(eigvals_gpa, expected, rtol=1e-12, atol=1e-12)


def test_green_operator_inverse():
    """5. Verify Gamma(n) @ Omega_iso(n) == I for an isotropic crystal."""
    lam, G = 150e9, 100e9
    C_iso = cubic_stiffness(lam + 2.0 * G, lam, G)
    n = np.array([1.0, 2.0, 3.0])

    Gamma = acoustic_tensor(C_iso, n)
    Omega = isotropic_green_operator(lam, G, n)

    np.testing.assert_allclose(
        Gamma @ Omega,
        np.eye(3),
        rtol=1e-12,
        atol=1e-12,
    )


def test_green_operator_analytical_110_scaled():
    """6. Compare isotropic Omega along <110> against exact matrix scaled by 1e9."""
    lam, G = 150e9, 100e9
    n = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    Omega_num_gpa_inv = isotropic_green_operator(lam, G, n) * 1e9

    # Analytical isotropic Omega along [110]/sqrt(2) for lam=150 GPa, G=100 GPa:
    # (I - n⊗n)/100 + (n⊗n)/350 = [[9/1400, -5/1400, 0], [-5/1400, 9/1400, 0], [0, 0, 1/100]]
    Omega_exact_gpa_inv = np.array(
        [
            [9.0 / 1400.0, -5.0 / 1400.0, 0.0],
            [-5.0 / 1400.0, 9.0 / 1400.0, 0.0],
            [0.0, 0.0, 1.0 / 100.0],
        ]
    )

    np.testing.assert_allclose(
        Omega_num_gpa_inv,
        Omega_exact_gpa_inv,
        rtol=1e-12,
        atol=1e-12,
    )


def test_wavevector_normalization_and_inversion_symmetry():
    """7. Verify isotropic Omega(k) == Omega(k / |k|) == Omega(-k)."""
    lam, G = 150e9, 100e9
    k = np.array([2.0, -3.0, 6.0])
    n = k / np.linalg.norm(k)

    Omega_k = isotropic_green_operator(lam, G, k) * 1e9
    Omega_n = isotropic_green_operator(lam, G, n) * 1e9
    Omega_neg = isotropic_green_operator(lam, G, -n) * 1e9

    np.testing.assert_allclose(Omega_k, Omega_n, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(Omega_n, Omega_neg, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "direction",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([2.0, -3.0, 5.0]),
    ],
)
def test_elastic_kernel_isotropic_benchmark(dilatational_eigenstrain, direction):
    E = 200e9
    nu = 0.3
    eps0 = 0.01

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C_iso = cubic_stiffness(lam + 2.0 * mu, lam, mu)

    expected_B = (2.0 * E / (1.0 - nu)) * (eps0**2)  # 57.14285714285714e6 J/m^3

    B_val = elastic_kernel(C_iso, dilatational_eigenstrain, direction)
    assert np.isclose(B_val, expected_B, rtol=1e-8, atol=0.0)


# 2. Anisotropic cubic benchmark along <100>, <110>, and <111>
@pytest.mark.parametrize(
    "direction, expected_B",
    [
        (np.array([1.0, 0.0, 0.0]), 44.0e6),
        (np.array([1.0, 1.0, 0.0]), (385.0 / 6.0) * 1e6),  # 64.16666666666667 MJ/m^3
        (np.array([1.0, 1.0, 1.0]), (1320.0 / 19.0) * 1e6),  # 69.47368421052632 MJ/m^3
    ],
)
def test_elastic_kernel_cubic_benchmarks(
    cubic_C, dilatational_eigenstrain, direction, expected_B
):
    B_val = elastic_kernel(cubic_C, dilatational_eigenstrain, direction)
    assert np.isclose(B_val, expected_B, rtol=1e-8, atol=0.0)


# 3. Wavevector scale invariance: B(alpha * n) == B(n) for alpha > 0
def test_elastic_kernel_wavevector_scale_invariance(cubic_C, dilatational_eigenstrain):
    n = np.array([1.0, 2.0, -3.0])
    B_base = elastic_kernel(cubic_C, dilatational_eigenstrain, n)

    for scale in [0.05, 1.0, 42.5]:
        B_scaled = elastic_kernel(cubic_C, dilatational_eigenstrain, scale * n)
        assert np.isclose(B_scaled, B_base, rtol=1e-12, atol=0.0)


# 4. Inversion symmetry: B(-n) == B(n)
def test_elastic_kernel_inversion_symmetry(cubic_C, dilatational_eigenstrain):
    n = np.array([3.0, -1.0, 2.0])
    B_pos = elastic_kernel(cubic_C, dilatational_eigenstrain, n)
    B_neg = elastic_kernel(cubic_C, dilatational_eigenstrain, -n)
    assert np.isclose(B_neg, B_pos, rtol=1e-12, atol=0.0)


# 5. Quadratic scaling with eigenstrain amplitude: B(alpha * eps) == alpha^2 * B(eps)
def test_elastic_kernel_quadratic_eigenstrain_scaling(
    cubic_C, dilatational_eigenstrain
):
    n = np.array([1.0, 1.0, 0.0])
    alpha = 2.5

    B_base = elastic_kernel(cubic_C, dilatational_eigenstrain, n)
    B_scaled = elastic_kernel(cubic_C, alpha * dilatational_eigenstrain, n)
    assert np.isclose(B_scaled, (alpha**2) * B_base, rtol=1e-12, atol=0.0)


# 6. Zero eigenstrain and non-negativity (0 <= B(n) <= B0)
def test_elastic_kernel_bounds_and_zero_eigenstrain(cubic_C):
    n = np.array([1.0, 2.0, 3.0])

    # Zero eigenstrain -> zero elastic energy
    B_zero = elastic_kernel(cubic_C, np.zeros((3, 3)), n)
    assert np.isclose(B_zero, 0.0, rtol=0.0, atol=1e-14)

    # Non-zero deviatoric eigenstrain -> strictly positive, bounded above by B0
    eps_dev = np.array(
        [
            [0.01, 0.005, 0.0],
            [0.005, -0.01, 0.0],
            [0.0, 0.0, 0.0],
        ]
    )
    sigma_T = np.einsum("ijkl,kl->ij", cubic_C, eps_dev)
    B0 = np.einsum("ij,ij->", sigma_T, eps_dev)
    B_val = elastic_kernel(cubic_C, eps_dev, n)

    assert 0.0 <= B_val <= B0 * (1.0 + 1e-12)


# 7. Input validation (zero wavevector, asymmetric eigenstrain, non-finite inputs)
def test_elastic_kernel_invalid_inputs(cubic_C, dilatational_eigenstrain):
    n = np.array([1.0, 0.0, 0.0])

    # Zero wavevector
    with pytest.raises(ValueError):
        elastic_kernel(cubic_C, dilatational_eigenstrain, np.zeros(3))

    # Asymmetric eigenstrain
    asym_eps = np.array(
        [
            [0.01, 0.02, 0.0],
            [0.0, 0.01, 0.0],
            [0.0, 0.0, 0.01],
        ]
    )
    with pytest.raises(ValueError):
        elastic_kernel(cubic_C, asym_eps, n)

    # Non-finite input
    nan_eps = dilatational_eigenstrain.copy()
    nan_eps[0, 0] = np.nan
    with pytest.raises(ValueError):
        elastic_kernel(cubic_C, nan_eps, n)
