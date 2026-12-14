import numpy as np
import pytest
from python.microelasticity import (
    acoustic_tensor,
    cubic_stiffness,
    isotropic_green_operator,
)


@pytest.fixture
def cubic_C():
    """Illustrative anisotropic cubic stiffness tensor in Pa."""
    return cubic_stiffness(250e9, 150e9, 100e9)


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
