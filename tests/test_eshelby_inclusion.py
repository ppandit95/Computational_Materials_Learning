import numpy as np
import pytest
from python.eshelby_inclusion import (
    constrained_strain,
    elastic_energy_density,
    internal_stress,
    isotropic_moduli,
    radial_displacement,
    spherical_eshelby_tensor,
)


@pytest.fixture
def benchmark_params() -> dict:
    eps_star_scalar = 0.01
    return {
        "E": 200.0e9,  ##200 GPa
        "nu": 0.3,  # Poisson Ratio
        "eps_star_scalar": eps_star_scalar,
        "eigenstrain": eps_star_scalar * np.eye(3),
        "a": 1.0,
        "expected_K": 166.6667e9,
        "expected_G": 76.9231e9,
        "expected_eps_c": 0.00619047619,
        "expected_sigma": -1.90476190e9,
        "expected_energy": 28.57142857e6,
    }


def test_elastic_moduli(benchmark_params):
    """
    Test elastic Moduli calculation for isotropic material.
    """
    K, G = isotropic_moduli(benchmark_params["E"], benchmark_params["nu"])
    assert np.isclose(K, benchmark_params["expected_K"], rtol=1e-6)
    assert np.isclose(G, benchmark_params["expected_G"], rtol=1e-6)


def test_eshelby_tensor_contraction():
    nu = 0.3
    eps0 = 0.01

    S = spherical_eshelby_tensor(nu)
    eigenstrain_tensor = eps0 * np.eye(3)

    strain_tensor = np.einsum(
        "ijkl,kl->ij",
        S,
        eigenstrain_tensor,
    )

    # Analytical scalar constrained strain for a sphere
    expected_scalar = ((1.0 + nu) / (3.0 * (1.0 - nu))) * eps0
    expected = expected_scalar * np.eye(3)

    np.testing.assert_allclose(
        strain_tensor,
        expected,
        atol=1e-14,
        rtol=1e-12,
    )


def test_constrained_strain(benchmark_params):
    """2. Constrained strain matches analytical value."""
    eps_c = constrained_strain(
        benchmark_params["E"],
        benchmark_params["nu"],
        benchmark_params["eigenstrain"],
    )
    expected_tensor = benchmark_params["expected_eps_c"] * np.eye(3)
    assert eps_c.shape == (3, 3)
    assert np.allclose(eps_c, expected_tensor, rtol=1e-8)


def test_internal_stress(benchmark_params):
    """3. Internal stress matches analytical value."""
    sigma = internal_stress(
        benchmark_params["E"],
        benchmark_params["nu"],
        benchmark_params["eigenstrain"],
    )
    expected_sigma = benchmark_params["expected_sigma"] * np.eye(3)
    assert sigma.shape == (3, 3)
    assert np.allclose(sigma, expected_sigma, rtol=1e-7)


def test_zero_eigenstrain(benchmark_params):
    """4. Zero eigenstrain yields zero stress and zero elastic energy."""
    zero_eps = np.zeros((3, 3))
    sigma = internal_stress(benchmark_params["E"], benchmark_params["nu"], zero_eps)
    energy = elastic_energy_density(
        benchmark_params["E"], benchmark_params["nu"], zero_eps
    )
    assert np.allclose(sigma, np.zeros((3, 3)), atol=1e-12)
    assert np.isclose(energy, 0.0, atol=1e-12)


def test_tensor_contraction(benchmark_params):
    """5. 4th-order tensor contraction matches scalar constrained strain."""
    nu = benchmark_params["nu"]
    eps_star_scalar = benchmark_params["eps_star_scalar"]
    eigenstrain = benchmark_params["eigenstrain"]

    S = spherical_eshelby_tensor(nu)
    eps_c_tensor = np.einsum("ijkl,kl->ij", S, eigenstrain)

    # Scalar dilatational relation for a sphere: A = ((1 + nu) / (3 * (1 - nu))) * eps*
    eps_c_scalar = ((1.0 + nu) / (3.0 * (1.0 - nu))) * eps_star_scalar

    assert S.shape == (3, 3, 3, 3)
    assert np.allclose(eps_c_tensor, eps_c_scalar * np.eye(3), rtol=1e-12)


def test_displacement_continuity(benchmark_params):
    """6. Radial displacement is continuous across the interface r = a."""
    a = benchmark_params["a"]
    eps_c = constrained_strain(
        benchmark_params["E"],
        benchmark_params["nu"],
        benchmark_params["eigenstrain"],
    )
    A = eps_c[0, 0]  # Constrained dilatational strain
    delta = 1e-12

    r_points = np.array([a - delta, a, a + delta])
    u_r = radial_displacement(r_points, a, A)

    assert np.isclose(u_r[0], u_r[1], rtol=1e-10)
    assert np.isclose(u_r[2], u_r[1], rtol=1e-10)


def test_elastic_energy(benchmark_params):
    """7. Total elastic energy per inclusion volume is positive and matches benchmark."""
    energy = elastic_energy_density(
        benchmark_params["E"],
        benchmark_params["nu"],
        benchmark_params["eigenstrain"],
    )
    assert energy > 0.0
    assert np.isclose(energy, benchmark_params["expected_energy"], rtol=1e-7)
