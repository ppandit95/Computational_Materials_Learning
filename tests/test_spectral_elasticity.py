import numpy as np
from python.spectral_elasticity import (
    build_kernel_grid,
    elastic_energy,
    elastic_driving_force,
)
from python.microelasticity import cubic_stiffness
import pytest


@pytest.fixture
def isotropic_setup():
    """
    Isotropic elasticity Setup using Cubic Stiffness(C11,C12,C44)
    """
    Nx, Ny = 32, 32
    Lx, Ly = 1.0, 1.0
    E = 200e9
    nu = 0.3
    eps0 = 0.01

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    C = cubic_stiffness(lam + 2.0 * mu, lam, mu)
    eigenstrain = eps0 * np.eye(3)
    B = build_kernel_grid(C, eigenstrain, Nx, Ny, Lx, Ly)
    B_iso = (2.0 * E * eps0**2) / (1.0 - nu)

    return {
        "Nx": Nx,
        "Ny": Ny,
        "Lx": Lx,
        "Ly": Ly,
        "B": B,
        "B_iso": B_iso,
    }


def test_uniform_microstructure(isotropic_setup):
    """
    Test 1 : Uniform field yields zero elastic energy and zero driving force
    """
    theta = np.full((32, 32), 0.5)
    B = isotropic_setup["B"]

    assert B[0, 0] == 0.0
    np.testing.assert_allclose(elastic_energy(theta, B), 0.0, atol=1e-12)
    np.testing.assert_allclose(
        elastic_driving_force(theta, B), np.zeros_like(theta), atol=1e-12
    )


def test_isotropic_parseval_benchmark(isotropic_setup):
    """
    Test 2 : F_el / V = 0.5 * B_iso * Var(theta)
    """
    rng = np.random.default_rng(123)
    theta = rng.uniform(0.1, 0.9, size=(32, 32))
    B = isotropic_setup["B"]
    B_iso = isotropic_setup["B_iso"]

    f_el = elastic_energy(theta, B)
    expected_f_el = 0.5 * B_iso * np.var(theta)

    np.testing.assert_allclose(f_el, expected_f_el, rtol=1e-10, atol=1e-8)


def test_single_fourier_mode(isotropic_setup):
    """
    test 3 : single Cosine wave analytical benchmark
    """
    Nx, Ny = isotropic_setup["Nx"], isotropic_setup["Ny"]
    Lx, Ly = isotropic_setup["Lx"], isotropic_setup["Ly"]
    B = isotropic_setup["B"]
    B_iso = isotropic_setup["B_iso"]

    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)
    X, _ = np.meshgrid(x, y, indexing="ij")

    theta = 0.5 + 0.1 * np.cos(2.0 * np.pi * X / Lx)

    f_el = elastic_energy(theta, B)
    mu_el = elastic_driving_force(theta, B)

    np.testing.assert_allclose(B[1, 0], 57.14285714285714e6, rtol=1e-8)
    np.testing.assert_allclose(f_el, 142_857.1428571428, rtol=1e-8)
    np.testing.assert_allclose(
        mu_el, B_iso * (theta - np.mean(theta)), rtol=1e-8, atol=1e-6
    )
    np.testing.assert_allclose(np.max(np.abs(mu_el)), 5.714285714285714e6, rtol=1e-8)
    np.testing.assert_allclose(np.mean(mu_el), 0.0, atol=1e-7)


def test_finite_difference_verification(isotropic_setup):
    """
    Test 4 : Variational Consistency betweeen elastic energy and elastic_driving_force
    """
    rng = np.random.default_rng(42)
    theta = rng.uniform(0.2, 0.8, size=(32, 32))
    p = rng.normal(size=theta.shape)
    B = isotropic_setup["B"]
    h = 1e-5

    numerical_derivative = (
        elastic_energy(theta + h * p, B) - elastic_energy(theta - h * p, B)
    ) / (2.0 * h)
    analytical_derivative = np.mean(elastic_driving_force(theta, B) * p)
    np.testing.assert_allclose(
        numerical_derivative, analytical_derivative, rtol=1e-7, atol=1e-3
    )
