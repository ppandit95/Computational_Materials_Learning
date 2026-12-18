import numpy as np
from python.spectral_elasticity import (
    build_kernel_grid,
    elastic_energy,
    elastic_driving_force,
    reconstruct_elastic_fields,
    mechanical_equilibrium_residual,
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


@pytest.fixture(scope="module")
def isotropic_benchmark():
    E = 200e9
    nu = 0.3
    eps0 = 0.01

    G = E / (2.0 * (1.0 + nu))

    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    C = cubic_stiffness(lam + 2.0 * G, lam, G)

    eigenstrain = eps0 * np.eye(3)

    Nx, Ny = 33, 33
    Lx, Ly = 1e-6, 1e-6

    x = np.arange(Nx) * Lx / Nx
    y = np.arange(Ny) * Ly / Ny
    X, Y = np.meshgrid(x, y, indexing="ij")

    theta_mean = 0.5
    amplitude = 0.1

    theta = theta_mean + amplitude * np.cos(2.0 * np.pi * X / Lx)
    return {
        "E": E,
        "nu": nu,
        "eps0": eps0,
        "C": C,
        "eigenstrain": eigenstrain,
        "Nx": Nx,
        "Ny": Ny,
        "Lx": Lx,
        "Ly": Ly,
        "X": X,
        "Y": Y,
        "theta": theta,
        "theta_mean": theta_mean,
        "amplitude": amplitude,
    }


def test_reconstruction_uniform_eigenstrain(isotropic_benchmark):
    b = isotropic_benchmark
    theta = np.full((b["Nx"], b["Ny"]), b["theta_mean"])
    displacement, strain, stress = reconstruct_elastic_fields(
        theta, b["C"], b["eigenstrain"], b["Lx"], b["Ly"]
    )
    expected_strain = np.broadcast_to(b["theta_mean"] * b["eigenstrain"], strain.shape)

    np.testing.assert_allclose(displacement, 0.0, rtol=0.0, atol=1e-18)
    np.testing.assert_allclose(strain, expected_strain, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(stress, 0.0, rtol=0.0, atol=1e-4)


def test_reconstruction_sinusoidal_benchmark(isotropic_benchmark):

    b = isotropic_benchmark

    displacement, strain, stress = reconstruct_elastic_fields(
        b["theta"], b["C"], b["eigenstrain"], b["Lx"], b["Ly"]
    )

    E = b["E"]
    nu = b["nu"]
    eps0 = b["eps0"]
    amplitude = b["amplitude"]

    k = 2.0 * np.pi / b["Lx"]

    cosine = np.cos(k * b["X"])
    sine = np.sin(k * b["X"])

    A_strain = (1.0 + nu) / (1.0 - nu) * eps0 * amplitude

    A_stress = -E / (1.0 - nu) * eps0 * amplitude

    A_displacement = A_strain / k

    mean_strain = eps0 * b["theta_mean"]

    # Analytical displacement

    displacement_exact = np.zeros_like(displacement)

    displacement_exact[..., 0] = A_displacement * sine

    # Analytical total strain

    strain_exact = np.zeros_like(strain)

    strain_exact[..., 0, 0] = mean_strain + A_strain * cosine

    strain_exact[..., 1, 1] = mean_strain
    strain_exact[..., 2, 2] = mean_strain

    # Analytical stress

    stress_exact = np.zeros_like(stress)

    stress_exact[..., 1, 1] = A_stress * cosine
    stress_exact[..., 2, 2] = A_stress * cosine

    # Verify displacement

    np.testing.assert_allclose(displacement, displacement_exact, rtol=1e-10, atol=1e-18)

    # Verify strain

    np.testing.assert_allclose(strain, strain_exact, rtol=1e-10, atol=1e-14)

    # Verify stress

    np.testing.assert_allclose(stress, stress_exact, rtol=1e-10, atol=1e-4)


def test_reconstruction_mechanical_equilibrium(isotropic_benchmark):

    b = isotropic_benchmark

    displacement, strain, stress = reconstruct_elastic_fields(
        b["theta"], b["C"], b["eigenstrain"], b["Lx"], b["Ly"]
    )

    residual = mechanical_equilibrium_residual(stress, b["Lx"], b["Ly"])

    print(f"\nEquilibrium residual: {residual:.6e}")

    assert np.isfinite(residual)

    assert residual < 1e-10, f"Mechanical equilibrium violated: R = {residual:.6e}"


def test_mechanical_equilibrium_invalid_stress(isotropic_benchmark):

    b = isotropic_benchmark

    stress = np.zeros((b["Nx"], b["Ny"], 3, 3))

    stress[..., 0, 0] = 100e6 * np.cos(2.0 * np.pi * b["X"] / b["Lx"])

    residual = mechanical_equilibrium_residual(stress, b["Lx"], b["Ly"])

    assert residual == pytest.approx(1.0, rel=1e-12, abs=1e-12)


def test_reconstruction_energy_consistency(isotropic_benchmark):

    b = isotropic_benchmark

    displacement, strain, stress = reconstruct_elastic_fields(
        b["theta"], b["C"], b["eigenstrain"], b["Lx"], b["Ly"]
    )

    # Local transformation strain

    local_eigenstrain = b["theta"][..., None, None] * b["eigenstrain"]

    # Elastic strain

    elastic_strain = strain - local_eigenstrain

    # Method 1: Real-space energy

    energy_real = 0.5 * np.mean(np.einsum("xyij,xyij->xy", stress, elastic_strain))

    # Method 2: Fourier-space energy

    B = build_kernel_grid(b["C"], b["eigenstrain"], b["Nx"], b["Ny"], b["Lx"], b["Ly"])

    energy_fourier = elastic_energy(b["theta"], B)

    # Method 3: Analytical energy

    energy_exact = (
        b["E"] * b["amplitude"] ** 2 * b["eps0"] ** 2 / (2.0 * (1.0 - b["nu"]))
    )

    print(f"\nReal-space energy: {energy_real:.10f}")
    print(f"Fourier energy:    {energy_fourier:.10f}")
    print(f"Analytical energy: {energy_exact:.10f}")

    assert energy_real > 0.0
    assert energy_fourier > 0.0

    np.testing.assert_allclose(energy_real, energy_fourier, rtol=1e-10, atol=0.0)

    np.testing.assert_allclose(energy_real, energy_exact, rtol=1e-10, atol=0.0)

    np.testing.assert_allclose(energy_fourier, energy_exact, rtol=1e-10, atol=0.0)
