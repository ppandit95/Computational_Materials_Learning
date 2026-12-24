import numpy as np
import pytest

from python.heterogeneous_elasticity import (
    interpolate_stiffness,
    solve_heterogeneous_elasticity,
)
from python.microelasticity import cubic_stiffness

# Update this import path to match the module where layered_cubic_solution is defined
from python.elasticity_benchmarks import layered_cubic_solution


@pytest.fixture
def layered_benchmark():
    """Construct the 25x9 periodic layered microstructure (f = 0.4) and numerical solution."""
    Nx, Ny = 25, 9
    Lx, Ly = 1e-6, 1e-6

    theta = np.zeros((Nx, Ny), dtype=np.float64)
    theta[7:17, :] = 1.0
    f = float(theta.mean())
    delta = 0.01

    C11_m, C12_m, C44_m = 250e9, 150e9, 100e9
    C11_p, C12_p, C44_p = 375e9, 225e9, 150e9

    C_matrix = cubic_stiffness(C11_m, C12_m, C44_m)
    C_precipitate = 1.5 * C_matrix
    C_ref = 0.5 * (C_matrix + C_precipitate)

    C_field = interpolate_stiffness(theta, C_matrix, C_precipitate)
    eigenstrain = theta[..., None, None] * delta * np.eye(3, dtype=np.float64)

    strain, stress, history = solve_heterogeneous_elasticity(
        C_field,
        C_ref,
        eigenstrain,
        Lx,
        Ly,
        omega=1.0,
        max_iter=200,
        tol=1e-10,
    )

    strain_m, strain_p, stress_m, stress_p = layered_cubic_solution(
        C11_m, C12_m, C11_p, C12_p, f, delta
    )

    matrix_mask = theta == 0.0
    precipitate_mask = theta == 1.0

    strain_exact = np.empty_like(strain)
    stress_exact = np.empty_like(stress)
    strain_exact[matrix_mask] = strain_m
    strain_exact[precipitate_mask] = strain_p
    stress_exact[matrix_mask] = stress_m
    stress_exact[precipitate_mask] = stress_p

    return {
        "C_matrix": C_matrix,
        "C_field": C_field,
        "eigenstrain": eigenstrain,
        "Lx": Lx,
        "Ly": Ly,
        "f": f,
        "delta": delta,
        "strain": strain,
        "stress": stress,
        "history": history,
        "strain_exact": strain_exact,
        "stress_exact": stress_exact,
    }


def test_layered_analytical_solution():
    """Verify layered_cubic_solution reproduces the hand-calculated reference values."""
    strain_m, strain_p, stress_m, stress_p = layered_cubic_solution(
        C11_m=250e9,
        C12_m=150e9,
        C11_p=375e9,
        C12_p=225e9,
        f=0.4,
        delta=0.01,
    )

    expected_strain_m = np.diag([-0.006, 0.005, 0.005])
    expected_strain_p = np.diag([0.016, 0.005, 0.005])
    expected_stress_m = np.diag([0.0, 1100e6, 1100e6])
    expected_stress_p = np.diag([0.0, -1650e6, -1650e6])

    np.testing.assert_allclose(strain_m, expected_strain_m, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(strain_p, expected_strain_p, rtol=1e-12, atol=1e-16)
    np.testing.assert_allclose(stress_m, expected_stress_m, rtol=1e-12, atol=1e-6)
    np.testing.assert_allclose(stress_p, expected_stress_p, rtol=1e-12, atol=1e-6)


def test_layered_strain_accuracy(layered_benchmark):
    """Verify numerical FFT strain field matches the analytical layered strain."""
    np.testing.assert_allclose(
        layered_benchmark["strain"],
        layered_benchmark["strain_exact"],
        rtol=1e-7,
        atol=1e-9,
    )


def test_layered_stress_accuracy(layered_benchmark):
    """Verify numerical FFT physical stress field matches the analytical layered stress."""
    np.testing.assert_allclose(
        layered_benchmark["stress"],
        layered_benchmark["stress_exact"],
        rtol=1e-7,
        atol=100.0,
    )


def test_layered_equilibrium(layered_benchmark):
    """Verify longitudinal stress sigma_11 and macroscopic mean stress vanish."""
    stress = layered_benchmark["stress"]

    # Local longitudinal stress sigma_11 vanishes everywhere
    np.testing.assert_allclose(
        stress[..., 0, 0],
        np.zeros_like(stress[..., 0, 0]),
        rtol=0.0,
        atol=100.0,
    )

    # Macroscopic average stress vanishes across all components
    mean_stress = np.mean(stress, axis=(0, 1))
    np.testing.assert_allclose(
        mean_stress,
        np.zeros((3, 3), dtype=np.float64),
        rtol=0.0,
        atol=100.0,
    )


def test_reference_stiffness_independence(layered_benchmark):
    """Verify changing C_ref does not alter the converged physical strain and stress."""
    C_matrix = layered_benchmark["C_matrix"]
    C_field = layered_benchmark["C_field"]
    eigenstrain = layered_benchmark["eigenstrain"]
    Lx = layered_benchmark["Lx"]
    Ly = layered_benchmark["Ly"]

    C_ref_A = 1.25 * C_matrix
    C_ref_B = 1.50 * C_matrix

    strain_A, stress_A, _ = solve_heterogeneous_elasticity(
        C_field,
        C_ref_A,
        eigenstrain,
        Lx,
        Ly,
        omega=1.0,
        max_iter=200,
        tol=1e-10,
    )

    strain_B, stress_B, _ = solve_heterogeneous_elasticity(
        C_field,
        C_ref_B,
        eigenstrain,
        Lx,
        Ly,
        omega=1.0,
        max_iter=200,
        tol=1e-10,
    )

    np.testing.assert_allclose(strain_A, strain_B, rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(stress_A, stress_B, rtol=1e-7, atol=100.0)
