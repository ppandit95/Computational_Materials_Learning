import numpy as np
import pytest

# Update the module path below to match where your functions are defined
from python.heterogeneous_elasticity import (
    heterogeneous_stress,
    interpolate_stiffness,
    polarization_stress,
    reference_strain_mode,
    macroscopic_strain,
    periodic_strain_from_polarization,
    solve_heterogeneous_elasticity,
)

from python.microelasticity import (
    cubic_stiffness,
)

from python.spectral_elasticity import reconstruct_elastic_fields


def make_cubic_stiffness(C11, C12, C44):
    """Construct a (3, 3, 3, 3) cubic elastic stiffness tensor."""
    C = np.zeros((3, 3, 3, 3), dtype=np.float64)
    for i in range(3):
        C[i, i, i, i] = C11
        for j in range(3):
            if i != j:
                C[i, i, j, j] = C12
                C[i, j, i, j] = C44
                C[i, j, j, i] = C44
    return C


def make_symmetric_tensor_field(rng, shape):
    """Generate a spatially varying symmetric (Nx, Ny, 3, 3) tensor field."""
    A = rng.normal(size=(*shape, 3, 3))
    return 0.5 * (A + np.swapaxes(A, -1, -2))


@pytest.fixture
def grid_shape():
    """Non-square 2D domain to catch accidental Nx == Ny assumptions."""
    return (5, 7)


@pytest.fixture
def elastic_tensors():
    """Distinct matrix, precipitate, and reference stiffness tensors (Pa)."""
    C_matrix = make_cubic_stiffness(200e9, 100e9, 75e9)
    C_precipitate = make_cubic_stiffness(300e9, 140e9, 110e9)
    C_ref = 0.5 * (C_matrix + C_precipitate)
    return C_matrix, C_precipitate, C_ref


def test_interpolation_endpoints(grid_shape, elastic_tensors):
    """Verify theta=0 recovers C_matrix and theta=1 recovers C_precipitate."""
    C_matrix, C_precipitate, _ = elastic_tensors
    expected_shape = (*grid_shape, 3, 3, 3, 3)

    theta_zero = np.zeros(grid_shape, dtype=np.float64)
    C_at_zero = interpolate_stiffness(theta_zero, C_matrix, C_precipitate)
    assert C_at_zero.shape == expected_shape
    np.testing.assert_allclose(
        C_at_zero,
        np.broadcast_to(C_matrix, expected_shape),
        rtol=1e-9,
        atol=0.0,
    )

    theta_one = np.ones(grid_shape, dtype=np.float64)
    C_at_one = interpolate_stiffness(theta_one, C_matrix, C_precipitate)
    assert C_at_one.shape == expected_shape
    np.testing.assert_allclose(
        C_at_one,
        np.broadcast_to(C_precipitate, expected_shape),
        rtol=1e-9,
        atol=0.0,
    )


def test_zero_stiffness_contrast(grid_shape, elastic_tensors):
    """Verify identical phase stiffness yields a spatially uniform stiffness field."""
    C_matrix, _, _ = elastic_tensors
    rng = np.random.default_rng(42)
    theta = rng.uniform(0.0, 1.0, size=grid_shape)

    C_field = interpolate_stiffness(theta, C_matrix, C_matrix)
    expected_shape = (*grid_shape, 3, 3, 3, 3)

    assert C_field.shape == expected_shape
    np.testing.assert_allclose(
        C_field,
        np.broadcast_to(C_matrix, expected_shape),
        rtol=1e-9,
        atol=0.0,
    )


def test_polarization_identity(grid_shape, elastic_tensors):
    """Verify mechanical stress decomposition sigma = C_ref : eps + tau."""
    C_matrix, C_precipitate, C_ref = elastic_tensors
    rng = np.random.default_rng(123)

    theta = rng.uniform(0.0, 1.0, size=grid_shape)
    C_field = interpolate_stiffness(theta, C_matrix, C_precipitate)

    strain = 1e-3 * make_symmetric_tensor_field(rng, grid_shape)
    eigenstrain = 1e-3 * make_symmetric_tensor_field(rng, grid_shape)

    sigma = heterogeneous_stress(C_field, strain, eigenstrain)
    tau = polarization_stress(C_field, C_ref, strain, eigenstrain)

    assert sigma.shape == (*grid_shape, 3, 3)
    assert tau.shape == (*grid_shape, 3, 3)

    sigma_reference = np.einsum("ijkl,xykl->xyij", C_ref, strain)
    np.testing.assert_allclose(
        sigma,
        sigma_reference + tau,
        rtol=1e-9,
        atol=1e-4,
    )


def test_stress_free_eigenstrain(grid_shape, elastic_tensors):
    """Verify physical stress vanishes identically when total strain equals eigenstrain."""
    C_matrix, C_precipitate, _ = elastic_tensors
    rng = np.random.default_rng(999)

    theta = rng.uniform(0.0, 1.0, size=grid_shape)
    C_field = interpolate_stiffness(theta, C_matrix, C_precipitate)

    eigenstrain = 1e-3 * make_symmetric_tensor_field(rng, grid_shape)
    strain = eigenstrain.copy()

    sigma = heterogeneous_stress(C_field, strain, eigenstrain)

    assert sigma.shape == (*grid_shape, 3, 3)
    np.testing.assert_allclose(
        sigma,
        np.zeros((*grid_shape, 3, 3), dtype=np.float64),
        rtol=1e-9,
        atol=1e-6,
    )


@pytest.fixture
def isotropic_reference_C():
    """
    Isotropic reference stiffness Tensor (Pa)
    """
    E = 200e9
    nu = 0.3
    C11 = E * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C12 = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    C44 = E / (2.0 * (1.0 + nu))
    return make_cubic_stiffness(C11, C12, C44)


def test_reference_strain_longitudinal(isotropic_reference_C):
    """
    Verify analytical longitudinal Fourier strain for k = (1,0,0)
    """
    tau_hat = np.zeros((3, 3), dtype=np.complex128)
    tau_hat[0, 0] = 100e6
    k = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    strain_hat = reference_strain_mode(isotropic_reference_C, tau_hat, k)

    expected = np.zeros((3, 3), dtype=np.complex128)
    expected[0, 0] = -100e6 / isotropic_reference_C[0, 0, 0, 0]

    assert strain_hat.shape == (3, 3)
    np.testing.assert_allclose(strain_hat, expected, rtol=1e-9, atol=1e-16)


def test_reference_strain_symmetry(isotropic_reference_C):
    """
    Verify strain_hat is symmetric for a non axis aligned k and complex tau_hat
    """
    tau_base = (
        np.array(
            [
                [120.0 + 30.0j, -45.0 + 15.0j, 20.0 - 10.0j],
                [-45.0 + 15.0j, 80.0 - 25.0j, 35.0 + 40.0j],
                [20.0 - 10.0j, 35.0 + 40.0j, -60.0 + 50.0j],
            ],
            dtype=np.complex128,
        )
        * 1e6
    )
    tau_hat = 0.5 * (tau_base + tau_base.T)
    k = np.array([2.0, -3.5, 1.5], dtype=np.float64)
    strain_hat = reference_strain_mode(isotropic_reference_C, tau_hat, k)
    np.testing.assert_allclose(strain_hat, strain_hat.T, rtol=1e-14, atol=1e-18)


def test_reference_strain_wavevector_scaling(isotropic_reference_C):
    """Verify scaling wavevector magnitude does not change Fourier strain."""
    tau_base = (
        np.array(
            [
                [90.0 - 20.0j, 15.0 + 10.0j, -30.0 + 5.0j],
                [15.0 + 10.0j, -50.0 + 40.0j, 25.0 - 15.0j],
                [-30.0 + 5.0j, 25.0 - 15.0j, 110.0 + 10.0j],
            ],
            dtype=np.complex128,
        )
        * 1e6
    )
    tau_hat = 0.5 * (tau_base + tau_base.T)
    k = np.array([1.5, 2.5, -3.0], dtype=np.float64)

    strain_k = reference_strain_mode(isotropic_reference_C, tau_hat, k)
    strain_scaled_pos = reference_strain_mode(isotropic_reference_C, tau_hat, 7.25 * k)
    strain_scaled_neg = reference_strain_mode(isotropic_reference_C, tau_hat, -0.4 * k)

    np.testing.assert_allclose(strain_scaled_pos, strain_k, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(strain_scaled_neg, strain_k, rtol=1e-13, atol=1e-18)


def test_reference_strain_equilibrium(isotropic_reference_C):
    """Verify reconstructed stress satisfies Fourier equilibrium sigma_hat @ n = 0."""
    tau_base = (
        np.array(
            [
                [150.0 + 25.0j, -30.0 + 60.0j, 40.0 - 20.0j],
                [-30.0 + 60.0j, 75.0 - 45.0j, -15.0 + 30.0j],
                [40.0 - 20.0j, -15.0 + 30.0j, -95.0 + 15.0j],
            ],
            dtype=np.complex128,
        )
        * 1e6
    )
    tau_hat = 0.5 * (tau_base + tau_base.T)
    k = np.array([-1.2, 3.4, 2.1], dtype=np.float64)
    n = k / np.linalg.norm(k)

    strain_hat = reference_strain_mode(isotropic_reference_C, tau_hat, k)

    sigma_hat = np.einsum("ijkl,kl->ij", isotropic_reference_C, strain_hat) + tau_hat
    residual = sigma_hat @ n

    np.testing.assert_allclose(residual, np.zeros(3), rtol=0, atol=1e-4)


def test_reference_strain_zero_wavevector(isotropic_reference_C):
    """Verify zero wavevector raises ValueError."""
    tau_hat = np.eye(3, dtype=np.complex128) * 100e6
    k_zero = np.zeros(3, dtype=np.float64)

    with pytest.raises(ValueError):
        reference_strain_mode(isotropic_reference_C, tau_hat, k_zero)


def test_macroscopic_strain():
    C = cubic_stiffness(250e9, 150e9, 100e9)

    tau_mean = -550e6 * np.eye(3)

    strain = macroscopic_strain(C, tau_mean)

    np.testing.assert_allclose(strain, 0.001 * np.eye(3), rtol=1e-9, atol=1e-14)


def test_heterogeneous_homogeneous_limit():

    Nx, Ny = 17, 19
    Lx = Ly = 1e-6

    C = cubic_stiffness(250e9, 150e9, 100e9)

    x = np.arange(Nx) / Nx
    y = np.arange(Ny) / Ny

    X, Y = np.meshgrid(x, y, indexing="ij")

    theta = 0.5 + 0.1 * np.cos(2 * np.pi * X)

    epsT = 0.01 * np.eye(3)

    eigenstrain = theta[..., None, None] * epsT

    C_field = interpolate_stiffness(theta, C, C)

    strain, stress, history = solve_heterogeneous_elasticity(
        C_field, C, eigenstrain, Lx, Ly
    )

    _, strain_ref, stress_ref = reconstruct_elastic_fields(theta, C, epsT, Lx, Ly)

    np.testing.assert_allclose(strain, strain_ref, rtol=1e-10, atol=1e-14)

    np.testing.assert_allclose(stress, stress_ref, rtol=1e-10, atol=1e-4)

    assert len(history) <= 2


@pytest.fixture
def benchmark_problem():
    """
    Smmoth periodic 17*19 precipitate benchmark problem
    """
    Nx, Ny = 17, 19
    Lx, Ly = 1e-6, 1e-6

    x = np.linspace(0.0, 1.0, Nx, endpoint=False)
    y = np.linspace(0.0, 1.0, Ny, endpoint=False)
    X, Y = np.meshgrid(x, y, indexing="ij")

    theta = 0.5 + 0.4 * np.cos(2.0 * np.pi * X) * np.cos(2.0 * np.pi * Y)

    C_matrix = make_cubic_stiffness(250e9, 150e9, 100e9)
    C_precipitate = 1.5 * C_matrix
    C_ref = 0.5 * (C_matrix + C_precipitate)

    C_field = interpolate_stiffness(theta, C_matrix, C_precipitate)
    eigenstrain = theta[..., None, None] * 0.01 * np.eye(3, dtype=np.float64)

    return {
        "C_field": C_field,
        "C_ref": C_ref,
        "eigenstrain": eigenstrain,
        "Lx": Lx,
        "Ly": Ly,
    }


@pytest.mark.parametrize("bad_omega", [0.0, -0.5, 1.2, np.nan, np.inf, -np.inf])
def testinvalid_relaxation(benchmark_problem, bad_omega):
    """
    Reject zero,negative,greater-than-one,NaN and infinite relaxation values
    """
    with pytest.raises(ValueError, match="omega"):
        solve_heterogeneous_elasticity(
            benchmark_problem["C_field"],
            benchmark_problem["C_ref"],
            benchmark_problem["eigenstrain"],
            benchmark_problem["Lx"],
            benchmark_problem["Ly"],
            omega=bad_omega,
        )


def test_relaxed_heterogeneous_convergence(benchmark_problem):
    """
    Verify all three convergence residuals satisfy tolerance for omega = 0.5
    """
    tol = 1e-8
    strain, stress, history = solve_heterogeneous_elasticity(
        benchmark_problem["C_field"],
        benchmark_problem["C_ref"],
        benchmark_problem["eigenstrain"],
        benchmark_problem["Lx"],
        benchmark_problem["Ly"],
        max_iter=200,
        tol=tol,
        omega=0.5,
    )

    assert strain.shape == (17, 19, 3, 3)
    assert stress.shape == (17, 19, 3, 3)
    assert len(history) > 0

    final = history[-1]
    assert final["fixed_point_error"] < tol
    assert final["equilibrium_error"] < tol
    assert final["macro_error"] < tol


def test_relaxation_solution_independence(benchmark_problem):
    """
    Verify converged strain and stress agree for omega = 0.5 and omega = 1.0
    """
    tol = 1e-8
    strain_relaxed, stress_relaxed, _ = solve_heterogeneous_elasticity(
        benchmark_problem["C_field"],
        benchmark_problem["C_ref"],
        benchmark_problem["eigenstrain"],
        benchmark_problem["Lx"],
        benchmark_problem["Ly"],
        max_iter=200,
        tol=tol,
        omega=0.5,
    )
    strain_unrelaxed, stress_unrelaxed, _ = solve_heterogeneous_elasticity(
        benchmark_problem["C_field"],
        benchmark_problem["C_ref"],
        benchmark_problem["eigenstrain"],
        benchmark_problem["Lx"],
        benchmark_problem["Ly"],
        max_iter=200,
        tol=tol,
        omega=1.0,
    )
    np.testing.assert_allclose(
        strain_relaxed,
        strain_unrelaxed,
        rtol=1e-6,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        stress_relaxed,
        stress_unrelaxed,
        rtol=1e-6,
        atol=500.0,
    )


def test_nonconvergence_raises(benchmark_problem):
    """Verify insufficient iteration budget raises RuntimeError."""
    with pytest.raises(RuntimeError, match="did not converge"):
        solve_heterogeneous_elasticity(
            benchmark_problem["C_field"],
            benchmark_problem["C_ref"],
            benchmark_problem["eigenstrain"],
            benchmark_problem["Lx"],
            benchmark_problem["Ly"],
            max_iter=1,
            tol=1e-9,
            omega=0.5,
        )
