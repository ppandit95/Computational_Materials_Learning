import numpy as np
import pytest

# Update the module path below to match where your functions are defined
from python.heterogeneous_elasticity import (
    heterogeneous_stress,
    interpolate_stiffness,
    polarization_stress,
)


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
        rtol=1e-12,
        atol=0.0,
    )

    theta_one = np.ones(grid_shape, dtype=np.float64)
    C_at_one = interpolate_stiffness(theta_one, C_matrix, C_precipitate)
    assert C_at_one.shape == expected_shape
    np.testing.assert_allclose(
        C_at_one,
        np.broadcast_to(C_precipitate, expected_shape),
        rtol=1e-12,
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
        rtol=1e-12,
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
        rtol=1e-12,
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
        rtol=1e-12,
        atol=1e-6,
    )
