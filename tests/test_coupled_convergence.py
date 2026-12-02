import numpy as np
import pytest

from python.coupled_convergence import (
    observed_order,
    rms_error,
    stable_timestep,
    simulate,
)

GRID_SIZES = (16, 32, 64, 128)
FINAL_TIME = 0.001


@pytest.fixture(scope="module")
def convergence_results():
    """Compute solutions on nested periodic grids."""

    dt_limit = stable_timestep(128)

    return {N: simulate(N, FINAL_TIME, dt_limit) for N in GRID_SIZES}


def test_identical_fields():
    """Verify zero RMS error for identical fields."""

    coarse = np.array([1.0, 2.0, 3.0])
    fine = np.array([1.0, 2.0, 3.0])

    error = rms_error(coarse, fine)

    assert error == pytest.approx(0.0, abs=1e-12)


def test_analytical_convergence_order():
    """Verify convergence order for a known second-order error."""

    error_coarse = 0.04
    error_fine = 0.01

    order = observed_order(
        error_coarse,
        error_fine,
    )

    assert order == pytest.approx(2.0, abs=1e-12)


def test_composition_conservation(convergence_results):
    """Verify composition conservation across all grids."""

    for N, result in convergence_results.items():

        x, C, eta, mass_error, energy_change = result

        assert np.isfinite(C).all()

        assert mass_error < 1e-12, f"Composition conservation failed for N={N}"


def test_energy_decrease(convergence_results):
    """Verify net free-energy reduction across all grids."""

    for N, result in convergence_results.items():

        x, C, eta, mass_error, energy_change = result

        assert np.isfinite(energy_change)

        assert energy_change < 0.0, f"Energy did not decrease for N={N}"


def test_mesh_refinement_convergence(convergence_results):
    """Verify decreasing errors under spatial refinement."""

    N_reference = 128

    x_ref, C_ref, eta_ref, _, _ = convergence_results[N_reference]

    errors_c = []
    errors_eta = []

    for N in (16, 32, 64):

        x, C, eta, _, _ = convergence_results[N]

        stride = N_reference // N

        # Restrict reference solution to coarse grid
        x_restricted = x_ref[::stride]
        C_restricted = C_ref[::stride]
        eta_restricted = eta_ref[::stride]

        # Verify corresponding spatial coordinates
        np.testing.assert_allclose(
            x,
            x_restricted,
            atol=1e-14,
            rtol=0.0,
        )

        assert np.isfinite(C).all()
        assert np.isfinite(eta).all()

        error_c = rms_error(C, C_restricted)

        error_eta = rms_error(
            eta,
            eta_restricted,
        )

        assert np.isfinite(error_c)
        assert np.isfinite(error_eta)

        errors_c.append(error_c)
        errors_eta.append(error_eta)

        print(
            f"\nN = {N:3d} | "
            f"Composition RMS = {error_c:.8e} | "
            f"Order parameter RMS = {error_eta:.8e}"
        )

    # Verify decreasing errors
    assert errors_c[0] > errors_c[1] > errors_c[2]

    assert errors_eta[0] > errors_eta[1] > errors_eta[2]

    # Estimate observed convergence orders
    for i in range(len(errors_c) - 1):

        p_c = observed_order(
            errors_c[i],
            errors_c[i + 1],
        )

        p_eta = observed_order(
            errors_eta[i],
            errors_eta[i + 1],
        )

        N = GRID_SIZES[i]

        print(
            f"\nRefinement {N} -> {2 * N} | "
            f"p_c = {p_c:.6f} | "
            f"p_eta = {p_eta:.6f}"
        )
