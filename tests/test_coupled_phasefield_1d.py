import numpy as np
import pytest

from python.coupled_phasefield_1d import (
    laplacian_periodic,
    coupled_step,
    total_energy,
)


@pytest.fixture
def parameters():
    return {
        "dx": 1.0 / 64,
        "dt": 1e-5,
        "M": 1.0,
        "L_eta": 1.0,
        "kappa_c": 1e-4,
        "kappa_eta": 1e-4,
        "A": 1.0,
        "c_alpha": 0.2,
        "c_beta": 0.8,
        "W": 0.1,
    }


def test_periodic_laplacian():
    dx = 0.05
    c = 0.5 * np.ones(256)

    laplacian = laplacian_periodic(c, dx)

    np.testing.assert_allclose(laplacian, 0.0, atol=1e-12, rtol=0.0)


def test_coupled_equilibrium(parameters):
    c = 0.2 * np.ones(64)
    eta = np.zeros(64)

    c_new, eta_new = coupled_step(c, eta, **parameters)

    np.testing.assert_allclose(c_new, c, atol=1e-12, rtol=0.0)

    np.testing.assert_allclose(eta_new, eta, atol=1e-12, rtol=0.0)


def test_composition_conservation(parameters):
    N = 64
    dx = parameters["dx"]
    x = np.arange(N) * dx

    c = np.full(N, 0.5)
    eta = 0.5 + 0.1 * np.cos(2.0 * np.pi * x)

    initial_mass = dx * np.sum(c)

    for _ in range(100):
        c, eta = coupled_step(c, eta, **parameters)

        current_mass = dx * np.sum(c)

        assert abs(current_mass - initial_mass) < 1e-12


def test_energy_dissipation(parameters):
    N = 64
    dx = parameters["dx"]
    x = np.arange(N) * dx

    c = np.full(N, 0.5)
    eta = 0.5 + 0.1 * np.cos(2.0 * np.pi * x)

    energy_parameters = {
        key: value
        for key, value in parameters.items()
        if key not in ("dt", "M", "L_eta")
    }

    Nsteps = 100
    energy = np.zeros(Nsteps + 1)

    energy[0] = total_energy(c, eta, **energy_parameters)

    for i in range(1, Nsteps + 1):
        c, eta = coupled_step(c, eta, **parameters)

        energy[i] = total_energy(c, eta, **energy_parameters)

    assert np.all(np.isfinite(energy))
    assert np.all(np.diff(energy) <= 1e-12)
    assert energy[-1] < energy[0]
