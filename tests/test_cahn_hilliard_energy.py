import numpy as np
from python.cahn_hilliard_energy import (
    bulk_energy_density,
    chemical_bulk_curvature,
    chemical_bulk_derivative,
    total_mass,
)
from python.cahn_hilliard_solver import total_free_energy, ch_step
import pytest

A = 1.0
x_alpha = 0.2
x_beta = 0.8
dx = 0.005


def test_bulk_enegy_density():
    assert bulk_energy_density(x_alpha, A, x_alpha, x_beta) == pytest.approx(0.0)
    assert bulk_energy_density(x_beta, A, x_alpha, x_beta) == pytest.approx(0.0)


def test_chemical_energy_derivative():
    assert chemical_bulk_derivative(x_alpha, A, x_alpha, x_beta) == pytest.approx(0.0)
    assert chemical_bulk_derivative(x_beta, A, x_alpha, x_beta) == pytest.approx(0.0)
    assert chemical_bulk_derivative(0.5, A, x_alpha, x_beta) == pytest.approx(0.0)


def test_chemical_bulk_curvature():
    assert chemical_bulk_curvature(0.5, A, x_alpha, x_beta) < 0.0
    assert chemical_bulk_curvature(x_alpha, A, x_alpha, x_beta) > 0.0


def test_total_mass():
    x = 0.3 * np.ones(100)
    assert total_mass(x, dx) == pytest.approx(0.3 * 100 * dx)


def test_invalid_composition():
    x = 1.1 * np.ones(100)
    with pytest.raises(ValueError):
        bulk_energy_density(x, A, x_alpha, x_beta)


def test_invalid_x_alpha():
    x = 0.5 * np.ones(100)
    with pytest.raises(ValueError):
        bulk_energy_density(x, A, -x_alpha, x_beta)


def test_invalid_x_beta():
    x = 0.5 * np.ones(100)
    with pytest.raises(ValueError):
        bulk_energy_density(x, A, x_alpha, -x_beta)


def test_uniform_free_energy():
    N = 64
    L = 1.0
    dz = L / N

    x = np.full(N, 0.5)

    energy = total_free_energy(
        x,
        dz=dz,
        A=1.0,
        x_alpha=0.2,
        x_beta=0.8,
        kappa=1e-4,
    )

    expected_energy = 0.0081

    assert energy == pytest.approx(expected_energy, rel=1e-12, abs=1e-14)


def test_energy_dissipation():
    N = 64
    dz = 1.0 / N

    z = (np.arange(N) + 0.5) * dz
    x = 0.5 + 0.01 * np.cos(2.0 * np.pi * z)

    parameters = {
        "dz": dz,
        "dt": 1e-5,
        "A": 1.0,
        "x_alpha": 0.2,
        "x_beta": 0.8,
        "kappa": 1e-4,
        "M": 1.0,
    }

    energy_parameters = {
        key: value for key, value in parameters.items() if key not in ("dt", "M")
    }

    energies = [total_free_energy(x, **energy_parameters)]

    for _ in range(100):
        x = ch_step(x, **parameters)

        energies.append(total_free_energy(x, **energy_parameters))

    assert np.all(np.isfinite(energies))

    assert np.all(np.diff(energies) <= 1e-12)

    assert energies[-1] < energies[0]


def test_mass_conservation():
    N = 64
    dz = 1.0 / N

    z = (np.arange(N) + 0.5) * dz
    x = 0.5 + 0.01 * np.cos(2.0 * np.pi * z)

    parameters = {
        "dz": dz,
        "dt": 1e-5,
        "A": 1.0,
        "x_alpha": 0.2,
        "x_beta": 0.8,
        "kappa": 1e-4,
        "M": 1.0,
    }

    initial_mass = total_mass(x, dz)

    masses = [initial_mass]

    for _ in range(100):
        x = ch_step(x, **parameters)
        masses.append(total_mass(x, dz))

    mass_error = np.abs(np.asarray(masses) - initial_mass)

    assert np.all(np.isfinite(masses))

    assert np.max(mass_error) < 1e-12
