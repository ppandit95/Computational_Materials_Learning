import numpy as np
from python.coupled_phasefield_energy import (
    interpolation,
    bulk_energy_density,
    dfdc,
    dfdeta,
)
import pytest


def test_interpolation_endpoints():
    assert interpolation(0.0) == pytest.approx(0.0)
    assert interpolation(1.0) == pytest.approx(1.0)


def test_pure_phase_energy():
    parameters = {
        "A": 1.0,
        "c_alpha": 0.2,
        "c_beta": 0.8,
        "W": 1.0,
    }

    assert bulk_energy_density(0.2, 0.0, **parameters) == pytest.approx(0.0)

    assert bulk_energy_density(0.8, 1.0, **parameters) == pytest.approx(0.0)

    assert bulk_energy_density(0.5, 0.0, **parameters) == pytest.approx(0.09)

    assert bulk_energy_density(0.5, 1.0, **parameters) == pytest.approx(0.09)


def test_composition_derivative():
    A = 1.0
    c_alpha = 0.2
    c_beta = 0.8
    W = 1.0

    # Grid covering inside, boundary, and outside [0, 1] (testing no clipping)
    c_vals = np.linspace(0.0, 1.0, 15)
    eta_vals = np.linspace(0.0, 1.0, 15)
    c, eta = np.meshgrid(c_vals, eta_vals)

    eps = 1e-6
    f_plus = bulk_energy_density(c + eps, eta, A, c_alpha, c_beta, W)
    f_minus = bulk_energy_density(c - eps, eta, A, c_alpha, c_beta, W)

    fd_dfdc = (f_plus - f_minus) / (2.0 * eps)
    analytical_dfdc = dfdc(c, eta, A, c_alpha, c_beta, W)

    assert np.allclose(analytical_dfdc, fd_dfdc, rtol=1e-9, atol=1e-9)


def test_order_parameter_derivative():
    A = 1.0
    c_alpha = 0.2
    c_beta = 0.8
    W = 1.0

    # Grid covering inside, boundary, and outside [0, 1] (testing no clipping)
    c_vals = np.linspace(0.0, 1.0, 15)
    eta_vals = np.linspace(0.0, 1.0, 15)
    c, eta = np.meshgrid(c_vals, eta_vals)

    eps = 1e-6
    f_plus = bulk_energy_density(c, eta + eps, A, c_alpha, c_beta, W)
    f_minus = bulk_energy_density(c, eta - eps, A, c_alpha, c_beta, W)

    fd_dfdeta = (f_plus - f_minus) / (2.0 * eps)
    analytical_dfdeta = dfdeta(c, eta, A, c_alpha, c_beta, W)

    assert np.allclose(analytical_dfdeta, fd_dfdeta, rtol=1e-9, atol=1e-9)
