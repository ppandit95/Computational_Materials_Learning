import numpy as np
from python.cahn_hilliard_io import save_snapshot, load_snapshot
from python.cahn_hilliard_solver import ch_step
import pytest


def test_hdf5_roundtrip(tmp_path):
    file_name = tmp_path / "test_snapshot.h5"
    n = 64
    dz = 1.0 / n
    z = (np.arange(n) + 0.5) * dz
    x = 0.4 + 0.01 * np.cos(2 * np.pi * z)
    dt = 1e-8
    A = 1.0
    x_alpha = 0.2
    x_beta = 0.8
    kappa = 1e-4
    M = 1.0
    parameters = {
        "dz": dz,
        "dt": dt,
        "A": A,
        "x_alpha": x_alpha,
        "x_beta": x_beta,
        "kappa": kappa,
        "M": M,
    }
    x_new = ch_step(x, **parameters)

    save_snapshot(file_name, z, x, x_new, parameters)
    z_load, x_load, x_newload, parameters_load = load_snapshot(file_name)

    np.testing.assert_array_equal(z, z_load)
    np.testing.assert_array_equal(x, x_load)
    np.testing.assert_array_equal(x_new, x_newload)

    assert parameters_load == pytest.approx(parameters)


def test_mismatched_shape(tmp_path):
    file_name = tmp_path / "test_snapshot.h5"
    n = 64
    dz = 1.0 / n
    z = (np.arange(n) + 0.5) * dz
    x = 0.4 + 0.01 * np.cos(2 * np.pi * z)
    dt = 1e-8
    A = 1.0
    x_alpha = 0.2
    x_beta = 0.8
    kappa = 1e-4
    M = 1.0
    x_new = ch_step(
        x,
        dz=dz,
        dt=1e-8,
        A=1.0,
        x_alpha=0.2,
        x_beta=0.8,
        kappa=1e-4,
        M=1.0,
    )
    with pytest.raises(ValueError):
        save_snapshot(
            file_name, z[:-1], x, x_new, [dz, dt, A, x_alpha, x_beta, kappa, M]
        )
