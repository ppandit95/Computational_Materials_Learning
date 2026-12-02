from pathlib import Path

import numpy as np
import pytest

from python.coupled_phasefield_1d import (
    coupled_step,
    total_energy,
)

REFERENCE = Path(__file__).resolve().parents[1] / "data" / "coupled_reference.csv"


def test_cpp_python_equivalence():

    assert REFERENCE.exists(), "Generate the C++ Reference Data first !!"

    reference = np.genfromtxt(
        REFERENCE,
        delimiter=",",
        names=True,
    )

    # Numerical parameters
    N = 64
    dx = 1.0 / N
    dt = 1e-5

    # Physical parameters
    M = 1.0
    L_eta = 1.0

    kappa_c = 1e-4
    kappa_eta = 1e-4

    A = 1.0
    W = 1.0

    c_alpha = 0.2
    c_beta = 0.8

    # Initial conditions
    x = np.arange(N, dtype=np.float64) * dx

    c = np.full(N, 0.5, dtype=np.float64)

    eta = 0.5 + 0.1 * np.cos(2.0 * np.pi * x)

    initial_mass = dx * np.sum(c)

    initial_energy = total_energy(
        c,
        eta,
        dx,
        kappa_c,
        kappa_eta,
        A,
        c_alpha,
        c_beta,
        W,
    )

    previous_energy = initial_energy

    # assert reference.size == 4 * N

    for n in range(101):

        if n in (0, 1, 10, 100):

            snapshot = reference[reference["step"] == n]

            assert snapshot.size == N

            # Spatial coordinate equivalence
            np.testing.assert_allclose(
                x,
                snapshot["x"],
                atol=1e-14,
                rtol=0.0,
            )

            # Composition equivalence
            np.testing.assert_allclose(
                c,
                snapshot["c"],
                atol=1e-12,
                rtol=1e-10,
                err_msg=f"Composition mismatch at step {n}",
            )

            # Order parameter equivalence
            np.testing.assert_allclose(
                eta,
                snapshot["eta"],
                atol=1e-12,
                rtol=1e-10,
                err_msg=f"Order parameter mismatch at step {n}",
            )

            # Finite-value verification
            assert np.isfinite(c).all()
            assert np.isfinite(eta).all()

            assert np.isfinite(snapshot["c"]).all()
            assert np.isfinite(snapshot["eta"]).all()

            # Python composition conservation
            assert dx * np.sum(c) == pytest.approx(
                initial_mass,
                abs=1e-12,
                rel=0.0,
            )

            # C++ composition conservation
            assert dx * np.sum(snapshot["c"]) == pytest.approx(
                initial_mass,
                abs=1e-12,
                rel=0.0,
            )

            # Python total free energy
            energy_python = total_energy(
                c,
                eta,
                dx,
                kappa_c,
                kappa_eta,
                A,
                c_alpha,
                c_beta,
                W,
            )

            # C++ total free energy
            energy_cpp = snapshot["energy"][0]

            assert np.isfinite(energy_python)
            assert np.isfinite(energy_cpp)

            # Free-energy equivalence
            assert energy_python == pytest.approx(
                energy_cpp,
                abs=1e-12,
                rel=1e-10,
            )

            # Energy dissipation between saved snapshots
            assert energy_python <= previous_energy + 1e-12

            previous_energy = energy_python

            # Maximum absolute errors
            error_c = np.max(np.abs(c - snapshot["c"]))

            error_eta = np.max(np.abs(eta - snapshot["eta"]))

            error_energy = abs(energy_python - energy_cpp)

            print(
                f"\nStep = {n:3d} | "
                f"Error_c = {error_c:.6e} | "
                f"Error_eta = {error_eta:.6e} | "
                f"Error_energy = {error_energy:.6e}"
            )

        # Advance Python solution
        if n < 100:

            c, eta = coupled_step(
                c,
                eta,
                dx,
                dt,
                M,
                L_eta,
                kappa_c,
                kappa_eta,
                A,
                c_alpha,
                c_beta,
                W,
            )

    # Net free-energy reduction
    assert previous_energy < initial_energy
