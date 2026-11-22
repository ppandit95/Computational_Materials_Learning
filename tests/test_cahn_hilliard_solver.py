import numpy as np

from python.cahn_hilliard_energy import total_mass
from python.cahn_hilliard_solver import ch_step


def test_mass_conservation():
    n = 64
    dz = 1.0 / n

    z = (np.arange(n) + 0.5) * dz
    x = 0.4 + 0.01 * np.cos(2 * np.pi * z)

    before = total_mass(x, dz)

    updated = ch_step(
        x,
        dz=dz,
        dt=1e-8,
        A=1.0,
        x_alpha=0.2,
        x_beta=0.8,
        kappa=1e-4,
        M=1.0,
    )

    after = total_mass(updated, dz)

    np.testing.assert_allclose(
        after,
        before,
        rtol=0,
        atol=1e-12,
    )

    def test_uniform_equilibrium():
        n = 64
        dz = 1.0 / n
        dt = 0.005
        A = 1.0
        x_alpha = 0.2
        x_beta = 0.8
        kappa = 0.1
        M = 1.0

        z = (np.arange(n) + 0.5) * dz
        x = 0.2 * np.ones(z.size)
        x_new = ch_step(x, dz, dt, A, x_alpha, x_beta, kappa, M)
        np.testing.assert_allclose(x_new, x, rtol=0, atol=1e-12)

    def test_uniform_nonequilibrium():
        n = 64
        dz = 1.0 / n
        dt = 0.005
        A = 1.0
        x_alpha = 0.2
        x_beta = 0.8
        kappa = 0.1
        M = 1.0

        z = (np.arange(n) + 0.5) * dz
        x = 0.4 * np.ones(z.size)
        x_new = ch_step(x, dz, dt, A, x_alpha, x_beta, kappa, M)
        np.testing.assert_allclose(x_new, x, rtol=0, atol=1e-12)

    def test_input_immutability():
        n = 64
        dz = 1.0 / n
        dt = 0.005
        A = 1.0
        x_alpha = 0.2
        x_beta = 0.8
        kappa = 0.1
        M = 1.0

        z = (np.arange(n) + 0.5) * dz
        x = 0.4 + 0.01 * np.cos(2 * np.pi * z)
        x_old = x.copy()
        x_new = ch_step(x, dz, dt, A, x_alpha, x_beta, kappa, M)
        np.testing.assert_allclose(x_old, x, rtol=0, atol=1e-12)
