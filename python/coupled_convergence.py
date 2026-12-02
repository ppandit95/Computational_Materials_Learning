import numpy as np
from .coupled_phasefield_1d import coupled_step, total_energy


def stable_timestep(N, safety=0.1):
    """Estimate an explicit timestepfrom the linearized CH equation"""
    dx = 1.0 / N
    smax = 4.0 / dx**2

    A = 1.0
    M = 1.0
    kappa_c = 1e-4

    return safety * 2.0 / (M * (2.0 * A * smax + kappa_c * smax**2))


def simulate(N, final_time, dt_limit):
    """evolve periodic coupled fields to a specified final time.

    Parameters
    ----------
    N : int
        Number of periodic grid points

    final_time : float
        Final Dimensionless simulation time

    dt_limit : float
        Maximum permitted timestep.

    Returns
    -------
    x,c,eta : ndarray
        Grid coordinates and final fields
    mass_error : float
        Absolute change in integrated compositoin
    enegy_change : float
        final minus initial discrete free energy
    """
    dx = 1.0 / N
    nsteps = max(1, int(np.ceil(final_time / dt_limit)))
    dt = final_time / nsteps
    x = np.arange(N, dtype=np.float64) * dx
    C = np.full(N, 0.5, dtype=np.float64)
    eta = 0.5 + 0.1 * np.cos(2.0 * np.pi * x)

    M = 1.0
    L_eta = 1.0
    kappa_c = 1e-4
    kappa_eta = 1e-4
    A = 1.0
    W = 1.0
    c_alpha = 0.2
    c_beta = 0.8

    mass_initial = dx * np.sum(C)

    energy_initial = total_energy(C, eta, dx, kappa_c, kappa_eta, A, c_alpha, c_beta, W)

    for _ in range(nsteps):
        C, eta = coupled_step(
            C, eta, dx, dt, M, L_eta, kappa_c, kappa_eta, A, c_alpha, c_beta, W
        )

    mass_error = np.abs(dx * np.sum(C) - mass_initial)

    energy_final = total_energy(C, eta, dx, kappa_c, kappa_eta, A, c_alpha, c_beta, W)
    return x, C, eta, mass_error, energy_final - energy_initial


def rms_error(coarse, reference):
    """Compute the root mean square error between a coarse and reference solution.

    Parameters
    ----------
    coarse : ndarray
        Coarse solution array

    reference : ndarray
        Reference solution array

    Returns
    -------
    float
        Root mean square error between the two arrays.
    """
    return np.sqrt(np.mean((coarse - reference) ** 2))


def observed_order(error_coarse, error_fine):
    """Compute the observed order of convergence between two error measurements.

    Parameters
    ----------
    error_coarse : float
        Error from the coarse solution

    error_fine : float
        Error from the fine solution

    Returns
    -------
    float
        Observed order of convergence.
    """
    return np.log2(error_coarse / error_fine)
