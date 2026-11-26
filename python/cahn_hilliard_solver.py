import numpy as np

from python.cahn_hilliard_energy import (
    chemical_bulk_derivative,
    total_mass,
    bulk_energy_density,
)


def ch_step(x, dz, dt, A, x_alpha, x_beta, kappa, M):
    """
    Advance one explicit Cahn-Hilliard timestep.

    Parameters
    ----------
    x : array_like
        One-dimensional, cell-centred mole fractions.
    dz, dt : float
        Positive grid spacing and timestep.
    A : float
        Positive double-well coefficient.
    x_alpha, x_beta : float
        Equilibrium mole fractions.
    kappa : float
        Positive gradient-energy coefficient.
    M : float
        Positive constant mobility.

    Returns
    -------
    ndarray
        Updated mole-fraction field.

    Notes
    -----
    Uses zero-gradient composition boundaries and
    zero chemical-potential flux boundaries.

    All coefficients and coordinates in today's
    exercise are dimensionless.
    """
    x = np.asarray(x, dtype=np.float64)

    if x.ndim != 1 or x.size < 3:
        raise ValueError("Expected atleast 3 cells.")

    for name, value in [("dz", dz), ("dt", dt), ("A", A), ("kappa", kappa), ("M", M)]:
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be positive and finite.")

    if not np.all(np.isfinite(x)):
        raise ValueError("Composition must be finite.")

    if np.any((x < 0) | (x > 1)):
        raise ValueError("Composition must lie within [0,1].")

    # Neumann Boundary Conditions for Composition
    lap = np.empty_like(x)
    lap[1:-1] = (x[2:] - 2 * x[1:-1] + x[:-2]) / dz**2
    lap[0] = (x[1] - x[0]) / dz**2
    lap[-1] = (x[-2] - x[-1]) / dz**2

    mu = chemical_bulk_derivative(x, A, x_alpha, x_beta) - kappa * lap

    # Interior face fluxes
    flux = np.zeros(x.size + 1, dtype=np.float64)
    flux[1:-1] = -M * np.diff(mu) / dz

    # Conservative Update
    x_new = x - (dt / dz) * np.diff(flux)

    return x_new


def total_free_energy(x, dz, A, x_alpha, x_beta, kappa):
    """Calculate the discrete Cahn-Hilliard free energy."""
    if not np.isfinite(dz) or dz <= 0.0:
        raise ValueError("The grid spacing must be positive and finite")
    if not np.all(np.isfinite(x)) or x.size == 0:
        raise ValueError("Input composition is either non finite or empty")
    if kappa < 0.0 or not np.isfinite(kappa):
        raise ValueError("Gradient coefficient must be nonnegative and finite")

    return dz * np.sum(bulk_energy_density(x, A, x_alpha, x_beta)) + (
        kappa / (2.0 * dz)
    ) * np.sum(np.diff(x) ** 2)
