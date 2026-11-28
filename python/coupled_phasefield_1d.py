import numpy as np
from .coupled_phasefield_energy import bulk_energy_density, dfdc, dfdeta


def laplacian_periodic(u, dx):
    """Compute the 1D second spatial derivative with periodic boundary conditions.

    Uses a second-order central finite-difference scheme to approximate the
    Laplacian on a uniform grid.

    Parameters
    ----------
    u : ndarray
        1D array representing the scalar field values at grid points.
    dx : float
        Uniform spatial grid spacing.

    Returns
    -------
    ndarray
        1D array containing the approximated Laplacian of `u`.
    """
    return (np.roll(u, -1) - 2.0 * u + np.roll(u, 1)) / dx**2


def driving_forces(c, eta, dx, kappa_c, kappa_eta, A, c_alpha, c_beta, W):
    """Calculate the variational driving forces for concentration and order parameter.

    Computes the chemical potential ($\mu = \delta F / \delta c$) and the
    structural driving force ($q = \delta F / \delta \eta$) derived from the
    free energy functional.

    Parameters
    ----------
    c : ndarray
        1D array of conserved concentration field values.
    eta : ndarray
        1D array of non-conserved structural order parameter values.
    dx : float
        Uniform spatial grid spacing.
    kappa_c : float
        Gradient energy coefficient for the concentration field.
    kappa_eta : float
        Gradient energy coefficient for the order parameter field.
    A : float
        Bulk free energy scaling parameter.
    c_alpha : float
        Equilibrium concentration of the alpha phase.
    c_beta : float
        Equilibrium concentration of the beta phase.
    W : float
        Double-well potential barrier height for the order parameter.

    Returns
    -------
    mu : ndarray
        Chemical potential field associated with `c`.
    q : ndarray
        Variational derivative (driving force) associated with `eta`.
    """
    mu = dfdc(c, eta, A, c_alpha, c_beta, W) - kappa_c * laplacian_periodic(c, dx)
    q = dfdeta(c, eta, A, c_alpha, c_beta, W) - kappa_eta * laplacian_periodic(eta, dx)
    return mu, q


def coupled_step(c, eta, dx, dt, M, L_eta, kappa_c, kappa_eta, A, c_alpha, c_beta, W):
    """Advance coupled Cahn-Hilliard and Allen-Cahn equations by one time step.

    Integrates the conserved concentration field (`c`) via the Cahn-Hilliard
    equation and the non-conserved order parameter (`eta`) via the Allen-Cahn
    equation using an explicit forward Euler scheme.

    Parameters
    ----------
    c : ndarray
        Current 1D concentration field.
    eta : ndarray
        Current 1D order parameter field.
    dx : float
        Uniform spatial grid spacing.
    dt : float
        Time step size.
    M : float
        Cahn-Hilliard mobility coefficient.
    L_eta : float
        Allen-Cahn kinetic (relaxation) coefficient.
    kappa_c : float
        Gradient energy coefficient for `c`.
    kappa_eta : float
        Gradient energy coefficient for `eta`.
    A : float
        Bulk free energy scaling parameter.
    c_alpha : float
        Equilibrium concentration of the alpha phase.
    c_beta : float
        Equilibrium concentration of the beta phase.
    W : float
        Double-well potential barrier height for `eta`.

    Returns
    -------
    c_new : ndarray
        Updated concentration field at `t + dt`.
    eta_new : ndarray
        Updated order parameter field at `t + dt`.
    """
    mu_old, q_old = driving_forces(
        c, eta, dx, kappa_c, kappa_eta, A, c_alpha, c_beta, W
    )
    c_new = c + (M * dt) * laplacian_periodic(mu_old, dx)
    eta_new = eta - dt * L_eta * q_old
    return c_new, eta_new


def total_energy(c, eta, dx, kappa_c, kappa_eta, A, c_alpha, c_beta, W):
    grad_c = (np.roll(c, -1) - c) / dx

    grad_eta = (np.roll(eta, -1) - eta) / dx
    F = dx * np.sum(
        bulk_energy_density(c, eta, A, c_alpha, c_beta, W)
        + (kappa_c / 2.0) * grad_c**2
        + (kappa_eta / 2.0) * grad_eta**2
    )
    return F
