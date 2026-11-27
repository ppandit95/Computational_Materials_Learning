import numpy as np


def interpolation(eta):
    return eta**2 * (3.0 - 2.0 * eta)


def interpolation_derivative(eta):
    return 6.0 * eta * (1.0 - eta)


def barrier(eta):
    return eta**2 * (1.0 - eta) ** 2


def barrier_derivative(eta):
    return 2.0 * eta * (1.0 - eta) * (1.0 - 2.0 * eta)


def bulk_energy_density(c, eta, A, c_alpha, c_beta, W):
    """Compute the coupled bulk free-energy density f(c, eta).

    Parameters
    ----------
    c : float or numpy.ndarray
        Composition field.
    eta : float or numpy.ndarray
        Non-conserved order parameter field.
    A : float
        Parabolic free-energy curvature coefficient.
    c_alpha : float
        Equilibrium composition of the alpha phase.
    c_beta : float
        Equilibrium composition of the beta phase.
    W : float
        Double-well potential barrier height.

    Returns
    -------
    float or numpy.ndarray
        Bulk free-energy density evaluated at (c, eta).
    """
    h = interpolation(eta)

    f_alpha = A * (c - c_alpha) ** 2
    f_beta = A * (c - c_beta) ** 2

    return (1.0 - h) * f_alpha + h * f_beta + W * barrier(eta)


def dfdc(c, eta, A, c_alpha, c_beta, W):
    """Compute the partial derivative of bulk free-energy density with respect to c.

    Parameters
    ----------
    c : float or numpy.ndarray
        Composition field.
    eta : float or numpy.ndarray
        Non-conserved order parameter field.
    A : float
        Parabolic free-energy curvature coefficient.
    c_alpha : float
        Equilibrium composition of the alpha phase.
    c_beta : float
        Equilibrium composition of the beta phase.
    W : float
        Double-well potential barrier height (unused, kept for signature consistency).

    Returns
    -------
    float or numpy.ndarray
        Partial derivative df/dc evaluated at (c, eta).
    """
    return 2.0 * A * (c - c_alpha - (c_beta - c_alpha) * interpolation(eta))


def dfdeta(c, eta, A, c_alpha, c_beta, W):
    """Compute the partial derivative of bulk free-energy density with respect to eta.

    Parameters
    ----------
    c : float or numpy.ndarray
        Composition field.
    eta : float or numpy.ndarray
        Non-conserved order parameter field.
    A : float
        Parabolic free-energy curvature coefficient.
    c_alpha : float
        Equilibrium composition of the alpha phase.
    c_beta : float
        Equilibrium composition of the beta phase.
    W : float
        Double-well potential barrier height.

    Returns
    -------
    float or numpy.ndarray
        Partial derivative df/deta evaluated at (c, eta).
    """
    f_alpha = A * (c - c_alpha) ** 2
    f_beta = A * (c - c_beta) ** 2

    return interpolation_derivative(eta) * (f_beta - f_alpha) + W * barrier_derivative(
        eta
    )
