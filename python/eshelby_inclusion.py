import numpy as np


def isotropic_moduli(E, nu):
    """
    Calculate isotropic elatic moduli

    Parameters
    ----------
    E : float
        Young's modulus in Pa
    nu : float
        Poisson's ratio

    Returns
    -------
    K,G : float
    Bulk and shear moduli in Pa

    Raises
    ------
    ValueError
        if elstic constants are physically inadmissible
    """
    if not np.isfinite(E) or E <= 0:
        raise ValueError("Young's Modulus must be positive")

    if not -1.0 < nu < 0.5:
        raise ValueError("Poisson's ratio must lie between (-1.0,0.5)")

    K = E / (3.0 * (1.0 - 2.0 * nu))
    G = E / (2.0 * (1.0 + nu))

    return K, G


def spherical_eshelby_tensor(nu):
    """
    Return the spherical Eshelby Tensor

    Parameters
    ----------
    nu : float
        Poisson's ratio of the isotropic medium

    Returns
    -------
    ndarray
        Dimensionless tensor of shape (3,3,3,3)
    """

    if not -1.0 < nu < 0.5:
        raise ValueError("Invalid Poisson's Ratio")

    I = np.eye(3)

    term1 = np.einsum("ij,kl->ijkl", I, I)
    term2 = np.einsum("ik,jl->ijkl", I, I)
    term3 = np.einsum("il,jk->ijkl", I, I)

    S = ((5.0 * nu - 1.0) * term1 + (4.0 - 5.0 * nu) * (term2 + term3)) / (
        15.0 * (1.0 - nu)
    )

    return S


def constrained_strain(E, nu, eigenstrain):
    """
    Calculate the constrained strain in an isotropic medium with a spherical inclusion

    Parameters
    ----------
    E : float
        Young's modulus of the isotropic medium in Pa
    nu : float
        Poisson's ratio of the isotropic medium
    eigenstrain : ndarray
        Eigenstrain tensor of shape (3,3)

    Returns
    -------
    ndarray
        Constrained strain tensor of shape (3,3)
    """

    K, G = isotropic_moduli(E, nu)
    S = spherical_eshelby_tensor(nu)

    # Calculate the constrained strain using Eshelby's solution
    constrained_strain = np.einsum("ijkl,kl->ij", S, eigenstrain)

    return constrained_strain


def internal_stress(E, nu, eigenstrain):
    """Calculate the internal stress tensor in Pa."""

    K, G = isotropic_moduli(E, nu)

    lam = K - 2.0 * G / 3.0

    eps_c = constrained_strain(E, nu, eigenstrain)

    eps_el = eps_c - eigenstrain

    stress = 2.0 * G * eps_el + lam * np.trace(eps_el) * np.eye(3)

    return stress


def radial_displacement(r, a, A):
    """Calculate radial displacement for a spherical
    inclusion with purely dilatational eigenstrain.

    Parameters
    ----------
    r : float or ndarray
        Radial distance in metres.
    a : float
        Inclusion radius in metres.
    A : float
        Constrained dilatational strain.

    Returns
    -------
    ndarray
        Radial displacement in metres.
    """

    r = np.asarray(r, dtype=np.float64)

    if not np.isfinite(a) or a <= 0:
        raise ValueError("Radius must be finite and positive.")

    if not np.isfinite(r).all() or np.any(r < 0):
        raise ValueError("Invalid radial coordinates.")

    u_r = np.zeros_like(r)

    inside = r <= a
    outside = r > a

    u_r[inside] = A * r[inside]

    u_r[outside] = A * a**3 / r[outside] ** 2

    return u_r


def elastic_energy_density(E, nu, eigenstrain):
    """Return total elastic energy per inclusion volume.

    Includes energy stored in both the inclusion
    and surrounding infinite matrix.

    Returns
    -------
    float
        Elastic energy per inclusion volume in J/m^3.
    """

    stress = internal_stress(E, nu, eigenstrain)

    energy_density = -0.5 * np.einsum(
        "ij,ij->",
        stress,
        eigenstrain,
    )

    return energy_density
