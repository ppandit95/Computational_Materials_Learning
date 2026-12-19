import numpy as np


def cubic_stiffness(C11, C12, C44):
    """
    Construct a cubic elastic stiffness tensor

    Parameters
    ----------
    C11,C12,C44 : float
        Cubic elastic constants in Voigt notation.

    Returns
    -------
    C : ndarray,shape(3,3,3,3)
        Fourth order stiffness tensor in Pa

    Raises
    ------
    ValueError
        iF ELASTIC CONSTANTS ARE NONFINITE OR
        voilate cubic elasticity stability conditions
    """
    if not np.isfinite([C11, C12, C44]).all():
        raise ValueError("Non finite elastic constants")

    # Born elastic stability conditions
    if C11 - C12 <= 0 or C11 + 2 * C12 <= 0 or C44 <= 0:
        raise ValueError("Unstable cubic stiffness.")

    C = np.zeros((3, 3, 3, 3), dtype=np.float64)

    for i in range(3):
        C[i, i, i, i] = C11

        for j in range(3):
            if i != j:
                C[i, i, j, j] = C12
                C[i, j, i, j] = C44
                C[i, j, j, i] = C44

    return C


def acoustic_tensor(C, n):
    """
    Compute the acoustic tensor for a given stiffness tensor and direction.

    Parameters
    ----------
    C : ndarray, shape (3, 3, 3, 3)
        Fourth order stiffness tensor in Pa.
    n : ndarray, shape (3,)
        Unit vector representing the direction of wave propagation.

    Returns
    -------
    A : ndarray, shape (3, 3)
        Acoustic tensor in Pa.
    """
    C = np.asarray(C, dtype=np.float64)
    n = np.asarray(n, dtype=np.float64)

    if C.shape != (3, 3, 3, 3) or n.shape != (3,):
        raise ValueError("C must have shape (3,3,3,3) and n shape (3,)")

    if not np.isfinite(C).all() or not np.isfinite(n).all():
        raise ValueError("Inputs must be finite")

    scale = np.max(np.abs(n))
    if scale == 0:
        raise ValueError("Direction vector must be non zero")
    n = n / scale
    n = n / np.linalg.norm(n)

    A = np.einsum("ijkl,l->ijk", C, n)
    A = np.einsum("ijk,j->ik", A, n)
    return A


def isotropic_green_operator(lam, G, n):
    """Return the analytical isotropic Green operator."""

    if not np.isfinite([lam, G]).all() or G <= 0 or lam + 2 * G / 3 <= 0:
        raise ValueError("elastic Constants must be finite and stable")

    n = np.asarray(n, dtype=np.float64)
    if n.shape != (3,) or not np.isfinite(n).all():
        raise ValueError("Direction must be a finite vector of shape (3,)")
    scale = np.max(np.abs(n))
    if scale == 0:
        raise ValueError("Direction vector must be non-zero")
    n = n / scale
    n = n / np.linalg.norm(n)

    longitudinal = np.outer(n, n)
    return (np.eye(3) - longitudinal) / G + longitudinal / (lam + 2 * G)


def transformation_stress(C, eigenstrain):
    """
    Calculate transformation stress

    Parameters
    ----------
    C : ndarray,shape(3,3,3,3)
        Elastic Stiffness tensor (Pa)
    eigenstrain : ndarrray,shape (3,3)
        Symmetric transformation strain

    Returns
    -------
    ndarray,shape (3,3)
        Transformation stress (Pa)
    """
    return np.einsum("ijkl,kl->ij", C, eigenstrain)


def elastic_kernel(C, eigenstrain, n):
    """
    Calculate the Khachaturyan Elastic Kernel.

    Parameters
    ----------
    C : ndarray, shape (3, 3, 3, 3)
        Homogeneous elastic stiffness tensor (Pa).
    eigenstrain : ndarray, shape (3, 3)
        Symmetric transformation strain.
    n : ndarray, shape (3,)
        Non-zero wave vector direction.

    Returns
    -------
    float
        Elastic interaction coefficient B(n) (J/m^3).
    """
    C = np.asarray(C, dtype=float)
    eigenstrain = np.asarray(eigenstrain, dtype=float)
    n = np.asarray(n, dtype=float)

    if (
        not np.isfinite(C).all()
        or not np.isfinite(eigenstrain).all()
        or not np.isfinite(n).all()
    ):
        raise ValueError("Inputs are non-finite")
    if C.shape != (3, 3, 3, 3):
        raise ValueError("Input stiffness tensor C must have shape (3, 3, 3, 3)")
    if eigenstrain.shape != (3, 3):
        raise ValueError("Input eigenstrain must have shape (3, 3)")
    if n.shape != (3,):
        raise ValueError("Input wavevector n must have shape (3,)")
    if not np.allclose(eigenstrain, eigenstrain.T, rtol=1e-12, atol=1e-14):
        raise ValueError("Eigenstrain matrix is not symmetric")

    norm_n = np.linalg.norm(n)
    if norm_n == 0.0:
        raise ValueError("Wavevector is zero")
    n = n / norm_n

    sigma_T = transformation_stress(C, eigenstrain)
    B0 = np.einsum("ij,ij->", sigma_T, eigenstrain)
    q = sigma_T @ n
    Gamma = acoustic_tensor(C, n)
    v = np.linalg.solve(Gamma, q)

    return float(B0 - q @ v)


def transformation_stress(C, eigenstrain):
    """
    Calculate the transformation stress tensor.

    Parameters
    ----------
    C : ndarray, shape (3, 3, 3, 3)
        Elastic stiffness tensor (Pa).
    eigenstrain : ndarray, shape (3, 3)
        Stress-free transformation strain (dimensionless).

    Returns
    -------
    sigma_T : ndarray, shape (3, 3)
        Transformation stress tensor (Pa).
    """

    C = np.asarray(C, dtype=np.float64)
    eigenstrain = np.asarray(eigenstrain, dtype=np.float64)

    if C.shape != (3, 3, 3, 3):
        raise ValueError("C must have shape (3, 3, 3, 3)")

    if eigenstrain.shape != (3, 3):
        raise ValueError("eigenstrain must have shape (3, 3)")

    if not np.all(np.isfinite(C)):
        raise ValueError("C must contain finite values")

    if not np.all(np.isfinite(eigenstrain)):
        raise ValueError("eigenstrain must contain finite values")

    if not np.allclose(eigenstrain, eigenstrain.T, rtol=1e-12, atol=1e-14):
        raise ValueError("eigenstrain must be symmetric")

    sigma_T = np.einsum("ijkl,kl->ij", C, eigenstrain)

    return sigma_T
