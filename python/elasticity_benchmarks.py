import numpy as np


def layered_cubic_solution(C11_m, C12_m, C11_p, C12_p, f, delta):
    """
    Exact elastic solution for periodic cubic layers
    under zero macroscopic stress

    Parameters
    ----------
    C11_m, C12_m : float
        Matrix elastic constants (Pa)
    C11_p, C12_p : float
        Precipitate elastic constants (Pa)
    f : float
        Precipitate volume fraction
    delta : float
        Dilatational precipitate eigenstrain

    Returns
    -------
    strain_m,strain_p : ndarray , shape (3,3)
        Total strain tensors
    stress_m,stress_p : ndarray , shape (3,3)
        Physical stress tensors (Pa)

    Notes
    -----
    Layers are perpendicular to x1
    Cubic axes align with the coordinate axes
    """
    C11_m = float(C11_m)
    C12_m = float(C12_m)
    C11_p = float(C11_p)
    C12_p = float(C12_p)

    f = float(f)
    delta = float(delta)

    if C11_m == 0.0 or C11_p == 0.0:
        raise ValueError("C11_m and C11_p must be non zero")
    if not (0.0 <= f <= 1.0):
        raise ValueError("Precipitate volume fraction f must be in [0,1]")

    B_m = C11_m + C12_m - 2.0 * (C12_m**2) / C11_m
    B_p = C11_p + C12_p - 2.0 * (C12_p**2) / C11_p

    denom = (1.0 - f) * B_m + f * B_p
    if denom == 0.0:
        raise ValueError("effective composite biaxial modulus must be non zero")

    a = (f * B_p * delta) / denom

    eps11_m = -2.0 * (C12_m / C11_m) * a
    eps11_p = delta - 2.0 * (C12_p / C11_p) * (a - delta)

    sigma22_m = B_m * a
    sigma22_p = B_p * (a - delta)

    strain_m = np.diag([eps11_m, a, a]).astype(np.float64)
    strain_p = np.diag([eps11_p, a, a]).astype(np.float64)

    stress_m = np.diag([0.0, sigma22_m, sigma22_m]).astype(np.float64)
    stress_p = np.diag([0.0, sigma22_p, sigma22_p]).astype(np.float64)

    return strain_m, strain_p, stress_m, stress_p
