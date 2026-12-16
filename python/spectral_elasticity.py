import numpy as np

from python.microelasticity import elastic_kernel


def build_kernel_grid(C, eigenstrain, Nx, Ny, Lx=1.0, Ly=1.0):
    """
    Construct the periodic Fourier elastic kernel.

    Parameters
    ----------
    C : ndarray, shape (3, 3, 3, 3)
        Homogeneous stiffness tensor (Pa).
    eigenstrain : ndarray, shape (3, 3)
        Transformation strain.
    Nx, Ny : int
        Number of grid points.
    Lx, Ly : float
        Physical domain dimensions (m).

    Raises
    ------
    ValueError
        If Lx, Ly, Nx, Ny are not strictly positive.

    Returns
    -------
    ndarray, shape (Nx, Ny)
        Reciprocal-space elastic kernel B(k) (J/m^3), with B(0, 0) = 0.
    """
    if Lx <= 0.0 or Ly <= 0.0:
        raise ValueError("Physical domain dimensions must be strictly positive")
    if Nx <= 0 or Ny <= 0:
        raise ValueError("Grid points must be strictly positive")

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)
    B = np.zeros((Nx, Ny), dtype=float)

    for i in range(Nx):
        for j in range(Ny):
            if i == 0 and j == 0:
                continue
            n = np.array([kx[i], ky[j], 0.0])  # Fixed: ky[j] instead of ky[i]
            B[i, j] = elastic_kernel(C, eigenstrain, n)

    return B


def elastic_energy(theta, B):
    """
    Calculate mean elastic energy density (J/m^3).
    """
    if theta.ndim != 2:
        raise ValueError("theta must be a 2D field")
    if theta.shape != B.shape:
        raise ValueError("theta and B must have matching shapes")
    if theta.size == 0:
        raise ValueError("Input field must not be empty")

    N = theta.size
    theta_hat = np.fft.fft2(theta)
    amplitude_squared = np.abs(theta_hat) ** 2
    energy = 0.5 * np.sum(B * amplitude_squared) / (N**2)

    return float(energy)


def elastic_driving_force(theta, B):
    """
    Calculate elastic chemical potential / driving force field mu_el (J/m^3).
    """
    if theta.ndim != 2:
        raise ValueError("theta must be a 2D field")
    if theta.shape != B.shape:
        raise ValueError("theta and B must have matching shapes")
    if theta.size == 0:
        raise ValueError("Input field must not be empty")

    theta_hat = np.fft.fft2(theta)
    mu_el = np.fft.ifft2(B * theta_hat).real

    return mu_el
