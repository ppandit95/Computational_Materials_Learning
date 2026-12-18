import numpy as np

from python.microelasticity import (
    elastic_kernel,
    transformation_stress,
    acoustic_tensor,
)


def build_kernel_grid(C, eigenstrain, Nx, Ny, Lx=1.0, Ly=1.0):
    """
    Construct the periodic Fourier elastic kernel.

    Parameters
    ----------
    C : ndarray, shape (3, 3, 3, 3)
        Homogeneous stiffness tensor (Pa).
    eigenstrain : ndarray, shape (3, 3)
        Transformation strain (dimensionless).
    Nx, Ny : int
        Number of grid points.
    Lx, Ly : float
        Physical domain dimensions (m).

    Returns
    -------
    B : ndarray, shape (Nx, Ny)
        Reciprocal-space elastic kernel (J/m^3).
        B(0, 0) = 0 under zero macroscopic stress.

    Raises
    ------
    ValueError
        If domain dimensions or grid sizes are invalid.
    """

    if not np.isfinite(Lx) or Lx <= 0.0:
        raise ValueError("Lx must be finite and positive")

    if not np.isfinite(Ly) or Ly <= 0.0:
        raise ValueError("Ly must be finite and positive")

    if not isinstance(Nx, (int, np.integer)):
        raise ValueError("Nx must be an integer")

    if not isinstance(Ny, (int, np.integer)):
        raise ValueError("Ny must be an integer")

    if Nx <= 0 or Ny <= 0:
        raise ValueError("Grid points must be strictly positive")

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)

    B = np.zeros((Nx, Ny), dtype=np.float64)

    for i in range(Nx):
        for j in range(Ny):

            if i == 0 and j == 0:
                continue

            n = np.array([kx[i], ky[j], 0.0], dtype=np.float64)

            B[i, j] = elastic_kernel(C, eigenstrain, n)

    return B


def elastic_energy(theta, B):
    """
    Calculate mean elastic energy density.

    Parameters
    ----------
    theta : ndarray, shape (Nx, Ny)
        Dimensionless order parameter field.
    B : ndarray, shape (Nx, Ny)
        Fourier elastic kernel (J/m^3).

    Returns
    -------
    energy : float
        Mean elastic energy density (J/m^3).
    """

    theta = np.asarray(theta, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if theta.ndim != 2:
        raise ValueError("theta must be a 2D field")

    if theta.shape != B.shape:
        raise ValueError("theta and B must have matching shapes")

    if theta.size == 0:
        raise ValueError("Input field must not be empty")

    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain finite values")

    if not np.all(np.isfinite(B)):
        raise ValueError("B must contain finite values")

    N = theta.size

    theta_hat = np.fft.fft2(theta)

    amplitude_squared = np.abs(theta_hat) ** 2

    energy = 0.5 * np.sum(B * amplitude_squared) / N**2

    return float(energy)


def elastic_driving_force(theta, B):
    """
    Calculate the elastic driving force.

    Parameters
    ----------
    theta : ndarray, shape (Nx, Ny)
        Dimensionless order parameter field.
    B : ndarray, shape (Nx, Ny)
        Fourier elastic kernel (J/m^3).

    Returns
    -------
    mu_el : ndarray, shape (Nx, Ny)
        Elastic driving force (J/m^3).

    Raises
    ------
    RuntimeError
        If the inverse FFT contains significant imaginary components.
    """

    theta = np.asarray(theta, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)

    if theta.ndim != 2:
        raise ValueError("theta must be a 2D field")

    if theta.shape != B.shape:
        raise ValueError("theta and B must have matching shapes")

    if theta.size == 0:
        raise ValueError("Input field must not be empty")

    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain finite values")

    if not np.all(np.isfinite(B)):
        raise ValueError("B must contain finite values")

    theta_hat = np.fft.fft2(theta)

    mu_complex = np.fft.ifft2(B * theta_hat)

    scale = max(np.max(np.abs(mu_complex)), np.finfo(np.float64).tiny)

    tolerance = 1e-12

    if np.max(np.abs(mu_complex.imag)) > tolerance * scale:
        raise RuntimeError("Significant imaginary elastic driving force component")

    mu_el = mu_complex.real.copy()

    return mu_el


def reconstruct_elastic_fields(theta, C, eigenstrain, Lx=1.0, Ly=1.0):
    """
    Reconstruct homogeneous elastic fields under zero
    macroscopic stress.

    Parameters
    ----------
    theta : ndarray, shape (Nx, Ny)
        Dimensionless order parameter field.
    C : ndarray, shape (3, 3, 3, 3)
        Homogeneous elastic stiffness tensor (Pa).
    eigenstrain : ndarray, shape (3, 3)
        Transformation strain tensor (dimensionless).
    Lx : float, optional
        Physical domain length along x (m).
    Ly : float, optional
        Physical domain length along y (m).

    Returns
    -------
    displacement : ndarray, shape (Nx, Ny, 3)
        Periodic displacement fluctuations (m).
    strain : ndarray, shape (Nx, Ny, 3, 3)
        Total infinitesimal strain, including macroscopic strain.
    stress : ndarray, shape (Nx, Ny, 3, 3)
        Cauchy stress tensor (Pa).

    Raises
    ------
    ValueError
        If input dimensions, values or domain lengths are invalid,
        or if either spatial grid dimension is even.
    RuntimeError
        If inverse Fourier transforms contain significant
        imaginary components.
    numpy.linalg.LinAlgError
        If an acoustic tensor is singular.

    Notes
    -----
    Assumes homogeneous, mechanically stable elastic stiffness,
    periodic fluctuations, zero macroscopic stress and spatial
    invariance along the z-direction.

    Odd-sized grids are required to avoid Nyquist-mode ambiguity.
    """

    # ========================================================
    # 1. Input validation
    # ========================================================

    theta = np.asarray(theta, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    eigenstrain = np.asarray(eigenstrain, dtype=np.float64)

    if theta.ndim != 2:
        raise ValueError("theta must be a two-dimensional field")

    if theta.size == 0:
        raise ValueError("theta must not be empty")

    if C.shape != (3, 3, 3, 3):
        raise ValueError("C must have shape (3, 3, 3, 3)")

    if eigenstrain.shape != (3, 3):
        raise ValueError("eigenstrain must have shape (3, 3)")

    if not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain finite values")

    if not np.all(np.isfinite(C)):
        raise ValueError("C must contain finite values")

    if not np.all(np.isfinite(eigenstrain)):
        raise ValueError("eigenstrain must contain finite values")

    if not np.allclose(eigenstrain, eigenstrain.T, rtol=1e-12, atol=1e-14):
        raise ValueError("eigenstrain must be symmetric")

    if not np.isfinite(Lx) or Lx <= 0.0:
        raise ValueError("Lx must be finite and positive")

    if not np.isfinite(Ly) or Ly <= 0.0:
        raise ValueError("Ly must be finite and positive")

    Nx, Ny = theta.shape

    # CORRECTION 1: Reject even-sized grids

    if Nx % 2 == 0 or Ny % 2 == 0:
        raise ValueError("Use odd-sized grids to avoid Nyquist mode ambiguity")

    # ========================================================
    # 2. Fourier transform of order parameter
    # ========================================================

    theta_hat = np.fft.fft2(theta)

    # ========================================================
    # 3. Reciprocal-space wavevectors
    # ========================================================

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)

    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)

    # ========================================================
    # 4. Transformation stress
    # ========================================================

    sigma_T = transformation_stress(C, eigenstrain)

    # ========================================================
    # 5. Allocate Fourier-space arrays
    # ========================================================

    u_hat = np.zeros((Nx, Ny, 3), dtype=np.complex128)

    strain_hat = np.zeros((Nx, Ny, 3, 3), dtype=np.complex128)

    # ========================================================
    # 6. Fourier-space mechanical equilibrium
    # ========================================================

    for i in range(Nx):
        for j in range(Ny):

            # Zero-frequency mode

            if i == 0 and j == 0:
                continue

            # CORRECTION 2: Use ky[j], not ky[i]

            k = np.array([kx[i], ky[j], 0.0], dtype=np.float64)

            k_norm = np.linalg.norm(k)

            n = k / k_norm

            # Acoustic tensor

            Gamma = acoustic_tensor(C, n)

            # Transformation stress projected along n

            q = sigma_T @ n

            # Solve Gamma @ v = q

            v = np.linalg.solve(Gamma, q)

            # Fourier displacement

            u_hat[i, j, :] = -1j * v * theta_hat[i, j] / k_norm

            u = u_hat[i, j, :]

            # Fourier strain tensor

            strain_hat[i, j, :, :] = 0.5j * (np.outer(k, u) + np.outer(u, k))

    # ========================================================
    # 7. Inverse Fourier transforms
    # ========================================================

    displacement_complex = np.fft.ifft2(u_hat, axes=(0, 1))

    strain_complex = np.fft.ifft2(strain_hat, axes=(0, 1))

    # ========================================================
    # 8. Check imaginary residuals
    # ========================================================

    displacement_scale = max(
        np.max(np.abs(displacement_complex)), np.finfo(np.float64).tiny
    )

    strain_scale = max(np.max(np.abs(strain_complex)), np.finfo(np.float64).tiny)

    tolerance = 1e-12

    if np.max(np.abs(displacement_complex.imag)) > tolerance * displacement_scale:
        raise RuntimeError("Significant imaginary displacement component")

    if np.max(np.abs(strain_complex.imag)) > tolerance * strain_scale:
        raise RuntimeError("Significant imaginary strain component")

    displacement = displacement_complex.real.copy()

    strain = strain_complex.real.copy()

    # ========================================================
    # 9. Macroscopic strain under zero macroscopic stress
    # ========================================================

    mean_theta = np.mean(theta)

    mean_strain = eigenstrain * mean_theta

    strain += mean_strain

    # ========================================================
    # 10. Local eigenstrain
    # ========================================================

    local_eigenstrain = theta[..., None, None] * eigenstrain

    # ========================================================
    # 11. Elastic strain
    # ========================================================

    elastic_strain = strain - local_eigenstrain

    # ========================================================
    # 12. Actual physical stress
    # ========================================================

    stress = np.einsum("ijkl,xykl->xyij", C, elastic_strain)

    return displacement, strain, stress


def mechanical_equilibrium_residual(stress, Lx=1.0, Ly=1.0, stress_atol=1e-4):
    """
    Calculate the dimensionless Fourier-space mechanical
    equilibrium residual.

    Parameters
    ----------
    stress : ndarray, shape (Nx, Ny, 3, 3)
        Cauchy stress field (Pa).
    Lx : float, optional
        Physical domain length along x (m).
    Ly : float, optional
        Physical domain length along y (m).
    stress_atol : float, optional
        Absolute tolerance for spatial stress fluctuations (Pa).

    Returns
    -------
    residual : float
        Dimensionless relative mechanical equilibrium residual.

    Notes
    -----
    Assumes periodic fields, odd-sized grids and spatial
    invariance along the z-direction.

    This function checks local mechanical equilibrium,
    not the macroscopic stress boundary condition.
    """

    # ========================================================
    # 1. Input validation
    # ========================================================

    stress = np.asarray(stress, dtype=np.float64)

    if stress.ndim != 4 or stress.shape[-2:] != (3, 3):
        raise ValueError("stress must have shape (Nx, Ny, 3, 3)")

    if stress.size == 0:
        raise ValueError("stress must not be empty")

    if not np.all(np.isfinite(stress)):
        raise ValueError("stress must contain finite values")

    if not np.isfinite(Lx) or Lx <= 0.0:
        raise ValueError("Lx must be finite and positive")

    if not np.isfinite(Ly) or Ly <= 0.0:
        raise ValueError("Ly must be finite and positive")

    if not np.isfinite(stress_atol) or stress_atol < 0.0:
        raise ValueError("stress_atol must be finite and nonnegative")

    Nx, Ny = stress.shape[:2]

    if Nx % 2 == 0 or Ny % 2 == 0:
        raise ValueError("Use odd-sized grids to avoid Nyquist mode ambiguity")

    # ========================================================
    # 2. Remove spatially uniform stress
    # ========================================================

    mean_stress = np.mean(stress, axis=(0, 1), keepdims=True)

    stress_fluctuation = stress - mean_stress

    # Uniform stress has zero divergence

    if np.max(np.abs(stress_fluctuation)) <= stress_atol:
        return 0.0

    # ========================================================
    # 3. Construct wavevector grid
    # ========================================================

    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)

    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)

    KX, KY = np.meshgrid(kx, ky, indexing="ij")

    KZ = np.zeros_like(KX)

    k = np.stack((KX, KY, KZ), axis=-1)

    # ========================================================
    # 4. Fourier transform of stress
    # ========================================================

    stress_hat = np.fft.fft2(stress_fluctuation, axes=(0, 1))

    # ========================================================
    # 5. Fourier-space divergence of stress
    # ========================================================

    residual_hat = 1j * np.einsum("xyj,xyij->xyi", k, stress_hat)

    # ========================================================
    # 6. Squared wavevector magnitude
    # ========================================================

    k_squared = np.sum(k**2, axis=-1)

    # ========================================================
    # 7. Calculate normalized residual
    # ========================================================

    numerator = np.sqrt(np.sum(np.abs(residual_hat) ** 2))

    denominator = np.sqrt(np.sum(k_squared[..., None, None] * np.abs(stress_hat) ** 2))

    if denominator == 0.0:
        return 0.0

    residual = numerator / denominator

    return float(residual)
