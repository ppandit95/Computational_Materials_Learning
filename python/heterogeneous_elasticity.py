import numpy as np

from python.microelasticity import acoustic_tensor

from python.spectral_elasticity import mechanical_equilibrium_residual


def interpolate_stiffness(theta, C_matrix, C_precipitate):
    """
    Construct a spatially varying elastic stiffness tensor

    Parameters
    ----------
    theta : ndarray , shape (Nx,Ny)
        Interpolation function which depends on phase field
        variable with values between 0 and 1.
    C_matrix : ndarray , shape(3,3,3,3)
        Matrix stiffness tensor (Pa)
    C_precipitate : ndarray , shape (3,3,3,3)
        Precipitate stiffness tensor (Pa)

    Returns
    -------
    ndarray ,shape (Nx,Ny,3,3,3,3)
        Local elastic stiffness tensor (Pa)

    Raises
    ------
    ValueError
        If Input shapes or interpolation values are invalid.
    """

    theta = np.asarray(theta, dtype=np.float64)
    C_matrix = np.asarray(C_matrix, dtype=np.float64)
    C_precipitate = np.asarray(C_precipitate, dtype=np.float64)

    if (
        theta.ndim != 2
        or not np.all(np.isfinite(theta))
        or np.any((theta < 0.0) | (theta > 1.0))
        or theta.size == 0
    ):
        raise ValueError("interpolation function is invalid.")

    if C_matrix.shape != (3, 3, 3, 3) or not np.all(np.isfinite(C_matrix)):
        raise ValueError("C_matrix is incompatible")
    if C_precipitate.shape != (3, 3, 3, 3) or not np.all(np.isfinite(C_precipitate)):
        raise ValueError("C_precipitate is incompatible")
    delta_C = C_precipitate - C_matrix
    w = theta[..., None, None, None, None]
    return C_matrix + w * delta_C


def heterogeneous_stress(C_field, strain, eigenstrain):
    """
    Calculate Local Physical Stress (Pa)

    Parameters
    ----------
    C_field : ndarray , shape (...,3,3,3,3)
        Local elastic stiffness tensor (Pa)
    strain : ndarray , shape (...,3,3)
        Total strain tensor (dimensionless)
    eigenstrain : ndarray , shape (...,3,3)
        Stress free transformation strain / eigenstrain tensor(dimensionless)

    Returns
    -------
    stress : ndarray , shape (...,3,3)
        Local physical Cauchy Stress Tensor (Pa)
    """
    C_field = np.asarray(C_field, dtype=np.float64)
    strain = np.asarray(strain, dtype=np.float64)
    eigenstrain = np.asarray(eigenstrain, dtype=np.float64)

    elastic_strain = strain - eigenstrain
    stress = np.einsum("...ijkl,...kl->...ij", C_field, elastic_strain, optimize=True)
    return stress


def polarization_stress(C_field, C_ref, strain, eigenstrain):
    """
    Calculate Local Polarization Stress (Pa)

    Parameters
    ----------
    C_field : ndarray , shape (...,3,3,3,3)
        Local elastic stiffness tensor (Pa)
    C_ref : ndarray , shape (...,3,3,3,3)
        Reference homogeneous elastic stiffness Tensor (Pa)
    strain : ndarray , shape (...,3,3)
        Total strain tensor (dimensionless)
    eigenstrain : ndarray, shape (...,3,3)
        stress - free transformation strain tensor (dimensionless)

    Returns
    -------
    ndarray , shape (...,3,3)
        Local Polarization Stress Tensor (Pa)
    """
    C_field = np.asarray(C_field, dtype=np.float64)
    C_ref = np.asarray(C_ref, dtype=np.float64)
    strain = np.asarray(strain, dtype=np.float64)
    eigenstrain = np.asarray(eigenstrain, dtype=np.float64)

    delta_C = C_field - C_ref

    stiffness_contrast_stress = np.einsum(
        "xyijkl,xykl->xyij", delta_C, strain, optimize=True
    )
    transformation_stress = np.einsum(
        "xyijkl,xykl->xyij", C_field, eigenstrain, optimize=True
    )

    return stiffness_contrast_stress - transformation_stress


def reference_strain_mode(C_ref, tau_hat, k):
    """
    Compute a nonzero Fourier strain mode

    Parmeters
    ---------
    C_ref : ndarray , shape (3,3,3,3)
        homogeneous reference stiffness
    tau_hat : ndarray , shape (3,3)
        Complex Fourier Polarization stress (Pa)
    k : ndarray , shape (3,)
        Wavevector (1/m)

    Returns
    -------
    ndarray , shape (3,3)
        Complex Fourier strain mode (dimensionless)

    Notes
    -----
    The zero wavevector is excluded because
    the macroscopic strain must be determined separately.
    """
    C_ref = np.asarray(C_ref, dtype=np.float64)
    tau_hat = np.asarray(tau_hat, dtype=np.complex128)
    k = np.asarray(k, dtype=np.float64)

    if C_ref.shape != (3, 3, 3, 3):
        raise ValueError(f"Expected C_ref shape (3,3,3,3),got {C_ref.shape}")
    if tau_hat.shape != (3, 3):
        raise ValueError(f"Expected tau_hat shape (3,3),got {tau_hat.shape}.")
    if k.shape != (3,):
        raise ValueError(f"Expected k shape (3,) , got {k.shape}.")

    if not (
        np.all(np.isfinite(C_ref))
        and np.all(np.isfinite(tau_hat))
        and np.all(np.isfinite(k))
    ):
        raise ValueError(
            "Inputs C_ref,tau_hat, and k must contain only finite values ."
        )

    k_norm = np.linalg.norm(k)

    if k_norm == 0.0:
        raise ValueError("Zero Wavevector is not supported")

    n = k / k_norm

    Gamma = acoustic_tensor(C_ref, n)

    q = tau_hat @ n

    v = np.linalg.solve(Gamma, q)

    u_hat = 1j * v / k_norm

    grad_u_hat = 1j * np.outer(u_hat, k)
    strain_hat = 0.5 * (grad_u_hat + grad_u_hat.T)

    return strain_hat


def macroscopic_strain(C_ref, tau_mean):
    """
    Calculate macroscopic strain under zero mean stress

    Parameters
    ----------
    C_ref : ndarray , shape (3,3,3,3)
        Reference stiffness Tensor (Pa)
    tau_mean : ndarray , shape (3,3)
        Mean ploarization stress (Pa)

    Returns
    -------
    ndarray , shape (3,3)
        Symmetric Macroscopic strain tensor
    """
    pairs = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]

    C_voigt = np.array([[C_ref[i, j, k, l] for k, l in pairs] for i, j in pairs])

    tau_voigt = np.array([tau_mean[i, j] for i, j in pairs])
    e = np.linalg.solve(C_voigt, -tau_voigt)

    return np.array(
        [
            [e[0], e[5] / 2, e[4] / 2],
            [e[5] / 2, e[1], e[3] / 2],
            [e[4] / 2, e[3] / 2, e[2]],
        ]
    )


def periodic_strain_from_polarization(C_ref, tau, Lx, Ly):
    """
    Reconstruct zero-mean periodic strain.

    Parameters
    ----------
    C_ref : ndarray, shape (3, 3, 3, 3)
        Reference stiffness (Pa).
    tau : ndarray, shape (Nx, Ny, 3, 3)
        Polarization stress field (Pa).
    Lx, Ly : float
        Periodic domain dimensions (m).

    Returns
    -------
    ndarray, shape (Nx, Ny, 3, 3)
        Zero-mean periodic strain.
    """
    Nx, Ny = tau.shape[:2]

    if Nx % 2 == 0 or Ny % 2 == 0:
        raise ValueError("Use odd grid dimensions.")

    kx = 2 * np.pi * np.fft.fftfreq(Nx, d=Lx / Nx)

    ky = 2 * np.pi * np.fft.fftfreq(Ny, d=Ly / Ny)

    tau_hat = np.fft.fft2(tau, axes=(0, 1))

    strain_hat = np.zeros_like(tau_hat)

    for i in range(Nx):
        for j in range(Ny):

            if i == 0 and j == 0:
                continue

            k = np.array([kx[i], ky[j], 0.0])

            strain_hat[i, j] = reference_strain_mode(C_ref, tau_hat[i, j], k)

    strain_complex = np.fft.ifft2(strain_hat, axes=(0, 1))

    scale = max(np.max(np.abs(strain_complex)), np.finfo(float).tiny)

    if np.max(np.abs(strain_complex.imag)) > 1e-12 * scale:
        raise RuntimeError("Unexpected imaginary strain component.")

    return strain_complex.real.copy()


def solve_heterogeneous_elasticity(
    C_field, C_ref, eigenstrain, Lx, Ly, max_iter=100, tol=1e-8
):
    """
    Solve periodic heterogeneous linear elasticity
    under zero macroscopic stress.

    Returns
    -------
    strain : ndarray
        Converged total strain field.
    stress : ndarray
        Converged physical stress field (Pa).
    history : list of dict
        Iteration convergence diagnostics.

    Raises
    ------
    RuntimeError
        If the iteration fails to converge.
    """
    strain = np.broadcast_to(
        np.mean(eigenstrain, axis=(0, 1)), eigenstrain.shape
    ).copy()

    history = []

    C_scale = np.max(np.abs(C_field))

    strain_scale = max(np.max(np.abs(eigenstrain)), 1e-15)

    stress_scale = C_scale * strain_scale

    for iteration in range(max_iter):

        tau = polarization_stress(C_field, C_ref, strain, eigenstrain)

        mean_strain = macroscopic_strain(C_ref, np.mean(tau, axis=(0, 1)))

        periodic_strain = periodic_strain_from_polarization(C_ref, tau, Lx, Ly)

        strain_new = mean_strain + periodic_strain

        stress = heterogeneous_stress(C_field, strain_new, eigenstrain)

        strain_error = np.linalg.norm(strain_new - strain) / max(
            np.linalg.norm(strain_new), 1e-15
        )

        equilibrium_error = mechanical_equilibrium_residual(stress, Lx, Ly)

        macro_error = np.linalg.norm(np.mean(stress, axis=(0, 1))) / stress_scale

        history.append(
            {
                "iteration": iteration + 1,
                "strain_error": strain_error,
                "equilibrium_error": equilibrium_error,
                "macro_error": macro_error,
            }
        )

        strain = strain_new

        if max(strain_error, equilibrium_error, macro_error) < tol:
            return strain, stress, history

    raise RuntimeError("Heterogeneous elasticity did not converge.")


def solve_heterogeneous_elasticity(
    C_field, C_ref, eigenstrain, Lx, Ly, max_iter=100, tol=1e-8, omega=1.0
):
    """
    Solve periodic heterogeneous linear elasticity
    under zero macroscopic stress.

    Returns
    -------
    strain : ndarray
        Converged total strain field.
    stress : ndarray
        Converged physical stress field (Pa).
    history : list of dict
        Iteration convergence diagnostics.

    Raises
    ------
    RuntimeError
        If the iteration fails to converge.
    ValueError
        If relaxation parameter omega is not finite or between 0 and 1
    """
    if not np.isfinite(omega) or not 0.0 < omega <= 1.0:
        raise ValueError("omega must be finite and in (0, 1].")
    strain = np.broadcast_to(
        np.mean(eigenstrain, axis=(0, 1)), eigenstrain.shape
    ).copy()

    history = []

    C_scale = np.max(np.abs(C_field))

    strain_scale = max(np.max(np.abs(eigenstrain)), 1e-15)

    stress_scale = C_scale * strain_scale

    for iteration in range(max_iter):

        tau = polarization_stress(C_field, C_ref, strain, eigenstrain)

        mean_strain = macroscopic_strain(C_ref, np.mean(tau, axis=(0, 1)))

        periodic_strain = periodic_strain_from_polarization(C_ref, tau, Lx, Ly)

        strain_trial = mean_strain + periodic_strain

        strain_new = (1.0 - omega) * strain + omega * strain_trial

        stress = heterogeneous_stress(C_field, strain_new, eigenstrain)

        strain_error = np.linalg.norm(strain_new - strain) / max(
            np.linalg.norm(strain_new), 1e-15
        )

        fixed_point_error = np.linalg.norm(strain_trial - strain) / max(
            np.linalg.norm(strain_trial), 1e-15
        )

        equilibrium_error = mechanical_equilibrium_residual(stress, Lx, Ly)

        macro_error = np.linalg.norm(np.mean(stress, axis=(0, 1))) / stress_scale

        history.append(
            {
                "iteration": iteration + 1,
                "strain_error": strain_error,
                "equilibrium_error": equilibrium_error,
                "macro_error": macro_error,
                "fixed_point_error": fixed_point_error,
                "omega": omega,
            }
        )

        strain = strain_new

        if max(fixed_point_error, equilibrium_error, macro_error) < tol:
            return strain, stress, history

    raise RuntimeError("Heterogeneous elasticity did not converge.")
