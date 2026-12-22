import numpy as np

from python.microelasticity import acoustic_tensor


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
