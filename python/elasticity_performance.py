import numpy as np
from time import perf_counter

from python.microelasticity import cubic_stiffness

from python.heterogeneous_elasticity import (
    interpolate_stiffness,
    solve_heterogeneous_elasticity,
)


def benchmark_elasticity(
    ratio=1.5, reference="midpoint", omega=1.0, Nx=17, Ny=19, tol=1e-8, max_iter=100
):
    """
    Benchmark heterogeneous spectral elasticity.

    Parameters
    ----------
    ratio : float
        Precipitate-to-matrix stiffness ratio.
    reference : str
        Matrix, midpoint or precipitate reference.
    omega : float
        Relaxation parameter.
    Nx, Ny : int
        Odd grid dimensions.
    tol : float
        Convergence tolerance.
    max_iter : int
        Maximum iteration count.

    Returns
    -------
    dict
        Convergence status, iteration count,
        elapsed solver time and residual history.
    """

    Lx = Ly = 1e-6

    x = np.arange(Nx) / Nx
    y = np.arange(Ny) / Ny

    X, Y = np.meshgrid(x, y, indexing="ij")

    theta = 0.5 + 0.4 * np.cos(2 * np.pi * X) * np.cos(2 * np.pi * Y)

    C_matrix = cubic_stiffness(250e9, 150e9, 100e9)

    C_precipitate = ratio * C_matrix

    references = {
        "matrix": C_matrix,
        "midpoint": (C_matrix + C_precipitate) / 2,
        "precipitate": C_precipitate,
    }

    C_ref = references[reference]

    C_field = interpolate_stiffness(theta, C_matrix, C_precipitate)

    eigenstrain = theta[..., None, None] * 0.01 * np.eye(3)

    start = perf_counter()

    try:
        strain, stress, history = solve_heterogeneous_elasticity(
            C_field, C_ref, eigenstrain, Lx, Ly, omega=omega, tol=tol, max_iter=max_iter
        )

        elapsed = perf_counter() - start

        return {
            "ratio": ratio,
            "reference": reference,
            "omega": omega,
            "converged": True,
            "iterations": len(history),
            "elapsed_s": elapsed,
            "history": history,
            "strain": strain,
            "stress": stress,
        }

    except RuntimeError as exc:

        if str(exc) != ("Heterogeneous elasticity did not converge."):
            raise

        return {
            "ratio": ratio,
            "reference": reference,
            "omega": omega,
            "converged": False,
            "iterations": None,
            "elapsed_s": perf_counter() - start,
            "history": [],
            "strain": None,
            "stress": None,
        }
