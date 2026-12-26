from math import prod


def estimate_elasticity_memory(shape):
    """
    Estimate storage for selected elastic fields

    Parameters
    ----------
    shape : tuple of int
        Two or three dimensional spatial grid

    Returns
    -------
    dict
        Individual field sizes and total storage in bytes

    Notes
    -----
        Assumes float64 real arrays and complex128 Fourier
        arrays,Temporary allocations and FFT workspace are
        excluded.
    """

    if len(shape) not in (2, 3):
        raise ValueError("Grid must be 2 or 3 dimensional")

    if any(n <= 0 for n in shape):
        raise ValueError("Grid Dimensions must be positive")

    N = prod(shape)

    memory = {
        "phase_field": N * 8,
        "stiffness": N * 81 * 8,
        "eigenstrain": N * 9 * 8,
        "strain": N * 9 * 8,
        "stress": N * 9 * 8,
        "polarization": N * 9 * 8,
        "polarization_hat": N * 9 * 16,
        "strain_hat": N * 9 * 16,
    }
    memory["total"] = sum(memory.values())

    return memory
