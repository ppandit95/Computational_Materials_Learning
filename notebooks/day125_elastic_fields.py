import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    from python.microelasticity import cubic_stiffness

    from python.spectral_elasticity import (
        reconstruct_elastic_fields,
        build_kernel_grid,
        elastic_energy,
        mechanical_equilibrium_residual
    )


    return (
        build_kernel_grid,
        cubic_stiffness,
        elastic_energy,
        mechanical_equilibrium_residual,
        mo,
        np,
        plt,
        reconstruct_elastic_fields,
    )


@app.cell
def _(mo):
    amplitude = mo.ui.slider(
        start=0.01,
        stop=0.4,
        step=0.01,
        value=0.1,
        label="Order Parameter Amplitude"
    )

    eps0 = mo.ui.slider(
        start=0.001,
        stop=0.02,
        step=0.001,
        value=0.01,
        label="Transformation strain"
    )

    mo.vstack([amplitude,eps0])
    return amplitude, eps0


@app.cell
def _(amplitude, cubic_stiffness, eps0, np, reconstruct_elastic_fields):
    E = 200e9
    nu = 0.3

    G = E / (2*(1+nu))

    lam = E*nu / ((1+nu) * (1-2*nu))

    C = cubic_stiffness(lam+2*G,lam,G)

    Nx = Ny = 33
    Lx = Ly = 1e-6

    x = np.arange(Nx) * Lx/Nx
    y = np.arange(Ny) * Ly/Ny

    X,Y = np.meshgrid(x,y,indexing="ij")

    eigenstrain = eps0.value * np.eye(3)

    k = 2 * np.pi / Lx

    theta = 0.5 + amplitude.value*np.cos(k*X)

    displacement,strain,stress = reconstruct_elastic_fields(theta,C,eigenstrain,Lx,Ly)
    return (
        C,
        E,
        Lx,
        Ly,
        Nx,
        Ny,
        displacement,
        eigenstrain,
        k,
        nu,
        strain,
        stress,
        theta,
        x,
    )


@app.cell
def _(E, amplitude, eps0, k, np, nu, x):
    A_strain = (
        (1 + nu) / (1 - nu)
        * eps0.value
        * amplitude.value
    )

    A_stress = (
        -E / (1 - nu)
        * eps0.value
        * amplitude.value
    )

    u_exact = A_strain / k * np.sin(k * x)

    strain_exact = (
        0.5 * eps0.value
        + A_strain * np.cos(k * x)
    )

    stress_exact = A_stress * np.cos(k * x)
    return strain_exact, stress_exact, u_exact


@app.cell
def _(
    Lx,
    displacement,
    plt,
    strain,
    strain_exact,
    stress,
    stress_exact,
    u_exact,
    x,
):
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 7)
    )

    axes[0, 0].plot(
        x / Lx, displacement[:, 0, 0] * 1e9,
        label="Numerical"
    )

    axes[0, 0].plot(
        x / Lx, u_exact * 1e9,
        "--", label="Analytical"
    )

    axes[0, 0].set_ylabel("Displacement (nm)")

    axes[0, 1].plot(
        x / Lx, strain[:, 0, 0]
    )

    axes[0, 1].plot(
        x / Lx, strain_exact, "--"
    )

    axes[0, 1].set_ylabel("Total strain")

    axes[1, 0].plot(
        x / Lx, stress[:, 0, 0, 0] / 1e6
    )

    axes[1, 0].set_ylabel("Longitudinal stress (MPa)")

    axes[1, 1].plot(
        x / Lx, stress[:, 0, 1, 1] / 1e6
    )

    axes[1, 1].plot(
        x / Lx, stress_exact / 1e6, "--"
    )

    axes[1, 1].set_ylabel("Transverse stress (MPa)")

    for _ax in axes.flat:
        _ax.set_xlabel("x/L")
        _ax.grid(alpha=0.3)

    axes[0, 0].legend()

    fig.tight_layout()
    fig
    return


@app.cell
def _(
    C,
    E,
    Lx,
    Ly,
    Nx,
    Ny,
    amplitude,
    build_kernel_grid,
    eigenstrain,
    elastic_energy,
    eps0,
    mechanical_equilibrium_residual,
    mo,
    np,
    nu,
    strain,
    stress,
    theta,
):
    elastic_strain = (
        strain - theta[...,None,None] * eigenstrain
    )
    energy_real = 0.5 * np.mean(np.einsum("xyij,xyij->xy",stress,elastic_strain))
    B = build_kernel_grid(C,eigenstrain,Nx,Ny,Lx,Ly)

    energy_fourier = elastic_energy(theta,B)

    energy_exact = (
        E*amplitude.value**2 * eps0.value**2
        / (2*(1-nu))
    )

    residual = mechanical_equilibrium_residual(stress,Lx,Ly)

    mo.md(f"""
    ### Scientific verification

    | Quantity | Result |
    |---|---:|
    | Real-space energy | {energy_real:.6f} J/m³ |
    | Fourier energy | {energy_fourier:.6f} J/m³ |
    | Analytical energy | {energy_exact:.6f} J/m³ |
    | Equilibrium residual | {residual:.6e} |
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
