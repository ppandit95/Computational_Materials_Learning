import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from python.microelasticity import cubic_stiffness
    from python.spectral_elasticity import(
        build_kernel_grid,
        elastic_driving_force,
        elastic_energy,
    )

    return (
        build_kernel_grid,
        cubic_stiffness,
        elastic_driving_force,
        elastic_energy,
        mo,
        np,
        plt,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Elastic Energy of Directional Microstructures
    Comparing two periodic sinusoidal modulations with identical mean ($\bar{\theta}=0.5$) and variance ($\operatorname{Var}(\theta) = 0.005$):
    * **$\langle 100 \rangle$ modulation:** $\theta_{100}(x, y) = 0.5 + 0.1\cos(2\pi x / L_x)$
    * **$\langle 110 \rangle$ modulation:** $\theta_{110}(x, y) = 0.5 + 0.1\cos[2\pi (x / L_x + y / L_y)]$
    """)
    return


@app.cell
def _(mo):
    C44_slider = mo.ui.slider(
        start=25,
        stop=100,
        step=5,
        value=100,
        label="$C_{44} (GPa)$",
        show_value=True,
    )
    view_selector = mo.ui.radio(
        options = ["Order Parameter","Elastic Driving Force"],
        value = "Order Parameter",
        label="Field to display",
    )
    mo.hstack([C44_slider,view_selector],justify="start",gap=2)
    return C44_slider, view_selector


@app.cell
def _(np):
    N = 32
    x = np.arange(N) / N
    y = np.arange(N) / N
    X,Y = np.meshgrid(x,y,indexing="ij")

    theta100 = 0.5 + 0.1 * np.cos(2.0*np.pi*X)
    theta110 = 0.5 + 0.1 * np.cos(2.0*np.pi*(X+Y))
    return N, theta100, theta110


@app.cell
def _(
    C44_slider,
    N,
    build_kernel_grid,
    cubic_stiffness,
    elastic_driving_force,
    elastic_energy,
    np,
    theta100,
    theta110,
):
    C11 = 250e9
    C12 = 150e9
    C44 = C44_slider.value * 1e9
    eps0 = 0.01

    C = cubic_stiffness(C11,C12,C44)
    eigenstrain = eps0 * np.eye(3)
    B = build_kernel_grid(C,eigenstrain,N,N,Lx=1.0,Ly=1.0)

    e100_kj = elastic_energy(theta100,B) / 1e3
    e110_kj = elastic_energy(theta110,B) / 1e3

    mu100_mj = elastic_driving_force(theta100,B) / 1e6
    mu110_mj = elastic_driving_force(theta110,B) / 1e6

    zener_ratio = (2.0*C44) / (C11 - C12)

    if np.isclose(e100_kj,e110_kj,rtol=1e-6):
        lower_dir = "Equal(Isotropic : A_z = 1.0)"
    elif e100_kj  < e110_kj : 
        lower_dir = "<100> modulation (elastically soft)"
    else:
        lower_dir = "<110> modulation (elastically soft)"
    return e100_kj, e110_kj, lower_dir, mu100_mj, mu110_mj, zener_ratio


@app.cell
def _(e100_kj, e110_kj, lower_dir, mo, zener_ratio):
    mo.hstack([
        mo.stat(
            label="Zener Anisotropy Ratio (A_z)",
            value = f"{zener_ratio : .2f}"
        ),
        mo.stat(
            label="Energy <100>",
            value = f"{e100_kj:.3f} $KJ/m^3$",
        ),
        mo.stat(
            label="Energy <110>",
            value = f"{e110_kj:.3f} $KJ/m^3$",
        ),
        mo.stat(
            label="Lower Energy Modulation",
            value=lower_dir
        )
    
    ],widths="equal")
    return


@app.cell
def _(mu100_mj, mu110_mj, np, plt, theta100, theta110, view_selector):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2), constrained_layout=True)

    if view_selector.value == "Order Parameter":
        f1, f2 = theta100, theta110
        vmin, vmax = 0.4, 0.6
        cbar_label = r"Order parameter $\theta$"
        cmap = "viridis"
    else:
        f1, f2 = mu100_mj, mu110_mj
        lim = max(np.max(np.abs(f1)), np.max(np.abs(f2)))
        vmin, vmax = -lim, lim
        cbar_label = r"Elastic driving force $\mu_{\mathrm{el}}$ (MJ/m³)"
        cmap = "RdBu_r"

    im0 = axes[0].imshow(
        f1.T, origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax, cmap=cmap
        )
    axes[0].set_title(r"$\langle 100 \rangle$ Modulation: $\cos(2\pi x/L_x)$")
    axes[0].set_xlabel(r"$x / L_x$")
    axes[0].set_ylabel(r"$y / L_y$")

    im1 = axes[1].imshow(
        f2.T, origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax, cmap=cmap
        )
    axes[1].set_title(r"$\langle 110 \rangle$ Modulation: $\cos[2\pi(x/L_x + y/L_y)]$")
    axes[1].set_xlabel(r"$x / L_x$")
    axes[1].set_ylabel(r"$y / L_y$")

    fig.colorbar(im1, ax=axes, label=cbar_label, shrink=0.9)
    fig
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
