import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from python.microelasticity import (
        cubic_stiffness,
        elastic_kernel,
    )

    return cubic_stiffness, elastic_kernel, mo, np, plt


@app.cell
def _(mo):
    mo.md(r"""
    #Direstional Elastic Interaction Kernel
    **Homogeneous Cubic Elasticity,1% Directional eigenstrain**

    The Khachaturyan elastic Interaction kernel is defined as:
    $$
    B(\mathbf{n}) = B_0 - \mathbf{q}(\mathbf{n})^T\Gamma^{-1}(\mathbf{n}\mathbf{q}\mathbf{n})
    $$
    where $B_0 = \varepsilon^T_{ij}C_{ijkl}\varepsilon^T_{kl}$,$q_l(\mathbf{n}=\sigma^T_{kl}n_k$, and $\Gamma_{il}(\mathbf{n} = C_{ijkl}n_jn_k$

    The Zener Anisotropy Ratio is
    $$
    A_z = \frac{2C_{44}}{C_{11} - C_{12}}
    $$
    """)
    return


@app.cell
def _(mo):
    C44_slider = mo.ui.slider(
        start=20,
        stop=150,
        step=5,
        value=100,
        label="C44 (GPa)",
        show_value=True,
    )
    C44_slider

    return (C44_slider,)


@app.cell
def _(C44_slider, cubic_stiffness, elastic_kernel, np):
    C11_value = 250.0*1e9
    C12_value = 150.0*1e9
    C44_value = C44_slider.value*1e9

    C_tensor = cubic_stiffness(C11_value,C12_value,C44_value)
    eigenstrain_tensor = 0.01 * np.eye(3)
    zener_ratio = (2.0*C44_value)/(C11_value - C12_value)

    n_100 = np.array([1.0,0.0,0.0])
    n_110 = np.array([1.0,1.0,0.0])/np.sqrt(2.0)

    B_100 = elastic_kernel(C_tensor,eigenstrain_tensor,n_100)
    B_110 = elastic_kernel(C_tensor,eigenstrain_tensor,n_110)

    if np.isclose(zener_ratio,1.0):
        preferred_dir = "Isotropic (all in-plane directions equivalent)"
    elif zener_ratio > 1.0:
        preferred_dir = "[100] elastically soft direction (Minimizes B(n))"
    else:
        preferred_dir = "[110] elastically soft direction (Minimizes B(n))"

    return (
        B_100,
        B_110,
        C_tensor,
        eigenstrain_tensor,
        preferred_dir,
        zener_ratio,
    )


@app.cell
def _(B_100, B_110, mo, preferred_dir, zener_ratio):
    mo.md(f"""
    ###Elasticity Summary

    | Metric | Value |
    | --- | ---: |
    | **Zener Ration ($A_z$)** | {zener_ratio:.2f} |
    | **$B\\langle 100 \\rangle$** | {B_100 / 1e6:.2f} MJ/m3 |
    | **$B\\langle 110 \\rangle** | {B_110 / 1e6:.2f} MJ/m3 |
    | **Preferred in-plane modulation** | {preferred_dir} |
    """)
    return


@app.cell
def _(C_tensor, eigenstrain_tensor, elastic_kernel, np):
    angles = np.linspace(0.0,2.0*np.pi,361)
    kernel_values = np.array([
        elastic_kernel(C_tensor,eigenstrain_tensor,np.array([np.cos(_angle),np.sin(_angle),0.0])) for _angle in angles
    ])
    return angles, kernel_values


@app.cell
def _(angles, kernel_values, plt, zener_ratio):
    fig_polar, ax_polar = plt.subplots(figsize=(6, 6), subplot_kw={"projection": "polar"})
    ax_polar.plot(
        angles,
        kernel_values / 1e6,
        linewidth=2,
        label=f" ($A_z = {zener_ratio:.2f}$)",
    )
    ax_polar.set_title(
        "Directional Elastic Interaction Kernel $B(\\mathbf{n})$ (MJ/m³)",
        pad=20,
    )
    ax_polar.set_thetagrids(
        angles=range(0, 360, 45),
        labels=["[100]", "[110]", "[010]", "135°", "180°", "225°", "270°", "315°"],
    )


    ax_polar.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    fig_polar.tight_layout()
    fig_polar

    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
