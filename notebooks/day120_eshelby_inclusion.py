import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from python.eshelby_inclusion import (isotropic_moduli,spherical_eshelby_tensor,constrained_strain,internal_stress,radial_displacement,elastic_energy_density)

    return (
        constrained_strain,
        elastic_energy_density,
        internal_stress,
        isotropic_moduli,
        mo,
        np,
        plt,
        radial_displacement,
    )


@app.cell
def _(mo):
    mo.md(r"""
    #Interactive Eshelby Inclusion Experiment

    ### Physical Assumptions

    - Infinite Three-Dimensional Isotropic Medium
    - Spherical Coherent Inclusion
    - Identical inclusion and matric elastic constants
    - Purely Dilatational Eigenstrain
    - No externally applied stress

    The constrained strain is

    $$
    A = \frac{3K}{3K+4G}\varepsilon_0
    $$

    The objective is to investigate how elastic constants and Transformation
    strain influence the mechanical response of a coherent precipitate
    """)
    return


@app.cell
def _(mo):
    E_slider = mo.ui.slider(start=50,stop=300,step=5,value=200,label="Young's Modulus(GPa)",show_value=True)
    nu_slider = mo.ui.slider(start=0.0,stop=0.49,step=0.01,value=0.3,label="Poisson's Ratio",show_value=True)
    eigenstrain_slider = mo.ui.slider(start = -2.0,stop=2.0,step=0.1,value=1.0,label="Eigenstrain(%)",show_value=True)
    radius_slider = mo.ui.slider(start=0.1,stop=5.0,step=0.1,value=1.0,label="Inclusion radius(micron)",show_value=True)
    mo.vstack([E_slider,nu_slider,eigenstrain_slider,radius_slider])
    return E_slider, eigenstrain_slider, nu_slider, radius_slider


@app.cell
def _(E_slider, eigenstrain_slider, np, nu_slider, radius_slider):
    E_value = E_slider.value * 1e9
    nu_value = nu_slider.value
    eps0_value = eigenstrain_slider.value / 100.0
    a_value = radius_slider.value * 1e-6
    eigenstrain_tensor = eps0_value*np.eye(3)
    return E_value, a_value, eigenstrain_tensor, eps0_value, nu_value


@app.cell
def _(
    E_value,
    constrained_strain,
    eigenstrain_tensor,
    elastic_energy_density,
    internal_stress,
    isotropic_moduli,
    np,
    nu_value,
):
    K_value , G_value = isotropic_moduli(E_value,nu_value)
    eps_constrained = constrained_strain(E_value,nu_value,eigenstrain_tensor)
    eps_elastic = eps_constrained - eigenstrain_tensor
    stress_tensor = internal_stress(E_value,nu_value,eigenstrain_tensor)
    energy_value = elastic_energy_density(E_value,nu_value,eigenstrain_tensor)
    A_value = np.trace(eps_constrained) / 3.0
    sigma_value = np.trace(stress_tensor) / 3.0
    return A_value, G_value, K_value, energy_value, eps_elastic, sigma_value


@app.cell
def _(A_value, G_value, K_value, energy_value, eps_elastic, mo, sigma_value):
    mo.vstack([
        mo.hstack([
            mo.stat(
                value=f"{K_value/1e9:.3f}",
                label="Bulk Modulus(GPa)"
            ),
            mo.stat(
                value=f"{G_value/1e9:.3f}",
                label="Shear Modulus(GPa)"
            )
        ]),
        mo.hstack([
            mo.stat(
                value=f"{A_value*100:.4f}",
                label="Constrained_Strain"
            ),
            mo.stat(
                value=f"{eps_elastic[0,0]*100:.4f}",
                label="Elastic Strain"
            )
        ]),
        mo.hstack([
            mo.stat(
                value=f"{sigma_value/1e6:.3f}",
                label="internal Stress(MPa)"
            ),
            mo.stat(
                value=f"{energy_value/1e6:.4f}",
                label="Total energy(MJ/m3)"
            )
        ])
    ])
    return


@app.cell
def _(A_value, eps0_value, eps_elastic, plt):
    fig_strain,ax_strain = plt.subplots(figsize=(7,4))

    strain_labels = ["Eigenstrain","Constrained Strain","Elastic Strain"]
    strain_values = [eps0_value * 100,A_value,eps_elastic[0,0]*100]
    strain_bars = ax_strain.bar(strain_labels,strain_values)
    ax_strain.bar_label(strain_bars,fmt="%.4f%%")

    ax_strain.axhline(0,color="black",linewidth=0.8)
    ax_strain.set_ylabel("Strain (%)")
    ax_strain.set_title("Strain Decomposition in Spherical Inclusion")

    ax_strain.grid(axis="y",alpha=0.3)
    fig_strain.tight_layout()

    fig_strain
    return


@app.cell
def _(A_value, a_value, np, radial_displacement):
    r_normalized = np.linspace(0.0,4.0,401)
    r_physical = r_normalized * a_value

    u_radial = radial_displacement(r_physical,a_value,A_value)
    return r_normalized, u_radial


@app.cell
def _(a_value, plt, r_normalized, u_radial):
    fig_displacement,ax_displacement = plt.subplots(figsize=(8,5))

    ax_displacement.plot(r_normalized,u_radial / a_value , linewidth=2,label="Radial Displacement")
    ax_displacement.axvline(1.0,linestyle="--",label="Coherent Interface")

    ax_displacement.axvspan(0.0,1.0,alpha=0.1,label="Inclusion Interior")

    ax_displacement.set_xlabel("Normalized Radius,r/a")

    ax_displacement.set_ylabel("Normalized Displacement,u/a")

    ax_displacement.set_title("eshelby Spherical Inclusion Displacement")

    ax_displacement.legend()

    ax_displacement.grid(True,alpha=0.3)
    fig_displacement.tight_layout()

    fig_displacement
    return


@app.cell
def _(A_value, np, r_normalized):
    eps_rr = np.zeros_like(r_normalized)

    eps_tt = np.zeros_like(r_normalized)

    inside_mask = r_normalized <= 1.0
    outside_mask = r_normalized > 1.0

    eps_rr[inside_mask] = A_value

    eps_tt[inside_mask] = A_value

    eps_rr[outside_mask] = (-2.0*A_value / r_normalized[outside_mask]**3)

    eps_tt[outside_mask] = A_value / r_normalized[outside_mask]**3

    eps_volumetric = eps_rr + 2.0*eps_tt
    return eps_rr, eps_tt, eps_volumetric


@app.cell
def _(eps_rr, eps_tt, eps_volumetric, plt, r_normalized):
    fig_radial,ax_radial = plt.subplots(figsize=(8,5))

    ax_radial.plot(r_normalized,eps_rr*100,label="Radial Strain")

    ax_radial.plot(r_normalized,eps_tt*100,label="Tangential Strain")

    ax_radial.plot(r_normalized,eps_volumetric*100,linestyle=":",label="Volumetric Strain")

    ax_radial.axvline(1.0,linestyle="--",label="Interface")

    ax_radial.set_xlabel("r/a")
    ax_radial.set_ylabel("strain (%)")

    ax_radial.legend()
    ax_radial.grid(True,alpha=0.3)

    fig_radial.tight_layout()

    fig_radial
    return


@app.cell
def _(A_value, eps0_value, mo, nu_value):
    A_analytical = ((1.0+nu_value)/(3.0*(1.0-nu_value))*eps0_value)

    verification_error = abs(A_value - A_analytical)

    mo.md(f"""
    ### analytical Verification

    | Quantity | Value | 
    | --- | ---: | 
    | Tensor based Constrained Strain | {A_value:.10e} | 
    | Scalar analytical constrained Strain | {A_analytical:.10e} | 
    | Absolute Error | {verification_error:.3e} |
    | Verification | {"PASS" if verification_error < 1e-14 else "FAIL"} |
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
