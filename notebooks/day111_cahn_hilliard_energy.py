import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import h5py
    import marimo as mo

    return h5py, mo, np, plt


@app.cell
def _(h5py):
    with h5py.File("/home/pushkar/computational_materials_learning/data/energy_history.h5", "r") as f:
        z = f["mesh/z"][:]

        x_initial = f["fields/x_initial"][:]
        x_final = f["fields/x_final"][:]

        time = f["diagnostics/time"][:]
        energy = f["diagnostics/energy"][:]
        mass = f["diagnostics/mass"][:]
        max_change = f["diagnostics/max_change"][:]
        wall_time_per_step = f["diagnostics/wall_time_per_step"][:]
        parameters =  dict(f.attrs)
    

    return energy, mass, time, x_final, x_initial, z


@app.cell
def _(energy, mass, plt, time, x_final, x_initial, z):
    fig,ax = plt.subplots(1,3,figsize=(16, 4))
    ax[0].plot(z,x_initial,'--',label='Initial')
    ax[0].plot(z,x_final,'-*',label='Final')
    ax[0].set_title('Composition Profile')
    ax[0].set_xlabel('Position')
    ax[0].set_ylabel('Composition')
    ax[0].grid('both')
    ax[0].legend()

    ax[1].plot(time,energy,'--',label='Energy')
    ax[1].set_title('Energy Profile')
    ax[1].set_xlabel('Time')
    ax[1].set_ylabel('Energy')
    ax[1].grid('both')
    ax[1].legend()

    ax[2].plot(time,mass,'--',label='Mass')
    ax[2].set_title('Mass Profile')
    ax[2].set_xlabel('Time')
    ax[2].set_ylabel('Mass')
    ax[2].grid('both')
    ax[2].legend()
    fig.tight_layout()
    fig
    return


@app.cell
def _(mo):
    mo.md(r"""
    #Interactive explicit timestep estimate

    The fourth order contribution to the Cahn-Hilliard
    equation imposes the approximate stability limit

    \[
    \Delta t_{\max} = \frac{\Delta z^4}{8M\kappa}
    \]
    where \(\Delta z = L/N\).
    """)
    return


@app.cell
def _(mo):
    grid_cells = mo.ui.dropdown(options=[32,64,128,256,512,1024],value=64,label="Number of grid cells",)
    domain_length = mo.ui.number(start=0.01,stop=10.0,step=0.01,value=1.0,label="Domain Length")
    mobility = mo.ui.number(start=0.01,stop=10.0,step=0.01,value=1.0,label="Mobility")
    gradient_coefficient = mo.ui.dropdown(options=[1e-6,1e-5,1e-4,1e-3,1e-2],
                  value=1e-4,
                  label="Gradient energy coefficient")
    mo.vstack([grid_cells,domain_length,mobility,gradient_coefficient])
    return domain_length, gradient_coefficient, grid_cells, mobility


@app.cell
def _(domain_length, gradient_coefficient, grid_cells, mobility):
    dz_estimate = domain_length.value / grid_cells.value
    dt_max_estimate = dz_estimate**4 / (8.0 * mobility.value * gradient_coefficient.value)
    return dt_max_estimate, dz_estimate


@app.cell
def _(dt_max_estimate, dz_estimate, grid_cells, mo):
    mo.md(
        f"""
        ### Stability Estimate 

        | Parameter | Value | 
        | --- | ---: |
        | Grid Cells | {grid_cells.value} | 
        | Grid Spacing | {dz_estimate:.6e} |
        | Estimated maximum timestep | {dt_max_estimate:.6e} | 
        | Timestep with safety factor 0.5 | {0.5*dt_max_estimate:.6e} |
        """
    )
    return


@app.cell
def _(
    domain_length,
    dt_max_estimate,
    gradient_coefficient,
    grid_cells,
    mobility,
    np,
    plt,
):
    resolution_values = np.array(
        [16, 32, 64, 128, 256, 512, 1024]
    )

    spacing_values = (
        domain_length.value / resolution_values
    )

    timestep_values = spacing_values**4 / (
        8.0 * mobility.value * gradient_coefficient.value
    )

    fig_stability, ax_stability = plt.subplots()

    ax_stability.loglog(
        resolution_values,
        timestep_values,
        "o-",
        label="Fourth-order stability estimate",
    )

    ax_stability.scatter(
        grid_cells.value,
        dt_max_estimate,
        marker="*",
        s=150,
        label="Selected resolution",
    )

    ax_stability.set_xlabel("Number of grid cells")
    ax_stability.set_ylabel("Estimated maximum timestep")
    ax_stability.set_title("Cahn-Hilliard explicit stability")
    ax_stability.grid(True, which="both", alpha=0.3)
    ax_stability.legend()

    fig_stability
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
