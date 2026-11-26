import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    import h5py

    return h5py, plt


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
def _():
    return


if __name__ == "__main__":
    app.run()
