import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    import matplotlib.pyplot as plt
    from python.cahn_hilliard_solver import ch_step

    return ch_step, np, plt


@app.cell
def _(ch_step, np):
    n = 64
    dz = 1.0 / n
    dt = 0.005
    A = 1.0
    x_alpha = 0.2
    x_beta = 0.8
    kappa = 0.1
    M = 1.0

    z = (np.arange(n) + 0.5) * dz
    x = 0.4 + 0.01 * np.cos(2 * np.pi * z)

    x_new = ch_step(x, dz, dt, A, x_alpha, x_beta, kappa, M)
    return dz, x, x_new, z


@app.cell
def _(plt, x, x_new, z):
    fig,ax = plt.subplots()

    ax.plot(z,x,'-*',label="Initial Profile")
    ax.plot(z,x_new,label="Final Profile")
    ax.set_xlabel("Position")
    ax.set_ylabel("Mole Fraction")
    ax.grid("both")
    ax.legend()
    fig
    return


@app.cell
def _(dz, np, x, x_new):
    mass0 = dz * np.sum(x)
    mass1 = dz * np.sum(x_new)
    print(mass1 - mass0)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
