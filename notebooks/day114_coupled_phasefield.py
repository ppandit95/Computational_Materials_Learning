import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import numpy as np
    from python.coupled_phasefield_1d import (coupled_step,total_energy)

    return coupled_step, np, total_energy


@app.cell
def _():
    L,N,A,c_alpha,c_beta,W,M,L_eta,kappa_c,kappa_eta,dt,Nsteps = 1.0,64,1.0,0.2,0.8,0.1,1.0,1.0,1e-4,1e-4,1e-5,1000
    return (
        A,
        L,
        L_eta,
        M,
        N,
        Nsteps,
        W,
        c_alpha,
        c_beta,
        dt,
        kappa_c,
        kappa_eta,
    )


@app.cell
def _(L, N, np):
    dx = L / N
    x = np.arange(N)*dx
    c_initial = np.full(N,0.5)
    eta_initial = 0.5+0.1*np.cos(2.0*np.pi*x)
    return c_initial, dx, eta_initial, x


@app.cell
def _(
    A,
    Nsteps,
    W,
    c_alpha,
    c_beta,
    c_initial,
    dx,
    eta_initial,
    kappa_c,
    kappa_eta,
    np,
    total_energy,
):
    mass = np.zeros(Nsteps+1)
    energy = np.zeros(Nsteps+1)

    c = c_initial.copy()
    eta = eta_initial.copy()
    energy[0] = total_energy(c,eta,dx,kappa_c,kappa_eta,A,c_alpha,c_beta,W)
    mass[0] = dx*np.sum(c)

    return


@app.cell
def _(
    A,
    L_eta,
    M,
    Nsteps,
    W,
    c_alpha,
    c_beta,
    c_initial,
    coupled_step,
    dt,
    dx,
    eta_initial,
    kappa_c,
    kappa_eta,
    np,
    total_energy,
):
    def _():
        c = c_initial.copy()
        eta = eta_initial.copy()

        mass = np.zeros(Nsteps + 1)
        energy = np.zeros(Nsteps + 1)

        mass[0] = dx * np.sum(c)

        energy[0] = total_energy(
            c, eta, dx, kappa_c, kappa_eta,
            A, c_alpha, c_beta, W
        )

        for i in range(1, Nsteps + 1):

            c_new, eta_new = coupled_step(
                c, eta, dx, dt, M, L_eta,
                kappa_c, kappa_eta,
                A, c_alpha, c_beta, W
            )

            c = c_new
            eta = eta_new

            mass[i] = dx * np.sum(c)

            energy[i] = total_energy(
                c, eta, dx, kappa_c, kappa_eta,
                A, c_alpha, c_beta, W
            )

        return c, eta, mass, energy


    c_final, eta_final, mass_history, energy_history = _()
    return c_final, energy_history, eta_final, mass_history


@app.cell
def _(
    A,
    L_eta,
    M,
    Nsteps,
    W,
    c_alpha,
    c_beta,
    c_initial,
    coupled_step,
    dt,
    dx,
    eta_initial,
    kappa_c,
    kappa_eta,
    np,
    total_energy,
):
    def _():
        c = c_initial.copy()
        eta = eta_initial.copy()

        mass = np.zeros(Nsteps + 1)
        energy = np.zeros(Nsteps + 1)

        mass[0] = dx * np.sum(c)

        energy[0] = total_energy(
            c, eta, dx, kappa_c, kappa_eta,
            A, c_alpha, c_beta, W
        )

        for i in range(1, Nsteps + 1):

            c_new, eta_new = coupled_step(
                c, eta, dx, dt, M, L_eta,
                kappa_c, kappa_eta,
                A, c_alpha, c_beta, W
            )

            c = c_new
            eta = eta_new

            mass[i] = dx * np.sum(c)

            energy[i] = total_energy(
                c, eta, dx, kappa_c, kappa_eta,
                A, c_alpha, c_beta, W
            )

        return c, eta, mass, energy


    c_final, eta_final, mass_history, energy_history = _()
    return c_final, energy_history, eta_final, mass_history


@app.cell
def _(Nsteps, dt, energy_history, mass_history, np):
    simulation_time = np.arange(Nsteps + 1) * dt

    max_mass_error = np.max(
        np.abs(mass_history - mass_history[0])
    )

    max_energy_increase = max(
        0.0, np.max(np.diff(energy_history))
    )

    energy_reduction = (
        (energy_history[0] - energy_history[-1])
        / energy_history[0]
    ) * 100.0

    print(f"Initial mass: {mass_history[0]:.12f}")
    print(f"Final mass: {mass_history[-1]:.12f}")
    print(f"Maximum mass error: {max_mass_error:.6e}")

    print(f"Initial energy: {energy_history[0]:.12e}")
    print(f"Final energy: {energy_history[-1]:.12e}")
    print(f"Maximum energy increase: {max_energy_increase:.6e}")
    print(f"Energy reduction: {energy_reduction:.4f}%")

    print(f"Final simulation time: {simulation_time[-1]:.6f}")
    return


@app.cell
def _():
    import matplotlib.pyplot as plt

    return (plt,)


@app.cell
def _(c_final, c_initial, eta_final, eta_initial, plt, x):
    fig_fields, ax_fields = plt.subplots(figsize=(9, 5))

    ax_fields.plot(x, c_initial, "--", label="Initial composition")
    ax_fields.plot(x, c_final, label="Final composition")

    ax_fields.plot(x, eta_initial, "--", label="Initial order parameter")
    ax_fields.plot(x, eta_final, label="Final order parameter")

    ax_fields.set_xlabel("Position")
    ax_fields.set_ylabel("Field value")
    ax_fields.set_title("Coupled CH-AC evolution")
    ax_fields.legend()
    ax_fields.grid(alpha=0.3)

    fig_fields
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
