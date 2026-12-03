import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from python.coupled_convergence import (stable_timestep,simulate,rms_error,observed_order)

    return mo, np, observed_order, plt, rms_error, simulate, stable_timestep


@app.cell
def _(mo, np, stable_timestep):
    grid_sizes = (16,32,64,128)
    N_ref = max(grid_sizes)
    final_time = 0.001

    dt_limit = stable_timestep(N_ref)

    nsteps = int(np.ceil(final_time / dt_limit))
    dt_actual = final_time / nsteps

    mo.md(f"""
    ### Simulation Parameters

    - Reference Grid : {N_ref}
    - Final Time : {final_time}
    - Actual timestep: {dt_actual:0.6e}
    - Number of timesteps: {nsteps}
    """
    )
    return N_ref, dt_limit, final_time, grid_sizes


@app.cell
def _(dt_limit, final_time, grid_sizes, simulate):
    results = {N : simulate(N,final_time,dt_limit) for N in grid_sizes}
    return (results,)


@app.cell
def _(N_ref, grid_sizes, np, results, rms_error):
    x_ref,c_ref,eta_ref,_,_ = results[N_ref]

    coarse_grids = grid_sizes[:-1]

    dx_values = np.array([1.0 / N for N in coarse_grids])

    errors_c = []
    errors_eta = []

    for N in coarse_grids:
        x,c,eta,_,_ = results[N]

        #Ensure that the grids are nested
        assert N_ref % N == 0
    
        stride = N_ref // N

        #Restrict reference fields to coarse grid coordinates
        x_restricted = x_ref[::stride]
        c_restricted = c_ref[::stride]
        eta_restricted = eta_ref[::stride]

        #Verify coincident grid coordinates
        np.testing.assert_allclose(x,x_restricted,atol=1e-14,rtol=0.0)

        #Calculate composition RMS error
        errors_c.append(rms_error(c,c_restricted))

        #Calculate order-parameter RMS error
        errors_eta.append(rms_error(eta,eta_restricted))

    #Convert lists to numpy arrays for subsequent analysis
    errors_c = np.array(errors_c)
    errors_eta = np.array(errors_eta)
    
    
    return coarse_grids, dx_values, errors_c, errors_eta


@app.cell
def _(coarse_grids, dx_values, errors_c, errors_eta, mo):
    mo.ui.table({
        "Grid Points":list(coarse_grids),
        "Grid Spacing": dx_values,
        "Composition RMS error": errors_c,
        "Order Parameter RMS Error": errors_eta}
    )
    return


@app.cell
def _(errors_c, errors_eta, mo, observed_order):
    orders_c = [observed_order(errors_c[i],errors_c[i+1]) for i in range(len(errors_c) - 1)]
    orders_eta = [observed_order(errors_eta[i],errors_eta[i+1]) for i in range(len(errors_eta)-1)]
    mo.ui.table({
        "Refinement":["16->32","32->64"],
        "Composition Order":orders_c,
        "Order Parameter Order":orders_eta
    })
    return


@app.cell
def _(grid_sizes, plt, results):
    fig_c,ax_c = plt.subplots()

    for N_size in grid_sizes:
        x_c,c_plot,_,_,_ = results[N_size]
        ax_c.plot(x_c,c_plot,label=f"N={N_size}")
    ax_c.set_xlabel("Position")
    ax_c.set_ylabel("Composition")
    ax_c.legend()
    ax_c.grid("both")

    fig_c
    return


@app.cell
def _(grid_sizes, plt, results):
    fig_eta,ax_eta = plt.subplots()

    for N_size_eta in grid_sizes:
        x_eta,_,eta_plot,_,_ = results[N_size_eta]
        ax_eta.plot(x_eta,eta_plot,label=f"N={N_size_eta}")
    ax_eta.set_xlabel("Position")
    ax_eta.set_ylabel("Order Parameter")
    ax_eta.legend()
    ax_eta.grid("both")

    fig_eta
    return


@app.cell
def _(dx_values, errors_c, errors_eta, plt):
    fig_conv,ax_conv = plt.subplots()

    ax_conv.loglog(dx_values,errors_c,"o-",label="Composition")
    ax_conv.loglog(dx_values,errors_eta,"s-",label="Order Parameter")
    ax_conv.loglog(dx_values,errors_c[0]*(dx_values / dx_values[0])**2,'--',"Secod-Order Reference")

    ax_conv.set_xlabel("Grid Spacing")
    ax_conv.set_ylabel("RMS Error")
    ax_conv.legend()
    ax_conv.grid(True,which="both")

    fig_conv
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
