import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    from python.elasticity_performance import benchmark_elasticity

    return benchmark_elasticity, mo, np, plt


@app.cell
def _(mo):
    ratio_slider = mo.ui.slider(
        start=0.5,
        stop=4.0,
        step=0.25,
        value=1.5,
        label="Stiffness contrast",
        show_value=True
    )

    omega_slider = mo.ui.slider(
        start=0.1,
        stop=1.0,
        step=0.1,
        value=1.0,
        label="Relaxation parameter",
        show_value=True
    )

    reference_selector = mo.ui.dropdown(
        options=[
            "matrix",
            "midpoint",
            "precipitate"
        ],
        value="midpoint",
        label="Reference stiffness"
    )

    controls = mo.ui.batch(
        mo.md("""
        {ratio}

        {omega}

        {reference}
        """),
        {
            "ratio": ratio_slider,
            "omega": omega_slider,
            "reference": reference_selector
        }
    ).form(
        submit_button_label="Run benchmark"
    )

    controls
    return controls, omega_slider, ratio_slider, reference_selector


@app.cell
def _(
    benchmark_elasticity,
    controls,
    omega_slider,
    ratio_slider,
    reference_selector,
):
    parameters = (
        controls.value
        if controls.value is not None
        else {
            "ratio": 1.5,
            "reference": "midpoint",
            "omega": 1.0
        }
    )

    result = benchmark_elasticity(
        ratio=ratio_slider.value,
        reference=reference_selector.value,
        omega=omega_slider.value
    )
    return (result,)


@app.cell
def _(controls, mo):
    mo.md(f"Submitted parameters: {controls.value}")
    return


@app.cell
def _(mo, result):
    mo.md(f"""
    ## Solver performance

    | Quantity | Result |
    |---|---:|
    | Stiffness contrast | {result["ratio"]:.2f} |
    | Reference stiffness | {result["reference"]} |
    | Relaxation | {result["omega"]:.2f} |
    | Converged | {result["converged"]} |
    | Iterations | {result["iterations"]} |
    | Solver time (s) | {result["elapsed_s"]:.4f} |
    """)
    return


@app.cell
def _(mo, np, plt, result):
    mo.stop(
        not result["converged"],
        mo.md("Solver did not converge.")
    )

    history = result["history"]

    fig, ax = plt.subplots(
        figsize=(9, 5)
    )

    for key, label in [
        ("fixed_point_error", "Fixed-point residual"),
        ("equilibrium_error", "Mechanical equilibrium"),
        ("macro_error", "Macroscopic stress")
    ]:

        values = np.array([
            entry[key] for entry in history
        ])

        ax.semilogy(
            np.arange(1, len(values) + 1),
            np.maximum(values, 1e-16),
            marker="o",
            markersize=3,
            label=label
        )

    ax.axhline(
        1e-8,
        linestyle="--",
        label="Target tolerance"
    )

    ax.set_xlabel("Iteration")
    ax.set_ylabel("Normalized residual")
    ax.set_title("Heterogeneous elasticity convergence")

    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig
    return


@app.cell
def _(plt, result):
    fig_fields, axes = plt.subplots(
        1, 3,
        figsize=(13, 4)
    )

    fields = [
        (
            result["strain"][..., 0, 0] * 100,
            "Longitudinal strain (%)"
        ),
        (
            result["stress"][..., 0, 0] / 1e6,
            "Longitudinal stress (MPa)"
        ),
        (
            result["stress"][..., 1, 1] / 1e6,
            "Transverse stress (MPa)"
        )
    ]

    for axis, (field, title) in zip(axes, fields):

        image = axis.imshow(
            field.T,
            origin="lower",
            cmap="coolwarm",
            extent=[0, 1, 0, 1]
        )

        axis.set_title(title)
        axis.set_xlabel("x (µm)")
        axis.set_ylabel("y (µm)")

        fig_fields.colorbar(
            image,
            ax=axis
        )

    fig_fields.tight_layout()

    fig_fields
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
