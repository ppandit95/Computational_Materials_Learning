import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt

    return mo, pd, plt


@app.cell
def _(mo):
    mo.md("""
    #MPI Diffusion Performance

    Compare blocking and non-blocking halo exchange
    using median maximum-rank execution times
    """)
    return


@app.cell
def _(pd):
    df = pd.read_csv("data/day139_benchmark.csv")
    assert (df["time_s"] > 0).all()
    assert (df["max_error"] <= 1e-10).all()
    assert (df["relative_mass_error"] <= 1e-10).all()
    summary = (
        df.groupby(["N","ranks","mode"])
        ["time_s"]
        .median()
        .unstack("mode")
        .reset_index()
    )

    summary["nb_speedup"] = (
        summary["blocking"] / summary["nonblocking"]
    )
    return (summary,)


@app.cell
def _(mo, summary):
    grid_size = mo.ui.dropdown(
        options={
            str(n) : int(n)
            for n in sorted(summary["N"].unique())
        },
        value=str(summary["N"].min()),
        label="Global Grid Size"
    )
    grid_size
    return (grid_size,)


@app.cell
def _(grid_size, summary):
    selected = summary[
            summary["N"] == grid_size.value
        ].sort_values("ranks")
    return (selected,)


@app.cell
def _(plt, selected):
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.plot(
        selected["ranks"],
        selected["blocking"],
        "o-",
        label="Blocking"
    )

    ax.plot(
        selected["ranks"],
        selected["nonblocking"],
        "s-",
        label="Nonblocking"
    )

    ax.set_xlabel("MPI ranks")
    ax.set_ylabel("Median execution time (s)")
    ax.set_yscale("log")
    ax.set_xticks(selected["ranks"])
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig
    return


@app.cell
def _(plt, selected):
    fig2, ax2 = plt.subplots(figsize=(7, 4))

    ax2.plot(
        selected["ranks"],
        selected["nb_speedup"],
        "o-"
    )

    ax2.axhline(
        1.0,
        linestyle="--",
        label="Equal performance"
    )

    ax2.set_xlabel("MPI ranks")
    ax2.set_ylabel("Blocking / nonblocking time")
    ax2.set_xticks(selected["ranks"])
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig2.tight_layout()
    fig2
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
