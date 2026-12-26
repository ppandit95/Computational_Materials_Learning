import marimo

__generated_with = "0.23.16"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from python.elastic_memory import estimate_elasticity_memory

    return estimate_elasticity_memory, mo, np, plt


@app.cell
def _(mo):
    grid_selector = mo.ui.dropdown(
        options = {
            "2160*2160":(2160,2160),
            "8000*8000":(8000,8000),
            "128c":(128,128,128),
            "512c":(512,512,512),
            "1024c":(1024,1024,1024),
        },
        value="512c",
        label="Simulation grid"
    )
    rank_selector = mo.ui.slider(
        start=0,
        stop=10,
        step=1,
        value=3,
        label="MPI rank exponent ",
        show_value=True,
    )

    memory_slider = mo.ui.slider(
        start=8,
        stop=128,
        step=8,
        value=32,
        label="Memory budget per rank(GiB)",
        show_value=True
    )
    mo.vstack([
        grid_selector,
        rank_selector,
        memory_slider
    ])
    return grid_selector, memory_slider, rank_selector


@app.cell
def _(estimate_elasticity_memory, grid_selector, memory_slider, rank_selector):
    shape = grid_selector.value
    ranks = 2**rank_selector.value
    budget = memory_slider.value
    memory = estimate_elasticity_memory(shape)
    total_gib = memory["total"] / 1024**3
    memory_per_rank = total_gib / ranks
    utilization = 100 * memory_per_rank / budget
    status = (
        "Estimated array fit"
        if memory_per_rank <= budget
        else "Insufficient memory"
    )
    return (
        budget,
        memory,
        memory_per_rank,
        ranks,
        shape,
        status,
        total_gib,
        utilization,
    )


@app.cell
def _(
    budget,
    memory_per_rank,
    mo,
    np,
    ranks,
    shape,
    status,
    total_gib,
    utilization,
):
    mo.md(f"""
    ## Distributed-memory estimate

    | Quantity | Value |
    |---|---:|
    | Simulation grid | {shape} |
    | Grid points | {np.prod(shape):,} |
    | MPI ranks | {ranks} |
    | Total estimated memory | {total_gib:.3f} GiB |
    | Ideal memory per rank | {memory_per_rank:.3f} GiB |
    | Memory budget per rank | {budget} GiB |
    | Memory utilization | {utilization:.2f}% |
    | Status | {status} |

    The calculation assumes ideal equal distribution.
    FFT workspace, communication buffers and
    replicated data are excluded.
    """)
    return


@app.cell
def _(memory, plt):
    names = [
        key for key in memory
        if key != "total"
    ]
    sizes = [
        memory[key] / 1024**3
        for key in names
    ]

    fig,ax = plt.subplots(figsize=(9,5))
    ax.barh(names,sizes)
    ax.set_xlabel("Memory(GiB)")
    ax.set_ylabel("Elasticity Field Memory Breakdown")
    ax.grid(axis="x",alpha=0.3)
    fig.tight_layout()
    fig
    return


@app.cell
def _(budget, memory_per_rank, np, plt, ranks, total_gib):
    rank_counts = 2**np.arange(11)

    distributed_memory = total_gib / rank_counts

    fig_scaling,ax_scaling = plt.subplots(figsize=(8,5))
    ax_scaling.loglog(rank_counts,distributed_memory,"o-",label="Ideal Distributed Memory")
    ax_scaling.axhline(
        budget,
        linestyle="--",
        label="Memory Budget per rank"
    )
    ax_scaling.scatter(
        ranks,
        memory_per_rank,
        s=80,
        label="Selected Configuration"
    )
    ax_scaling.set_xlabel("MPI ranks")
    ax_scaling.set_ylabel("memory per rank(GiB)")
    ax_scaling.set_title("Ideal distributed-memory scaling")
    ax_scaling.legend()
    ax_scaling.grid(alpha=0.3)
    fig_scaling.tight_layout()
    fig_scaling
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
