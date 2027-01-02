from pathlib import Path
import pandas as pd


def calculate_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate MPI strong-scaling performance metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Benchmark measurements with N,ranks,mode,steps and time_s columns.

    Returns
    -------
    pandas.DataFrame
        Median execution time in seconds,speedup
        and parallel efficiency in percent

    Rasies
    ------
    ValueError
        If execution times are invalid or a
        single rank baseline is missing.
    """
    if not df["time_s"].gt(0).all() or not df["time_s"].lt(float("inf")).all():
        raise ValueError("Invalid execution times.")
    summary = df.groupby(["N", "steps", "mode", "ranks"], as_index=False)[
        "time_s"
    ].median()

    baseline = summary.loc[
        summary["ranks"] == 1, ["N", "steps", "mode", "time_s"]
    ].rename(columns={"time_s": "baseline_s"})

    summary = summary.merge(
        baseline, on=["N", "steps", "mode"], how="left", validate="many_to_one"
    )

    if summary["baseline_s"].isna().any():
        raise ValueError("Missing baseline for single rank.")

    summary["speedup"] = summary["baseline_s"] / summary["time_s"]
    summary["efficency_pct"] = 100.0 * summary["speedup"] / summary["ranks"]
    return summary


if __name__ == "__main__":
    source = Path("data/day139_benchmark.csv")
    destination = Path("data/day140_scaling.csv")

    df = pd.read_csv(source)

    metrics = calculate_metrics(df)

    print(metrics.to_string(index=False))

    metrics.to_csv(destination, index=False)
