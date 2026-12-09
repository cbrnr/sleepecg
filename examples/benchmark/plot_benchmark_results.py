# © SleepECG developers
#
# License: BSD (3-clause)

"""Plot results of runtime and detection quality benchmarks."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if len(sys.argv) != 2:
    print("Usage: python plot_benchmark_results.py <results>.csv")
    sys.exit()

results_filepath = Path(sys.argv[1])
benchmark, db_slug, *_ = results_filepath.stem.split("__")
plot_filepath = results_filepath.with_suffix(".svg")
results = pd.read_csv(results_filepath).sort_values("detector")

# each detector should have the same color in each benchmark
DETECTORS = [
    "biosppy-hamilton",
    "heartpy",
    "mne",
    "neurokit2-kalidas2017",
    "neurokit2-nk",
    "pyecg-pantompkins",
    "sleepecg-c",
    "sleepecg-numba",
    "sleepecg-python",
    "wfdb-xqrs",
]
COLORS = dict(zip(DETECTORS, plt.get_cmap("tab10").colors))


def boxplot(ax, data, detectors):
    """Draw one colored box per detector."""
    boxes = ax.boxplot(
        data,
        tick_labels=detectors,
        patch_artist=True,
        medianprops={"color": "black"},
        flierprops={"marker": ".", "markersize": 4},
    )
    for box, detector in zip(boxes["boxes"], detectors):
        box.set_facecolor(COLORS[detector])
        box.set_alpha(0.7)
    ax.tick_params(axis="x", labelrotation=90)
    ax.grid(axis="y", alpha=0.3)


if benchmark == "runtime":
    results["signal_len"] = results["num_samples"] / (results["fs"] * 3600)
    results = results.groupby(["detector", "signal_len"], as_index=False).agg(
        mean_runtime=("runtime", "mean"),
        std_runtime=("runtime", "std"),
        n=("runtime", "count"),
    )
    results["error"] = results["std_runtime"] / np.sqrt(results["n"])

    # order legend by runtime for longest signal, slowest algorithm first
    maxlen = results["signal_len"].max()
    order = (
        results.query("signal_len == @maxlen")
        .sort_values("mean_runtime", ascending=False)["detector"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    for detector in order:
        data = results.query("detector == @detector")
        ax.errorbar(
            data["signal_len"],
            data["mean_runtime"],
            yerr=data["error"],
            marker="o",
            color=COLORS[detector],
            label=detector,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Signal length (hours)")
    ax.set_ylabel("Mean runtime (s)")
    ax.set_title(f"Mean detector runtime for {db_slug.upper()}")
    ax.grid(alpha=0.3)
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)

elif benchmark == "metrics":
    results["precision"] = results["TP"] / (results["TP"] + results["FP"])
    results["recall"] = results["TP"] / (results["TP"] + results["FN"])
    results["f1"] = 2 / (results["recall"] ** -1 + results["precision"] ** -1)
    detectors = results["detector"].unique().tolist()

    fig, axes = plt.subplots(1, 3, figsize=(10, 5), sharey=True)
    for ax, metric in zip(axes, ["precision", "recall", "f1"]):
        data = [results.query("detector == @d")[metric].dropna() for d in detectors]
        boxplot(ax, data, detectors)
        ax.set_title(metric)
        ax.set_ylim(-0.01, 1.01)
        ax.set_yticks(np.arange(0, 1.01, 0.1))
    fig.suptitle(f"Metrics for {db_slug.upper()}")

elif benchmark == "rri_similarity":
    detectors = results["detector"].unique().tolist()
    data = [results.query("detector == @d")["pearsonr"].dropna() for d in detectors]

    fig, ax = plt.subplots(figsize=(10, 5))
    boxplot(ax, data, detectors)
    ax.set_ylim(-1.01, 1.01)
    ax.set_yticks(np.arange(-1, 1.01, 0.25))
    ax.set_ylabel("Correlation coefficient")
    ax.set_title(f"Correlation coefficient for RRI timeseries for {db_slug.upper()}")

else:
    raise ValueError(f"No plotting strategy defined for {results_filepath}.")

fig.tight_layout()
fig.savefig(plot_filepath)
