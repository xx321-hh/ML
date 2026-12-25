"""Plot Robust HCSRSNet MSE across four horizons and four datasets."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt


# Preserve editable vector text and use an available sans-serif fallback.
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update(
    {
        "font.size": 8,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.85,
        "legend.fontsize": 7.5,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "figures" / "mse_by_horizon.csv"
OUTPUT_BASE = ROOT / "figures" / "robust_hcsrsnet_mse_four_datasets"
DATASETS = ("ETTh1", "ETTm1", "Electricity", "Solar")
HORIZONS = (96, 192, 336, 720)
STYLES = {
    "ETTh1": {"color": "#1F77B4", "marker": "o"},
    "ETTm1": {"color": "#FF7F0E", "marker": "s"},
    "Electricity": {"color": "#2CA02C", "marker": "D"},
    "Solar": {"color": "#D62728", "marker": "^"},
}


def load_mse() -> dict[str, list[float]]:
    mse = {dataset: [] for dataset in DATASETS}
    horizons = {dataset: [] for dataset in DATASETS}

    with DATA_PATH.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            dataset = row["dataset"]
            if dataset in mse:
                horizons[dataset].append(int(row["horizon"]))
                mse[dataset].append(float(row["Robust_HCSRSNet"]))

    for dataset in DATASETS:
        if tuple(horizons[dataset]) != HORIZONS or len(mse[dataset]) != 4:
            raise ValueError(f"{dataset}: expected one value per horizon")
    return mse


def make_figure(mse: dict[str, list[float]]) -> plt.Figure:
    # Forecast horizons are discrete experimental settings, so they are
    # equally spaced categorical positions with the true horizon as each label.
    x = range(len(HORIZONS))
    fig, ax = plt.subplots(figsize=(5.6, 3.9))

    for dataset in DATASETS:
        style = STYLES[dataset]
        ax.plot(
            x,
            mse[dataset],
            color=style["color"],
            marker=style["marker"],
            linewidth=1.6,
            markersize=4.3,
            markerfacecolor="white",
            markeredgewidth=1.15,
            label=dataset,
            zorder=3,
        )

    ax.set_xlabel("Prediction horizon", fontweight="bold")
    ax.set_ylabel("MSE", fontweight="bold")
    ax.set_xticks(list(x), [str(horizon) for horizon in HORIZONS])
    ax.set_xlim(-0.12, len(HORIZONS) - 0.88)
    ax.set_ylim(0, 1.5)
    ax.grid(True, color="#BDBDBD", linewidth=0.65, alpha=0.85, zorder=0)
    ax.tick_params(axis="both", direction="out", length=3, width=0.75)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor="#C8C8C8",
        framealpha=0.92,
        borderpad=0.45,
        labelspacing=0.35,
        handlelength=1.8,
    )

    fig.tight_layout(pad=0.8)
    return fig


def main() -> None:
    mse = load_mse()
    fig = make_figure(mse)
    fig.savefig(OUTPUT_BASE.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(OUTPUT_BASE.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(OUTPUT_BASE.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {OUTPUT_BASE.name}.pdf/.svg/.png")


if __name__ == "__main__":
    main()
