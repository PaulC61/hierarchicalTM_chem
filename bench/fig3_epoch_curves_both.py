"""Epoch curves for the Tsetlin machines, both splitting schemes.

Same curves as `fig2_epoch_curves` in MOR_benchmark.ipynb, but with the
scaffold split shown alongside the random one: one row per scheme, one column
per metric. Reads the cached benchmark results, so it never retrains and needs
no GPU.

    .pixi/envs/default/bin/python bench/fig3_epoch_curves_both.py
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

BENCH = Path(__file__).resolve().parent
RESULTS = BENCH / "results"
FIGURES = BENCH / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

N_EPOCHS = 200
PREVALENCE = 1050 / 3533  # MOR actives / molecules
TM_MODELS = ["TM-800", "HTM-5", "HTM-10", "HTM-20"]
METRICS = ["ROC_AUC", "PRC_AUC", "PPV", "NPV"]
SCHEMES = ["random", "scaffold"]

# Style copied from the notebook so this figure matches figures 1 and 2.
mpl.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "lines.linewidth": 1.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#dcdcdc",
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "legend.frameon": False,
})

MODEL_COLOR = {
    "TM-800": "#f47230",
    "HTM-5": "#84b9f3",
    "HTM-10": "#257de0",
    "HTM-20": "#0f4a96",
}
METRIC_LABEL = {
    "ROC_AUC": "ROC-AUC",
    "PRC_AUC": "PRC-AUC",
    "PPV": "PPV",
    "NPV": "NPV",
}
SCHEME_LABEL = {"random": "Random split", "scaffold": "Scaffold split"}
# PRC_AUC has no meaningful no-skill line here: the trapezoidal
# auc(recall, precision) inherited from the previous study does not floor at the
# prevalence (a constant score reaches about 0.64 on this dataset), so drawing
# one at 0.297 would sit below what a non-discriminating model achieves.
NO_SKILL = {
    "ROC_AUC": 0.5,
    "PRC_AUC": None,
    "PPV": PREVALENCE,
    "NPV": 1 - PREVALENCE,
}


def figure_epochs_both(df, path=FIGURES / "fig3_epoch_curves_both"):
    fig, axes = plt.subplots(
        len(SCHEMES), len(METRICS), figsize=(6.75, 3.6), sharex=True
    )

    for r, scheme in enumerate(SCHEMES):
        curves = df[df.model.isin(TM_MODELS) & (df.scheme == scheme)]
        for c, metric in enumerate(METRICS):
            ax = axes[r, c]
            sub = curves[curves.metric == metric]
            for model in TM_MODELS:
                g = (sub[sub.model == model]
                     .groupby("epoch").score.agg(["mean", "std"]))
                if g.empty:
                    raise ValueError(
                        f"no {metric} rows for {model} / {scheme}; "
                        "re-run that model or delete its cached CSV"
                    )
                ax.fill_between(
                    g.index, g["mean"] - g["std"], g["mean"] + g["std"],
                    color=MODEL_COLOR[model], alpha=0.15, linewidth=0, zorder=2,
                )
                ax.plot(g.index, g["mean"], color=MODEL_COLOR[model], zorder=3)

            if NO_SKILL[metric] is not None:
                ax.axhline(NO_SKILL[metric], color="#9c9c9c", linestyle=":",
                           linewidth=0.8, zorder=1)

            ax.set_xlim(1, N_EPOCHS)
            ax.set_ylim(0.0, 1.0)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
            ax.set_xticks([1, 50, 100, 150, 200])
            ax.grid(axis="x", visible=False)
            if r == 0:
                ax.set_title(METRIC_LABEL[metric])
            if c == 0:
                ax.set_ylabel(SCHEME_LABEL[scheme])
            else:
                ax.set_yticklabels([])
            if r == len(SCHEMES) - 1:
                ax.set_xlabel("Epoch")

    handles = (
        [Line2D([], [], color=MODEL_COLOR[m], label=m) for m in TM_MODELS]
        + [Patch(facecolor="#bbbbbb", alpha=0.45, edgecolor="none",
                 label=r"mean $\pm$ 1 SD")]
    )
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               bbox_to_anchor=(0.5, 1.06), handlelength=1.6,
               columnspacing=1.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}")
    print(f"wrote {path}.png and {path}.pdf")
    return fig


if __name__ == "__main__":
    results = pd.read_csv(RESULTS / "all_results.csv")
    figure_epochs_both(results)
