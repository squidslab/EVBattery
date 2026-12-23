# =============================================================================
# This script reads "results/results.csv" and draws the charts for the thesis.
#
# The charts are saved in the "plots" directory, in the root of the project:
#   1_overview       RMSE of every technique, model and dataset
#   2_deterioration  RMSE change with respect to the baseline (heatmap)
#   3_tradeoff       input reduction vs RMSE, on one dataset
#   4_baseline       comparison of the three models without any reduction
#   5_epochs         effect of the training epochs on the custom embedding
#   6_memory         theoretical memory required by each technique
#
# Rows added to results.csv are drawn automatically, as long as the columns
# describing the technique are filled in.
#
# Usage (Python 3.11 environment):
#   python plot_results.py                         all charts, PNG, in Italian
#   python plot_results.py --lang en --format pdf  vector files, in English
#   python plot_results.py --only 2 3              only some of the charts
#
# NOTE: The script assumes this file is located in the "scripts/my_code"
#   directory of the EVBattery project.
# =============================================================================

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patheffects import withStroke
from matplotlib.ticker import FuncFormatter, MultipleLocator

ROOT = Path(__file__).resolve().parents[2]
CSV_PATH = (ROOT / "scripts/authors_code/battery_dataset_neurips23dataset_code"
            / "capacity_estimation/results/results.csv")
OUTPUT_DIR = ROOT / "plots"

# ============================================================
# STYLE
# ============================================================

# Text width of an A4 page: the charts can be inserted without rescaling,
# so the font size is the one actually printed.
WIDTH = 6.3

# Each model always has the same color and marker, in every chart.
# The marker keeps the models distinguishable in black and white prints.
MODELS = {
    "LSTMNet": ("LSTM", "#257de0", "o"),
    "XGBoost": ("XGBoost", "#f47230", "s"),
    "Random Forest": ("Random Forest", "#00b894", "^"),
}
DATASETS = ["Dataset 1", "Dataset 2", "All datasets"]

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BETTER, NEUTRAL, WORSE = "#257de0", "#efefef", "#ec4647"

# White outline that keeps the labels readable when they cross a line.
HALO = [withStroke(linewidth=2.5, foreground="white")]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "legend.frameon": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 220,
})

# ============================================================
# TEXT
# ============================================================

TEXT = {
    "it": {
        "Dataset 1": "Dataset 1", "Dataset 2": "Dataset 2", "All datasets": "Tutti i dataset",
        "baseline": "Baseline", "sampling": "Sampling {}%", "features": "{} feature",
        "pca": "PCA, {} componenti", "tspulse": "TSPulse",
        "custom": "Embedding CNN, {} ep.",
        "rmse": "RMSE (Ah)", "reduction": "Riduzione dell'input",
        "change": "Variazione dell'RMSE rispetto alla baseline",
        "better": "migliora", "worse": "peggiora",
        "epochs": "Epoche di addestramento dell'encoder", "no_embedding": "Baseline",
        "memory": "Memoria teorica richiesta (MiB), {}",
    },
    "en": {
        "Dataset 1": "Dataset 1", "Dataset 2": "Dataset 2", "All datasets": "All datasets",
        "baseline": "Baseline", "sampling": "Sampling {}%", "features": "{} features",
        "pca": "PCA, {} components", "tspulse": "TSPulse",
        "custom": "CNN embedding, {} ep.",
        "rmse": "RMSE (Ah)", "reduction": "Input reduction",
        "change": "RMSE change with respect to the baseline",
        "better": "better", "worse": "worse",
        "epochs": "Training epochs of the encoder", "no_embedding": "Baseline",
        "memory": "Theoretical memory required (MiB), {}",
    },
}

LANG = "it"


def tr(key, *args):
    return TEXT[LANG][key].format(*args)


def num(value, decimals=2, sign=False):
    """Formats a number using the separators of the selected language."""
    value = round(value, decimals) + 0.0  # avoids "-0"
    text = f"{value:{'+' if sign and value else ''},.{decimals}f}".replace("-", "\u2212")
    if LANG == "it":
        text = text.translate(str.maketrans(",.", ".,"))
    return text


def pct(value, sign=False):
    return num(value, 0 if float(value).is_integer() else 1, sign) + "%"


# ============================================================
# DATA
# ============================================================

def technique_label(row):
    if row.technique == "Baseline":
        return tr("baseline")
    if row.technique == "embedding_TSPulse":
        return tr("tspulse")
    if row.technique == "my_embedding":
        return tr("custom", int(row.num_epochs_embeddings))

    # These can also be combined (e.g. sampling and feature selection).
    parts = []
    if pd.notna(row.sampling_value_pct):
        parts.append(tr("sampling", int(row.sampling_value_pct)))
    if pd.notna(row.n_features):
        parts.append(tr("features", int(row.n_features)))
    if pd.notna(row.pca_components):
        parts.append(tr("pca", int(row.pca_components)))
    return " + ".join(parts) or row.technique


def load_results():
    df = pd.read_csv(CSV_PATH, encoding="utf-8-sig")
    df["label"] = [technique_label(row) for row in df.itertuples()]
    df["reduction"] = df["input_size_reduction_pct"].fillna(0)
    df["change"] = df["deterioration_pct"].fillna(0)
    return df


def ordered_techniques(df):
    """Techniques from the lowest to the highest input reduction."""
    unique = df.drop_duplicates("label").sort_values("reduction", kind="stable")
    return list(zip(unique["label"], unique["reduction"]))


def label_with_reduction(label, reduction):
    return f"{label}  (\u2212{pct(reduction)})" if reduction else label


# ============================================================
# HELPERS
# ============================================================

def format_axis(axis, decimals=1, step=None):
    axis.set_major_formatter(FuncFormatter(lambda v, _: num(v, decimals)))
    if step:
        axis.set_major_locator(MultipleLocator(step))


def model_legend(fig, models, y=1.0):
    handles = [
        plt.Line2D([], [], color=MODELS[m][1], marker=MODELS[m][2], linestyle="",
                   markersize=6, label=MODELS[m][0])
        for m in models
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, y),
               ncols=len(handles), handletextpad=0.3, columnspacing=1.8)


# ============================================================
# CHARTS
# ============================================================

def plot_overview(df):
    """RMSE and standard deviation over the folds, for all the results."""
    techniques = ordered_techniques(df)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.9), sharex=True, sharey=True,
                             layout="constrained")

    for ax, dataset in zip(axes, DATASETS):
        for i, (label, _) in enumerate(techniques):
            rows = df[(df["label"] == label) & (df["dataset"] == dataset)].set_index("model")
            for offset, (model, (_, color, marker)) in zip((-0.25, 0, 0.25), MODELS.items()):
                if model not in rows.index:
                    continue
                row = rows.loc[model]
                ax.errorbar(row.rmse_mean, i + offset, xerr=row.rmse_std, color=color,
                            elinewidth=1, alpha=0.45)
                ax.plot(row.rmse_mean, i + offset, marker, color=color, markersize=5.5,
                        markeredgecolor="white", markeredgewidth=0.7)
            if i % 2 == 0:
                ax.axhspan(i - 0.5, i + 0.5, color="#f6f6f6", zorder=0, linewidth=0)

        ax.set_title(tr(dataset))
        ax.set_xlabel(tr("rmse"))
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
        format_axis(ax.xaxis, 1, 0.2)

    axes[0].set_yticks(range(len(techniques)),
                       [label_with_reduction(*t) for t in techniques], color=INK)
    axes[0].set_ylim(len(techniques) - 0.5, -0.5)
    model_legend(fig, MODELS)
    return fig


def plot_deterioration(df):
    """Heatmap of the RMSE change: blue is better than the baseline, red is worse."""
    techniques = [t for t in ordered_techniques(df) if t[1] > 0]
    columns = [(m, d) for m in MODELS for d in DATASETS]
    table = df.pivot(index="label", columns=["model", "dataset"], values="change")
    values = table.reindex(index=[t[0] for t in techniques], columns=columns).to_numpy()

    # Color scale rounded to a multiple of 5%.
    limit = max(5, 5 * round(np.nanmax(np.abs(values)) / 5))
    cmap = LinearSegmentedColormap.from_list("change", [BETTER, NEUTRAL, WORSE])
    norm = Normalize(-limit, limit)

    fig, ax = plt.subplots(figsize=(WIDTH, 3.6), layout="constrained")
    # A small gap separates the three models.
    x_positions = [i + 0.25 * (i // len(DATASETS)) for i in range(len(columns))]
    for r in range(values.shape[0]):
        for x, value in zip(x_positions, values[r]):
            if np.isnan(value):
                ax.text(x, r, "\u2013", ha="center", va="center", color=MUTED)
                continue
            ax.add_patch(plt.Rectangle((x - 0.5, r - 0.5), 1, 1, facecolor=cmap(norm(value)),
                                       edgecolor="white", linewidth=1.5))
            ax.text(x, r, num(value, 1, sign=True), ha="center", va="center",
                    color="white" if abs(value) > 0.72 * limit else INK)

    short = {"Dataset 1": "D1", "Dataset 2": "D2", "All datasets": tr("All datasets").split()[0]}
    ax.set_xticks(x_positions, [short[d] for _, d in columns])
    ax.xaxis.tick_top()
    for i, (name, _, _) in enumerate(MODELS.values()):
        ax.text(x_positions[i * 3 + 1], -1.4, name, ha="center", va="center", weight="bold")
    ax.set_yticks(range(len(techniques)), [label_with_reduction(*t) for t in techniques],
                  color=INK)
    ax.set_xlim(-0.5, x_positions[-1] + 0.5)
    ax.set_ylim(len(techniques) - 0.5, -0.5)
    ax.spines[:].set_visible(False)

    bar = fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=ax, orientation="horizontal",
                       aspect=45, shrink=0.75, pad=0.04)
    bar.outline.set_visible(False)
    bar.set_ticks([-limit, -limit / 2, 0, limit / 2, limit])
    bar.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: pct(v, sign=True)))
    bar.set_label(f"\u2190 {tr('better')}      {tr('change')}      {tr('worse')} \u2192")
    return fig


def plot_tradeoff(df, dataset="All datasets"):
    """Input reduction vs RMSE. Points under the dashed line beat the baseline."""
    data = df[df["dataset"] == dataset]
    reductions = data.loc[data["reduction"] > 0, "reduction"]
    fig, axes = plt.subplots(3, 1, figsize=(WIDTH, 5.8), sharex=True, sharey=True,
                             layout="constrained")

    for ax, (model, (name, color, marker)) in zip(axes, MODELS.items()):
        rows = data[data["model"] == model]
        baseline = rows.loc[rows["technique"] == "Baseline", "rmse_mean"].item()
        ax.axhline(baseline, color=MUTED, linewidth=1.2, dashes=(5, 3), zorder=1)
        ax.annotate(f"{tr('baseline')} {num(baseline)}", (1, baseline),
                    xycoords=("axes fraction", "data"), xytext=(0, 3), ha="right",
                    textcoords="offset points", color=MUTED, path_effects=HALO)

        for x, group in rows[rows["reduction"] > 0].groupby("reduction"):
            group = group.sort_values("rmse_mean")
            for k, row in enumerate(group.itertuples()):
                # Labels go above the highest point of a column and below the lowest one.
                # Those in between, and the last column, have them on the right.
                # A reduction without its own tick (e.g. 84.4%) is written in the label.
                off_tick = (x - reductions.min()) % 12.5 != 0
                label = f"{row.label} (\u2212{pct(x)})" if off_tick else row.label
                between = 0 < k < len(group) - 1
                if off_tick:
                    # Too close to the next column: the label goes in the empty space
                    # above, joined to the point by a thin line.
                    position = dict(xytext=(12, 38), ha="left", va="bottom",
                                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8,
                                                    shrinkA=1, shrinkB=5))
                elif between or (x == reductions.max() and len(group) > 1):
                    position = dict(xytext=(8, 0), ha="left", va="center")
                elif len(group) > 1 and k == 0:
                    position = dict(xytext=(0, -7), ha="center", va="top")
                else:
                    position = dict(xytext=(0, 7), ha="center", va="bottom")
                ax.plot(x, row.rmse_mean, marker, color=color, markersize=8,
                        markeredgecolor="white", markeredgewidth=1, zorder=3)
                ax.annotate(label, (x, row.rmse_mean), textcoords="offset points",
                            fontsize=8, path_effects=HALO, zorder=4, **position)

        ax.set_title(name, loc="left")
        ax.set_ylabel(tr("rmse"))
        ax.grid(axis="y")
        format_axis(ax.yaxis, 1, 0.1)

    low, high = data["rmse_mean"].min(), data["rmse_mean"].max()
    axes[0].set_ylim(low - 0.07, high + 0.07)
    axes[0].set_xlim(reductions.min() - 6, reductions.max() + 18)
    axes[-1].set_xticks(np.arange(reductions.min(), reductions.max() + 1, 12.5))
    axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: pct(v)))
    axes[-1].set_xlabel(f"{tr('reduction')} \u2013 {tr(dataset)}")
    return fig


def plot_baseline(df):
    """Bars start from zero, so their length is proportional to the RMSE."""
    data = df[df["technique"] == "Baseline"].set_index(["model", "dataset"])
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")

    for offset, (model, (name, color, _)) in zip((-0.22, 0, 0.22), MODELS.items()):
        rows = data.loc[model].loc[DATASETS]
        x = np.arange(len(DATASETS)) + offset
        ax.bar(x, rows["rmse_mean"], width=0.2, color=color, label=name)
        ax.errorbar(x, rows["rmse_mean"], yerr=rows["rmse_std"], fmt="none", ecolor=INK,
                    elinewidth=0.9, capsize=2.5, capthick=0.9)
        for xi, mean, std in zip(x, rows["rmse_mean"], rows["rmse_std"]):
            ax.annotate(num(mean), (xi, mean + std), xytext=(0, 3),
                        textcoords="offset points", ha="center", path_effects=HALO)

    ax.set_xticks(range(len(DATASETS)), [tr(d) for d in DATASETS], color=INK)
    ax.set_ylabel(tr("rmse"))
    ax.set_ylim(0, 2.2)
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    format_axis(ax.yaxis, 1, 0.5)
    fig.legend(loc="outside upper center", ncols=3, handlelength=1, handleheight=1,
               columnspacing=1.8)
    return fig


def plot_epochs(df):
    """Custom embedding: from the baseline to 1 and 10 training epochs."""
    custom = df[df["technique"] == "my_embedding"]
    models = [m for m in MODELS if m in set(custom["model"])]
    epochs = sorted(custom["num_epochs_embeddings"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.7), sharey=True, layout="constrained")
    for ax, dataset in zip(axes, DATASETS):
        ends = {}
        for model in models:
            _, color, marker = MODELS[model]
            base = df[(df["technique"] == "Baseline") & (df["model"] == model)
                      & (df["dataset"] == dataset)]["rmse_mean"].item()
            rows = custom[(custom["model"] == model) & (custom["dataset"] == dataset)]
            y = [base] + list(rows.set_index("num_epochs_embeddings").loc[epochs, "rmse_mean"])
            ax.plot(range(len(y)), y, color=color, marker=marker, linewidth=2, markersize=7,
                    markeredgecolor="white", markeredgewidth=1)
            ends[model] = y
        # First and last values only. The higher one goes above, the lower one below.
        for k in (0, -1):
            top = max(models, key=lambda m: ends[m][k])
            for model in models:
                above = model == top
                ax.annotate(num(ends[model][k]), (range(len(epochs) + 1)[k], ends[model][k]),
                            xytext=(0, 6 if above else -6), textcoords="offset points",
                            ha="center", va="bottom" if above else "top", fontsize=8)
        ax.set_title(tr(dataset))
        ax.set_xticks(range(len(epochs) + 1), [tr("no_embedding")] + [f"{int(e)}" for e in epochs])
        ax.set_xlim(-0.4, len(epochs) + 0.4)
        ax.grid(axis="y")
        format_axis(ax.yaxis, 1, 0.1)

    axes[0].set_ylabel(tr("rmse"))
    axes[0].margins(y=0.15)
    axes[1].set_xlabel(tr("epochs"))
    model_legend(fig, models)
    return fig


def plot_memory(df, dataset="All datasets"):
    """Theoretical memory of the input arrays (float32). It is the same for all models."""
    # Any reduced row gives the size of the original data: saved / reduction.
    data = df[df["dataset"] == dataset].drop_duplicates("label")
    reduced = data[data["reduction"] > 0].iloc[0]
    total = reduced["ram_saved_mib"] / (reduced["reduction"] / 100)

    techniques = ordered_techniques(data)
    required = [total * (1 - reduction / 100) for _, reduction in techniques]

    fig, ax = plt.subplots(figsize=(WIDTH, 2.9), layout="constrained")
    colors = [AXIS if reduction == 0 else "#257de0" for _, reduction in techniques]
    ax.barh(range(len(techniques)), required, height=0.62, color=colors)
    for i, value in enumerate(required):
        ax.annotate(num(value, 0), (value, i), xytext=(4, 0), textcoords="offset points",
                    va="center")
    ax.set_yticks(range(len(techniques)), [label_with_reduction(*t) for t in techniques],
                  color=INK)
    ax.set_ylim(len(techniques) - 0.5, -0.5)
    ax.set_xlabel(tr("memory", tr(dataset).lower()))
    ax.grid(axis="x")
    ax.spines["bottom"].set_visible(False)
    format_axis(ax.xaxis, 0, 500)
    ax.set_xlim(0, total * 1.08)
    return fig


CHARTS = {
    1: ("1_overview", plot_overview),
    2: ("2_deterioration", plot_deterioration),
    3: ("3_tradeoff", plot_tradeoff),
    4: ("4_baseline", plot_baseline),
    5: ("5_epochs", plot_epochs),
    6: ("6_memory", plot_memory),
}


def main():
    global LANG

    parser = argparse.ArgumentParser(description="Draws the charts from results.csv.")
    parser.add_argument("--lang", choices=TEXT, default="it", help="Language of the labels")
    parser.add_argument("--format", choices=["png", "pdf", "svg"], default="png",
                        help="pdf and svg are vector formats, suitable for the thesis")
    parser.add_argument("--only", type=int, nargs="+", choices=CHARTS, default=list(CHARTS),
                        help="Numbers of the charts to draw")
    args = parser.parse_args()
    LANG = args.lang

    df = load_results()
    OUTPUT_DIR.mkdir(exist_ok=True)

    for number in args.only:
        name, draw = CHARTS[number]
        fig = draw(df)
        path = OUTPUT_DIR / f"{name}.{args.format}"
        fig.savefig(path, bbox_inches="tight", pad_inches=0.05)
        plt.close(fig)
        print("Saved:", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
