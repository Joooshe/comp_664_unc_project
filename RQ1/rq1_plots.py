"""
RQ1 figures: accuracy and macro F1 across models, evaluated on the shared test tweets.

Usage (from a notebook in RQ1/):
    import rq1_plots as rp
    data = rp.load()                 # reads ../CSV/metrics_common_*.csv
    rp.plot_all(data)                # draws + saves all figures to RQ1/figures/

Or one at a time:
    rp.plot_scaling(data)
    rp.plot_ranking(data)
    rp.plot_pretraining(data)
    rp.results_table(data)           # returns a styled table, writes LaTeX
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# ---------------------------------------------------------------- style
STYLE = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
}

# Color = modality, marker = modality (backup for colorblind/print), line style = training regime
COLORS = {"text": "#257de0", "image": "#f47230", "multimodal": "#00b894"}
MARKERS = {"text": "o", "image": "s", "multimodal": "D"}
LINES = {"pretrain": "-", "scratch": "--", "fusion": "-", "joint": ":"}
TRAIN_NAME = {
    "pretrain": "pretrained",
    "scratch": "from scratch",
    "fusion": "late fusion",
    "joint": "joint",
}
METRICS = {"accuracy": "Accuracy", "f1_macro": "Macro F1"}
NOTE_COLOR = "#6b6b6b"


def group_label(mod, tr):
    return f"{mod.capitalize()}, {TRAIN_NAME.get(tr, tr)}"


# ---------------------------------------------------------------- data
@dataclass
class RQ1Data:
    res: pd.DataFrame
    baseline: dict
    n_eval: int
    fig_dir: Path


def load(csv_dir="../CSV", fig_dir="figures", metrics_file=None):
    """Load shared-tweet metrics and compute the majority-class baseline on the same tweets."""
    csv_dir, fig_dir = Path(csv_dir), Path(fig_dir)
    if not csv_dir.exists():
        raise FileNotFoundError(f"{csv_dir.resolve()} not found (cwd is {Path.cwd()})")
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = (
        Path(metrics_file)
        if metrics_file
        else sorted(csv_dir.glob("metrics_common_*.csv"))[-1]
    )
    res = pd.read_csv(metrics_path)
    n_eval = int(res["n_eval"].iloc[0])

    pred_paths = sorted(csv_dir.glob("*_predictions.csv"))
    common = set.intersection(
        *[set(pd.read_csv(p, usecols=["image_id"])["image_id"]) for p in pred_paths]
    )
    y0 = (
        pd.read_csv(pred_paths[0])
        .drop_duplicates("image_id")
        .loc[lambda d: d["image_id"].isin(common), "true_label"]
    )
    if len(y0) != n_eval:
        raise ValueError(
            f"baseline built on {len(y0)} tweets, metrics file says {n_eval}"
        )
    p_major = y0.value_counts(normalize=True).iloc[0]
    baseline = {"accuracy": p_major, "f1_macro": p_major / (1 + p_major)}

    print(f"loaded {metrics_path.name}: {len(res)} runs on {n_eval} shared tweets")
    print(
        f"majority class = {y0.value_counts().index[0]} ({p_major:.1%}); "
        f"baseline acc = {baseline['accuracy']:.3f}, macro F1 = {baseline['f1_macro']:.3f}"
    )
    return RQ1Data(res=res, baseline=baseline, n_eval=n_eval, fig_dir=fig_dir)


def _save(fig, data, name, save):
    if save:
        fig.savefig(data.fig_dir / f"{name}.pdf")
        fig.savefig(data.fig_dir / f"{name}.png")


# ---------------------------------------------------------------- figures
def plot_scaling(data, save=True, show_baseline=True):
    """Metric vs. parameter count (log x), one line per modality x training regime, 95% CI bars."""
    res = data.res
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
        for ax, (metric, name) in zip(axes, METRICS.items()):
            for (mod, tr), g in res.groupby(["modality", "training"]):
                g = g.sort_values("params_M")
                ax.errorbar(
                    g["params_M"],
                    g[metric],
                    yerr=[g[metric] - g[f"{metric}_lo"], g[f"{metric}_hi"] - g[metric]],
                    color=COLORS[mod],
                    marker=MARKERS[mod],
                    ls=LINES[tr],
                    lw=2,
                    ms=7,
                    mec="white",
                    mew=1,
                    capsize=3,
                    elinewidth=1,
                    label=group_label(mod, tr),
                )
            if show_baseline:
                ax.axhline(data.baseline[metric], color="#9c9c9c", ls=(0, (2, 2)), lw=1)
                ax.annotate(
                    "majority class",
                    (1, data.baseline[metric]),
                    xycoords=("axes fraction", "data"),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="right",
                    va="bottom",
                    fontsize=8,
                    color=NOTE_COLOR,
                )
            ax.set_xscale("log")
            ax.set_xticks([100, 200, 500, 1000])
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda x, _: f"{x/1000:g}B" if x >= 1000 else f"{x:g}M")
            )
            ax.xaxis.set_minor_formatter(FuncFormatter(lambda *_: ""))
            ax.set_xlabel("Parameters (log scale)")
            ax.set_ylabel(name)
            ax.set_title(f"{name} vs. model size")

        # Legend ordered so each column is one modality
        handles, labels = axes[0].get_legend_handles_labels()
        key = lambda hl: ([*COLORS].index(hl[1].split(",")[0].lower()), hl[1])
        handles, labels = zip(*sorted(zip(handles, labels), key=key))
        fig.legend(
            handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.14)
        )
        fig.text(
            0.5,
            -0.2,
            f"Error bars: 95% bootstrap CI over the {data.n_eval:,} test tweets shared by all models.",
            ha="center",
            fontsize=8,
            color=NOTE_COLOR,
        )
        fig.tight_layout()
        _save(fig, data, "fig_scaling", save)
        plt.show()
    return fig


def plot_ranking(data, save=True, sort_by="f1_macro"):
    """All runs ranked, point + 95% CI; gray band = CI of the best run. Hollow = from scratch."""
    r = data.res.sort_values(sort_by).reset_index(drop=True)
    r["label"] = r.apply(
        lambda x: f"{group_label(x.modality, x.training)}, {x.params_M}M", axis=1
    )
    best = r.iloc[-1]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(10, 0.32 * len(r) + 1.5), sharey=True)
        for ax, (metric, name) in zip(axes, METRICS.items()):
            ax.axvspan(
                best[f"{metric}_lo"], best[f"{metric}_hi"], color="#eeeeee", zorder=0
            )
            for i, row in r.iterrows():
                c = COLORS[row.modality]
                ax.errorbar(
                    row[metric],
                    i,
                    xerr=[
                        [row[metric] - row[f"{metric}_lo"]],
                        [row[f"{metric}_hi"] - row[metric]],
                    ],
                    fmt=MARKERS[row.modality],
                    color=c,
                    ms=7,
                    capsize=2.5,
                    elinewidth=1.2,
                    mfc="white" if row.training == "scratch" else c,
                    mec=c,
                    mew=1.5,
                )
            ax.set_xlabel(name)
            ax.set_title(f"{name} (95% CI)", loc="left")
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(np.arange(len(r)), r["label"])

        items = [
            Line2D(
                [],
                [],
                marker=MARKERS[m],
                color=COLORS[m],
                ls="",
                ms=7,
                label=m.capitalize(),
            )
            for m in COLORS
        ]
        items += [
            Line2D(
                [],
                [],
                marker="o",
                color="#555",
                mfc="white",
                ls="",
                ms=7,
                label="hollow = from scratch",
            )
        ]
        fig.legend(
            handles=items, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06)
        )
        fig.text(
            0.5,
            -0.1,
            "Gray band: 95% CI of the best model. A CI overlapping the band is not clearly worse "
            "than the best.",
            ha="center",
            fontsize=8,
            color=NOTE_COLOR,
        )
        fig.tight_layout()
        _save(fig, data, "fig_ranking", save)
        plt.show()
    return fig


def plot_pretraining(data, save=True):
    """Dumbbell: from-scratch -> pretrained at matched size, labeled with the delta."""
    res = data.res
    pairs = (
        res[res.training.isin(["scratch", "pretrain"])]
        .pivot_table(
            index=["modality", "params_M"], columns="training", values=list(METRICS)
        )
        .dropna()
        .sort_index(ascending=False)
    )
    if pairs.empty:
        print("no matched scratch/pretrain pairs found")
        return None
    labels = [f"{mod.capitalize()}, {p}M" for mod, p in pairs.index]

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(
            1, 2, figsize=(10, 0.45 * len(pairs) + 1.5), sharey=True
        )
        for ax, (metric, name) in zip(axes, METRICS.items()):
            for i, ((mod, _), row) in enumerate(pairs.iterrows()):
                s, p = row[(metric, "scratch")], row[(metric, "pretrain")]
                c = COLORS[mod]
                ax.annotate(
                    "",
                    xy=(p, i),
                    xytext=(s, i),
                    arrowprops=dict(
                        arrowstyle="-|>", color=c, lw=1.5, shrinkA=5, shrinkB=5
                    ),
                )
                ax.plot(s, i, MARKERS[mod], ms=7, mfc="white", mec=c, mew=1.5)
                ax.plot(p, i, MARKERS[mod], ms=7, color=c, mec="white", mew=1)
                ax.annotate(
                    f"{p - s:+.3f}",
                    (max(s, p), i),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=8,
                    color="#333",
                )
            ax.set_xlabel(name)
            ax.set_title(f"Effect of pretraining on {name}", loc="left")
            ax.grid(axis="y", visible=False)
            ax.margins(x=0.15)
        axes[0].set_yticks(np.arange(len(pairs)), labels)
        items = [
            Line2D(
                [],
                [],
                marker="o",
                color="#555",
                mfc="white",
                ls="",
                ms=7,
                label="from scratch",
            ),
            Line2D([], [], marker="o", color="#555", ls="", ms=7, label="pretrained"),
        ]
        fig.legend(
            handles=items, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06)
        )
        fig.tight_layout()
        _save(fig, data, "fig_pretraining", save)
        plt.show()
    return fig


# ---------------------------------------------------------------- table
def results_table(data, save=True):
    """Paper-style table (best in bold). Returns a pandas Styler; writes table_results.tex."""
    order = {"text": 0, "image": 1, "multimodal": 2}
    res = data.res
    tbl = res.assign(_o=res.modality.map(order)).sort_values(
        ["_o", "training", "params_M"]
    )

    show = pd.DataFrame(
        {
            "Modality": tbl.modality.str.capitalize(),
            "Training": tbl.training.map(TRAIN_NAME),
            "Params": tbl.params_M.map(lambda p: f"{p}M"),
            "Accuracy": tbl.accuracy,
            "Macro F1": tbl.f1_macro,
            "Acc. 95% CI": tbl.apply(
                lambda r: f"[{r.accuracy_lo:.3f}, {r.accuracy_hi:.3f}]", axis=1
            ),
            "F1 95% CI": tbl.apply(
                lambda r: f"[{r.f1_macro_lo:.3f}, {r.f1_macro_hi:.3f}]", axis=1
            ),
        }
    ).reset_index(drop=True)

    if save:
        latex = show.copy()
        for col in ["Accuracy", "Macro F1"]:
            best = latex[col].max()
            latex[col] = latex[col].map(
                lambda v: f"\\textbf{{{v:.3f}}}" if v == best else f"{v:.3f}"
            )
        tex = latex.to_latex(index=False, escape=False, column_format="lllrrcc")
        (data.fig_dir / "table_results.tex").write_text(tex)

    return (
        show.style.format({"Accuracy": "{:.3f}", "Macro F1": "{:.3f}"})
        .highlight_max(subset=["Accuracy", "Macro F1"], props="font-weight: bold;")
        .hide(axis="index")
    )


def plot_all(data, save=True):
    plot_scaling(data, save=save)
    plot_ranking(data, save=save)
    plot_pretraining(data, save=save)
    if save:
        print(f"saved figures and table_results.tex to {data.fig_dir.resolve()}")
    return results_table(data, save=save)
