"""Plot supplied experiment results without loading models or historical scores."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


PALETTE = ["#B2CEE8", "#F3DCA3", "#EDB9CB", "#AED8D0"]


def _chinese_font():
    """Select an available display font; all labels are English."""
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei"):
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return True
    plt.rcParams["font.family"] = "DejaVu Sans"
    return False


def _save(fig, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=180, bbox_inches="tight")
    return fig


def show_split_table(prepared):
    """Return split sizes for Notebook display."""
    return pd.DataFrame([
        {"Split": name, "Questions": len(rows),
         "Articles": len({row["article_title"] for row in rows})}
        for name, rows in prepared["splits"].items()
    ])


def metric_rows(metrics, method, phase):
    """Format one evaluation summary; EM/F1 are on a 0-100 scale."""
    score = metrics["overall"]
    return {"method": method, "phase": phase, "n": int(score["n"]),
            "EM (%)": float(score["em"]), "F1 (%)": float(score["f1"])}


def plot_method_comparison(frame, destination):
    """Compare three methods on the same test set."""
    methods = ["Baseline", "Prompting", "LoRA"]
    data = pd.DataFrame(frame).query("phase == 'test'").copy()
    if len(data) != 3 or set(data.method) != set(methods):
        raise ValueError("One test result is required for each of Baseline, Prompting, and LoRA")
    if data.n.nunique() != 1:
        raise ValueError("All methods must use the same number of test questions")
    data = data.set_index("method").loc[methods]
    chinese = _chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric in zip(axes, ["EM (%)", "F1 (%)"]):
        values = data[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
            raise ValueError("EM/F1 must be finite values in [0, 100]")
        bars = ax.bar(methods, values, color=PALETTE[:3], width=.6)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set(ylabel=metric, ylim=(0, float(values.max()) + 8))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Three methods on the same test set")
    fig.tight_layout()
    return _save(fig, destination)


def plot_search_curves(records, destination):
    """Plot single-seed budget curves; mark the validation-selected winner."""
    data = pd.DataFrame(records)
    required = ["fraction", "peak_lr", "effective_batch", "seed", "f1", "em",
                "actual_input_tokens", "train_wall_seconds"]
    if data.empty or any(key not in data for key in required):
        raise ValueError("Search records are empty or missing required plot fields")
    if data.seed.nunique() != 1 or data.duplicated(["fraction", "peak_lr", "effective_batch"]).any():
        raise ValueError("Expected one seed and one record per parameter combination")
    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("Search records contain non-finite values")
    if (data.actual_input_tokens <= 0).any():
        raise ValueError("Training token counts must be positive")
    # Match select_best ordering; test scores never select the star.
    winner = data.sort_values(["f1", "em", "actual_input_tokens", "train_wall_seconds",
                               "peak_lr", "effective_batch"],
                              ascending=[False, False, True, True, True, True]).iloc[0]
    batches, lrs = sorted(data.effective_batch.unique()), sorted(data.peak_lr.unique())
    chinese = _chinese_font()
    fig, axes = plt.subplots(1, len(batches), figsize=(4.2 * len(batches), 4.1), sharey=True, squeeze=False)
    low, high = float(data.f1.min()), float(data.f1.max())
    pad = max(.4, (high - low) * .08)
    for ax, batch in zip(axes.flat, batches):
        subset = data[data.effective_batch == batch]
        for index, lr in enumerate(lrs):
            curve = subset[subset.peak_lr == lr].sort_values("actual_input_tokens")
            ax.plot(curve.actual_input_tokens, curve.f1, marker="os^D"[index % 4],
                    color=PALETTE[index % 4], lw=2, label=f"LR {lr:g}")
        if batch == winner.effective_batch:
            ax.scatter([winner.actual_input_tokens], [winner.f1], marker="*", s=190,
                       facecolor="none", edgecolor="#8D425C", linewidth=1.5, zorder=5)
        ticks = sorted(subset.actual_input_tokens.unique())
        ax.set(xscale="log", xticks=ticks, xticklabels=[f"{v / 1000:.0f}k" for v in ticks],
               ylim=(max(0, low - pad), min(100, high + pad)), title=f"Effective batch = {batch}",
               xlabel="Training input tokens")
        ax.minorticks_off()
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Validation F1 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(lrs), bbox_to_anchor=(.5, .92), frameon=False)
    note = "Single-seed search; star = validation-selected winner"
    fig.suptitle(note)
    fig.tight_layout(rect=(0, 0, 1, .80))
    return _save(fig, destination)
