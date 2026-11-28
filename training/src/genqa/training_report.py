"""训练 Notebook 的简洁展示；只处理传入结果，不加载模型或旧成绩。"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd


PALETTE = ["#B2CEE8", "#F3DCA3", "#EDB9CB", "#AED8D0"]


def _chinese_font():
    """本机有中文字体时使用中文；Colab 无字体时用英文标签避免乱码。"""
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
    """返回实际准备的数据规模表；由 Notebook 显式 display。"""
    return pd.DataFrame([
        {"数据集": name, "样本数": len(rows),
         "文章数": len({row["article_title"] for row in rows})}
        for name, rows in prepared["splits"].items()
    ])


def metric_rows(metrics, method, phase):
    """把 engine.evaluate 的当前集合汇总转成一行；EM/F1 已为百分数。"""
    score = metrics["overall"]
    return {"method": method, "phase": phase, "n": int(score["n"]),
            "EM (%)": float(score["em"]), "F1 (%)": float(score["f1"])}


def plot_method_comparison(frame, destination):
    """仅比较本次三种方法的测试集；柱状图从零开始，逐柱标明分数。"""
    methods = ["Baseline", "Prompting", "LoRA"]
    data = pd.DataFrame(frame).query("phase == 'test'").copy()
    if len(data) != 3 or set(data.method) != set(methods):
        raise ValueError("需要 Baseline、Prompting、LoRA 各一行测试结果")
    if data.n.nunique() != 1:
        raise ValueError("三种方法必须在相同数量的测试题上比较")
    data = data.set_index("method").loc[methods]
    chinese = _chinese_font()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric in zip(axes, ["EM (%)", "F1 (%)"]):
        values = data[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 100).any():
            raise ValueError("EM/F1 必须为 0–100 范围内的有限数值")
        bars = ax.bar(methods, values, color=PALETTE[:3], width=.6)
        ax.bar_label(bars, fmt="%.2f", padding=4)
        ax.set(ylabel=metric, ylim=(0, float(values.max()) + 8))
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("同一测试集上的三种方法" if chinese else "Three methods on the same test set")
    fig.tight_layout()
    return _save(fig, destination)


def plot_search_curves(records, destination):
    """展示单 seed 搜索的实测预算曲线；纵轴按数据范围缩放，星号为验证赢家。"""
    data = pd.DataFrame(records)
    required = ["fraction", "peak_lr", "effective_batch", "seed", "f1", "em",
                "actual_input_tokens", "train_wall_seconds"]
    if data.empty or any(key not in data for key in required):
        raise ValueError("搜索记录为空或缺少绘图所需字段")
    if data.seed.nunique() != 1 or data.duplicated(["fraction", "peak_lr", "effective_batch"]).any():
        raise ValueError("此图只接受同一 seed、每个参数组合一条记录")
    if not np.isfinite(data[required].to_numpy(dtype=float)).all():
        raise ValueError("搜索记录含非有限数值")
    if (data.actual_input_tokens <= 0).any():
        raise ValueError("训练 token 数必须为正")
    # 与 select_best 的单 seed 排序一致，不通过测试集成绩挑星号位置。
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
               xlabel="训练 input tokens" if chinese else "Training input tokens")
        ax.minorticks_off()
        ax.grid(alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("验证集 F1 (%)" if chinese else "Validation F1 (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(lrs), bbox_to_anchor=(.5, .92), frameon=False)
    note = "单 seed 搜索；星号为验证集选出的最佳配置" if chinese else "Single-seed search; star = validation-selected winner"
    fig.suptitle(note)
    fig.tight_layout(rect=(0, 0, 1, .80))
    return _save(fig, destination)
