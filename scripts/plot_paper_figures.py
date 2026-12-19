import csv
import json
import math
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.lines import Line2D
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "paper_figures"
SOURCE = OUT / "source_data"
OUT.mkdir(parents=True, exist_ok=True)
SOURCE.mkdir(parents=True, exist_ok=True)

audit_dir = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
sys.path.insert(0, str(audit_dir))
from audit_panel_alignment import require_matplotlib_panel_alignment


COLORS = {
    "baseline": "#7A8491",
    "random": "#8FB9D4",
    "uncertainty": "#D65F4C",
    "full": "#E7A84B",
    "train": "#3977A8",
    "validation": "#D65F4C",
    "compute": "#555555",
    "light_signal": "#F3D5CF",
    "support": "#3977A8",
    "query": "#E7A84B",
}

METHOD_LABELS = {
    "baseline": "ProtoNet基线",
    "random": "随机增强20%",
    "uncertainty": "不确定性增强20%",
    "full": "全量增强",
}

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.6,
    "savefig.facecolor": "white",
})


def read_json(path):
    with (ROOT / path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(name, fieldnames, rows):
    with (SOURCE / name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def panel_label(ax, label):
    ax.annotate(
        label, xy=(0, 1), xycoords="axes fraction", xytext=(-16, 8),
        textcoords="offset points", fontsize=9, fontweight="bold",
        ha="left", va="bottom", annotation_clip=False,
    )


def export(fig, name, row_groups=None, column_groups=None, exclude_axes=None):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig,
        json_out=str(OUT / f"{name}.alignment.json"),
        overlay_svg=str(OUT / f"{name}.alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        row_groups=row_groups,
        column_groups=column_groups,
        exclude_axes=exclude_axes or [],
        strict=True,
    )
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=600, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.tiff", dpi=600, bbox_inches="tight")
    plt.close(fig)


def load_character_images(alphabet, character, count):
    paths = sorted((ROOT / "data" / "omniglot" / "data" / alphabet / character).glob("*.png"))
    return [np.asarray(Image.open(path).convert("L")) for path in paths[:count]]


def draw_image(ax, image, x, y, w, h, edge, lw=1.1):
    ax.imshow(image, cmap="gray", vmin=0, vmax=255, extent=(x, x + w, y, y + h), zorder=1)
    ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=edge, linewidth=lw, zorder=2))


def figure_dataset_episode():
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis("off")

    alphabets = [
        ("Gujarati", "character42"),
        ("Gurmukhi", "character42"),
        ("Japanese_(hiragana)", "character01"),
        ("Korean", "character01"),
    ]
    ax.text(0.2, 5.7, "a  Omniglot字符样例", fontsize=9, fontweight="bold")
    for row, (alphabet, character) in enumerate(alphabets):
        images = load_character_images(alphabet, character, 4)
        y = 4.75 - row * 1.12
        label = alphabet.replace("_", " ").replace("(", "").replace(")", "")
        if alphabet == "Japanese_(hiragana)":
            label = "日文（平假名）"
        ax.text(0.25, y + 0.38, label, ha="left", va="center", fontsize=6.5)
        for col, image in enumerate(images):
            draw_image(ax, image, 1.7 + col * 0.85, y, 0.68, 0.68, "#B9BEC5", 0.7)

    ax.plot([5.35, 5.35], [0.25, 5.75], color="#D2D5D9", linewidth=0.8)
    ax.text(5.65, 5.7, "b  5-way 1-shot Episode示例", fontsize=9, fontweight="bold")
    ax.text(7.35, 5.25, "支持集：每类1张", color=COLORS["support"], ha="center", fontsize=7)
    ax.text(10.05, 5.25, "查询集：每类多张", color="#A56B13", ha="center", fontsize=7)

    episode_classes = [
        ("Gujarati", "character42"),
        ("Gujarati", "character45"),
        ("Gujarati", "character11"),
        ("Gujarati", "character16"),
        ("Gujarati", "character29"),
    ]
    for row, (alphabet, character) in enumerate(episode_classes):
        images = load_character_images(alphabet, character, 4)
        y = 4.35 - row * 0.82
        ax.text(5.8, y + 0.3, f"类别 {row + 1}", ha="left", va="center", fontsize=6.5)
        draw_image(ax, images[0], 6.85, y, 0.58, 0.58, COLORS["support"], 1.2)
        for col, image in enumerate(images[1:]):
            draw_image(ax, image, 8.55 + col * 0.78, y, 0.58, 0.58, COLORS["query"], 1.0)
    ax.add_patch(FancyArrowPatch((7.55, 2.45), (8.35, 2.45), arrowstyle="-|>", mutation_scale=10,
                                 color="#777777", linewidth=1.0))
    ax.text(8.7, 0.18, "训练、验证与测试使用不同的字符类别", ha="center", fontsize=6.6, color="#555555")
    export(fig, "fig01_dataset_episode")


def add_box(ax, xy, width, height, text, face, edge="#666666", fontsize=7):
    patch = FancyBboxPatch(
        xy, width, height, boxstyle="round,pad=0.025,rounding_size=0.04",
        facecolor=face, edgecolor=edge, linewidth=0.9,
    )
    ax.add_patch(patch)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha="center", va="center", fontsize=fontsize)
    return patch


def arrow(ax, start, end, color="#666666", style="-|>"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=10,
                                 linewidth=1.0, color=color))


def figure_method():
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2))
    for ax in axes:
        ax.set_xlim(0, 14)
        ax.set_ylim(0, 3.4)
        ax.axis("off")

    ax = axes[0]
    panel_label(ax, "a")
    ax.set_title("原始ProtoNet推理流程", loc="left", pad=8)
    add_box(ax, (0.2, 1.85), 1.35, 0.72, "支持集 $S$", "#E4EEF5", COLORS["support"])
    add_box(ax, (0.2, 0.62), 1.35, 0.72, "查询样本 $x_q$", "#F9EACF", COLORS["query"])
    add_box(ax, (2.2, 1.18), 1.45, 0.90, "特征编码器\n$f_\\theta$", "#F1F2F3", fontsize=7.2)
    add_box(ax, (4.35, 1.72), 2.55, 1.00,
            "计算类别原型\n$c_k=\\frac{1}{|S_k|}\\sum_{x_i\\in S_k} f_\\theta(x_i)$",
            "#E4EEF5", COLORS["support"], fontsize=6.8)
    add_box(ax, (7.55, 1.10), 2.75, 1.05,
            "计算平方欧氏距离\n$d_{qk}=\\|f_\\theta(x_q)-c_k\\|_2^2$",
            "#F1F2F3", fontsize=6.8)
    add_box(ax, (10.95, 1.10), 2.75, 1.05,
            "Softmax分类概率\n$p_k(x_q)=\\frac{e^{-d_{qk}}}{\\sum_j e^{-d_{qj}}}$",
            "#E8F2E8", "#609060", fontsize=6.8)
    arrow(ax, (1.55, 2.2), (2.2, 1.78)); arrow(ax, (1.55, 0.98), (2.2, 1.45))
    arrow(ax, (3.65, 1.75), (4.35, 2.20)); arrow(ax, (3.65, 1.42), (7.55, 1.42))
    arrow(ax, (6.90, 2.20), (7.55, 1.82)); arrow(ax, (10.30, 1.62), (10.95, 1.62))
    ax.text(1.88, 1.13, "共享权重", rotation=90, ha="center", va="center", fontsize=6.3, color="#666666")

    ax = axes[1]
    panel_label(ax, "b")
    ax.set_title("预测不确定性引导的选择性增强", loc="left", pad=8)
    add_box(ax, (0.12, 1.28), 1.35, 0.92, "原始查询\n$x_q$", "#F9EACF", COLORS["query"], fontsize=7.2)
    add_box(ax, (1.82, 1.28), 1.55, 0.92, "ProtoNet初始预测\n$p(x_q)=(p_1,\\ldots,p_N)$",
            "#F1F2F3", fontsize=6.7)
    add_box(ax, (3.72, 1.15), 2.25, 1.18,
            "计算归一化预测熵\n$u(x_q)=-\\frac{1}{\\log N}\\sum_{k=1}^{N}p_k\\log p_k$",
            "#F1F2F3", fontsize=6.7)
    add_box(ax, (6.32, 1.28), 1.55, 0.92,
            "选择高熵 Top 20%\n$Q_{0.2}=\\mathrm{Top}_{20\\%}(u)$",
            COLORS["light_signal"], COLORS["uncertainty"], fontsize=6.7)
    add_box(ax, (8.22, 1.28), 1.75, 0.92,
            "四方向平移\n$T_m(x_q),\ m=1,\\ldots,4$",
            "#F6E0DC", COLORS["uncertainty"], fontsize=6.7)
    add_box(ax, (10.32, 1.15), 2.05, 1.18,
            "多视图概率平均\n$\\bar p=\\frac{1}{5}\\sum_{m=0}^{4}p(T_m(x_q))$",
            "#F1F2F3", fontsize=6.7)
    add_box(ax, (12.72, 1.28), 1.12, 0.92, "最终预测\n$\\hat y=\\arg\\max_k\\bar p_k$",
            "#E8F2E8", "#609060", fontsize=6.7)
    for x1, x2 in [(1.47, 1.82), (3.37, 3.72), (5.97, 6.32), (7.87, 8.22),
                   (9.97, 10.32), (12.37, 12.72)]:
        arrow(ax, (x1, 1.74), (x2, 1.74))
    ax.text(9.75, 0.61, "低熵80%查询：直接保留初始概率 $p(x_q)$", ha="center",
            fontsize=6.4, color="#666666")
    arrow(ax, (6.32, 1.24), (13.25, 0.88), color="#999999")
    ax.text(10.1, 0.20, "理论查询视图计算量：$C=1+rM=1+0.2\\times4=1.8\\times$（全量增强为$5.0\\times$）",
            ha="center", fontsize=6.5,
            color=COLORS["uncertainty"], fontweight="bold")
    fig.subplots_adjust(hspace=0.48, left=0.05, right=0.985, top=0.95, bottom=0.07)
    export(fig, "fig02_method_comparison")


def figure_training():
    records = [json.loads(line) for line in (ROOT / "results/baseline_5way_1shot/trace.txt").read_text().splitlines() if line.strip()]
    epoch = np.array([r["epoch"] for r in records])
    train_loss = np.array([r["train"]["loss"] for r in records])
    val_loss = np.array([r["val"]["loss"] for r in records])
    train_acc = np.array([r["train"]["acc"] * 100 for r in records])
    val_acc = np.array([r["val"]["acc"] * 100 for r in records])
    best = int(np.argmin(val_loss))
    write_csv("training_curves.csv", ["epoch", "train_loss", "val_loss", "train_accuracy", "val_accuracy"], [
        {"epoch": int(e), "train_loss": tl, "val_loss": vl, "train_accuracy": ta, "val_accuracy": va}
        for e, tl, vl, ta, va in zip(epoch, train_loss, val_loss, train_acc, val_acc)
    ])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), constrained_layout=True)
    ax = axes[0]
    ax.plot(epoch, train_loss, color=COLORS["train"], label="训练损失")
    ax.plot(epoch, val_loss, color=COLORS["validation"], label="验证损失")
    ax.axvline(epoch[best], color="#555555", linestyle="--", linewidth=1)
    ax.set(xlabel="训练轮次", ylabel="损失", title="损失曲线\n蓝：训练  红：验证  虚线：最佳轮次88")
    ax.set_xlim(0, 130)
    ax.grid(alpha=0.2); panel_label(ax, "a")
    ax = axes[1]
    ax.plot(epoch, train_acc, color=COLORS["train"], label="训练准确率")
    ax.plot(epoch, val_acc, color=COLORS["validation"], label="验证准确率")
    ax.axvline(epoch[best], color="#555555", linestyle="--", linewidth=1)
    ax.set(xlabel="训练轮次", ylabel="准确率（%）", title="准确率曲线\n蓝：训练  红：验证  虚线：最佳轮次88")
    ax.set_xlim(0, 130)
    ax.grid(alpha=0.2); panel_label(ax, "b")
    export(fig, "fig03_training_curves")


def gain_ci(path):
    d = read_json(path)
    p = d["paired_accuracy_difference"]["uncertainty_minus_baseline"]
    return p["mean"] * 100, p["ci95_half_width"] * 100


def figure_ablation():
    ratio_paths = {
        10: "results/uncertainty_5way_1shot/ratio_10/summary.json",
        20: "results/uncertainty_5way_1shot/ratio_20/summary.json",
        30: "results/uncertainty_5way_1shot/directional_probability/summary.json",
        50: "results/uncertainty_5way_1shot/ratio_50/summary.json",
        100: "results/uncertainty_5way_1shot/ratio_100/summary.json",
    }
    ratios = list(ratio_paths)
    ratio_gain, ratio_ci, ratio_compute = [], [], []
    for ratio, path in ratio_paths.items():
        d = read_json(path); g, c = gain_ci(path)
        ratio_gain.append(g); ratio_ci.append(c)
        ratio_compute.append(d["methods"]["uncertainty"]["theoretical_query_view_multiplier"])

    view_paths = {
        1: "results/uncertainty_5way_1shot/views_1/summary.json",
        2: "results/uncertainty_5way_1shot/views_2/summary.json",
        3: "results/uncertainty_5way_1shot/views_3/summary.json",
        4: "results/uncertainty_5way_1shot/ratio_20/summary.json",
    }
    views = list(view_paths); view_gain, view_ci = zip(*(gain_ci(p) for p in view_paths.values()))
    metric_paths = {
        "预测熵": "results/uncertainty_5way_1shot/ratio_20/summary.json",
        "1-最大概率": "results/uncertainty_5way_1shot/metric_max_probability/summary.json",
        "1-Top-2间隔": "results/uncertainty_5way_1shot/metric_top2_margin/summary.json",
    }
    metric_names = list(metric_paths); metric_gain, metric_ci = zip(*(gain_ci(p) for p in metric_paths.values()))
    rows = []
    rows += [{"study": "selection_ratio", "setting": r, "gain_pp": g, "ci95_half_width_pp": c, "compute_multiplier": m}
             for r, g, c, m in zip(ratios, ratio_gain, ratio_ci, ratio_compute)]
    rows += [{"study": "views", "setting": v, "gain_pp": g, "ci95_half_width_pp": c, "compute_multiplier": 1 + 0.2 * v}
             for v, g, c in zip(views, view_gain, view_ci)]
    rows += [{"study": "metric", "setting": n, "gain_pp": g, "ci95_half_width_pp": c, "compute_multiplier": 1.8}
             for n, g, c in zip(metric_names, metric_gain, metric_ci)]
    write_csv("ablation_results.csv", list(rows[0]), rows)

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65))
    ax = axes[0]
    ax.errorbar(ratios, ratio_gain, yerr=ratio_ci, color=COLORS["uncertainty"], marker="o", capsize=2.5)
    ax.scatter([20], [ratio_gain[1]], s=48, facecolor="white", edgecolor=COLORS["uncertainty"], linewidth=1.5, zorder=4)
    ax.set(xlabel="选择比例（%）", ylabel="相对基线提升（百分点）", title="选择比例（选定20%）")
    ax.set_xticks(ratios); ax.grid(alpha=0.2); panel_label(ax, "a")
    ax = axes[1]
    ax.errorbar(views, view_gain, yerr=view_ci, color=COLORS["uncertainty"], marker="o", capsize=2.5)
    ax.set(xlabel="额外视图数", title="增强视图数")
    ax.set_xticks(views); ax.grid(alpha=0.2); panel_label(ax, "b")
    ax = axes[2]
    y = np.arange(len(metric_names))
    ax.errorbar(metric_gain, y, xerr=metric_ci, fmt="o", color=COLORS["uncertainty"], capsize=2.5)
    ax.set_yticks(y, metric_names); ax.invert_yaxis()
    ax.set(xlabel="相对基线提升（百分点）", title="不确定性指标")
    ax.grid(axis="x", alpha=0.2); panel_label(ax, "c")
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.22, top=0.84, wspace=0.48)
    export(fig, "fig04_ablation")


def collect_final(task):
    root = ROOT / f"results/final_test_{task}way_1shot"
    rows = []
    for seed in [1234, 2024, 3407]:
        d = json.loads((root / f"seed_{seed}" / "summary.json").read_text())
        for method in ["baseline", "random", "uncertainty", "full"]:
            rows.append({
                "task": f"{task}-way 1-shot", "seed": seed, "method": method,
                "accuracy_percent": d["methods"][method]["accuracy_mean"] * 100,
                "episode_ci95_half_width_pp": d["methods"][method]["accuracy_ci95_half_width"] * 100,
                "compute_multiplier": d["methods"][method]["theoretical_query_view_multiplier"],
            })
    return rows


def figure_final_performance():
    rows = collect_final(5) + collect_final(20)
    write_csv("final_test_performance.csv", list(rows[0]), rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    methods = ["baseline", "random", "uncertainty", "full"]
    x = np.arange(4)
    for ax, task in zip(axes, ["5-way 1-shot", "20-way 1-shot"]):
        subset = [r for r in rows if r["task"] == task]
        for seed in [1234, 2024, 3407]:
            values = [next(r["accuracy_percent"] for r in subset if r["seed"] == seed and r["method"] == m) for m in methods]
            ax.plot(x, values, color="#B8BDC4", linewidth=0.9, marker="o", markersize=3, zorder=1)
        means = [np.mean([r["accuracy_percent"] for r in subset if r["method"] == m]) for m in methods]
        sds = [np.std([r["accuracy_percent"] for r in subset if r["method"] == m], ddof=1) for m in methods]
        for i, m in enumerate(methods):
            ax.errorbar(i, means[i], yerr=sds[i], fmt="o", markersize=6, capsize=3,
                        color=COLORS[m], markeredgecolor="white", markeredgewidth=0.7, zorder=3)
        ax.set_xticks(x, ["基线", "随机20%", "不确定性20%", "全量"], rotation=15, ha="right",
                      rotation_mode="anchor")
        ax.set_ylabel("测试准确率（%）")
        gain_label = "+0.238±0.021 pp" if task.startswith("5-") else "+0.527±0.027 pp"
        ax.set_title(f"{task}\n不确定性增强平均提升 {gain_label}")
        ax.grid(axis="y", alpha=0.2)
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    export(fig, "fig05_final_performance")


def figure_compute_tradeoff():
    rows = collect_final(5) + collect_final(20)
    methods = ["baseline", "random", "uncertainty", "full"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    for ax, task in zip(axes, ["5-way 1-shot", "20-way 1-shot"]):
        subset = [r for r in rows if r["task"] == task]
        baseline = np.mean([r["accuracy_percent"] for r in subset if r["method"] == "baseline"])
        for method in methods:
            values = [r["accuracy_percent"] for r in subset if r["method"] == method]
            gain = np.mean(values) - baseline
            sd = np.std(np.array(values) - np.array([r["accuracy_percent"] for r in subset if r["method"] == "baseline"]), ddof=1)
            compute = next(r["compute_multiplier"] for r in subset if r["method"] == method)
            ax.errorbar(compute, gain, yerr=sd if method != "baseline" else 0, fmt="o", markersize=7,
                        capsize=3, color=COLORS[method], markeredgecolor="white", markeredgewidth=0.7)
        ax.set(xlabel="理论查询视图计算倍率", ylabel="相对基线提升（百分点）", title=task)
        ax.set_xticks([1.0, 1.8, 5.0]); ax.grid(alpha=0.2)
    panel_label(axes[0], "a"); panel_label(axes[1], "b")
    handles = [Line2D([], [], marker="o", linestyle="None", markersize=5,
                      markerfacecolor=COLORS[m], markeredgecolor="white") for m in methods]
    fig.legend(handles, [METHOD_LABELS[m] for m in methods], loc="upper center", ncol=4,
               bbox_to_anchor=(0.5, 1.04), frameon=False)
    export(fig, "fig06_compute_tradeoff")


def figure_uncertainty_diagnostic():
    seeds = [1234, 2024, 3407]
    paths = [
        "results/uncertainty_5way_1shot/ratio_20/summary.json",
        "results/multiseed_5way_1shot/seed_2024/validation/summary.json",
        "results/multiseed_5way_1shot/seed_3407/validation/summary.json",
    ]
    selected, unselected = [], []
    for path in paths:
        d = read_json(path)["diagnostics"]
        selected.append(d["uncertainty_selected_baseline_error_rate"]["mean"] * 100)
        unselected.append(d["uncertainty_unselected_baseline_error_rate"]["mean"] * 100)
    rows = [{"seed": s, "selected_high_entropy_error_percent": a, "unselected_error_percent": b}
            for s, a, b in zip(seeds, selected, unselected)]
    write_csv("uncertainty_diagnostic.csv", list(rows[0]), rows)
    fig, ax = plt.subplots(figsize=(3.8, 2.8), constrained_layout=True)
    x = np.array([0, 1])
    for a, b in zip(selected, unselected):
        ax.plot(x, [a, b], color="#B8BDC4", marker="o", markersize=3, linewidth=0.9)
    means = [np.mean(selected), np.mean(unselected)]
    sds = [np.std(selected, ddof=1), np.std(unselected, ddof=1)]
    ax.errorbar(x, means, yerr=sds, fmt="o", markersize=7, capsize=3, color=COLORS["uncertainty"],
                markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    ax.set_xticks(x, ["被选中的高熵20%", "未选中的80%"])
    ax.set_ylabel("基线错误率（%）")
    ax.set_title("预测熵对困难查询样本的识别能力")
    ax.grid(axis="y", alpha=0.2)
    export(fig, "fig07_uncertainty_diagnostic")


def main():
    figure_dataset_episode()
    figure_method()
    figure_training()
    figure_ablation()
    figure_final_performance()
    figure_compute_tradeoff()
    figure_uncertainty_diagnostic()
    print(f"已生成论文图片：{OUT}")


if __name__ == "__main__":
    main()
