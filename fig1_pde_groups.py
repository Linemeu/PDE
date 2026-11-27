"""Fig. 1：用预先整理的分组数据画 PDE 比较；不拟合模型或重新检验。"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_helpers import (
    GROUPS, LABELS, GROUP_COLORS, BAND_COLORS,
    feature_group, set_style, save_figure,
)


def plot_fig1(prepared_data, output_dir="figures"):
    """输入 grouped_pde、group_summary、group_tests，可选 fig1_features。"""
    set_style()
    points = prepared_data["grouped_pde"]
    summary = prepared_data["group_summary"]
    tests = prepared_data["group_tests"].set_index("feature")
    default = [f for items in GROUPS.values() for f in items
               if f != "Unemployment rate"]
    features = list(prepared_data.get("fig1_features", default))
    if len(features) != 21:
        raise ValueError("Fig. 1 requires 21 ordered features for the 3 × 7 layout.")
    levels = ["Low", "Medium", "High"]
    colours = ["#2676A5", "#3B947C", "#C38635"]
    rng = np.random.default_rng(2026)  # 只控制散点横向抖动。
    fig, axes = plt.subplots(3, 7, figsize=(300 / 25.4, 185 / 25.4))
    fig.subplots_adjust(left=.055, right=.985, bottom=.10, top=.88,
                        wspace=.50, hspace=1.02)

    for i, (ax, feature) in enumerate(zip(axes.flat, features)):
        block = points.loc[points["feature"].eq(feature)]
        rows = summary.loc[summary["feature"].eq(feature)].set_index("group")
        values = [block.loc[block["group"].eq(g), "PDE_g"].dropna().to_numpy()
                  for g in levels]
        boxes = ax.boxplot(values, positions=np.arange(3), widths=.45,
                           patch_artist=True, showfliers=False,
                           medianprops={"color": "#444444", "linewidth": .7},
                           whiskerprops={"linewidth": .6},
                           capprops={"linewidth": .6})
        labels = []
        for j, (group, values_j, colour) in enumerate(zip(levels, values, colours)):
            boxes["boxes"][j].set(facecolor=colour, alpha=.18,
                                  edgecolor=colour, linewidth=.7)
            ax.scatter(j + rng.uniform(-.17, .10, len(values_j)), values_j,
                       s=3, color=colour, alpha=.32, edgecolors="none", zorder=2)
            row = rows.loc[group]
            mean, lo, hi = float(row["mean"]), float(row["ci_low"]), float(row["ci_high"])
            # 均值和区间直接读取预先整理结果，不能由本图重新 bootstrap。
            ax.errorbar(j + .20, mean, yerr=[[mean - lo], [hi - mean]],
                        fmt="D", markersize=2.7, color="#202020",
                        elinewidth=.8, capsize=2, capthick=.7, zorder=4)
            if "letter" in rows.columns and isinstance(row["letter"], str):
                ax.annotate(row["letter"], (j + .20, hi), xytext=(0, 3),
                            textcoords="offset points", ha="center", fontsize=6)
            labels.append(f"{group}\n(n={int(row['n'])})")
        q = float(tests.loc[feature, "q"])
        ax.text(.98, .98, "q < 0.001" if q < .001 else f"q = {q:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=5.5)
        ax.set_xticks(np.arange(3), labels, fontsize=5.5)
        ax.set_xlim(-.50, 2.55)
        ax.margins(y=.24)  # 为显著性字母和 q 值留出空间。
        ax.set_title(LABELS.get(feature, feature), fontsize=6.4, pad=7)
        ax.text(-.15, 1.09, chr(97 + i), transform=ax.transAxes,
                fontweight="bold", fontsize=7)
        ax.grid(axis="y", linewidth=.35, alpha=.25)
        if i % 7 == 0:
            ax.set_ylabel("PDE (g CO$_2$e per order)", fontsize=6.4)

    # 每行按连续的类别片段加标题带；跨行类别可以重复标题。
    for row_index in range(3):
        row_features = features[row_index * 7:(row_index + 1) * 7]
        start = 0
        while start < 7:
            group = feature_group(row_features[start])
            end = start + 1
            while end < 7 and feature_group(row_features[end]) == group:
                end += 1
            left = axes[row_index, start].get_position()
            right = axes[row_index, end - 1].get_position()
            y, height = left.y1 + .052, .024
            fig.add_artist(Rectangle((left.x0, y), right.x1 - left.x0, height,
                transform=fig.transFigure, facecolor=BAND_COLORS[group],
                edgecolor=GROUP_COLORS[group], linewidth=.6))
            fig.text((left.x0 + right.x1) / 2, y + height / 2, group,
                     ha="center", va="center", fontsize=6.2, fontweight="bold")
            start = end
    fig.text(.52, .025, "Dots: cities   Boxes: median and quartiles   "
             "Diamonds and whiskers: supplied mean and 95% interval",
             ha="center", fontsize=6)
    return save_figure(fig, "Fig1_PDE_groups", output_dir)
