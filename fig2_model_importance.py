"""Fig. 2：从留出城市 SHAP 值展示三个结果的重要性；不重新训练模型。"""
import numpy as np
import matplotlib.pyplot as plt

from plot_helpers import (
    GROUPS, LABELS, GROUP_COLORS,
    feature_group, set_style, save_figure, normalized_importance,
)


def plot_fig2(prepared_data, output_dir="figures"):
    """heldout_shap 的每个 DataFrame：行是城市，列仅为特征的有符号 SHAP。"""
    set_style()
    heldout = prepared_data["heldout_shap"]
    targets = ["PDE", "N", "annual_orders_per_resident"]
    titles = {
        "PDE": "Per-delivery emission",
        "N": "Total number of deliveries",
        "annual_orders_per_resident": "Annual online food orders per resident",
    }
    categories = list(GROUPS)
    fig, axes = plt.subplots(
        3, 2, figsize=(180 / 25.4, 230 / 25.4),
        gridspec_kw={"width_ratios": [1.65, 1]},
    )
    fig.subplots_adjust(left=.32, right=.96, bottom=.065, top=.955,
                        hspace=.42, wspace=.50)

    for row_index, target in enumerate(targets):
        shap_values = heldout[target]
        # 正确次序：每个贡献先取绝对值，再跨城市平均，最后归一为 100%。
        # 不能先平均有符号贡献，否则正负抵消会改变重要性。
        importance = normalized_importance(shap_values)
        ordered = importance.sort_values(ascending=True)
        bar_ax, donut_ax = axes[row_index]
        y = np.arange(len(ordered))
        bar_colours = [GROUP_COLORS[feature_group(f)] for f in ordered.index]
        bar_ax.barh(y, ordered.to_numpy(), height=.73, color=bar_colours,
                    edgecolor="#555555", linewidth=.35)
        bar_ax.set_yticks(y, [LABELS.get(f, f) for f in ordered.index], fontsize=5.8)
        bar_ax.set_ylim(-.65, len(ordered) - .35)
        bar_ax.set_xlim(0, max(float(ordered.max()) * 1.09, 1))
        bar_ax.set_xlabel("Relative importance (%)", fontsize=6.5)
        bar_ax.set_title(titles[target], loc="left", fontsize=7.3,
                         fontweight="bold", pad=7)
        bar_ax.tick_params(axis="y", length=0, pad=3)
        bar_ax.tick_params(axis="x", labelsize=6)
        bar_ax.grid(axis="x", linewidth=.35, alpha=.20)
        bar_ax.set_axisbelow(True)
        bar_ax.text(-.72, 1.035, "abc"[row_index], transform=bar_ax.transAxes,
                    fontsize=8, fontweight="bold", va="bottom")

        # 类别只用于展示汇总；AQI 的类别由共同 helper 统一为 Built。
        # 每类份额等于该类所有单项份额之和，不重新拟合或归因。
        category_share = {group: 0.0 for group in categories}
        for feature, value in importance.items():
            category_share[feature_group(feature)] += float(value)
        sizes = [category_share[group] for group in categories]
        _, _, percentages = donut_ax.pie(
            sizes,
            colors=[GROUP_COLORS[group] for group in categories],
            startangle=90,
            labels=categories,
            labeldistance=1.10,
            autopct=lambda value: f"{value:.1f}%",
            pctdistance=.82,
            textprops={"fontsize": 6.2},
            wedgeprops={"width": .34, "edgecolor": "white", "linewidth": .6},
        )
        for text in percentages:
            text.set_color("black")
            text.set_fontweight("bold")
            text.set_fontsize(6)
        donut_ax.set_aspect("equal")
        donut_ax.set_title("Category shares", fontsize=6.7, pad=5)

    fig.text(.53, .018,
             "Normalized mean absolute held-out SHAP; category shares sum feature shares.\n"
             "Air-quality days are grouped with the built environment for display.",
             ha="center", fontsize=6)
    return save_figure(fig, "Fig2_model_importance", output_dir)
