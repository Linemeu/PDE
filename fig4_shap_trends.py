"""Fig. 4：12个SHAP趋势面板，四类标题带，示意代码。"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
from plot_helpers import (
    BAND_COLORS, TREND_COLORS, feature_group, set_style,
    normalized_importance, save_figure,
)

# 只列变量名、缩放方式与标签，不提供实际数据。
PANELS = [
    ("Annual rainfall", "Annual rainfall", 1e-4, r"Source scale ($\times10^4$)"),
    ("Storm days", "Heavy-rain days", 1, "Days per year"),
    ("Days_of_extreme_heat", "Extreme-heat days", 1, "Days per year"),
    ("Temperature", "Mean annual temperature", 1, r"$^{\circ}$C"),
    ("Days_of_extreme_cold", "Extreme-cold days", 1, "Days per year"),
    ("Days with AQI>100", "Poor-air-quality days", 1, "Days per year (AQI >100)"),
    ("Road density", "Road-network density", 1, r"km km$^{-2}$"),
    ("Catering outlet density", "Catering-outlet density", 1, r"Outlets km$^{-2}$"),
    ("fuel_motor_index", "Fuel-motor index", 1, "Index"),
    ("Disposable income per capita", "Disposable income\nper capita", 1e-4, r"$10^4$ CNY person$^{-1}$ yr$^{-1}$"),
    ("Unemployment rate", "Unemployment rate", 1, "%"),
    ("TGDP_ratio", "Tertiary-sector share", 1, "% of GDP"),
]


def plot_fig4(prepared_data, output_dir="figures"):
    set_style()
    city = prepared_data["city_data"]
    # 此表是逐城市有符号留出SHAP的重复平均，与重要性表的计算不同。
    city_shap = prepared_data["city_shap_mean"].reindex(city.index)
    curves = prepared_data["shap_curves"]
    importance = normalized_importance(prepared_data["heldout_shap"]["PDE"])
    fig = plt.figure(figsize=(180/25.4, 170/25.4))

    def header(row, start_col, columns, group, text):
        x, y = (12.3+41*start_col)/180, [163, 111, 59][row]/170
        width = (41*columns-1)/180
        fig.add_artist(Rectangle((x, y), width, 5.5/170,
                       transform=fig.transFigure, facecolor=BAND_COLORS[group],
                       edgecolor="#A8ADB2", linewidth=.5))
        fig.text(x+width/2, y+2.75/170, text, ha="center", va="center",
                 fontsize=5.7, weight="bold", linespacing=1)

    header(0, 0, 4, "Natural environment", "I  Natural environment")
    header(1, 0, 1, "Natural environment", "I  Natural environment\n(continued)")
    header(1, 1, 3, "Built environment", "II  Built environment")
    header(2, 0, 1, "Technology", "III  Technology")
    header(2, 1, 3, "Socioeconomic", "IV  Socioeconomic")

    for k, (feature, title, scale, unit) in enumerate(PANELS):
        row, col = divmod(k, 4)
        x0, y0 = 16+41*col, [124, 72, 20][row]
        ax = fig.add_axes([x0/180, y0/170, 34.7/180, 29.3/170])
        q = curves[curves.feature.eq(feature)].sort_values("x")
        grid = q.x.to_numpy()*scale
        x = city[feature].to_numpy()*scale
        phi = city_shap[feature].to_numpy()
        keep = (x >= grid.min()) & (x <= grid.max())
        color = TREND_COLORS[feature_group(feature)]
        ax.scatter(x[keep], phi[keep], s=2.6, color="#839BA9", alpha=.35, edgecolors="none")
        ax.fill_between(grid, q.pointwise_low_g.to_numpy(), q.pointwise_high_g.to_numpy(),
                        color=color, alpha=.18, linewidth=0)
        ax.plot(grid, q.shap_bootstrap_median_g.to_numpy(), color=color, linewidth=1.0)
        ax.plot(grid, q.crossfit_trend_g.to_numpy(), color="#515A62",
                linewidth=.7, linestyle=(0, (2.3, 1.8)))
        ax.axhline(0, color="#9AA1A7", linewidth=.4, linestyle=":")
        ax.set_xlim(grid.min(), grid.max())
        ax.set_xlabel(unit, fontsize=5.3, labelpad=2)
        ax.tick_params(labelsize=5.2, length=2, pad=2)
        ax.locator_params(axis="x", nbins=3)
        ax.locator_params(axis="y", nbins=3)
        ax.grid(axis="y", color="#E4E8EB", linewidth=.35)
        ax.text(-.035, 1.06, chr(97+k), transform=ax.transAxes, fontsize=7, weight="bold")
        ax.text(1, 1.06, f"{importance[feature]:.1f}%", transform=ax.transAxes,
                fontsize=5.5, ha="right")
        fig.text((x0+34.7/2)/180, (y0+36.2)/170, title, fontsize=6.1,
                 ha="center", va="center", weight="bold", linespacing=1)

    fig.text(.018, .55, "SHAP contribution to predicted PDE (g CO$_2$e per order)",
             rotation=90, ha="center", va="center", fontsize=6)
    handles = [
        Line2D([], [], marker="o", ls="none", ms=2.5, color="#839BA9", label="Held-out city SHAP"),
        Line2D([], [], color="#D35450", label="Bootstrap median trend"),
        Patch(facecolor="#447EA5", alpha=.18, label="95% pointwise interval"),
        Line2D([], [], color="#515A62", ls="--", label="Cross-fitted smooth trend"),
    ]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.54, .04),
               frameon=False, fontsize=5.1, handlelength=1.7)
    fig.text(.07, .015, "Percentages use all 22 model predictors, not only these 12 panels.", fontsize=5)
    # 曲线与区间在上游已经整理好；此处不重新平滑、不补造P值或阈值。
    return save_figure(fig, "Fig4_SHAP_12_panels", output_dir)
