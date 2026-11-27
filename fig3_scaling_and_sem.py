"""Fig. 3：配送规模关系 + SEM路径 + 直接/两步关联（思路示例）。

输入统一为 prepared_data。总排放直接使用先前研究提供的变量，
不在这里用PDE×订单量回算总排放。SEM系数来自已整理的模型结果。
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import statsmodels.api as sm
from plot_helpers import set_style, save_figure


def _power_law(ax, x, y):
    """log(E)=a+b*log(N)，采用HC3协方差展示斜率和拟合区间。"""
    x, y = np.asarray(x), np.asarray(y)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[keep], y[keep]
    model = sm.OLS(np.log(y), sm.add_constant(np.log(x))).fit(cov_type="HC3")
    grid = np.geomspace(x.min(), x.max(), 150)
    design = sm.add_constant(np.log(grid))
    interval = model.get_prediction(design).conf_int()
    ax.scatter(x, y, s=8, color="#4385AC", alpha=.6, edgecolors="none")
    ax.plot(grid, np.exp(model.predict(design)), color="#C85D55", label="Power law")
    ax.fill_between(grid, np.exp(interval[:, 0]), np.exp(interval[:, 1]),
                    color="#C85D55", alpha=.15, linewidth=0)
    reference = np.exp(np.mean(np.log(y / x))) * grid
    ax.plot(grid, reference, "--", color="gray", label="Proportional reference")
    ci = model.conf_int()[1]
    ax.set(xscale="log", yscale="log")
    ax.set_title(f"Slope = {model.params[1]:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")


def _pde_association(ax, x, y):
    """并列画线性、对数、幂律拟合，只表示跨城市关联。"""
    x, y = np.asarray(x), np.asarray(y)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x, y = x[keep], y[keep]
    grid = np.linspace(x.min(), x.max(), 150)
    linear = np.polyfit(x, y, 1)
    logarithmic = np.polyfit(np.log(x), y, 1)
    power = np.polyfit(np.log(x), np.log(y), 1)
    ax.scatter(x, y, s=8, color="#4385AC", alpha=.6, edgecolors="none")
    ax.plot(grid, np.polyval(linear, grid), color="#9270AD", label="Linear")
    ax.plot(grid, np.polyval(logarithmic, np.log(grid)), color="#4B9C67", label="Log")
    ax.plot(grid, np.exp(np.polyval(power, np.log(grid))), color="#C85D55", label="Power")


def _sem_network(ax, nodes, paths):
    """按输入坐标画路径图；不在本脚本重新拟合SEM。"""
    nodes = nodes.set_index("id")
    for edge in paths.itertuples():
        source, target = nodes.loc[edge.source], nodes.loc[edge.target]
        color = "#C85D55" if edge.beta >= 0 else "#4385AC"
        arrow = FancyArrowPatch(
            (source.x, source.y), (target.x, target.y),
            arrowstyle="-|>", mutation_scale=9, shrinkA=14, shrinkB=14,
            color=color, linewidth=.6 + abs(edge.beta),
            linestyle="-" if edge.p < .05 else "--",
            connectionstyle="arc3,rad=0.03",
        )
        ax.add_patch(arrow)
        ax.text((source.x + target.x) / 2, (source.y + target.y) / 2,
                f"{edge.beta:.2f}", fontsize=5.5, color=color)
    for node in nodes.itertuples():
        ax.add_patch(FancyBboxPatch((node.x-.08, node.y-.035), .16, .07,
                     boxstyle="round,pad=0.01", facecolor="#EFF3F6",
                     edgecolor="#8A959D", linewidth=.5))
        ax.text(node.x, node.y, node.label, ha="center", va="center", fontsize=5.5)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")


def _association_table(paths, mediator="N", outcome="PDE"):
    """两步关联=上游→订单量的系数 × 订单量→PDE的系数。"""
    direct = paths[paths.target.eq(outcome)].set_index("source")
    upstream = paths[paths.target.eq(mediator)].set_index("source")
    downstream = paths.loc[paths.source.eq(mediator) & paths.target.eq(outcome), "beta"].iloc[0]
    variables = sorted((set(direct.index) | set(upstream.index)) - {mediator})
    return pd.DataFrame({
        "variable": variables,
        "direct": [direct.beta.get(v, np.nan) for v in variables],
        "direct_p": [direct.p.get(v, np.nan) for v in variables],
        "two_step": [upstream.beta.get(v, np.nan) * downstream for v in variables],
    })


def _association_bars(ax, effects):
    y = np.arange(len(effects))
    for column, offset, alpha in [("direct", -.17, 1), ("two_step", .17, .35)]:
        values = effects[column].to_numpy()
        colors = ["#C85D55" if v >= 0 else "#4385AC" for v in values]
        ax.barh(y+offset, values, height=.3, color=colors, alpha=alpha)
    ax.set_yticks(y, effects.variable)
    ax.invert_yaxis()
    ax.axvline(0, color="gray", linewidth=.5)
    ax.set_xlabel("Standardized association")
    ax.legend(handles=[Patch(color="gray", label="Direct"),
                       Patch(color="gray", alpha=.35, label="Two-step")], frameon=False)
    # 两步关联只是路径系数乘积，这里不赋予P值或显著性星号。


def plot_fig3(prepared_data, output_dir="figures"):
    set_style()
    city = prepared_data["city_data"]
    paths = prepared_data["sem_paths"]
    nodes = prepared_data["sem_nodes"]
    fig = plt.figure(figsize=(11, 8))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.2], hspace=.45, wspace=.35)
    top = [fig.add_subplot(grid[0, j]) for j in range(3)]
    _power_law(top[0], city.N / 1e8, city.total_ghg_kg / 1e6)
    top[0].set(xlabel="Total deliveries (10$^8$ orders)", ylabel="Total GHG (kt CO$_2$e)")
    _pde_association(top[1], city.annual_orders_per_resident, city.PDE_g / 1000)
    top[1].set(xlabel="Annual orders per resident", ylabel="PDE (kg CO$_2$e per order)")
    _pde_association(top[2], city.N / 1e8, city.PDE_g / 1000)
    top[2].set(xlabel="Total deliveries (10$^8$ orders)", ylabel="PDE (kg CO$_2$e per order)")
    top[2].legend(frameon=False)
    network = fig.add_subplot(grid[1, :2])
    _sem_network(network, nodes, paths)
    network.set_title("b  Conditional SEM associations", loc="left")
    bars = fig.add_subplot(grid[1, 2])
    effects = _association_table(paths, prepared_data.get("sem_mediator", "N"),
                                prepared_data.get("sem_outcome", "PDE"))
    _association_bars(bars, effects)
    bars.set_title("c  Direct and two-step associations", loc="left")
    fig.text(.02, .98, "a", fontsize=10, weight="bold", va="top")
    fig.subplots_adjust(left=.08, right=.98, bottom=.08, top=.94)
    return save_figure(fig, "Fig3_scaling_and_SEM", output_dir)
