"""
可视化模块
生成路网地图、OD 热力图、拥堵趋势图、预测对比图等。
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 无头模式
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.font_manager as fm
import seaborn as sns
import folium
from folium.plugins import HeatMap
from config import (
    TARGET_LON,
    TARGET_LAT,
    TARGET_NAME,
    COLLECTION_RADIUS,
    MORNING_PEAK,
    EVENING_PEAK,
    CONGESTION_LEVELS,
    OUTPUT_DIR,
    ROAD_SEGMENTS_CSV,
    ROAD_NODES_CSV,
    CONGESTION_HOURLY_CSV,
    CONGESTION_DAILY_CSV,
    CONGESTION_DIR,
    OD_MATRIX_CSV,
    ensure_dirs,
)

warnings.filterwarnings("ignore", category=UserWarning)

# ---- 样式设置（中文字体 + seaborn 统一配置） ----
_chinese_fonts = ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
_available = {f.name for f in fm.fontManager.ttflist}
CN_FONT = next((f for f in _chinese_fonts if f in _available), "sans-serif")
print(f"[visualization] 使用中文字体: {CN_FONT}")

plt.rcParams.update({
    "font.sans-serif": [CN_FONT, "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "figure.figsize": (12, 6),
})

# seaborn 也必须显式指定中文字体，否则 sns.heatmap 标签仍会显示方框
sns.set_theme(style="whitegrid", font=CN_FONT, rc={
    "font.sans-serif": [CN_FONT, "DejaVu Sans", "Arial"],
    "axes.unicode_minus": False,
})

# 配色
COLORS = {
    "畅通": "#2ecc71",
    "缓行": "#f1c40f",
    "拥堵": "#e67e22",
    "严重拥堵": "#e74c3c",
    "畅通_hex": "#2ecc71",
    "缓行_hex": "#f1c40f",
    "拥堵_hex": "#e67e22",
    "严重拥堵_hex": "#e74c3c",
}


def plot_road_network_map():
    """生成路网交互地图 (folium)"""
    print("\n  [1/5] 生成路网地图...")
    ensure_dirs()

    m = folium.Map(
        location=[TARGET_LAT, TARGET_LON],
        zoom_start=14,
        tiles="cartodbpositron",
    )

    # 目标区域标记
    folium.Marker(
        [TARGET_LAT, TARGET_LON],
        popup=TARGET_NAME,
        icon=folium.Icon(color="red", icon="university", prefix="fa"),
    ).add_to(m)

    # 采集范围圈
    folium.Circle(
        [TARGET_LAT, TARGET_LON],
        radius=COLLECTION_RADIUS,
        color="#3498db",
        fill=True,
        fill_opacity=0.08,
        weight=1,
        popup=f"采集范围 {COLLECTION_RADIUS}m",
    ).add_to(m)

    # 加载路网并绘制
    if os.path.exists(ROAD_SEGMENTS_CSV):
        seg_df = pd.read_csv(ROAD_SEGMENTS_CSV, encoding="utf-8-sig")
        status_colors = {0: "#95a5a6", 1: "#2ecc71", 2: "#f1c40f", 3: "#e67e22", 4: "#e74c3c"}

        for _, road in seg_df.iterrows():
            polyline = road.get("polyline", "")
            if not polyline or pd.isna(polyline):
                continue
            points = []
            for pt in polyline.split(";"):
                try:
                    lon, lat = map(float, pt.split(","))
                    points.append([lat, lon])
                except (ValueError, IndexError):
                    continue
            if len(points) >= 2:
                status = int(road.get("status", 0))
                color = status_colors.get(status, "#95a5a6")
                folium.PolyLine(
                    points,
                    color=color,
                    weight=3,
                    opacity=0.7,
                    popup=f"{road.get('road_name', '')} | 状态: {status}",
                ).add_to(m)

    # 图例
    legend_html = """
    <div style="position: fixed; bottom: 50px; left: 50px; z-index: 1000;
                background: white; padding: 10px; border-radius: 5px;
                box-shadow: 0 0 10px rgba(0,0,0,0.1); font-size: 12px;">
    <b>路网状态</b><br>
    <span style="color:#2ecc71;">●</span> 畅通<br>
    <span style="color:#f1c40f;">●</span> 缓行<br>
    <span style="color:#e67e22;">●</span> 拥堵<br>
    <span style="color:#e74c3c;">●</span> 严重拥堵<br>
    <span style="color:#95a5a6;">●</span> 未知
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    path = os.path.join(OUTPUT_DIR, "road_network_map.html")
    m.save(path)
    print(f"    -> {path}")


def plot_od_heatmap():
    """生成分时段 OD 热力图（4时段对比）"""
    print("\n  [2/5] 生成 OD 热力图（4时段对比）...")

    # 尝试加载分时段 OD 矩阵
    period_files = {
        "morning_peak": ("早高峰 (7-9点)", "#e74c3c"),
        "daytime_off":  ("日间平峰 (10-16点)", "#f39c12"),
        "evening_peak": ("晚高峰 (17-19点)", "#c0392b"),
        "night_valley": ("夜间低谷 (21-6点)", "#3498db"),
    }

    from config import OD_MATRIX_DIR
    loaded = {}
    for pk, (label, color) in period_files.items():
        sp = os.path.join(OD_MATRIX_DIR, f"od_{pk}_square.csv")
        if os.path.exists(sp):
            loaded[pk] = (pd.read_csv(sp, encoding="utf-8-sig", index_col=0), label, color)

    if not loaded:
        # 回退到旧版单矩阵
        square_path = os.path.join(OD_MATRIX_DIR, "od_matrix_square.csv")
        if not os.path.exists(square_path):
            print("    [!] OD 矩阵数据不存在，跳过")
            return
        od_mat = pd.read_csv(square_path, encoding="utf-8-sig", index_col=0)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        sns.heatmap(od_mat * 100, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax1,
                     cbar_kws={"label": "流量占比 (%)"}, linewidths=0.5, linecolor="#fff")
        ax1.set_title("OD 矩阵 — 流量权重 (%)", fontweight="bold")
        zone_flow = od_mat.sum(axis=1).sort_values(ascending=False)
        colors_bar = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(zone_flow)))
        ax2.barh(range(len(zone_flow)), zone_flow.values * 100, color=colors_bar, edgecolor="white")
        ax2.set_yticks(range(len(zone_flow)))
        ax2.set_yticklabels(zone_flow.index)
        ax2.set_xlabel("总流量权重 (%)")
        ax2.set_title("各小区 OD 流量总和", fontweight="bold")
        ax2.invert_yaxis()
        plt.tight_layout()
        path = os.path.join(OUTPUT_DIR, "od_heatmap.png")
        fig.savefig(path)
        plt.close(fig)
        print(f"    -> {path}")
        return

    # 4时段对比图
    n = len(loaded)
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()

    for idx, (pk, (od_mat, label, color)) in enumerate(loaded.items()):
        ax = axes[idx]
        sns.heatmap(od_mat * 100, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
                     cbar_kws={"label": "流量占比 (%)"}, linewidths=0.5, linecolor="#fff",
                     vmin=0, vmax=od_mat.values.max() * 100 * 1.1 if od_mat.values.max() > 0 else 1)
        ax.set_title(f"{label}", fontweight="bold", color=color, fontsize=13)

    # 如果只有3个，隐藏第4个
    if n < 4:
        for idx in range(n, 4):
            axes[idx].set_visible(False)

    fig.suptitle("分时段 OD 矩阵对比（流量权重 %）", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "od_heatmap_periods.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"    -> {path}")

    # 额外: 区域产出/吸引对比柱状图
    fig2, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(od_mat.index))
    width = 0.2
    for idx, (pk, (od_mat, label, color)) in enumerate(loaded.items()):
        production = od_mat.sum(axis=1).values * 100
        ax.bar(x + idx * width, production, width, label=label, color=color, edgecolor="white")
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(od_mat.index, rotation=30, ha="right")
    ax.set_ylabel("产生量 (%)")
    ax.set_title("各区域 OD 产生量 — 分时段对比", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    path2 = os.path.join(OUTPUT_DIR, "od_production_periods.png")
    fig2.savefig(path2, dpi=150)
    plt.close(fig2)
    print(f"    -> {path2}")


def plot_congestion_trend():
    """拥堵趋势折线图"""
    print("\n  [3/5] 生成拥堵趋势图...")

    if not os.path.exists(CONGESTION_HOURLY_CSV):
        print("    [!] 拥堵指数数据不存在，跳过")
        return

    hourly = pd.read_csv(CONGESTION_HOURLY_CSV, encoding="utf-8-sig")
    hourly["hour_slot"] = pd.to_datetime(hourly["hour_slot"])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # ---- (0,0) 全时段 TPI 趋势 ----
    ax = axes[0, 0]
    ax.plot(hourly["hour_slot"], hourly["TPI_mean"], color="#3498db", linewidth=0.8, alpha=0.8)
    # 拥堵阈值线
    ax.axhline(y=1.3, color="#f1c40f", linestyle="--", linewidth=1, alpha=0.6, label="缓行阈值 (1.3)")
    ax.axhline(y=1.6, color="#e67e22", linestyle="--", linewidth=1, alpha=0.6, label="拥堵阈值 (1.6)")
    ax.axhline(y=2.0, color="#e74c3c", linestyle="--", linewidth=1, alpha=0.6, label="严重拥堵 (2.0)")
    ax.set_title("TPI 趋势 (全时段)", fontweight="bold")
    ax.set_ylabel("TPI")
    ax.legend(loc="upper right", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
    ax.tick_params(axis="x", rotation=45)

    # ---- (0,1) 拥堵比例趋势 ----
    ax = axes[0, 1]
    if "congestion_ratio" in hourly.columns:
        ax.fill_between(
            hourly["hour_slot"],
            hourly["congestion_ratio"] * 100,
            alpha=0.4,
            color="#e74c3c",
            linewidth=0,
        )
        ax.plot(hourly["hour_slot"], hourly["congestion_ratio"] * 100, color="#c0392b", linewidth=0.8)
        ax.set_title("拥堵路段比例趋势", fontweight="bold")
        ax.set_ylabel("拥堵比例 (%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.tick_params(axis="x", rotation=45)

    # ---- (1,0) 按小时分布（箱线图） ----
    ax = axes[1, 0]
    hourly_plot = hourly.copy()
    hourly_plot["hour"] = hourly_plot["hour_slot"].dt.hour
    hour_data = [hourly_plot[hourly_plot["hour"] == h]["TPI_mean"].dropna().values for h in range(24)]
    bp = ax.boxplot(hour_data, patch_artist=True, widths=0.6, showfliers=False)
    for patch, h in zip(bp["boxes"], range(24)):
        if MORNING_PEAK[0] <= h < MORNING_PEAK[1] or EVENING_PEAK[0] <= h < EVENING_PEAK[1]:
            patch.set_facecolor("#f39c12")
            patch.set_alpha(0.6)
        else:
            patch.set_facecolor("#3498db")
            patch.set_alpha(0.4)
    ax.axvspan(MORNING_PEAK[0] + 0.5, MORNING_PEAK[1] + 0.5, alpha=0.08, color="orange")
    ax.axvspan(EVENING_PEAK[0] + 0.5, EVENING_PEAK[1] + 0.5, alpha=0.08, color="orange")
    ax.set_title("TPI 时变分布", fontweight="bold")
    ax.set_xlabel("小时")
    ax.set_ylabel("TPI")
    ax.set_xticks(range(0, 24, 2))

    # ---- (1,1) 工作日 vs 周末 ----
    ax = axes[1, 1]
    if "is_weekend" in hourly.columns:
        weekday = hourly_plot[hourly_plot["day_of_week"].isin(range(5))]
        weekend = hourly_plot[hourly_plot["day_of_week"].isin([5, 6])]

        wd_avg = weekday.groupby("hour")["TPI_mean"].mean()
        we_avg = weekend.groupby("hour")["TPI_mean"].mean()
        hours = range(24)

        ax.plot(hours, [wd_avg.get(h, np.nan) for h in hours], "o-", color="#2c3e50",
                linewidth=1.5, markersize=4, label="工作日")
        ax.plot(hours, [we_avg.get(h, np.nan) for h in hours], "s--", color="#95a5a6",
                linewidth=1.5, markersize=4, label="周末")
        ax.fill_between(hours, [wd_avg.get(h, np.nan) for h in hours], alpha=0.1, color="#2c3e50")
        ax.axvspan(MORNING_PEAK[0], MORNING_PEAK[1], alpha=0.07, color="orange")
        ax.axvspan(EVENING_PEAK[0], EVENING_PEAK[1], alpha=0.07, color="orange")
        ax.set_title("工作日 vs 周末拥堵模式", fontweight="bold")
        ax.set_xlabel("小时")
        ax.set_ylabel("TPI 均值")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "数据不足", ha="center", va="center", transform=ax.transAxes, fontsize=14)
        ax.set_title("工作日 vs 周末 (数据不足)")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "congestion_trend.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"    -> {path}")


def plot_hourly_pattern():
    """时变拥堵模式图"""
    print("\n  [4/5] 生成时变拥堵模式图...")

    if not os.path.exists(CONGESTION_DAILY_CSV):
        print("    [!] 拥堵日数据不存在，跳过")
        return

    daily = pd.read_csv(CONGESTION_DAILY_CSV, encoding="utf-8-sig")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # ---- 左: 每日 TPI 柱状图 ----
    ax = axes[0]
    dates = range(len(daily))
    bars = ax.bar(dates, daily["TPI_mean"], color="#3498db", alpha=0.7, edgecolor="white")
    ax.axhline(y=1.0, color="#2c3e50", linestyle="-", linewidth=0.5)
    ax.axhline(y=1.3, color="#f1c40f", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.axhline(y=1.6, color="#e67e22", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_title("每日 TPI 均值", fontweight="bold")
    ax.set_ylabel("TPI")
    ax.set_xlabel("日期序号")
    # 颜色标记
    for bar, val in zip(bars, daily["TPI_mean"]):
        if val >= 2.0:
            bar.set_color("#e74c3c")
        elif val >= 1.6:
            bar.set_color("#e67e22")
        elif val >= 1.3:
            bar.set_color("#f1c40f")

    # ---- 右: 早晚高峰对比 ----
    ax = axes[1]
    if "morning_peak_TPI" in daily.columns and "evening_peak_TPI" in daily.columns:
        x = np.arange(len(daily))
        width = 0.35
        ax.bar(x - width/2, daily["morning_peak_TPI"], width, label="早高峰 (7-9)", color="#f39c12", alpha=0.8)
        ax.bar(x + width/2, daily["evening_peak_TPI"], width, label="晚高峰 (17-19)", color="#c0392b", alpha=0.8)
        ax.set_title("早晚高峰 TPI 对比", fontweight="bold")
        ax.set_ylabel("TPI")
        ax.set_xlabel("日期序号")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "高峰数据不足", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "congestion_hourly_pattern.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"    -> {path}")


def plot_prediction():
    """预测 vs 实际对比图"""
    print("\n  [5/5] 生成预测对比图...")

    pred_path = os.path.join(CONGESTION_DIR, "predictions.csv")
    if not os.path.exists(pred_path):
        print("    [!] 预测数据不存在，跳过")
        return

    pred_df = pd.read_csv(pred_path, encoding="utf-8-sig")
    pred_df["timestamp"] = pd.to_datetime(pred_df["timestamp"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))

    # ---- 上: 预测 vs 实际 ----
    ax1.plot(pred_df["timestamp"], pred_df["actual"], "o-", color="#2c3e50",
             linewidth=1.2, markersize=3, label="实际值")
    ax1.plot(pred_df["timestamp"], pred_df["ensemble_pred"], "s-", color="#e74c3c",
             linewidth=1.2, markersize=3, label="预测值 (Ensemble)")
    ax1.set_title("拥堵预测 vs 实际值", fontweight="bold")
    ax1.set_ylabel("TPI")
    ax1.legend()
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d %H:%M"))
    ax1.tick_params(axis="x", rotation=45)

    # 误差带
    error = np.abs(pred_df["actual"] - pred_df["ensemble_pred"])
    ax1.fill_between(pred_df["timestamp"], 0, error, alpha=0.15, color="#e74c3c", label="|误差|")
    ax1.legend()

    # ---- 下: 残差分布 ----
    ax2.hist(error, bins=30, color="#3498db", alpha=0.7, edgecolor="white")
    ax2.axvline(error.mean(), color="#e74c3c", linestyle="--", linewidth=2, label=f"MAE={error.mean():.3f}")
    ax2.axvline(error.median(), color="#f39c12", linestyle="--", linewidth=2, label=f"Median={error.median():.3f}")
    ax2.set_title("预测误差分布", fontweight="bold")
    ax2.set_xlabel("绝对误差 (TPI)")
    ax2.set_ylabel("频次")
    ax2.legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "prediction_result.png")
    fig.savefig(path)
    plt.close(fig)
    print(f"    -> {path}")


def generate_summary_report():
    """生成综合 HTML 报告"""
    print("\n  生成综合报告...")

    # 收集数据
    metrics_path = os.path.join(OUTPUT_DIR, "prediction_metrics.csv")
    metrics_text = ""
    if os.path.exists(metrics_path):
        m = pd.read_csv(metrics_path, encoding="utf-8-sig")
        metrics_text = m.to_html(index=False, classes="table", border=0)

    congestion_summary = "暂无"
    if os.path.exists(CONGESTION_DAILY_CSV):
        daily = pd.read_csv(CONGESTION_DAILY_CSV, encoding="utf-8-sig")
        if len(daily) > 0:
            avg_tpi = daily["TPI_mean"].mean()
            if avg_tpi < 1.3:
                level = '<span style="color:#2ecc71;">畅通</span>'
            elif avg_tpi < 1.6:
                level = '<span style="color:#f1c40f;">缓行</span>'
            elif avg_tpi < 2.0:
                level = '<span style="color:#e67e22;">拥堵</span>'
            else:
                level = '<span style="color:#e74c3c;">严重拥堵</span>'
            congestion_summary = f"TPI = {avg_tpi:.2f}，交通状态：{level}"

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>交通数据分析报告 — {TARGET_NAME}</title>
<style>
  body {{ font-family: -apple-system, 'Microsoft YaHei', sans-serif; margin: 40px auto; max-width: 960px;
         padding: 20px; background: #f8f9fa; color: #2c3e50; }}
  h1 {{ border-bottom: 3px solid #3498db; padding-bottom: 10px; }}
  h2 {{ color: #2980b9; margin-top: 30px; }}
  .card {{ background: white; border-radius: 8px; padding: 20px; margin: 15px 0;
           box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
  .metric {{ display: inline-block; margin: 10px 20px; text-align: center; }}
  .metric .value {{ font-size: 28px; font-weight: bold; color: #2980b9; }}
  .metric .label {{ font-size: 12px; color: #7f8c8d; }}
  img {{ max-width: 100%; border-radius: 6px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 10px 0; }}
  .table {{ border-collapse: collapse; width: 100%; }}
  .table th, .table td {{ padding: 8px 12px; border: 1px solid #ddd; text-align: center; }}
  .table th {{ background: #ecf0f1; }}
</style>
</head>
<body>
<h1> 区域交通数据分析报告</h1>
<p>目标区域: <strong>{TARGET_NAME}</strong> (青岛市黄岛区)</p>
<p>坐标: ({TARGET_LON}, {TARGET_LAT}) | 采集半径: {COLLECTION_RADIUS}m</p>

<div class="card">
  <h2> 拥堵指数概览</h2>
  <div class="metric"><div class="value">{congestion_summary}</div></div>
</div>

<div class="card">
  <h2> 路网地图</h2>
  <p><a href="road_network_map.html" target="_blank">打开交互式路网地图 -></a></p>
</div>

<div class="card">
  <h2> 拥堵趋势</h2>
  <img src="congestion_trend.png" alt="拥堵趋势">
</div>

<div class="card">
  <h2> 拥堵时变模式</h2>
  <img src="congestion_hourly_pattern.png" alt="时变模式">
</div>

<div class="card">
  <h2> OD 矩阵</h2>
  <img src="od_heatmap.png" alt="OD热力图">
</div>

<div class="card">
  <h2> 预测效果</h2>
  <img src="prediction_result.png" alt="预测对比">
  <h3>模型评估指标</h3>
  {metrics_text}
</div>

<p style="text-align:center; color:#95a5a6; margin-top:40px;">
  自动生成 — 区域路网数据采集与拥堵预测系统
</p>
</body>
</html>"""

    path = os.path.join(OUTPUT_DIR, "summary_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"    -> {path}")


def generate_all():
    """生成所有可视化"""
    print("\n" + "=" * 60)
    print("  数据可视化")
    print("=" * 60)

    ensure_dirs()

    try:
        plot_road_network_map()
    except Exception as e:
        print(f"    [!] 路网地图失败: {e}")

    try:
        plot_od_heatmap()
    except Exception as e:
        print(f"    [!] OD 热力图失败: {e}")

    try:
        plot_congestion_trend()
    except Exception as e:
        print(f"    [!] 拥堵趋势图失败: {e}")

    try:
        plot_hourly_pattern()
    except Exception as e:
        print(f"    [!] 时变模式图失败: {e}")

    try:
        plot_prediction()
    except Exception as e:
        print(f"    [!] 预测对比图失败: {e}")

    try:
        generate_summary_report()
    except Exception as e:
        print(f"    [!] 综合报告失败: {e}")

    print(f"\n所有图表已保存至: {OUTPUT_DIR}")


if __name__ == "__main__":
    from config import print_config
    print_config()
    generate_all()
