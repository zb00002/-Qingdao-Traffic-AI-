"""
OD (Origin-Destination) 矩阵构建模块
基于 7 个真实地理区域（TARGETS）的实际交通数据，按 4 个时段分别构建 OD 矩阵。

时段划分:
  1. 早高峰  07:00-09:00
  2. 日间平峰 10:00-16:00
  3. 晚高峰  17:00-19:00
  4. 夜间低谷 21:00-次日06:00

方法: 重力模型 + 真实拥堵数据权重校准
  T_ij = k * (W_i * W_j) / d_ij^beta
  W_i: 区域 i 在该时段的交通需求权重（由实际拥堵程度反推）
"""

import os
import numpy as np
import pandas as pd
from config import (
    TARGETS,
    OD_MATRIX_DIR,
    OD_MATRIX_CSV,
    TRAFFIC_RAW_DIR,
    OUTPUT_DIR,
    ensure_dirs,
)

# ============================================================
# 时段定义
# ============================================================
TIME_PERIODS = {
    "morning_peak":  {"label": "早高峰",    "hours": (7, 9),   "color": "#e74c3c"},
    "daytime_off":   {"label": "日间平峰",  "hours": (10, 16), "color": "#f39c12"},
    "evening_peak":  {"label": "晚高峰",    "hours": (17, 19), "color": "#c0392b"},
    "night_valley":  {"label": "夜间低谷",  "hours": (21, 6),  "color": "#3498db"},  # 跨天: 21→次日6
}


def haversine(lon1, lat1, lon2, lat2):
    """球面距离 (m)"""
    R = 6371000
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2 +
         np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


# ============================================================
# 区域定义 — 直接用 config.TARGETS 的 7 个真实区域
# ============================================================
def get_zones():
    """从 TARGETS 构建交通小区 DataFrame"""
    zones = []
    for t in TARGETS:
        zones.append({
            "zone_id": t["id"],
            "name": t["name"].split("→")[0].strip(),  # 简化名称
            "full_name": t["name"],
            "lon": t["lon"],
            "lat": t["lat"],
            "radius": t["radius"],
        })
    return pd.DataFrame(zones)


def build_distance_matrix(zones_df):
    """构建区域间距离矩阵 (m)"""
    n = len(zones_df)
    D = np.zeros((n, n))
    lons = zones_df["lon"].values
    lats = zones_df["lat"].values
    for i in range(n):
        for j in range(n):
            if i != j:
                D[i, j] = haversine(lons[i], lats[i], lons[j], lats[j])
    return D


# ============================================================
# 数据加载 & 时段筛选
# ============================================================
def load_all_traffic():
    """递归加载 traffic_raw 下所有 CSV，含子目录"""
    ensure_dirs()
    all_files = []
    for root, dirs, files in os.walk(TRAFFIC_RAW_DIR):
        for f in files:
            if f.endswith(".csv"):
                all_files.append(os.path.join(root, f))
    if not all_files:
        return pd.DataFrame()

    dfs = []
    for fp in all_files:
        try:
            df = pd.read_csv(fp, encoding="utf-8-sig")
            dfs.append(df)
        except Exception:
            pass
    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"], errors="coerce")
    combined = combined.dropna(subset=["timestamp"])
    return combined


def filter_by_period(df, period_key):
    """按时段筛选数据"""
    info = TIME_PERIODS[period_key]
    h_start, h_end = info["hours"]

    if period_key == "night_valley":
        # 跨天: 21:00 ~ 次日 6:00
        return df[(df["timestamp"].dt.hour >= h_start) | (df["timestamp"].dt.hour < h_end)]
    else:
        return df[(df["timestamp"].dt.hour >= h_start) & (df["timestamp"].dt.hour < h_end)]


# ============================================================
# 区域需求权重 — 从真实拥堵数据反推
# ============================================================
def compute_zone_demand_weights(traffic_df, zones_df):
    """
    基于实际交通拥堵数据，计算每个区域在每个时段的需求权重。

    逻辑:
      - 对每条交通记录，找到它属于哪个 target 区域（按 target_id）
      - 如果数据有 target_id 列，直接按区域分组
      - 否则按地理位置分配到最近 zone
      - 权重 = 该区域道路平均 CI × 道路数量（拥堵越严重、道路越多 → 需求越大）
    """
    n = len(zones_df)
    weights = np.ones(n)  # 默认等权

    if traffic_df.empty:
        return weights

    zone_ids = zones_df["zone_id"].tolist()

    for i, zid in enumerate(zone_ids):
        if "target_id" in traffic_df.columns:
            zone_data = traffic_df[traffic_df["target_id"] == zid]
        else:
            # 无 target_id，跳过（保持默认权重）
            continue

        if len(zone_data) == 0:
            continue

        # 计算该区域拥堵指标
        speed = zone_data["speed"].replace(0, np.nan).dropna()
        if len(speed) == 0:
            continue

        avg_speed = speed.mean()
        # 拥堵越严重 (速度越低)，需求权重越高
        # 同时考虑该区域的道路数量 (路多 = 交通量大)
        road_count = zone_data["road_name"].nunique()
        speed_factor = max(0.5, 60 / max(avg_speed, 5))  # 自由流60做基准
        weights[i] = speed_factor * np.log1p(road_count)  # log平滑道路数影响

    # 归一化到合理范围 [0.3, 3.0]
    if weights.max() > 0:
        weights = weights / weights.mean()  # 均值=1
        weights = np.clip(weights, 0.3, 3.0)

    return weights


# ============================================================
# 重力模型
# ============================================================
def gravity_model(zones_df, demand_weights, distance_matrix, beta=1.5):
    """
    重力模型: T_ij ∝ W_i × W_j / d_ij^beta

    参数:
        zones_df:        区域信息
        demand_weights:  每个区域的需求权重 (len=n)
        distance_matrix: 距离矩阵 (n×n, 米)
        beta:            距离衰减系数 (越大=短途占比越高)
    返回:
        od_matrix:       归一化 OD 矩阵 (n×n)
    """
    n = len(zones_df)
    od = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            d = max(distance_matrix[i, j], 500)  # 最小500m防除零
            od[i, j] = (demand_weights[i] * demand_weights[j]) / (d ** beta)

    total = od.sum()
    if total > 0:
        od = od / total
    return od


# ============================================================
# 格式化输出
# ============================================================
def matrix_to_dataframe(od_matrix, zones_df, period_label, period_key):
    """将 OD 矩阵转为长格式 DataFrame + 方阵 CSV"""
    n = len(zones_df)
    zone_ids = zones_df["zone_id"].tolist()
    zone_names = zones_df["name"].tolist()

    # 长格式
    rows = []
    for i in range(n):
        for j in range(n):
            rows.append({
                "period": period_label,
                "period_key": period_key,
                "origin_zone": zone_ids[i],
                "origin_name": zone_names[i],
                "origin_lon": zones_df.iloc[i]["lon"],
                "origin_lat": zones_df.iloc[i]["lat"],
                "dest_zone": zone_ids[j],
                "dest_name": zone_names[j],
                "dest_lon": zones_df.iloc[j]["lon"],
                "dest_lat": zones_df.iloc[j]["lat"],
                "flow_weight": round(float(od_matrix[i, j]), 8),
                "distance_km": round(haversine(
                    zones_df.iloc[i]["lon"], zones_df.iloc[i]["lat"],
                    zones_df.iloc[j]["lon"], zones_df.iloc[j]["lat"]
                ) / 1000, 1) if i != j else 0,
            })
    df_long = pd.DataFrame(rows)

    # 方阵
    df_square = pd.DataFrame(
        od_matrix, index=zone_names, columns=zone_names
    ).round(6)

    return df_long, df_square


def print_od_summary(od_matrix, zones_df, period_label):
    """打印 OD 摘要 — Top OD 对 + 产生/吸引量"""
    n = len(zones_df)
    names = zones_df["name"].tolist()

    # Top OD 对 (不含对角线)
    od_flat = od_matrix.copy()
    np.fill_diagonal(od_flat, 0)
    top_idx = np.unravel_index(np.argsort(od_flat.ravel())[-5:], od_matrix.shape)

    # 产生量 & 吸引量
    production = od_matrix.sum(axis=1)  # 每行和
    attraction = od_matrix.sum(axis=0)  # 每列和

    print(f"\n  {'─' * 50}")
    print(f"  📊 {period_label}")
    print(f"  {'─' * 50}")

    print(f"  Top 5 OD 对:")
    for k in range(4, -1, -1):
        i, j = top_idx[0][k], top_idx[1][k]
        pct = od_matrix[i, j] * 100
        bar = "█" * max(1, int(pct * 3))
        print(f"    {names[i]:10s} → {names[j]:10s}  {pct:5.2f}%  {bar}")

    print(f"\n  区域产生量 (Production):")
    for i in range(n):
        bar = "█" * max(1, int(production[i] * 60))
        print(f"    {names[i]:10s}  {production[i]*100:5.2f}%  {bar}")

    print(f"\n  区域吸引量 (Attraction):")
    for i in range(n):
        bar = "█" * max(1, int(attraction[i] * 60))
        print(f"    {names[i]:10s}  {attraction[i]*100:5.2f}%  {bar}")


# ============================================================
# 主入口
# ============================================================
def build_time_segmented_od(beta=1.5):
    """
    构建 4 套分时段 OD 矩阵（核心函数）。

    参数:
        beta: 距离衰减系数 (default 1.5)

    返回:
        dict {period_key: {"label", "od_matrix", "df_long", "df_square", "weights"}}
    """
    print("\n" + "=" * 60)
    print("  分时段 OD 矩阵构建（4套：早高峰/日间平峰/晚高峰/夜间低谷）")
    print("  数据源: data/traffic_raw/ 全部真实交通数据")
    print("=" * 60)

    ensure_dirs()
    os.makedirs(OD_MATRIX_DIR, exist_ok=True)

    # 1. 区域 + 距离矩阵
    print("\n[1/4] 构建交通小区...")
    zones_df = get_zones()
    D = build_distance_matrix(zones_df)
    print(f"  使用 {len(zones_df)} 个真实地理区域:")
    for _, z in zones_df.iterrows():
        print(f"    {z['zone_id']:12s}  {z['full_name']}  ({z['lon']}, {z['lat']})")

    # 2. 加载全部数据
    print("\n[2/4] 加载全部交通数据...")
    df_all = load_all_traffic()
    if df_all.empty:
        print("  [!] 无交通数据！将使用等权重生成纯重力模型 OD")
    else:
        date_range = f"{df_all['timestamp'].min().date()} ~ {df_all['timestamp'].max().date()}"
        print(f"  数据量: {len(df_all):,} 条  |  日期: {date_range}")
        print(f"  区域分布: ", end="")
        if "target_id" in df_all.columns:
            for tid in df_all["target_id"].unique():
                print(f"{tid}={len(df_all[df_all['target_id']==tid]):,}  ", end="")
        print()

    # 3. 按 4 个时段分别构建 OD
    print("\n[3/4] 按 4 个时段分别计算...")
    results = {}

    for period_key, info in TIME_PERIODS.items():
        label = info["label"]
        h = info["hours"]

        if df_all.empty:
            weights = np.ones(len(zones_df))
            od = gravity_model(zones_df, weights, D, beta=beta)
        else:
            df_period = filter_by_period(df_all, period_key)
            print(f"\n  [{label}]  {h[0]:02d}:00-{h[1]:02d}:00  →  {len(df_period):,} 条记录")
            weights = compute_zone_demand_weights(df_period, zones_df)
            od = gravity_model(zones_df, weights, D, beta=beta)

        df_long, df_square = matrix_to_dataframe(od, zones_df, label, period_key)
        print_od_summary(od, zones_df, label)

        results[period_key] = {
            "label": label,
            "od_matrix": od,
            "df_long": df_long,
            "df_square": df_square,
            "weights": weights,
        }

    # 4. 保存
    print(f"\n[4/4] 保存结果到 {OD_MATRIX_DIR}/ ...")
    saved_files = []

    for period_key, res in results.items():
        # 长格式
        long_path = os.path.join(OD_MATRIX_DIR, f"od_{period_key}.csv")
        res["df_long"].to_csv(long_path, index=False, encoding="utf-8-sig")
        saved_files.append(long_path)

        # 方阵
        square_path = os.path.join(OD_MATRIX_DIR, f"od_{period_key}_square.csv")
        res["df_square"].to_csv(square_path, encoding="utf-8-sig")
        saved_files.append(square_path)

    # 也保存一个汇总对比文件
    summary_rows = []
    for pk, res in results.items():
        od = res["od_matrix"]
        n = len(od)
        summary_rows.append({
            "period": res["label"],
            "total_flow": round(float(od.sum()), 6),
            "max_od_pair_pct": round(float(od.max() * 100), 2),
            "mean_distance_km": round(
                np.average(D[D > 0], weights=od[D > 0]) / 1000, 1
            ) if od.sum() > 0 else 0,
            "nonzero_pairs": int((od > 0).sum()),
        })
        # 各区域产生量
        for i in range(n):
            summary_rows[-1][f"prod_{zones_df.iloc[i]['zone_id']}"] = round(float(od[i].sum()) * 100, 2)
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OD_MATRIX_DIR, "od_periods_summary.csv")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    saved_files.append(summary_path)

    print(f"\n  已保存 {len(saved_files)} 个文件:")
    for f in saved_files:
        print(f"    {f}")

    # 同时更新旧的默认路径（向后兼容 main.py）
    all_combined = np.zeros_like(results["morning_peak"]["od_matrix"])
    for res in results.values():
        all_combined += res["od_matrix"]
    all_combined /= all_combined.sum()
    df_all_long, df_all_square = matrix_to_dataframe(all_combined, zones_df, "全天汇总", "all_day")
    df_all_long.to_csv(OD_MATRIX_CSV, index=False, encoding="utf-8-sig")
    df_all_square.to_csv(
        os.path.join(OD_MATRIX_DIR, "od_matrix_square.csv"), encoding="utf-8-sig")

    return results, zones_df


# ============================================================
# 向后兼容 — main.py 调用的入口
# ============================================================
def build_od_matrix():
    """构建 OD 矩阵（兼容旧接口）→ 内部调用分时段构建"""
    results, zones_df = build_time_segmented_od()
    # 返回全天汇总
    od = np.zeros_like(results["morning_peak"]["od_matrix"])
    for res in results.values():
        od += res["od_matrix"]
    od /= od.sum()
    return results["morning_peak"]["df_long"], od, zones_df


if __name__ == "__main__":
    from config import print_config
    print_config()
    results, zones = build_time_segmented_od()
    print(f"\n✅ 4套分时段OD矩阵构建完成！")
