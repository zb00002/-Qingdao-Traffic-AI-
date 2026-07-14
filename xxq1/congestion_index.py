"""
拥堵指数体系模块
计算 TPI (交通运行指数)、拥堵里程比、延误指数等核心指标。
"""

import os
import numpy as np
import pandas as pd
from config import (
    FREEFLOW_START_HOUR,
    FREEFLOW_END_HOUR,
    MORNING_PEAK,
    EVENING_PEAK,
    CONGESTION_LEVELS,
    CONGESTION_HOURLY_CSV,
    CONGESTION_DAILY_CSV,
    CONGESTION_DIR,
    TRAFFIC_RAW_DIR,
    ROAD_SEGMENTS_CSV,
    ensure_dirs,
)


def load_traffic_data():
    """加载所有已采集的交通数据（递归读取子目录）"""
    import glob
    ensure_dirs()
    all_files = sorted(
        glob.glob(os.path.join(TRAFFIC_RAW_DIR, "**", "*.csv"), recursive=True)
    )
    if not all_files:
        raise FileNotFoundError(f"未在 {TRAFFIC_RAW_DIR} 中找到交通数据文件。请先运行采集。")

    dfs = []
    for f in all_files:
        # 跳过 all_zones_combined.csv 避免重复（它已被各子目录文件覆盖）
        if "all_zones_combined" in os.path.basename(f):
            continue
        try:
            df = pd.read_csv(f, encoding="utf-8-sig")
            dfs.append(df)
        except Exception:
            try:
                df = pd.read_csv(f, encoding="gbk")
                dfs.append(df)
            except Exception as e:
                print(f"  [!] 跳过无法读取的文件: {f} ({e})")

    combined = pd.concat(dfs, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    combined = combined.sort_values("timestamp").reset_index(drop=True)
    return combined


def load_road_segments():
    """加载路网数据"""
    if not os.path.exists(ROAD_SEGMENTS_CSV):
        print(f"[!] 路网数据不存在: {ROAD_SEGMENTS_CSV}")
        return pd.DataFrame()
    return pd.read_csv(ROAD_SEGMENTS_CSV, encoding="utf-8-sig")


def compute_freeflow_speed(df):
    """
    计算自由流速度：取凌晨 FREEFLOW_START_HOUR ~ FREEFLOW_END_HOUR 时段
    各路段速度的 85 分位数作为自由流速度
    """
    freeflow = df[
        (df["timestamp"].dt.hour >= FREEFLOW_START_HOUR) &
        (df["timestamp"].dt.hour < FREEFLOW_END_HOUR)
    ]
    if freeflow.empty:
        # 如果凌晨数据不足，用整体速度的 95 分位数
        print("  [!] 凌晨自由流时段数据不足，使用整体 95 分位速度作为自由流速度")
        freeflow_speeds = df.groupby("road_name")["speed"].quantile(0.95)
        return freeflow_speeds

    freeflow_speeds = freeflow.groupby("road_name")["speed"].quantile(0.85)
    return freeflow_speeds


def compute_congestion_index(df, freeflow_speeds):
    """
    计算拥堵指数体系

    指标:
    - TPI: 实际行程时间 / 自由流行程时间 ≈ 自由流速度 / 实际速度
    - 拥堵里程比: 拥堵路段长度 / 总路段长度
    - 延误指数: (实际时间 - 自由流时间) / 自由流时间
    """
    # 加载路网获取路段长度
    road_segments = load_road_segments()
    if not road_segments.empty:
        road_length_map = road_segments.groupby("road_name")["length_m"].mean().to_dict()
    else:
        road_length_map = {}

    # ---- 逐条记录计算 TPI ----
    df = df.copy()
    df["freeflow_speed"] = df["road_name"].map(freeflow_speeds)

    # 对未匹配到的道路，使用全局中位自由流速度
    global_ff = freeflow_speeds.median() if len(freeflow_speeds) > 0 else 60
    df["freeflow_speed"] = df["freeflow_speed"].fillna(global_ff)

    # TPI = 自由流速度 / 实际速度（速度越低 TPI 越高）
    df["actual_speed"] = df["speed"].clip(lower=1)  # 防止除零
    df["freeflow_speed"] = df["freeflow_speed"].clip(lower=1)
    df["TPI"] = df["freeflow_speed"] / df["actual_speed"]
    df["TPI"] = df["TPI"].clip(0, 10)  # 限制异常值

    # 拥堵等级
    def classify_congestion(tpi):
        for level, (lo, hi) in CONGESTION_LEVELS.items():
            if lo <= tpi < hi:
                return level
        return "严重拥堵"

    df["congestion_level"] = df["TPI"].apply(classify_congestion)

    # ---- 按小时聚合 ----
    df["hour_slot"] = df["timestamp"].dt.floor("h")
    df["date"] = df["timestamp"].dt.date

    hourly = df.groupby(["hour_slot", "date"]).agg(
        TPI_mean=("TPI", "mean"),
        TPI_median=("TPI", "median"),
        TPI_max=("TPI", "max"),
        TPI_std=("TPI", "std"),
        avg_speed=("speed", "mean"),
        road_count=("road_name", "nunique"),
        congested_count=("congestion_level", lambda x: (x.isin(["拥堵", "严重拥堵"])).sum()),
    ).reset_index()
    hourly["congestion_ratio"] = hourly["congested_count"] / hourly["road_count"]

    # 拥堵里程比（需要路段长度）
    if road_length_map:
        df_with_length = df.copy()
        df_with_length["length"] = df_with_length["road_name"].map(road_length_map).fillna(500)
        # 按小时汇总拥堵里程
        def agg_congestion_length(grp):
            total_len = grp["length"].sum()
            congested_len = grp[grp["congestion_level"].isin(["拥堵", "严重拥堵"])]["length"].sum()
            return congested_len / max(total_len, 1)

        hourly_len = df_with_length.groupby("hour_slot").apply(agg_congestion_length).reset_index(name="congestion_length_ratio")
        hourly = hourly.merge(hourly_len, on="hour_slot", how="left")
        hourly["congestion_length_ratio"] = hourly["congestion_length_ratio"].fillna(hourly["congestion_ratio"])

    # 延误指数 = TPI - 1
    hourly["delay_index"] = hourly["TPI_mean"] - 1
    hourly["delay_index"] = hourly["delay_index"].clip(lower=0)

    # ---- 按日聚合 ----
    daily = df.groupby("date").agg(
        TPI_mean=("TPI", "mean"),
        TPI_median=("TPI", "median"),
        TPI_max=("TPI", "max"),
        avg_speed=("speed", "mean"),
        road_count=("road_name", "nunique"),
        congested_count=("congestion_level", lambda x: (x.isin(["拥堵", "严重拥堵"])).sum()),
    ).reset_index()
    daily["congestion_ratio"] = daily["congested_count"] / daily["road_count"]
    daily["delay_index"] = daily["TPI_mean"] - 1

    # 分时段: 早高峰、晚高峰
    for label, (sh, eh) in [("morning_peak", MORNING_PEAK), ("evening_peak", EVENING_PEAK)]:
        peak = df[(df["timestamp"].dt.hour >= sh) & (df["timestamp"].dt.hour < eh)]
        peak_daily = peak.groupby("date").agg(
            **{f"{label}_TPI": ("TPI", "mean"),
               f"{label}_congestion_ratio": ("congestion_level", lambda x: (x.isin(["拥堵", "严重拥堵"])).sum() / max(len(x), 1))}
        ).reset_index()
        daily = daily.merge(peak_daily, on="date", how="left")

    # 添加日期元信息
    hourly["hour"] = pd.to_datetime(hourly["hour_slot"]).dt.hour
    hourly["day_of_week"] = pd.to_datetime(hourly["date"]).dt.dayofweek
    hourly["is_weekend"] = hourly["day_of_week"].isin([5, 6]).astype(int)

    # ---- 按小时聚合（跨天）用于计算典型日模式 ----
    hourly_pattern = df.copy()
    hourly_pattern["hour"] = hourly_pattern["timestamp"].dt.hour
    hourly_pattern["day_of_week"] = hourly_pattern["timestamp"].dt.dayofweek
    hourly_pattern["is_weekend"] = hourly_pattern["day_of_week"].isin([5, 6]).astype(int)

    return hourly, daily, df


def compute_and_save():
    """计算拥堵指数并保存"""
    print("\n" + "=" * 60)
    print("  计算拥堵指数体系")
    print("=" * 60)

    ensure_dirs()

    # 加载数据
    print("\n[1/4] 加载交通数据...")
    df = load_traffic_data()
    print(f"  加载 {len(df)} 条记录")
    print(f"  时间范围: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
    print(f"  覆盖天数: {df['timestamp'].dt.date.nunique()} 天")
    print(f"  路段数: {df['road_name'].nunique()}")

    # 计算自由流速度
    print("\n[2/4] 计算自由流速度基准...")
    freeflow_speeds = compute_freeflow_speed(df)
    print(f"  自由流速度参考路段数: {len(freeflow_speeds)}")
    print(f"  自由流速度中位数: {freeflow_speeds.median():.1f} km/h")

    # 计算指数
    print("\n[3/4] 计算拥堵指数...")
    hourly, daily, df_enriched = compute_congestion_index(df, freeflow_speeds)

    # 打印摘要
    print(f"\n  拥堵指数摘要:")
    print(f"    整体 TPI 均值: {daily['TPI_mean'].mean():.3f}")
    print(f"    整体拥堵比例: {daily['congestion_ratio'].mean():.1%}")
    print(f"    早高峰 TPI 均值: {daily['morning_peak_TPI'].mean():.3f}")
    print(f"    晚高峰 TPI 均值: {daily['evening_peak_TPI'].mean():.3f}")

    # 保存
    print("\n[4/4] 保存结果...")
    hourly.to_csv(CONGESTION_HOURLY_CSV, index=False, encoding="utf-8-sig")
    daily.to_csv(CONGESTION_DAILY_CSV, index=False, encoding="utf-8-sig")

    print(f"\n  已保存:")
    print(f"    逐小时: {CONGESTION_HOURLY_CSV} ({len(hourly)} 条)")
    print(f"    逐日:   {CONGESTION_DAILY_CSV} ({len(daily)} 条)")

    return hourly, daily, df_enriched


def get_congestion_summary():
    """生成拥堵指数文字摘要"""
    daily_path = CONGESTION_DAILY_CSV
    if not os.path.exists(daily_path):
        return "拥堵指数数据未生成。"

    daily = pd.read_csv(daily_path, encoding="utf-8-sig")
    if len(daily) == 0:
        return "无有效数据。"

    overall_tpi = daily["TPI_mean"].mean()
    max_tpi_date = daily.loc[daily["TPI_mean"].idxmax()]

    if overall_tpi < 1.3:
        level = "畅通"
    elif overall_tpi < 1.6:
        level = "缓行"
    elif overall_tpi < 2.0:
        level = "拥堵"
    else:
        level = "严重拥堵"

    summary = (
        f"观测期内（{daily['date'].iloc[0]} ~ {daily['date'].iloc[-1]}），"
        f"区域整体交通运行指数 TPI = {overall_tpi:.2f}，属于「{level}」等级。\n"
        f"拥堵最严重日期为 {max_tpi_date['date']}，TPI = {max_tpi_date['TPI_mean']:.2f}。"
    )
    return summary


if __name__ == "__main__":
    from config import print_config
    print_config()
    hourly, daily, df_enriched = compute_and_save()
    print(f"\n" + get_congestion_summary())
