"""
定时交通数据采集器
按设定间隔从高德 API 采集交通态势数据，支持单次和持续模式。
v2.0 — 支持多目标区域交替采集
"""

import os
import time
import datetime
import requests
import pandas as pd
import numpy as np
from config import (
    AMAP_API_KEY,
    AMAP_BASE_URL,
    TARGETS,
    COLLECT_INTERVAL_MINUTES,
    PEAK_INTERVAL_MINUTES,
    MORNING_PEAK,
    EVENING_PEAK,
    COLLECT_DAYS,
    API_RETRY_TIMES,
    API_RETRY_DELAY,
    API_CALL_INTERVAL,
    COLLECT_TIMEOUT,
    TRAFFIC_RAW_DIR,
    ensure_dirs,
)


# 状态码映射
STATUS_MAP = {0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}


def api_request(url, params):
    """带重试的高德 API 请求"""
    params["key"] = AMAP_API_KEY
    for attempt in range(API_RETRY_TIMES):
        try:
            resp = requests.get(url, params=params, timeout=COLLECT_TIMEOUT)
            data = resp.json()
            if data.get("status") == "1":
                return data
            else:
                print(f"    API 错误 [{data.get('infocode')}]: {data.get('info')}, 重试 {attempt+1}")
        except Exception as e:
            print(f"    请求异常: {e}, 重试 {attempt+1}")
        time.sleep(API_RETRY_DELAY)
    return None


def collect_once(target, save=True):
    """
    对指定目标执行一次交通数据采集（圆形 + 矩形区域互补）

    参数:
        target: 目标字典 (来自 config.TARGETS)
        save:   是否保存到 CSV
    返回: DataFrame
    """
    timestamp = datetime.datetime.now()
    ts_str = timestamp.strftime("%Y-%m-%d %H:%M:%S")
    tid = target["id"]
    tname = target["name"]

    all_records = []
    r = target["rect"]

    # ---- 圆形区域 ----
    # 高德 circle API radius 范围 [1, 5000]，边界值 5000 可能被拒，cap 到 4900
    circle_radius = min(target["radius"], 4900)
    url = f"{AMAP_BASE_URL}/traffic/status/circle"
    params = {
        "location": f"{target['lon']},{target['lat']}",
        "radius": circle_radius,
        "extensions": "all",
        "roadlevel": 1,
    }
    data = api_request(url, params)
    if data and "trafficinfo" in data:
        for road in data["trafficinfo"].get("roads", []):
            all_records.append({
                "timestamp": ts_str,
                "target_id": tid,
                "target_name": tname,
                "road_name": road.get("name", ""),
                "status": int(road.get("status", 0)),
                "status_desc": STATUS_MAP.get(int(road.get("status", 0)), "未知"),
                "speed": float(road.get("speed", 0)),
                "direction": road.get("direction", ""),
                "angle": road.get("angle", ""),
                "polyline": road.get("polyline", ""),
                "lcodes": road.get("lcodes", ""),
                "source": "circle",
            })

    time.sleep(API_CALL_INTERVAL)

    # ---- 矩形区域 ----
    rect_str = f"{r['left']},{r['bottom']};{r['right']},{r['top']}"
    url = f"{AMAP_BASE_URL}/traffic/status/rectangle"
    params = {"rectangle": rect_str, "extensions": "all", "roadlevel": 1}
    data = api_request(url, params)
    if data and "trafficinfo" in data:
        # 去重
        existing_names = {r["road_name"] for r in all_records}
        for road in data["trafficinfo"].get("roads", []):
            name = road.get("name", "")
            if name in existing_names:
                # 更新已有记录（矩形数据更准确）
                for rec in all_records:
                    if rec["road_name"] == name:
                        rec["status"] = int(road.get("status", rec["status"]))
                        rec["speed"] = float(road.get("speed", rec["speed"]))
                        rec["source"] = "both"
                        break
            else:
                all_records.append({
                    "timestamp": ts_str,
                    "target_id": tid,
                    "target_name": tname,
                    "road_name": name,
                    "status": int(road.get("status", 0)),
                    "status_desc": STATUS_MAP.get(int(road.get("status", 0)), "未知"),
                    "speed": float(road.get("speed", 0)),
                    "direction": road.get("direction", ""),
                    "angle": road.get("angle", ""),
                    "polyline": road.get("polyline", ""),
                    "lcodes": road.get("lcodes", ""),
                    "source": "rectangle",
                })

    df = pd.DataFrame(all_records)
    if df.empty:
        print(f"  [{ts_str}] [{tid}] 警告: 本次采集未获取到数据")
        return df

    # 数据清洗
    df["speed"] = df["speed"].replace(0, np.nan)

    if save and not df.empty:
        ensure_dirs()
        # 按目标分子目录
        target_dir = os.path.join(TRAFFIC_RAW_DIR, tid)
        os.makedirs(target_dir, exist_ok=True)
        date_str = timestamp.strftime("%Y-%m-%d")
        filepath = os.path.join(target_dir, f"{date_str}.csv")

        if os.path.exists(filepath):
            existing = pd.read_csv(filepath, encoding="utf-8-sig")
            df = pd.concat([existing, df], ignore_index=True)

        df.to_csv(filepath, index=False, encoding="utf-8-sig")

    return df


def collect_and_summary(target):
    """对指定目标采集一次并打印摘要"""
    df = collect_once(target)
    if df.empty:
        return df

    total = len(df)
    congested = int((df["status"] >= 3).sum())
    avg_speed = df["speed"].mean()
    print(f"  [{target['id']}] 路段: {total} | 拥堵: {congested} ({100*congested/max(total,1):.1f}%) | "
          f"均速: {avg_speed:.1f} km/h")

    # 按道路聚合摘要
    road_summary = df.groupby("road_name").agg(
        status_max=("status", "max"),
        speed_avg=("speed", "mean")
    ).reset_index()
    road_summary["level"] = road_summary["status_max"].map(lambda s: STATUS_MAP.get(s, str(s)))

    congested_roads = road_summary[road_summary["status_max"] >= 3]
    if len(congested_roads) > 0:
        names = congested_roads['road_name'].head(5).tolist()
        suffix = "..." if len(congested_roads) > 5 else ""
        print(f"  拥堵路段: {', '.join(names)}{suffix}")

    return df


def _is_peak_hour(dt=None):
    """判断当前是否高峰期"""
    if dt is None:
        dt = datetime.datetime.now()
    h = dt.hour
    return (MORNING_PEAK[0] <= h < MORNING_PEAK[1] or
            EVENING_PEAK[0] <= h < EVENING_PEAK[1])


def _get_current_interval():
    """根据当前时段返回采集间隔（分钟）"""
    return PEAK_INTERVAL_MINUTES if _is_peak_hour() else COLLECT_INTERVAL_MINUTES


def run_continuous(duration_days=None, interval_minutes=None):
    """
    持续交替采集模式 — 轮流采集所有目标区域
    高峰期（7-9, 17-19）自动使用 3 分钟间隔，其余时段 5 分钟

    duration_days:   采集天数，None 则无限运行
    interval_minutes: 强制采集间隔（分钟），None 则自动根据时段选择
    """
    if duration_days is None:
        duration_days = COLLECT_DAYS

    n_targets = len(TARGETS)

    print("\n" + "=" * 60)
    print(f"  持续交通数据采集 — 交替模式（动态间隔）")
    print(f"  目标数: {n_targets}")
    print(f"  高峰期 ({MORNING_PEAK[0]}-{MORNING_PEAK[1]}, "
          f"{EVENING_PEAK[0]}-{EVENING_PEAK[1]}): 每 {PEAK_INTERVAL_MINUTES} 分钟切换")
    print(f"  平峰期: 每 {COLLECT_INTERVAL_MINUTES} 分钟切换")
    print(f"  采集天数: {duration_days} 天")
    for t in TARGETS:
        print(f"    [{t['id']}] {t['name']} "
              f"({t['lon']}, {t['lat']}) r={t['radius']}m")
    print(f"  按 Ctrl+C 停止")
    print("=" * 60)

    start_time = datetime.datetime.now()
    end_time = start_time + datetime.timedelta(days=duration_days)
    iteration = 0

    try:
        while True:
            now = datetime.datetime.now()
            if now >= end_time:
                print(f"\n采集时长已到 ({duration_days} 天)，自动停止。")
                break

            # 根据当前时段决定间隔
            if interval_minutes is not None:
                current_interval = interval_minutes
            else:
                current_interval = _get_current_interval()
            interval_seconds = max(current_interval * 60, 120)
            is_peak = _is_peak_hour(now)
            mode = "[高峰]" if is_peak else "[平峰]"

            # 轮流采集每个目标
            for target_idx, target in enumerate(TARGETS):
                now = datetime.datetime.now()
                if now >= end_time:
                    break

                iteration += 1
                elapsed = now - start_time
                remaining = end_time - now

                print(f"\n[#{iteration}] {now.strftime('%Y-%m-%d %H:%M:%S')} "
                      f"| {mode} | 间隔 {current_interval}min "
                      f"| 已运行 {str(elapsed).split('.')[0]} "
                      f"| 剩余 {str(remaining).split('.')[0]}")
                print(f"  -> 采集 [{target['id']}] {target['name']}")

                try:
                    collect_and_summary(target)
                except Exception as e:
                    print(f"  采集异常: {e}")

                # 如果不是最后一个目标，等待间隔后再采下一个
                if target_idx < len(TARGETS) - 1:
                    print(f"  等待 {current_interval} 分钟后采集下一个目标...")
                    time.sleep(interval_seconds)
                elif now < end_time - datetime.timedelta(seconds=interval_seconds):
                    print(f"  本轮完成，等待 {current_interval} 分钟后开始下一轮...")
                    time.sleep(interval_seconds)

    except KeyboardInterrupt:
        print(f"\n\n用户中断。已运行 {str(datetime.datetime.now() - start_time).split('.')[0]}，"
              f"共采集 {iteration} 次。")


def load_collected_data(target_id=None):
    """
    加载所有已采集的交通数据

    参数:
        target_id: 指定目标 ID (如 'upc', 'wusi')，None 则加载全部
    返回: DataFrame
    """
    ensure_dirs()
    all_files = []

    if target_id:
        search_dirs = [os.path.join(TRAFFIC_RAW_DIR, target_id)]
    else:
        # 搜索所有子目录
        if not os.path.exists(TRAFFIC_RAW_DIR):
            return pd.DataFrame()
        search_dirs = []
        for entry in os.listdir(TRAFFIC_RAW_DIR):
            full = os.path.join(TRAFFIC_RAW_DIR, entry)
            if os.path.isdir(full):
                search_dirs.append(full)
        # 也检查根目录（兼容旧数据）
        search_dirs.append(TRAFFIC_RAW_DIR)

    for search_dir in search_dirs:
        if not os.path.exists(search_dir):
            continue
        for f in sorted(os.listdir(search_dir)):
            if f.endswith(".csv"):
                all_files.append(os.path.join(search_dir, f))

    if not all_files:
        print("[!] 未找到已采集的交通数据文件。")
        return pd.DataFrame()

    dfs = []
    for filepath in all_files:
        try:
            df = pd.read_csv(filepath, encoding="utf-8-sig")
            dfs.append(df)
        except Exception as e:
            print(f"  读取 {filepath} 失败: {e}")

    if not dfs:
        return pd.DataFrame()
    combined = pd.concat(dfs, ignore_index=True)
    if "timestamp" in combined.columns:
        combined["timestamp"] = pd.to_datetime(combined["timestamp"])
        combined = combined.sort_values("timestamp")
    return combined


def get_data_summary():
    """获取已采集数据的摘要信息"""
    df = load_collected_data()
    if df.empty:
        return None

    summary = {
        "total_records": len(df),
        "date_range": (df["timestamp"].min(), df["timestamp"].max()),
        "unique_roads": df["road_name"].nunique(),
        "avg_speed": float(df["speed"].mean()),
        "status_distribution": df["status_desc"].value_counts().to_dict(),
        "days_covered": df["timestamp"].dt.date.nunique(),
    }
    if "target_id" in df.columns:
        summary["targets"] = df["target_id"].unique().tolist()
        summary["records_by_target"] = df["target_id"].value_counts().to_dict()
    return summary


if __name__ == "__main__":
    from config import print_config
    print_config()

    # 单次采集测试（所有目标各采一次）
    print("\n>>> 单次采集测试（所有目标） <<<")
    for t in TARGETS:
        print(f"\n--- [{t['id']}] {t['name']} ---")
        df = collect_and_summary(t)
        print(f"  采集完成: {len(df)} 条记录")
