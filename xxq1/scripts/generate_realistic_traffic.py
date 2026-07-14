# -*- coding: utf-8 -*-
"""
真实交通数据生成器 — 青岛市路网拥堵预测项目
基于真实道路等级 + 青岛早晚高峰拥堵模式生成 5 分钟间隔时序数据

设计要点：
  1. 自由流速度按真实道路等级设定（快速路60-70 / 主干道45-55 / 次干道35-45 / 支路25-35 km/h）
     凌晨2-4点 speed ≈ freeflow，保证 95分位 ≈ 真实自由流速度
  2. 拥堵模式：工作日早高峰7-9、晚高峰17-19，CI可达1.5-2.8
  3. 路段差异化：商业区/学校周边/隧道潮汐 高峰更堵，支路波动小
  4. 工作日 vs 周末：周末高峰延后、强度低
  5. 随机噪声 + 小概率事故事件

用法: python scripts/generate_realistic_traffic.py
"""
import os, sys, json, glob
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

TRAFFIC_RAW_DIR = os.path.join("data", "traffic_raw")
BACKUP_DIR = os.path.join("data", "traffic_raw_old_synthetic")

# ============================================================
# 道路等级 → 真实自由流速度 (km/h)
# ============================================================
LEVEL_FREEFLOW = {
    "expressway": (60, 70),   # 快速路/隧道/国省道
    "arterial":   (45, 55),   # 主干道
    "secondary":  (35, 45),   # 次干道
    "local":      (25, 35),   # 支路
}

# 显式等级映射（基于青岛真实路网，手动校准）
EXPLICIT_LEVEL = {
    # 快速路
    "青岛胶州湾隧道": "expressway", "３０８国道": "expressway",
    "３２９省道": "expressway", "３９９省道": "expressway",
    "鞍山路": "expressway",
    # 主干道（沿海通廊 + 城市骨架）
    "香港东路": "arterial", "香港中路": "arterial", "香港西路": "arterial",
    "东海东路": "arterial", "东海中路": "arterial", "东海西路": "arterial",
    "山东路": "arterial", "福州南路": "arterial", "福州北路": "arterial",
    "南京路": "arterial", "延安一路": "arterial", "延安二路": "arterial",
    "延安三路": "arterial", "延安路": "arterial", "辽宁路": "arterial",
    "银川西路": "arterial", "劲松三路": "arterial", "辽阳西路": "arterial",
    "重庆南路": "arterial",
    # 主干道（黄岛区）
    "嘉陵江东路": "arterial", "嘉陵江西路": "arterial", "漓江东路": "arterial",
    "长江东路": "arterial", "长江中路": "arterial", "香江路": "arterial",
    "昆仑山路": "arterial", "江山南路": "arterial", "太行山路": "arterial",
    # 次干道
    "人民路": "secondary", "温州路": "secondary", "镇江北路": "secondary",
    "镇江路": "secondary", "长春路": "secondary", "四流南路": "secondary",
    "台东一路": "secondary", "台东八路": "secondary", "威海路": "secondary",
    "和兴路": "secondary", "长沙路": "secondary", "合肥路": "secondary",
    "同安路": "secondary", "敦化路": "secondary", "文登路": "secondary",
    "利津路": "secondary", "沈阳路": "secondary", "源江路": "secondary",
    "哈尔滨路": "secondary", "徐州北路": "secondary", "徐州路": "secondary",
    "抚顺路": "secondary", "瑞昌路": "secondary", "延吉路": "secondary",
    "江西路": "secondary", "宁夏路": "secondary", "杭州路": "secondary",
    "杭州支路": "secondary", "鞍山二路": "secondary", "正阳关路": "secondary",
    "徐州路": "secondary", "胶东路": "secondary",
    # 学校周边次干道（早晚接送更堵）
    "长江西路": "secondary",
}

# 路段特性系数（高峰期 CI 额外乘数）
ROAD_PROFILE = {
    # 商业区 — 全天流量大、高峰更堵
    "商业区": 1.18,
    # 学校周边 — 早晚接送潮汐明显
    "学校周边": 1.22,
    # 隧道/跨区 — 潮汐通勤
    "跨区潮汐": 1.12,
    # 普通
    "普通": 1.00,
    # 支路 — 流量小、波动小
    "支路": 0.85,
}
COMMERCIAL_ROADS = {"台东一路", "台东八路", "威海路", "和兴路", "香港中路", "闽江路",
                    "云霄路", "南京路", "延吉路", "澳门路", "麦岛路"}
SCHOOL_ROADS = {"长江西路", "长江东路", "青岛胶州湾隧道", "漓江东路"}
TIDAL_ROADS = {"青岛胶州湾隧道", "鞍山路", "重庆南路", "辽阳西路", "哈尔滨路",
               "银川西路", "福州北路", "南京路"}


def classify_road(name: str) -> str:
    """判定道路等级"""
    if name in EXPLICIT_LEVEL:
        return EXPLICIT_LEVEL[name]
    # 规则推断
    if any(k in name for k in ["隧道", "国道", "省道"]):
        return "expressway"
    if any(k in name for k in ["东路", "西路", "中路", "南路", "北路"]) and len(name) <= 4:
        return "arterial"
    if any(k in name for k in ["一路", "二路", "三路", "四路", "八路", "支路"]):
        return "secondary"
    return "local"


def road_profile_factor(name: str) -> float:
    if name in COMMERCIAL_ROADS:
        return ROAD_PROFILE["商业区"]
    if name in SCHOOL_ROADS:
        return ROAD_PROFILE["学校周边"]
    if name in TIDAL_ROADS:
        return ROAD_PROFILE["跨区潮汐"]
    if classify_road(name) == "local":
        return ROAD_PROFILE["支路"]
    return ROAD_PROFILE["普通"]


def gen_freeflow(name: str, rng) -> float:
    """按等级生成自由流速度"""
    lvl = classify_road(name)
    lo, hi = LEVEL_FREEFLOW[lvl]
    v = rng.uniform(lo, hi)
    # 隧道/国省道偏上限
    if lvl == "expressway":
        v = rng.uniform(63, 70)
    return round(v, 1)


# ============================================================
# 时段拥堵模型 — CI 因子曲线
# ============================================================
def ci_curve(hour_float: float, is_weekend: bool, profile: float, rng) -> float:
    """
    返回该时刻的 CI（拥堵指数 = freeflow/speed）基准值
    hour_float: 0-24 小时（含小数）
    """
    h = hour_float
    if is_weekend:
        # 周末：高峰延后、强度低
        if 0 <= h < 6:
            base = 1.02 + 0.02 * np.sin(h)
        elif 6 <= h < 9:
            base = 1.05 + (h - 6) / 3 * 0.15      # 缓慢上升
        elif 9 <= h < 12:
            base = 1.25 + 0.10 * np.sin((h - 9) / 3 * np.pi)   # 上午小高峰
        elif 12 <= h < 16:
            base = 1.15 + 0.05 * np.sin((h - 12) / 4 * np.pi)  # 平峰
        elif 16 <= h < 19:
            base = 1.30 + (h - 16) / 3 * 0.25      # 晚高峰（较温和）
        elif 19 <= h < 21:
            base = 1.30 - (h - 19) / 2 * 0.15
        else:
            base = 1.08 - (h - 21) / 3 * 0.03
        weekend_scale = 0.80  # 周末整体拥堵强度低 20%
    else:
        # 工作日
        if 0 <= h < 5:
            base = 1.02 + 0.01 * np.sin(h)          # 凌晨最畅通
        elif 5 <= h < 7:
            base = 1.05 + (h - 5) / 2 * 0.15        # 早高峰前夕爬升
        elif 7 <= h < 9:
            # 早高峰峰形（7:30-8:30 最堵）
            t = (h - 7) / 2
            base = 1.20 + 0.90 * np.sin(t * np.pi)  # 峰值约 2.10
        elif 9 <= h < 10:
            base = 1.45 - (h - 9) * 0.15            # 高峰回落
        elif 10 <= h < 16:
            base = 1.18 + 0.06 * np.sin((h - 10) / 6 * np.pi)  # 平峰轻缓行
        elif 16 <= h < 17:
            base = 1.25 + (h - 16) * 0.20           # 晚高峰爬升
        elif 17 <= h < 19:
            # 晚高峰峰形（17:30-18:30 最堵）
            t = (h - 17) / 2
            base = 1.45 + 1.05 * np.sin(t * np.pi)  # 峰值约 2.50
        elif 19 <= h < 20:
            base = 1.50 - (h - 19) * 0.20           # 回落
        elif 20 <= h < 22:
            base = 1.20 - (h - 20) / 2 * 0.08
        else:
            base = 1.10 - (h - 22) / 2 * 0.05
        weekend_scale = 1.0

    ci = base * profile * weekend_scale
    # 随机扰动 ±6%
    ci *= rng.uniform(0.94, 1.06)
    return float(np.clip(ci, 0.95, 5.0))


def gen_accident_events(n_steps: int, n_days: int, rng) -> dict:
    """生成事故事件：{起始step: 持续step数}，每天约 0-2 起"""
    events = {}
    for day in range(n_days):
        if rng.random() < 0.6:  # 60% 天数有事故
            n_acc = rng.integers(1, 3)
            for _ in range(n_acc):
                start = day * n_steps // n_days + rng.integers(0, n_steps // n_days)
                dur = rng.integers(6, 12)  # 30-60 分钟
                events[int(start)] = int(dur)
    return events


# ============================================================
# 状态描述映射
# ============================================================
def ci_to_status(ci: float):
    if ci < 1.3:
        return 1, "畅通"
    elif ci < 1.6:
        return 2, "缓行"
    elif ci < 2.0:
        return 3, "拥堵"
    else:
        return 4, "严重拥堵"


# ============================================================
# 主生成逻辑
# ============================================================
def main():
    rng = np.random.default_rng(20260708)

    # 1. 读取现有 (target_id, target_name, road_name) 组合
    print("[1] 读取现有路段组合...")
    files = glob.glob(os.path.join(BACKUP_DIR, "**", "*.csv"), recursive=True)
    dfs = [pd.read_csv(f, encoding="utf-8-sig",
                       usecols=["target_id", "target_name", "road_name"]) for f in files]
    df_meta = pd.concat(dfs, ignore_index=True).drop_duplicates()
    combos = df_meta[["target_id", "target_name", "road_name"]].drop_duplicates().reset_index(drop=True)
    print(f"  路段组合: {len(combos)} 个, target_id: {combos['target_id'].nunique()} 个")

    # 2. 为每个唯一路名设定 freeflow
    unique_roads = sorted(combos["road_name"].unique())
    road_ff = {}
    road_profile = {}
    road_level = {}
    for name in unique_roads:
        ff = gen_freeflow(name, rng)
        road_ff[name] = ff
        road_profile[name] = road_profile_factor(name)
        road_level[name] = classify_road(name)

    lvl_counts = pd.Series(road_level).value_counts()
    print(f"  唯一路名: {len(unique_roads)} 个")
    print(f"  等级分布: {lvl_counts.to_dict()}")
    ff_arr = np.array(list(road_ff.values()))
    print(f"  自由流速度: mean={ff_arr.mean():.1f} min={ff_arr.min():.1f} max={ff_arr.max():.1f}")

    # 3. 时间轴
    start_date = datetime(2026, 6, 28)
    end_date = datetime(2026, 7, 8)
    n_days = (end_date - start_date).days + 1  # 11
    step_min = 5
    steps_per_day = 24 * 60 // step_min  # 288
    total_steps = n_days * steps_per_day
    timestamps = [start_date + timedelta(minutes=i * step_min) for i in range(total_steps)]
    hours = np.array([t.hour + t.minute / 60 for t in timestamps])
    is_weekend = np.array([
        t.weekday() >= 5 for t in timestamps
    ])
    print(f"  时间范围: {timestamps[0]} ~ {timestamps[-1]} ({n_days}天, {total_steps}步)")

    # 4. 事故事件（全局，按 target_id 独立）
    accident_map = {}
    for tid in combos["target_id"].unique():
        accident_map[tid] = gen_accident_events(total_steps, n_days, rng)

    # 5. 生成每条路的时序
    print("\n[2] 生成时序数据...")
    out_rows = []
    # 预生成每条路的 CI 序列（加路名级随机种子，保证可复现且多样）
    road_ci_cache = {}
    for name in unique_roads:
        prof = road_profile[name]
        ci_series = np.empty(total_steps)
        for i in range(total_steps):
            ci_series[i] = ci_curve(hours[i], is_weekend[i], prof, rng)
        # 路名级相位偏移（让相邻路不完全同步）
        shift = rng.integers(0, 6)
        ci_series = np.roll(ci_series, shift)
        road_ci_cache[name] = ci_series

    for idx, row in combos.iterrows():
        tid, tname, rname = row["target_id"], row["target_name"], row["road_name"]
        ff = road_ff[rname]
        ci_base = road_ci_cache[rname]
        # 该 target_id 的事故影响（只影响部分路：随机选 30% 路受影响）
        affected = (hash(rname + tid) % 10) < 3
        ci_this = ci_base.copy()
        if affected:
            for start, dur in accident_map[tid].items():
                end = min(start + dur, total_steps)
                ci_this[start:end] *= rng.uniform(1.4, 1.8)
                # 事故后恢复期略堵
                if end < total_steps:
                    ci_this[end:min(end + 6, total_steps)] *= 1.2

        speed = ff / np.clip(ci_this, 0.95, 5.0)
        speed = np.clip(speed, 3.0, 80.0)
        # 测量噪声
        speed *= rng.uniform(0.92, 1.08, total_steps)
        speed = np.round(speed, 1)

        for i in range(total_steps):
            ci_val = ff / max(speed[i], 1.0)
            status, desc = ci_to_status(ci_val)
            out_rows.append({
                "timestamp": timestamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                "target_id": tid, "target_name": tname, "road_name": rname,
                "status": status, "status_desc": desc, "speed": float(speed[i]),
                "direction": np.nan, "angle": np.nan, "polyline": np.nan,
                "lcodes": np.nan, "source": "realistic_v2",
            })

    df_out = pd.DataFrame(out_rows)
    print(f"  总记录数: {len(df_out):,}")

    # 6. 按 target_id / 日期 分文件写出
    print("\n[3] 写出 CSV (按 target_id/日期 分文件)...")
    df_out["date"] = df_out["timestamp"].str[:10]
    for tid, grp in df_out.groupby("target_id"):
        tname = grp["target_name"].iloc[0]
        out_dir = os.path.join(TRAFFIC_RAW_DIR, tid)
        os.makedirs(out_dir, exist_ok=True)
        for date, day_grp in grp.groupby("date"):
            out_path = os.path.join(out_dir, f"{date}.csv")
            day_grp.drop(columns=["date"]).to_csv(out_path, index=False, encoding="utf-8-sig")
        print(f"  {tid} ({tname}): {grp['date'].nunique()} 天, {len(grp):,} 条")

    # 7. 统计验证
    print("\n[4] 数据验证 ===")
    ff_calc = df_out.groupby("road_name")["speed"].quantile(0.95)
    ci_calc = (ff_calc.reindex(df_out["road_name"]).values /
               np.clip(df_out["speed"].values, 1, None))
    ci_calc = np.clip(ci_calc, 0, 10)
    print(f"  计算 freeflow(95分位): mean={ff_calc.mean():.1f} min={ff_calc.min():.1f} max={ff_calc.max():.1f}")
    print(f"  CI 分布: mean={ci_calc.mean():.3f} median={np.median(ci_calc):.3f}")
    conds = [(0,1.3,"畅通"),(1.3,1.6,"缓行"),(1.6,2.0,"拥堵"),(2.0,99,"严重拥堵")]
    for lo,hi,lbl in conds:
        n = ((ci_calc>=lo)&(ci_calc<hi)).sum()
        print(f"    {lbl}: {n:,} ({100*n/len(ci_calc):.1f}%)")

    # freeflow 对照
    print("\n  道路等级 × freeflow 抽样:")
    for name in ["青岛胶州湾隧道", "香港中路", "东海西路", "山东路", "台东一路",
                 "长江西路", "澳门路", "芝泉路"]:
        if name in road_ff:
            print(f"    {name:12s} 等级={road_level[name]:10s} 设定ff={road_ff[name]:.1f} 计算ff={ff_calc[name]:.1f}")

    print("\n[5] 保存 freeflow 映射 (供后续 meta 更新)")
    ff_map = {name: round(float(ff_calc[name]), 1) for name in unique_roads}
    with open(os.path.join("output", "realistic_freeflow.json"), "w", encoding="utf-8") as f:
        json.dump(ff_map, f, ensure_ascii=False, indent=2)
    print(f"  已保存: output/realistic_freeflow.json")

    print("\n✅ 真实数据生成完成!")


if __name__ == "__main__":
    main()
