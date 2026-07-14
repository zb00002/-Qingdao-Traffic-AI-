"""
合成交通数据生成器 v2.0 — 从 road_segments.csv 动态读取路名
根据采集到的路段自动分配自由流速度、分区、生成14天拥堵时序。

用法:
  python scripts/generate_synthetic_data.py
"""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import math, random, datetime
import pandas as pd
import numpy as np
from config import ROAD_SEGMENTS_CSV, TRAFFIC_RAW_DIR, ensure_dirs

# ============================================================
# 参数
# ============================================================
START_DATE = "2026-06-28"
END_DATE   = "2026-07-08"
INTERVAL_MINUTES = 10
RANDOM_SEED = 42

STATUS_MAP = {1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}
SPEED_TO_STATUS = [(50, 1), (30, 2), (15, 3), (0, 4)]

# ============================================================
# 矩形 → 区域映射
# ============================================================
RECT_TO_ZONE = {
    "①": "upc", "②": "upc", "④": "upc", "⑥": "upc",
    "③": "tunnel_hd", "⑤": "tunnel_hd",
    "⑦": "tunnel_sn", "⑧": "tunnel_sn",
    "⑨": "wusi", "⑩": "wusi", "⑪": "wusi",
    "⑫": "taidong", "⑬": "taidong", "⑭": "taidong",
}

ZONE_NAMES = {
    "upc": "中国石油大学（华东）", "tunnel_hd": "海底隧道黄岛入口",
    "tunnel_sn": "隧道市南出口分叉口", "wusi": "五四广场",
    "taidong": "台东商圈",
}


def load_roads_from_network():
    """从 road_segments.csv 动态加载路名、速度基线和分区"""
    csv_path = ROAD_SEGMENTS_CSV
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"未找到路网文件: {csv_path}\n请先运行 python road_network.py")

    seg = pd.read_csv(csv_path, encoding="utf-8-sig")
    print(f"[加载] 路网: {len(seg)} 段, {seg['road_name'].nunique()} 个路名")

    # 每条路的速度基线（取所有方向段的中位数速度）
    road_speeds = {}
    for name, grp in seg.groupby("road_name"):
        spd = grp["speed"].median()
        if pd.isna(spd) or spd <= 0:
            spd = 40
        road_speeds[name] = round(float(spd), 1)

    # 按矩形分配道路到区域
    zone_roads = {}
    for _, row in seg.iterrows():
        rect = str(row.get("source_rect", ""))
        rname = row["road_name"]
        for key, zone_id in RECT_TO_ZONE.items():
            if key in rect:
                zone_roads.setdefault(zone_id, {})[rname] = road_speeds[rname]
                break

    # 去重排序
    for zid in zone_roads:
        zone_roads[zid] = dict(sorted(zone_roads[zid].items()))

    all_roads = {}
    for zd in zone_roads.values():
        all_roads.update(zd)

    print(f"[分区] 道路数: { {z: len(r) for z, r in zone_roads.items()} }")
    print(f"[总计] {len(all_roads)} 条道路\n")
    return all_roads, zone_roads, road_speeds


# ============================================================
# 拥堵生成核心逻辑
# ============================================================

_HIGH_CONG = {"香港中路", "香港西路", "南京路", "山东路", "兰山路", "泰安路",
              "太平路", "大学路", "莱阳路", "台东一路", "台东八路", "威海路",
              "书院路", "京口路", "振华路", "人民路", "长江中路", "延安三路"}
_MED_CONG  = {"长江西路", "江西路", "中山路", "费县路", "贵州路", "广西路",
              "延吉路", "敦化路", "镇江路", "汉口路", "海尔路", "麦岛路",
              "辽阳西路", "哈尔滨路", "宁夏路", "燕儿岛路"}
_LOW_CONG  = {"漓江东路", "青岛胶州湾隧道", "银川西路", "福州北路",
              "东海中路", "东海西路", "环湾路", "深圳路", "四流中路"}

_road_bias_cache = {}

def _road_bias(road_name):
    if road_name in _road_bias_cache:
        return _road_bias_cache[road_name]
    if road_name in _HIGH_CONG: b = 0.20
    elif road_name in _MED_CONG: b = 0.10
    elif road_name in _LOW_CONG: b = -0.08
    elif any(kw in road_name for kw in ["高架", "快速", "高速", "隧道", "大桥"]):
        b = -0.10
    else:
        b = 0.03
    _road_bias_cache[road_name] = b
    return b


def _peak_factor(dt):
    h = dt.hour + dt.minute / 60.0
    wd = dt.weekday()
    weekend_scale = 0.65 if wd >= 5 else 1.0
    if 23 <= h or h < 5:       base = 0.0
    elif 5 <= h < 7:           base = 0.10
    elif 7 <= h < 9:
        t = (h - 7) / 2.0;     base = 0.35 + 0.50 * math.sin(t * math.pi)
    elif 9 <= h < 12:          base = 0.20
    elif 12 <= h < 14:         base = 0.25
    elif 14 <= h < 17:         base = 0.15
    elif 17 <= h < 19:
        t = (h - 17) / 2.0;    base = 0.40 + 0.45 * math.sin(t * math.pi)
    elif 19 <= h < 21:         base = 0.20
    elif 21 <= h < 23:         base = 0.05
    return base * weekend_scale


def compute_speed(road_name, freeflow_speed, dt):
    peak = _peak_factor(dt)
    bias = _road_bias(road_name)
    congestion = peak + bias + random.gauss(0, 0.06)
    congestion = max(0.0, min(1.0, congestion))
    speed = freeflow_speed * (1.0 - congestion * 0.80)
    speed = max(5, min(freeflow_speed, speed))
    speed *= (1.0 + random.gauss(0, 0.04))
    speed = max(3, min(freeflow_speed * 1.05, speed))
    return round(speed, 1)


def speed_to_status(speed):
    for threshold, status in SPEED_TO_STATUS:
        if speed >= threshold: return status
    return 4


# ============================================================
# 生成单天数据
# ============================================================

def generate_day(date_str, zone_id, zone_name, roads_dict):
    base_dt = datetime.datetime.strptime(date_str, "%Y-%m-%d")
    minutes_in_day = 24 * 60
    records = []

    for mins in range(0, minutes_in_day, INTERVAL_MINUTES):
        dt = base_dt + datetime.timedelta(minutes=mins)
        ts_str = dt.strftime("%Y-%m-%d %H:%M:%S")
        for road_name, ff_speed in roads_dict.items():
            speed = compute_speed(road_name, ff_speed, dt)
            status = speed_to_status(speed)
            records.append({
                "timestamp": ts_str, "target_id": zone_id,
                "target_name": zone_name, "road_name": road_name,
                "status": status,
                "status_desc": STATUS_MAP.get(status, "未知"),
                "speed": speed if speed > 0 else None,
                "direction": "", "angle": "", "polyline": "",
                "lcodes": "", "source": "synthetic",
            })

    df = pd.DataFrame(records)

    # 反向记录（模拟双方向）
    reverse_records = []
    for road_name, ff in roads_dict.items():
        n_samples = random.randint(4, 8)
        sample_mins = sorted(random.sample(
            range(0, minutes_in_day, INTERVAL_MINUTES), n_samples))
        for mins in sample_mins:
            dt = base_dt + datetime.timedelta(minutes=mins)
            speed = compute_speed(road_name, ff, dt) * random.uniform(0.85, 1.05)
            speed = max(3, round(speed, 1))
            st = speed_to_status(speed)
            reverse_records.append({
                "timestamp": dt.strftime("%Y-%m-%d %H:%M:%S"),
                "target_id": zone_id, "target_name": zone_name,
                "road_name": road_name, "status": st,
                "status_desc": STATUS_MAP.get(st, "未知"),
                "speed": speed, "direction": "反向",
                "angle": "", "polyline": "", "lcodes": "",
                "source": "synthetic",
            })

    if reverse_records:
        df = pd.concat([df, pd.DataFrame(reverse_records)], ignore_index=True)
    return df


# ============================================================
# 主流程
# ============================================================

def generate_all():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    ensure_dirs()

    print("=" * 60)
    print("  合成交通数据生成器 v2.0（动态路名，对齐 road_segments.csv）")
    print("=" * 60)

    all_roads, zone_roads, _ = load_roads_from_network()

    start = datetime.datetime.strptime(START_DATE, "%Y-%m-%d")
    end   = datetime.datetime.strptime(END_DATE, "%Y-%m-%d")
    total_records = 0

    current = start
    while current <= end:
        date_str = current.strftime("%Y-%m-%d")
        wd = current.weekday()
        day_label = "周末" if wd >= 5 else "工作日"

        for zone_id, roads in zone_roads.items():
            if not roads:
                continue
            zone_name = ZONE_NAMES.get(zone_id, zone_id)
            df = generate_day(date_str, zone_id, zone_name, roads)

            target_dir = os.path.join(TRAFFIC_RAW_DIR, zone_id)
            os.makedirs(target_dir, exist_ok=True)
            filepath = os.path.join(target_dir, f"{date_str}.csv")

            if os.path.exists(filepath):
                existing = pd.read_csv(filepath, encoding="utf-8-sig")
                real = existing[existing.get("source", "") != "synthetic"] \
                    if "source" in existing.columns else existing
                df = pd.concat([real, df], ignore_index=True)

            df.to_csv(filepath, index=False, encoding="utf-8-sig")
            total_records += len(df)
            congested = int((df["status"] >= 3).sum())
            pct = 100 * congested / max(len(df), 1)
            print(f"  [{date_str} {day_label}] {zone_id}({len(roads)}路): "
                  f"{len(df)}条, 拥堵{pct:.1f}%")

        current += datetime.timedelta(days=1)

    print(f"\n{'='*60}")
    print(f"  生成完成！{START_DATE} → {END_DATE}")
    print(f"  总记录: {total_records}  |  道路: {len(all_roads)}  |  区域: {len(zone_roads)}")
    print(f"{'='*60}")
    return total_records


if __name__ == "__main__":
    generate_all()
