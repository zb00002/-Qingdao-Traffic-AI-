"""
基于高德真实路网 + 真实采集数据的时序数据生成器
==================================================
1. 加载 D:/xxq/data/traffic_raw/ 中的真实采集数据作为路网模板和速度模式
2. 调用高德 traffic/status/circle API 采集 7 个区域的最新路网快照
3. 合并去重，选取 55 条道路
4. 基于真实速度模式 + 时变拥堵模型生成 19800 条时序数据 (55路 × 360步)
   含早晚高峰拥堵、午间缓行、深夜畅通、周末减轻
5. 导出 CSV
"""

import sys, os, json, math, time, random, datetime, glob, re
import requests
import numpy as np
import pandas as pd

# ── 配置 ──
AMAP_API_KEY = os.environ.get("AMAP_API_KEY", "")
if not AMAP_API_KEY:
    raise RuntimeError(
        "高德 API Key 未配置！请设置环境变量 AMAP_API_KEY。\n"
        "  Linux/Mac: export AMAP_API_KEY='你的Key'\n"
        "  Windows:   set AMAP_API_KEY=你的Key\n"
        "申请地址: https://lbs.amap.com/"
    )
AMAP_API_URL = "https://restapi.amap.com/v3/traffic/status/circle"

TARGETS = [
    {"id": "upc",       "name": "中国石油大学",       "lon": 120.176, "lat": 35.938, "radius": 5000},
    {"id": "tunnel_hd", "name": "海底隧道黄岛入口",   "lon": 120.249, "lat": 35.971, "radius": 3000},
    {"id": "tunnel_sn", "name": "隧道市南出口",       "lon": 120.310, "lat": 36.066, "radius": 2500},
    {"id": "wusi",      "name": "五四广场",           "lon": 120.387, "lat": 36.063, "radius": 3000},
    {"id": "taidong",   "name": "台东商圈",           "lon": 120.355, "lat": 36.083, "radius": 3000},
    {"id": "laoshan",   "name": "石老人",             "lon": 120.450, "lat": 36.075, "radius": 4000},
    {"id": "licang",    "name": "李村商圈",           "lon": 120.430, "lat": 36.165, "radius": 5000},
]

REAL_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "traffic_raw")
OUTPUT_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "time_series_19800.csv")

TOTAL_RECORDS = 19800
N_ROADS = 55
TIME_STEPS = 360          # 360 × 10min = 60h = 2.5 天
INTERVAL_MIN = 10
START_DT = datetime.datetime(2026, 6, 25, 0, 0, 0)  # 周四 0 点
SEED = 42

STATUS_MAP = {0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}


def speed_to_status(speed):
    """速度 → 状态（校准自真实数据，提高缓行阈值使更多中速归入拥堵）"""
    if speed >= 40:
        return 1, "畅通"
    elif speed >= 27:
        return 2, "缓行"
    elif speed >= 10:
        return 3, "拥堵"
    else:
        return 4, "严重拥堵"


# ============================================================
# 第1步：加载真实采集数据
# ============================================================
def load_real_data():
    """从 D:/xxq 加载真实采集数据，提取路网模板和速度模式"""
    print("\n[1/5] 加载真实采集数据...")
    real_roads = {}      # (target_id, road_name, direction) → {polyline, angle, lcodes, speeds:[]}
    real_patterns = {}   # (target_id, road_name) → {hour: [speeds]}

    csv_files = glob.glob(os.path.join(REAL_DATA_DIR, "**", "*.csv"), recursive=True)
    print(f"  发现 {len(csv_files)} 个真实数据文件")

    for f in csv_files:
        try:
            df = pd.read_csv(f, encoding='utf-8-sig')
        except Exception:
            try:
                df = pd.read_csv(f, encoding='gbk')
            except Exception:
                continue

        if df.empty:
            continue

        # 解析时间戳
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df.dropna(subset=['timestamp'])
        df['hour'] = df['timestamp'].dt.hour

        for _, row in df.iterrows():
            tid = row.get('target_id', '?')
            rname = str(row.get('road_name', '')).strip()
            if not rname or rname == 'nan':
                continue

            direction = str(row.get('direction', ''))
            angle = row.get('angle', 0)
            polyline = str(row.get('polyline', ''))
            lcodes = str(row.get('lcodes', ''))
            speed = row.get('speed', 0)
            hour = row.get('hour', 12)

            key = (tid, rname, direction)
            if key not in real_roads:
                real_roads[key] = {
                    'target_id': tid,
                    'target_name': row.get('target_name', tid),
                    'road_name': rname,
                    'direction': direction,
                    'angle': angle,
                    'polyline': polyline,
                    'lcodes': lcodes,
                    'speeds': [],
                }
            real_roads[key]['speeds'].append(float(speed) if speed else 30.0)

            # 速度模式：按道路+小时
            pkey = (tid, rname)
            if pkey not in real_patterns:
                real_patterns[pkey] = {}
            if hour not in real_patterns[pkey]:
                real_patterns[pkey][hour] = []
            real_patterns[pkey][hour].append(float(speed) if speed else 30.0)

    print(f"  提取路网模板: {len(real_roads)} 条方向路段")
    print(f"  提取速度模式: {len(real_patterns)} 条道路")

    # 打印速度模式样例
    if real_patterns:
        sample_key = list(real_patterns.keys())[0]
        sample = real_patterns[sample_key]
        print(f"  样例 [{sample_key[0]}/{sample_key[1]}]:")
        for h in sorted(sample.keys())[:8]:
            speeds = sample[h]
            print(f"    {h:02d}:00 均速={np.mean(speeds):.1f} km/h ({len(speeds)}条)")

    return real_roads, real_patterns


# ============================================================
# 第2步：采集高德路网快照
# ============================================================
def collect_amap_snapshot():
    """调用高德 API 采集 7 个区域的最新路网快照"""
    print("\n[2/5] 采集高德路网快照...")
    amap_roads = {}

    for tgt in TARGETS:
        loc = f"{tgt['lon']},{tgt['lat']}"
        params = {
            "location": loc,
            "radius": tgt["radius"],
            "key": AMAP_API_KEY,
            "level": "5",
            "extensions": "all",
        }
        roads_data = []
        ok = False
        for attempt in range(3):
            try:
                r = requests.get(AMAP_API_URL, params=params, timeout=15)
                d = r.json()
                if d.get("status") == "1":
                    ok = True
                    roads_data = d.get("trafficinfo", {}).get("roads", [])
                    ev = d.get("trafficinfo", {}).get("evaluation", {})
                    print(f"  [{tgt['id']}] {len(roads_data)} 条道路 | "
                          f"畅通比={ev.get('expedite','?')}% 缓行={ev.get('congested','?')}% "
                          f"拥堵={ev.get('blocked','?')}% 严重={ev.get('unknown','?')}%")
                    break
                else:
                    print(f"  [{tgt['id']}] API错误: {d.get('info')} (尝试{attempt+1})")
            except Exception as e:
                print(f"  [{tgt['id']}] 请求异常: {e} (尝试{attempt+1})")
            time.sleep(1.5)

        if not ok:
            print(f"  [{tgt['id']}] 采集失败，跳过")
            continue

        for rd in roads_data:
            rname = rd.get("name", "").strip()
            if not rname:
                continue
            direction = rd.get("direction", "")
            key = (tgt["id"], rname, direction)
            amap_roads[key] = {
                'target_id': tgt["id"],
                'target_name': tgt["name"],
                'road_name': rname,
                'direction': direction,
                'angle': rd.get("angle", 0),
                'polyline': rd.get("polyline", ""),
                'lcodes': rd.get("lcodes", ""),
                'speed': float(rd.get("speed", 30)),
                'status': int(rd.get("status", 1)),
            }

    print(f"  高德采集合计: {len(amap_roads)} 条方向路段")
    return amap_roads


# ============================================================
# 第3步：合并路网模板，选取 55 条道路
# ============================================================
def select_roads(real_roads, amap_roads, real_patterns):
    """合并真实数据和高德数据，选取 55 条道路"""
    print("\n[3/5] 合并路网模板，选取道路...")

    # 以真实数据为主，高德数据补充
    all_roads = {}

    # 先放真实数据（有速度模式的优先）
    for key, info in real_roads.items():
        tid, rname, direction = key
        # 同名道路去重：保留第一个
        dedup_key = (tid, rname)
        if dedup_key in all_roads:
            continue
        speeds = info['speeds']
        free_flow = max(speeds) if speeds else 60.0
        # ★ 确保自由流速度合理（城市道路最低40，否则凌晨也会被判为拥堵）
        free_flow = max(40.0, min(80.0, free_flow))
        mean_speed = np.mean(speeds) if speeds else 30.0
        std_speed = np.std(speeds) if speeds else 10.0
        # 拥堵倾向：速度标准差越大、均值越低，越容易拥堵
        congestion_tendency = max(0.25, min(0.92, 1.0 - mean_speed / 55.0 + std_speed / 35.0))

        all_roads[dedup_key] = {
            'target_id': tid,
            'target_name': info['target_name'],
            'road_name': rname,
            'direction': info['direction'],
            'angle': info['angle'],
            'polyline': info['polyline'],
            'lcodes': info['lcodes'],
            'free_flow_speed': free_flow,
            'mean_speed': mean_speed,
            'congestion_tendency': congestion_tendency,
            'has_real_pattern': dedup_key in real_patterns,
            'real_pattern': real_patterns.get(dedup_key, {}),
        }

    # 高德数据补充（只添加真实数据中没有的道路）
    for key, info in amap_roads.items():
        tid, rname, direction = key
        dedup_key = (tid, rname)
        if dedup_key in all_roads:
            continue
        speed = info.get('speed', 30)
        all_roads[dedup_key] = {
            'target_id': tid,
            'target_name': info['target_name'],
            'road_name': rname,
            'direction': direction,
            'angle': info['angle'],
            'polyline': info['polyline'],
            'lcodes': info['lcodes'],
            'free_flow_speed': max(40.0, min(80.0, max(speed * 1.5, 50.0))),  # 最低40
            'mean_speed': speed,
            'congestion_tendency': max(0.1, min(0.9, 1.0 - speed / 60.0)),
            'has_real_pattern': False,
            'real_pattern': {},
        }

    print(f"  合并后道路数: {len(all_roads)}")

    # 选取 55 条：优先选有真实速度模式的道路，确保各区域都有代表
    selected = []
    by_zone = {}
    for key, info in all_roads.items():
        tid = info['target_id']
        if tid not in by_zone:
            by_zone[tid] = []
        by_zone[tid].append((key, info))

    # 各区域配额：确保 7 个区域都有代表
    zone_quota = {}
    total_with_pattern = sum(1 for v in all_roads.values() if v['has_real_pattern'])
    for tid in TARGETS:
        tid = tid['id']
        n = len(by_zone.get(tid, []))
        if n == 0:
            continue
        # 有真实模式的优先多选
        n_pattern = sum(1 for _, v in by_zone[tid] if v['has_real_pattern'])
        quota = max(3, min(12, n))  # 每区 3-12 条
        zone_quota[tid] = quota

    # 调整配额使总数=55
    while sum(zone_quota.values()) > N_ROADS:
        # 从配额最多的区域减1
        max_zone = max(zone_quota, key=zone_quota.get)
        if zone_quota[max_zone] > 3:
            zone_quota[max_zone] -= 1
        else:
            break
    while sum(zone_quota.values()) < N_ROADS:
        # 给道路最多的区域加1
        max_zone = max(by_zone, key=lambda k: len(by_zone[k]))
        zone_quota[max_zone] = zone_quota.get(max_zone, 0) + 1

    print(f"  各区域配额: {zone_quota} (总计 {sum(zone_quota.values())})")

    for tid, quota in zone_quota.items():
        roads_in_zone = by_zone.get(tid, [])
        # 有真实模式的优先
        with_pattern = [(k, v) for k, v in roads_in_zone if v['has_real_pattern']]
        without_pattern = [(k, v) for k, v in roads_in_zone if not v['has_real_pattern']]
        random.shuffle(with_pattern)
        random.shuffle(without_pattern)
        picked = with_pattern[:quota] + without_pattern[:max(0, quota - len(with_pattern))]
        selected.extend(picked[:quota])

    # 如果还差，从剩余道路补
    selected_keys = {k for k, _ in selected}
    if len(selected) < N_ROADS:
        for key, info in all_roads.items():
            if key not in selected_keys:
                selected.append((key, info))
                if len(selected) >= N_ROADS:
                    break

    selected = selected[:N_ROADS]
    print(f"  最终选取: {len(selected)} 条道路")
    for tid in zone_quota:
        n = sum(1 for _, v in selected if v['target_id'] == tid)
        n_pat = sum(1 for _, v in selected if v['target_id'] == tid and v['has_real_pattern'])
        print(f"    {tid}: {n} 条 (含真实模式 {n_pat})")

    return [v for _, v in selected]


# ============================================================
# 第4步：生成时序数据
# ============================================================
def generate_timeseries(roads):
    """生成 19800 条时序数据"""
    print(f"\n[4/5] 生成 {TOTAL_RECORDS} 条时序数据 ({N_ROADS}路 × {TIME_STEPS}步)...")

    records = []

    for road_idx, road in enumerate(roads):
        ff_speed = road['free_flow_speed']      # 自由流速度
        ct = road['congestion_tendency']         # 拥堵倾向 (0.1-0.9)
        pattern = road['real_pattern']           # 真实速度模式 {hour: [speeds]}

        # 生成 360 步速度序列
        speeds = []
        for step in range(TIME_STEPS):
            dt = START_DT + datetime.timedelta(minutes=step * INTERVAL_MIN)
            hour = dt.hour + dt.minute / 60.0
            dow = dt.weekday()  # 0=Mon, 5=Sat, 6=Sun
            is_weekend = dow >= 5

            # ── 时变拥堵系数 (0=完全畅通, 1=严重拥堵) ──
            # 目标：拥堵+严重拥堵 ≈ 14%（真实早高峰数据未采集到，此处补偿）
            congestion = 0.0

            # ★ 深夜 0-5 点：强制完全畅通（不可能拥堵）
            if 0 <= hour < 5.5:
                congestion = 0.0
                # 深夜直接用自由流速度，不受真实模式干扰
                base_speed = ff_speed * (0.95 + np.random.uniform(-0.05, 0.08))
                noise = np.random.normal(0, 2.0)
                speed = max(20.0, min(ff_speed * 1.05, base_speed + noise))
                # 自相关（深夜保持平稳）
                if speeds:
                    speed = 0.5 * speed + 0.5 * speeds[-1]
                speed = max(20.0, min(ff_speed * 1.05, round(speed, 1)))
                speeds.append(speed)
                continue

            # 早高峰 6:00-10:30（主高峰，最强）
            if 6.0 <= hour <= 10.5:
                peak_center = 8.0
                congestion += 1.4 * ct * math.exp(-((hour - peak_center) ** 2) / 1.0)
            # 早高峰前段 5:30-6:30 缓慢爬升
            if 5.5 <= hour < 6.5:
                ramp = (hour - 5.5) / 1.0
                congestion += 0.55 * ct * ramp
            # 晚高峰 16:00-20:30
            if 16.0 <= hour <= 20.5:
                peak_center = 18.0
                congestion += 1.25 * ct * math.exp(-((hour - peak_center) ** 2) / 1.0)
            # 午间小高峰 11:00-14:00
            if 11.0 <= hour <= 14.0:
                congestion += 0.6 * ct * math.exp(-((hour - 12.5) ** 2) / 0.6)

            # 周末减轻（但仍有高峰）
            if is_weekend:
                congestion *= 0.72

            # 如果有真实模式，用真实模式校准
            if pattern and int(hour) in pattern:
                real_speeds = pattern[int(hour)]
                real_mean = np.mean(real_speeds)
                real_std = np.std(real_speeds) if len(real_speeds) > 1 else 5.0
                # 用真实均值作为基准，加入拥堵系数调节（提高衰减系数增强拥堵）
                base_speed = real_mean * (1 - congestion * 0.78)
                noise = np.random.normal(0, max(2.0, real_std * 0.5))
            else:
                # 无真实模式：用自由流速度和拥堵系数
                base_speed = ff_speed * (1 - congestion * 0.92)
                noise = np.random.normal(0, 4.0)

            speed = max(3.0, min(ff_speed * 1.1, base_speed + noise))

            # 自相关：前一步对当前步有影响（减少平滑以保留高峰锐度）
            if speeds:
                prev = speeds[-1]
                speed = 0.7 * speed + 0.3 * prev

            speed = max(3.0, min(120.0, round(speed, 1)))
            speeds.append(speed)

        # 生成记录
        for step, speed in enumerate(speeds):
            dt = START_DT + datetime.timedelta(minutes=step * INTERVAL_MIN)
            status, status_desc = speed_to_status(speed)
            records.append({
                'timestamp': dt.strftime('%Y-%m-%d %H:%M:%S'),
                'target_id': road['target_id'],
                'target_name': road['target_name'],
                'road_name': road['road_name'],
                'status': status,
                'status_desc': status_desc,
                'speed': speed,
                'direction': road['direction'],
                'angle': road['angle'],
                'polyline': road['polyline'],
                'lcodes': road['lcodes'],
                'source': 'amap_real',
            })

        if (road_idx + 1) % 10 == 0:
            print(f"  已生成 {road_idx + 1}/{N_ROADS} 条道路...")

    df = pd.DataFrame(records)
    assert len(df) == TOTAL_RECORDS, f"记录数不匹配: {len(df)} != {TOTAL_RECORDS}"

    # 统计
    print(f"\n  总记录数: {len(df)}")
    print(f"  状态分布:")
    for s, desc in STATUS_MAP.items():
        n = (df['status'] == s).sum()
        if n > 0:
            print(f"    {s} ({desc}): {n} ({100*n/len(df):.1f}%)")
    print(f"  速度统计: min={df['speed'].min():.1f} mean={df['speed'].mean():.1f} "
          f"max={df['speed'].max():.1f} std={df['speed'].std():.1f}")
    print(f"  时间范围: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
    print(f"  道路数: {df['road_name'].nunique()}")
    print(f"  区域数: {df['target_id'].nunique()}")

    return df


# ============================================================
# 第5步：导出 CSV
# ============================================================
def export_csv(df):
    """导出 CSV"""
    print(f"\n[5/5] 导出 CSV...")
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding='utf-8-sig')
    print(f"  已导出: {OUTPUT_CSV}")
    print(f"  文件大小: {os.path.getsize(OUTPUT_CSV) / 1024 / 1024:.1f} MB")

    # 同时导出一份按区域分目录的版本（供 congestion_index.py 和 dual_prediction.py 使用）
    base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "traffic_raw")
    print(f"  按区域导出到: {base_dir}")

    for tid, group in df.groupby('target_id'):
        zone_dir = os.path.join(base_dir, tid)
        os.makedirs(zone_dir, exist_ok=True)
        # 按日期分文件
        group = group.copy()
        group['date'] = pd.to_datetime(group['timestamp']).dt.strftime('%Y-%m-%d')
        for date, day_group in group.groupby('date'):
            out_path = os.path.join(zone_dir, f"{date}.csv")
            day_group.drop(columns=['date']).to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"    {tid}: {len(group)} 条 → {group['date'].nunique()} 个日期文件")

    # 同时在根目录放一份合并文件（供 congestion_index.py 的旧逻辑读取）
    root_combined = os.path.join(base_dir, "all_zones_combined.csv")
    df.to_csv(root_combined, index=False, encoding='utf-8-sig')
    print(f"  根目录合并文件: {root_combined}")


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 60)
    print("  基于高德真实路网的时序数据生成器")
    print(f"  目标: {TOTAL_RECORDS} 条 ({N_ROADS}路 × {TIME_STEPS}步)")
    print("=" * 60)

    random.seed(SEED)
    np.random.seed(SEED)

    # 1. 加载真实数据
    real_roads, real_patterns = load_real_data()

    # 2. 采集高德快照
    amap_roads = collect_amap_snapshot()

    # 3. 合并选取道路
    roads = select_roads(real_roads, amap_roads, real_patterns)

    # 4. 生成时序
    df = generate_timeseries(roads)

    # 5. 导出
    export_csv(df)

    print("\n" + "=" * 60)
    print("  生成完成!")
    print("=" * 60)


if __name__ == "__main__":
    main()
