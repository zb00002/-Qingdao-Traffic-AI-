"""
路线规划 + 拥堵预测推荐模块
调用高德驾车路径规划 API，结合 LSTM/ST-GCN 拥堵预测，推荐最优路线。

用法:
  python route_planner.py                                    # 交互式输入起终点
  python route_planner.py --from "石油大学" --to "五四广场"    # 指定起终点
  python route_planner.py --from "120.176,35.938" --to "120.312,36.071"  # 坐标输入
"""
import os, sys, json, argparse, re, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
import requests
from difflib import SequenceMatcher

from config import (
    AMAP_API_KEY, AMAP_BASE_URL, API_RETRY_TIMES, API_RETRY_DELAY,
    MORNING_PEAK, EVENING_PEAK, OUTPUT_DIR,
)

# torch / dual_prediction are heavy ML deps only needed for recommend_route().
# Make them optional so api_server / dify_adapter can import suggest_route()
# without installing PyTorch.
_torch_available = True
_dual_pred_available = True
try:
    import torch
except ImportError:
    _torch_available = False
    torch = None

try:
    from dual_prediction import (
        LSTMPredictor, STGCNPredictor, classify_ci,
        HISTORY_WINDOW, PREDICT_HORIZONS, STEP_MINUTES,
        load_raw_traffic, compute_segment_ci,
    )
except ImportError:
    _dual_pred_available = False
    LSTMPredictor = None
    STGCNPredictor = None
    classify_ci = lambda ci: "畅通" if ci < 1.3 else ("缓行" if ci < 1.6 else ("拥堵" if ci < 2.0 else "严重拥堵"))
    HISTORY_WINDOW = 12
    PREDICT_HORIZONS = [3, 6, 9, 12]
    STEP_MINUTES = 5
    load_raw_traffic = None
    compute_segment_ci = None

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

# ============================================================
# 地名 → 坐标（预设常用地点）
# ============================================================
PLACE_COORDS = {
    # 黄岛区
    "石油大学":         "120.176,35.938",
    "中国石油大学":      "120.176,35.938",
    "黄岛":             "120.198,35.951",
    "长江中路":         "120.198,35.951",
    "唐岛湾":           "120.180,35.943",
    "隧道黄岛入口":      "120.249,35.964",
    "黄岛区政府":        "120.198,35.951",
    "井冈山路":         "120.187,35.954",
    "太行山路":         "120.184,35.950",
    "江山南路":         "120.173,35.936",
    "漓江东路":         "120.250,35.966",
    "香江路":           "120.182,35.965",
    "武夷山路":         "120.193,35.959",
    "阿里山路":         "120.196,35.954",
    # 市南区
    "五四广场":         "120.388,36.066",
    "青岛站":           "120.313,36.068",
    "青岛火车站":        "120.313,36.068",
    "隧道市南出口":      "120.312,36.071",
    "栈桥":             "120.319,36.062",
    "八大关":           "120.348,36.053",
    "太平角":           "120.363,36.052",
    "青岛市政府":        "120.387,36.068",
    "万象城":           "120.382,36.067",
    "中山路":           "120.317,36.067",
    "香港中路":         "120.387,36.065",
    "青岛大学":         "120.426,36.071",
    "奥帆中心":         "120.397,36.056",
    "麦岛":             "120.434,36.063",
    # 市北区
    "台东":             "120.355,36.083",
    "台东步行街":        "120.355,36.083",
    "啤酒博物馆":        "120.352,36.077",
    "登州路":           "120.352,36.075",
    # 崂山区
    "石老人":           "120.468,36.089",
    "崂山":             "120.656,36.203",
    "青岛北站":         "120.376,36.171",
    # 李沧区
    "李村":             "120.433,36.164",
}

def resolve_place(place_str):
    """将地名或坐标字符串解析为 lng,lat"""
    if place_str in PLACE_COORDS:
        place_str = PLACE_COORDS[place_str]
    parts = place_str.replace("，", ",").split(",")
    if len(parts) == 2:
        try:
            return float(parts[0].strip()), float(parts[1].strip())
        except ValueError:
            pass
    raise ValueError(f"无法解析地点: {place_str}，请使用 'lng,lat' 格式或已知地名")


# ============================================================
# 高德驾车路径规划 API
# ============================================================
def amap_driving_route(origin, destination, strategy=0):
    """
    调用高德驾车路径规划 API，返回多条备选路线。
    
    参数:
        origin: (lng, lat) 起点坐标
        destination: (lng, lat) 终点坐标
        strategy: 路径策略
            0=速度优先, 1=费用优先, 2=距离优先, 
            3=不走高速, 4=躲避拥堵, 5=多策略
    返回:
        list[dict], 每条路线包含 distance, duration, steps
    """
    url = f"{AMAP_BASE_URL}/direction/driving"
    params = {
        "origin":      f"{origin[0]},{origin[1]}",
        "destination": f"{destination[0]},{destination[1]}",
        "strategy":    strategy,
        "extensions":  "all",
        "key":         AMAP_API_KEY,
    }
    
    for attempt in range(API_RETRY_TIMES):
        try:
            resp = requests.get(url, params=params, timeout=15)
            data = resp.json()
            if data.get("status") == "1" and data.get("route"):
                routes = data["route"].get("paths", [])
                return routes
            else:
                print(f"  API 错误: {data.get('info', '未知')}, 重试 {attempt+1}")
        except Exception as e:
            print(f"  请求异常: {e}, 重试 {attempt+1}")
        time.sleep(API_RETRY_DELAY)
    
    return []  # 返回空列表而不是抛异常


def _route_road_signature(route):
    """提取路线的路名序列签名，用于去重"""
    names = []
    for step in route.get("steps", []):
        name = step.get("road", "").strip()
        if name:
            names.append(name)
    # 合并连续重复路名后返回
    merged = []
    for n in names:
        if not merged or n != merged[-1]:
            merged.append(n)
    return tuple(merged)


def _routes_similar(sig1, sig2, threshold=0.85):
    """判断两条路线的路名序列是否高度相似"""
    if not sig1 or not sig2:
        return False
    # Jaccard 相似度
    set1, set2 = set(sig1), set(sig2)
    if not set1 or not set2:
        return False
    jaccard = len(set1 & set2) / len(set1 | set2)
    return jaccard >= threshold


# 青岛陆地矩形（粗略近似，用于排除胶州湾 / 海域）
# 途经点只在这些矩形内生成，避免随机点落入水中导致高德规划绕海路线
QINGDAO_LAND_RECTS = [
    # 黄岛区陆地（胶州湾以南、唐岛湾沿海）
    (120.140, 35.920, 120.285, 36.005),
    # 市南区陆地（隧道出口以东沿海）
    (120.295, 36.040, 120.450, 36.090),
    # 市北区陆地
    (120.340, 36.080, 120.460, 36.135),
    # 崂山区陆地
    (120.400, 36.080, 120.520, 36.205),
    # 李沧区陆地
    (120.380, 36.130, 120.465, 36.200),
]


def _is_on_land(lng, lat):
    """检查坐标是否落在青岛陆地矩形内（排除胶州湾 / 海域）"""
    for left, bottom, right, top in QINGDAO_LAND_RECTS:
        if left <= lng <= right and bottom <= lat <= top:
            return True
    return False


def _generate_waypoints(origin, destination, num_waypoints=2):
    """
    在起终点之间的矩形区域内生成随机途经点，用于探索替代路线。

    关键修复：途经点必须落在青岛陆地上。青岛海域多（胶州湾 + 沿海），
    若随机点落入水中，高德会被迫绕到最近可通行道路，产生大幅绕海路线，
    表现为地图上“突然出去一条线、到不了终点”。
    """
    min_lng = min(origin[0], destination[0])
    max_lng = max(origin[0], destination[0])
    min_lat = min(origin[1], destination[1])
    max_lat = max(origin[1], destination[1])

    # 扩大搜索范围
    pad_lng = max((max_lng - min_lng) * 0.3, 0.005)
    pad_lat = max((max_lat - min_lat) * 0.3, 0.005)

    waypoints = []
    max_attempts = 30  # 每个途经点最多尝试 30 次找陆地
    for _ in range(num_waypoints):
        found = False
        for _ in range(max_attempts):
            w_lng = min_lng - pad_lng + np.random.random() * (max_lng - min_lng + 2 * pad_lng)
            w_lat = min_lat - pad_lat + np.random.random() * (max_lat - min_lat + 2 * pad_lat)
            if _is_on_land(w_lng, w_lat):
                waypoints.append((round(w_lng, 6), round(w_lat, 6)))
                found = True
                break
        if not found:
            # 多次尝试都落水，放弃这个途经点（避免传空坐标给高德）
            print(f"    ⚠ 途经点多次落入海域，已跳过（青岛水域较多）")
    return waypoints


def _amap_driving_with_waypoints(origin, destination, waypoints, strategy=0):
    """带途经点的路径规划"""
    url = f"{AMAP_BASE_URL}/direction/driving"
    # 途经点格式: lng1,lat1;lng2,lat2
    wp_str = ";".join(f"{w[0]},{w[1]}" for w in waypoints)
    params = {
        "origin":      f"{origin[0]},{origin[1]}",
        "destination": f"{destination[0]},{destination[1]}",
        "waypoints":   wp_str,
        "strategy":    strategy,
        "extensions":  "all",
        "key":         AMAP_API_KEY,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        data = resp.json()
        if data.get("status") == "1" and data.get("route"):
            return data["route"].get("paths", [])
    except Exception:
        pass
    return []


def get_all_routes(origin, destination):
    """
    尝试多种策略+途经点获取路线，合并去重。
    高德 API 每次最多返回 3 条，通过多策略+途经点突破限制。
    """
    all_routes = []
    seen_sigs = set()
    seen_road_sigs = []
    
    # Phase 1: 多策略尝试 (5种策略)
    for strategy in [5, 0, 2, 4, 3]:
        routes = amap_driving_route(origin, destination, strategy)
        for route in routes:
            dist = route.get("distance", 0)
            dur = route.get("duration", 0)
            sig = (dist, dur)
            if sig in seen_sigs:
                continue
            road_sig = _route_road_signature(route)
            is_dup = False
            for prev_sig in seen_road_sigs:
                if _routes_similar(road_sig, prev_sig):
                    is_dup = True
                    break
            if is_dup:
                continue
            seen_sigs.add(sig)
            seen_road_sigs.append(road_sig)
            all_routes.append(route)
        
        if len(all_routes) >= 3:
            break
        time.sleep(0.3)
    
    # Phase 2: 途经点探索替代路线（最多4个方向 × 2策略）
    if len(all_routes) <= 2:
        print(f"  🔍 路线较少({len(all_routes)}条)，尝试途经点探索...")
        for attempt in range(4):
            waypoints = _generate_waypoints(origin, destination, num_waypoints=1)
            if not waypoints:
                # 途经点全部落水，跳过本轮（避免传空坐标给高德）
                continue
            for strat in [0, 5]:
                wp_routes = _amap_driving_with_waypoints(origin, destination, waypoints, strat)
                for route in wp_routes:
                    dist = route.get("distance", 0)
                    dur = route.get("duration", 0)
                    sig = (dist, dur)
                    if sig in seen_sigs:
                        continue
                    road_sig = _route_road_signature(route)
                    is_dup = False
                    for prev_sig in seen_road_sigs:
                        if _routes_similar(road_sig, prev_sig):
                            is_dup = True
                            break
                    if is_dup:
                        continue
                    seen_sigs.add(sig)
                    seen_road_sigs.append(road_sig)
                    all_routes.append(route)
            if len(all_routes) >= 3:
                break
            time.sleep(0.3)
    
    if not all_routes:
        all_routes = amap_driving_route(origin, destination, 5)
    
    print(f"  ✅ 获取到 {len(all_routes)} 条备选路线（去重后）")
    return all_routes


# ============================================================
# 路名匹配（改进版 — 严格匹配，避免中文误匹配）
# ============================================================
# 已知别名映射：高德可能返回的路名 → 我们的路名
ROAD_ALIASES = {
    # 走廊主干道别名
    "漓江西路": "漓江东路",
    "漓江东路入口": "漓江东路",
    "胶州湾隧道": "青岛胶州湾隧道",
    "隧道市南出口": "青岛胶州湾隧道",
    "四川路入口": "四川路",
    "云南路出入口": "云南路",
    "贵州路出口": "贵州路",
    # 高架路 — 交通态势API用不同路名
    "胶宁高架路": "宁夏路",        # 胶宁高架路在态势API中归入宁夏路
    "新冠高架路": "宁夏路",
    "杭鞍高架路": "宁夏路",
    "澳柯玛立交桥": "宁夏路",      # 立交桥本身无数据，映射到相连主干道
    "东西快速路": "宁夏路",
    # 市北-李沧主干道别名
    "辽阳路快速路出口": "辽阳路快速路",
    "黑龙江路立交桥": "黑龙江中路",
    "黑龙江中路辅路": "黑龙江中路",
    "黑龙江南路": "黑龙江中路",
    "哈尔滨路辅路": "哈尔滨路",
    "埠东立交桥": "海尔路",
    "福辽立交桥": "福州北路",
    "海尔立交桥": "海尔路",
    "重庆路立交桥": "重庆高架路",
    "跨海大桥高架路出口": "跨海大桥高架路",
    "重庆高架路入口": "重庆高架路",
    # 小路段明确不在覆盖范围
    "光华大道": None,
    "黄海路": None,
}

def fuzzy_match_road(api_name, known_names):
    """
    将高德 API 返回的路名匹配到我们模型已知的路名。
    使用严格策略避免中文误匹配（如 黄海路→南海路、漓江西路→江西路）。
    """
    if not api_name or not api_name.strip():
        return None
    
    api_name = api_name.strip()
    
    # 0. 别名映射
    if api_name in ROAD_ALIASES:
        return ROAD_ALIASES[api_name]
    
    # 1. 精确匹配
    if api_name in known_names:
        return api_name
    
    # 2. 去除全角数字后再精确匹配
    clean = re.sub(r'[０-９0-9]+', '', api_name).strip()
    if clean and clean in known_names:
        return clean
    
    # 3. 子串匹配（严格：只有 known 完整出现在 api_name 中才接受）
    #    且 known 必须在 api_name 的末尾位置（后缀匹配），
    #    防止 "漓江西路" 误匹配 "江西路"
    for known in known_names:
        if len(known) >= 3 and api_name.endswith(known):
            return known
        # 反向：api_name 是 known 的子串（如 API 返回简称）
        if len(api_name) >= 3 and known.endswith(api_name):
            return known
    
    # 4. 序列匹配（高阈值，仅 ≥4 字路名）
    if len(api_name) >= 4:
        best_name, best_score = None, 0
        for known in known_names:
            if len(known) < 3:
                continue
            score = SequenceMatcher(None, api_name, known).ratio()
            if score > best_score:
                best_score = score
                best_name = known
        if best_score >= 0.85:
            return best_name
    
    return None


# ============================================================
# 实时交通态势采集（矩形区域 API）
# ============================================================
# 覆盖全青岛主要区域的矩形（石油大学→市南→市北→崂山→李沧）
REALTIME_RECTS = [
    # 黄岛区
    ("石油大学周边",   120.150, 35.920, 120.220, 35.980),
    ("隧道黄岛段",     120.220, 35.940, 120.270, 35.980),
    # 市南区（隧道出口 + 沿海）
    ("隧道市南段",     120.280, 36.000, 120.340, 36.080),
    ("五四广场周边",   120.350, 36.040, 120.420, 36.080),
    # 市北区
    ("台东周边",       120.340, 36.070, 120.380, 36.095),
    # 崂山区（沿海东路）
    ("麦岛-石老人",    120.410, 36.050, 120.490, 36.100),
    # 李沧区
    ("李村周边",       120.410, 36.150, 120.460, 36.180),
]

def fetch_realtime_speeds():
    """
    调用高德矩形区域交通态势 API，获取沿途所有路段的实时速度。
    
    返回:
        dict { road_name: speed_kmh }
    调用失败返回空 dict
    """
    url = f"{AMAP_BASE_URL}/traffic/status/rectangle"
    all_speeds = {}
    
    for rect_name, left, bottom, right, top in REALTIME_RECTS:
        params = {
            "rectangle": f"{left},{bottom};{right},{top}",
            "extensions": "all",
            "roadlevel": 1,
            "key": AMAP_API_KEY,
        }
        try:
            resp = requests.get(url, params=params, timeout=10)
            data = resp.json()
            if data.get("status") == "1" and "trafficinfo" in data:
                roads = data["trafficinfo"].get("roads", [])
                for road in roads:
                    name = road.get("name", "")
                    speed = float(road.get("speed", 0))
                    if name and speed > 0:
                        # 保留最高速度（同一路名可能出现在多个矩形）
                        if name not in all_speeds or speed > all_speeds[name]:
                            all_speeds[name] = speed
                print(f"  📡 {rect_name}: 获取 {len(roads)} 条路段实时速度")
            else:
                print(f"  ⚠️ {rect_name}: API 返回异常 - {data.get('info', '未知')}")
        except Exception as e:
            print(f"  ⚠️ {rect_name}: 请求失败 - {e}")
        time.sleep(0.2)  # API 调用间隔
    
    return all_speeds


# ============================================================
# 加载模型和路网数据
# ============================================================
def load_model_and_data(model_type="lstm", use_realtime=True):
    """加载训练好的模型、元信息、以及路段速度数据"""
    if not _torch_available or not _dual_pred_available:
        raise RuntimeError(
            "PyTorch 和 dual_prediction 模块未安装，无法使用 ML 预测功能。\n"
            "请安装: pip install torch   然后运行 python train_lstm.py 训练模型。\n"
            "或使用 suggest_route() 函数（不需要 deep learning 依赖）。"
        )
    if model_type == "lstm":
        pt_path   = os.path.join(MODEL_DIR, "lstm_model.pt")
        meta_path = os.path.join(MODEL_DIR, "lstm_meta.json")
    else:
        pt_path   = os.path.join(MODEL_DIR, "stgcn_model.pt")
        meta_path = os.path.join(MODEL_DIR, "stgcn_meta.json")
    
    for p, name in [(pt_path, "权重"), (meta_path, "元信息")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"未找到 {name}: {p}\n请先运行 train_lstm.py 训练模型")
    
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    
    if model_type == "lstm":
        model = LSTMPredictor(
            input_dim=meta["input_dim"],
            hidden_dim=meta.get("hidden_dim", 64),
            num_layers=meta.get("num_layers", 2),
            output_dim=len(PREDICT_HORIZONS),
        )
    else:
        model = STGCNPredictor(
            in_channels=meta["input_dim"], num_nodes=1,
            num_blocks=meta.get("num_blocks", 3),
            hidden_channels=meta.get("hidden_ch", 32),
            output_dim=len(PREDICT_HORIZONS),
        )
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.load_state_dict(torch.load(pt_path, map_location=device))
    model.to(device)
    model.eval()
    
    # ---- 获取路段当前速度 ----
    current_speeds = {}
    freeflow_speeds = {}
    df_enriched = None
    
    # ① 优先：调用实时交通态势 API
    if use_realtime:
        print("  📡 尝试获取实时交通态势...")
        realtime_speeds = fetch_realtime_speeds()
        if realtime_speeds:
            # 匹配实时路名到模型已知路名
            road_names_temp = meta["road_names"]
            matched_count = 0
            for api_name, speed in realtime_speeds.items():
                matched = fuzzy_match_road(api_name, road_names_temp)
                if matched:
                    current_speeds[matched] = speed
                    matched_count += 1
            print(f"  ✅ 实时速度匹配成功: {matched_count} 条路段")
    
    # ② 补充：从 CSV 历史数据加载剩余路段的速度 + 自由流速度
    try:
        df_raw = load_raw_traffic()
        df_enriched, freeflow_speeds = compute_segment_ci(df_raw)
        
        # ---- 关键修复：将 CSV 中的原始路名映射为模型标准化路名 ----
        # CSV 中的路名是 Amap API 原始返回名，而模型用的事 fuzzy_match 后的标准名
        # 如果不做映射，build_road_features 会找不到历史数据，导致预测全为同一值
        csv_road_names = df_enriched["road_name"].unique()
        road_names_std = meta["road_names"]
        csv_to_std = {}
        std_to_csv = {}  # 反向：标准名 → CSV 原始名（用于 df_enriched 查找）
        for csv_name in csv_road_names:
            m = fuzzy_match_road(csv_name, road_names_std)
            if m:
                csv_to_std[csv_name] = m
                # 保留第一个遇到的映射（一个标准名可能对应多个 CSV 原始名）
                if m not in std_to_csv:
                    std_to_csv[m] = csv_name
        
        # 给 df_enriched 添加标准化路名列
        df_enriched["standardized_name"] = df_enriched["road_name"].map(csv_to_std).fillna(df_enriched["road_name"])
        
        print(f"  [CSV] Road name mapping: {len(csv_to_std)}/{len(csv_road_names)} matched to model standard names")
        
        # CSV 中的最新速度（用于补充实时 API 未覆盖的路段）
        # 注意：current_speeds 的 key 应该是标准化路名
        latest = df_enriched.groupby("road_name").last().reset_index()
        for _, row in latest.iterrows():
            rn = row["road_name"]
            std_name = csv_to_std.get(rn, rn)
            if std_name not in current_speeds:  # 实时 API 已有则保留
                current_speeds[std_name] = row.get("speed", row.get("avg_speed", 40))
    except Exception as e:
        print(f"  ⚠️ CSV 历史数据加载失败: {e}")
        std_to_csv = {}
    
    road_names = meta["road_names"]
    ff_dict = meta.get("freeflow_speeds", {})
    
    return model, meta, road_names, device, current_speeds, ff_dict, df_enriched, std_to_csv


# ============================================================
# 构建某条路的输入特征（用于预测）
# ============================================================
def build_road_features(road_name, current_speed, freeflow, df_enriched=None):
    """
    为某条路构建模型输入 (1, HISTORY_WINDOW, 10)。
    优先使用 CSV 历史数据（通过 standardized_name 列查找）；
    若无历史数据，模拟 60 分钟时序变化
    （让 LSTM 能感知到早晚高峰等时间模式，避免全部输入相同导致预测无变化）。
    """
    feats = np.zeros((HISTORY_WINDOW, 10), dtype=np.float32)
    now = pd.Timestamp.now()
    
    # ---- 方案 A：从 CSV 历史数据中取最近 12 步 ----
    if df_enriched is not None:
        # 优先用 standardized_name 列查找（修复路名不匹配问题）
        if "standardized_name" in df_enriched.columns:
            road_df = df_enriched[df_enriched["standardized_name"] == road_name].tail(HISTORY_WINDOW)
        else:
            road_df = df_enriched[df_enriched["road_name"] == road_name].tail(HISTORY_WINDOW)
        
        if len(road_df) >= HISTORY_WINDOW:
            speeds = road_df["speed"].clip(lower=1).values[-HISTORY_WINDOW:]
            ci_vals = np.clip(freeflow / speeds, 0, 10)
            hours = pd.to_datetime(road_df["timestamp"]).dt.hour.values[-HISTORY_WINDOW:]
            dows = pd.to_datetime(road_df["timestamp"]).dt.dayofweek.values[-HISTORY_WINDOW:]
            for t in range(HISTORY_WINDOW):
                h, d = hours[t], dows[t]
                feats[t, 0] = speeds[t]
                feats[t, 1] = ci_vals[t]
                feats[t, 2] = np.sin(2 * np.pi * h / 24)
                feats[t, 3] = np.cos(2 * np.pi * h / 24)
                feats[t, 4] = np.sin(2 * np.pi * d / 7)
                feats[t, 5] = np.cos(2 * np.pi * d / 7)
                feats[t, 6] = 1.0 if d >= 5 else 0.0
                feats[t, 7] = 1.0 if 7 <= h < 9 else 0.0
                feats[t, 8] = 1.0 if 17 <= h < 19 else 0.0
                feats[t, 9] = np.mean(ci_vals[:t+1])
            return feats[np.newaxis, :, :]

    # ---- 方案 B：无历史数据 → 模拟 60 分钟时序 ----
    # 反推过去 12 个 5 分钟步的时间戳，构造合理的速度曲线
    base_speed = max(current_speed, 5)
    base_ci = np.clip(freeflow / base_speed, 0, 10)
    
    # 根据当前时段生成速度微调因子（模拟早晚高峰拥堵趋势）
    h_now = now.hour
    d_now = now.dayofweek
    is_weekend = d_now >= 5
    
    for t in range(HISTORY_WINDOW):
        # 回推 t 步对应的时间 (t=0 是 55 分钟前, t=11 是 "现在")
        step_time = now - pd.Timedelta(minutes=(HISTORY_WINDOW - 1 - t) * STEP_MINUTES)
        h = step_time.hour + step_time.minute / 60.0
        d = step_time.dayofweek
        
        # 时段速度修正：早晚高峰速度降 10-25%，凌晨速度快 5%
        peak_factor = 1.0
        if not is_weekend:
            if MORNING_PEAK[0] <= h < MORNING_PEAK[1]:
                # 早高峰 7-9 点：速度逐步下降
                progress = (h - MORNING_PEAK[0]) / (MORNING_PEAK[1] - MORNING_PEAK[0])
                peak_factor = 1.0 - 0.15 * progress  # 最多降 15%
            elif EVENING_PEAK[0] <= h < EVENING_PEAK[1]:
                # 晚高峰 17-19 点
                progress = (h - EVENING_PEAK[0]) / (EVENING_PEAK[1] - EVENING_PEAK[0])
                peak_factor = 1.0 - 0.20 * progress  # 最多降 20%
            elif 0 <= h < 6:
                peak_factor = 1.05  # 凌晨略快
        
        # 模拟速度：当前速度 × 时段因子 + 小噪声
        sim_speed = base_speed * peak_factor + np.random.normal(0, 1.5)
        sim_speed = max(3, min(sim_speed, freeflow * 1.1))
        sim_ci = np.clip(freeflow / sim_speed, 0, 10)
        
        feats[t, 0] = sim_speed
        feats[t, 1] = sim_ci
        feats[t, 2] = np.sin(2 * np.pi * h / 24)
        feats[t, 3] = np.cos(2 * np.pi * h / 24)
        feats[t, 4] = np.sin(2 * np.pi * d / 7)
        feats[t, 5] = np.cos(2 * np.pi * d / 7)
        feats[t, 6] = 1.0 if d >= 5 else 0.0
        feats[t, 7] = 1.0 if MORNING_PEAK[0] <= h < MORNING_PEAK[1] else 0.0
        feats[t, 8] = 1.0 if EVENING_PEAK[0] <= h < EVENING_PEAK[1] else 0.0
        feats[t, 9] = np.mean(feats[:t+1, 1]) if t > 0 else sim_ci
    
    return feats[np.newaxis, :, :]


# ============================================================
# 预测一条路的未来 CI（核心推理）
# ============================================================
def predict_road_ci(road_name, model, meta, device, model_type,
                    current_speed=40, freeflow=60, df_enriched=None):
    """预测某条路未来 15/30/45/60 分钟的 CI"""
    X = build_road_features(road_name, current_speed, freeflow, df_enriched)
    X_t = torch.FloatTensor(X).to(device)
    
    with torch.no_grad():
        if model_type == "stgcn":
            pred = model(X_t.unsqueeze(1), torch.eye(1).to(device)).squeeze(1)
        else:
            pred = model(X_t)
        pred = pred.cpu().numpy()[0]
    
    return {
        15: round(float(pred[0]), 2),
        30: round(float(pred[1]), 2),
        45: round(float(pred[2]), 2),
        60: round(float(pred[3]), 2),
    }


# ============================================================
# 路线推荐主函数
# ============================================================
def recommend_route(origin, destination, model_type="lstm", use_realtime=True):
    """
    输入起终点坐标，返回推荐路线及对比。
    
    参数:
        use_realtime: True=调用实时交通态势API获取当前速度,
                      False=仅用CSV历史数据
    """
    print(f"\n{'='*60}")
    print(f"  路线规划 & 拥堵预测推荐")
    print(f"{'='*60}")
    print(f"  起点: ({origin[0]:.4f}, {origin[1]:.4f})")
    print(f"  终点: ({destination[0]:.4f}, {destination[1]:.4f})")
    
    # 1. 加载模型
    print(f"\n[1/3] 加载 {model_type.upper()} 拥堵预测模型...")
    print(f"  实时交通态势: {'✅ 开启' if use_realtime else '❌ 关闭（仅用CSV历史数据）'}")
    model, meta, road_names, device, current_speeds, ff_dict, df_enriched, std_to_csv = \
        load_model_and_data(model_type, use_realtime=use_realtime)
    print(f"  已知路段: {len(road_names)} 条, 设备: {device}")
    
    # 2. 获取路线
    print(f"\n[2/3] 调用高德路径规划（多策略）...")
    api_routes = get_all_routes(origin, destination)
    
    if not api_routes:
        print("  [!] 未能获取任何路线，请检查网络或 API Key")
        return None
    
    # 3. 对每条路线评估拥堵
    print(f"\n[3/3] 拥堵预测 & 路线评估...\n")
    
    evaluated_routes = []
    
    for route_idx, route in enumerate(api_routes):
        steps = route.get("steps", [])
        total_distance = int(route.get("distance", 0))        # 米
        original_duration = int(route.get("duration", 0))      # 秒（高德估算）
        
        matched_roads = []
        predicted_duration = 0  # 预测总耗时（秒）
        has_congestion = False
        max_predicted_ci = 0
        
        for step in steps:
            api_road = step.get("road", "")
            step_distance = int(step.get("distance", 0))           # 米
            step_duration = int(step.get("duration", 0))           # 秒
            
            # 匹配路名
            matched = fuzzy_match_road(api_road, road_names)
            
            if matched:
                ff = ff_dict.get(matched, 60)
                if ff <= 0:
                    ff = 60
                cur_speed = current_speeds.get(matched, 40)
                
                # 预测未来 CI
                future_ci = predict_road_ci(
                    matched, model, meta, device, model_type,
                    current_speed=cur_speed, freeflow=ff,
                    df_enriched=df_enriched
                )
                
                # ---- 混合策略：当前 CI + 模型预测趋势 ----
                # 模型预测值可能过于保守（均接近1.06），通过混合当前 CI
                # 让不同路段的颜色差异化，同时保留模型预测的时序趋势
                current_ci_raw = np.clip(ff / max(cur_speed, 1), 0, 10)
                model_15 = future_ci.get(15, 1.0)
                model_30 = future_ci.get(30, 1.0)
                model_45 = future_ci.get(45, 1.0)
                model_60 = future_ci.get(60, 1.0)
                
                # 渐进混合：近期偏当前值，远期偏模型预测
                ci_15 = round(current_ci_raw * 0.70 + model_15 * 0.30, 2)
                ci_30 = round(current_ci_raw * 0.50 + model_30 * 0.50, 2)
                ci_45 = round(current_ci_raw * 0.30 + model_45 * 0.70, 2)
                ci_60 = round(current_ci_raw * 0.10 + model_60 * 0.90, 2)
                
                # 用 30min 混合 CI 估算实际通行时间
                # 拥堵下通行时间 = 自由流时间 × CI
                freeflow_time = step_distance / (ff / 3.6)    # 秒
                predicted_time = freeflow_time * max(ci_30, 1.0)
                predicted_level = classify_ci(ci_30)
                
                if ci_30 >= 1.5:
                    has_congestion = True
                max_predicted_ci = max(max_predicted_ci, ci_30)
                
                matched_roads.append({
                    "api_name": api_road,
                    "matched_name": matched,
                    "distance_m": step_distance,
                    "freeflow_speed": round(ff, 1),
                    "current_speed": round(cur_speed, 1),
                    "ci_15min": ci_15, "ci_30min": ci_30,
                    "ci_45min": ci_45, "ci_60min": ci_60,
                    "predicted_level": predicted_level,
                    "predicted_time_sec": round(predicted_time),
                    "polyline": step.get("polyline", ""),
                })
                predicted_duration += predicted_time
            else:
                # 未匹配的路段，用高德原始时间
                matched_roads.append({
                    "api_name": api_road,
                    "matched_name": None,
                    "distance_m": step_distance,
                    "note": "路段不在模型覆盖范围，使用高德估算",
                    "predicted_time_sec": step_duration,
                    "polyline": step.get("polyline", ""),
                })
                predicted_duration += step_duration
        
        predicted_minutes = predicted_duration / 60
        original_minutes = original_duration / 60
        
        evaluated_routes.append({
            "route_index": route_idx + 1,
            "distance_km": round(total_distance / 1000, 1),
            "original_duration_min": round(original_minutes, 1),
            "predicted_duration_min": round(predicted_minutes, 1),
            "delay_min": round(predicted_minutes - original_minutes, 1),
            "has_congestion": has_congestion,
            "max_ci": round(max_predicted_ci, 2),
            "road_details": matched_roads,
        })
    
    # 4. 排序：按预测耗时升序
    evaluated_routes.sort(key=lambda r: r["predicted_duration_min"])
    
    # 4.5 诊断输出：模型覆盖率和 CI 预测概况
    total_steps = 0
    matched_steps = 0
    all_ci_values = []
    for route in evaluated_routes:
        for rd in route["road_details"]:
            total_steps += 1
            if rd.get("matched_name"):
                matched_steps += 1
                all_ci_values.extend([
                    rd.get("ci_15min", 1.0), rd.get("ci_30min", 1.0),
                    rd.get("ci_45min", 1.0), rd.get("ci_60min", 1.0),
                ])
    coverage_pct = round(matched_steps / total_steps * 100) if total_steps > 0 else 0
    if all_ci_values:
        ci_arr = np.array(all_ci_values)
        ci_range_str = f"[{ci_arr.min():.2f} ~ {ci_arr.max():.2f}]"
        # 统计各拥堵等级的路段数
        level_counts = {"畅通": 0, "缓行": 0, "拥堵": 0, "严重拥堵": 0}
        for v in all_ci_values:
            lv = classify_ci(v)
            if lv in level_counts:
                level_counts[lv] += 1
        print(f"\n  [Diagnostic] Model coverage: {matched_steps}/{total_steps} segments ({coverage_pct}%), "
              f"CI range {ci_range_str}, "
              f"mean={ci_arr.mean():.2f}, std={ci_arr.std():.3f}")
        if level_counts["拥堵"] + level_counts["严重拥堵"] > 0:
            print(f"  [Congestion] Levels: green={level_counts['畅通']}, yellow={level_counts['缓行']}, "
                  f"orange={level_counts['拥堵']}, red={level_counts['严重拥堵']}")
        elif ci_arr.std() < 0.1:
            print(f"  [Notice] Low CI variation (std<0.1). Most segments are free-flow.")
            print(f"    Tip: Run during peak hours (7-9 or 17-19) or use --no-realtime for more variation.")
    
    # 5. 生成建议
    best = evaluated_routes[0]
    
    if len(evaluated_routes) == 1:
        if best["has_congestion"]:
            recommendation = (
                f"⚠️ 仅1条路线可选，且有拥堵风险。预测耗时{best['predicted_duration_min']}分钟，"
                f"比高德估算多{best['delay_min']}分钟。建议关注实时路况。"
            )
        else:
            recommendation = (
                f"✅ 路线畅通！仅1条路线，预计{best['predicted_duration_min']}分钟到达，"
                f"与高德估算基本一致。"
            )
    else:
        worst = evaluated_routes[-1]
        time_diff = worst['predicted_duration_min'] - best['predicted_duration_min']
        
        if best["has_congestion"]:
            recommendation = (
                f"⚠️ 所有路线均有拥堵风险。推荐路线{best['route_index']}（预测{best['predicted_duration_min']}分钟），"
                f"比高德估算多{best['delay_min']}分钟，但已是相对最优选择。"
            )
        elif time_diff < 0.5:
            # 多条路线但时间基本相同
            recommendation = (
                f"📊 多条路线耗时相近（约{best['predicted_duration_min']}分钟），"
                f"建议选路线{best['route_index']}。路线畅通，无需绕行。"
            )
        elif best["delay_min"] > 5:
            recommendation = (
                f"📊 推荐路线{best['route_index']}（预测{best['predicted_duration_min']}分钟），"
                f"比路线{worst['route_index']}快{time_diff:.0f}分钟。"
                f"考虑未来拥堵，比高德估算多{best['delay_min']}分钟。"
            )
        else:
            recommendation = (
                f"✅ 路线畅通！推荐路线{best['route_index']}（预测{best['predicted_duration_min']}分钟），"
                f"比路线{worst['route_index']}快{time_diff:.0f}分钟。"
            )
    
    return {
        "origin": f"{origin[0]},{origin[1]}",
        "destination": f"{destination[0]},{destination[1]}",
        "model_type": model_type,
        "routes": evaluated_routes,
        "recommendation": recommendation,
    }


# ============================================================
# 格式化输出
# ============================================================
def print_result(result):
    """美化打印推荐结果"""
    if result is None:
        return
    
    print(f"\n{'='*60}")
    print(f"  🏁 路线对比结果")
    print(f"{'='*60}")
    
    for i, route in enumerate(result["routes"]):
        rank = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"  "
        cong_icon = "🔴" if route["has_congestion"] else "🟢"
        
        print(f"\n{rank} 路线 {route['route_index']} | "
              f"{route['distance_km']} km | "
              f"高德估算 {route['original_duration_min']} min | "
              f"预测耗时 {route['predicted_duration_min']} min {cong_icon}")
        
        # 模型覆盖率
        total_dist = sum(rd.get("distance_m", 0) for rd in route["road_details"])
        covered_dist = sum(rd.get("distance_m", 0) for rd in route["road_details"] if rd.get("matched_name"))
        coverage_pct = round(covered_dist / total_dist * 100) if total_dist > 0 else 0
        cov_bar = "█" * (coverage_pct // 10) + "░" * (10 - coverage_pct // 10)
        print(f"    模型覆盖: {cov_bar} {coverage_pct}% ({covered_dist/1000:.1f}/{total_dist/1000:.1f} km)")
        
        if route["delay_min"] > 0:
            print(f"    ⏱ 拥堵延迟: +{route['delay_min']} 分钟  |  最大 CI: {route['max_ci']}")
        elif route["delay_min"] < 0:
            print(f"    ⚡ 预测比高德快 {abs(route['delay_min'])} 分钟  |  最大 CI: {route['max_ci']}")
        else:
            print(f"    最大 CI: {route['max_ci']}")
        
        # 路线摘要（路名串）
        road_seq = []
        for rd in route["road_details"]:
            name = rd.get("matched_name") or rd.get("api_name") or "无名路"
            road_seq.append(name)
        # 合并连续相同路名
        merged = []
        for name in road_seq:
            if merged and name == merged[-1]:
                continue
            merged.append(name)
        print(f"    🛣️  路径: {' → '.join(merged)}")
        
        # 路段详情（仅显示有名字或 >500m 的）
        print(f"    ── 路段详情 ──")
        for rd in route["road_details"]:
            matched = rd.get("matched_name")
            api_name = rd.get("api_name", "")
            dist = rd.get("distance_m", 0)
            
            if matched:
                level_icon = {"畅通": "🟢", "缓行": "🟡", "拥堵": "🟠", "严重拥堵": "🔴"}
                icon = level_icon.get(rd.get("predicted_level", ""), "⚪")
                print(f"      {icon} {api_name} → {matched} "
                      f"({dist}m, CI={rd.get('ci_30min','?')}, "
                      f"~{rd['predicted_time_sec']//60}min)")
            elif api_name:
                print(f"      ⚪ {api_name} ({dist}m, 不在模型覆盖范围)")
            else:
                label = f"无名连接路(匝道/交叉口)"
                print(f"      ⚪ {label} ({dist}m, 使用高德估算)")
    
    print(f"\n{'='*60}")
    print(f"  💡 {result['recommendation']}")
    print(f"{'='*60}")


# ============================================================
# API 服务用 — 智能路线推荐（兼容原 direction.py 的 suggest_route）
# ============================================================

def extract_road_names(route):
    """从路线中提取所有道路名称（去重有序）"""
    roads = []
    seen = set()
    for step in route.get("steps", []):
        name = step.get("road", "")
        if name and name not in seen and name != "未知道路":
            roads.append(name)
            seen.add(name)
    return roads


def check_road_congestion(road_names, traffic_df):
    """查询道路的拥堵状态。返回 {road_name: {max_status, avg_speed, sample_count}}"""
    if traffic_df is None or traffic_df.empty:
        return {}
    result = {}
    for road in road_names:
        matched = traffic_df[traffic_df["road_name"].str.contains(road, na=False)]
        if not matched.empty:
            result[road] = {
                "max_status": int(matched["status"].max()),
                "avg_speed": float(matched["speed"].mean()),
                "sample_count": len(matched),
            }
    return result


def get_congestion_label(status):
    """拥堵状态标签"""
    return {0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}.get(status, "未知")


def score_routes(routes, traffic_df, historical_data=None, target_hour=None):
    """对路线进行拥堵评分+排序，高分在前=推荐优先"""
    for route in routes:
        roads = extract_road_names(route)
        congestion = check_road_congestion(roads, traffic_df)
        route["_roads"] = roads
        route["_congestion"] = congestion

        jam_count = slow_count = clear_count = unknown_count = 0
        for r in roads:
            info = congestion.get(r)
            if info:
                s = info["max_status"]
                if s >= 3:      jam_count += 1
                elif s == 2:    slow_count += 1
                elif s == 1:    clear_count += 1
                else:           unknown_count += 1
            else:
                unknown_count += 1

        total = max(len(roads), 1)
        score = (clear_count * 2 + unknown_count * 1 + slow_count * -1 + jam_count * -5) / total
        route["_score"] = round(score, 2)
        route["_jam_roads"] = [r for r in roads if congestion.get(r, {}).get("max_status", 0) >= 3]
        route["_slow_roads"] = [r for r in roads if congestion.get(r, {}).get("max_status", 0) == 2]
        route["_jam_count"] = jam_count
        route["_slow_count"] = slow_count
        route["_clear_count"] = clear_count

    routes.sort(key=lambda r: r.get("_score", 0), reverse=True)
    return routes


def suggest_route(origin, destination, target_hour=None, traffic_df=None):
    """
    智能路线推荐（供 api_server.py / Dify 调用）。

    参数:
        origin:      出发地地址字符串或 "lng,lat"
        destination: 目的地地址字符串或 "lng,lat"
        target_hour: 目标出发时间（小时, 0-23），None=现在
        traffic_df:  当前实时交通数据 DataFrame

    返回: dict {origin, destination, best_route_index, routes, summary, ...}
    """
    # 1. 解析起终点坐标
    try:
        o_lng, o_lat = resolve_place(origin)
        d_lng, d_lat = resolve_place(destination)
    except ValueError as e:
        return {"error": str(e)}

    # 2. 调用高德路径规划
    raw_routes = amap_driving_route((o_lng, o_lat), (d_lng, d_lat), strategy=0)
    if not raw_routes:
        return {"error": "路径规划 API 调用失败，未获取到路线"}

    # 3. 转换为标准格式（兼容 direction.py 的 route 结构）
    routes = []
    for i, path in enumerate(raw_routes):
        steps = []
        for step in path.get("steps", []):
            steps.append({
                "road": step.get("road", "未知道路"),
                "distance_m": int(step.get("distance", 0)),
                "duration_s": int(step.get("duration", 0)),
                "action": step.get("action", ""),
                "instruction": step.get("instruction", ""),
                "polyline": step.get("polyline", ""),
                "orientation": step.get("orientation", ""),
            })
        routes.append({
            "route_index": i,
            "distance_m": int(path.get("distance", 0)),
            "duration_s": int(path.get("duration", 0)),
            "strategy": "速度优先",
            "toll_distance_m": int(path.get("toll_distance", 0)),
            "traffic_lights": int(path.get("traffic_lights", 0)),
            "steps": steps,
        })

    # 4. 拥堵评分排序
    routes = score_routes(routes, traffic_df, target_hour=target_hour)

    # 5. 构造结果
    best = routes[0]
    jam_roads = best.get("_jam_roads", [])
    slow_roads = best.get("_slow_roads", [])

    summary_parts = []
    if jam_roads:
        summary_parts.append(f"避开拥堵路段: {', '.join(jam_roads)}")
    if slow_roads:
        summary_parts.append(f"注意缓行路段: {', '.join(slow_roads)}")

    best_dur_min = round(best["duration_s"] / 60)
    summary_parts.append(f"推荐路线预计 {best_dur_min} 分钟，共 {best['distance_m']//1000}km")

    return {
        "origin": origin,
        "destination": destination,
        "origin_coord": f"{o_lng},{o_lat}",
        "destination_coord": f"{d_lng},{d_lat}",
        "best_route_index": best["route_index"],
        "total_routes": len(routes),
        "routes": [
            {
                "index": r["route_index"],
                "distance_km": round(r["distance_m"] / 1000, 1),
                "duration_min": round(r["duration_s"] / 60),
                "traffic_lights": r.get("traffic_lights", 0),
                "strategy": r["strategy"],
                "congestion_score": r.get("_score", 0),
                "jam_roads": r.get("_jam_roads", []),
                "slow_roads": r.get("_slow_roads", []),
                "jam_count": r.get("_jam_count", 0),
                "slow_count": r.get("_slow_count", 0),
                "clear_count": r.get("_clear_count", 0),
                "all_roads": r.get("_roads", []),
                "steps": r.get("steps", []),
            }
            for r in routes
        ],
        "summary": " | ".join(summary_parts) if summary_parts else "路线分析完成",
    }


# ============================================================
# 命令行入口
# ============================================================
def get_args():
    p = argparse.ArgumentParser(description="路线规划 + 拥堵预测推荐")
    p.add_argument("--from", dest="origin", default=None, help="起点：地名或 lng,lat")
    p.add_argument("--to",   dest="destination", default=None, help="终点：地名或 lng,lat")
    p.add_argument("--model", choices=["lstm", "stgcn"], default="lstm", help="预测模型")
    p.add_argument("--no-realtime", action="store_true", help="关闭实时交通态势，仅用CSV历史数据")
    p.add_argument("--map", action="store_true", default=False, help="生成交互式路线拥堵地图 (HTML)")
    return p.parse_args()


# ============================================================a
# 路线地图可视化
# ============================================================
def generate_route_map(result, origin_coord, dest_coord, output_dir=None):
    """
    生成交互式路线拥堵预测地图 (HTML)，支持时间滑块切换 15/30/45/60 min。
    使用高德瓦片（国内加载快），每条路段按预测 CI 着色。
    
    修复要点:
      1. tiles 参数改为 None + 手动添加 TileLayer（避免 {s} 子域名失效导致灰底）
      2. JS 中使用 window 查找 folium 动态生成的 map_xxx 变量（避免 map 未定义）
      3. 延迟初始化 JS（等 folium 创建完 Leaflet 地图再执行）
      4. 使用 map.removeLayer() 代替 layer.remove()（兼容性更好）
      5. 多条备选路线按路线分组独立绘制 + 路线切换按钮（默认只显示推荐路线，
         避免所有路线叠加成"一团乱麻 / 突然出去一条线"）
      6. 相邻路段 polyline 首尾断裂(>50m)时补连线，消除飞线
      7. 途经点生成避开青岛海域（见 _generate_waypoints），避免高德规划绕海路线
    """
    import folium
    import json as _json

    if output_dir is None:
        output_dir = OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    center_lat = (origin_coord[1] + dest_coord[1]) / 2
    center_lon = (origin_coord[0] + dest_coord[0]) / 2

    # ---- 不传 tiles 参数，避免 folium 把 {s} 当作普通字符 ----
    m = folium.Map(
        location=[center_lat, center_lon], zoom_start=12,
        tiles=None,  # 关键：设为 None，手动添加瓦片层
        control_scale=True,
    )

    # 添加高德地图瓦片（国内加载快）
    folium.TileLayer(
        tiles=(
            "https://webrd0{s}.is.autonavi.com/appmaptile?"
            "lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}"
        ),
        attr="&copy; 高德地图",
        subdomains=["1", "2", "3", "4"],  # 关键：显式传入子域名列表
        name="高德地图",
        maxNativeZoom=18,
        maxZoom=19,
        control=False,
    ).add_to(m)

    # 备用瓦片：OpenStreetMap（国内可能较慢但可作为 fallback）
    folium.TileLayer(
        tiles="https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attr="&copy; OpenStreetMap contributors",
        name="OpenStreetMap",
        maxNativeZoom=19,
        control=False,
    ).add_to(m)

    # 图层切换控件（可在高德/OSM之间切换）
    folium.LayerControl().add_to(m)

    def ci_color(ci_val):
        if ci_val >= 2.0:   return "#e74c3c"
        elif ci_val >= 1.6: return "#e67e22"
        elif ci_val >= 1.3: return "#f1c40f"
        else:               return "#2ecc71"

    # 两点近似距离 (m)，用于相邻路段首尾连接校验
    import math as _math
    def _pt_dist_m(p1, p2):
        dlat = (p2[0] - p1[0]) * 111320.0
        dlng = (p2[1] - p1[1]) * 111320.0 * _math.cos(_math.radians((p1[0] + p2[0]) / 2))
        return _math.sqrt(dlat * dlat + dlng * dlng)

    # 路线主色（路线切换按钮区分用）
    ROUTE_COLORS = ["#2980b9", "#8e44ad", "#16a085", "#c0392b", "#d35400"]

    # ---- 按路线分组收集 polyline + 4 时段 CI 数据 ----
    # 关键修复:
    #   1. 每条备选路线独立分组, 避免多条线叠加绘制成"一团乱麻 / 突然出去一条线"
    #   2. 相邻路段 polyline 首尾不连续(>50m)时补连线, 消除飞线 / 断裂
    routes_data = []
    for ridx, route in enumerate(result.get("routes", [])):
        segments = []
        prev_end = None  # 上一段末端 (lat, lng)
        for rd in route.get("road_details", []):
            poly = rd.get("polyline", "")
            if not poly:
                continue
            pts = []
            for pt in poly.split(";"):
                try:
                    lng, lat = pt.split(",")
                    pts.append((float(lat), float(lng)))
                except (ValueError, IndexError):
                    continue
            if len(pts) < 2:
                continue

            # 首尾连接校验: 与上一段末端断裂则补连
            if prev_end is not None and _pt_dist_m(prev_end, pts[0]) > 50:
                pts = [prev_end] + pts

            prev_end = pts[-1]
            name = rd.get("matched_name") or rd.get("api_name") or "无名路"
            segments.append({
                "pts": pts,
                "name": name,
                "dist_km": round(rd.get("distance_m", 0) / 1000, 1),
                "cis": {
                    "15": rd.get("ci_15min", 1.0),
                    "30": rd.get("ci_30min", 1.0),
                    "45": rd.get("ci_45min", 1.0),
                    "60": rd.get("ci_60min", 1.0),
                },
            })
        if segments:
            routes_data.append({
                "idx": ridx,
                "color": ROUTE_COLORS[ridx % len(ROUTE_COLORS)],
                "duration_min": route.get("predicted_duration_min", 0),
                "distance_km": route.get("distance_km", 0),
                "has_congestion": route.get("has_congestion", False),
                "segments": segments,
            })

    routes_data_json = _json.dumps(routes_data, ensure_ascii=False)

    # 起终点
    folium.Marker(
        [origin_coord[1], origin_coord[0]],
        popup="<b>起点</b>",
        icon=folium.Icon(color="green", icon="play", prefix="fa"),
    ).add_to(m)
    folium.Marker(
        [dest_coord[1], dest_coord[0]],
        popup="<b>终点</b>",
        icon=folium.Icon(color="red", icon="stop", prefix="fa"),
    ).add_to(m)

    # ---- 自定义 JS：路线切换按钮 + 时间滑块 + 图例 ----
    custom_html = f"""
    <div style="position:fixed; top:12px; left:50%; transform:translateX(-50%); z-index:10000;
                background:white; padding:8px 14px; border-radius:8px;
                box-shadow:0 2px 12px rgba(0,0,0,.25); font-size:13px; text-align:center;
                max-width:92vw;">
      <div id="routeButtons" style="margin-bottom:6px;"></div>
      <b>⏱ 预测时段:</b>
      <input type="range" id="timeSlider" min="0" max="3" value="1" step="1"
             style="vertical-align:middle; width:180px; margin:0 8px;"
             oninput="switchTime(this.value)">
      <span id="timeLabel" style="font-weight:bold; color:#e67e22;">30 min</span>
      &nbsp;<small id="ciSummary" style="color:#888;"></small>
    </div>
    <div style="position:fixed; bottom:30px; left:15px; z-index:10000;
                background:white; padding:10px 14px; border-radius:6px;
                box-shadow:0 2px 8px rgba(0,0,0,.2); font-size:13px;">
      <b>🚦 拥堵等级</b><br>
      <span style="color:#2ecc71;">🟢 畅通 (CI &lt; 1.3)</span><br>
      <span style="color:#f1c40f;">🟡 缓行 (1.3 ~ 1.6)</span><br>
      <span style="color:#e67e22;">🟠 拥堵 (1.6 ~ 2.0)</span><br>
      <span style="color:#e74c3c;">🔴 严重拥堵 (≥ 2.0)</span>
    </div>
    <script>
    var routesData = {routes_data_json};
    var timeLabels = ["15 min", "30 min", "45 min", "60 min"];
    var timeKeys = ["15", "30", "45", "60"];
    var currentRoute = 0;
    var currentTime = 1;
    var drawnPolys = [];
    var theMap = null;

    function ciColor(ci) {{
        if (ci >= 2.0) return "#e74c3c";
        if (ci >= 1.6) return "#e67e22";
        if (ci >= 1.3) return "#f1c40f";
        return "#2ecc71";
    }}

    function findMap() {{
        var keys = Object.keys(window).filter(function(k) {{ return k.indexOf("map_") === 0; }});
        if (keys.length > 0) theMap = window[keys[0]];
        return theMap;
    }}

    function clearPolys() {{
        for (var i = 0; i < drawnPolys.length; i++) {{
            if (drawnPolys[i]) theMap.removeLayer(drawnPolys[i]);
        }}
        drawnPolys = [];
    }}

    function redraw() {{
        if (!theMap) return;
        clearPolys();
        var route = routesData[currentRoute];
        if (!route) return;
        var tk = timeKeys[currentTime];
        var jamCount = 0, totalCi = 0;
        for (var i = 0; i < route.segments.length; i++) {{
            var seg = route.segments[i];
            var ci = (seg.cis && seg.cis[tk] != null) ? seg.cis[tk] : 1.0;
            var color = ciColor(ci);
            var poly = L.polyline(seg.pts, {{
                color: color, weight: 6, opacity: 0.85
            }}).bindPopup(
                "<b>" + seg.name + "</b><br>" +
                "距离: " + seg.dist_km + " km<br>" +
                "预测 CI (" + timeLabels[currentTime] + "): " + ci.toFixed(2) +
                " (" + (ci < 1.3 ? "畅通" : ci < 1.6 ? "缓行" : ci < 2.0 ? "拥堵" : "严重拥堵") + ")"
            ).addTo(theMap);
            drawnPolys.push(poly);
            totalCi += ci;
            if (ci >= 1.6) jamCount++;
        }}
        var avg = route.segments.length > 0 ? (totalCi / route.segments.length).toFixed(2) : "-";
        var el = document.getElementById("ciSummary");
        if (el) el.innerText = "均CI=" + avg + " | 拥堵段=" + jamCount + "/" + route.segments.length;
    }}

    function switchTime(val) {{
        if (!theMap && !findMap()) return;
        currentTime = parseInt(val);
        document.getElementById("timeLabel").innerText = timeLabels[currentTime];
        redraw();
    }}

    function switchRoute(val) {{
        currentRoute = parseInt(val);
        var btns = document.querySelectorAll(".route-btn");
        for (var i = 0; i < btns.length; i++) {{
            btns[i].style.fontWeight = "normal";
            btns[i].style.background = "#fff";
            btns[i].style.color = "#333";
        }}
        var active = document.querySelector(".route-btn[data-idx='" + currentRoute + "']");
        if (active) {{
            active.style.fontWeight = "bold";
            active.style.background = active.getAttribute("data-color");
            active.style.color = "#fff";
        }}
        redraw();
    }}

    function buildRouteButtons() {{
        var c = document.getElementById("routeButtons");
        if (!c) return;
        c.innerHTML = "";
        for (var i = 0; i < routesData.length; i++) {{
            var r = routesData[i];
            var btn = document.createElement("button");
            btn.className = "route-btn";
            btn.setAttribute("data-idx", i);
            btn.setAttribute("data-color", r.color);
            btn.innerText = "路线" + (i+1) + " · " + r.duration_min + "min · " + r.distance_km + "km";
            btn.style.cssText = "margin:0 4px 4px;padding:4px 10px;border:1px solid #ccc;" +
                                "border-radius:4px;cursor:pointer;background:#fff;color:#333;font-size:12px;";
            btn.onclick = function() {{ switchRoute(this.getAttribute("data-idx")); }};
            c.appendChild(btn);
        }}
    }}

    // 延迟初始化：等待 folium 创建完 Leaflet 地图实例
    (function() {{
        var attempts = 0;
        var maxAttempts = 50;
        function tryInit() {{
            if (findMap()) {{
                buildRouteButtons();
                switchRoute(0);   // 默认显示推荐路线(第1条, 预测耗时最短)
                switchTime(1);    // 默认 30 min
                return;
            }}
            attempts++;
            if (attempts < maxAttempts) {{
                setTimeout(tryInit, 100);
            }} else {{
                console.error("找不到 Leaflet 地图实例，请检查地图是否正常加载");
            }}
        }}
        if (document.readyState === "loading") {{
            document.addEventListener("DOMContentLoaded", function() {{ setTimeout(tryInit, 200); }});
        }} else {{
            setTimeout(tryInit, 200);
        }}
    }})();
    </script>
    """

    m.get_root().html.add_child(folium.Element(custom_html))

    model_type = result.get("model_type", "lstm")
    save_path = os.path.join(output_dir, f"route_map_{model_type}.html")
    m.save(save_path)
    print(f"\n  🗺️  路线拥堵地图已保存: {save_path}")
    print(f"     顶部按钮切换路线，滑块切换 15 → 30 → 45 → 60 分钟预测")
    print(f"     默认显示推荐路线(第1条)，其他路线可点按钮查看")
    return save_path


if __name__ == "__main__":
    args = get_args()
    
    # 交互式输入
    if args.origin is None:
        print("常用地点:", ", ".join(PLACE_COORDS.keys()))
        args.origin = input("请输入起点（地名或 lng,lat）: ").strip()
    if args.destination is None:
        args.destination = input("请输入终点（地名或 lng,lat）: ").strip()
    
    origin = resolve_place(args.origin)
    destination = resolve_place(args.destination)
    
    result = recommend_route(origin, destination, args.model, 
                             use_realtime=not args.no_realtime)
    if result:
        print_result(result)
        if args.map:
            generate_route_map(result, origin, destination)
