"""
路网数据采集模块
利用高德交通态势 API 提取目标区域内的路段信息，构建路网拓扑。
v2.0 — 支持矩形走廊分段扫描（青岛全市覆盖）+ 按路名补查
"""

import time
import math
import requests
import pandas as pd
import numpy as np
from config import (
    AMAP_API_KEY,
    AMAP_BASE_URL,
    TARGET_LON,
    TARGET_LAT,
    COLLECTION_RADIUS,
    API_RETRY_TIMES,
    API_RETRY_DELAY,
    API_CALL_INTERVAL,
    COLLECT_TIMEOUT,
    ROAD_SEGMENTS_CSV,
    ROAD_NODES_CSV,
    ROAD_NETWORK_DIR,
    RECT_LEFT,
    RECT_RIGHT,
    RECT_BOTTOM,
    RECT_TOP,
    ensure_dirs,
)

# ============================================================
# 道路采集矩形 — 黄岛区(6) + 市南区(5) + 市北区(3) = 14个（石油大学周边交通预测）
# ============================================================
FULL_CITY_RECTS = [
    # ── 黄岛区（6个矩形，石油大学+香江路+金沙滩+灵山卫+隧道入口）──
    {"label": "① 石油大学核心区",            "left": 120.155, "bottom": 35.932,  "right": 120.200, "top": 35.955},
    {"label": "② 江山南路→嘉陵江东路",      "left": 120.190, "bottom": 35.940,  "right": 120.240, "top": 35.970},
    {"label": "③ 漓江东路→隧道黄岛入口",    "left": 120.225, "bottom": 35.955,  "right": 120.275, "top": 35.988},
    {"label": "④ 香江路→武夷山路商圈（北向）","left": 120.155, "bottom": 35.955,  "right": 120.210, "top": 35.975},
    {"label": "⑤ 薛家岛→金沙滩（东南向）",   "left": 120.225, "bottom": 35.940,  "right": 120.270, "top": 35.962},
    {"label": "⑥ 灵山卫→长江西路西段（西向）","left": 120.090, "bottom": 35.920,  "right": 120.155, "top": 35.940},
    # ── 市南区（5个矩形，隧道出口→沿海全线）──
    {"label": "⑦ 隧道市南出口→四川路",      "left": 120.295, "bottom": 36.055,  "right": 120.325, "top": 36.075},
    {"label": "⑧ 栈桥→青岛站→中山路",       "left": 120.305, "bottom": 36.055,  "right": 120.335, "top": 36.075},
    {"label": "⑨ 八大关→太平角沿海",        "left": 120.330, "bottom": 36.040,  "right": 120.375, "top": 36.060},
    {"label": "⑩ 五四广场→奥帆中心→市政府",  "left": 120.370, "bottom": 36.048,  "right": 120.410, "top": 36.075},
    {"label": "⑪ 麦岛→青岛大学→燕儿岛路",    "left": 120.400, "bottom": 36.055,  "right": 120.445, "top": 36.080},
    # ── 市北区（3个矩形，核心商圈+南北走廊）──
    {"label": "⑫ 台东步行街→啤酒博物馆",     "left": 120.340, "bottom": 36.070,  "right": 120.380, "top": 36.095},
    {"label": "⑬ 辽阳西路→福辽立交桥→埠东",  "left": 120.365, "bottom": 36.080,  "right": 120.420, "top": 36.105},
    {"label": "⑭ 哈尔滨路→台柳路→重庆路",    "left": 120.350, "bottom": 36.090,  "right": 120.400, "top": 36.125},
]

# 矩形覆盖可能不全的道路（高架路/特定路名），按名补查（仅黄岛/市南/市北）
MISSING_ROADS = [
    # 黄岛区次要路（矩形间隙）
    "漓江西路", "新港山路", "长白山路", "衡山路", "黄浦江路",
    # 市北区连接路（矩形间隙）
    "重庆路", "台柳路", "宁乡路", "淮安路",
]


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
                info = data.get('info', 'unknown')
                # UNKNOWN_ERROR 通常是无数据/区域无效，重试无意义
                if info == 'UNKNOWN_ERROR':
                    print(f"  API 返回 UNKNOWN_ERROR（区域无数据），跳过")
                    return None
                print(f"  API 返回错误: {info}, 重试 {attempt+1}/{API_RETRY_TIMES}")
        except Exception as e:
            print(f"  请求异常: {e}, 重试 {attempt+1}/{API_RETRY_TIMES}")
        time.sleep(API_RETRY_DELAY)
    return None


def geocode(address):
    """地理编码：地址 -> 坐标"""
    url = f"{AMAP_BASE_URL}/geocode/geo"
    data = api_request(url, {"address": address})
    if data and data.get("geocodes"):
        loc = data["geocodes"][0]["location"]
        lon, lat = loc.split(",")
        return float(lon), float(lat)
    return None


def get_traffic_circle(lon, lat, radius):
    """获取圆形区域交通态势"""
    url = f"{AMAP_BASE_URL}/traffic/status/circle"
    params = {
        "location": f"{lon},{lat}",
        "radius": radius,
        "extensions": "all",
        "roadlevel": 1  # 包含次要道路
    }
    return api_request(url, params)


def get_traffic_rectangle(rect_str):
    """获取矩形区域交通态势"""
    url = f"{AMAP_BASE_URL}/traffic/status/rectangle"
    params = {"rectangle": rect_str, "extensions": "all", "roadlevel": 1}
    return api_request(url, params)


def get_poi_around(lon, lat, keywords, radius=None):
    """获取周边 POI（路口、车站等）"""
    if radius is None:
        radius = COLLECTION_RADIUS
    url = f"{AMAP_BASE_URL}/place/around"
    all_pois = []
    page = 1
    while True:
        params = {
            "location": f"{lon},{lat}",
            "keywords": keywords,
            "radius": radius,
            "offset": 20,
            "page": page,
            "extensions": "all"
        }
        data = api_request(url, params)
        if not data:
            break
        all_pois.extend(data.get("pois", []))
        if int(data.get("count", 0)) <= page * 20:
            break
        page += 1
    return all_pois


def haversine(lon1, lat1, lon2, lat2):
    """计算两点间球面距离 (m)"""
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def polyline_length(polyline_str):
    """计算 polyline 编码字符串的实际长度 (m)"""
    if not polyline_str or pd.isna(polyline_str):
        return 0
    points = polyline_str.split(";")
    if len(points) < 2:
        return 0
    total = 0
    for i in range(len(points) - 1):
        try:
            lng1, lat1 = map(float, points[i].split(","))
            lng2, lat2 = map(float, points[i + 1].split(","))
            total += haversine(lng1, lat1, lng2, lat2)
        except (ValueError, IndexError):
            continue
    return total


def parse_polyline_ends(polyline_str):
    """解析 polyline 的首尾坐标"""
    if not polyline_str or pd.isna(polyline_str):
        return None, None, None, None
    points = polyline_str.split(";")
    if len(points) < 2:
        return None, None, None, None
    try:
        start_lon, start_lat = map(float, points[0].split(","))
        end_lon, end_lat = map(float, points[-1].split(","))
        return start_lon, start_lat, end_lon, end_lat
    except (ValueError, IndexError):
        return None, None, None, None


def _round_coord(val, ndigits=4):
    """坐标四舍五入到 ndigits 位，用于节点去重"""
    return round(val, ndigits)


def collect_road_vectors(rects=None):
    """
    对给定矩形列表逐个调用 traffic/status/rectangle，提取路段矢量数据，去重合并。

    参数:
        rects: 矩形列表 [{left, bottom, right, top, label}, ...]，默认使用 FULL_CITY_RECTS
    返回:
        (segments_df, nodes_df)
    """
    if rects is None:
        rects = FULL_CITY_RECTS

    ensure_dirs()
    all_segments = {}       # key: (road_name, lcodes) → 去重
    raw_nodes = {}          # key: (lon, lat) → node_id
    url = f"{AMAP_BASE_URL}/traffic/status/rectangle"

    for i, rect in enumerate(rects):
        rect_str = f"{rect['left']},{rect['bottom']};{rect['right']},{rect['top']}"
        print(f"  [{i+1}/{len(rects)}] {rect['label']}")

        params = {"rectangle": rect_str, "extensions": "all"}
        data = api_request(url, params)

        if not data or "trafficinfo" not in data:
            print(f"    未获取到数据，跳过")
            time.sleep(1.5)  # 即使失败也等，避免连续触发限流
            continue

        time.sleep(1.5)  # 矩形之间间隔 1.5s，避免高德 QPS 限流

        roads = data["trafficinfo"].get("roads", [])
        print(f"    获取到 {len(roads)} 条路段")

        for road in roads:
            name = road.get("name", "未知道路")
            lcodes = road.get("lcodes", "")
            seg_key = (name, lcodes)
            if seg_key in all_segments:
                continue

            polyline = road.get("polyline", "")
            slon, slat, elon, elat = parse_polyline_ends(polyline)
            length = polyline_length(polyline)

            seg = {
                "road_name": name,
                "status": int(road.get("status", 0)),
                "speed": float(road.get("speed", 0)),
                "direction": road.get("direction", ""),
                "angle": road.get("angle", ""),
                "lcodes": lcodes,
                "polyline": polyline,
                "start_lon": slon, "start_lat": slat,
                "end_lon": elon, "end_lat": elat,
                "length_m": round(length, 1),
                "source_rect": rect["label"],
            }
            all_segments[seg_key] = seg

            if slon is not None:
                k = (_round_coord(slon), _round_coord(slat))
                raw_nodes[k] = raw_nodes.get(k, {"lon": slon, "lat": slat})
            if elon is not None:
                k = (_round_coord(elon), _round_coord(elat))
                raw_nodes[k] = raw_nodes.get(k, {"lon": elon, "lat": elat})

        time.sleep(API_CALL_INTERVAL)

    segments = list(all_segments.values())
    if not segments:
        print("\n[!] 未采集到任何路段数据")
        return pd.DataFrame(), pd.DataFrame()

    seg_df = pd.DataFrame(segments)
    seg_df.insert(0, "road_id", [f"RS{i+1:04d}" for i in range(len(seg_df))])
    seg_df["speed"] = seg_df["speed"].replace(0, np.nan)

    nodes = list(raw_nodes.values())
    node_df = pd.DataFrame(nodes)
    node_df.insert(0, "node_id", [f"ND{i+1:04d}" for i in range(len(node_df))])

    print(f"\n  采集完成！路段数: {len(seg_df)} | 节点数: {len(node_df)} | 道路名称: {seg_df['road_name'].nunique()}")
    return seg_df, node_df


def get_road_by_name(road_name, city="青岛"):
    """调用 traffic/status/road 按路名查询单条道路的实时交通+矢量数据"""
    url = f"{AMAP_BASE_URL}/traffic/status/road"
    params = {"name": road_name, "city": city, "extensions": "all"}
    data = api_request(url, params)
    if not data or "trafficinfo" not in data:
        return []
    return data["trafficinfo"].get("roads", [])


def collect_missing_roads(road_names=None):
    """补查矩形覆盖不到的道路矢量。返回 DataFrame"""
    if road_names is None:
        road_names = MISSING_ROADS

    records = []
    for i, name in enumerate(road_names):
        print(f"  [{i+1}/{len(road_names)}] 按名查询: {name}")
        roads = get_road_by_name(name)
        print(f"    匹配 {len(roads)} 条路段")
        for road in roads:
            polyline = road.get("polyline", "")
            slon, slat, elon, elat = parse_polyline_ends(polyline)
            length = polyline_length(polyline)
            records.append({
                "road_name": road.get("name", name),
                "status": int(road.get("status", 0)),
                "speed": float(road.get("speed", 0)),
                "direction": road.get("direction", ""),
                "angle": road.get("angle", ""),
                "lcodes": road.get("lcodes", ""),
                "polyline": polyline,
                "start_lon": slon, "start_lat": slat,
                "end_lon": elon, "end_lat": elat,
                "length_m": round(length, 1),
                "source_rect": f"按名查询: {name}",
            })
        time.sleep(API_CALL_INTERVAL)

    df = pd.DataFrame(records)
    if not df.empty:
        df.insert(0, "road_id", [f"RQ{i+1:04d}" for i in range(len(df))])
        df["speed"] = df["speed"].replace(0, np.nan)
    return df


def print_summary(seg_df, node_df):
    """打印路网采集摘要"""
    if seg_df.empty:
        print("  无数据可显示")
        return
    total_km = seg_df["length_m"].sum() / 1000 if "length_m" in seg_df else 0
    print(f"\n{'='*60}")
    print(f"  静态路网矢量 — 青岛全市")
    print(f"{'='*60}")
    print(f"  路段总数: {len(seg_df)}")
    print(f"  道路名称: {seg_df['road_name'].nunique()}")
    print(f"  总里程:   {total_km:.1f} km")
    print(f"  节点总数: {len(node_df)}")
    print(f"\n  Top 10 道路（路段数）:")
    for name, cnt in seg_df["road_name"].value_counts().head(10).items():
        print(f"    {cnt:3d}  条  {name}")
    if "source_rect" in seg_df.columns:
        print(f"\n  各矩形区域路段数:")
        for label, cnt in seg_df["source_rect"].value_counts().items():
            print(f"    {cnt:3d}  条  {label}")


def collect_road_network():
    """
    采集目标区域路网数据（主入口，供 main.py 调用）。
    优先使用走廊矩形分段扫描（覆盖全青岛），辅以按路名补查。
    返回: (segments_df, nodes_df)
    """
    print("\n" + "=" * 60)
    print("  采集路网数据 — 黄岛(6)+市南(5)+市北(3)（石油大学周边交通预测）")
    print(f"  分段矩形数: {len(FULL_CITY_RECTS)}")
    print("=" * 60)

    ensure_dirs()

    # 1. 矩形区域扫描
    seg_df, node_df = collect_road_vectors(FULL_CITY_RECTS)

    if seg_df.empty:
        print("\n[!] 矩形扫描未获取到数据，回退到单区域采集...")
        # 回退：使用旧的单目标采集方式
        return _collect_single_target()

    # 2. 保存路段和节点 CSV
    seg_df.to_csv(ROAD_SEGMENTS_CSV, index=False, encoding="utf-8-sig")
    node_df.to_csv(ROAD_NODES_CSV, index=False, encoding="utf-8-sig")

    # 3. 摘要
    print_summary(seg_df, node_df)

    # 4. 按名补查缺失道路
    not_covered = [r for r in MISSING_ROADS if r not in seg_df["road_name"].values]
    if not_covered:
        print(f"\n  矩形未覆盖 {len(not_covered)} 条路，按名补查: {', '.join(not_covered)}")
        missing_df = collect_missing_roads(not_covered)
        if not missing_df.empty:
            # 合并并去重
            seg_df = pd.concat([seg_df, missing_df], ignore_index=True)
            seg_df = seg_df.drop_duplicates(subset=["road_name", "lcodes"], keep="last")
            # 重建 road_id
            seg_df["road_id"] = [f"RS{i+1:04d}" for i in range(len(seg_df))]
            print(f"  补采后路段总数: {len(seg_df)}")

    return seg_df, node_df


def _collect_single_target():
    """旧版单目标采集（回退方案）"""
    all_roads = []
    print("\n[回退] 圆形区域交通态势采集...")
    time.sleep(API_CALL_INTERVAL)
    data = get_traffic_circle(TARGET_LON, TARGET_LAT, COLLECTION_RADIUS)
    if data and "trafficinfo" in data:
        roads = data["trafficinfo"].get("roads", [])
        for r in roads:
            r["_source"] = "circle"
        all_roads.extend(roads)

    print("[回退] 矩形区域交通态势采集...")
    rect_str = f"{RECT_LEFT},{RECT_BOTTOM};{RECT_RIGHT},{RECT_TOP}"
    time.sleep(API_CALL_INTERVAL)
    data = get_traffic_rectangle(rect_str)
    if data and "trafficinfo" in data:
        roads = data["trafficinfo"].get("roads", [])
        existing_names = {r.get("name") for r in all_roads}
        for r in roads:
            if r.get("name") not in existing_names:
                r["_source"] = "rectangle"
                all_roads.append(r)

    segments = []
    nodes_set = {}
    for i, road in enumerate(all_roads):
        polyline = road.get("polyline", "")
        slon, slat, elon, elat = parse_polyline_ends(polyline)
        length = polyline_length(polyline)
        for coord in [(slon, slat), (elon, elat)]:
            if coord[0] is not None:
                ck = (round(coord[0], 6), round(coord[1], 6))
                if ck not in nodes_set:
                    nodes_set[ck] = f"ND{len(nodes_set)+1:04d}"
        segments.append({
            "road_id": f"RS{i+1:04d}", "road_name": road.get("name", f"未知道路{i}"),
            "status": road.get("status", "0"), "speed": road.get("speed", ""),
            "direction": road.get("direction", ""), "angle": road.get("angle", ""),
            "lcodes": road.get("lcodes", ""), "polyline": polyline,
            "start_lon": slon, "start_lat": slat, "end_lon": elon, "end_lat": elat,
            "length_m": round(length, 1), "source": road.get("_source", "unknown"),
        })

    df_segments = pd.DataFrame(segments)
    df_segments["status"] = pd.to_numeric(df_segments["status"], errors="coerce").fillna(0).astype(int)
    df_segments["speed"] = pd.to_numeric(df_segments["speed"], errors="coerce").fillna(0).astype(float)
    nodes = [{"node_id": nid, "lon": c[0], "lat": c[1]} for c, nid in nodes_set.items()]
    df_nodes = pd.DataFrame(nodes)

    df_segments.to_csv(ROAD_SEGMENTS_CSV, index=False, encoding="utf-8-sig")
    df_nodes.to_csv(ROAD_NODES_CSV, index=False, encoding="utf-8-sig")
    print(f"  路段: {ROAD_SEGMENTS_CSV} ({len(df_segments)} 条)")
    print(f"  节点: {ROAD_NODES_CSV} ({len(df_nodes)} 个)")
    return df_segments, df_nodes


if __name__ == "__main__":
    from config import print_config
    print_config()
    seg_df, node_df = collect_road_network()
    print(f"\n路网采集完成！路段数: {len(seg_df)}, 节点数: {len(node_df)}")
