"""
全局配置文件 — 区域路网数据采集与拥堵预测系统
目标区域: 中国石油大学（华东）+ 五四广场，青岛市
"""

import os
import math as _math

# ============================================================
# API 配置
# ============================================================
# 高德地图 Web API Key
# 从环境变量读取，如果未设置则使用空字符串（API 调用将失败并给出提示）
AMAP_API_KEY = os.environ.get("AMAP_API_KEY", "")

# 高德 API 基础 URL
AMAP_BASE_URL = "https://restapi.amap.com/v3"

# API Key 检查
def check_api_key():
    """检查 API Key 是否已配置，未配置时给出友好提示"""
    if not AMAP_API_KEY:
        print("=" * 60)
        print("  ⚠️  高德 API Key 未配置！")
        print()
        print("  请执行以下步骤:")
        print("  1. 访问 https://lbs.amap.com/ 注册并创建应用")
        print("  2. 获取 Web API Key")
        print("  3. 设置环境变量:")
        print("     Linux/Mac:  export AMAP_API_KEY='你的Key'")
        print("     Windows:    set AMAP_API_KEY=你的Key")
        print("  或创建 .env 文件并写入: AMAP_API_KEY=你的Key")
        print("=" * 60)
        return False
    return True

# API 限流控制
API_QPS_LIMIT = 25          # 每秒最大请求数（留余量）
API_DAILY_LIMIT = 28000     # 每日最大调用量（留余量）
API_RETRY_TIMES = 3         # 失败重试次数
API_RETRY_DELAY = 2         # 重试间隔（秒）
API_CALL_INTERVAL = 1.5     # 请求间最小间隔（秒），高德免费版 QPS≈3


# ============================================================
# 辅助函数 — 计算矩形区域
# ============================================================
def _compute_rect(lon, lat, radius):
    """根据圆心+半径计算外接矩形（高德坐标系 GCJ-02）"""
    lat_per_meter = 1.0 / 111000.0
    lon_per_meter = 1.0 / (111000.0 * _math.cos(_math.radians(lat)))
    half_w = radius * lon_per_meter
    half_h = radius * lat_per_meter
    return {
        "left":   lon - half_w,
        "right":  lon + half_w,
        "bottom": lat - half_h,
        "top":    lat + half_h,
    }


# ============================================================
# 采集目标列表
# ============================================================
TARGETS = [
    # ── 黄岛区 ──
    {
        "id": "upc",
        "name": "中国石油大学（华东）",
        "address": "山东省青岛市黄岛区长江西路66号",
        "lon": 120.176, "lat": 35.938, "radius": 5000,
        "rect": _compute_rect(120.176, 35.938, 5000),
    },
    {
        "id": "tunnel_hd",
        "name": "海底隧道黄岛入口",
        "address": "山东省青岛市黄岛区漓江东路新港山路",
        "lon": 120.249, "lat": 35.971, "radius": 3000,
        "rect": _compute_rect(120.249, 35.971, 3000),
    },
    # ── 市南区 ──
    {
        "id": "tunnel_sn",
        "name": "隧道市南出口→栈桥",
        "address": "山东省青岛市市南区四川路海底隧道出口",
        "lon": 120.310, "lat": 36.066, "radius": 2500,
        "rect": _compute_rect(120.310, 36.066, 2500),
    },
    {
        "id": "wusi",
        "name": "五四广场→奥帆中心",
        "address": "山东省青岛市市南区东海西路35号",
        "lon": 120.387, "lat": 36.063, "radius": 3000,
        "rect": _compute_rect(120.387, 36.063, 3000),
    },
    # ── 市北区 ──
    {
        "id": "taidong",
        "name": "台东商圈→啤酒博物馆",
        "address": "山东省青岛市市北区台东一路",
        "lon": 120.355, "lat": 36.083, "radius": 3000,
        "rect": _compute_rect(120.355, 36.083, 3000),
    },
    # ── 崂山区 ──
    {
        "id": "laoshan",
        "name": "石老人→青岛大学→麦岛",
        "address": "山东省青岛市崂山区香港东路",
        "lon": 120.450, "lat": 36.075, "radius": 4000,
        "rect": _compute_rect(120.450, 36.075, 4000),
    },
    # ── 李沧区 ──
    {
        "id": "licang",
        "name": "李村商圈→青岛北站",
        "address": "山东省青岛市李沧区书院路",
        "lon": 120.430, "lat": 36.165, "radius": 5000,
        "rect": _compute_rect(120.430, 36.165, 5000),
    },
]

# ============================================================
# 向后兼容 — 默认目标（石油大学）
# ============================================================
_default = TARGETS[0]
TARGET_NAME = _default["name"]
TARGET_ADDRESS = _default["address"]
TARGET_LON = _default["lon"]
TARGET_LAT = _default["lat"]
COLLECTION_RADIUS = _default["radius"]
_r = _default["rect"]
RECT_LEFT   = _r["left"]
RECT_RIGHT  = _r["right"]
RECT_BOTTOM = _r["bottom"]
RECT_TOP    = _r["top"]


# ============================================================
# 采集参数
# ============================================================
COLLECT_INTERVAL_MINUTES = 10   # 平峰期采集间隔（分钟）
PEAK_INTERVAL_MINUTES = 3       # 高峰期采集间隔（分钟，7-9点、17-19点）
COLLECT_DAYS = 7                # 至少采集天数
COLLECT_TIMEOUT = 15            # 单次 API 请求超时（秒）

# ============================================================
# 拥堵指数参数
# ============================================================
# 自由流时段（用于计算自由流速度基准）
FREEFLOW_START_HOUR = 2
FREEFLOW_END_HOUR = 4

# 早晚高峰时段
MORNING_PEAK = (7, 9)     # 早高峰 7:00-9:00
EVENING_PEAK = (17, 19)   # 晚高峰 17:00-19:00

# 拥堵等级阈值 (TPI)
CONGESTION_LEVELS = {
    "畅通":   (0.0, 1.3),
    "缓行":   (1.3, 1.6),
    "拥堵":   (1.6, 2.0),
    "严重拥堵": (2.0, float("inf")),
}

# ============================================================
# 预测模型参数（原有 RandomForest 模型）
# ============================================================
PREDICTION_HORIZON = 4      # 预测未来 N 个时间步（每步15分钟 = 1小时）
PREDICTION_LOOKBACK = 24    # 回溯窗口（小时）
TRAIN_TEST_SPLIT = 0.8      # 训练/测试比例
RANDOM_FOREST_N_ESTIMATORS = 100
RANDOM_FOREST_MAX_DEPTH = 15

# ============================================================
# 双模型深度学习预测参数 (LSTM + ST-GCN)
# ============================================================
DUAL_HISTORY_WINDOW = 12        # 历史窗口: 12个5分钟步 = 60分钟
DUAL_PREDICT_HORIZONS = [3, 6, 9, 12]  # 预测步: 3/6/9/12 = 15/30/45/60 分钟
DUAL_STEP_MINUTES = 5           # 每步5分钟
DUAL_TRAIN_RATIO = 0.75         # 训练集比例
DUAL_VAL_RATIO = 0.10           # 验证集比例
DUAL_BATCH_SIZE = 32
DUAL_EPOCHS_LSTM = 100           # LSTM 训练轮数
DUAL_EPOCHS_STGCN = 120          # ST-GCN 训练轮数（图卷积收敛较慢，适当增加）
DUAL_LEARNING_RATE = 0.001
DUAL_ADJACENCY_THRESHOLD_M = 150  # 路段端点距离阈值(m)，判断连接关系

# ============================================================
# 路径配置
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
ROAD_NETWORK_DIR = os.path.join(DATA_DIR, "road_network")
TRAFFIC_RAW_DIR = os.path.join(DATA_DIR, "traffic_raw")
OD_MATRIX_DIR = os.path.join(DATA_DIR, "od_matrix")
CONGESTION_DIR = os.path.join(DATA_DIR, "congestion")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

# 输出文件路径
ROAD_SEGMENTS_CSV = os.path.join(ROAD_NETWORK_DIR, "road_segments.csv")
ROAD_NODES_CSV = os.path.join(ROAD_NETWORK_DIR, "road_nodes.csv")
OD_MATRIX_CSV = os.path.join(OD_MATRIX_DIR, "od_matrix.csv")
CONGESTION_HOURLY_CSV = os.path.join(CONGESTION_DIR, "congestion_hourly.csv")
CONGESTION_DAILY_CSV = os.path.join(CONGESTION_DIR, "congestion_daily.csv")

# 路网文件（统一使用基础版本，不再存冗余 corridor 副本）
CORRIDOR_SEGMENTS_CSV = ROAD_SEGMENTS_CSV   # 兼容旧引用，实际指向同一文件
CORRIDOR_NODES_CSV = ROAD_NODES_CSV         # 兼容旧引用
CORRIDOR_ADJ_NPZ = os.path.join(ROAD_NETWORK_DIR, "adj_corridor.npz")


def ensure_dirs():
    """确保所有数据目录存在"""
    for d in [ROAD_NETWORK_DIR, TRAFFIC_RAW_DIR, OD_MATRIX_DIR, CONGESTION_DIR, OUTPUT_DIR]:
        os.makedirs(d, exist_ok=True)


def print_config():
    """打印当前配置摘要"""
    print("=" * 60)
    print(f"  区域路网数据采集与拥堵预测系统")
    print(f"  高德 Key: {'已配置 ✓' if AMAP_API_KEY else '未配置 ✗'}")
    print(f"  采集间隔: {COLLECT_INTERVAL_MINUTES} 分钟")
    print(f"  采集天数: {COLLECT_DAYS} 天")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR}")
    print(f"  目标区域 ({len(TARGETS)} 个):")
    for t in TARGETS:
        r = t["rect"]
        print(f"    [{t['id']}] {t['name']}")
        print(f"        坐标: ({t['lon']}, {t['lat']})  半径: {t['radius']}m")
        print(f"        矩形: ({r['left']:.4f},{r['bottom']:.4f})~({r['right']:.4f},{r['top']:.4f})")
    print("=" * 60)
