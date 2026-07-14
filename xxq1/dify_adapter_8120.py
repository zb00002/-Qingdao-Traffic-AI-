"""
Dify 适配层 v3 — 端口 8120

统一 Dify 入口，替代旧的 api_server.py (8100) + dify_adapter.py (8101)：
  - 基础端点 (snapshot/congestion/prediction/signal) 供 Agent 策略节点调用
  - /route/map 端点供 Chatflow IF-ELSE 命中关键词后调用，生成 LSTM 预测 + HTML 地图
  - /static 静态文件服务，暴露生成的 HTML 地图 URL

核心改进 vs 旧版：
  1. /prediction 用 LSTM 替代 legacy RandomForest
  2. /route/map 用 recommend_route (含 LSTM 预测) + generate_route_map (HTML 地图)
     旧版 suggest_route 不含 LSTM 预测，不生成地图

启动:
  python dify_adapter_8120.py
  python dify_adapter_8120.py --host 0.0.0.0 --port 8120

环境变量:
  DIFY_ADAPTER_BASE_URL  外部访问基础 URL (默认 http://localhost:8120)
                         Docker 里用 http://host.docker.internal:8120
"""

import os
import sys
import io
import contextlib
import datetime
import argparse
from typing import Optional

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from config import (
    TARGET_NAME, TARGETS, ensure_dirs, OUTPUT_DIR, CONGESTION_DIR,
    CONGESTION_DAILY_CSV, CONGESTION_HOURLY_CSV,
    MORNING_PEAK, EVENING_PEAK,
)
from traffic_collector import collect_once, load_collected_data, STATUS_MAP
from congestion_index import (
    compute_freeflow_speed, compute_congestion_index, get_congestion_summary,
)
from signal_optimizer import get_signal_optimization

# 外部访问基础 URL — Dify LLM 拼接 map_url 时用这个
BASE_URL = os.environ.get("DIFY_ADAPTER_BASE_URL", "http://localhost:8120")

# ============================================================
# FastAPI 应用
# ============================================================

app = FastAPI(
    title="交通分析 Dify 适配层 v3",
    version="3.0",
    description="统一 Dify 入口 — LSTM 预测 + 路线地图 (端口 8120)",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 静态文件服务 — 暴露 output/ 目录到 /static
# 生成的 route_map_lstm.html 等文件可通过 /static/route_map_lstm.html 访问
os.makedirs(OUTPUT_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=OUTPUT_DIR), name="static")


# ============================================================
# 请求/响应模型
# ============================================================

class RouteMapRequest(BaseModel):
    """Chatflow IF-ELSE 命中关键词后，HTTP 节点发送的请求"""
    origin: str = "中国石油大学（华东）"
    destination: str = "青岛五四广场"
    model: str = "lstm"          # lstm | stgcn
    use_realtime: bool = True    # True=调高德API拿实时速度, False=纯CSV


# ============================================================
# /health
# ============================================================

@app.get("/health")
def health():
    """健康检查 — Dify 可用于探活"""
    try:
        df = load_collected_data()
        data_available = not df.empty
        # 检查 LSTM 模型是否存在
        model_path = os.path.join(OUTPUT_DIR, "models", "lstm_model.pt")
        model_available = os.path.exists(model_path)
        return {
            "status": "healthy",
            "data_available": data_available,
            "records": len(df) if data_available else 0,
            "lstm_model": model_available,
            "base_url": BASE_URL,
            "timestamp": str(datetime.datetime.now()),
        }
    except Exception as e:
        return {"status": "degraded", "error": str(e)}


@app.get("/")
def root():
    """服务信息"""
    return {
        "service": "交通分析 Dify 适配层 v3",
        "status": "running",
        "target": TARGET_NAME,
        "base_url": BASE_URL,
        "endpoints": {
            "health": "GET  /health",
            "snapshot": "GET  /traffic/snapshot",
            "congestion": "GET  /congestion/report",
            "prediction": "GET  /prediction?model=lstm&road=长江中路",
            "signal": "GET  /signal/optimize",
            "route_map": "POST /route/map   (核心: 路线+LSTM预测+HTML地图)",
            "static": "GET  /static/{filename}  (HTML地图文件)",
        },
    }


# ============================================================
# /traffic/snapshot — 实时路况快照 (Agent 策略节点调用)
# ============================================================

@app.get("/traffic/snapshot")
def traffic_snapshot(realtime: bool = Query(False, description="True=调高德API实时采集(慢~30s), False=用历史数据最新快照(快)")):
    """
    获取交通路况快照。

    默认 realtime=False: 用历史 CSV 数据的最新时间步快照（毫秒级响应）。
    Agent 策略节点已有高德 MCP 提供实时数据，这里只需补充全区域快照即可。
    如需实时采集，传 realtime=true（会调 7 次高德 API，约 30 秒）。
    """
    if realtime:
        try:
            dfs = []
            for t in TARGETS:
                tdf = collect_once(t, save=False)
                if not tdf.empty:
                    dfs.append(tdf)
            df = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
        except Exception:
            df = load_collected_data()
            if not df.empty:
                latest = df["timestamp"].max()
                df = df[df["timestamp"] == latest]
    else:
        df = load_collected_data()
        if not df.empty:
            latest = df["timestamp"].max()
            df = df[df["timestamp"] == latest]

    if df.empty:
        return {
            "timestamp": str(datetime.datetime.now()),
            "total_roads": 0,
            "congested_roads": 0,
            "congestion_ratio": 0,
            "avg_speed": 0,
            "top_congested": [],
            "status_distribution": {},
            "error": "暂无交通数据",
        }

    status_map = {0: "未知", 1: "畅通", 2: "缓行", 3: "拥堵", 4: "严重拥堵"}
    dist = df["status_desc"].value_counts().to_dict()

    congested = df[df["status"] >= 3]
    top = congested.sort_values("speed")["road_name"].head(5).tolist()

    return {
        "timestamp": str(datetime.datetime.now()),
        "total_roads": len(df),
        "congested_roads": int((df["status"] >= 3).sum()),
        "congestion_ratio": round(float((df["status"] >= 3).sum() / max(len(df), 1)), 3),
        "avg_speed": round(float(df["speed"].mean()), 1),
        "top_congested": top,
        "status_distribution": {status_map.get(k, str(k)): v for k, v in dist.items()},
    }


# ============================================================
# /congestion/report — 拥堵分析报告 (Agent 策略节点调用)
# ============================================================

@app.get("/congestion/report")
def congestion_report():
    """拥堵分析报告 — TPI、趋势、热点"""
    try:
        df = load_collected_data()
        if df.empty:
            return {"summary": "暂无交通数据，请先采集。", "current_tpi": 0}
        freeflow_speeds = compute_freeflow_speed(df)
        hourly, daily, df_enriched = compute_congestion_index(df, freeflow_speeds)
    except Exception:
        if os.path.exists(CONGESTION_DAILY_CSV):
            daily = pd.read_csv(CONGESTION_DAILY_CSV, encoding="utf-8-sig")
        else:
            return {"summary": "暂无拥堵数据。", "current_tpi": 0}
        if os.path.exists(CONGESTION_HOURLY_CSV):
            hourly = pd.read_csv(CONGESTION_HOURLY_CSV, encoding="utf-8-sig")
        else:
            hourly = pd.DataFrame()

    current_tpi = float(daily["TPI_mean"].iloc[-1]) if len(daily) > 0 else 0

    if current_tpi < 1.3:
        level = "畅通"
    elif current_tpi < 1.6:
        level = "缓行"
    elif current_tpi < 2.0:
        level = "拥堵"
    else:
        level = "严重拥堵"

    morning_tpi = float(daily["morning_peak_TPI"].iloc[-1]) if "morning_peak_TPI" in daily.columns and len(daily) > 0 else 0
    evening_tpi = float(daily["evening_peak_TPI"].iloc[-1]) if "evening_peak_TPI" in daily.columns and len(daily) > 0 else 0

    if len(daily) >= 3:
        recent = daily["TPI_mean"].tail(3).values
        if recent[-1] > recent[0] * 1.1:
            trend_desc = "近几日 TPI 呈上升趋势，拥堵在加剧"
        elif recent[-1] < recent[0] * 0.9:
            trend_desc = "近几日 TPI 呈下降趋势，拥堵在缓解"
        else:
            trend_desc = "近几日 TPI 基本稳定，拥堵水平无显著变化"
    else:
        trend_desc = "数据量不足以判断趋势"

    hot_spots = []
    if not hourly.empty and "hour_slot" in hourly.columns:
        peak_hours = hourly[
            hourly["hour_slot"].apply(
                lambda x: MORNING_PEAK[0] <= pd.to_datetime(x).hour < MORNING_PEAK[1] or
                          EVENING_PEAK[0] <= pd.to_datetime(x).hour < EVENING_PEAK[1]
            )
        ]
        if not peak_hours.empty:
            worst = peak_hours.nlargest(3, "TPI_mean")
            for _, row in worst.iterrows():
                hot_spots.append(
                    f"{row['hour_slot']}: TPI={row['TPI_mean']:.2f}, "
                    f"拥堵比例={row.get('congestion_ratio', 0) * 100:.0f}%"
                )

    return {
        "summary": get_congestion_summary(),
        "current_tpi": round(current_tpi, 3),
        "level": level,
        "morning_peak_tpi": round(morning_tpi, 3),
        "evening_peak_tpi": round(evening_tpi, 3),
        "trend_description": trend_desc,
        "hot_spots": hot_spots,
    }


# ============================================================
# /prediction — LSTM 短期预测 (替代 legacy RandomForest)
# ============================================================

@app.get("/prediction")
def prediction(
    model: str = Query("lstm", description="模型类型: lstm | stgcn"),
    road: Optional[str] = Query(None, description="路段名称关键词，None=展示最拥堵的 top 条"),
    top: int = Query(5, description="展示前 N 条路段"),
    current_time: Optional[str] = Query(None, description="当前时间 (北京时间, 格式: YYYY-MM-DD HH:MM:SS)。None=用系统时间。Dify Agent 可将时间工具的输出传入此参数"),
):
    """
    LSTM 短期拥堵预测 — 未来 15/30/45/60 分钟 CI

    数据来源: CSV 历史数据 (不调高德 API，避免消耗配额)
    如需实时数据，Chatflow 的 Agent 策略节点会用高德 MCP 获取
    """
    try:
        from predict import load_model, predict as do_predict
        from dual_prediction import (
            load_raw_traffic, compute_segment_ci, classify_ci, HISTORY_WINDOW,
        )
    except ImportError as e:
        return {"error": f"模型模块导入失败: {e}", "current_tpi": 0, "predicted_tpi": 0}

    # 1. 加载模型
    try:
        model_obj, adj, meta = load_model(model)
    except FileNotFoundError as e:
        return {
            "error": str(e),
            "current_tpi": 0,
            "predicted_tpi": 0,
            "hint": "请先运行 python train_lstm.py --epochs 100",
        }

    # 2. 加载历史数据
    try:
        df_raw = load_raw_traffic()
        df_enriched, freeflow_speeds = compute_segment_ci(df_raw)
    except Exception as e:
        return {"error": f"数据加载失败: {e}", "current_tpi": 0, "predicted_tpi": 0}

    latest_time = df_enriched["timestamp"].max()
    latest_df = df_enriched[df_enriched["timestamp"] == latest_time]

    # 3. 自由流速度字典
    if hasattr(freeflow_speeds, "to_dict"):
        ff_dict = freeflow_speeds.to_dict()
    elif isinstance(freeflow_speeds, dict):
        ff_dict = freeflow_speeds
    else:
        ff_dict = {}

    # 4. 确定预测路段
    if road:
        targets = [r for r in ff_dict if road in r][:top]
        if not targets:
            return {"error": f"未找到包含 '{road}' 的路段", "available_roads": list(ff_dict.keys())[:20]}
    else:
        road_ci = {}
        for rn in ff_dict:
            ff = ff_dict[rn]
            sp_rows = latest_df[latest_df["road_name"] == rn]["speed"].values
            sp = sp_rows[0] if len(sp_rows) > 0 else 40
            road_ci[rn] = float(np.clip(ff / max(sp, 1), 0, 10))
        targets = sorted(road_ci, key=road_ci.get, reverse=True)[:top]

    # 5. 逐条预测
    results = []
    for rn in targets:
        ff = ff_dict.get(rn, 60)
        if ff <= 0:
            ff = 60

        # 构建历史时序: 前 11 步 CSV + 第 12 步当前速度
        hist = df_enriched[df_enriched["road_name"] == rn].tail(HISTORY_WINDOW - 1)
        timestamps = list(pd.to_datetime(hist["timestamp"]).values)
        speeds = list(hist["speed"].clip(lower=1).values)

        cur_sp_rows = latest_df[latest_df["road_name"] == rn]["speed"].values
        cur_speed = float(cur_sp_rows[0]) if len(cur_sp_rows) > 0 else 40.0

        # 用 Dify 传入的 current_time (北京时间) 或系统当前时间
        now_ts = pd.Timestamp(current_time) if current_time else pd.Timestamp.now()
        timestamps.append(now_ts)
        speeds.append(cur_speed)

        recent_df = pd.DataFrame({
            "timestamp": timestamps,
            "speed": speeds,
            "road_name": [rn] * len(timestamps),
        })

        try:
            # 捕获 predict.py 内部的 print
            with contextlib.redirect_stdout(io.StringIO()):
                result = do_predict(recent_df, road_name=rn, model_type=model, freeflow=ff)
            results.append(result)
        except Exception as e:
            results.append({"road": rn, "error": str(e)})

    # 6. 汇总
    current_cis = [r.get("current_ci", 0) for r in results if "current_ci" in r]
    pred_30_cis = [
        r["predictions"]["30min"]["ci"]
        for r in results
        if "predictions" in r and "30min" in r["predictions"]
    ]

    avg_current = round(float(np.mean(current_cis)), 2) if current_cis else 0
    avg_pred = round(float(np.mean(pred_30_cis)), 2) if pred_30_cis else 0

    if avg_current > 0:
        if avg_pred > avg_current * 1.1:
            trend = "rising"
        elif avg_pred < avg_current * 0.9:
            trend = "falling"
        else:
            trend = "stable"
    else:
        trend = "unknown"

    # 建议
    suggestions = {
        "rising": "TPI 呈上升趋势，建议错峰出行或选择替代路线",
        "falling": "TPI 呈下降趋势，交通状况正在改善",
        "stable": "TPI 保持稳定，可按常规时间出行",
        "unknown": "暂无足够数据给出建议",
    }

    return {
        "current_tpi": avg_current,
        "predicted_tpi": avg_pred,
        "trend": trend,
        "confidence": "medium",
        "model": f"LSTM ({model})",
        "suggestion": suggestions.get(trend, ""),
        "roads": results,
        "timestamp": str(datetime.datetime.now()),
    }


# ============================================================
# /signal/optimize — 信号灯优化 (Agent 策略节点调用)
# ============================================================

@app.get("/signal/optimize")
def signal_optimize():
    """信号灯配时优化方案 — Webster 算法"""
    try:
        return get_signal_optimization()
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# /route/map — 核心: 路线规划 + LSTM 预测 + HTML 地图
# ============================================================

@app.get("/route/map")
def route_map_get(
    origin: str = Query(..., description="起点地名"),
    destination: str = Query(..., description="终点地名"),
    model: str = Query("lstm", description="模型类型"),
    use_realtime: bool = Query(True, description="是否使用实时数据"),
):
    """GET 版本 — 方便 Dify HTTP 节点用 query params 调用，避免 body 变量替换问题"""
    req = RouteMapRequest(origin=origin, destination=destination, model=model, use_realtime=use_realtime)
    return route_map(req)


@app.post("/route/map")
def route_map(req: RouteMapRequest):
    """
    路线规划 + LSTM 拥堵预测 + 生成交互式 HTML 地图

    这是 8120 适配层的核心端点，Chatflow IF-ELSE 命中关键词后调用。

    流程:
      1. resolve_place() 地名转坐标
      2. recommend_route() 多路线规划 + LSTM 预测每段 CI
      3. generate_route_map() 生成 folium 交互式 HTML 地图
      4. 返回路线数据 + map_url (供 Dify LLM 生成 markdown 链接)

    返回:
      {
        "recommendation": "推荐路线1...",
        "routes": [...],
        "map_url": "http://localhost:8120/static/route_map_lstm.html",
        "map_available": true
      }
    """
    try:
        from route_planner import resolve_place, recommend_route, generate_route_map
    except ImportError as e:
        return {"error": f"route_planner 导入失败: {e}"}

    # 1. 地名转坐标
    try:
        o_lng, o_lat = resolve_place(req.origin)
        d_lng, d_lat = resolve_place(req.destination)
    except Exception as e:
        return {"error": f"地址解析失败: {e}", "origin": req.origin, "destination": req.destination}

    # 2. recommend_route (含 LSTM 预测) — 捕获内部 print
    log_buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(log_buf):
            result = recommend_route(
                (o_lng, o_lat), (d_lng, d_lat),
                model_type=req.model,
                use_realtime=req.use_realtime,
            )
    except Exception as e:
        return {"error": f"路线规划失败: {e}", "log": log_buf.getvalue()[-500:]}

    if result is None:
        return {"error": "未获取到路线，请检查网络或 API Key", "log": log_buf.getvalue()[-500:]}

    # 3. 生成 HTML 地图
    map_available = False
    map_url = None
    try:
        with contextlib.redirect_stdout(log_buf):
            generate_route_map(
                result,
                (o_lng, o_lat),
                (d_lng, d_lat),
                output_dir=OUTPUT_DIR,
            )
        # 构造 map_url
        model_type = result.get("model_type", req.model)
        html_filename = f"route_map_{model_type}.html"
        html_path = os.path.join(OUTPUT_DIR, html_filename)
        if os.path.exists(html_path):
            map_available = True
            map_url = f"{BASE_URL}/static/{html_filename}"
    except Exception as e:
        # 地图生成失败不致命，仍返回路线数据
        map_available = False
        map_url = None

    # 4. 返回结构化结果 (供 Dify LLM 总结)
    return {
        "origin": req.origin,
        "destination": req.destination,
        "model": req.model,
        "recommendation": result.get("recommendation", ""),
        "routes": [
            {
                "route_index": r.get("route_index", i + 1),
                "distance_km": r.get("distance_km", 0),
                "original_duration_min": r.get("original_duration_min", 0),
                "predicted_duration_min": r.get("predicted_duration_min", 0),
                "delay_min": r.get("delay_min", 0),
                "has_congestion": r.get("has_congestion", False),
                "max_ci": r.get("max_ci", 0),
                "congested_roads": [
                    rd.get("matched_name") or rd.get("api_name", "")
                    for rd in r.get("road_details", [])
                    if rd.get("ci_30min", 1.0) >= 1.5
                ],
            }
            for i, r in enumerate(result.get("routes", []))
        ],
        "map_url": map_url,
        "map_available": map_available,
        "timestamp": str(datetime.datetime.now()),
    }


# ============================================================
# 高德 REST API 代理端点 (供 Dify Agent 作为 API 工具调用)
# ============================================================

import httpx as _httpx

from config import AMAP_API_KEY as _AMAP_API_KEY, AMAP_BASE_URL as _AMAP_BASE

AMAP_API_KEY = _AMAP_API_KEY
AMAP_BASE = _AMAP_BASE

CITY_ADCODES = {
    "青岛": "370200", "黄岛": "370211", "济南": "370100",
    "北京": "110000", "上海": "310000", "深圳": "440300",
}


@app.get("/amap/weather")
def amap_weather(city: str = Query("青岛", description="城市名")):
    """高德天气查询 — 返回实时天气"""
    try:
        adcode = CITY_ADCODES.get(city, city)
        r = _httpx.get(f"{AMAP_BASE}/weather/weatherInfo",
                       params={"city": adcode, "key": AMAP_API_KEY, "extensions": "all"},
                       timeout=10)
        data = r.json()
        casts = data.get("forecasts", [{}])[0].get("casts", [])
        if not casts:
            return {"error": "未获取到天气数据", "raw": data}
        today = casts[0]
        return {
            "city": data["forecasts"][0].get("city", city),
            "date": today.get("date", ""),
            "dayweather": today.get("dayweather", ""),
            "nightweather": today.get("nightweather", ""),
            "daytemp": today.get("daytemp", ""),
            "nighttemp": today.get("nighttemp", ""),
            "daywind": today.get("daywind", ""),
            "daypower": today.get("daypower", ""),
            "tip": data.get("forecasts", [{}])[0].get("report", ""),
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/amap/geo")
def amap_geo(address: str = Query(..., description="地址名")):
    """高德地理编码 — 地址转坐标"""
    try:
        r = _httpx.get(f"{AMAP_BASE}/geocode/geo",
                       params={"address": address, "key": AMAP_API_KEY, "city": "青岛"},
                       timeout=10)
        data = r.json()
        geocodes = data.get("geocodes", [])
        if not geocodes:
            return {"error": f"未找到 '{address}' 的坐标", "raw": data}
        g = geocodes[0]
        return {
            "address": address,
            "formatted_address": g.get("formatted_address", ""),
            "location": g.get("location", ""),
            "province": g.get("province", ""),
            "city": g.get("city", ""),
            "district": g.get("district", ""),
            "level": g.get("level", ""),
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/amap/search")
def amap_search(
    keyword: str = Query(..., description="搜索关键词"),
    city: str = Query("青岛", description="城市名"),
    types: str = Query("", description="POI类型代码(可选)"),
):
    """高德地点搜索 — 搜索周边设施/地点"""
    try:
        params = {"keywords": keyword, "key": AMAP_API_KEY, "city": city, "offset": 10, "page": 1}
        if types:
            params["types"] = types
        r = _httpx.get(f"{AMAP_BASE}/place/text", params=params, timeout=10)
        data = r.json()
        pois = data.get("pois", [])
        if not pois:
            return {"error": f"未找到 '{keyword}' 相关地点", "raw": data}
        return {
            "keyword": keyword,
            "city": city,
            "count": len(pois),
            "results": [
                {
                    "name": p.get("name", ""),
                    "address": p.get("address", ""),
                    "location": p.get("location", ""),
                    "type": p.get("type", ""),
                    "tel": p.get("tel", ""),
                }
                for p in pois[:5]
            ],
        }
    except Exception as e:
        return {"error": str(e)}


@app.get("/amap/direction")
def amap_direction(
    origin: str = Query(..., description="起点坐标 lng,lat"),
    destination: str = Query(..., description="终点坐标 lng,lat"),
    mode: str = Query("transit", description="出行方式: driving(驾车) | transit(公交) | walking(步行)"),
    city: str = Query("青岛", description="城市(公交模式需要)"),
):
    """高德路线规划 — 驾车/公交/步行"""
    try:
        if mode == "driving":
            url = f"{AMAP_BASE}/direction/driving"
            params = {"origin": origin, "destination": destination, "key": AMAP_API_KEY}
        elif mode == "walking":
            url = f"{AMAP_BASE}/direction/walking"
            params = {"origin": origin, "destination": destination, "key": AMAP_API_KEY}
        else:
            url = f"{AMAP_BASE}/direction/transit/integrated"
            params = {"origin": origin, "destination": destination, "city": city, "cityd": city, "key": AMAP_API_KEY}

        r = _httpx.get(url, params=params, timeout=15)
        data = r.json()

        if mode == "driving":
            route = data.get("route", {})
            paths = route.get("paths", [])
            if not paths:
                return {"error": "未找到驾车路线", "raw": data}
            p = paths[0]
            return {
                "mode": "driving",
                "distance": f"{int(p.get('distance', 0))/1000:.1f}km",
                "duration": f"{int(p.get('duration', 0))/60:.0f}分钟",
                "tolls": p.get("tolls", "0"),
                "steps_count": len(p.get("steps", [])),
                "strategy": route.get("strategy", ""),
            }
        elif mode == "walking":
            route = data.get("route", {})
            paths = route.get("paths", [])
            if not paths:
                return {"error": "未找到步行路线", "raw": data}
            p = paths[0]
            return {
                "mode": "walking",
                "distance": f"{int(p.get('distance', 0))}m",
                "duration": f"{int(p.get('duration', 0))/60:.0f}分钟",
                "steps_count": len(p.get("steps", [])),
            }
        else:
            route = data.get("route", {})
            transits = route.get("transits", [])
            if not transits:
                return {"error": "未找到公交路线", "raw": data}
            results = []
            for t in transits[:3]:
                segments = t.get("segments", [])
                bus_lines = []
                for seg in segments:
                    bus = seg.get("bus", {})
                    for bl in bus.get("buslines", []):
                        bus_lines.append(f"{bl.get('name', '')}({bl.get('departure_stop', {}).get('name', '')}→{bl.get('arrival_stop', {}).get('name', '')})")
                results.append({
                    "duration": f"{int(t.get('duration', 0))/60:.0f}分钟",
                    "distance": f"{int(t.get('distance', 0))/1000:.1f}km",
                    "walking_distance": f"{int(t.get('walking_distance', 0))}m",
                    "bus_lines": bus_lines,
                })
            return {
                "mode": "transit",
                "origin": route.get("origin", origin),
                "destination": route.get("destination", destination),
                "count": len(results),
                "routes": results,
            }
    except Exception as e:
        return {"error": str(e)}


@app.get("/amap/regeo")
def amap_regeo(location: str = Query(..., description="坐标 lng,lat")):
    """高德逆地理编码 — 坐标转地址"""
    try:
        r = _httpx.get(f"{AMAP_BASE}/geocode/regeo",
                       params={"location": location, "key": AMAP_API_KEY},
                       timeout=10)
        data = r.json()
        regeo = data.get("regeocode", {})
        if not regeo:
            return {"error": "逆地理编码失败", "raw": data}
        comp = regeo.get("addressComponent", {})
        return {
            "location": location,
            "formatted_address": regeo.get("formatted_address", ""),
            "province": comp.get("province", ""),
            "city": comp.get("city", ""),
            "district": comp.get("district", ""),
            "township": comp.get("township", ""),
        }
    except Exception as e:
        return {"error": str(e)}


# ============================================================
# 启动
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dify 适配层 v3 (端口 8120)")
    parser.add_argument("--port", type=int, default=8120, help="服务端口 (默认 8120)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="绑定地址")
    args = parser.parse_args()

    ensure_dirs()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"  交通分析 Dify 适配层 v3.0")
    print(f"  目标区域: {TARGET_NAME}")
    print(f"  监听: http://0.0.0.0:{args.port}")
    print(f"  外部访问: {BASE_URL}")
    print(f"  文档: http://localhost:{args.port}/docs")
    print(f"  静态文件: {BASE_URL}/static/")
    print()
    print("  端点:")
    print(f"    GET  /health              健康检查")
    print(f"    GET  /traffic/snapshot    实时路况快照 (Agent 调)")
    print(f"    GET  /congestion/report   拥堵报告 (Agent 调)")
    print(f"    GET  /prediction          LSTM 预测 (Agent 调)")
    print(f"    GET  /signal/optimize     信号灯优化 (Agent 调)")
    print(f"    POST /route/map           路线+LSTM+HTML地图 (Chatflow IF-ELSE 调)")
    print(f"    GET  /static/{{file}}       HTML 地图文件")
    print("=" * 60)

    uvicorn.run(app, host=args.host, port=args.port)
