"""
交通小助手 — 前端后端一体服务

功能:
  1. 托管 frontend/ 目录的静态文件（SPA 前端）
  2. 代理 8120 交通 API（snapshot/congestion/prediction/route/weather/geo/search/direction）
  3. 代理 Dify chatflow SSE 流式对话（可选，需配置 API Key）
  4. 配置管理（Dify API Key 存储在内存中，重启失效）

启动:
  python app_frontend.py
  python app_frontend.py --port 8088

环境变量:
  API_PORT  交通 API 端口 (默认 8120)
  PORT      前端服务端口 (默认 8088)
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Request, Query, HTTPException, Body
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    StreamingResponse,
    HTMLResponse,
)
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

# ============================================================
# 配置
# ============================================================

BASE_DIR = Path(__file__).parent.resolve()
FRONTEND_DIR = BASE_DIR / "frontend"

# 8120 交通 API（本机直连）
TRAFFIC_API = f"http://localhost:{os.environ.get('API_PORT', '8120')}"

# Dify 入口（nginx 代理在 8090）
DIFY_API = "http://localhost:8090"

# 运行时配置（内存，重启失效）
_runtime_config = {
    "dify_api_key": "",        # app-xxxxxxxx 形式
    "dify_conversation_id": "", # 留空则新建对话
}

# ============================================================
# FastAPI
# ============================================================

app = FastAPI(title="石油大学交通小助手前端服务", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# 静态文件 — 前端 SPA
# ============================================================

if FRONTEND_DIR.exists():
    app.mount("/css", StaticFiles(directory=FRONTEND_DIR / "css"), name="css")
    app.mount("/js", StaticFiles(directory=FRONTEND_DIR / "js"), name="js")
    app.mount("/static", StaticFiles(directory=BASE_DIR / "output"), name="output-static")


@app.get("/")
async def index():
    """SPA 入口"""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>frontend/index.html not found</h1>", status_code=404)
    return FileResponse(index_path)


@app.get("/demo.html")
async def demo():
    """连续对话示例页面"""
    demo_path = FRONTEND_DIR / "demo.html"
    if not demo_path.exists():
        return HTMLResponse("<h1>demo.html not found</h1>", status_code=404)
    return FileResponse(demo_path)


# ============================================================
# 8120 交通 API 代理
# ============================================================

TRAFFIC_ENDPOINTS = {
    "snapshot": "/traffic/snapshot",
    "congestion": "/congestion/report",
    "prediction": "/prediction",
    "route": "/route/map",
    "weather": "/amap/weather",
    "geo": "/amap/geo",
    "search": "/amap/search",
    "direction": "/amap/direction",
}


async def _proxy_get(path: str, params: dict):
    """通用 GET 代理"""
    async with httpx.AsyncClient(timeout=60) as client:
        try:
            resp = await client.get(f"{TRAFFIC_API}{path}", params=params)
            return JSONResponse(resp.json(), status_code=resp.status_code)
        except httpx.ConnectError:
            raise HTTPException(502, f"无法连接 8120 服务 ({TRAFFIC_API})")
        except httpx.TimeoutException:
            raise HTTPException(504, "8120 服务响应超时")
        except Exception as e:
            raise HTTPException(500, str(e))


@app.get("/api/snapshot")
async def proxy_snapshot(realtime: Optional[str] = Query(None)):
    return await _proxy_get("/traffic/snapshot", {"realtime": realtime} if realtime else {})


@app.get("/api/congestion")
async def proxy_congestion():
    return await _proxy_get("/congestion/report", {})


@app.get("/api/prediction")
async def proxy_prediction(
    model: str = Query("lstm"),
    road: Optional[str] = Query(None),
    top: int = Query(5),
    current_time: Optional[str] = Query(None),
):
    params = {"model": model, "top": top}
    if road:
        params["road"] = road
    if current_time:
        params["current_time"] = current_time
    return await _proxy_get("/prediction", params)


@app.get("/api/route")
async def proxy_route(
    origin: str = Query(...),
    destination: str = Query(...),
    model: str = Query("lstm"),
    use_realtime: bool = Query(False),
):
    return await _proxy_get(
        "/route/map",
        {"origin": origin, "destination": destination, "model": model, "use_realtime": str(use_realtime).lower()},
    )


@app.get("/api/weather")
async def proxy_weather(city: str = Query("青岛")):
    return await _proxy_get("/amap/weather", {"city": city})


@app.get("/api/geo")
async def proxy_geo(address: str = Query(...)):
    return await _proxy_get("/amap/geo", {"address": address})


@app.get("/api/search")
async def proxy_search(
    keyword: str = Query(...),
    city: str = Query("青岛"),
    types: Optional[str] = Query(None),
):
    params = {"keyword": keyword, "city": city}
    if types:
        params["types"] = types
    return await _proxy_get("/amap/search", params)


@app.get("/api/direction")
async def proxy_direction(
    origin: str = Query(...),
    destination: str = Query(...),
    mode: str = Query("transit"),
    city: str = Query("青岛"),
):
    return await _proxy_get(
        "/amap/direction",
        {"origin": origin, "destination": destination, "mode": mode, "city": city},
    )


@app.get("/api/health")
async def health():
    """检查 8120 和 Dify 是否在线"""
    result = {"traffic_api": False, "dify": False, "dify_configured": bool(_runtime_config["dify_api_key"])}
    async with httpx.AsyncClient(timeout=5) as client:
        try:
            r = await client.get(f"{TRAFFIC_API}/health")
            result["traffic_api"] = r.status_code == 200
        except Exception:
            pass
        try:
            r = await client.get(f"{DIFY_API}/", follow_redirects=False)
            result["dify"] = r.status_code in (200, 307, 301, 302)
        except Exception:
            pass
    return result


# ============================================================
# 配置管理
# ============================================================

@app.get("/api/config")
async def get_config():
    return {
        "dify_api_key": _runtime_config["dify_api_key"][:8] + "..." if _runtime_config["dify_api_key"] else "",
        "dify_configured": bool(_runtime_config["dify_api_key"]),
        "dify_conversation_id": _runtime_config["dify_conversation_id"],
        "traffic_api": TRAFFIC_API,
        "dify_api": DIFY_API,
    }


@app.post("/api/config/dify")
async def set_dify_config(body: dict = Body(...)):
    """设置 Dify API Key 和 conversation_id"""
    if "api_key" in body:
        _runtime_config["dify_api_key"] = body["api_key"].strip()
    if "conversation_id" in body:
        _runtime_config["dify_conversation_id"] = body["conversation_id"].strip()
    return {"ok": True, "configured": bool(_runtime_config["dify_api_key"])}


# ============================================================
# Dify Chatflow SSE 代理
# ============================================================

@app.post("/api/dify/chat")
async def dify_chat(body: dict = Body(...)):
    """
    代理 Dify chatflow 的 /v1/chat-messages 接口（blocking 模式）。
    使用同步模式一次性获取完整回答，避免 SSE 流式在浏览器端的兼容问题。

    需要 Dify API Key（app-xxx 格式）。
    """
    api_key = _runtime_config["dify_api_key"]
    if not api_key:
        raise HTTPException(400, "未配置 Dify API Key，请在设置中填写")

    query = body.get("query", "")
    if not query:
        raise HTTPException(400, "query 不能为空")

    payload = {
        "inputs": {},
        "query": query,
        "response_mode": "blocking",
        "conversation_id": _runtime_config.get("dify_conversation_id", ""),
        "user": "frontend-user",
    }

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{DIFY_API}/v1/chat-messages",
                json=payload,
                headers=headers,
            )
            if resp.status_code != 200:
                return JSONResponse(
                    {"ok": False, "error": f"Dify返回 {resp.status_code}: {resp.text[:300]}"},
                    status_code=502,
                )
            data = resp.json()
            # 更新 conversation_id
            conv_id = data.get("conversation_id", "")
            if conv_id:
                _runtime_config["dify_conversation_id"] = conv_id

            return {
                "ok": True,
                "answer": data.get("answer", ""),
                "conversation_id": conv_id,
                "metadata": data.get("metadata", {}),
            }
    except httpx.ConnectError:
        raise HTTPException(502, "无法连接 Dify 服务")
    except Exception as e:
        raise HTTPException(500, f"Dify请求异常: {str(e)}")


# ============================================================
# 启动
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8088))
    host = os.environ.get("HOST", "0.0.0.0")
    print(f"""
╔══════════════════════════════════════════════╗
║   石油大学交通小助手 — 前端服务              ║
║   http://localhost:{port}                        ║
║                                              ║
║   交通 API: {TRAFFIC_API}              ║
║   Dify API:  {DIFY_API}                ║
║                                              ║
║   Ctrl+C 退出                                ║
╚══════════════════════════════════════════════╝
    """)
    uvicorn.run(app, host=host, port=port, log_level="info")
