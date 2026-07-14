"""
交通分析 MCP 服务器 — 端口 8001

把 8120 的交通分析端点包装成 MCP 工具，供 Dify Agent (ReAct+MCP) 调用。

启动 (managed venv):
  C:/Users/lengoin/.workbuddy/binaries/python/envs/default/Scripts/python.exe traffic_mcp_server.py

或设置环境变量:
  set TRAFFIC_API_BASE=http://127.0.0.1:8120
  C:/Users/lengoin/.workbuddy/binaries/python/envs/default/Scripts/python.exe traffic_mcp_server.py

前置条件: 8120 服务必须先启动 (conda cv 环境):
  D:/Anaconda/envs/cv/python.exe dify_adapter_8120.py

工具列表:
  1. get_traffic_snapshot    — 实时路况快照
  2. get_congestion_report   — 拥堵分析报告
  3. get_lstm_prediction     — LSTM 短期拥堵预测 (核心)
  4. get_signal_optimization — 信号灯优化
  5. get_route_map           — 路线规划+LSTM预测+HTML地图
"""

import os
import sys
import json
import httpx

# 确保能 import 项目模块 (备用, MCP 服务器本身不直接 import 项目代码)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mcp.server.fastmcp import FastMCP

# 8120 API 地址
API_BASE = os.environ.get("TRAFFIC_API_BASE", "http://127.0.0.1:8120")

# ============================================================
# 创建 MCP 服务器
# ============================================================

mcp = FastMCP(
    name="traffic-analysis",
    instructions=(
        "青岛石油大学周边交通分析工具集。"
        "提供实时路况快照、拥堵分析报告、LSTM短期预测、信号灯优化和路线规划功能。"
        "数据基于CSV历史数据，不消耗高德API配额。"
    ),
    host="0.0.0.0",
    port=8001,
)


# ============================================================
# 工具 1: 实时路况快照
# ============================================================

@mcp.tool()
def get_traffic_snapshot() -> str:
    """获取石油大学周边实时路况快照。

    返回全区域交通状态：总路段数、拥堵路段数、拥堵比例、平均速度、
    最拥堵的5条路段、状态分布（畅通/缓行/拥堵/严重拥堵）。

    数据来源：CSV历史数据的最新时间步快照（毫秒级响应）。
    """
    try:
        resp = httpx.get(f"{API_BASE}/traffic/snapshot", timeout=30)
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.ConnectError:
        return json.dumps({"error": "无法连接 8120 服务，请确认 dify_adapter_8120.py 已启动"},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 工具 2: 拥堵分析报告
# ============================================================

@mcp.tool()
def get_congestion_report() -> str:
    """获取拥堵分析报告。

    返回当前 TPI (拥堵指数)、拥堵等级 (畅通/缓行/拥堵/严重拥堵)、
    早晚高峰 TPI、近几日趋势分析、热点时段列表。
    """
    try:
        resp = httpx.get(f"{API_BASE}/congestion/report", timeout=30)
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.ConnectError:
        return json.dumps({"error": "无法连接 8120 服务，请确认 dify_adapter_8120.py 已启动"},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 工具 3: LSTM 短期拥堵预测 (核心工具)
# ============================================================

@mcp.tool()
def get_lstm_prediction(
    current_time: str = "",
    road: str = "",
    model: str = "lstm",
    top: int = 5,
) -> str:
    """LSTM 短期拥堵预测 — 预测未来 15/30/45/60 分钟各路段拥堵指数 (CI)。

    使用 CSV 历史数据 + LSTM 深度学习模型做预测，不调高德实时 API。
    当用户问到"预测"、"未来"、"接下来会怎样"等预测类问题时调用此工具。

    参数:
      current_time: 当前时间，从时间工具获取后传入。
                    格式: YYYY-MM-DD HH:MM:SS (北京时间)。
                    如果为空则使用系统当前时间。
                    建议先调用时间工具获取当前时间，再传入此参数。
      road: 路段名称关键词 (如"长江中路")。
            为空则展示当前最拥堵的前 N 条路段。
      model: 模型类型，lstm 或 stgcn，默认 lstm。
      top: 展示前 N 条路段，默认 5。

    返回:
      当前 CI、未来各时段预测 CI、拥堵等级、趋势 (rising/falling/stable)、出行建议。
    """
    params = {"model": model, "top": top}
    if road:
        params["road"] = road
    if current_time:
        params["current_time"] = current_time

    try:
        resp = httpx.get(f"{API_BASE}/prediction", params=params, timeout=60)
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.ConnectError:
        return json.dumps({"error": "无法连接 8120 服务，请确认 dify_adapter_8120.py 已启动"},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 工具 4: 信号灯优化
# ============================================================

@mcp.tool()
def get_signal_optimization() -> str:
    """获取信号灯配时优化方案。

    基于 Webster 算法为 4 个主要路口生成信号灯配时优化建议。
    包含各路口当前周期、建议周期、各相位绿灯时间等。
    """
    try:
        resp = httpx.get(f"{API_BASE}/signal/optimize", timeout=30)
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.ConnectError:
        return json.dumps({"error": "无法连接 8120 服务，请确认 dify_adapter_8120.py 已启动"},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 工具 5: 路线规划 + LSTM 预测 + HTML 地图
# ============================================================

@mcp.tool()
def get_route_map(
    origin: str = "中国石油大学（华东）",
    destination: str = "青岛五四广场",
    model: str = "lstm",
) -> str:
    """路线规划 + LSTM 拥堵预测 + 生成交互式 HTML 地图。

    规划多条路线，对每条路线的各路段做 LSTM 预测，
    生成包含路线、拥堵热力图的 folium 交互式 HTML 地图。

    参数:
      origin: 出发地名称 (如"中国石油大学（华东）")
      destination: 目的地名称 (如"青岛五四广场")
      model: 预测模型 (lstm 或 stgcn)，默认 lstm

    返回:
      推荐路线、各路线距离/时长/延误/拥堵路段、地图 URL。
    """
    payload = {
        "origin": origin,
        "destination": destination,
        "model": model,
        "use_realtime": False,
    }
    try:
        resp = httpx.post(f"{API_BASE}/route/map", json=payload, timeout=120)
        return json.dumps(resp.json(), ensure_ascii=False, indent=2)
    except httpx.ConnectError:
        return json.dumps({"error": "无法连接 8120 服务，请确认 dify_adapter_8120.py 已启动"},
                          ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)}, ensure_ascii=False)


# ============================================================
# 启动
# ============================================================

if __name__ == "__main__":
    print("=" * 60)
    print("  交通分析 MCP 服务器")
    print(f"  监听: http://0.0.0.0:8001")
    print(f"  SSE 端点: http://127.0.0.1:8001/sse")
    print(f"  后端 API: {API_BASE}")
    print()
    print("  工具列表:")
    print("    1. get_traffic_snapshot    实时路况快照")
    print("    2. get_congestion_report   拥堵分析报告")
    print("    3. get_lstm_prediction     LSTM 短期预测 (核心)")
    print("    4. get_signal_optimization 信号灯优化")
    print("    5. get_route_map           路线+预测+HTML地图")
    print()
    print("  前置条件: 8120 服务必须先启动")
    print("    D:/Anaconda/envs/cv/python.exe dify_adapter_8120.py")
    print("=" * 60)

    mcp.run(transport="sse")
