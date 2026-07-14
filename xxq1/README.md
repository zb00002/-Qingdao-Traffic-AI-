# Qingdao Traffic AI — 城市交通拥堵预测智能体

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> 基于高德实时数据 + LSTM 深度学习的交通拥堵预测 Agent，支持自然语言问答、路线规划、拥堵可视化。

---

## 功能特性

- **实时交通监测** — 多区域圆形+矩形互补采集
- **LSTM 拥堵预测** — 双模型(LSTM + ST-GCN)，15/30/45/60 分钟预测
- **智能路线规划** — 多路线对比 + 拥堵感知耗时估算 + 交互式地图
- **自然语言 Agent** — Dify Chatflow，5 意图分支 (交通/路线/拥堵/预测/兜底)
- **TPI 拥堵指数** — 自由流归一化，4 级分类，逐时/逐日聚合
- **信号灯优化** — Webster 最优周期配时算法
- **Web 面板** — 6 页 SPA：总览、AI 对话、实时地图、拥堵分析、预测曲线、路线规划

## 架构

```
┌─────────────────────────────────────────────────────────┐
│                    User Interface                        │
│  Frontend SPA (HTML/CSS/JS)  ←→  Backend (:8088)        │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│              API Gateway (:8120)                         │
│  FastAPI → /snapshot /congestion /prediction /route/map │
└──────┬─────────────────────────────────────┬────────────┘
       │                                     │
┌──────▼──────┐                    ┌─────────▼──────────┐
│  Data Layer  │                    │    ML Engine        │
│  AMap API   │                    │  LSTM + ST-GCN      │
│  329K rows  │                    │  PyTorch 2.0        │
│  170 roads  │                    │  569K samples       │
└─────────────┘                    └─────────────────────┘
```

---

## 快速开始

本项目**不包含**训练数据、训练好的模型和 API Key。一切从零开始，由你掌控。

### 第一步：环境准备

```bash
# 1. 克隆项目
git clone <your-repo-url>
cd qingdao-traffic-ai

# 2. 安装 Python 依赖
pip install -r requirements.txt

# 3. 复制并编辑配置文件
cp config.example.py config.py
cp .env.example .env

# 4. 编辑 .env，填入你的高德 API Key
#    申请地址: https://lbs.amap.com/
#    在 .env 中设置: AMAP_API_KEY=你的Key
```

### 第二步：获取高德 API Key

1. 访问 [高德开放平台](https://lbs.amap.com/) 注册账号
2. 创建应用 → 添加 Key → 选择「Web 服务」
3. 免费版日配额约 5000 次，数据采集约消耗 2000-3000 次/天
4. 将获取的 Key 写入 `.env` 文件：`AMAP_API_KEY=你的Key`

### 第三步：采集交通数据

```bash
# 单次采集 — 测试 API 是否正常
python main.py collect --once

# 持续采集 — 建议至少 7 天以获取足够训练数据
python main.py collect --days 7

# 查看数据采集状态
python main.py status
```

### 第四步：分析与训练

```bash
# 分析数据 — 路网采集 + OD矩阵 + 拥堵指数 + 可视化
python main.py analyze

# 训练 LSTM 预测模型 (100 epochs)
python train_lstm.py --epochs 100

# (可选) 训练 ST-GCN 模型
# python train_stgcn.py --epochs 120
```

### 第五步：启动服务

```bash
# 终端 1：交通 API 服务 (端口 8120)
python dify_adapter_8120.py

# 终端 2：前端服务 (端口 8088)
python app_frontend.py
```

浏览器打开 `http://localhost:8088` 即可使用。

### 一键全流程

```bash
python main.py all    # 采集 → 分析 → 预测 → 可视化
```

---

## 配置说明

### 环境变量 (.env)

| 变量 | 必填 | 说明 |
|------|------|------|
| `AMAP_API_KEY` | **是** | 高德地图 Web API Key |
| `API_PORT` | 否 | 交通 API 端口，默认 8120 |
| `FRONTEND_PORT` | 否 | 前端端口，默认 8088 |
| `DIFY_SECRET_KEY` | 否 | Dify 加密密钥 (Docker 模式) |
| `DB_PASSWORD` | 否 | 数据库密码 (Docker 模式) |
| `OPENAI_API_KEY` | 否 | LLM Key (Dify 工作流) |
| `OPENAI_API_BASE` | 否 | LLM API 地址，默认 DeepSeek |

### 采集目标区域

编辑 `config.py` 中的 `TARGETS` 列表，可自定义采集区域。默认包含青岛市 7 个核心区域：

| 区域 ID | 名称 | 坐标 |
|---------|------|------|
| `upc` | 中国石油大学(华东) | 120.176, 35.938 |
| `tunnel_hd` | 海底隧道黄岛入口 | 120.249, 35.971 |
| `tunnel_sn` | 隧道市南出口 | 120.310, 36.066 |
| `wusi` | 五四广场 | 120.387, 36.063 |
| `taidong` | 台东商圈 | 120.355, 36.083 |
| `laoshan` | 崂山石老人 | 120.450, 36.075 |
| `licang` | 李村商圈 | 120.430, 36.165 |

---

## API 端点 (:8120)

| 方法 | 端点 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/traffic/snapshot` | 实时交通快照 |
| GET | `/congestion/report` | 拥堵分析报告 |
| GET | `/prediction?model=lstm&road=长江路` | LSTM 预测 (15/30/45/60min) |
| POST | `/route/map` | 路线+LSTM预测+HTML地图 |
| GET | `/signal/optimize` | 信号灯配时优化 |
| GET | `/amap/weather?city=青岛` | 天气查询 |
| GET | `/amap/geo?address=石油大学` | 地理编码 |
| GET | `/amap/search?keyword=加油站` | POI 搜索 |

访问 `http://localhost:8120/docs` 查看 Swagger 交互文档。

---

## Dify AI Agent 接入 (可选)

1. 部署 Dify 平台 ([官方文档](https://docs.dify.ai/))
2. 在 Dify Studio 导入 `dify_chatflow_8120.yml`
3. 配置 Chatflow 中各 HTTP 节点 URL 指向你的 8120 服务
4. 创建 API Key → 填入前端设置页

---

## Docker 部署 (可选)

```bash
# 使用前请先创建 .env 文件并填写所有变量
cp .env.example .env
# 编辑 .env 填入 AMAP_API_KEY、DB_PASSWORD 等

# 仅启动交通 API
docker compose up -d

# 启动 + 前端
docker compose --profile frontend up -d

# 完整启动 (含 Dify 平台)
docker compose --profile full up -d
```

---

## 项目结构

```
.
├── config.py / config.example.py  # 全局配置
├── main.py                        # CLI 主入口
├── requirements.txt               # Python 依赖
├── .env.example                   # 环境变量模板
│
├── traffic_collector.py           # 高德交通数据采集
├── road_network.py                # 路网矢量扫描
├── congestion_index.py            # TPI 拥堵指数计算
├── od_matrix.py                   # 分时段 OD 矩阵
│
├── dual_prediction.py             # LSTM + ST-GCN 核心 ML
├── train_lstm.py                  # LSTM 训练脚本
├── train_stgcn.py                 # ST-GCN 训练脚本
├── predict.py                     # 推理脚本
├── eval_dual_model.py             # 模型评估
│
├── route_planner.py               # 路线规划 + 拥堵预测
├── signal_optimizer.py            # Webster 信号优化
├── visualization.py               # 静态可视化
├── generate_interactive_map.py    # 交互式地图
├── generate_timeseries.py         # 合成时序数据
├── verify_congestion.py           # 拥堵验证
│
├── dify_adapter_8120.py           # 核心 API 服务 (:8120)
├── app_frontend.py                # 前端后端 (:8088)
├── traffic_mcp_server.py          # MCP 服务器
│
├── dify_chatflow_8120.yml         # Dify Chatflow DSL
├── openapi_8120.json              # OpenAPI 规范
├── docker-compose.yml             # Docker 编排
├── Dockerfile                     # 容器构建
│
├── frontend/                      # SPA 前端 (6 页)
├── data/                          # 数据目录 (git-ignored)
├── output/                        # 输出目录 (git-ignored)
└── scripts/                       # 辅助脚本
```

---

## 模型性能参考

| 指标 | 15min | 30min | 45min | 60min |
|------|-------|-------|-------|-------|
| MAE | 0.0988 | 0.0975 | 0.0984 | 0.1002 |
| 拥堵准确率 | 86.11% | 85.81% | 85.81% | 85.88% |

- **模型**: 2 层 LSTM, hidden=64, dropout=0.2
- **训练**: 100 epochs, 约 427K 训练样本

*注：性能数据基于青岛 7 区域 14 天采集数据，实际效果取决于你的数据质量和数量。*

---

## 常见问题

**Q: 采集不到数据？**
A: 检查 `.env` 中 API Key 是否正确，网络是否正常，高德 API 是否还有配额。

**Q: 训练显存不足？**
A: 可减小 `DUAL_BATCH_SIZE` 或降低 `DUAL_EPOCHS`。CPU 训练也能跑，只是较慢。

**Q: 想用其他城市的数据？**
A: 修改 `config.py` 中 `TARGETS` 列表的坐标和半径即可。

---

## 许可

MIT License — 详见 [LICENSE](LICENSE)。

## 致谢

- [高德开放平台](https://lbs.amap.com/) — 实时交通数据
- [Dify](https://dify.ai/) — LLM 应用平台
- [PyTorch](https://pytorch.org/) — 深度学习框架
- [Folium](https://python-visualization.github.io/folium/) / [Leaflet](https://leafletjs.com/) — 交互式地图
