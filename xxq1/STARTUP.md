# 启动指南 — 青岛交通分析系统

## 前置准备

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 配置 API Key
cp config.example.py config.py
cp .env.example .env
# 编辑 .env，填入: AMAP_API_KEY=你的高德Key

# 3. (可选但推荐) 安装 python-dotenv 以自动加载 .env
pip install python-dotenv
```

## 架构总览

```
┌──────────────────────────────────────────────────────────┐
│                      用户入口                             │
│  前端页面 (:8088)  │  API Swagger (:8120/docs)           │
└────────┬──────────────────────────┬──────────────────────┘
         │                          │
         ▼                          ▼
┌──────────────────┐      ┌──────────────────┐
│  app_frontend.py │─────▶│ dify_adapter     │
│  :8088           │      │ _8120.py (:8120) │
│  (静态+API代理)   │      │  (FastAPI核心)   │
└──────────────────┘      └────────┬─────────┘
                                   │
                          ┌────────┼────────┐
                          ▼        ▼        ▼
                    ┌─────────┐ ┌──────┐ ┌──────────┐
                    │高德 API  │ │LSTM  │ │ ST-GCN   │
                    │(外部)    │ │模型  │ │ 模型     │
                    └─────────┘ └──────┘ └──────────┘
```

## 方式一：本地 Python 启动 (推荐开发)

### 数据采集 (必做)

```bash
# 单次采集 — 测试 API 是否正常
python main.py collect --once

# 持续采集 — 建议至少 7 天
python main.py collect --days 7

# 查看状态
python main.py status
```

### 数据分析和训练

```bash
# 分析数据 — 路网 + 拥堵指数 + OD矩阵 + 可视化
python main.py analyze

# 训练 LSTM 模型 (100 epochs)
python train_lstm.py --epochs 100

# (可选) 训练 ST-GCN
# python train_stgcn.py --epochs 120
```

### 启动服务

```bash
# 终端 1: 交通 API 服务 (端口 8120)
python dify_adapter_8120.py

# 终端 2: 前端服务 (端口 8088)
python app_frontend.py
```

访问:
- 前端页面: http://localhost:8088
- API 文档: http://localhost:8120/docs

## 方式二：Docker Compose 启动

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

## Dify AI Agent 接入 (可选)

1. 自行部署 Dify 平台
2. 在 Dify Studio 导入 `dify_chatflow_8120.yml`
3. 配置 Chatflow 中各 HTTP 节点的 URL 指向你的 8120 服务
4. 创建 API Key → 填入前端设置页

## 端口规划

| 端口 | 服务 | 说明 |
|------|------|------|
| 8120 | Traffic API | 核心 API 服务 |
| 8088 | 前端服务 | SPA + API 代理 |
| 3000 | Dify Web (Docker) | Dify 管理后台 |
| 5001 | Dify API (Docker) | Dify 核心 API |
| 5432 | PostgreSQL (Docker) | Dify 数据库 |
| 6379 | Redis (Docker) | Dify 缓存 |

## 验证命令

```bash
# 健康检查
curl http://localhost:8120/health

# 实时路况
curl http://localhost:8120/traffic/snapshot

# 拥堵报告
curl http://localhost:8120/congestion/report

# LSTM 预测
curl "http://localhost:8120/prediction?model=lstm&road=长江中路"

# 路线规划
curl "http://localhost:8120/route/map?origin=石油大学&destination=五四广场"
```

## 常见问题

**Q: 采集不到数据？**
A: 检查 `.env` 中 API Key 是否配置正确。

**Q: 训练显存不足？**
A: 减小 `DUAL_BATCH_SIZE`，CPU 训练也能跑（较慢）。

**Q: 想换其他城市？**
A: 修改 `config.py` 中 `TARGETS` 列表的坐标和半径。
