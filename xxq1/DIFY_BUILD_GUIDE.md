# Dify 1.15 工作流手动搭建指南

如果 DSL 文件导入有问题，按此指南在 Dify 中手动搭建，**10分钟内完成**。

---

## 前置步骤：导入 API 工具

1. Dify 管理台 → **工具** → **导入** → 选择 `openapi_dify.json`
2. 导入成功后会看到 7 个可用 API 工具
3. 确认 API 服务在运行: `python api_server.py` (端口 8100)

> 如果 Dify 是 Docker 部署的，API URL 中的 `localhost` 需要改成 `host.docker.internal`

---

## 搭建工作流（Chatflow 类型，4 个节点）

### 架构总览

```
START → LLM(路由) → HTTP(调API) → LLM(总结) → ANSWER
```

---

### 节点 1: START（开始节点）

| 字段 | 值 |
|------|-----|
| 类型 | 开始 |
| 变量名 | `query` |
| 字段类型 | 段落文本 |

---

### 节点 2: LLM 路由（智能分发）

| 字段 | 值 |
|------|-----|
| 类型 | LLM |
| 模型 | deepseek-chat (或你的其他模型) |
| 上下文 | 关闭 |
| 记忆 | 关闭 |

**SYSTEM 提示词:**

```
你是交通API路由器。只返回纯JSON，不要任何解释文字。

规则：
- 用户问整体路况/交通状况/堵不堵 → {"intent":"路况快照","params":""}
- 用户提到具体道路名查状态 → {"intent":"路段查询","params":"路名"}
- 用户问拥堵报告/指数/TPI/早晚高峰 → {"intent":"拥堵报告","params":""}
- 用户问预测/未来趋势 → {"intent":"预测","params":""}
- 用户问路线/从A到B/怎么走 → {"intent":"路线推荐","params":"起点→终点"}
- 用户问信号灯/红绿灯优化 → {"intent":"信号优化","params":""}

用户输入: {{#start.query#}}
```

---

### 节点 3: HTTP 请求（调用 API）

| 字段 | 值 |
|------|-----|
| 类型 | HTTP 请求 |
| 方法 | POST |
| URL | `http://host.docker.internal:8101/dify/workflow` |
| 请求体 | JSON |
| 内容 | `{"query": "{{#start.query#}}"}` |

> 这个端点在后端做了智能路由，自动识别意图并调用对应子功能。
> 不需在 Dify 工作流里做复杂分支，后端 `dify_adapter.py` 处理一切。

---

### 节点 4: LLM 总结（自然语言回复）

| 字段 | 值 |
|------|-----|
| 类型 | LLM |
| 模型 | deepseek-chat |
| 记忆 | 窗口, 10轮 |
| 上下文 | 关闭 |

**SYSTEM 提示词:**

```
你是青岛交通智能助手。根据HTTP节点返回的JSON数据，生成口语化、有用的回复。

要求：
1. 口语化，像朋友告诉你路况
2. 用表情符号 🚗🟢🟡🔴⚠️✅📊🔮🚦🗺️
3. 有拥堵要具体说哪条路堵，建议怎么绕
4. 数据为空就说"暂时没数据，建议稍后再试"
5. 路线推荐要说清楚每条路线的距离、时间、拥堵情况

用户问题: {{#start.query#}}

API返回数据: {{#http请求.body#}}
```
  
---

### 节点 5: ANSWER（回复）

| 字段 | 值 |
|------|-----|
| 类型 | 直接回复 |
| 内容 | `{{#llm总结.text#}}` |

---

## 连接节点

按顺序连接各节点:
1. START 的 `source` → LLM路由 的 `target`
2. LLM路由 的 `source` → HTTP请求 的 `target`
3. HTTP请求 的 `source` → LLM总结 的 `target`
4. LLM总结 的 `source` → ANSWER 的 `target`

---

## 发布 & 测试

1. 点击右上角 **发布**
2. 在预览窗口测试:
   - "现在青岛路况怎么样？"
   - "长江中路堵不堵？"
   - "从石油大学到五四广场怎么走最快？"
   - "今天的拥堵报告"

---

## 工作原理

```
用户: "从石油大学到五四广场怎么走？"
  │
  ▼
LLM路由: {"intent":"路线推荐","params":"石油大学→五四广场"}
  │
  ▼
POST /dify/workflow {query: "从石油大学到五四广场怎么走？"}
  │
  ▼
dify_adapter.py:
  1. 关键词识别 → intent = "route"
  2. 提取起终点 → origin="石油大学", dest="五四广场"
  3. 调高德路径规划 + 拥堵评分 → 返回最优路线
  │
  ▼
LLM总结: "推荐走海底隧道+四川路，预计25分钟。漓江东路略有缓行..."
  │
  ▼
ANSWER → 用户看到结果
```

---

## 如果需要复杂分支（备选方案）

如果需要在 Dify 中做更细粒度的分支控制：

1. 把 LLM路由 节点的输出改为 **结构化输出 (Structured Output)**
2. 后面接 **IF-ELSE 条件分支**
3. 每个分支调用不同的 HTTP 端点:
   - `GET /traffic/snapshot`
   - `GET /traffic/roads?name=...`
   - `GET /congestion/report`
   - `GET /prediction/short`
   - `GET /suggest/route?origin=...&destination=...`
   - `GET /signal/optimize`

但推荐用简单版——后端 `dify_adapter.py` 已经帮你做好了路由。

---

## 常见问题

### Q: HTTP 请求报错 "Connection refused"？

在 Dify Docker 中访问宿主机服务：
- URL 用 `http://host.docker.internal:8101/dify/workflow`
- 不要用 `localhost` 或 `127.0.0.1`

如果还不行，检查 API 服务是否启动：
```bash
curl http://localhost:8101/health
```

### Q: LLM 返回的不是 JSON 怎么办？

在 LLM路由 节点中：
- `temperature` 设为 0
- 提示词开头强调"只返回纯JSON，不要任何解释"
- 或使用 Dify 的 **Structured Output** 功能（1.15 支持）

### Q: 路线推荐返回空？

确保运行过数据采集：
```bash
python main.py collect --once
python scripts/generate_synthetic_data.py  # 如无真实API Key
```
