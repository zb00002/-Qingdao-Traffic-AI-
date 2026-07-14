# Dify Chatflow × 8120 适配层 搭建指南

基于 `dify_adapter_8120.py`（端口 8120）的 Dify 集成方案。

---

## 架构总览

```
用户提问
  → Dify Chatflow (端口 8090)
    → IF-ELSE 关键词匹配
      ├─ 命中"路线/怎么走/从A到B" → HTTP POST 8120/route/map → LLM总结 → ANSWER
      └─ 未命中                     → Agent策略节点(高德MCP + 8120基础端点) → ANSWER
```

**分工边界：**
- 路线规划+拥堵预测+HTML地图 → 8120 的 `/route/map`（LSTM 模型）
- 实时路况/拥堵报告/信号灯/基础预测 → Agent 策略节点（高德 MCP + 8120 基础端点）

---

## 前置：启动 8120 适配层

```bash
cd qingdao-traffic-ai
python dify_adapter_8120.py --port 8120
```

验证：
```bash
curl http://localhost:8120/health
# 应返回 {"status":"healthy","data_available":true,"lstm_model":true,...}
```

> Dify 在 Docker 里运行时，URL 用 `host.docker.internal:8120` 替代 `localhost:8120`

---

## 搭建 Chatflow（5 个节点）

### 节点 1: START

| 字段 | 值 |
|------|-----|
| 类型 | 开始 |
| 变量名 | `query` |
| 字段类型 | 段落文本 |

---

### 节点 2: IF-ELSE（关键词分流）

| 字段 | 值 |
|------|-----|
| 类型 | 条件分支 |
| 条件 | `query` 包含以下任一关键词 |

**命中关键词列表（走 8120 路线规划）：**
```
路线规划、怎么走、怎么去、从...到、导航、推荐路线、最佳路线、出行路线
```

**IF 条件配置：**
```
{{#start.query#}} 包含 "怎么走"
OR {{#start.query#}} 包含 "怎么去"
OR {{#start.query#}} 包含 "路线"
OR {{#start.query#}} 包含 "从" AND {{#start.query#}} 包含 "到"
OR {{#start.query#}} 包含 "导航"
OR {{#start.query#}} 包含 "推荐路线"
```

- IF 为真 → 连接节点 3（HTTP 调 8120）
- ELSE → 连接节点 4（Agent 策略节点）

---

### 节点 3: HTTP 请求（调 8120 路线规划）

| 字段 | 值 |
|------|-----|
| 类型 | HTTP 请求 |
| 方法 | POST |
| URL | `http://host.docker.internal:8120/route/map` |
| 请求头 | `Content-Type: application/json` |
| 请求体 | JSON |

**请求体内容：**
```json
{
  "origin": "石油大学",
  "destination": "五四广场",
  "model": "lstm",
  "use_realtime": true
}
```

> 如果要让用户动态指定起终点，需要先用 LLM 节点从 query 中提取 origin/destination，
> 再用变量引用替换上面 JSON 里的固定值。

**进阶：用 LLM 提取起终点（可选，在 IF-ELSE 和 HTTP 之间加一个 LLM 节点）：**

| 字段 | 值 |
|------|-----|
| 类型 | LLM |
| 模型 | deepseek-chat |
| SYSTEM | `从用户问题中提取起点和终点。只返回JSON：{"origin":"起点","destination":"终点"}。如果只提到一个地点，origin默认"石油大学"。` |
| 用户输入 | `{{#start.query#}}` |

然后 HTTP 请求体改为：
```json
{
  "origin": "{{#llm提取.origin#}}",
  "destination": "{{#llm提取.destination#}}",
  "model": "lstm",
  "use_realtime": true
}
```

---

### 节点 3.5: LLM 总结（路线规划结果）

| 字段 | 值 |
|------|-----|
| 类型 | LLM |
| 模型 | deepseek-chat |
| 记忆 | 窗口, 10轮 |
| 上下文 | 关闭 |

**SYSTEM 提示词：**
```
你是青岛交通智能助手。根据API返回的路线规划数据，生成口语化回复。

要求：
1. 先说推荐路线和预计时间
2. 如果有拥堵路段，具体说哪条路堵，建议怎么绕
3. 如果 map_url 不为空，在回复末尾加上markdown链接：[点击查看交互式路线地图 →](map_url)
4. 用表情符号 🚗🟢🟡🔴⚠️✅🗺️
5. 数据为空就说"暂时无法规划路线，请稍后再试"

用户问题: {{#start.query#}}
API返回数据: {{#http请求.body#}}
```

→ 连接 ANSWER 节点

---

### 节点 4: Agent 策略节点（未命中关键词的实时问答）

| 字段 | 值 |
|------|-----|
| 类型 | Agent 策略 |
| 策略 | ReAct（或 Dify 默认策略） |

**MCP 服务配置：**
```json
{
  "server_name": {
    "url": "https://mcp.amap.com/sse?key=你的高德API_KEY",
    "headers": {},
    "timeout": 60,
    "sse_read_timeout": 300
  }
}
```

**Agent 指令（系统提示词）：**

```
你是"石油大学交通小助手"，帮用户了解中国石油大学（华东）周边的实时交通状况。

⚠️ 时间规则：你拿到的时间是 UTC，比北京时间慢 8 小时。向用户说的所有时间都必须加 8 小时。

你的能力与对应工具：
1. 查实时路况 → 先用高德MCP获取交通态势，再调用 http://host.docker.internal:8120/traffic/snapshot 获取全区域快照
2. 拥堵成因分析 → 调用 http://host.docker.internal:8120/congestion/report 获取拥堵指数、趋势、热点
3. 路线规划 → 用高德MCP规划路线
4. 短期预测 → 调用 http://host.docker.internal:8120/prediction 获取未来1小时LSTM预测
5. 信号灯优化 → 调用 http://host.docker.internal:8120/signal/optimize 获取4个路口的配时优化建议

工作区域：青岛市黄岛区，石油大学周边3公里

回答风格：
- 先说结论，再给数据
- 举出具体数字（速度、时间、延误），不空谈
- 不确定的事诚实说不知道
- 不要输出思考过程，只输出给用户的最终回复
```

> 注意：URL 里的端口从 8100 改成了 **8120**，prediction 路径从 /prediction/short 改成了 **/prediction**

→ 连接 ANSWER 节点

---

### 节点 5: ANSWER

| 字段 | 值 |
|------|-----|
| 类型 | 直接回复 |
| 内容 | `{{#llm总结.text#}}`（路线分支）或 `{{#agent策略.text#}}`（Agent分支） |

---

## 节点连接

```
START → IF-ELSE
  ├─ (命中) → [LLM提取起终点(可选)] → HTTP(8120/route/map) → LLM总结 → ANSWER
  └─ (未命中) → Agent策略(高德MCP + 8120基础端点) → ANSWER
```

---

## 8120 端点速查

| 端点 | 方法 | 说明 | 响应时间 |
|------|------|------|---------|
| `/health` | GET | 健康检查 | <1s |
| `/traffic/snapshot` | GET | 路况快照（默认历史数据） | ~2s |
| `/traffic/snapshot?realtime=true` | GET | 路况快照（实时采集） | ~30s |
| `/congestion/report` | GET | 拥堵报告 | ~3s |
| `/prediction?model=lstm&top=5` | GET | LSTM 预测 | ~10s |
| `/signal/optimize` | GET | 信号灯优化 | <1s |
| `/route/map` | POST | 路线+LSTM+HTML地图 | ~15s |
| `/static/{file}` | GET | HTML地图文件 | <1s |

---

## 测试

启动 8120 服务后，在 Dify 预览窗口测试：

**路线规划分支（命中关键词 → 8120）：**
- "从石油大学到五四广场怎么走？"
- "推荐一条去五四广场的路线"

**Agent 分支（未命中关键词 → 高德MCP + 8120）：**
- "现在青岛路况怎么样？"
- "长江中路堵不堵？"
- "未来一小时拥堵预测"
- "信号灯优化建议"

---

## 常见问题

### Q: HTTP 请求报错 "Connection refused"？
Dify Docker 访问宿主机服务：
- URL 用 `http://host.docker.internal:8120/...`
- 不要用 `localhost` 或 `127.0.0.1`

### Q: /route/map 返回很慢？
首次调用需要加载 LSTM 模型 + 高德路径规划 + 实时速度采集，约 15 秒。Dify HTTP 节点超时建议设 60 秒。

### Q: 地图链接打不开？
确认 8120 服务在运行，且用户浏览器能访问 `http://localhost:8120/static/route_map_lstm.html`。如需远程访问，设置环境变量：
```bash
set DIFY_ADAPTER_BASE_URL=http://你的IP:8120
python dify_adapter_8120.py
```

### Q: /traffic/snapshot 很慢？
默认用历史数据快照（~2秒）。如需实时数据传 `?realtime=true`（~30秒，调7次高德API）。
