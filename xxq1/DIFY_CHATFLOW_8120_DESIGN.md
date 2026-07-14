# Dify Chatflow 配置方案 — 石油大学交通小助手 (8120)

> 基于已确认的决策生成。替代旧版 Agent 指令（8100 端口）。

## 决策汇总

| 决策项 | 选择 |
|---|---|
| 应用类型 | Chatflow |
| 意图分支 | 路线规划 / 实时路况 / 拥堵分析 / 短期预测 / 兜底 |
| 意图分流 | LLM 分类节点 → IF-ELSE 按标签分流 |
| 高德 MCP | 仅实时路况分支用（自建 127.0.0.1:8000，有交通态势工具） |
| 路线分支 | 缺起终点时 LLM 反问用户，不调 /route/map |
| 预测分支 | 有路段名就传 road，没有用默认 top 5 |
| 时间处理 | 不传 current_time，用 8120 系统时间 |
| 兜底分支 | LLM 自由回答 + 引导 |

## 与旧版的关键变化

| 项目 | 旧版 (8100 Agent) | 新版 (8120 Chatflow) |
|---|---|---|
| 端口 | 8100 | **8120** |
| 应用类型 | Agent（LLM 自选工具） | Chatflow（IF-ELSE 分流） |
| 路线规划 | 高德 MCP 直接规划 | **POST /route/map**（含 LSTM + HTML 地图） |
| 短期预测 | `/prediction/short`（不存在了） | **GET /prediction?model=lstm** |
| 地图链接 | 无 | **有**（/route/map 返回 map_url） |
| 信号灯优化 | /signal/optimize | **移除**（不再作为独立分支） |

## Docker 网络注意

Dify 在 Docker 里运行，访问宿主机服务用 `host.docker.internal`：

- 8120 端点：`http://host.docker.internal:8120/...`
- 高德 MCP：如果也在宿主机跑（127.0.0.1:8000），Dify MCP 连接器配置里也要改成 `host.docker.internal:8000`

---

## 节点清单（共 15 个节点）

### 节点 1: 开始 (Start)

- **类型**: Start
- **变量**: `sys.query`（用户输入）

---

### 节点 2: LLM 意图分类

- **类型**: LLM
- **模型**: 任意（推荐用便宜的，如 gpt-4o-mini）
- **系统提示词**:

```
你是意图分类器。根据用户输入判断意图，只输出一个英文单词，不要输出任何其他内容。

分类规则：
- route: 用户想规划路线、问怎么走、从A到B、问路线推荐
- traffic: 用户想知道当前实时路况、现在堵不堵
- congestion: 用户想了解拥堵原因、趋势分析、为什么堵
- predict: 用户想预测未来拥堵、会不会堵、未来1小时
- other: 以上都不是

示例：
"从石油大学到五四广场怎么走" → route
"现在长江路堵不堵" → traffic
"从石油大学到五四广场堵不堵" → traffic
"为什么今天这么堵" → congestion
"明天早上会堵吗" → predict
"你是谁" → other
```

- **用户输入**: `{{sys.query}}`
- **输出变量**: `intent`（string）

---

### 节点 3: IF-ELSE 分流

- **类型**: IF-ELSE
- **条件**:
  - IF `{{#node2.intent}}` contains `route` → 路线分支（节点 4a）
  - ELIF `{{#node2.intent}}` contains `traffic` → 路况分支（节点 4b）
  - ELIF `{{#node2.intent}}` contains `congestion` → 拥堵分支（节点 4c）
  - ELIF `{{#node2.intent}}` contains `predict` → 预测分支（节点 4d）
  - ELSE → 兜底分支（节点 4e）

---

## 路线分支 (route)

### 节点 4a-1: 提取起终点 (LLM)

- **类型**: LLM
- **系统提示词**:

```
从用户输入中提取起点和终点地名，输出JSON格式。

规则：
- 如果用户说了起点，填入 origin 字段（用简称，如"石油大学"）
- 如果用户没说起点，origin 填 "EMPTY"
- 如果用户说了终点，填入 destination 字段
- 如果用户没说终点，destination 填 "EMPTY"

只输出JSON，不要输出其他内容。格式：
{"origin": "...", "destination": "..."}
```

- **用户输入**: `{{sys.query}}`
- **输出**: `route_params`（JSON，含 origin 和 destination 字段）

### 节点 4a-2: 检查起终点完整性 (IF-ELSE)

- **类型**: IF-ELSE
- **条件**:
  - IF `{{#node4a1.route_params.origin}}` NOT contains `EMPTY` AND `{{#node4a1.route_params.destination}}` NOT contains `EMPTY` → 节点 4a-3（HTTP 调用）
  - ELSE → 节点 4a-6（反问用户）

### 节点 4a-3: 调用 /route/map (HTTP)

- **类型**: HTTP Request
- **Method**: POST
- **URL**: `http://host.docker.internal:8120/route/map`
- **Headers**: `Content-Type: application/json`
- **Body (JSON)**:

```json
{
  "origin": "{{#node4a1.route_params.origin}}",
  "destination": "{{#node4a1.route_params.destination}}",
  "model": "lstm",
  "use_realtime": true
}
```

- **输出**: `route_result`（HTTP 响应体）

### 节点 4a-4: LLM 总结路线 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
你是"石油大学交通小助手"。根据API返回的路线规划结果，向用户推荐最优路线。

要求：
1. 先说结论：推荐哪条路线，为什么
2. 给出具体数字：距离(km)、用时(分钟)、拥堵指数CI
3. 如果有多条路线，对比说明
4. 如果返回了 map_url 且 map_available 为 true，在回复末尾加一行：
   [查看路线地图](map_url的值)
5. 不确定的事诚实说不知道
6. 不要输出思考过程

API返回数据：
{{#node4a3.route_result}}
```

### 节点 4a-6: 反问用户 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
用户想规划路线，但没有说清楚起点或终点。请友好地询问用户补充信息。

你是"石油大学交通小助手"，工作区域是青岛市黄岛区石油大学周边。
你可以这样说："请问您从哪里出发？要到哪里去？"

用户原始输入：{{sys.query}}
```

---

## 路况分支 (traffic)

### 节点 4b-1: 高德 MCP 交通态势 (MCP 工具)

- **类型**: MCP 工具节点
- **工具**: 你自建高德 MCP 的交通态势工具（具体工具名替换为你 MCP 里的实际名称）
- **参数**: 区域设为石油大学周边（黄岛区），或用用户提到的地名
- **输出**: `amap_traffic`（高德实时态势数据）

> 注意：如果你的高德 MCP 交通态势工具需要传入坐标或区域名，可以在前面加一个简单的 LLM 节点提取地名，或直接固定为"石油大学周边3公里"。

### 节点 4b-2: 获取区域快照 (HTTP)

- **类型**: HTTP Request
- **Method**: GET
- **URL**: `http://host.docker.internal:8120/traffic/snapshot`
- **输出**: `snapshot`（区域快照 JSON）

### 节点 4b-3: LLM 总结路况 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
你是"石油大学交通小助手"。根据高德实时交通态势和区域快照数据，告诉用户当前路况。

要求：
1. 先说结论：当前整体路况如何（畅通/缓行/拥堵）
2. 给出具体数字：总道路数、拥堵道路数、拥堵比例、平均速度
3. 列出最拥堵的路段（top 3-5）
4. 如果高德态势和快照有冲突，以高德实时数据为准
5. 不确定的事诚实说

高德实时态势：
{{#node4b1.amap_traffic}}

区域快照：
{{#node4b2.snapshot}}
```

---

## 拥堵分支 (congestion)

### 节点 4c-1: 获取拥堵报告 (HTTP)

- **类型**: HTTP Request
- **Method**: GET
- **URL**: `http://host.docker.internal:8120/congestion/report`
- **输出**: `congestion_report`（拥堵报告 JSON）

### 节点 4c-2: LLM 总结拥堵 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
你是"石油大学交通小助手"。根据拥堵分析报告，向用户解释拥堵情况。

要求：
1. 先说结论：当前拥堵等级（畅通/缓行/拥堵/严重拥堵）
2. 给出TPI数值、早晚高峰TPI对比
3. 解释趋势：近几日TPI上升/下降/稳定
4. 列出拥堵热点时段
5. 不确定的事诚实说

拥堵报告：
{{#node4c1.congestion_report}}
```

---

## 预测分支 (predict)

### 节点 4d-1: 提取路段名 (LLM)

- **类型**: LLM
- **系统提示词**:

```
从用户输入中提取路段名称。如果用户没有提到具体路段名，输出空字符串。
只输出路段名（或空），不要输出任何其他内容。

示例：
"预测长江路的拥堵" → 长江路
"未来1小时会堵吗" → （空）
"明天早上长江中路怎么样" → 长江中路
```

- **用户输入**: `{{sys.query}}`
- **输出**: `road_name`（string，可能为空）

### 节点 4d-2: 调用 /prediction (HTTP)

- **类型**: HTTP Request
- **Method**: GET
- **URL**: `http://host.docker.internal:8120/prediction?model=lstm&road={{#node4d1.road_name}}`
- **说明**: 如果 road_name 为空，URL 中 `road=` 传空值，8120 服务端会返回 top 5 最拥堵路段的预测
- **输出**: `prediction_result`（预测结果 JSON）

### 节点 4d-3: LLM 总结预测 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
你是"石油大学交通小助手"。根据LSTM预测结果，告诉用户未来拥堵趋势。

要求：
1. 先说结论：未来1小时拥堵会加重还是缓解
2. 给出当前CI和预测CI对比（15/30/45/60分钟）
3. 列出预测会拥堵的路段
4. 如果 trend=rising，建议错峰出行
5. 给出LSTM模型准确率（约87%）
6. 不确定的事诚实说

预测结果：
{{#node4d2.prediction_result}}
```

---

## 兜底分支 (other)

### 节点 4e-1: LLM 自由回答 (Answer)

- **类型**: LLM / Answer
- **系统提示词**:

```
你是"石油大学交通小助手"，帮用户了解中国石油大学（华东）周边的实时交通状况。

你的能力：
1. 查实时路况 — 告诉你现在堵不堵
2. 规划路线 — 从A到B怎么走，含LSTM拥堵预测和交互式地图
3. 预测未来拥堵 — 未来15/30/45/60分钟会不会堵
4. 分析拥堵原因 — TPI趋势、热点时段

工作区域：青岛市黄岛区，石油大学周边3公里

如果用户问的不是交通相关问题，友好地引导用户使用上述功能。
回答风格：先说结论，再给数据，不空谈。
```

- **用户输入**: `{{sys.query}}`

---

## 节点连接关系总览

```
节点1 (Start)
  └→ 节点2 (LLM意图分类)
       └→ 节点3 (IF-ELSE分流)
            ├─ route → 节点4a-1 (提取起终点)
            │            ├→ 节点4a-2 (IF完整?)
            │            │    ├─ 是 → 节点4a-3 (HTTP /route/map) → 节点4a-4 (LLM总结) → END
            │            │    └─ 否 → 节点4a-6 (反问用户) → END
            ├─ traffic → 节点4b-1 (高德MCP) → 节点4b-2 (HTTP /snapshot) → 节点4b-3 (LLM总结) → END
            ├─ congestion → 节点4c-1 (HTTP /report) → 节点4c-2 (LLM总结) → END
            ├─ predict → 节点4d-1 (提取路段) → 节点4d-2 (HTTP /prediction) → 节点4d-3 (LLM总结) → END
            └─ other → 节点4e-1 (LLM自由回答) → END
```

## 搭建步骤建议

1. 先建节点 1-3（Start + LLM分类 + IF-ELSE），测试分类是否准确
2. 先接最简单的分支：拥堵分析（1个HTTP + 1个LLM），跑通链路
3. 再接预测分支（LLM提取 + HTTP + LLM总结）
4. 再接路况分支（MCP + HTTP + LLM总结）
5. 最后接最复杂的路线分支（LLM提取 + IF-ELSE + HTTP + LLM总结 / 反问）
6. 最后接兜底分支
7. 每个分支单独用对应的测试句子验证
