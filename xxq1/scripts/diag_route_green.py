# -*- coding: utf-8 -*-
"""
诊断脚本：定位 route_planner 预测全绿的根因
对比 合成数据freeflow速度 vs 真实API实时速度 vs 模型预测输出
"""
import os, sys, json, io
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ".")

# 重定向 stdout 到 utf-8 文件，避免 Windows 控制台中文乱码
_log_path = os.path.join("output", "_diag_route_green.log")
_log = open(_log_path, "w", encoding="utf-8")
def P(*a):
    print(*a, file=_log)

import numpy as np
import pandas as pd

from config import OUTPUT_DIR
from dual_prediction import (
    LSTMPredictor, classify_ci, load_raw_traffic, compute_segment_ci,
    HISTORY_WINDOW, PREDICT_HORIZONS, STEP_MINUTES,
)
from route_planner import (
    fetch_realtime_speeds, fuzzy_match_road, build_road_features,
    predict_road_ci, resolve_place, amap_driving_route,
)
import torch

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

P("=" * 70)
P("  诊断：route_planner 预测全绿根因分析")
P("=" * 70)

# ---- 1. 加载模型 & meta ----
P("\n[1] 加载 LSTM 模型与元信息")
with open(os.path.join(MODEL_DIR, "lstm_meta.json"), "r", encoding="utf-8") as f:
    meta = json.load(f)
road_names = meta["road_names"]
ff_dict = meta["freeflow_speeds"]
ff_vals = np.array(list(ff_dict.values()))
P(f"  路段数: {len(road_names)}, freeflow 速度: mean={ff_vals.mean():.1f} median={np.median(ff_vals):.1f} min={ff_vals.min():.1f} max={ff_vals.max():.1f}")

model = LSTMPredictor(
    input_dim=meta["input_dim"], hidden_dim=meta.get("hidden_dim", 64),
    num_layers=meta.get("num_layers", 2), output_dim=len(PREDICT_HORIZONS),
)
model.load_state_dict(torch.load(os.path.join(MODEL_DIR, "lstm_model.pt"), map_location="cpu"))
model.eval()

# ---- 2. 加载 CSV 历史（构建时序特征用） ----
P("\n[2] 加载 CSV 历史数据（合成）")
df_raw = load_raw_traffic()
df_enriched, _ = compute_segment_ci(df_raw)

csv_road_names = df_enriched["road_name"].unique()
csv_to_std = {}
for cn in csv_road_names:
    m = fuzzy_match_road(cn, road_names)
    if m:
        csv_to_std[cn] = m
df_enriched["standardized_name"] = df_enriched["road_name"].map(csv_to_std).fillna(df_enriched["road_name"])
P(f"  CSV->标准路名映射: {len(csv_to_std)}/{len(csv_road_names)}")

# ---- 3. 调用高德实时 API ----
P("\n[3] 调用高德实时交通态势 API（7个矩形区域）")
realtime = fetch_realtime_speeds()
P(f"  实时 API 返回路段数: {len(realtime)}")

# 匹配到模型路名
matched = {}
for api_name, speed in realtime.items():
    m = fuzzy_match_road(api_name, road_names)
    if m:
        matched[m] = speed
P(f"  匹配到模型路名: {len(matched)} 条")

# ---- 4. 核心：对比 freeflow(合成) vs realtime(真实) ----
P("\n" + "=" * 70)
P("  [核心] 合成数据 freeflow(95分位) vs 真实 API 当前速度")
P("=" * 70)
P(f"  {'路名':<14} {'合成ff':>8} {'真实速度':>8} {'真实/ff':>8} {'当前CI':>8} {'等级':>8}")
P("  " + "-" * 66)

rows = []
for name in sorted(matched.keys()):
    ff = ff_dict.get(name, 60)
    rt = matched[name]
    ci_raw = np.clip(ff / max(rt, 1), 0, 10)
    level = classify_ci(float(ci_raw))
    ratio = rt / ff if ff > 0 else 0
    rows.append((name, ff, rt, ratio, ci_raw, level))

# 按真实速度/ff 升序（最堵的在前面）
rows.sort(key=lambda x: x[3])
green = 0; non_green = 0
for name, ff, rt, ratio, ci_raw, level in rows:
    P(f"  {name:<14} {ff:>8.1f} {rt:>8.1f} {ratio:>8.2f} {ci_raw:>8.2f} {level:>8}")
    if ci_raw < 1.3:
        green += 1
    else:
        non_green += 1

P(f"\n  >> 真实速度 vs 合成freeflow: {green} 条畅通 / {non_green} 条非畅通")
P(f"  >> 真实速度普遍 {'远高于' if np.mean([r[3] for r in rows]) > 1.2 else '接近或低于'} 合成freeflow")
P(f"  >> 真实/ff 比值: mean={np.mean([r[3] for r in rows]):.2f}, 这意味着 current_ci = 1/比值")

# ---- 5. 模型原始预测输出 ----
P("\n" + "=" * 70)
P("  [模型] LSTM 原始预测输出（用CSV历史时序）")
P("=" * 70)
P(f"  {'路名':<14} {'合成ff':>8} {'CSV最新速':>10} {'当前CI':>8} | {'15min':>7} {'30min':>7} {'45min':>7} {'60min':>7}")
P("  " + "-" * 78)

# 取 CSV 最新速度
latest = df_enriched.groupby("standardized_name").last().reset_index()
csv_speeds = {r["standardized_name"]: r.get("speed", 40) for _, r in latest.iterrows()}

model_preds = []
for name in sorted(matched.keys())[:25]:
    ff = ff_dict.get(name, 60)
    cur = csv_speeds.get(name, matched.get(name, 40))
    try:
        pred = predict_road_ci(name, model, meta, "cpu", "lstm",
                               current_speed=cur, freeflow=ff, df_enriched=df_enriched)
        cur_ci = np.clip(ff / max(cur, 1), 0, 10)
        P(f"  {name:<14} {ff:>8.1f} {cur:>10.1f} {cur_ci:>8.2f} | "
          f"{pred[15]:>7.2f} {pred[30]:>7.2f} {pred[45]:>7.2f} {pred[60]:>7.2f}")
        model_preds.append(pred[30])
    except Exception as e:
        P(f"  {name:<14} 预测失败: {e}")

if model_preds:
    P(f"\n  >> 模型 30min 预测输出: mean={np.mean(model_preds):.3f} min={np.min(model_preds):.3f} max={np.max(model_preds):.3f}")
    P(f"  >> 模型预测值普遍 {'偏低(接近1.0)' if np.mean(model_preds) < 1.3 else '正常'}")

# ---- 6. 混合后的最终 CI（route_planner 实际用的逻辑） ----
P("\n" + "=" * 70)
P("  [最终] route_planner 混合后的 CI（实际地图着色用）")
P("=" * 70)
P(f"  混合公式: ci_30 = current_ci_raw * 0.50 + model_30 * 0.50")
P(f"  {'路名':<14} {'真实CI':>8} {'模型30':>8} {'混合CI':>8} {'等级':>8}")
P("  " + "-" * 50)

mixed = []
for name in sorted(matched.keys())[:25]:
    ff = ff_dict.get(name, 60)
    rt = matched[name]
    cur_ci = np.clip(ff / max(rt, 1), 0, 10)
    try:
        pred = predict_road_ci(name, model, meta, "cpu", "lstm",
                               current_speed=rt, freeflow=ff, df_enriched=df_enriched)
        m30 = pred[30]
    except Exception:
        m30 = 1.0
    mix30 = cur_ci * 0.50 + m30 * 0.50
    level = classify_ci(float(mix30))
    mixed.append((name, cur_ci, m30, mix30, level))
    P(f"  {name:<14} {cur_ci:>8.2f} {m30:>8.2f} {mix30:>8.2f} {level:>8}")

g = sum(1 for r in mixed if r[4] == "畅通")
P(f"\n  >> 混合后: {g}/{len(mixed)} 条畅通")

# ---- 7. 结论 ----
P("\n" + "=" * 70)
P("  [根因诊断结论]")
P("=" * 70)
mean_ratio = np.mean([r[3] for r in rows])
P(f"  1. 合成数据 freeflow 速度均值仅 {ff_vals.mean():.1f} km/h（很多路 5-25 km/h）")
P(f"  2. 真实 API 当前速度 / 合成 freeflow 比值 mean={mean_ratio:.2f}")
if mean_ratio > 1.1:
    P(f"     -> 真实速度普遍高于合成freeflow，导致 current_ci = ff/真实速度 普遍 < 1.3 (畅通)")
    P(f"     -> 即使真实路况轻度缓行，由于合成freeflow基数太低，算出的CI仍然<1.3")
mp = np.mean(model_preds) if model_preds else 0
if mp < 1.3:
    P(f"  3. 模型预测输出 mean={mp:.3f}，普遍偏低（接近1.0），因为:")
    P(f"     - 训练数据 CI 中位数仅 1.18，模型学到的就是'大部分畅通'")
    P(f"     - build_road_features 方案B 用 current_speed 模拟时序，真实速度高->模拟CI低")
P(f"\n  核心问题: 合成数据的'自由流速度基准'远低于真实道路，")
P(f"  导致用真实API速度计算 CI 时，CI 被系统性压低到 <1.3 (全绿)。")

_log.close()
print("DONE: ", _log_path)
