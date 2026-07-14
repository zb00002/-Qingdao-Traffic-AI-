"""
推理脚本 — 使用训练好的 LSTM/ST-GCN 模型预测拥堵

用法:
  python predict.py                           # 演示: 用合成数据做一次预测
  python predict.py --model lstm              # 指定模型 (lstm/stgcn)
  python predict.py --road 长江中路            # 预测指定路段

输入: 某路段最近 60 分钟的 speed 时序 (DataFrame)
输出: 未来 15/30/45/60 分钟的 CI 拥堵指数 + 拥堵等级
"""
import os, sys, json, argparse
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import pandas as pd
import torch

from dual_prediction import (
    LSTMPredictor, STGCNPredictor, normalize_adj, classify_ci,
    HISTORY_WINDOW, PREDICT_HORIZONS, STEP_MINUTES, OUTPUT_DIR,
)

MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

def get_args():
    p = argparse.ArgumentParser(description="拥堵预测推理")
    p.add_argument("--model", choices=["lstm", "stgcn"], default="lstm")
    p.add_argument("--road", default=None, help="路段名称，如'长江中路'")
    p.add_argument("--demo", action="store_true", default=False, help="使用合成数据演示")
    p.add_argument("--real", action="store_true", default=False, help="使用真实最新数据推理")
    p.add_argument("--realtime", action="store_true", default=False,
                   help="调用高德实时交通API获取当前速度（需联网，消耗7次API调用）")
    p.add_argument("--top", type=int, default=5, help="展示前N条最拥堵路段（默认5）")
    return p.parse_args()

# ============================================================
# 加载模型
# ============================================================
def load_model(model_type="lstm"):
    """加载训练好的模型和元信息"""
    if model_type == "lstm":
        pt_path = os.path.join(MODEL_DIR, "lstm_model.pt")
        meta_path = os.path.join(MODEL_DIR, "lstm_meta.json")
    else:
        pt_path = os.path.join(MODEL_DIR, "stgcn_model.pt")
        meta_path = os.path.join(MODEL_DIR, "stgcn_meta.json")

    adj_path = os.path.join(MODEL_DIR, "adj_matrix.npz")

    for p, name in [(pt_path, "权重"), (meta_path, "元信息"), (adj_path, "邻接矩阵")]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"未找到模型文件: {p} ({name})\n请先运行 train_lstm.py 或 train_stgcn.py")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    if model_type == "lstm":
        model = LSTMPredictor(
            input_dim=meta["input_dim"],
            hidden_dim=meta.get("hidden_dim", 64),
            num_layers=meta.get("num_layers", 2),
            output_dim=len(PREDICT_HORIZONS),
        )
    else:
        model = STGCNPredictor(
            in_channels=meta["input_dim"],
            num_nodes=1,
            num_blocks=meta.get("num_blocks", 3),
            hidden_channels=meta.get("hidden_ch", 32),
            output_dim=len(PREDICT_HORIZONS),
        )

    model.load_state_dict(torch.load(pt_path, map_location="cpu"))
    model.eval()

    adj = np.load(adj_path)["adj"]
    meta["model_type"] = model_type

    return model, adj, meta


# ============================================================
# 特征构建
# ============================================================
def build_input_features(recent_df, freeflow=60):
    """
    将最近 N 条交通记录 → 模型输入 (1, HISTORY_WINDOW, C)

    参数:
      recent_df: DataFrame with ['timestamp', 'speed'] columns
      freeflow:  该路的自由流速度 (km/h)
    返回:
      numpy array shape (1, T, C) for model input
    """
    df = recent_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").tail(HISTORY_WINDOW)

    if len(df) == 0:
        raise ValueError("输入数据为空")

    # 补到 HISTORY_WINDOW 长度（前向补0）
    speeds = df["speed"].clip(lower=1).values
    ci = np.clip(freeflow / speeds, 0, 10)
    hours = df["timestamp"].dt.hour.values
    dows = df["timestamp"].dt.dayofweek.values

    # 补齐到 12 步
    pad = HISTORY_WINDOW - len(df)
    speeds = np.concatenate([np.zeros(pad), speeds])
    ci = np.concatenate([np.zeros(pad), ci])
    hours = np.concatenate([np.full(pad, hours[0] if len(hours) > 0 else 0), hours])
    dows = np.concatenate([np.full(pad, dows[0] if len(dows) > 0 else 0), dows])

    # 10 维特征: speed, CI, hour_sin, hour_cos, dow_sin, dow_cos,
    #            is_weekend, is_morning_peak, is_evening_peak, neighbor_ci
    feats = np.zeros((HISTORY_WINDOW, 10), dtype=np.float32)
    for t in range(HISTORY_WINDOW):
        h, d = hours[t], dows[t]
        feats[t, 0] = speeds[t]
        feats[t, 1] = ci[t]
        feats[t, 2] = np.sin(2 * np.pi * h / 24)
        feats[t, 3] = np.cos(2 * np.pi * h / 24)
        feats[t, 4] = np.sin(2 * np.pi * d / 7)
        feats[t, 5] = np.cos(2 * np.pi * d / 7)
        feats[t, 6] = 1.0 if d >= 5 else 0.0
        feats[t, 7] = 1.0 if 7 <= h < 9 else 0.0
        feats[t, 8] = 1.0 if 17 <= h < 19 else 0.0
        feats[t, 9] = np.mean(ci[:t+1])  # 邻居 CI 近似

    return feats[np.newaxis, :, :]  # (1, T, C)


# ============================================================
# 推理主函数
# ============================================================
def predict(recent_df, road_name=None, model_type="lstm", freeflow=None):
    """
    预测某条路未来拥堵。

    参数:
      recent_df:  DataFrame (columns: timestamp, speed, [road_name])
      road_name:  如果是已知路段，可指定
      model_type: "lstm" 或 "stgcn"
      freeflow:   自由流速度，None 则用 95分位数估算

    返回:
      { "road": 路名,
        "now": 当前估计CI,
        "predictions": { "15min": {ci, level}, "30min": ..., ... },
        "suggestion": "建议文本"
      }
    """
    model, adj, meta = load_model(model_type)
    road_names = meta["road_names"]

    # 确定路名
    if road_name is None:
        if "road_name" in recent_df.columns:
            road_name = recent_df["road_name"].iloc[0]
        else:
            road_name = road_names[0]  # fallback

    # 自由流速度
    if freeflow is None:
        ff_dict = meta.get("freeflow_speeds", {})
        freeflow = ff_dict.get(road_name, 60)
        if freeflow <= 0:
            freeflow = 60

    # 构建输入
    X = build_input_features(recent_df, freeflow)
    X_t = torch.FloatTensor(X)

    # 推理
    with torch.no_grad():
        if model_type == "lstm":
            pred = model(X_t).numpy()[0]
        else:
            pred = model(X_t.unsqueeze(1), torch.eye(1)).squeeze(1).numpy()[0]

    # 格式化结果
    result = {
        "road": road_name,
        "freeflow_speed": freeflow,
        "current_ci": round(float(X[0, -1, 1]), 2),
        "current_level": classify_ci(float(X[0, -1, 1])),
        "predictions": {},
    }

    horizon_minutes = [15, 30, 45, 60]
    max_ci = 0
    worst_time = ""
    for i, mins in enumerate(horizon_minutes):
        ci_val = round(float(pred[i]), 2)
        level = classify_ci(ci_val)
        result["predictions"][f"{mins}min"] = {"ci": ci_val, "level": level}

        if ci_val > max_ci:
            max_ci = ci_val
            worst_time = f"{mins}分钟"

    # 建议
    if max_ci >= 2.0:
        result["suggestion"] = f"⚠️ 严重拥堵预警！预计{worst_time}后CI={max_ci:.1f}（{classify_ci(max_ci)}），建议绕行"
    elif max_ci >= 1.6:
        result["suggestion"] = f"⚡ 拥堵预警，预计{worst_time}后CI={max_ci:.1f}（拥堵），可考虑替代路线"
    elif max_ci >= 1.3:
        result["suggestion"] = f"📊 轻微缓行，预计{worst_time}后CI={max_ci:.1f}（缓行），无需绕行"
    else:
        result["suggestion"] = "✅ 道路畅通，无需绕行"

    return result


# ============================================================
# 演示 & 真实推理
# ============================================================
def demo(model_type="lstm", road_name=None):
    """用合成数据演示一次预测"""
    print("=" * 60)
    print(f"  拥堵预测推理 — 演示（合成数据，模型={model_type.upper()}）")
    print("=" * 60)

    now = pd.Timestamp("2026-07-03 08:30:00")
    # 使用用户指定的路段名，或默认随机选一条
    demo_road = road_name or "长江中路"
    demo_data = []
    for i in range(14):
        t = now - pd.Timedelta(minutes=(13 - i) * 5)
        speed = 60 - i * 2.5 + np.random.normal(0, 2)
        demo_data.append({"timestamp": t, "speed": max(5, speed), "road_name": demo_road})
    demo_df = pd.DataFrame(demo_data)

    print("\n  输入数据 (最近60分钟):")
    for _, row in demo_df.iterrows():
        bar = "█" * int(row["speed"] / 3)
        print(f"    {row['timestamp'].strftime('%H:%M')}  speed={row['speed']:.0f} km/h  {bar}")

    print("\n  推理中...\n")

    try:
        result = predict(demo_df, model_type=model_type)
    except FileNotFoundError as e:
        print(f"  [!] {e}")
        return

    print(f"  ── {model_type.upper()} 预测 ──")
    print(f"  路段: {result['road']}")
    print(f"  当前 CI={result['current_ci']:.2f} ({result['current_level']})")
    for h, v in result["predictions"].items():
        bar = "🟢" if v["level"] == "畅通" else "🟡" if v["level"] == "缓行" else "🟠" if v["level"] == "拥堵" else "🔴"
        print(f"    {h}:  CI={v['ci']:.2f}  {bar} {v['level']}")
    print(f"  💡 {result['suggestion']}")
    print()


def real_predict(road_name=None, model_type="lstm", use_realtime=False, top_n=5):
    """
    使用真实数据推理。

    参数:
        road_name:    指定路段名，None=展示前 top_n 条
        model_type:   "lstm" 或 "stgcn"
        use_realtime: True=调高德API拿实时速度, False=纯CSV历史数据
        top_n:        无指定路段时展示前N条
    """
    print("=" * 60)
    source_label = "实时API + CSV" if use_realtime else "CSV历史数据"
    print(f"  拥堵预测推理 — 真实数据（数据源: {source_label}）")
    if use_realtime:
        print(f"  ⚡ 将调用高德交通态势API → 7次请求（7个矩形区域）")
    print("=" * 60)

    from dual_prediction import load_raw_traffic, compute_segment_ci

    # ---- 1. 加载 CSV 历史数据（用于构建时序特征） ----
    print("\n[1/3] 加载历史CSV数据...")
    df_raw = load_raw_traffic()
    df_enriched, freeflow_speeds = compute_segment_ci(df_raw)
    latest_time_csv = df_enriched["timestamp"].max()
    print(f"  CSV 最新时间: {latest_time_csv}")

    # ---- 2. 获取当前速度 ----
    current_speeds = {}  # road_name → speed_kmh

    if use_realtime:
        print("\n[2/3] 调用高德实时交通API...")
        from route_planner import fetch_realtime_speeds, fuzzy_match_road

        # 加载模型元信息获取已知路名列表
        _, _, meta = load_model(model_type)
        known_road_names = meta["road_names"]

        api_speeds = fetch_realtime_speeds()   # ← 7次 API 调用
        api_call_count = 7

        # 路名匹配：高德API路名 → 模型已知路名
        matched = 0
        for api_name, speed in api_speeds.items():
            m = fuzzy_match_road(api_name, known_road_names)
            if m:
                current_speeds[m] = speed
                matched += 1
        print(f"  ✅ 实时API: {len(api_speeds)} 条路段 → 匹配到模型 {matched} 条")
        print(f"  📊 API消耗: {api_call_count} 次 (高德免费日配额 ≈5000次，可跑 ~{5000//api_call_count} 次/天)")
    else:
        api_call_count = 0
        print("\n[2/3] 从CSV取最新时间步速度...")
        latest_csv = df_enriched[df_enriched["timestamp"] == latest_time_csv]
        for _, row in latest_csv.iterrows():
            current_speeds[row["road_name"]] = row.get("speed", row.get("avg_speed", 40))

    # ---- 3. 确定要预测的路段 ----
    print("\n[3/3] 构建预测输入并推理...")

    # 获取自由流速度字典
    if hasattr(freeflow_speeds, "to_dict"):
        ff_dict = freeflow_speeds.to_dict()
    elif isinstance(freeflow_speeds, dict):
        ff_dict = freeflow_speeds
    else:
        ff_dict = {}

    # 哪些路段有当前速度？
    available_roads = sorted(set(current_speeds.keys()) & set(ff_dict.keys()))

    if road_name:
        if road_name in available_roads:
            targets = [road_name]
        else:
            # 尝试模糊匹配
            matched = [r for r in available_roads if road_name in r]
            if matched:
                targets = matched[:top_n]
                print(f"  匹配到: {targets}")
            else:
                print(f"  [!] 路段 '{road_name}' 不在可用数据中")
                print(f"  可用路段示例: {', '.join(available_roads[:10])}...")
                return
    else:
        # 按当前CI降序展示最拥堵的 top_n 条
        road_ci = {}
        for rn in available_roads:
            ff = ff_dict.get(rn, 60)
            sp = current_speeds.get(rn, ff)
            road_ci[rn] = round(np.clip(ff / max(sp, 1), 0, 10), 2)
        sorted_roads = sorted(road_ci, key=road_ci.get, reverse=True)
        targets = sorted_roads[:top_n]
        print(f"  共 {len(available_roads)} 条可用路段，展示当前最拥堵 {len(targets)} 条\n")

    # ---- 4. 逐条预测 ----
    for rn in targets:
        cur_speed = current_speeds.get(rn, 40)
        ff = ff_dict.get(rn, 60)
        if ff <= 0:
            ff = 60

        # 构建过去12步历史：
        #   最后1步 = 实时/CSV当前速度
        #   前11步 = CSV历史数据
        hist = df_enriched[df_enriched["road_name"] == rn].tail(HISTORY_WINDOW - 1)
        timestamps = list(pd.to_datetime(hist["timestamp"]).values)
        speeds = list(hist["speed"].clip(lower=1).values)

        # 追加当前速度（用"现在"时间戳）
        now_ts = pd.Timestamp.now().floor(f"{STEP_MINUTES}min")
        timestamps.append(now_ts)
        speeds.append(cur_speed)

        recent_df = pd.DataFrame({
            "timestamp": timestamps,
            "speed": speeds,
            "road_name": [rn] * len(timestamps),
        })

        try:
            result = predict(recent_df, road_name=rn, model_type=model_type, freeflow=ff)
        except Exception as e:
            print(f"  [!] {rn}: {e}")
            continue

        current_ci = round(np.clip(ff / max(cur_speed, 1), 0, 10), 2)
        tag = "📡" if use_realtime else "📂"
        print(f"  {tag} ── {rn} ──")
        print(f"  当前速度: {cur_speed:.0f} km/h  |  CI: {current_ci:.2f} ({classify_ci(current_ci)})")
        for h, v in result["predictions"].items():
            bar = "🟢" if v["level"] == "畅通" else "🟡" if v["level"] == "缓行" else "🟠" if v["level"] == "拥堵" else "🔴"
            print(f"    {h}:  CI={v['ci']:.2f}  {bar} {v['level']}")
        print()

    if use_realtime:
        print(f"  📊 本次共消耗 {api_call_count} 次高德API调用")
    if not road_name:
        print(f"  💡 指定路段: python predict.py --real --realtime --road 长江中路")
        print(f"  💡 纯CSV模式: python predict.py --real --road 长江中路")


if __name__ == "__main__":
    args = get_args()
    if args.real:
        real_predict(args.road, args.model, use_realtime=args.realtime, top_n=args.top)
    elif args.road:
        real_predict(args.road, args.model, use_realtime=args.realtime, top_n=args.top)
    else:
        demo(args.model, args.road)
