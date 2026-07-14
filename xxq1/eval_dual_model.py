"""
加载已训练的 LSTM + ST-GCN 模型，生成预测对比图和结果CSV
（避免重新训练，直接用保存的模型权重）
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 中文字体
_chinese_fonts = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
_available = {f.name for f in fm.fontManager.ttflist}
_font_found = next((f for f in _chinese_fonts if f in _available), "sans-serif")
plt.rcParams.update({
    "font.sans-serif": [_font_found, "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 10,
    "figure.dpi": 120,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

from dual_prediction import (
    LSTMPredictor, STGCNPredictor, load_raw_traffic, compute_segment_ci,
    build_sequences, build_road_graph, evaluate_model,
    HISTORY_WINDOW, PREDICT_HORIZONS, STEP_MINUTES, TRAIN_RATIO, VAL_RATIO,
    BATCH_SIZE, CORRIDOR_SEGMENTS_CSV, CORRIDOR_ADJ_NPZ, ROAD_SEGMENTS_CSV,
    OUTPUT_DIR, TORCH_AVAILABLE,
)
from config import ensure_dirs


def main():
    print("=" * 60)
    print("  双模型预测对比（加载已训练模型）")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  设备: {device}")

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    df_raw = load_raw_traffic()
    df_enriched, freeflow_speeds = compute_segment_ci(df_raw)

    # 2. 路网
    print("[2/5] 构建路网...")
    seg_path = CORRIDOR_SEGMENTS_CSV if os.path.exists(CORRIDOR_SEGMENTS_CSV) else ROAD_SEGMENTS_CSV
    segments_df = pd.read_csv(seg_path, encoding="utf-8-sig")
    road_names = sorted(segments_df["road_name"].unique())

    if os.path.exists(CORRIDOR_ADJ_NPZ):
        seg_adj = np.load(CORRIDOR_ADJ_NPZ)["adj"]
        seg_to_road = segments_df["road_name"].tolist()
        if seg_adj.shape[0] == len(seg_to_road):
            road_to_idx = {r: i for i, r in enumerate(road_names)}
            adj_matrix = np.zeros((len(road_names), len(road_names)), dtype=np.float32)
            for i in range(len(seg_to_road)):
                for j in range(len(seg_to_road)):
                    if seg_adj[i, j] > 0:
                        ri, rj = road_to_idx[seg_to_road[i]], road_to_idx[seg_to_road[j]]
                        adj_matrix[ri, rj] = adj_matrix[rj, ri] = 1
            np.fill_diagonal(adj_matrix, 1)
        else:
            road_names, node_idx, adj_matrix, _ = build_road_graph(segments_df)
    else:
        adj_matrix = np.eye(len(road_names))
    node_idx = {n: i for i, n in enumerate(road_names)}
    N = len(road_names)
    print(f"  路段数: {N}")

    # 3. 构建序列
    print("[3/5] 构建时序样本...")
    X, y, sample_meta, data_tensor, mask_tensor, feature_cols, adj_matrix_ret = build_sequences(
        df_enriched, road_names, node_idx, adj_matrix)
    input_dim = X.shape[2]

    # 划分（与 run_dual_prediction 一致：np.random.seed(42) + shuffle）
    n_total = len(X)
    indices = np.arange(n_total)
    np.random.seed(42)
    np.random.shuffle(indices)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    test_idx = indices[n_train + n_val:]
    X_test = X[test_idx]
    y_test = y[test_idx]
    print(f"  测试集: {len(X_test)} 样本")

    # 4. 加载模型并预测
    print("[4/5] 加载模型并预测...")
    model_dir = os.path.join(OUTPUT_DIR, "models")

    # LSTM — 构造方式与 train_lstm_model 一致
    lstm_model = LSTMPredictor(
        input_dim=input_dim,
        output_dim=len(PREDICT_HORIZONS),
    ).to(device)
    lstm_path = os.path.join(model_dir, "lstm_model.pt")
    lstm_model.load_state_dict(torch.load(lstm_path, map_location=device))
    lstm_model.eval()
    print(f"  LSTM 已加载: {lstm_path}")

    # ST-GCN — 构造方式与 train_stgcn_model 一致
    stgcn_model = STGCNPredictor(
        in_channels=input_dim,
        num_nodes=1,
        hidden_channels=32,
        output_dim=len(PREDICT_HORIZONS),
        dropout=0.2,
    ).to(device)
    stgcn_path = os.path.join(model_dir, "stgcn_model.pt")
    stgcn_model.load_state_dict(torch.load(stgcn_path, map_location=device))
    stgcn_model.eval()
    print(f"  ST-GCN 已加载: {stgcn_path}")

    X_test_t = torch.FloatTensor(X_test).to(device)
    with torch.no_grad():
        y_pred_lstm = lstm_model(X_test_t).cpu().numpy()
        y_pred_stgcn = stgcn_model(
            X_test_t.unsqueeze(1), torch.eye(1).to(device)
        ).squeeze(1).cpu().numpy()

    # 5. 评估
    print("\n[5/5] 评估与可视化...")
    horizon_labels = [f"{h*STEP_MINUTES}min" for h in PREDICT_HORIZONS]

    print("\n  === LSTM 测试集评估 ===")
    lstm_results = evaluate_model(y_test, y_pred_lstm, horizon_labels)

    print("\n  === ST-GCN 测试集评估 ===")
    stgcn_results = evaluate_model(y_test, y_pred_stgcn, horizon_labels)

    print("\n  === 模型对比 ===")
    for label in horizon_labels:
        lstm_mae = lstm_results[label]["MAE"]
        stgcn_mae = stgcn_results[label]["MAE"]
        winner = "LSTM" if lstm_mae < stgcn_mae else "ST-GCN"
        delta = abs(lstm_mae - stgcn_mae)
        print(f"  {label:>8s}: LSTM MAE={lstm_mae:.4f} | ST-GCN MAE={stgcn_mae:.4f} | 优胜={winner} (Delta={delta:.4f})")

    # ---- 保存预测结果 CSV ----
    results_df = pd.DataFrame({
        "true_15min": y_test[:, 0],
        "lstm_15min": y_pred_lstm[:, 0],
        "stgcn_15min": y_pred_stgcn[:, 0],
        "true_30min": y_test[:, 1],
        "lstm_30min": y_pred_lstm[:, 1],
        "stgcn_30min": y_pred_stgcn[:, 1],
        "true_45min": y_test[:, 2],
        "lstm_45min": y_pred_lstm[:, 2],
        "stgcn_45min": y_pred_stgcn[:, 2],
        "true_60min": y_test[:, 3],
        "lstm_60min": y_pred_lstm[:, 3],
        "stgcn_60min": y_pred_stgcn[:, 3],
    })
    results_csv = os.path.join(OUTPUT_DIR, "dual_prediction_results.csv")
    results_df.to_csv(results_csv, index=False, encoding="utf-8-sig")
    print(f"\n  预测结果已保存: {results_csv}")

    # ---- 对比散点图 ----
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    colors_lstm = "#3498db"
    colors_stgcn = "#e74c3c"

    for idx, label in enumerate(horizon_labels):
        ax = axes[idx // 2][idx % 2]
        true_vals = y_test[:, idx]
        lstm_vals = y_pred_lstm[:, idx]
        stgcn_vals = y_pred_stgcn[:, idx]

        ax.scatter(true_vals, lstm_vals, alpha=0.2, s=5, color=colors_lstm,
                   label=f"LSTM (MAE={lstm_results[label]['MAE']:.3f}, Acc={lstm_results[label]['ClsAcc']:.1f}%)")
        ax.scatter(true_vals, stgcn_vals, alpha=0.2, s=5, color=colors_stgcn,
                   label=f"ST-GCN (MAE={stgcn_results[label]['MAE']:.3f}, Acc={stgcn_results[label]['ClsAcc']:.1f}%)")

        lims = [min(true_vals.min(), 0), max(true_vals.max(), 5)]
        ax.plot(lims, lims, "k--", alpha=0.4, linewidth=1, label="理想预测线")

        ax.set_xlabel("真实 CI")
        ax.set_ylabel("预测 CI")
        ax.set_title(f"{label} 预测对比", fontweight="bold")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.suptitle("LSTM vs ST-GCN 拥堵预测对比", fontsize=15, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    comparison_path = os.path.join(OUTPUT_DIR, "dual_model_comparison.png")
    plt.savefig(comparison_path)
    print(f"  对比图已保存: {comparison_path}")
    plt.close()

    # ---- MAE 对比柱状图 ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    x = np.arange(len(horizon_labels))
    width = 0.3
    lstm_maes = [lstm_results[l]["MAE"] for l in horizon_labels]
    stgcn_maes = [stgcn_results[l]["MAE"] for l in horizon_labels]
    lstm_rmses = [lstm_results[l]["RMSE"] for l in horizon_labels]
    stgcn_rmses = [stgcn_results[l]["RMSE"] for l in horizon_labels]
    lstm_accs = [lstm_results[l]["ClsAcc"] for l in horizon_labels]
    stgcn_accs = [stgcn_results[l]["ClsAcc"] for l in horizon_labels]

    # MAE
    ax = axes[0]
    ax.bar(x - width/2, lstm_maes, width, color=colors_lstm, label="LSTM", alpha=0.85)
    ax.bar(x + width/2, stgcn_maes, width, color=colors_stgcn, label="ST-GCN", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(horizon_labels)
    ax.set_ylabel("MAE (越低越好)")
    ax.set_title("各预测窗口 MAE 对比", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    for i, (lm, sm) in enumerate(zip(lstm_maes, stgcn_maes)):
        ax.text(i - width/2, lm + 0.002, f"{lm:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(i + width/2, sm + 0.002, f"{sm:.3f}", ha="center", va="bottom", fontsize=9)

    # 准确率
    ax = axes[1]
    ax.bar(x - width/2, lstm_accs, width, color=colors_lstm, label="LSTM", alpha=0.85)
    ax.bar(x + width/2, stgcn_accs, width, color=colors_stgcn, label="ST-GCN", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(horizon_labels)
    ax.set_ylabel("拥堵等级分类准确率 (%)")
    ax.set_title("各预测窗口准确率对比", fontweight="bold")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    ax.set_ylim(0, 100)
    for i, (la, sa) in enumerate(zip(lstm_accs, stgcn_accs)):
        ax.text(i - width/2, la + 1, f"{la:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.text(i + width/2, sa + 1, f"{sa:.1f}%", ha="center", va="bottom", fontsize=9)

    plt.suptitle("LSTM vs ST-GCN 性能指标对比", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    mae_path = os.path.join(OUTPUT_DIR, "dual_model_metrics.png")
    plt.savefig(mae_path)
    print(f"  指标对比图已保存: {mae_path}")
    plt.close()

    # ---- 摘要 ----
    print("\n" + "=" * 60)
    print("  双模型预测完成!")
    print(f"  LSTM  平均 MAE: {np.mean(lstm_maes):.4f} | 平均 RMSE: {np.mean(lstm_rmses):.4f} | 平均准确率: {np.mean(lstm_accs):.1f}%")
    print(f"  ST-GCN 平均 MAE: {np.mean(stgcn_maes):.4f} | 平均 RMSE: {np.mean(stgcn_rmses):.4f} | 平均准确率: {np.mean(stgcn_accs):.1f}%")
    overall = "LSTM" if np.mean(lstm_maes) < np.mean(stgcn_maes) else "ST-GCN"
    print(f"  总体优胜: {overall}")
    print("=" * 60)


if __name__ == "__main__":
    main()
