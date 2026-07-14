"""
LSTM 拥堵预测 — 独立训练脚本（支持断点续传）

用法:
  python train_lstm.py                      # 从头训练
  python train_lstm.py --resume             # 从最近 checkpoint 续传
  python train_lstm.py --epochs 100         # 自定义轮数
"""
import os, sys, argparse, json, time
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 复用 dual_prediction 的数据加载和模型定义
from dual_prediction import (
    LSTMPredictor, load_raw_traffic, compute_segment_ci, build_sequences,
    build_road_graph, classify_ci, evaluate_model, HISTORY_WINDOW, PREDICT_HORIZONS,
    STEP_MINUTES, TRAIN_RATIO, VAL_RATIO, BATCH_SIZE, CORRIDOR_SEGMENTS_CSV,
    CORRIDOR_ADJ_NPZ, ROAD_SEGMENTS_CSV, OUTPUT_DIR,
)
import pandas as pd

# ============================================================
# 可调参数
# ============================================================
EPOCHS = 100
LR = 0.001
HIDDEN_DIM = 64
NUM_LAYERS = 2
DROPOUT = 0.2
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints", "lstm")
CHECKPOINT_FILE = os.path.join(CHECKPOINT_DIR, "checkpoint.pt")

def get_args():
    p = argparse.ArgumentParser(description="LSTM 拥堵预测训练")
    p.add_argument("--epochs", type=int, default=EPOCHS, help="训练轮数")
    p.add_argument("--resume", action="store_true", help="从最近 checkpoint 续传")
    p.add_argument("--lr", type=float, default=LR, help="学习率")
    p.add_argument("--device", default=None, help="cpu/cuda，默认自动检测 GPU")
    args = p.parse_args()
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    return args

# ============================================================
# 训练核心
# ============================================================
def train(args, X_train, y_train, X_val, y_val, input_dim, N):
    device = torch.device(args.device)

    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_val_t   = torch.FloatTensor(X_val).to(device)
    y_val_t   = torch.FloatTensor(y_val).to(device)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t), batch_size=BATCH_SIZE, shuffle=True)

    model = LSTMPredictor(input_dim=input_dim, hidden_dim=HIDDEN_DIM,
                           num_layers=NUM_LAYERS, output_dim=len(PREDICT_HORIZONS),
                           dropout=DROPOUT).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=15)
    criterion = nn.MSELoss()

    EARLY_STOP_PATIENCE = 20  # 连续N轮val不降则终止
    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    train_losses, val_losses = [], []

    # ---- 断点续传 ----
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    if args.resume or os.path.exists(CHECKPOINT_FILE):
        try:
            ckpt = torch.load(CHECKPOINT_FILE, map_location=device)
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            start_epoch = ckpt["epoch"] + 1
            best_val_loss = ckpt.get("best_val_loss", float("inf"))
            patience_counter = ckpt.get("patience_counter", 0)
            train_losses = ckpt.get("train_losses", [])
            val_losses = ckpt.get("val_losses", [])
            print(f"  📂 从 checkpoint 恢复: epoch {start_epoch}, best_loss={best_val_loss:.4f}, patience={patience_counter}")
        except Exception as e:
            print(f"  [!] checkpoint 加载失败: {e}, 从头训练")
            start_epoch = 0

    print(f"\n  LSTM: input_dim={input_dim}, hidden={HIDDEN_DIM}, "
          f"layers={NUM_LAYERS}, epochs={args.epochs}, early_stop={EARLY_STOP_PATIENCE}")
    print(f"  设备: {device}  |  训练集: {len(train_loader.dataset):,} 样本")
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        avg_train = epoch_loss / len(train_loader)
        train_losses.append(avg_train)

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t)
            val_loss = criterion(val_pred, y_val_t).item()
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        # ---- 每个 epoch 都存 checkpoint ----
        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "train_losses": train_losses,
            "val_losses": val_losses,
        }, CHECKPOINT_FILE)

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\n  ⏹ Early Stop: val loss 连续 {EARLY_STOP_PATIENCE} 轮未改善 (best={best_val_loss:.4f})")
            break

        if (epoch + 1) % 5 == 0 or epoch == 0:
            elapsed = time.time() - t0
            print(f"  Epoch {epoch+1:4d}/{args.epochs} | train={avg_train:.4f} | "
                  f"val={val_loss:.4f} | best={best_val_loss:.4f} | {elapsed:.0f}s")

    # ---- 保存最终模型 ----
    model_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(model_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(model_dir, "lstm_model.pt"))
    print(f"\n  ✅ 模型已保存: {model_dir}/lstm_model.pt")
    print(f"  最佳验证 Loss: {best_val_loss:.4f}")

    return model, train_losses, val_losses

# ============================================================
# 主入口
# ============================================================
if __name__ == "__main__":
    args = get_args()

    print("=" * 60)
    print("  LSTM 拥堵预测模型训练")
    print(f"  epochs={args.epochs}  resume={args.resume}")
    print("=" * 60)

    # 1. 加载数据
    print("\n[1/4] 加载数据...")
    df_raw = load_raw_traffic()
    df_enriched, freeflow_speeds = compute_segment_ci(df_raw)

    # 2. 路网
    print("\n[2/4] 构建路网...")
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
            print(f"  ⚠ adj.npz 尺寸({seg_adj.shape[0]})与路段({len(seg_to_road)})不匹配，现场重建...")
            road_names, node_idx, adj_matrix, _ = build_road_graph(segments_df)
    else:
        adj_matrix = np.eye(len(road_names))
    node_idx = {n: i for i, n in enumerate(road_names)}

    N = len(road_names)
    print(f"  路段数: {N}, 邻接边: {int(adj_matrix.sum()//2)}")

    # 3. 构建序列
    print("\n[3/4] 构建时序样本...")
    X, y, sample_meta, data_tensor, mask_tensor, feature_cols, _ = build_sequences(
        df_enriched, road_names, node_idx, adj_matrix)
    input_dim = X.shape[2]

    # 4. 划分并训练
    n_total = len(X)
    indices = np.random.RandomState(42).permutation(n_total)
    n_train = int(n_total * TRAIN_RATIO)
    n_val   = int(n_total * VAL_RATIO)

    X_train, y_train = X[indices[:n_train]], y[indices[:n_train]]
    X_val,   y_val   = X[indices[n_train:n_train+n_val]], y[indices[n_train:n_train+n_val]]
    X_test,  y_test  = X[indices[n_train+n_val:]], y[indices[n_train+n_val:]]
    print(f"  训练:{len(X_train)} 验证:{len(X_val)} 测试:{len(X_test)}")

    print("\n[4/4] 训练 LSTM...")
    model, tloss, vloss = train(args, X_train, y_train, X_val, y_val, input_dim, N)

    # 5. 评估
    print("\n=== 测试集评估 ===")
    horizon_labels = [f"{h*STEP_MINUTES}min" for h in PREDICT_HORIZONS]
    device = torch.device(args.device)
    model.eval()
    with torch.no_grad():
        y_pred = model(torch.FloatTensor(X_test).to(device)).cpu().numpy()
    evaluate_model(y_test, y_pred, horizon_labels)

    # 保存元信息
    meta = {
        "input_dim": input_dim, "N": N, "road_names": road_names,
        "feature_cols": feature_cols, "hidden_dim": HIDDEN_DIM,
        "num_layers": NUM_LAYERS, "history_window": HISTORY_WINDOW,
        "freeflow_speeds": freeflow_speeds.to_dict() if hasattr(freeflow_speeds, "to_dict") else {},
    }
    with open(os.path.join(OUTPUT_DIR, "models", "lstm_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    np.savez(os.path.join(OUTPUT_DIR, "models", "adj_matrix.npz"), adj=adj_matrix)
    print(f"  元信息已保存: output/models/lstm_meta.json")
    print("\n✅ LSTM 训练完成!")
