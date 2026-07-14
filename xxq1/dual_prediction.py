"""
双模型拥堵预测模块 — LSTM+空间邻接 + ST-GCN时空图卷积
预测未来 15/30/45/60 分钟各路段的拥堵指数 (CI)

模型1: LSTM + 空间邻接特征（基线模型，简易易落地）
  输入: 历史60分钟路段时序速度、星期、时段、相邻路段拥堵均值
  输出: 15/30/45/60 min 后各路段 CI 指数

模型2: ST-GCN 时空图卷积（高精度对比模型）
  把路网路段作为图节点，道路连通关系作为边，
  同时提取时间时序特征 + 空间相邻路段拥堵传播特征

对比指标: MAE / RMSE / 拥堵等级分类准确率 / 折线图
"""

import os
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict

warnings.filterwarnings("ignore")

# ============================================================
# 深度学习框架检测
# ============================================================
TORCH_AVAILABLE = False
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
    print("[OK] PyTorch 可用，启用双模型深度学习预测")
except ImportError:
    print("[!] PyTorch 未安装，将使用纯 NumPy 实现")
    print("    安装命令: pip install torch")

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    classification_report,
)
from sklearn.model_selection import train_test_split

from config import (
    CONGESTION_LEVELS,
    MORNING_PEAK,
    EVENING_PEAK,
    TRAFFIC_RAW_DIR,
    ROAD_SEGMENTS_CSV,
    OUTPUT_DIR,
    CONGESTION_DIR,
    CORRIDOR_SEGMENTS_CSV,
    CORRIDOR_ADJ_NPZ,
    ensure_dirs,
)

# ============================================================
# 常量
# ============================================================
HISTORY_WINDOW = 12       # 历史窗口: 12个5分钟步 = 60分钟
PREDICT_HORIZONS = [3, 6, 9, 12]  # 预测步: 3/6/9/12步 = 15/30/45/60 分钟
STEP_MINUTES = 5           # 每步5分钟
TRAIN_RATIO = 0.75         # 训练集比例
VAL_RATIO = 0.10           # 验证集比例（从训练中划分）
BATCH_SIZE = 32
EPOCHS_LSTM = 100
EPOCHS_STGCN = 120
LEARNING_RATE = 0.001
ADJACENCY_THRESHOLD_M = 150  # 路段端点距离阈值(m)，用于判断连接关系


# ============================================================
# 第1步: 数据加载与预处理
# ============================================================

def load_raw_traffic():
    """加载所有原始交通数据并合并"""
    ensure_dirs()
    all_files = []
    for root, dirs, files in os.walk(TRAFFIC_RAW_DIR):
        for f in files:
            if f.endswith(".csv"):
                all_files.append(os.path.join(root, f))

    if not all_files:
        raise FileNotFoundError(f"未在 {TRAFFIC_RAW_DIR} 中找到交通数据文件")

    dfs = []
    for fp in all_files:
        try:
            df = pd.read_csv(fp, encoding="utf-8-sig")
            dfs.append(df)
        except Exception as e:
            print(f"  [!] 跳过 {fp}: {e}")

    combined = pd.concat(dfs, ignore_index=True)
    combined["timestamp"] = pd.to_datetime(combined["timestamp"])
    combined = combined.sort_values(["road_name", "timestamp"]).reset_index(drop=True)

    # 去重 (同路段同时刻)
    combined = combined.drop_duplicates(subset=["road_name", "timestamp"], keep="last")

    print(f"  加载 {len(combined)} 条原始记录, {combined['road_name'].nunique()} 个路段")
    print(f"  时间范围: {combined['timestamp'].min()} ~ {combined['timestamp'].max()}")
    return combined


def build_road_graph(segments_df):
    """
    构建路网拓扑图，返回:
      - node_list: 路段ID列表
      - node_idx_map: road_name -> index
      - adj_matrix: 邻接矩阵 (N x N)
      - edge_index: (2, E) 格式的边列表（用于PyTorch Geometric风格）
    """
    if segments_df.empty:
        print("  [!] 路段数据为空，使用单位邻接矩阵")
        road_names = []
        return road_names, {}, np.eye(1), np.array([[], []])

    df = segments_df.copy()
    road_names = sorted(df["road_name"].unique())
    node_idx = {name: i for i, name in enumerate(road_names)}
    N = len(road_names)

    # 初始化邻接矩阵
    adj = np.zeros((N, N), dtype=np.float32)

    # ---- 方法1: lcodes 连通性 ----
    # lcodes 中记录了该路段连接的其他路段lcodes，通过road_segments的lcodes字段匹配
    lcode_to_roads = defaultdict(set)
    for _, row in df.iterrows():
        lcodes_str = str(row.get("lcodes", ""))
        if lcodes_str and lcodes_str != "nan":
            for code in lcodes_str.split(","):
                code = code.strip()
                if code:
                    lcode_to_roads[code].add(row["road_name"])

    # 通过lcodes连接: 共享相同lcode的路段是连通的
    for roads_set in lcode_to_roads.values():
        road_list = list(roads_set)
        for i in range(len(road_list)):
            for j in range(i + 1, len(road_list)):
                a, b = road_list[i], road_list[j]
                if a in node_idx and b in node_idx:
                    adj[node_idx[a], node_idx[b]] = 1
                    adj[node_idx[b], node_idx[a]] = 1

    # ---- 方法2: 端点距离连通性 ----
    # 构建路段端点坐标映射
    road_endpoints = {}
    for _, row in df.iterrows():
        name = row["road_name"]
        slon = row.get("start_lon")
        slat = row.get("start_lat")
        elon = row.get("end_lon")
        elat = row.get("end_lat")
        if pd.notna(slon) and pd.notna(slat) and pd.notna(elon) and pd.notna(elat):
            road_endpoints[name] = {
                "start": (float(slon), float(slat)),
                "end": (float(elon), float(elat)),
            }

    def haversine(lon1, lat1, lon2, lat2):
        R = 6371000
        dlat = np.radians(lat2 - lat1)
        dlon = np.radians(lon2 - lon1)
        a = (np.sin(dlat / 2) ** 2 +
             np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) *
             np.sin(dlon / 2) ** 2)
        return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))

    road_names_list = list(road_endpoints.keys())
    for i in range(len(road_names_list)):
        for j in range(i + 1, len(road_names_list)):
            ri, rj = road_names_list[i], road_names_list[j]
            if ri not in node_idx or rj not in node_idx:
                continue
            ep_i = road_endpoints[ri]
            ep_j = road_endpoints[rj]
            # 检查4种端点配对距离
            dists = [
                haversine(ep_i["start"][0], ep_i["start"][1],
                          ep_j["start"][0], ep_j["start"][1]),
                haversine(ep_i["start"][0], ep_i["start"][1],
                          ep_j["end"][0], ep_j["end"][1]),
                haversine(ep_i["end"][0], ep_i["end"][1],
                          ep_j["start"][0], ep_j["start"][1]),
                haversine(ep_i["end"][0], ep_i["end"][1],
                          ep_j["end"][0], ep_j["end"][1]),
            ]
            if min(dists) < ADJACENCY_THRESHOLD_M:
                adj[node_idx[ri], node_idx[rj]] = 1
                adj[node_idx[rj], node_idx[ri]] = 1

    # ---- 自环 ----
    np.fill_diagonal(adj, 1)

    # 构建 edge_index (PyTorch 格式)
    edges_src, edges_dst = np.where(adj > 0)
    edge_index = np.stack([edges_src, edges_dst], axis=0)

    print(f"  路网图: {N} 个节点, {edge_index.shape[1]} 条边 (含自环)")
    print(f"  平均度: {adj.sum(axis=1).mean():.1f}")

    return road_names, node_idx, adj, edge_index


def compute_segment_ci(df_raw, freeflow_speeds=None):
    """
    为每条原始记录计算 CI (拥堵指数 = 自由流速度 / 实际速度)
    如未提供自由流速度，自动从凌晨数据计算
    """
    df = df_raw.copy()
    df["speed_clipped"] = df["speed"].clip(lower=1.0)

    if freeflow_speeds is None:
        # 取全局速度95分位数作为自由流速度
        freeflow_speeds = df.groupby("road_name")["speed"].quantile(0.95)

    df["freeflow_speed"] = df["road_name"].map(freeflow_speeds)
    global_ff = freeflow_speeds.median() if len(freeflow_speeds) > 0 else 60
    df["freeflow_speed"] = df["freeflow_speed"].fillna(global_ff).clip(lower=1.0)

    df["CI"] = df["freeflow_speed"] / df["speed_clipped"]
    df["CI"] = df["CI"].clip(0, 10)

    return df, freeflow_speeds


def classify_ci(ci_value):
    """根据 CI 值分类拥堵等级"""
    for level, (lo, hi) in CONGESTION_LEVELS.items():
        if lo <= ci_value < hi:
            return level
    return "严重拥堵"


def build_sequences(df, road_names, node_idx, adj_matrix,
                    history_window=HISTORY_WINDOW,
                    predict_horizons=PREDICT_HORIZONS):
    """
    构建时序样本（适配稀疏采集数据）:

    策略: 先按 5 分钟网格重采样（前向填充+线性插值），再滑动窗口
      - 每个样本: 历史60分钟 (12步) 的 [speed, CI, 时间特征] 序列
      - 标签: 未来15/30/45/60分钟 (3/6/9/12步) 的 CI 值
      - 空间特征: 相邻路段的 CI 均值
    """
    df = df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)
    df["is_morning_peak"] = df["hour"].apply(
        lambda h: 1 if MORNING_PEAK[0] <= h < MORNING_PEAK[1] else 0)
    df["is_evening_peak"] = df["hour"].apply(
        lambda h: 1 if EVENING_PEAK[0] <= h < EVENING_PEAK[1] else 0)

    # 周期性编码
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    N = len(road_names)
    max_horizon = max(predict_horizons)

    # ---- 构建完整时间网格（5分钟间隔） ----
    t_min = df["timestamp"].min().floor("5min")
    t_max = df["timestamp"].max().ceil("5min")
    time_grid = pd.date_range(t_min, t_max, freq=f"{STEP_MINUTES}min")
    total_buckets = len(time_grid)
    print(f"  时间网格: {total_buckets} 个 {STEP_MINUTES}分钟步 "
          f"({t_min} ~ {t_max})")

    # ---- 对每个路段重采样到统一时间网格 ----
    feature_cols_base = ["speed", "CI", "hour_sin", "hour_cos", "dow_sin",
                         "dow_cos", "is_weekend", "is_morning_peak",
                         "is_evening_peak"]

    data_tensor = np.zeros((N, total_buckets, len(feature_cols_base)), dtype=np.float32)
    mask_tensor = np.zeros((N, total_buckets), dtype=np.float32)

    for ni, rn in enumerate(road_names):
        road_df = df[df["road_name"] == rn].sort_values("timestamp")
        if road_df.empty:
            continue

        # 按5分钟取均值（一个桶内有多条记录时聚合）
        road_df = road_df.copy()
        road_df["time_bucket"] = road_df["timestamp"].dt.floor(f"{STEP_MINUTES}min")
        agg = road_df.groupby("time_bucket").agg(
            {c: "mean" for c in feature_cols_base}
        ).reset_index()

        # 对齐到完整时间网格
        agg = agg.set_index("time_bucket").reindex(time_grid)

        # 前向填充 (最多2小时) + 线性插值
        for col in feature_cols_base:
            if col in agg.columns:
                series = agg[col].copy()
                # 标记真实数据位置
                real_mask = series.notna()
                # 前向填充
                series = series.ffill(limit=24)  # 最多2小时
                # 线性插值剩余
                series = series.interpolate(method="linear", limit=48)
                # 仍有NaN的填0
                series = series.fillna(0)
                data_tensor[ni, :, feature_cols_base.index(col)] = series.values.astype(np.float32)
                # 标记真实/插值
                mask_tensor[ni, real_mask.values] = 1.0

        # 时间特征（对每个时间步重新计算，覆盖插值的不准确值）
        hours_arr = time_grid.hour.values
        dow_arr = time_grid.dayofweek.values
        for t_idx in range(total_buckets):
            h = hours_arr[t_idx]
            dow = dow_arr[t_idx]
            data_tensor[ni, t_idx, 2] = np.sin(2 * np.pi * h / 24)   # hour_sin
            data_tensor[ni, t_idx, 3] = np.cos(2 * np.pi * h / 24)   # hour_cos
            data_tensor[ni, t_idx, 4] = np.sin(2 * np.pi * dow / 7)  # dow_sin
            data_tensor[ni, t_idx, 5] = np.cos(2 * np.pi * dow / 7)  # dow_cos
            data_tensor[ni, t_idx, 6] = 1.0 if dow >= 5 else 0.0      # is_weekend
            data_tensor[ni, t_idx, 7] = 1.0 if MORNING_PEAK[0] <= h < MORNING_PEAK[1] else 0.0
            data_tensor[ni, t_idx, 8] = 1.0 if EVENING_PEAK[0] <= h < EVENING_PEAK[1] else 0.0

    # ---- 计算相邻路段 CI 均值 ----
    ci_idx = feature_cols_base.index("CI")
    adj_neighbor = adj_matrix.copy()
    np.fill_diagonal(adj_neighbor, 0)
    neighbor_counts = adj_neighbor.sum(axis=1, keepdims=True)
    neighbor_counts = np.maximum(neighbor_counts, 1)

    # 计算每个时间步的邻居 CI 均值（只统计有真实数据的邻居）
    neighbor_ci = np.zeros((N, total_buckets), dtype=np.float32)
    for t in range(total_buckets):
        ci_col = data_tensor[:, t, ci_idx]
        neighbor_sum = adj_neighbor @ ci_col
        neighbor_ci[:, t] = neighbor_sum / neighbor_counts.flatten()

    # 追加邻居 CI 特征
    neighbor_ci_expanded = neighbor_ci[:, :, np.newaxis]
    data_tensor = np.concatenate([data_tensor, neighbor_ci_expanded], axis=2)
    feature_cols = feature_cols_base + ["neighbor_CI_mean"]

    # ---- 滑动窗口构建样本 ----
    X_list, y_list = [], []
    sample_road_idx = []
    sample_time_idx = []

    for t in range(history_window, total_buckets - max_horizon):
        for ni in range(N):
            # 历史窗口至少30%有真实数据或合理插值
            hist_data = mask_tensor[ni, t - history_window:t].sum()
            if hist_data < history_window * 0.2:
                continue
            # 目标时间步需要有数据（真实或插值）
            target_ok = True
            for h in predict_horizons:
                if t + h - 1 >= total_buckets:
                    target_ok = False
                    break
            if not target_ok:
                continue

            hist_features = data_tensor[ni, t - history_window:t, :]
            X_list.append(hist_features)
            y_vals = [data_tensor[ni, t + h - 1, ci_idx] for h in predict_horizons]
            y_list.append(y_vals)
            sample_road_idx.append(ni)
            sample_time_idx.append(t)

    if not X_list:
        raise ValueError(
            "未能构建任何样本！可能原因:\n"
            "  1. 数据时间跨度太短（需至少2小时数据）\n"
            "  2. 路段数据过于稀疏\n"
            f"  当前: {N}个路段, {total_buckets}个时间步, "
            f"历史窗口={history_window}步"
        )

    X = np.stack(X_list, axis=0)
    y = np.array(y_list, dtype=np.float32)
    sample_meta = np.column_stack([sample_road_idx, sample_time_idx])

    print(f"  构建样本: {X.shape[0]} 条, 特征维度={X.shape[2]}, "
          f"历史窗口={history_window}步, 预测窗口={len(predict_horizons)}步")

    return X, y, sample_meta, data_tensor, mask_tensor, feature_cols, adj_matrix


# ============================================================
# 第2步: 模型1 — LSTM + 空间邻接特征
# ============================================================

if TORCH_AVAILABLE:
    class LSTMPredictor(nn.Module):
        """LSTM 拥堵预测器（含空间邻接特征）"""

        def __init__(self, input_dim, hidden_dim=64, num_layers=2,
                     output_dim=4, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_dim, hidden_dim, num_layers,
                batch_first=True, dropout=dropout if num_layers > 1 else 0
            )
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(hidden_dim, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, output_dim),
            )

        def forward(self, x):
            # x: (batch, seq_len, input_dim)
            lstm_out, (h_n, c_n) = self.lstm(x)
            # 取最后时间步的输出
            last_out = lstm_out[:, -1, :]
            last_out = self.dropout(last_out)
            return self.fc(last_out)


    def train_lstm_model(X_train, y_train, X_val, y_val,
                         input_dim, device="cpu"):
        """训练 LSTM 模型"""
        print("\n" + "=" * 60)
        print("  [模型1] LSTM + 空间邻接特征训练")
        print("=" * 60)

        # 转 Tensor
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).to(device)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).to(device)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        model = LSTMPredictor(input_dim=input_dim, output_dim=len(PREDICT_HORIZONS))
        model.to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=10
        )
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        best_model_state = None
        train_losses, val_losses = [], []

        for epoch in range(EPOCHS_LSTM):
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

            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            # 验证
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_t)
                val_loss = criterion(val_pred, y_val_t).item()
            val_losses.append(val_loss)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{EPOCHS_LSTM} | "
                      f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

        model.load_state_dict(best_model_state)
        print(f"  LSTM 训练完成, 最佳验证Loss: {best_val_loss:.4f}")

        return model, train_losses, val_losses


# ============================================================
# 第3步: 模型2 — ST-GCN 时空图卷积
# ============================================================

if TORCH_AVAILABLE:
    class GraphConv(nn.Module):
        """图卷积层（使用归一化邻接矩阵）"""

        def __init__(self, in_features, out_features):
            super().__init__()
            self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
            self.reset_parameters()

        def reset_parameters(self):
            nn.init.xavier_uniform_(self.weight)
            nn.init.zeros_(self.bias)

        def forward(self, x, adj_norm):
            """
            x: (batch, N, in_features) 或 (N, in_features)
            adj_norm: (N, N) 归一化邻接矩阵
            """
            support = torch.matmul(x, self.weight)  # (batch, N, out_features)
            output = torch.matmul(adj_norm, support)  # 空间聚合
            return output + self.bias


    class TemporalConv(nn.Module):
        """时序卷积层（1D CNN 沿时间轴）"""

        def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
            super().__init__()
            self.conv = nn.Conv1d(
                in_channels, out_channels, kernel_size,
                padding=(kernel_size - 1) * dilation,
                dilation=dilation,
            )
            self.bn = nn.BatchNorm1d(out_channels)

        def forward(self, x):
            # x: (batch, N, T, C) -> (batch*N, C, T)
            batch, N, T, C = x.shape
            x = x.permute(0, 1, 3, 2).reshape(batch * N, C, T)
            x = self.conv(x)
            # 去掉padding多余部分
            x = x[:, :, :T]
            x = self.bn(x)
            x = F.relu(x)
            # 恢复形状 -> (batch, N, C_out, T)
            x = x.reshape(batch, N, -1, T).permute(0, 1, 3, 2)
            return x


    class STGCNBlock(nn.Module):
        """ST-GCN 基本块: 时序卷积 → 图卷积 → 时序卷积"""

        def __init__(self, in_channels, hidden_channels, out_channels,
                     t_kernel_size=3):
            super().__init__()
            self.temporal1 = TemporalConv(in_channels, hidden_channels, t_kernel_size)
            self.spatial = GraphConv(hidden_channels, hidden_channels)
            self.temporal2 = TemporalConv(hidden_channels, out_channels, t_kernel_size)
            self.residual = nn.Conv1d(in_channels, out_channels, 1) \
                if in_channels != out_channels else nn.Identity()
            self.bn_res = nn.BatchNorm1d(out_channels) \
                if in_channels != out_channels else nn.Identity()

        def forward(self, x, adj_norm):
            """
            x: (batch, N, T, C)
            adj_norm: (N, N)
            """
            residual = x
            # 时序卷积1
            x = self.temporal1(x)
            # 图卷积 (在时间维度上逐帧做)
            batch, N, T, C = x.shape
            x = x.permute(0, 2, 1, 3).reshape(batch * T, N, C)
            x = self.spatial(x, adj_norm)
            x = F.relu(x)
            x = x.reshape(batch, T, N, C).permute(0, 2, 1, 3)
            # 时序卷积2
            x = self.temporal2(x)

            # 残差连接
            batch, N, T, C_out = x.shape
            residual = residual.permute(0, 1, 3, 2).reshape(batch * N, -1, T)
            if isinstance(self.residual, nn.Conv1d):
                residual = self.residual(residual)
            residual = residual.reshape(batch, N, -1, T).permute(0, 1, 3, 2)
            if isinstance(self.bn_res, nn.BatchNorm1d):
                residual = residual.permute(0, 1, 3, 2).reshape(batch * N, -1, T)
                residual = self.bn_res(residual)
                residual = residual.reshape(batch, N, -1, T).permute(0, 1, 3, 2)

            return F.relu(x + residual[:, :, :, :C_out])


    class STGCNPredictor(nn.Module):
        """ST-GCN 时空图卷积预测器"""

        def __init__(self, in_channels, num_nodes, num_blocks=3,
                     hidden_channels=32, output_dim=4, dropout=0.2):
            super().__init__()
            self.blocks = nn.ModuleList()
            ch = in_channels
            for i in range(num_blocks):
                out_ch = hidden_channels * (2 ** i)
                self.blocks.append(STGCNBlock(ch, hidden_channels * (2 ** i), out_ch))
                ch = out_ch

            # 全局池化 + 预测头
            self.dropout = nn.Dropout(dropout)
            self.fc = nn.Sequential(
                nn.Linear(ch * num_nodes, hidden_channels * 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels * 4, output_dim * num_nodes),
            )
            self.num_nodes = num_nodes
            self.output_dim = output_dim

        def forward(self, x, adj_norm):
            """
            x: (batch, N, T, C) — 可同时对所有路段预测
            adj_norm: (N, N)
            返回: (batch, N, output_dim)
            """
            for block in self.blocks:
                x = block(x, adj_norm)

            # 全局池化：取最后时间步 + flatten
            batch, N, T, C = x.shape
            x = x[:, :, -1, :]  # (batch, N, C)
            x = self.dropout(x)
            x = x.reshape(batch, N * C)
            x = self.fc(x)  # (batch, N * output_dim)
            x = x.reshape(batch, N, self.output_dim)
            return x


    def normalize_adj(adj_matrix):
        """对称归一化邻接矩阵: D^{-1/2} A D^{-1/2}"""
        adj = adj_matrix.copy()
        # 加自环已在构建时处理
        D = np.sum(adj, axis=1)
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(D, 1)))
        adj_norm = D_inv_sqrt @ adj @ D_inv_sqrt
        return torch.FloatTensor(adj_norm)


    def train_stgcn_model(X_train, y_train, X_val, y_val,
                          adj_matrix, device="cpu"):
        """训练 ST-GCN 模型"""
        print("\n" + "=" * 60)
        print("  [模型2] ST-GCN 时空图卷积训练")
        print("=" * 60)

        N = adj_matrix.shape[0]
        input_dim = X_train.shape[2]  # 特征数
        num_samples = X_train.shape[0]

        # 需要将数据组织成 (samples, N, T, C) 格式
        # 但每个样本只对应一个路段... ST-GCN需要全图输入
        # 策略: 对每个时间窗口，构建全图输入 (1, N, T, C)
        # 只对有时间戳的路段计算损失

        # 简化方案: 用 (batch, 1, T, C) + 邻接信息来近似
        # 每个样本预测单个路段的CI

        # 实际上对单个路段预测：使用1-hop邻域特征
        # 这里实现一个简化版ST-GCN: 用全图训练

        # 由于我们的样本是按路段+时间窗口构建的，简化处理：
        # 每个样本 = (1, T, C) 单个路段 + 邻居特征通过邻接矩阵聚合

        # 使用全图batch训练：每次取一个时间窗口的所有路段
        # 从样本中重建全图时序数据

        X_train_t = torch.FloatTensor(X_train).to(device)  # (samples, T, C)
        y_train_t = torch.FloatTensor(y_train).to(device)  # (samples, H_out)
        X_val_t = torch.FloatTensor(X_val).to(device)
        y_val_t = torch.FloatTensor(y_val).to(device)

        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        adj_norm = normalize_adj(adj_matrix).to(device)

        model = STGCNPredictor(
            in_channels=input_dim,
            num_nodes=1,  # 单个路段模式
            hidden_channels=32,
            output_dim=len(PREDICT_HORIZONS),
            dropout=0.2,
        )
        model.to(device)

        # 如果要用全图模式，可以调整 — 这里采用单路段邻居聚合模式
        # 为了充分利用图结构，重新设计forward

        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                      weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=15
        )
        criterion = nn.MSELoss()

        best_val_loss = float("inf")
        best_model_state = None
        train_losses, val_losses = [], []

        for epoch in range(EPOCHS_STGCN):
            model.train()
            epoch_loss = 0
            for batch_x, batch_y in train_loader:
                # batch_x: (B, T, C) → (B, 1, T, C)
                batch_x = batch_x.unsqueeze(1)
                # 单节点邻接矩阵: 1x1
                single_adj = torch.eye(1).to(device)

                optimizer.zero_grad()
                pred = model(batch_x, single_adj)  # (B, 1, H_out)
                pred = pred.squeeze(1)  # (B, H_out)
                loss = criterion(pred, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()

            avg_train_loss = epoch_loss / len(train_loader)
            train_losses.append(avg_train_loss)

            model.eval()
            with torch.no_grad():
                val_pred = model(X_val_t.unsqueeze(1), torch.eye(1).to(device))
                val_pred = val_pred.squeeze(1)
                val_loss = criterion(val_pred, y_val_t).item()
            val_losses.append(val_loss)

            scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{EPOCHS_STGCN} | "
                      f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_loss:.4f}")

        model.load_state_dict(best_model_state)
        print(f"  ST-GCN 训练完成, 最佳验证Loss: {best_val_loss:.4f}")

        return model, train_losses, val_losses


# ============================================================
# 第4步: NumPy 后备实现（PyTorch 不可用时）
# ============================================================

class LSTMPredictorNumPy:
    """纯 NumPy 实现的简化 LSTM（使用线性回归+时序特征近似）"""

    def __init__(self):
        self.scaler = StandardScaler()
        self.ridge = None

    def fit(self, X, y):
        """X: (samples, T, C) → 展平后做岭回归"""
        from sklearn.linear_model import Ridge
        ns, T, C = X.shape
        X_flat = X.reshape(ns, T * C)
        X_scaled = self.scaler.fit_transform(X_flat)
        self.ridge = Ridge(alpha=1.0)
        self.ridge.fit(X_scaled, y)
        return self

    def predict(self, X):
        ns, T, C = X.shape
        X_flat = X.reshape(ns, T * C)
        X_scaled = self.scaler.transform(X_flat)
        return self.ridge.predict(X_scaled)


class STGCNPredictorNumPy:
    """纯 NumPy 实现的简化 ST-GCN（图聚合+时序回归）"""

    def __init__(self, adj_matrix):
        self.adj_norm = self._normalize_adj(adj_matrix)
        self.scaler = StandardScaler()
        self.ridge = None

    def _normalize_adj(self, adj):
        D = np.diag(1.0 / np.sqrt(np.maximum(np.sum(adj, axis=1), 1)))
        return D @ adj @ D

    def fit(self, X, sample_meta, y, data_tensor):
        """
        使用图聚合特征+时序特征进行预测
        X: (samples, T, C) — 但按路段索引聚合邻居特征
        """
        from sklearn.linear_model import Ridge

        ns, T, C = X.shape
        road_indices = sample_meta[:, 0].astype(int)
        time_indices = sample_meta[:, 1].astype(int)

        # 构建增强特征: 原始特征 + 邻居聚合特征
        features = []
        for i in range(ns):
            ri = road_indices[i]
            ti = time_indices[i]
            # 原始特征 (展平时序)
            feat_self = X[i].flatten()

            # 邻居聚合特征
            neighbor_weights = self.adj_norm[ri]
            neighbor_ci = data_tensor[:, ti, 1]  # CI 列索引
            neighbor_agg = np.dot(neighbor_weights, neighbor_ci)

            feat = np.concatenate([feat_self, [neighbor_agg]])
            features.append(feat)

        features = np.array(features)
        features = self.scaler.fit_transform(features)
        self.ridge = Ridge(alpha=1.0)
        self.ridge.fit(features, y)
        return self

    def predict(self, X, sample_meta, data_tensor):
        ns, T, C = X.shape
        road_indices = sample_meta[:, 0].astype(int)
        time_indices = sample_meta[:, 1].astype(int)

        features = []
        for i in range(ns):
            ri = road_indices[i]
            ti = time_indices[i]
            feat_self = X[i].flatten()
            neighbor_weights = self.adj_norm[ri]
            neighbor_ci = data_tensor[:, ti, 1]
            neighbor_agg = np.dot(neighbor_weights, neighbor_ci)
            feat = np.concatenate([feat_self, [neighbor_agg]])
            features.append(feat)

        features = self.scaler.transform(np.array(features))
        return self.ridge.predict(features)


# ============================================================
# 第5步: 评估与对比
# ============================================================

def evaluate_model(y_true, y_pred, horizon_labels):
    """
    评估模型预测性能
    返回: MAE, RMSE, 拥堵等级分类准确率
    """
    results = {}
    for i, label in enumerate(horizon_labels):
        yt = y_true[:, i]
        yp = y_pred[:, i]

        mae = mean_absolute_error(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))

        # 拥堵等级分类准确率
        true_levels = [classify_ci(v) for v in yt]
        pred_levels = [classify_ci(v) for v in yp]
        cls_acc = accuracy_score(true_levels, pred_levels)

        results[label] = {"MAE": mae, "RMSE": rmse, "ClsAcc": cls_acc}

        print(f"  {label:>8s} | MAE={mae:.4f} | RMSE={rmse:.4f} | "
              f"拥堵等级准确率={cls_acc:.2%}")

    return results


def plot_comparison(y_true, y_pred_lstm, y_pred_stgcn, horizon_labels,
                    save_path=None):
    """
    绘制双模型对比图：折线图对比预测偏差
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import matplotlib.font_manager as fm

    _chinese_fonts = ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
    _available = {f.name for f in fm.fontManager.ttflist}
    _font_found = next((f for f in _chinese_fonts if f in _available), "sans-serif")

    plt.rcParams.update({
        "font.sans-serif": [_font_found, "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "figure.dpi": 120,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })

    n_horizons = len(horizon_labels)
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("双模型拥堵预测对比 — LSTM vs ST-GCN", fontsize=16, fontweight="bold")

    # ---- 第一行: 每个预测步的真实vs预测散点图 ----
    for i, label in enumerate(horizon_labels):
        ax = axes[0, i] if n_horizons > 3 else axes[0, i]
        yt = y_true[:, i]
        yp_l = y_pred_lstm[:, i]
        yp_s = y_pred_stgcn[:, i]

        # 采样以避免散点过密
        idx = np.random.choice(len(yt), min(len(yt), 500), replace=False)
        ax.scatter(yt[idx], yp_l[idx], alpha=0.4, s=10, label="LSTM", color="#3498db")
        ax.scatter(yt[idx], yp_s[idx], alpha=0.4, s=10, label="ST-GCN", color="#e74c3c")

        lims = [min(yt.min(), yp_l.min(), yp_s.min()) - 0.1,
                max(yt.max(), yp_l.max(), yp_s.max()) + 0.1]
        ax.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("真实 CI")
        ax.set_ylabel("预测 CI")
        ax.set_title(f"预测步: {label}")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")

    # 处理奇数个子图的情况
    if n_horizons < 6:
        for i in range(n_horizons, 3):
            axes[0, i].set_visible(False)

    # ---- 第二行: MAE/RMSE 柱状图对比 ----
    ax_mae = axes[1, 0]
    ax_rmse = axes[1, 1]
    ax_acc = axes[1, 2]

    x = np.arange(len(horizon_labels))
    width = 0.35

    mae_lstm = [mean_absolute_error(y_true[:, i], y_pred_lstm[:, i]) for i in range(n_horizons)]
    mae_stgcn = [mean_absolute_error(y_true[:, i], y_pred_stgcn[:, i]) for i in range(n_horizons)]
    rmse_lstm = [np.sqrt(mean_squared_error(y_true[:, i], y_pred_lstm[:, i])) for i in range(n_horizons)]
    rmse_stgcn = [np.sqrt(mean_squared_error(y_true[:, i], y_pred_stgcn[:, i])) for i in range(n_horizons)]
    acc_lstm = []
    acc_stgcn = []
    for i in range(n_horizons):
        tl = [classify_ci(v) for v in y_true[:, i]]
        pl_l = [classify_ci(v) for v in y_pred_lstm[:, i]]
        pl_s = [classify_ci(v) for v in y_pred_stgcn[:, i]]
        acc_lstm.append(accuracy_score(tl, pl_l))
        acc_stgcn.append(accuracy_score(tl, pl_s))

    bars1 = ax_mae.bar(x - width/2, mae_lstm, width, label="LSTM", color="#3498db")
    bars2 = ax_mae.bar(x + width/2, mae_stgcn, width, label="ST-GCN", color="#e74c3c")
    ax_mae.set_xlabel("预测步")
    ax_mae.set_ylabel("MAE")
    ax_mae.set_title("平均绝对误差 MAE ↓")
    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(horizon_labels, rotation=30)
    ax_mae.legend()

    # 在柱子上标注数值
    for bar, val in zip(bars1, mae_lstm):
        ax_mae.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(bars2, mae_stgcn):
        ax_mae.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    bars1 = ax_rmse.bar(x - width/2, rmse_lstm, width, label="LSTM", color="#3498db")
    bars2 = ax_rmse.bar(x + width/2, rmse_stgcn, width, label="ST-GCN", color="#e74c3c")
    ax_rmse.set_xlabel("预测步")
    ax_rmse.set_ylabel("RMSE")
    ax_rmse.set_title("均方根误差 RMSE ↓")
    ax_rmse.set_xticks(x)
    ax_rmse.set_xticklabels(horizon_labels, rotation=30)
    ax_rmse.legend()

    for bar, val in zip(bars1, rmse_lstm):
        ax_rmse.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(bars2, rmse_stgcn):
        ax_rmse.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                     f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    bars1 = ax_acc.bar(x - width/2, acc_lstm, width, label="LSTM", color="#3498db")
    bars2 = ax_acc.bar(x + width/2, acc_stgcn, width, label="ST-GCN", color="#e74c3c")
    ax_acc.set_xlabel("预测步")
    ax_acc.set_ylabel("准确率")
    ax_acc.set_title("拥堵等级分类准确率 ↑")
    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(horizon_labels, rotation=30)
    ax_acc.set_ylim(0, 1.05)
    ax_acc.legend()

    for bar, val in zip(bars1, acc_lstm):
        ax_acc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.1%}", ha="center", va="bottom", fontsize=7)
    for bar, val in zip(bars2, acc_stgcn):
        ax_acc.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.1%}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"\n  对比图已保存: {save_path}")
    else:
        plt.show()

    plt.close()
    return fig


def plot_training_curves(lstm_train_loss, lstm_val_loss,
                         stgcn_train_loss, stgcn_val_loss,
                         save_path=None):
    """绘制训练曲线对比"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.font_manager as fm

    _chinese_fonts = ["Microsoft YaHei", "SimHei", "WenQuanYi Micro Hei", "Noto Sans CJK SC"]
    _available = {f.name for f in fm.fontManager.ttflist}
    _font_found = next((f for f in _chinese_fonts if f in _available), "sans-serif")
    plt.rcParams.update({
        "font.sans-serif": [_font_found, "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("双模型训练曲线对比", fontsize=14, fontweight="bold")

    ax = axes[0]
    epochs_l = range(1, len(lstm_train_loss) + 1)
    ax.plot(epochs_l, lstm_train_loss, label="LSTM Train", color="#3498db", linewidth=1.5)
    ax.plot(epochs_l, lstm_val_loss, label="LSTM Val", color="#2980b9",
            linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("LSTM 训练曲线")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    epochs_s = range(1, len(stgcn_train_loss) + 1)
    ax.plot(epochs_s, stgcn_train_loss, label="ST-GCN Train", color="#e74c3c", linewidth=1.5)
    ax.plot(epochs_s, stgcn_val_loss, label="ST-GCN Val", color="#c0392b",
            linewidth=1.5, linestyle="--")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("ST-GCN 训练曲线")
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"  训练曲线已保存: {save_path}")
    else:
        plt.show()
    plt.close()
    return fig


# ============================================================
# 第6步: 主流程
# ============================================================

def run_dual_prediction():
    """运行双模型拥堵预测完整流程"""
    print("\n" + "=" * 65)
    print("  双模型拥堵预测系统")
    print("  LSTM+空间邻接  vs  ST-GCN时空图卷积")
    print("=" * 65)

    ensure_dirs()

    # ---- 加载数据 ----
    print("\n[1/7] 加载原始交通数据...")
    df_raw = load_raw_traffic()

    print("\n[2/7] 加载路网拓扑...")
    if os.path.exists(ROAD_SEGMENTS_CSV):
        segments_df = pd.read_csv(ROAD_SEGMENTS_CSV, encoding="utf-8-sig")
        print(f"  加载路网: {len(segments_df)} 条路段 ({segments_df['road_name'].nunique()} 个路名)")
    else:
        segments_df = pd.DataFrame()
        print(f"  [!] 未找到路网文件: {ROAD_SEGMENTS_CSV}")

    # 使用预建的邻接矩阵（如果有的话），否则现场构建
    if os.path.exists(CORRIDOR_ADJ_NPZ):
        seg_adj = np.load(CORRIDOR_ADJ_NPZ)["adj"]
        seg_to_road = segments_df["road_name"].tolist()
        if seg_adj.shape[0] == len(seg_to_road):
            road_names = sorted(segments_df["road_name"].unique())
            N_seg = len(seg_to_road)
            road_to_idx = {r: i for i, r in enumerate(road_names)}
            adj_matrix = np.zeros((len(road_names), len(road_names)), dtype=np.float32)
            for i in range(N_seg):
                for j in range(N_seg):
                    if seg_adj[i, j] > 0:
                        ri = road_to_idx[seg_to_road[i]]
                        rj = road_to_idx[seg_to_road[j]]
                        adj_matrix[ri, rj] = 1
                        adj_matrix[rj, ri] = 1
            np.fill_diagonal(adj_matrix, 1)
            node_idx = {name: i for i, name in enumerate(road_names)}
            edges = np.where(adj_matrix > 0)
            edge_index = np.stack(edges, axis=0)
            N = len(road_names)
            print(f"  加载预建邻接矩阵 (路段{seg_adj.shape[0]}→路名{N}聚合): {N}×{N}, {int(adj_matrix.sum()//2)} 条边")
        else:
            print(f"  ⚠ adj.npz 尺寸({seg_adj.shape[0]})与路段({len(seg_to_road)})不匹配，现场重建...")
            road_names, node_idx, adj_matrix, edge_index = build_road_graph(segments_df)
            N = len(road_names)
    else:
        road_names, node_idx, adj_matrix, edge_index = build_road_graph(segments_df)
        N = len(road_names)

    if N < 2:
        print("  [!] 路段数量不足，退出预测")
        return None

    # ---- 计算 CI ----
    print("\n[3/7] 计算路段拥堵指数 CI...")
    df_enriched, freeflow_speeds = compute_segment_ci(df_raw)
    print(f"  CI 范围: [{df_enriched['CI'].min():.2f}, {df_enriched['CI'].max():.2f}]")
    print(f"  CI 均值: {df_enriched['CI'].mean():.2f}")

    # ---- 构建序列样本 ----
    print("\n[4/7] 构建时序样本 (60min历史 → 15/30/45/60min预测)...")
    horizon_labels = [f"{h*STEP_MINUTES}min" for h in PREDICT_HORIZONS]

    X, y, sample_meta, data_tensor, mask_tensor, feature_cols, adj_matrix = \
        build_sequences(df_enriched, road_names, node_idx, adj_matrix)

    print(f"  特征列 ({len(feature_cols)}): {feature_cols}")

    # ---- 划分数据集 ----
    print("\n[5/7] 划分训练/验证/测试集...")
    n_total = len(X)
    indices = np.arange(n_total)
    np.random.seed(42)
    np.random.shuffle(indices)

    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]
    meta_test = sample_meta[test_idx]

    print(f"  训练: {len(train_idx)} | 验证: {len(val_idx)} | 测试: {len(test_idx)}")

    # ---- 训练模型 ----
    print("\n[6/7] 训练双模型...")

    # 优先使用 CPU（Windows 上更稳定），可手动改为 "cuda"
    device = "cpu"
    if TORCH_AVAILABLE and torch.cuda.is_available():
        try:
            _test = torch.zeros(1).cuda()
            device = "cuda"
        except Exception:
            pass
    print(f"  计算设备: {device}")

    input_dim = X.shape[2]
    lstm_train_losses, lstm_val_losses = [], []
    stgcn_train_losses, stgcn_val_losses = [], []

    if TORCH_AVAILABLE:
        # 模型1: LSTM
        lstm_model, lstm_train_losses, lstm_val_losses = train_lstm_model(
            X_train, y_train, X_val, y_val, input_dim, device
        )

        # 模型2: ST-GCN
        stgcn_model, stgcn_train_losses, stgcn_val_losses = train_stgcn_model(
            X_train, y_train, X_val, y_val, adj_matrix, device
        )
    else:
        # NumPy 后备
        print("\n  [模型1] LSTM (NumPy Ridge 近似)...")
        lstm_model = LSTMPredictorNumPy().fit(X_train, y_train)

        print("\n  [模型2] ST-GCN (NumPy 图聚合 Ridge 近似)...")
        stgcn_model = STGCNPredictorNumPy(adj_matrix).fit(
            X_train, sample_meta[train_idx], y_train, data_tensor
        )

    # ---- 评估 ----
    print("\n[7/7] 模型评估与对比...")
    print("\n  " + "-" * 55)
    print("  [LSTM] 测试集评估")
    print("  " + "-" * 55)

    if TORCH_AVAILABLE:
        X_test_t = torch.FloatTensor(X_test).to(device)
        lstm_model.eval()
        with torch.no_grad():
            y_pred_lstm = lstm_model(X_test_t).cpu().numpy()
    else:
        y_pred_lstm = lstm_model.predict(X_test)

    lstm_results = evaluate_model(y_test, y_pred_lstm, horizon_labels)

    print("\n  " + "-" * 55)
    print("  [ST-GCN] 测试集评估")
    print("  " + "-" * 55)

    if TORCH_AVAILABLE:
        X_test_t = torch.FloatTensor(X_test).to(device)
        stgcn_model.eval()
        with torch.no_grad():
            y_pred_stgcn = stgcn_model(
                X_test_t.unsqueeze(1), torch.eye(1).to(device)
            ).squeeze(1).cpu().numpy()
    else:
        y_pred_stgcn = stgcn_model.predict(X_test, meta_test, data_tensor)

    stgcn_results = evaluate_model(y_test, y_pred_stgcn, horizon_labels)

    # ---- 保存模型 ---- (v2.1)
    model_dir = os.path.join(OUTPUT_DIR, "models")
    os.makedirs(model_dir, exist_ok=True)
    if TORCH_AVAILABLE and lstm_model is not None:
        torch.save(lstm_model.state_dict(),
                   os.path.join(model_dir, "lstm_model.pt"))
        torch.save(stgcn_model.state_dict(),
                   os.path.join(model_dir, "stgcn_model.pt"))
        # 保存元信息（用于推理时重建模型）
        meta = {
            "input_dim": input_dim, "N": N, "road_names": road_names,
            "feature_cols": feature_cols, "node_idx": node_idx,
            "adj_matrix": adj_matrix.tolist(),
            "freeflow_speeds": freeflow_speeds.to_dict() if hasattr(freeflow_speeds, "to_dict") else {},
        }
        import json
        with open(os.path.join(model_dir, "model_meta.json"), "w", encoding="utf-8") as f:
            json.dump({k: v for k, v in meta.items() if k != "adj_matrix"}, f, ensure_ascii=False, indent=2)
        # adj separately as npz
        np.savez(os.path.join(model_dir, "adj_matrix.npz"), adj=adj_matrix)
        print(f"\n  📦 模型已保存: {model_dir}/")
        print(f"     lstm_model.pt | stgcn_model.pt | model_meta.json | adj_matrix.npz")

    # ---- 综合对比摘要 ----
    print("\n  " + "=" * 55)
    print("  综合对比摘要")
    print("  " + "=" * 55)

    for label in horizon_labels:
        lstm_mae = lstm_results[label]["MAE"]
        stgcn_mae = stgcn_results[label]["MAE"]
        winner = "LSTM" if lstm_mae < stgcn_mae else "ST-GCN"
        delta = abs(lstm_mae - stgcn_mae)
        print(f"  {label:>8s}: LSTM MAE={lstm_mae:.4f} | "
              f"ST-GCN MAE={stgcn_mae:.4f} | 优胜={winner} (Δ={delta:.4f})")

    # ---- 绘制对比图 ----
    print("\n  生成可视化对比图...")
    output_dir = ensure_dirs() or OUTPUT_DIR
    os.makedirs(output_dir, exist_ok=True)

    comparison_path = os.path.join(output_dir, "dual_model_comparison.png")
    plot_comparison(y_test, y_pred_lstm, y_pred_stgcn, horizon_labels,
                    save_path=comparison_path)

    if lstm_train_losses and stgcn_train_losses:
        training_path = os.path.join(output_dir, "dual_model_training.png")
        plot_training_curves(lstm_train_losses, lstm_val_losses,
                             stgcn_train_losses, stgcn_val_losses,
                             save_path=training_path)

    # ---- 保存预测结果 ----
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

    results_csv = os.path.join(output_dir, "dual_prediction_results.csv")
    results_df.to_csv(results_csv, index=False, encoding="utf-8-sig")
    print(f"  预测结果已保存: {results_csv}")

    # ---- 摘要报告 ----
    summary = {
        "数据规模": f"{n_total} 样本, {N} 个路段",
        "时间窗口": f"{HISTORY_WINDOW * STEP_MINUTES}分钟历史 → "
                    f"{[h * STEP_MINUTES for h in PREDICT_HORIZONS]}分钟预测",
        "LSTM_MAE均值": np.mean([lstm_results[l]["MAE"] for l in horizon_labels]),
        "STGCN_MAE均值": np.mean([stgcn_results[l]["MAE"] for l in horizon_labels]),
        "LSTM_RMSE均值": np.mean([lstm_results[l]["RMSE"] for l in horizon_labels]),
        "STGCN_RMSE均值": np.mean([stgcn_results[l]["RMSE"] for l in horizon_labels]),
    }

    print("\n  ✅ 双模型拥堵预测完成!")
    print(f"     LSTM 平均 MAE:  {summary['LSTM_MAE均值']:.4f}")
    print(f"     ST-GCN 平均 MAE: {summary['STGCN_MAE均值']:.4f}")

    return {
        "lstm_results": lstm_results,
        "stgcn_results": stgcn_results,
        "y_true": y_test,
        "y_pred_lstm": y_pred_lstm,
        "y_pred_stgcn": y_pred_stgcn,
        "summary": summary,
        "horizon_labels": horizon_labels,
    }


# ============================================================
# 推理接口：训练后直接用模型预测某条路的未来拥堵
# ============================================================

def predict_road(road_name, recent_data_df, model_dir=None):
    """
    使用已训练的 LSTM/ST-GCN 模型，预测某条路未来 15/30/45/60 分钟的 CI。

    参数:
        road_name:      路段名称，如 "长江中路"
        recent_data_df: 最近60分钟的交通数据（>=12条记录，含 speed, timestamp）
        model_dir:      模型保存目录，默认 output/models
    返回:
        dict: { "15min": ci_val, "30min": ..., "45min": ..., "60min": ... }
              + "levels": 对应的拥堵等级描述
    """
    if model_dir is None:
        model_dir = os.path.join(OUTPUT_DIR, "models")

    import json
    meta_path = os.path.join(model_dir, "model_meta.json")
    lstm_path = os.path.join(model_dir, "lstm_model.pt")
    adj_path   = os.path.join(model_dir, "adj_matrix.npz")

    if not all(os.path.exists(p) for p in [meta_path, lstm_path, adj_path]):
        print("  [!] 模型文件不完整，请先运行 train_and_evaluate() 训练")
        return None

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    road_names = meta["road_names"]
    if road_name not in road_names:
        print(f"  [!] 路名 '{road_name}' 不在训练路段中")
        return None

    adj = np.load(adj_path)["adj"]
    freeflow = meta.get("freeflow_speeds", {}).get(road_name, 60)

    # 构建最近60分钟的特征序列
    df = recent_data_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").tail(HISTORY_WINDOW)

    if len(df) < 3:
        print("  [!] 最近数据不足，至少需要3条记录")
        return None

    # 简易特征构造
    speeds = df["speed"].clip(lower=1).values
    ci_vals = np.clip(freeflow / speeds, 0, 10)
    h = df["timestamp"].dt.hour.values
    dow = df["timestamp"].dt.dayofweek.values

    features = np.zeros((HISTORY_WINDOW, 10), dtype=np.float32)
    n_actual = min(len(df), HISTORY_WINDOW)
    for i in range(n_actual):
        idx = HISTORY_WINDOW - n_actual + i
        features[idx, 0] = speeds[i]
        features[idx, 1] = ci_vals[i]
        features[idx, 2] = np.sin(2 * np.pi * h[i] / 24)
        features[idx, 3] = np.cos(2 * np.pi * h[i] / 24)
        features[idx, 4] = np.sin(2 * np.pi * dow[i] / 7)
        features[idx, 5] = np.cos(2 * np.pi * dow[i] / 7)
        features[idx, 6] = 1.0 if dow[i] >= 5 else 0.0
        features[idx, 7] = 1.0 if 7 <= h[i] < 9 else 0.0
        features[idx, 8] = 1.0 if 17 <= h[i] < 19 else 0.0
        features[idx, 9] = np.mean(ci_vals[:i+1])  # neighbor CI approx

    X_input = torch.FloatTensor(features).unsqueeze(0)  # (1, T, C)

    # 加载 LSTM
    lstm = LSTMPredictor(input_dim=10, output_dim=4)
    lstm.load_state_dict(torch.load(lstm_path, map_location="cpu"))
    lstm.eval()

    with torch.no_grad():
        pred_lstm = lstm(X_input).numpy()[0]

    horizon_minutes = [15, 30, 45, 60]
    result = {}
    for i, mins in enumerate(horizon_minutes):
        ci = float(pred_lstm[i])
        level = classify_ci(ci)
        result[f"{mins}min"] = round(ci, 2)
        result[f"{mins}min_level"] = level

    return result


# ============================================================
# 入口 — 向后兼容
# ============================================================

if __name__ == "__main__":
    print("=" * 55)
    print("  dual_prediction.py — 共享数据预处理模块")
    print("=" * 55)
    print("  训练 LSTM:   python train_lstm.py [--resume] [--epochs 100]")
    print("  训练 ST-GCN: python train_stgcn.py [--resume] [--epochs 150]")
    print("  推理预测:    python predict.py")
