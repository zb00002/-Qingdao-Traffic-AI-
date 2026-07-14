"""
构建石油大学→五四广场 走廊路网的邻接矩阵 A
基于 road_network.py 采集的路段矢量数据
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import math
import numpy as np
import pandas as pd
from config import ensure_dirs, ROAD_NETWORK_DIR, ROAD_SEGMENTS_CSV


# ============================================================
# 参数
# ============================================================
SEGMENTS_CSV = ROAD_SEGMENTS_CSV
ADJ_THRESHOLD_M = 150       # 端点距离阈值 (m)，同 dual_prediction 配置
OUTPUT_NPZ = f"{ROAD_NETWORK_DIR}/adj_corridor.npz"
OUTPUT_CSV = f"{ROAD_NETWORK_DIR}/adj_corridor.csv"
OUTPUT_LEGEND = f"{ROAD_NETWORK_DIR}/adj_corridor_legend.csv"


def haversine(lon1, lat1, lon2, lat2):
    """球面距离 (m)"""
    R = 6371000
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def build_adjacency(seg_df, threshold=150):
    """
    根据路段端点距离构建邻接矩阵。

    规则: 若路段 i 的端点与路段 j 的端点距离 < threshold 米，则 A[i][j] = 1
    （无向图: A 为对称矩阵）

    返回: 邻接矩阵 (N×N numpy array)
    """
    N = len(seg_df)
    A = np.zeros((N, N), dtype=np.int8)

    coords = []
    for idx in range(N):
        slon = seg_df.iloc[idx]["start_lon"]
        slat = seg_df.iloc[idx]["start_lat"]
        elon = seg_df.iloc[idx]["end_lon"]
        elat = seg_df.iloc[idx]["end_lat"]
        coords.append((slon, slat, elon, elat))

    edge_count = 0
    for i in range(N):
        si_lon, si_lat, ei_lon, ei_lat = coords[i]
        for j in range(i + 1, N):
            sj_lon, sj_lat, ej_lon, ej_lat = coords[j]

            # 检查四种端点组合
            d1 = haversine(ei_lon, ei_lat, sj_lon, sj_lat)  # i尾 → j头
            d2 = haversine(ej_lon, ej_lat, si_lon, si_lat)  # j尾 → i头
            d3 = haversine(ei_lon, ei_lat, ej_lon, ej_lat)  # i尾 → j尾
            d4 = haversine(si_lon, si_lat, sj_lon, sj_lat)  # i头 → j头

            if min(d1, d2, d3, d4) <= threshold:
                A[i][j] = 1
                A[j][i] = 1
                edge_count += 1

    print(f"  路段数 N = {N}")
    print(f"  阈值 = {threshold}m")
    print(f"  邻接边数 = {edge_count}")
    print(f"  边密度 = {edge_count / (N * (N - 1) / 2) * 100:.2f}%")

    return A


def print_preview(A, seg_df, top_n=20):
    """打印邻接矩阵的可读预览"""
    N = len(A)

    # 只显示前 top_n 行×列
    n = min(N, top_n)
    sub = A[:n, :n]

    # 行/列标签
    labels = []
    for i in range(n):
        name = seg_df.iloc[i]["road_name"]
        direction = str(seg_df.iloc[i].get("direction", ""))
        labels.append(f"{name[:6]}")

    # 打印矩阵
    print(f"\n{'='*70}")
    print(f"  邻接矩阵 A (前 {n}×{n}，总 {N}×{N})")
    print(f"{'='*70}")
    print(f"  阈值: {ADJ_THRESHOLD_M}m  |  1 = 路段端点相连")
    print()

    # 表头
    header = "         " + "".join(f"{i:4d}" for i in range(n))
    print(header)
    print("         " + "----" * n)

    for i in range(n):
        row_str = "".join(f"{sub[i][j]:4d}" for j in range(n))
        print(f"  {labels[i]:6s} {row_str}")

    # 连通度 Top 5
    degrees = A.sum(axis=1)
    print(f"\n  Top 5 连通度高的路段:")
    top_idx = np.argsort(-degrees)[:5]
    for idx in top_idx:
        name = seg_df.iloc[idx]["road_name"]
        direction = seg_df.iloc[idx].get("direction", "")
        print(f"    {name} ({direction[:20]}): 连接 {int(degrees[idx])} 个路段")


def save_adjacency(A, seg_df):
    """保存邻接矩阵及相关文件"""
    ensure_dirs()

    # 1. 保存为 .npz（供 dual_prediction 直接加载）
    np.savez(OUTPUT_NPZ, adj=A)
    print(f"\n  邻接矩阵 (npz): {OUTPUT_NPZ}")

    # 2. 保存为 CSV（方便查看）
    pd.DataFrame(A).to_csv(OUTPUT_CSV, index=False, header=False)
    print(f"  邻接矩阵 (csv): {OUTPUT_CSV}")

    # 3. 保存路段图例
    legend = seg_df[["road_id", "road_name", "direction", "start_lon",
                      "start_lat", "end_lon", "end_lat", "length_m"]].copy()
    legend["connectivity"] = A.sum(axis=1).astype(int)
    legend.to_csv(OUTPUT_LEGEND, index=False, encoding="utf-8-sig")
    print(f"  路段图例:       {OUTPUT_LEGEND}")


# ============================================================
# 入口
# ============================================================

def main():
    print("=" * 60)
    print("  构建邻接矩阵 A — 石油大学→五四广场 走廊")
    print("=" * 60)

    # 1. 加载路段
    seg_df = pd.read_csv(SEGMENTS_CSV)
    print(f"\n  加载路段: {len(seg_df)} 条, {seg_df['road_name'].nunique()} 个路名")

    # 2. 构建
    print(f"\n  构建邻接矩阵...")
    A = build_adjacency(seg_df, threshold=ADJ_THRESHOLD_M)

    # 3. 预览
    print_preview(A, seg_df)

    # 4. 保存
    save_adjacency(A, seg_df)

    print(f"\n  [完成] 邻接矩阵已生成")


if __name__ == "__main__":
    main()
