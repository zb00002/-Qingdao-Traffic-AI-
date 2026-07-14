"""
拥堵数据验证可视化 —— 直观展示数据不再"全是畅通"
生成综合对比图：状态分布、速度时变、区域热力图、LSTM预测效果
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 中文字体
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

# 颜色（中国股市惯例：红涨绿跌 → 交通：红拥堵绿畅通）
COLORS = {
    "畅通": "#2ecc71",    # 绿
    "缓行": "#f39c12",    # 橙
    "拥堵": "#e74c3c",    # 红
    "严重拥堵": "#8b0000", # 暗红
}

from congestion_index import load_traffic_data

def main():
    print("=" * 60)
    print("  拥堵数据验证可视化")
    print("=" * 60)

    df = load_traffic_data()
    print(f"  加载 {len(df)} 条记录")

    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    fig = plt.figure(figsize=(20, 16))

    # ========== 1. 状态分布饼图 ==========
    ax1 = fig.add_subplot(2, 3, 1)
    status_order = ["畅通", "缓行", "拥堵", "严重拥堵"]
    counts = [df[df["status_desc"] == s].shape[0] for s in status_order]
    colors = [COLORS[s] for s in status_order]
    wedges, texts, autotexts = ax1.pie(
        counts, labels=status_order, colors=colors, autopct="%1.1f%%",
        startangle=90, textprops={"fontsize": 10}
    )
    jam_pct = 100 * (counts[2] + counts[3]) / sum(counts)
    ax1.set_title(f"交通状态分布\n(拥堵+严重拥堵 = {jam_pct:.1f}%)", fontweight="bold")

    # ========== 2. 速度按小时变化（展示早晚高峰） ==========
    ax2 = fig.add_subplot(2, 3, 2)
    df["hour"] = df["timestamp"].dt.hour
    hourly_speed = df.groupby("hour")["speed"].agg(["mean", "std", "min", "max"])
    ax2.plot(hourly_speed.index, hourly_speed["mean"], color="#3498db", linewidth=2, label="平均速度")
    ax2.fill_between(
        hourly_speed.index,
        hourly_speed["mean"] - hourly_speed["std"],
        hourly_speed["mean"] + hourly_speed["std"],
        alpha=0.2, color="#3498db"
    )

    # 标注高峰时段
    ax2.axvspan(7, 9, alpha=0.15, color="#e74c3c", label="早高峰")
    ax2.axvspan(17, 19, alpha=0.15, color="#e67e22", label="晚高峰")
    ax2.axhline(y=27, color="#e74c3c", linestyle="--", alpha=0.5, linewidth=1, label="拥堵阈值(27km/h)")
    ax2.set_xlabel("小时")
    ax2.set_ylabel("速度 (km/h)")
    ax2.set_title("速度时变模式（早晚高峰速度骤降）", fontweight="bold")
    ax2.legend(fontsize=8)
    ax2.set_xticks(range(0, 24, 2))
    ax2.set_xlim(0, 23)
    ax2.grid(alpha=0.3)

    # ========== 3. 各区域拥堵占比柱状图 ==========
    ax3 = fig.add_subplot(2, 3, 3)
    zone_stats = []
    for tid, g in df.groupby("target_id"):
        total = len(g)
        jam = (g["status"] >= 3).sum()
        slow = (g["status"] == 2).sum()
        zone_stats.append({
            "zone": tid,
            "畅通": (g["status"] == 1).sum() / total * 100,
            "缓行": slow / total * 100,
            "拥堵": (g["status"] == 3).sum() / total * 100,
            "严重拥堵": (g["status"] == 4).sum() / total * 100,
        })
    zone_df = pd.DataFrame(zone_stats).set_index("zone")

    bottom = np.zeros(len(zone_df))
    for status in status_order:
        vals = zone_df[status].values
        ax3.bar(zone_df.index, vals, bottom=bottom, color=COLORS[status], label=status, width=0.6)
        bottom += vals

    ax3.set_ylabel("占比 (%)")
    ax3.set_title("各区域拥堵状态分布", fontweight="bold")
    ax3.legend(fontsize=8)
    ax3.set_ylim(0, 105)
    ax3.tick_params(axis="x", rotation=30)

    # ========== 4. 拥堵热力图：区域 × 小时 ==========
    ax4 = fig.add_subplot(2, 3, 4)
    pivot = df.pivot_table(
        values="status", index="target_id", columns="hour",
        aggfunc="mean"
    )
    im = ax4.imshow(pivot.values, cmap="RdYlGn_r", aspect="auto", vmin=1, vmax=4)
    ax4.set_yticks(range(len(pivot.index)))
    ax4.set_yticklabels(pivot.index)
    ax4.set_xticks(range(0, 24, 2))
    ax4.set_xlabel("小时")
    ax4.set_ylabel("区域")
    ax4.set_title("拥堵状态热力图（区域×小时）\n红色=拥堵 绿色=畅通", fontweight="bold")
    plt.colorbar(im, ax=ax4, label="状态 (1=畅通 4=严重拥堵)")

    # ========== 5. LSTM 预测结果（如果存在） ==========
    ax5 = fig.add_subplot(2, 3, 5)
    pred_csv = os.path.join(output_dir, "dual_prediction_results.csv")
    if os.path.exists(pred_csv):
        pred_df = pd.read_csv(pred_csv, encoding="utf-8-sig")
        # 15min 预测散点
        ax5.scatter(pred_df["true_15min"], pred_df.get("lstm_15min", pred_df.iloc[:, 1]),
                    alpha=0.3, s=8, color="#3498db", label="LSTM 15min")
        lims = [0, max(pred_df["true_15min"].max(), 5)]
        ax5.plot(lims, lims, "k--", alpha=0.5, linewidth=1)
        ax5.set_xlabel("真实 CI")
        ax5.set_ylabel("预测 CI")
        ax5.set_title("LSTM 预测 vs 真实 (15min)", fontweight="bold")
        ax5.legend(fontsize=8)
    else:
        # 用训练日志代替
        ckpt_path = os.path.join(output_dir, "checkpoints", "lstm", "checkpoint.pt")
        if os.path.exists(ckpt_path):
            import torch
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            train_losses = ckpt.get("train_losses", [])
            val_losses = ckpt.get("val_losses", [])
            epochs = range(1, len(train_losses) + 1)
            ax5.plot(epochs, train_losses, color="#3498db", linewidth=1.5, label="训练 Loss")
            ax5.plot(epochs, val_losses, color="#e74c3c", linewidth=1.5, linestyle="--", label="验证 Loss")
            ax5.set_xlabel("Epoch")
            ax5.set_ylabel("MSE Loss")
            ax5.set_title("LSTM 训练曲线", fontweight="bold")
            ax5.legend(fontsize=8)
            ax5.grid(alpha=0.3)
        else:
            ax5.text(0.5, 0.5, "LSTM 训练曲线\n(checkpoint 不存在)", ha="center", va="center", transform=ax5.transAxes)
            ax5.set_title("LSTM 训练曲线", fontweight="bold")

    # ========== 6. 拥堵指数 TPI 时序图 ==========
    ax6 = fig.add_subplot(2, 3, 6)
    cong_csv = os.path.join(os.path.dirname(output_dir), "data", "congestion", "congestion_hourly.csv")
    if os.path.exists(cong_csv):
        cong = pd.read_csv(cong_csv, encoding="utf-8-sig")
        cong["hour_slot"] = pd.to_datetime(cong["hour_slot"])
        ax6.plot(cong["hour_slot"], cong["TPI_mean"], color="#e74c3c", linewidth=2, label="TPI 均值")
        ax6.fill_between(
            cong["hour_slot"],
            cong["TPI_mean"] - cong["TPI_std"].fillna(0),
            cong["TPI_mean"] + cong["TPI_std"].fillna(0),
            alpha=0.2, color="#e74c3c"
        )
        ax6.axhline(y=1.3, color="#f39c12", linestyle="--", alpha=0.5, label="缓行阈值")
        ax6.axhline(y=1.6, color="#e74c3c", linestyle="--", alpha=0.5, label="拥堵阈值")
        ax6.set_ylabel("TPI (交通运行指数)")
        ax6.set_title("拥堵指数 TPI 时序变化", fontweight="bold")
        ax6.legend(fontsize=8)
        ax6.grid(alpha=0.3)
        plt.setp(ax6.xaxis.get_majorticklabels(), rotation=30, ha="right")
    else:
        ax6.text(0.5, 0.5, "TPI 数据不存在", ha="center", va="center", transform=ax6.transAxes)
        ax6.set_title("拥堵指数 TPI 时序变化", fontweight="bold")

    plt.suptitle('交通拥堵预测系统 — 数据验证（不再是全是畅通）', fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    save_path = os.path.join(output_dir, "congestion_verification.png")
    plt.savefig(save_path)
    print(f"\n  验证图已保存: {save_path}")
    plt.close()

    # 打印摘要
    print("\n  ========== 数据验证摘要 ==========")
    print(f"  总记录数: {len(df)}")
    print(f"  状态分布:")
    for s in status_order:
        n = df[df["status_desc"] == s].shape[0]
        print(f"    {s}: {n} ({100*n/len(df):.1f}%)")
    jam = (df["status"] >= 3).sum()
    print(f"  拥堵+严重拥堵: {jam} ({100*jam/len(df):.1f}%)")
    print(f"  速度统计: min={df['speed'].min():.1f} mean={df['speed'].mean():.1f} max={df['speed'].max():.1f}")
    print(f"  时间范围: {df['timestamp'].min()} ~ {df['timestamp'].max()}")
    print(f"  道路数: {df['road_name'].nunique()}")
    print(f"  区域数: {df['target_id'].nunique()}")


if __name__ == "__main__":
    main()
