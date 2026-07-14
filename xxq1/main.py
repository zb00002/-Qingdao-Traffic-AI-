# -*- coding: utf-8 -*-
"""
区域路网数据采集与拥堵预测系统 - 主入口
目标: 中国石油大学(华东)周边区域

用法:
  python main.py collect            持续交通数据采集 (7天)
  python main.py collect --once     单次采集
  python main.py analyze            分析数据: OD矩阵 + 拥堵指数 + 可视化
  python main.py predict            训练预测模型
  python main.py all                一键全流程
"""

import sys
import os
import argparse
import datetime

# 尝试加载 .env 文件中的环境变量 (放在最前面，确保 config.py 能读取到)
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# 确保在正确的目录运行
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from config import print_config, ensure_dirs, check_api_key


def cmd_collect(args):
    """采集交通数据"""
    from traffic_collector import collect_and_summary, run_continuous, get_data_summary

    if not check_api_key():
        return

    if args.once:
        print_config()
        print("\n>>> 单次采集模式 <<<")
        df = collect_and_summary()
        if df.empty:
            print("\n[!] 未采集到数据。请检查：")
            print("  1. API Key 是否有效")
            print("  2. 网络连接是否正常")
            print("  3. 目标区域是否有高德覆盖的交通数据")
        else:
            print(f"\n[OK] 采集成功: {len(df)} 条记录, {df['road_name'].nunique()} 个路段")
        return

    # 持续采集模式
    print_config()
    duration = args.days or 7
    interval = args.interval or 15
    run_continuous(duration_days=duration, interval_minutes=interval)


def cmd_analyze(args):
    """分析数据"""
    from road_network import collect_road_network
    from od_matrix import build_od_matrix
    from congestion_index import compute_and_save, get_congestion_summary
    from visualization import generate_all
    from config import CORRIDOR_SEGMENTS_CSV

    print_config()

    # Step 1: 路网采集（文件已存在则跳过，避免覆盖）
    print("\n" + "=" * 60)
    print("  STEP 1/4: 路网采集")
    print("=" * 60)
    if os.path.exists(CORRIDOR_SEGMENTS_CSV):
        print(f"  [跳过] 路网已存在: {CORRIDOR_SEGMENTS_CSV}")
    else:
        try:
            seg_df, node_df = collect_road_network()
        except Exception as e:
            print(f"  [!] 路网采集失败: {e}")
            print("  继续执行后续步骤...")

    # Step 2: 拥堵指数计算
    print("\n" + "=" * 60)
    print("  STEP 2/4: 拥堵指数计算")
    print("=" * 60)
    try:
        hourly, daily, df_enriched = compute_and_save()
        print(f"\n  {get_congestion_summary()}")
    except FileNotFoundError as e:
        print(f"  [!] {e}")
        print("  请先运行采集: python main.py collect")
        return
    except Exception as e:
        print(f"  [!] 拥堵指数计算失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # Step 3: OD 矩阵
    print("\n" + "=" * 60)
    print("  STEP 3/4: OD 矩阵构建")
    print("=" * 60)
    try:
        od_df, od_mat, zones = build_od_matrix()
    except Exception as e:
        print(f"  [!] OD 矩阵构建失败: {e}")

    # Step 4: 可视化
    print("\n" + "=" * 60)
    print("  STEP 4/4: 可视化生成")
    print("=" * 60)
    try:
        generate_all()
    except Exception as e:
        print(f"  [!] 可视化生成失败: {e}")

    print("\n" + "=" * 60)
    print("  [OK] 分析完成！")
    print(f"  输出目录: {os.path.abspath('output')}")
    print("=" * 60)


def cmd_predict(args):
    """训练预测模型"""
    print_config()

    try:
        print("\n启动 LSTM 模型训练...")
        from train_lstm import main as train_lstm_main
        # LSTM 训练 (100 epochs)
        from config import DUAL_EPOCHS_LSTM
        import subprocess
        subprocess.run([sys.executable, "train_lstm.py", "--epochs", str(DUAL_EPOCHS_LSTM)], check=True)
        print(f"\n[OK] LSTM 模型训练完成！")
    except FileNotFoundError as e:
        print(f"  [!] {e}")
        print("  请先运行: python main.py analyze")
    except Exception as e:
        print(f"  [!] 预测失败: {e}")
        import traceback
        traceback.print_exc()


def cmd_all(args):
    """一键全流程"""
    print_config()
    start_time = datetime.datetime.now()

    print("\n" + "=" * 60)
    print("   一键全流程运行")
    print(f"  开始时间: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 60)

    # 1. 先做一次采集
    print("\n>>> 阶段 1/4: 交通数据采集 <<<")
    from traffic_collector import collect_and_summary
    collect_and_summary()

    # 2. 分析
    print("\n>>> 阶段 2/4: 路网采集 + 拥堵指数 + OD矩阵 <<<")
    from road_network import collect_road_network
    from od_matrix import build_od_matrix
    from congestion_index import compute_and_save
    from config import CORRIDOR_SEGMENTS_CSV

    if os.path.exists(CORRIDOR_SEGMENTS_CSV):
        print(f"  [跳过] 路网已存在: {CORRIDOR_SEGMENTS_CSV}")
    else:
        try:
            collect_road_network()
        except Exception as e:
            print(f"  [!] 路网采集: {e}")

    try:
        compute_and_save()
    except Exception as e:
        print(f"  [!] 拥堵指数: {e}")

    try:
        build_od_matrix()
    except Exception as e:
        print(f"  [!] OD矩阵: {e}")

    # 3. 预测
    print("\n>>> 阶段 3/4: 拥堵预测 <<<")
    try:
        import subprocess
        subprocess.run([sys.executable, "train_lstm.py", "--epochs", "50"], check=True)
    except Exception as e:
        print(f"  [!] 预测: {e}")

    # 4. 可视化
    print("\n>>> 阶段 4/4: 数据可视化 <<<")
    from visualization import generate_all
    try:
        generate_all()
    except Exception as e:
        print(f"  [!] 可视化: {e}")

    elapsed = datetime.datetime.now() - start_time
    print("\n" + "=" * 60)
    print(f"  [OK] 全流程完成！耗时: {str(elapsed).split('.')[0]}")
    print(f"  数据目录: {os.path.abspath('data')}")
    print(f"  输出目录: {os.path.abspath('output')}")
    print(f"  打开报告: output/summary_report.html")
    print("=" * 60)


def cmd_status(args):
    """查看当前数据状态"""
    print_config()

    print("\n[数据状态检查]\n")

    # 路网数据
    from config import ROAD_SEGMENTS_CSV, ROAD_NODES_CSV
    import pandas as pd
    for label, path in [("路网-路段", ROAD_SEGMENTS_CSV), ("路网-节点", ROAD_NODES_CSV)]:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="utf-8-sig")
            print(f"  [OK] {label}: {len(df)} 条 ({path})")
        else:
            print(f"  [X] {label}: 未生成")

    # 交通数据
    from config import TRAFFIC_RAW_DIR
    ensure_dirs()
    csv_files = sorted([f for f in os.listdir(TRAFFIC_RAW_DIR) if f.endswith(".csv")])
    if csv_files:
        print(f"  [OK] 交通数据: {len(csv_files)} 天 ({csv_files[0]} ~ {csv_files[-1]})")
    else:
        print(f"  [X] 交通数据: 未采集")

    # 拥堵指数
    from config import CONGESTION_HOURLY_CSV, CONGESTION_DAILY_CSV
    for label, path in [("拥堵指数-逐小时", CONGESTION_HOURLY_CSV), ("拥堵指数-逐日", CONGESTION_DAILY_CSV)]:
        if os.path.exists(path):
            df = pd.read_csv(path, encoding="utf-8-sig")
            print(f"  [OK] {label}: {len(df)} 条 ({path})")
        else:
            print(f"  [X] {label}: 未生成")

    # OD 矩阵
    from config import OD_MATRIX_CSV
    if os.path.exists(OD_MATRIX_CSV):
        df = pd.read_csv(OD_MATRIX_CSV, encoding="utf-8-sig")
        print(f"  [OK] OD矩阵: {len(df)} 条 ({path})")
    else:
        print(f"  [X] OD矩阵: 未生成")

    # 预测
    pred_path = os.path.join(os.path.dirname(CONGESTION_HOURLY_CSV), "..", "congestion", "predictions.csv")
    pred_path = os.path.normpath(pred_path)
    if os.path.exists(pred_path):
        df = pd.read_csv(pred_path, encoding="utf-8-sig")
        print(f"  [OK] 预测结果: {len(df)} 条 ({pred_path})")
    else:
        print(f"  [X] 预测结果: 未生成")


def main():
    parser = argparse.ArgumentParser(
        description="区域路网数据采集与拥堵预测系统 — 中国石油大学(华东)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py collect --once    单次采集测试
  python main.py collect --days 7  持续采集7天
  python main.py analyze           分析数据生成报告
  python main.py predict           训练预测模型
  python main.py all               一键全流程
  python main.py status            查看数据状态
        """
    )

    subparsers = parser.add_subparsers(dest="command", help="可用命令")

    # collect
    p_collect = subparsers.add_parser("collect", help="采集交通数据")
    p_collect.add_argument("--once", action="store_true", help="单次采集")
    p_collect.add_argument("--days", type=int, default=None, help="持续采集天数 (默认7)")
    p_collect.add_argument("--interval", type=int, default=None, help="采集间隔(分钟) (默认15)")

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="分析数据 (OD+拥堵指数+可视化)")

    # predict
    p_predict = subparsers.add_parser("predict", help="训练拥堵预测模型")

    # all
    p_all = subparsers.add_parser("all", help="一键全流程")

    # status
    p_status = subparsers.add_parser("status", help="查看数据状态")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    ensure_dirs()

    commands = {
        "collect": cmd_collect,
        "analyze": cmd_analyze,
        "predict": cmd_predict,
        "all": cmd_all,
        "status": cmd_status,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
