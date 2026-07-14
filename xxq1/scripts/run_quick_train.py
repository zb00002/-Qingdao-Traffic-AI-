"""快速训练脚本 - 验证 dual_prediction 流程"""
import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ".")

import dual_prediction as dp
dp.EPOCHS_LSTM = 10
dp.EPOCHS_STGCN = 10
result = dp.run_dual_prediction()

if result:
    print("\n\n=== 训练成功! ===")
    s = result["summary"]
    print(f"LSTM  平均 MAE: {s['LSTM_MAE均值']:.4f}")
    print(f"ST-GCN 平均 MAE: {s['STGCN_MAE均值']:.4f}")
else:
    print("\n\n训练失败")
