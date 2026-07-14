import pandas as pd, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
seg = pd.read_csv(os.path.join(ROOT, 'data/road_network/road_segments.csv'), encoding='utf-8-sig')

# 黄岛区
hd = seg[(seg['start_lon']>=120.04)&(seg['start_lon']<=120.28)&(seg['start_lat']>=35.87)&(seg['start_lat']<=36.10)]

print("="*60)
print("  黄岛区路网详情 (当前仅43段)")
print("="*60)
print(f"\n总路段: {len(hd)}, 唯一路名: {hd['road_name'].nunique()}")
print(f"覆盖里程: {hd['length_m'].sum()/1000:.1f} km\n")

for rect in sorted(hd['source_rect'].unique()):
    sub = hd[hd['source_rect']==rect]
    roads = sorted(sub['road_name'].unique())
    print(f"[{rect}] {len(sub)}段, {len(roads)}条路:")
    for r in roads:
        segs = sub[sub['road_name']==r]
        km = segs['length_m'].sum()/1000
        print(f"    {r} ({len(segs)}向, {km:.1f}km)")
    print()

# --- 缺失分析：合成数据中黄岛有哪些路，路网中没有 ---
import sys
sys.path.insert(0, 'scripts')
from generate_synthetic_data import ROADS_UPC, ROADS_TUNNEL_HD

syn_hd = set(list(ROADS_UPC.keys()) + list(ROADS_TUNNEL_HD.keys()))
net_hd = set(hd['road_name'].unique())

only_syn = syn_hd - net_hd
only_net = net_hd - syn_hd
overlap = syn_hd & net_hd

print("="*60)
print("  黄岛区：合成数据 vs 路网 对齐情况")
print("="*60)
print(f"合成数据定义: {len(syn_hd)} 条路")
print(f"路网实际采集: {len(net_hd)} 条路")
print(f"对齐(交集):   {len(overlap)} 条")
print(f"合成有但路网缺: {len(only_syn)} 条 → {sorted(only_syn)}")
print(f"路网有但合成缺: {len(only_net)} 条 → {sorted(only_net)}")
