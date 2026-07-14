import pandas as pd
seg = pd.read_csv('data/road_network/road_segments.csv', encoding='utf-8-sig')

print("=== 按采集矩形统计 ===")
for r in sorted(seg['source_rect'].unique()):
    sub = seg[seg['source_rect'] == r]
    print(f"  {r}: {len(sub)} segs, {sub['road_name'].nunique()} roads")

print("\n=== 三区精确统计 ===")
# 黄岛: 120.04~120.28, 35.87~36.10
hd = seg[(seg['start_lon']>=120.04)&(seg['start_lon']<=120.28)&(seg['start_lat']>=35.87)&(seg['start_lat']<=36.10)]
print(f"  黄岛区: {len(hd)} segs, {hd['road_name'].nunique()} roads, {hd['length_m'].sum()/1000:.1f} km")

# 市南: 120.295~120.445, 36.04~36.10
sn = seg[(seg['start_lon']>=120.295)&(seg['start_lon']<=120.445)&(seg['start_lat']>=36.04)&(seg['start_lat']<=36.10)]
print(f"  市南区: {len(sn)} segs, {sn['road_name'].nunique()} roads, {sn['length_m'].sum()/1000:.1f} km")

# 市北: 120.33~120.42, 36.07~36.15
sb = seg[(seg['start_lon']>=120.33)&(seg['start_lon']<=120.42)&(seg['start_lat']>=36.07)&(seg['start_lat']<=36.15)]
print(f"  市北区: {len(sb)} segs, {sb['road_name'].nunique()} roads, {sb['length_m'].sum()/1000:.1f} km")

# 三区并集
all3 = seg[(seg['start_lon']>=120.04)&(seg['start_lon']<=120.445)&(seg['start_lat']>=35.87)&(seg['start_lat']<=36.15)]
print(f"\n  三区合计: {len(all3)} segs, {all3['road_name'].nunique()} roads, {all3['length_m'].sum()/1000:.1f} km")

# 对应哪些矩形
print("\n=== 三区对应的采集矩形 ===")
hd_rects = ['① 石油大学核心区', '② 江山南路→嘉陵江东路', '③ 漓江东路→隧道黄岛入口']
sn_rects = ['④ 隧道市南出口→四川路', '⑤ 栈桥→青岛站→中山路', '⑥ 八大关→太平角沿海', '⑦ 五四广场→奥帆中心→市政府', '⑧ 麦岛→青岛大学→燕儿岛路']
sb_rects = ['⑨ 台东步行街→啤酒博物馆', '⑩ 辽阳西路→福辽立交桥→埠东', '⑪ 哈尔滨路→台柳路→重庆路']

for label, rects in [('黄岛', hd_rects), ('市南', sn_rects), ('市北', sb_rects)]:
    sub = seg[seg['source_rect'].isin(rects)]
    print(f"  {label}: {len(sub)} segs, {sub['road_name'].nunique()} roads")
