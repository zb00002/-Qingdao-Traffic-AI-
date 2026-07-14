"""分析静态路网矢量覆盖范围"""
import pandas as pd
import numpy as np
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 读取路网
seg_all = pd.read_csv('data/road_network/road_segments.csv', encoding='utf-8-sig')
seg_cor = pd.read_csv('data/road_network/road_segments_corridor.csv', encoding='utf-8-sig')

print('=' * 60)
print('  静态路网矢量覆盖分析')
print('=' * 60)

# --- 全市路网 ---
print('\n[road_segments.csv - 全市路网]')
print(f'  路段总数: {len(seg_all)}')
print(f'  唯一路名: {seg_all["road_name"].nunique()}')
print(f'  来源矩形: {seg_all["source_rect"].nunique()} 个区域')

rect_counts = seg_all['source_rect'].value_counts()
print(f'\n  各矩形路段数:')
for r, c in rect_counts.items():
    print(f'    {r}: {c} 条')

print(f'\n  经度范围: {seg_all["start_lon"].min():.4f} ~ {seg_all["end_lon"].max():.4f}')
print(f'  纬度范围: {seg_all["start_lat"].min():.4f} ~ {seg_all["end_lat"].max():.4f}')
total_km = seg_all['length_m'].sum() / 1000
print(f'  路网总长度: {total_km:.1f} km')

# --- 走廊路网 ---
print('\n[road_segments_corridor.csv - 走廊路网]')
print(f'  路段总数: {len(seg_cor)}')
print(f'  唯一路名: {seg_cor["road_name"].nunique()}')
cor_total_km = seg_cor['length_m'].sum() / 1000
print(f'  路网总长度: {cor_total_km:.1f} km')

# --- 行政区覆盖 ---
print('\n[各行政区覆盖估算]')
districts = {
    '黄岛区(西海岸)': (120.04, 35.87, 120.28, 36.10),
    '市南区(沿海)':   (120.30, 36.04, 120.45, 36.10),
    '市北区':         (120.33, 36.07, 120.42, 36.15),
    '崂山区':         (120.42, 36.07, 120.55, 36.20),
    '李沧区':         (120.38, 36.13, 120.48, 36.22),
}

for dname, (l, b, r, t) in districts.items():
    in_zone = seg_all[
        (seg_all['start_lon'] >= l) & (seg_all['start_lon'] <= r) &
        (seg_all['start_lat'] >= b) & (seg_all['start_lat'] <= t)
    ]
    n_roads = in_zone['road_name'].nunique() if len(in_zone) > 0 else 0
    km = in_zone['length_m'].sum() / 1000 if len(in_zone) > 0 else 0
    print(f'  {dname}: {len(in_zone)} 路段, {n_roads} 条路, {km:.1f} km')

# --- 走廊路网的行政区分布 ---
print('\n[走廊路网 行政区分布]')
for dname, (l, b, r, t) in districts.items():
    in_zone = seg_cor[
        (seg_cor['start_lon'] >= l) & (seg_cor['start_lon'] <= r) &
        (seg_cor['start_lat'] >= b) & (seg_cor['start_lat'] <= t)
    ]
    if len(in_zone) > 0:
        print(f'  {dname}: {len(in_zone)} 路段, {in_zone["road_name"].nunique()} 条路')

# --- 道路等级分布 ---
print('\n[道路类型分布 (按速度推断)]')
seg_all['road_type'] = pd.cut(
    seg_all['speed'],
    bins=[0, 25, 40, 55, 100],
    labels=['支路/窄路(<25)', '次干道(25-40)', '主干道(40-55)', '快速路/高速(>55)']
)
type_counts = seg_all['road_type'].value_counts().sort_index()
for t, c in type_counts.items():
    print(f'  {t}: {c} 条路段')

# --- 各区域TOP道路 ---
print('\n[各区域代表道路 (按出现次数)]')
for rect_name in rect_counts.index[:8]:
    subset = seg_all[seg_all['source_rect'] == rect_name]
    top_roads = subset['road_name'].value_counts().head(5)
    road_str = ', '.join([f'{n}({c})' for n, c in top_roads.items()])
    print(f'  {rect_name}: {road_str}')

print('\n' + '=' * 60)
print('  结论')
print('=' * 60)
print(f'  路网覆盖 {total_km:.0f} km 道路，横跨黄岛→市南→市北→崂山→李沧五大区')
print(f'  核心走廊(石油大学→五四广场)含 {len(seg_cor)} 段定向路段')
