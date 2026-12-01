# -*- coding: utf-8 -*-
"""距离曲线统计与跳变检索（写进说明用）。"""
import csv, os, numpy as np

D = r'D:\c.文件夹\OutpostStateCpp\output_normal'
obs = list(csv.DictReader(open(os.path.join(D, 'observations.csv'), encoding='utf-8')))
st = {int(r['frame_id']): r['state_status'] for r in
      csv.DictReader(open(os.path.join(D, 'states.csv'), encoding='utf-8'))}


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


for plate in ('minus', 'middle', 'plus'):
    rowsf = [(int(r['frame_id']), f(r['time_s']), f(r['distance_raw_m']))
             for r in obs if r['plate_id'] == plate and f(r['distance_raw_m'])]
    filt = [(int(r['frame_id']), f(r['time_s']), f(r['distance_filtered_m']))
            for r in obs if r['plate_id'] == plate and r['used_for_distance_filter'] == '1'
            and f(r['distance_filtered_m'])]
    raw = np.array([x[2] for x in rowsf])
    fv = np.array([x[2] for x in filt])
    print('%s: 样本 n=%d  原始 %.3f~%.3f m (中位 %.3f)  滤波 %.3f~%.3f m (中位 %.3f)'
          % (plate, len(raw), raw.min(), raw.max(), np.median(raw),
             fv.min(), fv.max(), np.median(fv)))
    # 偏离中位最大的原始样本
    dev = np.abs(raw - np.median(raw))
    idx = np.argsort(-dev)[:4]
    for i in idx:
        fid, t, v = rowsf[i]
        print('   离群 raw=%.3f m  f%d t=%.2fs  status=%s' % (v, fid, t, st.get(fid)))
    # 滤波曲线最大跳变
    tt = np.array([x[1] for x in filt])
    dt = np.diff(fv)
    if len(dt):
        j = int(np.argmax(np.abs(dt)))
        print('   滤波最大单步变化 %.3f m @ f%d' % (dt[j], filt[j + 1][0]))
