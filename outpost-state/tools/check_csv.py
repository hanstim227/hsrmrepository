# -*- coding: utf-8 -*-
"""CSV 合同自检：字段数、行数、标志位、同帧同板唯一性等。"""
import csv
import os
import sys
from collections import defaultdict

BASE = r'D:\c.文件夹\OutpostStateCpp'

OBS_FIELDS = ['frame_id', 'time_s', 'candidate_id',
              'corner0_u_px', 'corner0_v_px', 'corner1_u_px', 'corner1_v_px',
              'corner2_u_px', 'corner2_v_px', 'corner3_u_px', 'corner3_v_px',
              'center_u_px', 'center_v_px', 'plate_id', 'pnp_valid',
              'tvec_x_m', 'tvec_y_m', 'tvec_z_m', 'reprojection_error_px',
              'used_for_state', 'used_for_distance_filter', 'distance_raw_m',
              'distance_filtered_m', 'reason']
ST_FIELDS = ['frame_id', 'time_s', 'state_status', 'segment_id', 'primary_plate_id',
             'rotation_center_x_m', 'rotation_center_y_m', 'rotation_center_z_m',
             'axis_x', 'axis_y', 'axis_z', 'theta_rad', 'omega_rad_s']

ok = True


def check(cond, msg):
    global ok
    if not cond:
        ok = False
        print('  [FAIL]', msg)


for run in ('output_normal', 'output_masked'):
    print('==', run)
    d = os.path.join(BASE, run)
    with open(os.path.join(d, 'states.csv'), encoding='utf-8', newline='') as f:
        rd = csv.reader(f)
        head = next(rd)
        rows = list(rd)
    check(head == ST_FIELDS, 'states 表头')
    check(len(rows) == 4210, 'states 行数 = %d' % len(rows))
    fids = [int(r[0]) for r in rows]
    check(fids == list(range(4210)), 'states frame_id 连续 0..4209')
    for r in rows:
        st = r[2]
        check(st in ('valid', 'initializing', 'no_observation',
                     'association_uncertain', 'masked'), '状态取值 %s' % st)
        if st == 'valid':
            check(all(x != '' for x in r[3:]), 'valid 行字段完整 f%s' % r[0])
            check(r[4] in ('minus', 'middle', 'plus'), 'primary %s' % r[4])
        else:
            check(all(x == '' for x in r[3:]), '无效行数值留空 f%s' % r[0])

    with open(os.path.join(d, 'observations.csv'), encoding='utf-8', newline='') as f:
        rd = csv.reader(f)
        head = next(rd)
        obs = list(rd)
    check(head == OBS_FIELDS, 'observations 表头')
    print('  observations 行数', len(obs))
    byframe = defaultdict(list)
    for r in obs:
        check(len(r) == len(OBS_FIELDS), '字段数 f%s' % r[0])
        byframe[int(r[0])].append(r)
        if r[14] == '0':
            check(r[15] == r[16] == r[17] == r[18] == '', 'pnp 无效时 tvec/误差留空 f%s' % r[0])
        else:
            check(r[15] != '' and r[18] != '', 'pnp 有效时必须有 tvec/误差 f%s' % r[0])
        if r[13] == 'unknown':
            check(r[19] == '0' and r[20] == '0', 'unknown 板号不参与估计/滤波 f%s' % r[0])
        if r[20] == '1':
            check(r[22] != '', 'used_for_distance_filter=1 必须有滤波值 f%s' % r[0])
        if r[19] == '1':
            check(r[13] != 'unknown', 'used_for_state=1 必须有板号 f%s' % r[0])
        if r[2] == '0':
            check(True, '')
    # 帧内候选编号与中心排序
    for fid, rs in byframe.items():
        ids = [int(x[2]) for x in rs]
        check(ids == list(range(len(rs))), 'candidate_id 连续 f%d' % fid)
        cen = [(float(x[11]), float(x[12])) for x in rs]
        check(cen == sorted(cen), '候选按 center 升序 f%d' % fid)
        per_plate = defaultdict(int)
        per_plate_f = defaultdict(int)
        for x in rs:
            if x[19] == '1':
                per_plate[x[13]] += 1
            if x[20] == '1':
                per_plate_f[x[13]] += 1
        check(all(v <= 1 for v in per_plate.values()), '同帧同板最多一个 used_for_state f%d' % fid)
        check(all(v <= 1 for v in per_plate_f.values()), '同帧同板最多一个 used_for_distance_filter f%d' % fid)
    if run == 'output_masked':
        bad = [f for f in byframe if 1200 <= f < 1260]
        check(not bad, '屏蔽帧无候选记录')

print('== filter_test.csv')
with open(os.path.join(BASE, 'output', 'filter_test.csv'), encoding='utf-8', newline='') as f:
    rd = csv.reader(f)
    head = next(rd)
    rows = list(rd)
check(head == ['n', 'time_s', 'reference_m', 'observed_m', 'filtered_m'], 'filter_test 表头')
check(len(rows) == 601, 'filter_test 601 行 = %d' % len(rows))
check([int(r[0]) for r in rows] == list(range(601)), 'filter_test n 递增 0..600')
check(all(r[4] != '' for r in rows), 'filter_test 全部有滤波值')

print('ALL OK' if ok else 'FAILED')
sys.exit(0 if ok else 1)
