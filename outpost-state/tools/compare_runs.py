# -*- coding: utf-8 -*-
"""屏蔽运行 vs 基准运行对照。

检查项：
  1) 1200..1259 共 60 帧是否全部标记 masked，屏蔽帧是否有候选记录；
  2) 恢复表现：两次运行在 frame_id >= 1260 后的首个 valid 帧、时间差、segment_id；
  3) frame_id 1080..1379 逐帧状态对照，写出 compare_1080_1379.csv。

用法:  python compare_runs.py
"""
import csv
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NORM = os.path.join(BASE, "output_normal")
MASK = os.path.join(BASE, "output_masked")
FPS = 119.997728


def load(d):
    st = list(csv.DictReader(open(os.path.join(d, "states.csv"), encoding="utf-8")))
    ob = list(csv.DictReader(open(os.path.join(d, "observations.csv"), encoding="utf-8")))
    return st, ob


def first_valid_after(states, fid_min):
    for r in states:
        if r["state_status"] == "valid" and int(r["frame_id"]) >= fid_min:
            return int(r["frame_id"]), float(r["time_s"]), int(r["segment_id"])
    return None


def main():
    st_n, ob_n = load(NORM)
    st_m, ob_m = load(MASK)

    masked = sorted(int(r["frame_id"]) for r in st_m if r["state_status"] == "masked")
    ok = masked == list(range(1200, 1260))
    obs_in_mask = [r for r in ob_m if 1200 <= int(r["frame_id"]) < 1260]
    print("masked 帧数: %d   恰为 1200..1259: %s   屏蔽帧候选记录数: %d"
          % (len(masked), ok, len(obs_in_mask)))

    fv_n = first_valid_after(st_n, 1260)
    fv_m = first_valid_after(st_m, 1260)
    print("基准运行 frame>=1260 首个 valid:", fv_n)
    print("屏蔽运行 frame>=1260 首个 valid:", fv_m)
    if fv_m:
        print("屏蔽运行从 f1260 到首个 valid 的时间差: %.3f s" %
              (fv_m[1] - 1260 / FPS))
        print("恢复段 segment_id: %d" % fv_m[2])
    pre = [r for r in st_m if r["state_status"] == "valid" and int(r["frame_id"]) < 1200]
    if pre:
        print("屏蔽前最后 valid: f%s seg%s"
              % (pre[-1]["frame_id"], pre[-1]["segment_id"]))
        if fv_m:
            same = (int(pre[-1]["segment_id"]) == fv_m[2])
            print("恢复时 segment_id 是否与屏蔽前相同: %s" % ("是" if same else "否（重新初始化）"))

    fn = {int(r["frame_id"]): r["state_status"] for r in st_n}
    fm = {int(r["frame_id"]): r["state_status"] for r in st_m}
    rows = [(f, fn.get(f, ""), fm.get(f, "")) for f in range(1080, 1380)]
    diff = [r for r in rows if r[1] != r[2]]
    print("1080-1379 逐帧对照: %d 帧, 状态相同 %d, 不同 %d"
          % (len(rows), len(rows) - len(diff), len(diff)))
    for f, a, b in diff[:70]:
        print("   f%d: 正常=%s  屏蔽=%s" % (f, a, b))

    out = os.path.join(MASK, "compare_1080_1379.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["frame_id", "normal_status", "masked_status"])
        for row in rows:
            w.writerow(row)
    print("wrote", out)

    v_n = sum(1 for r in st_n if r["state_status"] == "valid")
    v_m = sum(1 for r in st_m if r["state_status"] == "valid")
    print("valid 帧: 正常=%d  屏蔽=%d  (差 %d)" % (v_n, v_m, v_n - v_m))


if __name__ == "__main__":
    main()
