# -*- coding: utf-8 -*-
"""图表与统计汇总（读取 C++ 程序输出的 CSV）。

生成到 <运行目录>/plots/：
  fig_handover.png   换板样例：各板径向角 + 整体 theta/omega（同一时间轴）
  fig_states.png     全视频 theta / omega
  fig_distance.png   三块板原始/滤波距离曲线
  example_frame.png  示例帧：装甲板角点 + 模型中心 P_i 投影（含局部放大）
  stats.txt          统计汇总（覆盖率、映射 RMSE、模型残差、换板清单）

用法:  python make_plots.py [运行目录名，默认 output_normal]
"""
import csv
import math
import os
import sys

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- 与 C++ 程序一致的常量 ----------------
RADIUS = 0.275
H_BY_LEVEL = {0: -0.102, 1: 0.0, 2: 0.102}
LEVEL_OF = {"minus": 0, "middle": 1, "plus": 2}
VIDEO_PATH = r"C:\Users\lenovo\Downloads\outpost.avi"
K = np.array([[1781.053454, 0.0, 510.5751561],
              [0.0, 1781.686873, 472.9735763],
              [0.0, 0.0, 1.0]], dtype=np.float64)
D = np.array([-0.04420740074, -0.1081537096,
              -0.0006506219039, 0.0002357380215, 0.466737247], dtype=np.float64)

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN = sys.argv[1] if len(sys.argv) > 1 else "output_normal"
RUNDIR = os.path.join(BASE, RUN)
OUT = os.path.join(RUNDIR, "plots")
os.makedirs(OUT, exist_ok=True)

PLATE_COLOR = {"minus": "tab:red", "middle": "tab:green", "plus": "tab:blue"}
PLATE_NAME = {"minus": "minus(h=-0.102)", "middle": "middle(h=0)",
              "plus": "plus(h=+0.102)"}


def imwrite_unicode(path, img):
    """cv2.imwrite 在含中文的路径上会静默失败，改用 imencode + 二进制写入。"""
    ext = os.path.splitext(path)[1]
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("imencode failed: %s" % path)
    with open(path, "wb") as f:
        f.write(buf.tobytes())
    print("saved", os.path.basename(path))


class Model(object):
    """由 states.csv 一行重建模型（C、a 已定，e0/e90 按题目规则重建）。"""

    def __init__(self, C, a, theta, omega, t, delta):
        self.C = np.asarray(C, float)
        a = np.asarray(a, float)
        self.a = a / np.linalg.norm(a)
        self.theta = theta
        self.omega = omega
        self.t = t
        self.delta = delta
        x = np.array([1.0, 0, 0])
        e0 = x - (x @ self.a) * self.a
        if np.linalg.norm(e0) < 1e-6:
            z = np.array([0, 0, 1.0])
            e0 = z - (z @ self.a) * self.a
        self.e0 = e0 / np.linalg.norm(e0)
        self.e90 = np.cross(self.a, self.e0)

    def radial(self, p):
        q = np.asarray(p, float) - self.C
        return math.atan2(q @ self.e90, q @ self.e0)

    def predict(self, level, t):
        phi = self.theta + self.omega * (t - self.t) + self.delta[level]
        return (self.C + H_BY_LEVEL[level] * self.a +
                RADIUS * (math.cos(phi) * self.e0 + math.sin(phi) * self.e90))


def fnum(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


states = list(csv.DictReader(open(os.path.join(RUNDIR, "states.csv"), encoding="utf-8")))
obs = list(csv.DictReader(open(os.path.join(RUNDIR, "observations.csv"), encoding="utf-8")))
valid = [r for r in states if r["state_status"] == "valid"]

# 运行日志里的相位映射
delta_used = {0: 2 * math.pi / 3, 1: 0.0, 2: -2 * math.pi / 3}
runlog = os.path.join(RUNDIR, "run_log.txt")
if os.path.exists(runlog):
    txt = open(runlog, encoding="utf-8").read()
    for line in txt.splitlines():
        if line.startswith("selected_delta_minus="):
            delta_used[0] = float(line.split("=")[1])
        elif line.startswith("selected_delta_plus="):
            delta_used[2] = float(line.split("=")[1])

state_by_fid = {}
models = {}


def model_of(row):
    fid = row["frame_id"]
    if fid not in models:
        models[fid] = Model(
            [fnum(row["rotation_center_x_m"]), fnum(row["rotation_center_y_m"]),
             fnum(row["rotation_center_z_m"])],
            [fnum(row["axis_x"]), fnum(row["axis_y"]), fnum(row["axis_z"])],
            fnum(row["theta_rad"]), fnum(row["omega_rad_s"]),
            fnum(row["time_s"]), delta_used)
    return models[fid]


for r in valid:
    state_by_fid[int(r["frame_id"])] = r

# ---------------- 换板样例检索 ----------------
prim = [(int(r["frame_id"]), fnum(r["time_s"]), int(r["segment_id"]),
         r["primary_plate_id"]) for r in valid]
hand_list = []
for i in range(1, len(prim)):
    a, b = prim[i - 1], prim[i]
    if a[3] and b[3] and a[3] != b[3] and b[1] - a[1] <= 0.10 and a[2] == b[2]:
        hand_list.append((a, b, b[1] - a[1]))
print("满足条件的换板样例:", len(hand_list))
for a, b, dt in hand_list[:10]:
    print("  f%d(%s) -> f%d(%s) dt=%.0fms" % (a[0], a[3], b[0], b[3], dt * 1000))

if not hand_list:
    print("警告: 没有满足 <=0.10 s 的换板样例")
    sys.exit(1)
a_rec, b_rec, _ = hand_list[0]
t_lo, t_hi = a_rec[1] - 0.45, b_rec[1] + 0.65
print("绘图窗口 t=[%.3f, %.3f] s  样例 f%d(%s) -> f%d(%s)"
      % (t_lo, t_hi, a_rec[0], a_rec[3], b_rec[0], b_rec[3]))

# 参与估计的观测（窗口内）的径向角
used_obs = []
for r in obs:
    if r["used_for_state"] != "1":
        continue
    t = fnum(r["time_s"])
    if t is None or not (t_lo <= t <= t_hi):
        continue
    st = state_by_fid.get(int(r["frame_id"]))
    if st is None:
        continue
    mdl = model_of(st)
    p = (fnum(r["tvec_x_m"]), fnum(r["tvec_y_m"]), fnum(r["tvec_z_m"]))
    phi = math.degrees(mdl.radial(p))
    used_obs.append((t, r["plate_id"], phi))

fig, axes = plt.subplots(2, 1, figsize=(14, 9), sharex=True)
for plate in ["minus", "middle", "plus"]:
    pts = [(t, ph) for (t, pl, ph) in used_obs if pl == plate]
    if pts:
        axes[0].scatter([p[0] for p in pts], [p[1] for p in pts], s=18,
                        c=PLATE_COLOR[plate], label=PLATE_NAME[plate], zorder=3)
for rec, ls in ((a_rec, "--"), (b_rec, "-.")):
    axes[0].axvline(rec[1], color="k", linestyle=ls, lw=1)
axes[0].set_ylabel("radial angle phi (deg), [-180,180)")
axes[0].set_title("Plate handover f%d(%s) -> f%d(%s), gap %.0f ms"
                  % (a_rec[0], a_rec[3], b_rec[0], b_rec[3],
                     (b_rec[1] - a_rec[1]) * 1000))
axes[0].legend(loc="upper right", fontsize=9)
axes[0].grid(alpha=0.3)

tt = [fnum(r["time_s"]) for r in valid if t_lo <= fnum(r["time_s"]) <= t_hi]
th = [fnum(r["theta_rad"]) for r in valid if t_lo <= fnum(r["time_s"]) <= t_hi]
om = [fnum(r["omega_rad_s"]) for r in valid if t_lo <= fnum(r["time_s"]) <= t_hi]
axes[1].plot(tt, th, "k.-", lw=1, ms=3, label="theta (left)")
axes[1].axvline(a_rec[1], color="k", linestyle="--", lw=1)
axes[1].axvline(b_rec[1], color="k", linestyle="-.", lw=1)
ax2 = axes[1].twinx()
ax2.plot(tt, om, "b.-", lw=1, ms=3, alpha=0.6, label="omega (right)")
ax2.set_ylabel("omega (rad/s)", color="b")
axes[1].set_ylabel("theta (rad)")
axes[1].set_xlabel("time (s)")
axes[1].grid(alpha=0.3)
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, loc="lower left", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_handover.png"), dpi=130)
plt.close()
print("saved fig_handover.png")

# ---------------- 全视频 theta/omega ----------------
fig, axes = plt.subplots(2, 1, figsize=(15, 8), sharex=True)
t_all = [fnum(r["time_s"]) for r in valid]
th_all = [fnum(r["theta_rad"]) for r in valid]
om_all = [fnum(r["omega_rad_s"]) for r in valid]
axes[0].plot(t_all, th_all, lw=0.7)
axes[0].set_ylabel("theta (rad)")
axes[0].set_title("%s: theta / omega  (valid %d frames)" % (RUN, len(valid)))
axes[0].grid(alpha=0.3)
axes[1].plot(t_all, om_all, lw=0.7, color="tab:blue")
axes[1].set_ylabel("omega (rad/s)")
axes[1].set_xlabel("time (s)")
axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_states.png"), dpi=130)
plt.close()
print("saved fig_states.png")

# ---------------- 距离曲线 ----------------
fig, axes = plt.subplots(3, 1, figsize=(15, 10), sharex=True)
for ax, plate in zip(axes, ["minus", "middle", "plus"]):
    raw = [(fnum(r["time_s"]), fnum(r["distance_raw_m"]))
           for r in obs if r["plate_id"] == plate
           and fnum(r["distance_raw_m"]) is not None]
    fil = [(fnum(r["time_s"]), fnum(r["distance_filtered_m"]))
           for r in obs if r["used_for_distance_filter"] == "1"
           and fnum(r["distance_filtered_m"]) is not None]
    ax.scatter([p[0] for p in raw], [p[1] for p in raw], s=4, c="gray",
               alpha=0.5, label="distance_raw")
    if fil:
        fil.sort()
        ax.plot([p[0] for p in fil], [p[1] for p in fil], "r-", lw=1.2,
                label="distance_filtered")
    ax.set_ylabel("%s dist (m)" % plate)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
axes[2].set_xlabel("time (s)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_distance.png"), dpi=130)
plt.close()
print("saved fig_distance.png")

# ---------------- 模型残差 ----------------
res_list = []
for r in obs:
    if r["used_for_state"] != "1":
        continue
    st = state_by_fid.get(int(r["frame_id"]))
    if st is None:
        continue
    mdl = model_of(st)
    p = np.array([fnum(r["tvec_x_m"]), fnum(r["tvec_y_m"]), fnum(r["tvec_z_m"])])
    lv = LEVEL_OF[r["plate_id"]]
    res_list.append(float(np.linalg.norm(p - mdl.predict(lv, fnum(r["time_s"])))))
res_arr = np.array(res_list)
print("模型残差: n=%d 中位=%.1fmm 均值=%.1fmm p90=%.1fmm"
      % (len(res_arr), np.median(res_arr) * 1000, res_arr.mean() * 1000,
         np.percentile(res_arr, 90) * 1000))

# ---------------- 示例帧：角点 + P_i 投影 ----------------
ex_fid = a_rec[0]
ex_state = state_by_fid.get(ex_fid)
ex_obs = [r for r in obs if int(r["frame_id"]) == ex_fid and r["used_for_state"] == "1"]
if ex_state and ex_obs:
    cap = cv2.VideoCapture(VIDEO_PATH)
    cap.set(cv2.CAP_PROP_POS_FRAMES, ex_fid)
    ok, frame = cap.read()
    cap.release()
    mdl = model_of(ex_state)
    vis = frame.copy()
    for r in ex_obs:
        lv = LEVEL_OF[r["plate_id"]]
        P_i = mdl.predict(lv, fnum(r["time_s"])).reshape(1, 1, 3)
        proj, _ = cv2.projectPoints(P_i, np.zeros(3), np.zeros(3), K, D)
        pu, pv = proj.reshape(2)
        corners = [(fnum(r["corner%d_u_px" % i]), fnum(r["corner%d_v_px" % i]))
                   for i in range(4)]
        pts = np.int32(np.round(corners)).reshape(-1, 1, 2)
        cv2.polylines(vis, [pts], True, (0, 255, 255), 1)
        for (u, v) in corners:
            cv2.circle(vis, (int(u), int(v)), 2, (0, 255, 0), -1)
        cv2.drawMarker(vis, (int(round(pu)), int(round(pv))), (0, 0, 255),
                       cv2.MARKER_CROSS, 10, 2)
        cv2.putText(vis, "P_i(%s)" % r["plate_id"], (int(pu) + 8, int(pv) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        rp = fnum(r["reprojection_error_px"])
        cv2.putText(vis, "f%d %s reproj=%.2fpx" % (ex_fid, r["plate_id"], rp),
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cu = np.mean([c[0] for c in corners])
        cv_ = np.mean([c[1] for c in corners])
    imwrite_unicode(os.path.join(OUT, "example_frame.png"), vis)
    x0, y0 = int(max(0, cu - 90)), int(max(0, cv_ - 70))
    x1, y1 = int(min(vis.shape[1], cu + 90)), int(min(vis.shape[0], cv_ + 70))
    crop = vis[y0:y1, x0:x1]
    big = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_NEAREST)
    imwrite_unicode(os.path.join(OUT, "example_frame_zoom.png"), big)

# ---------------- stats.txt ----------------
n_dec = len(states)
n_valid = len(valid)
stat_count = {}
for r in states:
    stat_count[r["state_status"]] = stat_count.get(r["state_status"], 0) + 1
segs = sorted(set(int(r["segment_id"]) for r in valid))
with open(os.path.join(OUT, "stats.txt"), "w", encoding="utf-8") as fh:
    fh.write("run=%s\n" % RUN)
    fh.write("decoded_frames=%d\n" % n_dec)
    fh.write("valid_frames=%d\n" % n_valid)
    fh.write("valid_ratio=%.4f\n" % (n_valid / max(n_dec, 1)))
    for k, v in sorted(stat_count.items()):
        fh.write("status_%s=%d\n" % (k, v))
    fh.write("segments=%s\n" % (",".join(str(s) for s in segs)))
    if os.path.exists(runlog):
        for line in open(runlog, encoding="utf-8"):
            if line.startswith(("mapping_", "selected_", "final_segment",
                                "final_model", "fps_used", "frames_")):
                fh.write(line)
    fh.write("residual_n=%d\n" % len(res_arr))
    fh.write("residual_median_m=%.6f\n" % np.median(res_arr))
    fh.write("residual_mean_m=%.6f\n" % res_arr.mean())
    fh.write("residual_p90_m=%.6f\n" % np.percentile(res_arr, 90))
    fh.write("omega_mean=%.5f\n" % np.mean(om_all))
    fh.write("omega_std=%.5f\n" % np.std(om_all))
    fh.write("handover_ok_count=%d\n" % len(hand_list))
    for a, b, dt in hand_list:
        fh.write("handover f%d(%s)->f%d(%s) dt_ms=%.0f\n"
                 % (a[0], a[3], b[0], b[3], dt * 1000))
print("saved stats.txt")
