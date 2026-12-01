# -*- coding: utf-8 -*-
"""滤波定量测试曲线：参考值 / 观测 / 滤波输出（读 output/filter_test.csv）。"""
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = os.path.join(BASE, "output", "filter_test.csv")
OUT = os.path.join(BASE, "output", "plots")
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(CSV, encoding="utf-8")))
t = [float(r["time_s"]) for r in rows]
ref = [float(r["reference_m"]) for r in rows]
obs = [float(r["observed_m"]) for r in rows]
fil = [float(r["filtered_m"]) for r in rows]

fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(t, obs, ".", ms=3, color="gray", label="observed_m")
ax[0].plot(t, ref, "-", color="tab:green", lw=1.2, label="reference_m")
ax[0].plot(t, fil, "-", color="tab:red", lw=1.4, label="filtered_m")
ax[0].set_ylabel("distance (m)")
ax[0].set_title("1-D distance filter quantitative test (n=0..600, 100 Hz)")
ax[0].legend(loc="lower right", fontsize=9)
ax[0].grid(alpha=0.3)

ax[1].plot(t, [o - r for o, r in zip(obs, ref)], ".", ms=3, color="gray",
           label="obs - ref")
ax[1].plot(t, [f - r for f, r in zip(fil, ref)], "-", color="tab:red", lw=1.3,
           label="filtered - ref")
ax[1].axhline(0, color="k", lw=0.6)
ax[1].set_xlabel("time (s)")
ax[1].set_ylabel("error (m)")
ax[1].legend(loc="upper right", fontsize=9)
ax[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "filter_test.png"), dpi=130)
print("saved", os.path.join(OUT, "filter_test.png"))
