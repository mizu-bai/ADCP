#!/usr/bin/env python3
"""The two summary figures for the precision line and for the GPU budget.

Everything drawn here is a measured number: the CPU ratios are the engines' own
per-replica seconds over 30 paired pools, the counters are paired differences
with their 2-sigma bands, the poses come from pose_*.json, and the GPU budget is
the device-asserted 20,000-step run.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HOME = os.path.expanduser("~")
OUT = os.path.join(HOME, "MetaNovas", "figs_arm")
os.makedirs(OUT, exist_ok=True)
R = json.load(open(os.path.join(HOME, "MetaNovas", "results.json")))

# --- CPU: the engines' own seconds, measured with engine_seconds.sh ---------
cpu = {"1a\nfloat maps": (111875, 107373, 30), "1b\nfloat arith": (103035, 103139, 29)}

# --- the GPU budget, device asserted, 20,000 steps -------------------------
g = R["gpu"]
kern = np.mean(g["flat_double"]["kernel"])
tran = np.mean(g["flat_double"]["transfer"])
wall = np.mean(g["flat_double"]["wall"])
host = wall - kern - tran

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
a = ax[0]
names = list(cpu)
ratios = [cpu[k][0] / cpu[k][1] for k in names]
bars = a.bar(names, ratios, color=["#b06a00", "#2d6a2d"], width=0.5)
a.axhline(1.0, color="#333", lw=1)
for b, k in zip(bars, names):
    a.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.004,
           "%+.1f%%\n(%d pools)" % (100 * (cpu[k][0] / cpu[k][1] - 1), cpu[k][2]),
           ha="center", fontsize=9)
a.set_ylim(0.95, 1.07)
a.set_ylabel("engine seconds, arm / fp64 control")
a.set_title("CPU speed: 1a pays for the conversions,\n1b removes them again", fontsize=10)
a.grid(axis="y", alpha=0.3)

a = ax[1]
labels = ["1a", "1b"]
means = [R["arms"]["1a"]["counters"]["d_accept_rate"]["mean"],
         R["arms"]["1b"]["counters"]["d_accept_rate"]["mean"]]
ses = [R["arms"]["1a"]["counters"]["d_accept_rate"]["se"],
       R["arms"]["1b"]["counters"]["d_accept_rate"]["se"]]
x = np.arange(len(labels))
a.bar(x, means, yerr=[2 * s for s in ses], capsize=6,
      color=["#b06a00", "#2d6a2d"], width=0.45)
a.axhline(0, color="#333", lw=1)
for i, (m, s, n) in enumerate(zip(means, ses,
                                  [R["arms"]["1a"]["counters"]["d_accept_rate"]["n"],
                                   R["arms"]["1b"]["counters"]["d_accept_rate"]["n"]])):
    up = 1 if m >= 0 else -1
    a.text(i, m + up * (2 * s + 0.00018),
           "%.2f sigma\nn=%d" % (abs(m) / s, n), ha="center", fontsize=9,
           va="bottom" if up > 0 else "top")
a.set_ylim(-0.00085, 0.00175)
a.set_xticks(x); a.set_xticklabels(labels)
a.set_ylabel("paired difference in acceptance rate")
a.set_title("decisions: within two sigma of zero,\nwhich is a re-draw, not a shift", fontsize=10)
a.grid(axis="y", alpha=0.3)

a = ax[2]
names, vals, ns = [], [], []
for arm, tag in (("1a", "1a float maps"), ("1b", "1b float arith")):
    f = os.path.join(OUT, "pose_%s.json" % ("fp32maps" if arm == "1a" else "fp32ge"))
    if os.path.exists(f):
        d = json.load(open(f))
        names.append(arm); vals.append(d["mean_atom_same"]); ns.append(d["pools"])
bars = a.bar(names, vals, color=["#b06a00", "#2d6a2d"], width=0.45)
a.axhline(20, color="#666", ls=":", lw=1)
for b, v, n in zip(bars, vals, ns):
    a.text(b.get_x() + b.get_width() / 2, v + 0.25, "%.1f/20\n(%d pools)" % (v, n),
           ha="center", fontsize=9)
a.set_ylim(0, 21.6)
a.set_ylabel("replicas whose ATOM records are identical")
a.set_title("poses: 1b perturbs 3.6x more than 1a\n(2965 energy lines per pool against 814)", fontsize=10)
a.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "summary_precision.png"), dpi=150)
print("wrote summary_precision.png")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
a = ax[0]
parts = [kern, tran, host]
lab = ["kernel %.1f s" % kern, "transfer %.1f s" % tran, "host %.2f s" % host]
a.pie(parts, labels=lab, colors=["#1f4e79", "#b06a00", "#999"],
      autopct=lambda p: "%.0f%%" % p, textprops={"fontsize": 9})
a.set_title("where a GPU step goes\n(20,000 steps, device asserted)", fontsize=10)

a = ax[1]
rate = (g["reported_bytes"]["in_mb"] + g["reported_bytes"]["out_mb"]) / 1024 / tran
a.bar(["measured", "PCIe 4.0 x16"], [rate, 25.0], color=["#b06a00", "#1f4e79"], width=0.45)
for i, v in enumerate([rate, 25.0]):
    a.text(i, v + 0.6, "%.2f GB/s" % v, ha="center", fontsize=10)
a.set_ylim(0, 29)
a.set_ylabel("GB/s")
a.set_title("the link is idle: the transfer is\noverhead-bound, not bandwidth-bound", fontsize=10)
a.grid(axis="y", alpha=0.3)

a = ax[2]
paths = list(R["submissions"])
calls = [R["submissions"][p]["calls"] for p in paths]
mems = [R["submissions"][p]["memcpys_per_call"] for p in paths]
tot = [c * (m + 1) for c, m in zip(calls, mems)]
a.bar(paths, tot, color=["#b06a00", "#8b2f7a", "#2d6a2d"], width=0.5)
for i, (t, c, m) in enumerate(zip(tot, calls, mems)):
    a.text(i, t * 1.02, "%.1fk round trips\n%d calls x %d" % (t / 1000, c, m + 1),
           ha="center", fontsize=9)
a.set_ylabel("host-device round trips per 20k steps")
a.set_title("the real lever: the chain kernel needs\n13x fewer calls", fontsize=10)
a.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "summary_gpu.png"), dpi=150)
print("wrote summary_gpu.png")
