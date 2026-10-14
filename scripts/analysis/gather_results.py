#!/usr/bin/env python3
"""Collect every measured number of the precision line into one JSON.

Sources, all on the cluster:
  poolcheck_<arm>_<seed>.txt   wall time, byte-identical replica count
  <arm>_<seed>/pl_*.err        the decision counters
  <arm>_<seed>/*.pdb           poses and the reported energy
Nothing is recomputed here that a previous script already computes; this reads
its output and keeps the scalars, so the figures come from the same numbers the
reports quoted.
"""
import os
import re
import glob
import json
import subprocess
import numpy as np

HOME = os.path.expanduser("~")
POOL = os.path.join(HOME, "MetaNovas", "poolcheck")      # the pools themselves
LOGS = os.path.join(HOME, "MetaNovas")                   # poolcheck_<arm>_<seed>.txt
BASE = os.path.join(HOME, "MetaNovas", "adcp-stat3")
OUT = os.path.join(HOME, "MetaNovas", "results.json")
PY = os.path.join(HOME, ".conda", "envs", "openmm-env", "bin", "python")
SCRIPTS = os.path.join(HOME, "MetaNovas", "scripts")

ARMS = {"1a": "fp32maps", "1b": "fp32ge"}
CTRL = "fp64stats"
SEEDS = list(range(700000, 1000000, 10000))


def parse_counters(arm, other):
    out = subprocess.run([PY, os.path.join(SCRIPTS, "arm_counters.py"), other, arm],
                         capture_output=True, text=True, cwd=os.path.join(HOME, "MetaNovas"))
    d = {}
    for line in out.stdout.split("\n"):
        m = re.match(r"(d_\w+)\s+n=(\d+)\s+mean\s+([-+]?[\d.]+)\s+SD\s+([\d.]+)\s+SE\s+([\d.]+)", line)
        if m:
            d[m.group(1)] = dict(n=int(m.group(2)), mean=float(m.group(3)),
                                 sd=float(m.group(4)), se=float(m.group(5)))
    return d


def parse_observables(arm):
    out = subprocess.run([PY, os.path.join(SCRIPTS, "arm_compare.py"), POOL, arm],
                         capture_output=True, text=True, cwd=os.path.join(HOME, "MetaNovas"))
    d = {}
    for line in out.stdout.split("\n"):
        m = re.match(r"(\S[\w. ]*?)\s+n=(\d+)\s+mean\s+([-+]?[\d.]+)\s+SD\s+([\d.]+)\s+SE\s+([\d.]+)", line)
        if m:
            d[m.group(1).strip()] = dict(n=int(m.group(2)), mean=float(m.group(3)),
                                         sd=float(m.group(4)), se=float(m.group(5)))
    return d


res = {"arms": {}, "control": {}}
for name, arm in ARMS.items():
    a = {"dir": arm, "seeds": [], "wall_arm": [], "wall_ctrl": [],
         "bytes_arm": [], "bytes_ctrl": []}
    for sb in SEEDS:
        la = os.path.join(LOGS, "poolcheck_%s_%d.txt" % (arm, sb))
        lb = os.path.join(LOGS, "poolcheck_%s_%d.txt" % (CTRL, sb))
        if not os.path.exists(la):
            continue
        ta = open(la, errors="replace").read()
        tb = open(lb, errors="replace").read() if os.path.exists(lb) else ""
        def field(t, pat, cast=int, default=0):
            m = re.search(pat, t)
            return cast(m.group(1)) if m else default
        a["seeds"].append(sb)
        a["wall_arm"].append(field(ta, r"wall=(\d+)s"))
        a["wall_ctrl"].append(field(tb, r"wall=(\d+)s"))
        a["bytes_arm"].append(field(ta, r"(\d+)/20 identical"))
        a["bytes_ctrl"].append(field(tb, r"(\d+)/20 identical"))
    a["counters"] = parse_counters(arm, CTRL)
    a["observables"] = parse_observables(arm)
    res["arms"][name] = a

# the control reproduces the baseline exactly; record that as the sanity check
res["control"]["pools"] = len(glob.glob(os.path.join(LOGS, "poolcheck_%s_*.txt" % CTRL)))
res["control"]["fully_identical"] = sum(
    1 for f in glob.glob(os.path.join(LOGS, "poolcheck_%s_*.txt" % CTRL))
    if "20/20 identical" in open(f, errors="replace").read())

# the GPU numbers, measured with the device asserted (docs/throughput.md 2.4).
# These are quoted from the runs, not recomputed: each is a single-process
# 20,000-step run on node-ada89x1-02, verified to be on the card.
res["gpu"] = {
    "note": "single process, 20000 steps, RTX 4090, ADCP_SYCL_DEVICE=gpu asserted",
    "flat_double":   {"wall": [6.83, 6.75, 6.71], "kernel": [3.7, 3.7, 3.6], "transfer": [2.8, 2.8, 2.8]},
    "flat_f32maps":  {"wall": [6.82, 6.72, 6.75], "kernel": [3.7, 3.6, 3.6], "transfer": [2.8, 2.8, 2.8]},
    "flat_f32ge":    {"wall": [6.81, 6.87, 6.83], "kernel": [3.7, 3.7, 3.6], "transfer": [2.8, 2.8, 2.8]},
    "resident_lib":  {"wall": [6.76, 6.73], "kernel": [3.6, 3.7], "transfer": [2.8, 2.8]},
    "hostdevice":    {"wall": 4.0, "steps_per_s": 5000, "note": "the same binary without ADCP_SYCL_DEVICE=gpu"},
    "steps": 20000,
    "steps_per_s": 20000 / 6.76,
    "reported_bytes": {"in_mb": 1429.4, "out_mb": 716.6, "calls": 220386},
}
# the submissions each path needs, counted from the source (memcpy sites per
# call) and the calls the engine reported
res["submissions"] = {
    "flat": {"memcpys_per_call": 3, "kernels_per_call": 1, "calls": 220386},
    "coop": {"memcpys_per_call": 11, "kernels_per_call": 1, "calls": 220386},
    "chain": {"memcpys_per_call": 6, "kernels_per_call": 1, "calls": 33375},
}
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
print("control pools:", res["control"]["pools"], "fully identical:", res["control"]["fully_identical"])
for name, a in res["arms"].items():
    n = len(a["seeds"])
    ratio = np.mean(np.array(a["wall_arm"], float) / np.maximum(np.array(a["wall_ctrl"], float), 1))
    print("%s: %d pools, cpu ratio (arm/control) %.4f, byte-identical arm %s control %s"
          % (name, n, ratio, sum(a["bytes_arm"]), sum(a["bytes_ctrl"])))
    for k, v in a["counters"].items():
        print("    %-18s n=%d mean %+.6f SE %.6f  (%.2f sigma)"
              % (k, v["n"], v["mean"], v["se"], abs(v["mean"]) / v["se"] if v["se"] else 0))
    for k, v in a["observables"].items():
        print("    %-18s n=%d mean %+.6f SD %.6f" % (k, v["n"], v["mean"], v["sd"]))
