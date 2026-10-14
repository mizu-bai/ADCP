#!/usr/bin/env python3
"""The honest picture of what the float maps touched.

Byte identity is the wrong lens: the ranked energies are printed at six decimals,
so a 1e-6 shift in every energy guarantees that *every* file differs while every
pose is untouched.  So this counts three things per pool:

  atom   the ATOM records, i.e. the docked poses, compared line by line
  bytes  the whole file minus outfile_name
  energy lines that differ

Figure into ~/MetaNovas/figs_arm/pose_vs_bytes.png, numbers into the title.
"""
import os
import sys
import glob
import json
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

POOL = os.path.expanduser("~/MetaNovas/poolcheck")
ARM = sys.argv[1] if len(sys.argv) > 1 else "fp32maps"
BASE = os.path.expanduser("~/MetaNovas/adcp-stat3")
OUT = os.path.expanduser("~/MetaNovas/figs_arm")
os.makedirs(OUT, exist_ok=True)


def lines(path, pat=None):
    if not os.path.exists(path):
        return None
    with open(path, errors="replace") as fh:
        ls = fh.readlines()
    if pat is None:
        return [l for l in ls if not l.startswith("outfile_name")]
    return [l for l in ls if pat(l)]


rows = []
for d in sorted(glob.glob(os.path.join(POOL, ARM + "_*"))):
    seed = os.path.basename(d).split("_")[1]
    b = os.path.join(BASE, "20x1000000_" + seed)
    if not os.path.isdir(b):
        continue
    atom_same = byte_same = 0
    n = ediff = 0
    for i in range(1, 21):
        a = os.path.join(d, "pl_%d.pdb" % i)
        c = os.path.join(b, "pl_%d.pdb" % i)
        if not (os.path.exists(a) and os.path.exists(c)):
            continue
        n += 1
        la, lc = lines(a), lines(c)
        if la == lc:
            byte_same += 1
        aa = [x for x in la if x.startswith("ATOM")]
        ac = [x for x in lc if x.startswith("ATOM")]
        if aa == ac:
            atom_same += 1
        ea = [x for x in la if x.startswith("Energy =") or x.startswith("REMARK ENERGY")]
        ec = [x for x in lc if x.startswith("Energy =") or x.startswith("REMARK ENERGY")]
        ediff += sum(1 for x, y in zip(ea, ec) if x != y)
    if n:
        rows.append((int(seed), atom_same, byte_same, n, ediff))

if not rows:
    print("no pools found")
    raise SystemExit(0)

a = np.array(rows, dtype=float)
seeds, atom, byte, n, ediff = a[:, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4]
print("seed      poses identical   bytes identical   energy lines differing")
for s, x, y, m, e in rows:
    print("%-9d %2d/%2d             %2d/%2d             %d" % (s, x, m, y, m, e))
print()
print("pools whose poses are all 20/20 identical: %d of %d" % (int((atom == 20).sum()), len(rows)))
print("mean pose-identical replicas per pool:     %.1f of 20" % atom.mean())
print("mean byte-identical replicas per pool:     %.1f of 20  (the energy printout)" % byte.mean())
print("mean energy lines differing per pool:      %.0f" % ediff.mean())

fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
ax = axes[0]
w = 0.4
x = np.arange(len(rows))
ax.bar(x - w / 2, atom, w, color="#1f4e79", label="ATOM records (the poses)")
ax.bar(x + w / 2, byte, w, color="#b06a00", label="whole file (dominated by the energies)")
ax.axhline(20, color="#666", ls=":", lw=1)
ax.set_xticks(x[::2])
ax.set_xticklabels([int(s) for s in seeds][::2], rotation=45, fontsize=7)
ax.set_ylabel("replicas identical to the baseline (of 20)")
ax.set_xlabel("seed base")
ax.set_title("float maps: the poses are untouched, the printed energies are not", fontsize=10)
ax.legend(fontsize=8)
ax.set_ylim(0, 21)
ax.grid(axis="y", alpha=0.3)

ax = axes[1]
ax.hist(atom, bins=np.arange(-0.5, 21.5, 1), color="#1f4e79", alpha=0.85)
ax.axvline(20, color="#666", ls=":", lw=1)
ax.set_xlabel("pose-identical replicas per pool (of 20)")
ax.set_ylabel("pools")
ax.set_title("mean %.1f of 20;  %d of %d pools fully untouched"
             % (atom.mean(), int((atom == 20).sum()), len(rows)), fontsize=10)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "pose_vs_bytes_%s.png" % ARM), dpi=150)
print()
json.dump({"arm": ARM, "seeds": [r[0] for r in rows], "atom_same": [r[1] for r in rows],
           "byte_same": [r[2] for r in rows], "of": [r[3] for r in rows],
           "energy_diff": [r[4] for r in rows],
           "mean_atom_same": float(atom.mean()), "pools_all_same": int((atom == 20).sum()),
           "pools": len(rows)},
          open(os.path.join(OUT, "pose_%s.json" % ARM), "w"))
print("figure:", os.path.join(OUT, "pose_vs_bytes_%s.png" % ARM))
