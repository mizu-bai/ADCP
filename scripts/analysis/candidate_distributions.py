#!/usr/bin/env python3
"""The distributions over all candidate poses, not just the reported one.

Three sets of samples per arm:
  all candidates     every MODEL in every replica pdb, CA-RMSD to the native
                     peptide (cheap: numpy on the coordinates)
  the reported pose  the top-ranked model of each pool, DockQ
  the pool reach     the closest model of each pool, DockQ

Arms: the stored baseline, the fp64 control (which must equal the baseline), and
the float-map arm.  Figures into ~/MetaNovas/figs_arm/.
"""
import os
import re
import glob
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.expanduser("~/MetaNovas/adcp-stat3")
POOL = os.path.expanduser("~/MetaNovas/poolcheck")
REF = os.path.expanduser("~/MetaNovas/adcp-cluster/3NJG")
OUT = os.path.expanduser("~/MetaNovas/figs_arm")
DOCKQ = os.path.expanduser("~/.conda/envs/openmm-env/bin/DockQ")
os.makedirs(OUT, exist_ok=True)


def read_lines(p):
    with open(p, errors="replace") as fh:
        return [l.rstrip("\n") for l in fh]


def atoms(lines):
    return [l for l in lines if l.startswith("ATOM")]


def set_chain(lines, ch):
    return [l[:21] + ch + l[22:] if l.startswith("ATOM") else l for l in lines]


def ca(lines):
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                     for l in lines
                     if l.startswith("ATOM") and l[12:16].strip() == "CA"])


ENE = re.compile(r"Energy = totalE\s+(-?[\d.]+)\s+\(\s*diagnolE\s+(-?[\d.]+)"
                 r"\s+extE\s+(-?[\d.]+)")


def models(path):
    """the MODEL blocks of a pool pdb, each with the energies that rank it"""
    out, cur, pend, tot, ext = [], None, None, [], []
    for line in open(path, errors="replace"):
        if line.startswith("MODEL"):
            cur, pend = [], None
        elif line.startswith("ENDMDL"):
            if cur is not None:
                pend = cur
            cur = None
        elif cur is not None and line.startswith("ATOM"):
            cur.append(line)
        elif cur is None and pend is not None:
            m = ENE.search(line)
            if m:
                out.append(pend)
                tot.append(float(m.group(1)))
                ext.append(float(m.group(3)))
                pend = None
    return out, np.array(tot), np.array(ext)


def rmsd(a, b):
    n = min(len(a), len(b))
    if n == 0:
        return np.nan
    return float(np.sqrt(((a[:n] - b[:n]) ** 2).sum() / n))


def dockq_of_complex(model_atoms, nat):
    work = os.path.join(OUT, "dq_work")
    os.makedirs(work, exist_ok=True)
    mc = os.path.join(work, "m.pdb")
    with open(mc, "w") as fh:
        fh.write("\n".join(model_atoms) + "\nTER\n")
    try:
        p = subprocess.run([DOCKQ, "--capri_peptide", "--short", "--mapping", MAPPING,
                            mc, nat], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return np.nan
    for line in ((p.stdout or "") + (p.stderr or "")).split("\n"):
        if line.startswith("DockQ "):
            d = dict(re.findall(r"(\w+) ([\d.]+)", line))
            return float(d["DockQ"]) if "DockQ" in d else np.nan
    return np.nan


rec = read_lines(os.path.join(REF, "recH.pdb"))
rec_atoms = atoms(rec)
nat_pep = set_chain(atoms(read_lines(os.path.join(REF, "pepH.pdb"))), "P")
rch = rec_atoms[0][21]
MAPPING = "%sP:%sP" % (rch, rch)
NAT_CA = ca(nat_pep)
work = os.path.join(OUT, "dq_work")
os.makedirs(work, exist_ok=True)
NAT = os.path.join(work, "native_complex.pdb")
with open(NAT, "w") as fh:
    fh.write("\n".join(rec_atoms + nat_pep) + "\nTER\n")

arms = [("baseline", BASE, "20x1000000_%d"),
        ("fp64 control", POOL, "fp64stats_%d"),
        ("1a float maps", POOL, "fp32maps_%d"),
        ("1b float arith", POOL, "fp32ge_%d")]

res = {}
for name, root, pat in arms:
    per_pool_all, per_pool_best, per_pool_top = [], [], []
    per_pool_good, per_pool_sb = [], []
    for sb in range(700000, 1000000, 10000):
        d = os.path.join(root, pat % sb)
        if not os.path.isdir(d):
            continue
        pool_rmsd = []
        pool_models = []
        for i in range(1, 21):
            p = os.path.join(d, "pl_%d.pdb" % i)
            if not os.path.exists(p):
                continue
            ms, tot, ext = models(p)
            for k, m in enumerate(ms):
                r = rmsd(ca(m), NAT_CA)
                if np.isfinite(r):
                    pool_rmsd.append(r)
            if len(ms):
                # keep every model's energies so the *pooled* choice can be made
                pool_models.append((ms, tot, ext))
        if not pool_rmsd:
            continue
        per_pool_all.append(np.array(pool_rmsd))
        per_pool_best.append(float(np.min(pool_rmsd)))
        per_pool_good.append(int(np.sum(np.array(pool_rmsd) < 2.0)))
        per_pool_sb.append(sb)
        # the reported pose is chosen over the whole pool, as the driver does
        if pool_models:
            best_k, best_v, best_m = -1, np.inf, None
            for ms, tot, ext in pool_models:
                k = int(np.argmin(0.25 * tot + 0.75 * ext))
                v = 0.25 * tot[k] + 0.75 * ext[k]
                if v < best_v:
                    best_v, best_m = v, ms[k]
            if best_m is not None:
                per_pool_top.append(dockq_of_complex(rec_atoms + set_chain(best_m, "P"), NAT))
    res[name] = dict(all=np.concatenate(per_pool_all) if per_pool_all else np.array([]),
                     best=np.array(per_pool_best), top=np.array(per_pool_top),
                     good=np.array(per_pool_good), sb=np.array(per_pool_sb),
                     pools=len(per_pool_best))
    print("%-13s pools %2d  candidates %6d  median rmsd %.2f  best-per-pool median %.2f"
          % (name, res[name]["pools"], len(res[name]["all"]),
             np.median(res[name]["all"]) if len(res[name]["all"]) else np.nan,
             np.median(res[name]["best"]) if len(res[name]["best"]) else np.nan))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
bins = np.arange(0, 20.5, 0.5)
for name, col in zip(res, ("#1f4e79", "#b06a00", "#2d6a2d", "#8b2f7a")):
    d = res[name]["all"]
    if len(d):
        axes[0].hist(d, bins=bins, histtype="step", lw=1.6, color=col,
                     label="%s (n=%d)" % (name, len(d)), density=True)
axes[0].set_xlim(0, 15)
axes[0].axvline(2.0, color="#b00", ls="--", lw=1)
axes[0].set_xlabel("CA-RMSD to the native peptide (A)")
axes[0].set_ylabel("density")
axes[0].set_title("all candidate poses in every pool", fontsize=10)
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

for name, col in zip(res, ("#1f4e79", "#b06a00", "#2d6a2d", "#8b2f7a")):
    d = res[name]["best"]
    if len(d):
        axes[1].hist(d, bins=bins, histtype="step", lw=1.6, color=col,
                     label="%s (n=%d)" % (name, len(d)), density=True)
axes[1].set_xlim(0, 6)
axes[1].axvline(2.0, color="#b00", ls="--", lw=1)
axes[1].set_xlabel("CA-RMSD of the closest pose in the pool (A)")
axes[1].set_title("pool reach (generation)", fontsize=10)
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

d = np.concatenate([res[n]["top"] for n in res if len(res[n]["top"])])
axes[2].hist(d, bins=np.arange(0, 1.05, 0.05), color="#2d6a2d", alpha=0.85)
axes[2].axvline(0.23, color="#b00", ls="--", lw=1, label="0.23")
axes[2].set_xlabel("DockQ of the reported pose")
axes[2].set_ylabel("pools")
axes[2].set_title("pool-reported pose, all arms pooled (n=%d)" % len(d), fontsize=10)
axes[2].legend(fontsize=8)
axes[2].grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "candidate_distributions.png"), dpi=150)
print()
for name in res:
    d, b = res[name]["all"], res[name]["best"]
    if not len(d):
        continue
    print("%-13s candidates %6d  median %.2f  p10 %.2f  p90 %.2f | under 2 A: %.1f%% | reach<2A %d/%d"
          % (name, len(d), np.median(d), np.percentile(d, 10), np.percentile(d, 90),
             100 * np.mean(d < 2.0), int((b < 2.0).sum()), len(b)))
# the good-pose count per pool, paired by seed: is the 2.0 vs 1.8 % tail real?
print()
if "float maps" in res and "fp64 control" in res:
    a = dict(zip(res["fp64 control"]["sb"], res["fp64 control"]["good"]))
    b = dict(zip(res["float maps"]["sb"], res["float maps"]["good"]))
    common = sorted(set(a) & set(b))
    d = np.array([b[s] - a[s] for s in common], dtype=float)
    print("good poses (<2 A) per pool, paired by seed, n=%d" % len(common))
    print("  fp64 control: mean %.1f  total %d" % (np.mean([a[s] for s in common]), sum(a[s] for s in common)))
    print("  float maps:   mean %.1f  total %d" % (np.mean([b[s] for s in common]), sum(b[s] for s in common)))
    print("  paired difference: mean %+.2f  SD %.2f  SE %.2f  -> %.2f sigma"
          % (d.mean(), d.std(), d.std() / np.sqrt(len(d)),
             abs(d.mean()) / (d.std() / np.sqrt(len(d))) if d.std() else 0))
    print("  pools where the count moved: %d of %d (%d up, %d down)"
          % (int((d != 0).sum()), len(d), int((d > 0).sum()), int((d < 0).sum())))
print()
print("figure:", os.path.join(OUT, "candidate_distributions.png"))
