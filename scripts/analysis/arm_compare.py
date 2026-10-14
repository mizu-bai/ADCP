#!/usr/bin/env python3
"""Paired comparison of an experimental arm against the stored baseline.

Both arms are the same seed bases, so the comparison is paired: the engine is
deterministic, which means a re-run of the baseline would be *identical* and any
non-zero paired difference is a real consequence of the change under test.  What
the comparison asks is therefore not "is there a difference" but "do the
differences look like a re-draw (mean zero) or a bias (mean non-zero)".

Reads
  <baseline>/<cfg>_<seed>/pl.log + pl.pdb     the stored pools
  <arm>/<seed>/pl.log + pl.pdb                the arm's pools (poolcheck layout)

Writes, into <outdir>
  paired_<observable>.png   per-seed lines for both arms, and the difference
  paired_summary.txt        mean +- SE of each paired difference, and the
                            per-pool bit-identity counts if the arm's log has them

usage: arm_compare.py <arm-root> [baseline-root] [outdir]
"""
import os
import re
import sys
import glob
import subprocess
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ARM = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/MetaNovas/poolcheck")
BASE = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/MetaNovas/adcp-stat3")
OUT = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/MetaNovas/figs_arm")
CFG = "20x1000000"
os.makedirs(OUT, exist_ok=True)

ROW = re.compile(r"^\s*(\d+)\s+(-?[\d.]+)\s+([\d.Na]+)\s+([\d.Na]+)\s+(\d+)\s+([\d.Na]+)\s+([\d.Na]+)\s+(-?[\d.]+)\s+(\d+)\s*$")
ENE = re.compile(r"Energy = totalE\s+(-?[\d.]+)\s+\(\s*diagnolE\s+(-?[\d.]+)\s+extE\s+(-?[\d.]+)")
STATS = re.compile(r"ADCP stats: moves (\d+)\s+accept (\d+)\s+transaccept (\d+)\s+reject (\d+)"
                   r"\s+accept_rate ([\d.]+)\s+transopt calls (\d+)\s+steps (\d+)\s+commits (\d+)")


def num(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def pllog(path):
    rows = []
    if not os.path.exists(path):
        return rows
    for line in open(path, errors="replace"):
        m = ROW.match(line)
        if m:
            rows.append((int(m.group(1)), num(m.group(2)), num(m.group(3)), num(m.group(4)),
                         int(m.group(5)), num(m.group(6)), num(m.group(7)), num(m.group(8))))
    return rows


def read_lines(path):
    with open(path, errors="replace") as fh:
        return [l.rstrip("\n") for l in fh]


def atoms(lines):
    return [l for l in lines if l.startswith("ATOM")]


def set_chain(lines, ch):
    return [l[:21] + ch + l[22:] if l.startswith("ATOM") else l for l in lines]


def load_pool(path):
    models, tot, ext, cur, pend = [], [], [], None, None
    for line in open(path, errors="replace"):
        if line.startswith("MODEL"):
            cur, pend = [], None
        elif line.startswith("ENDMDL"):
            if cur is not None:
                pend = cur
            cur = None
        elif cur is not None and line.startswith("ATOM"):
            cur.append(line.rstrip("\n"))
        elif cur is None and pend is not None:
            m = ENE.search(line)
            if m:
                models.append(pend); tot.append(float(m.group(1))); ext.append(float(m.group(3)))
                pend = None
    return models, np.array(tot), np.array(ext)


def dockq(model, native, mapping):
    try:
        p = subprocess.run([os.path.expanduser("~/.conda/envs/openmm-env/bin/DockQ"),
                            "--capri_peptide", "--short", "--mapping", mapping, model, native],
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return np.nan
    for line in ((p.stdout or "") + (p.stderr or "")).split("\n"):
        if line.startswith("DockQ "):
            d = dict(re.findall(r"(\w+) ([\d.]+)", line))
            return float(d["DockQ"]) if "DockQ" in d else np.nan
    return np.nan


def report_pose(d, work, tag, rec, nat, mapping):
    """the pose the driver would report: argmin of 0.25*totE + 0.75*extE"""
    pool = os.path.join(d, "pl.pdb")
    if not os.path.exists(pool):
        return np.nan
    models, tot, ext = load_pool(pool)
    if not len(models):
        return np.nan
    k = int(np.argmin(0.25 * tot + 0.75 * ext))
    mc = os.path.join(work, "sel_%s.pdb" % tag)
    with open(mc, "w") as fh:
        fh.write("\n".join(atoms(rec) + set_chain(models[k], "P")) + "\nTER\n")
    v = dockq(mc, nat, mapping)
    os.unlink(mc)
    return v


def main():
    ref = os.path.expanduser("~/MetaNovas/adcp-cluster/3NJG")
    rec = read_lines(os.path.join(ref, "recH.pdb"))
    nat_pep = set_chain(atoms(read_lines(os.path.join(ref, "pepH.pdb"))), "P")
    rch = atoms(rec)[0][21]
    mapping = "%sP:%sP" % (rch, rch)
    work = os.path.join(OUT, "work"); os.makedirs(work, exist_ok=True)
    nat = os.path.join(work, "native_complex.pdb")
    with open(nat, "w") as fh:
        fh.write("\n".join(atoms(rec) + nat_pep) + "\nTER\n")

    # the pools live as <root>/<arm>_<seed> (each arm its own directory, so two
    # arms of the same seed cannot overwrite each other)
    seeds = []
    for d in sorted(glob.glob(os.path.join(ARM, "*-*")) + glob.glob(os.path.join(ARM, "*"))):
        m = re.match(r"(?:.*_)?(\d{6})$", os.path.basename(d))
        if m and os.path.isdir(d) and os.path.exists(os.path.join(d, "pl.log")) and int(m.group(1)) not in seeds:
            seeds.append(int(m.group(1)))
    seeds.sort()
    if not seeds:
        print("no arm pools under", ARM); return
    armdir = {}
    for d in glob.glob(os.path.join(ARM, "*")):
        m = re.match(r"(?:.*_)?(\d{6})$", os.path.basename(d))
        if m and os.path.isdir(d):
            armdir[int(m.group(1))] = d
    print("arm:", ARM, " (", len(armdir), "pools )")
    print("seeds:", len(seeds), seeds[:3], "...", seeds[-1])
    print()
    print("seed      base_score  arm_score   d_score | base_rmsd arm_rmsd  d_rmsd | base_DockQ arm_DockQ d_DockQ")
    rows = []
    for s in seeds:
        bd = os.path.join(BASE, "%s_%d" % (CFG, s))
        ad = armdir.get(s)
        br = pllog(os.path.join(bd, "pl.log"))
        ar = pllog(os.path.join(ad, "pl.log"))
        if not br or not ar:
            continue
        bq = report_pose(bd, work, "b%d" % s, rec, nat, mapping)
        aq = report_pose(ad, work, "a%d" % s, rec, nat, mapping)
        rows.append((s, br[0][1], ar[0][1], br[0][3], ar[0][3], bq, aq))
        print("%-9d %10.3f %10.3f %9.3f | %9.3f %8.3f %7.3f | %10.3f %8.3f %7.3f"
              % (s, br[0][1], ar[0][1], ar[0][1] - br[0][1],
                 br[0][3], ar[0][3], ar[0][3] - br[0][3], bq, aq, aq - bq))
    if not rows:
        print("nothing to compare"); return
    a = np.array(rows, dtype=float)
    names = ["score", "ref. rmsd", "DockQ"]
    diffs = [a[:, 2] - a[:, 1], a[:, 4] - a[:, 3], a[:, 6] - a[:, 5]]
    base = [a[:, 1], a[:, 3], a[:, 5]]
    armo = [a[:, 2], a[:, 4], a[:, 6]]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for ax, nm, d, b, c in zip(axes, names, diffs, base, armo):
        ok = np.isfinite(d)
        ax.plot(a[ok, 0], b[ok], "o-", ms=3, lw=0.8, color="#1f4e79", label="baseline")
        ax.plot(a[ok, 0], c[ok], "o-", ms=3, lw=0.8, color="#b06a00", label="arm")
        ax.set_xlabel("seed base"); ax.set_ylabel(nm)
        ax.set_title("%s: paired by seed\nmean difference %+.4f +- %.4f"
                     % (nm, np.mean(d[ok]), np.std(d[ok]) / np.sqrt(ok.sum())))
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "paired_observables.png"), dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, nm, d in zip(axes, names, diffs):
        ok = np.isfinite(d)
        ax.hist(d[ok], bins=11, color="#2d6a2d", alpha=0.85)
        ax.axvline(0, color="#b00", ls="--", lw=1)
        ax.set_xlabel("arm - baseline (%s)" % nm); ax.set_ylabel("seeds")
        ax.set_title("n=%d  mean %+.4f" % (ok.sum(), np.mean(d[ok])), fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "paired_differences.png"), dpi=150)
    plt.close(fig)

    lines = []
    for nm, d in zip(names, diffs):
        ok = np.isfinite(d)
        lines.append("%-10s n=%2d  mean %+8.4f  SD %7.4f  SE %7.4f  (2 sigma %+.4f)"
                     % (nm, ok.sum(), np.mean(d[ok]), np.std(d[ok]),
                        np.std(d[ok]) / np.sqrt(ok.sum()),
                        2 * np.std(d[ok]) / np.sqrt(ok.sum())))
    # bit identity, if poolcheck left its log next to the pools
    ids = []
    for f in glob.glob(os.path.expanduser("~/MetaNovas/poolcheck_*.txt")):
        for line in open(f, errors="replace"):
            m = re.search(r"pool (\d+).*?(\d+)/20 identical", line)
            if m:
                ids.append((int(m.group(1)), int(m.group(2))))
    if ids:
        same = sum(1 for _, n in ids if n == 20)
        lines.append("")
        lines.append("pools with all 20 replicas bit-identical to the baseline: %d of %d"
                     % (same, len(ids)))
    text = "\n".join(lines)
    print()
    print(text)
    with open(os.path.join(OUT, "paired_summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
