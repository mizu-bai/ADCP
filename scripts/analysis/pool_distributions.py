#!/usr/bin/env python3
"""Draw the baseline distributions of the stored pools.

This is the reference picture that the narrowed arms (float maps, float
geometry) and the GPU arm will be compared against, so it is drawn entirely
from data that already exists: no engine runs, no cluster nodes.

What it reads
  ~/MetaNovas/adcp-stat3/<cfg>_<seed>/pl.log    the driver's ranked table
  ~/MetaNovas/adcp-stat3/<cfg>_<seed>/pl_N.out  per replica, for "best target energy"
  ~/MetaNovas/adcp-cluster/<target>/            the nine-target set
  recH.pdb + pepH.pdb for 3NJG                  the native reference, for DockQ

What it draws (PNG, into ~/MetaNovas/figs)
  1  the reported score per pool, by configuration
  2  the quality of the reported pose (ref. rmsd) per pool, by configuration
  3  score against seed base -- the seed-to-seed spread the paired design cancels
  4  the replicas' best energies inside pools -- the within-pool spread
  5  DockQ against ref. rmsd, which is what licenses reading DockQ off rmsd

usage: pool_distributions.py [outdir]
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

BASE = os.path.expanduser("~/MetaNovas")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE, "figs")
os.makedirs(OUT, exist_ok=True)

ROW = re.compile(r"^\s*(\d+)\s+(-?[\d.]+)\s+([\d.Na]+)\s+([\d.Na]+)\s+(\d+)\s+([\d.Na]+)\s+([\d.Na]+)\s+(-?[\d.]+)\s+(\d+)\s*$")
BEST = re.compile(r"best target energy\s+(-?[\d.]+)")


def num(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def read_pllog(path):
    """rows of the driver's ranked table: (mode, affinity, clust_rmsd, ref_rmsd,
    clust_size, rmsd_avg, best_rmsd, energy_avg, best_run)"""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, errors="replace") as fh:
        for line in fh:
            m = ROW.match(line)
            if m:
                rows.append((int(m.group(1)), num(m.group(2)), num(m.group(3)),
                             num(m.group(4)), int(m.group(5)), num(m.group(6)),
                             num(m.group(7)), num(m.group(8)), int(m.group(9))))
    return rows


def pools(root):
    """{cfg: {seed: dir}}"""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d):
            continue
        m = re.match(r"(.+)_(\d+)$", os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "pl.log")):
            continue
        out.setdefault(m.group(1), {})[int(m.group(2))] = d
    return out


def replica_best(d):
    """the 20 replicas' best target energies"""
    vals = {}
    for f in glob.glob(os.path.join(d, "pl_*.out")):
        m = re.search(r"pl_(\d+)\.out$", f)
        if not m:
            continue
        with open(f, errors="replace") as fh:
            for line in fh:
                mm = BEST.search(line)
                if mm:
                    vals[int(m.group(1))] = float(mm.group(1))
    return vals


def fig1_score(P):
    cfgs = sorted(P)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = [[r[1] for s in sorted(P[c]) for r in read_pllog(os.path.join(P[c][s], "pl.log"))[:1]]
            for c in cfgs]
    bp = ax.boxplot(data, labels=cfgs, widths=0.5, patch_artist=True,
                    boxprops=dict(facecolor="#cfe3f7"))
    for i, v in enumerate(data, start=1):
        ax.scatter(np.full(len(v), i) + np.random.uniform(-0.12, 0.12, len(v)), v,
                   s=14, color="#1f4e79", zorder=3)
    for i, v in enumerate(data, start=1):
        ax.text(i, ax.get_ylim()[0], " n=%d\n SD=%.2f" % (len(v), np.nanstd(v)),
                ha="center", va="bottom", fontsize=7, color="#444")
    ax.set_ylabel("reported score, mode 1 (kcal/mol)")
    ax.set_xlabel("configuration (replicas x steps)")
    ax.set_title("Stored pools, 3NJG: the score the driver reports")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "1_score_per_pool.png"), dpi=150)
    plt.close(fig)
    return {c: (len(v), float(np.nanmean(v)), float(np.nanstd(v))) for c, v in zip(cfgs, data)}


def fig2_rmsd(P):
    cfgs = sorted(P)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    data = [[r[3] for s in sorted(P[c]) for r in read_pllog(os.path.join(P[c][s], "pl.log"))[:1]]
            for c in cfgs]
    ax.boxplot(data, labels=cfgs, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#d9f0d3"))
    for i, v in enumerate(data, start=1):
        ax.scatter(np.full(len(v), i) + np.random.uniform(-0.12, 0.12, len(v)), v,
                   s=14, color="#2d6a2d", zorder=3)
    ax.axhline(2.0, color="#b00", ls="--", lw=1, label="2 A (a good pose)")
    ax.set_ylabel("ref. rmsd of the reported pose (A)")
    ax.set_xlabel("configuration")
    ax.set_title("Stored pools, 3NJG: quality of the pose that would be reported")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "2_rmsd_per_pool.png"), dpi=150)
    plt.close(fig)
    return {c: (len(v), float(np.nanmean(v)), float(np.nanstd(v))) for c, v in zip(cfgs, data)}


def fig3_seed(P):
    cfgs = sorted(P)
    fig, axes = plt.subplots(len(cfgs), 1, figsize=(9, 2.4 * len(cfgs)), sharex=True)
    if len(cfgs) == 1:
        axes = [axes]
    for ax, c in zip(axes, cfgs):
        seeds = sorted(P[c])
        y = [read_pllog(os.path.join(P[c][s], "pl.log"))[0][1] for s in seeds]
        ax.plot(seeds, y, "o-", ms=4, lw=1, color="#1f4e79")
        ax.set_ylabel("score")
        ax.set_title("%s: score against seed base (this spread is what pairing removes)" % c,
                     fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("seed base")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "3_score_vs_seed.png"), dpi=150)
    plt.close(fig)


def fig4_within(P, n_pools=6):
    cfg = sorted(P)[0]
    seeds = sorted(P[cfg])[:n_pools]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    data, labels = [], []
    for s in seeds:
        v = list(replica_best(P[cfg][s]).values())
        if v:
            data.append(v)
            labels.append(str(s))
    ax.boxplot(data, labels=labels, widths=0.5, patch_artist=True,
               boxprops=dict(facecolor="#f7e3cf"))
    ax.set_ylabel("best target energy per replica")
    ax.set_xlabel("seed base")
    ax.set_title("%s: spread inside a pool (20 replicas)" % cfg)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "4_within_pool.png"), dpi=150)
    plt.close(fig)


ENE = re.compile(r"Energy = totalE\s+(-?[\d.]+)\s+\(\s*diagnolE\s+(-?[\d.]+)"
                 r"\s+extE\s+(-?[\d.]+)")


def read_lines(path):
    with open(path, errors="replace") as fh:
        return [l.rstrip("\n") for l in fh]


def atoms(lines):
    return [l for l in lines if l.startswith("ATOM")]


def set_chain(lines, ch):
    return [l[:21] + ch + l[22:] if l.startswith("ATOM") else l for l in lines]


def load_pool(path):
    """models and their (totalE, extE), following cal_analyze.py"""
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
                models.append(pend)
                tot.append(float(m.group(1)))
                ext.append(float(m.group(3)))
                pend = None
    return models, np.array(tot), np.array(ext)


def dockq(model, native, mapping):
    """the invocation cal_analyze.py uses"""
    try:
        p = subprocess.run([os.path.expanduser("~/.conda/envs/openmm-env/bin/DockQ"),
                            "--capri_peptide", "--short", "--mapping", mapping,
                            model, native],
                           capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return np.nan
    for line in ((p.stdout or "") + (p.stderr or "")).split("\n"):
        if line.startswith("DockQ "):
            d = dict(re.findall(r"(\w+) ([\d.]+)", line))
            return float(d["DockQ"]) if "DockQ" in d else np.nan
    return np.nan


def dockq_per_config(P, cfg, rec, nat, mapping, work):
    """[(seed, ref_rmsd, DockQ)] for one configuration"""
    out = []
    for s in sorted(P[cfg]):
        d = P[cfg][s]
        pool = os.path.join(d, "pl.pdb")
        if not os.path.exists(pool):
            continue
        rows = read_pllog(os.path.join(d, "pl.log"))
        models, tot, ext = load_pool(pool)
        if not len(models) or not rows:
            continue
        k = int(np.argmin(0.25 * tot + 0.75 * ext))
        mc = os.path.join(work, "sel_%s_%d.pdb" % (cfg, s))
        with open(mc, "w") as fh:
            fh.write("\n".join(atoms(rec) + set_chain(models[k], "P")) + "\nTER\n")
        out.append((s, rows[0][3], dockq(mc, nat, mapping)))
        os.unlink(mc)
    return out


def fig5_dockq(P):
    """DockQ of the pose the driver would report, per config and per seed."""
    ref_dir = os.path.join(BASE, "adcp-cluster/3NJG")
    if not (os.path.exists(os.path.join(ref_dir, "recH.pdb")) and
            os.path.exists(os.path.join(ref_dir, "pepH.pdb"))):
        print("no 3NJG reference in", ref_dir)
        return {}
    work = os.path.join(OUT, "dockq_work")
    os.makedirs(work, exist_ok=True)
    rec = read_lines(os.path.join(ref_dir, "recH.pdb"))
    nat_pep = set_chain(atoms(read_lines(os.path.join(ref_dir, "pepH.pdb"))), "P")
    rch = atoms(rec)[0][21]
    mapping = "%sP:%sP" % (rch, rch)
    nat = os.path.join(work, "native_complex.pdb")
    with open(nat, "w") as fh:
        fh.write("\n".join(atoms(rec) + nat_pep) + "\nTER\n")

    cfgs = [c for c in ("20x1000000", "20x4000000", "80x1000000") if c in P]
    res = {c: dockq_per_config(P, c, rec, nat, mapping, work) for c in cfgs}
    stats = {}
    for c in cfgs:
        dq = np.array([r[2] for r in res[c]], dtype=float)
        rms = np.array([r[1] for r in res[c]], dtype=float)
        ok = np.isfinite(dq)
        stats[c] = (int(ok.sum()), float(np.mean(dq[ok])), float(np.std(dq[ok])),
                    float(np.mean(rms[ok])), int(np.sum(dq[ok] > 0.23)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    for c, col in zip(cfgs, ("#1f4e79", "#b06a00", "#2d6a2d")):
        ax.scatter([r[1] for r in res[c]], [r[2] for r in res[c]],
                   s=26, color=col, label=c, alpha=0.85)
    ax.axhline(0.23, color="#b00", ls="--", lw=1)
    ax.set_xlabel("ref. rmsd of the reported pose (A)")
    ax.set_ylabel("DockQ of the reported pose")
    ax.set_title("3NJG, every stored pool: DockQ against rmsd")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    ax = axes[1]
    # paired by seed base: the same 30 seeds in each configuration
    seeds = sorted(set(r[0] for c in cfgs for r in res[c]))
    xs = np.arange(len(seeds))
    for c, col in zip(cfgs, ("#1f4e79", "#b06a00", "#2d6a2d")):
        m = {r[0]: r[2] for r in res[c]}
        ax.plot(xs, [m.get(s, np.nan) for s in seeds], "o-", ms=3.5, lw=0.9,
                color=col, label=c, alpha=0.85)
    ax.axhline(0.23, color="#b00", ls="--", lw=1)
    ax.set_xticks(xs[::3])
    ax.set_xticklabels([str(s) for s in seeds][::3], rotation=45, fontsize=7)
    ax.set_xlabel("seed base (paired across configurations)")
    ax.set_ylabel("DockQ")
    ax.set_title("the same 30 seeds in each configuration")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "5_dockq.png"), dpi=150)
    plt.close(fig)
    return stats


def main():
    P = pools(os.path.join(BASE, "adcp-stat3"))
    if not P:
        print("no pools found under ~/MetaNovas/adcp-stat3")
        return
    print("configurations:", {k: len(v) for k, v in sorted(P.items())})
    s1 = fig1_score(P)
    s2 = fig2_rmsd(P)
    fig3_seed(P)
    fig4_within(P)
    s5 = fig5_dockq(P)
    lines = []
    for c, (n, m, sd) in sorted(s1.items()):
        lines.append("score   %-14s n=%2d  mean %7.3f  SD %6.3f" % (c, n, m, sd))
    for c, (n, m, sd) in sorted(s2.items()):
        lines.append("rmsd    %-14s n=%2d  mean %7.3f  SD %6.3f" % (c, n, m, sd))
    for c, (n, m, sd, rms, good) in sorted(s5.items()):
        lines.append("dockq   %-14s n=%2d  mean %7.3f  SD %6.3f  rmsd %5.2f  (above 0.23: %d/%d)"
                     % (c, n, m, sd, rms, good, n))
    text = "\n".join(lines)
    with open(os.path.join(OUT, "summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text)
    print("figures in", OUT)


if __name__ == "__main__":
    main()
