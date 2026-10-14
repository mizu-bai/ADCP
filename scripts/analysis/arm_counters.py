#!/usr/bin/env python3
"""Paired comparison of the decision counters between two arms' pools.

The counters are the low-variance observables: a narrowing that shifts a
decision's *rate* shows up here long before it shows up in DockQ, and unlike
DockQ they need no reference structure.  The pools are the same seed bases in
both arms, and the engine is deterministic, so a paired difference is a real
consequence of the change rather than seed noise.

Also reports how many replicas in each pool are still bit-identical to the
stored baseline: with the perturbation at the 1e-7 level most of them should be,
and that count is the sharpest single number in the whole comparison.

usage: arm_counters.py <armA-tag-prefix> <armB-tag-prefix> [logdir] [outdir]
"""
import os
import re
import sys
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

A = sys.argv[1] if len(sys.argv) > 1 else "fp64stats"
B = sys.argv[2] if len(sys.argv) > 2 else "fp32maps"
LOGDIR = sys.argv[3] if len(sys.argv) > 3 else os.path.expanduser("~/MetaNovas")
OUT = sys.argv[4] if len(sys.argv) > 4 else os.path.expanduser("~/MetaNovas/figs_arm")
os.makedirs(OUT, exist_ok=True)

POOL = re.compile(r"pool (\d+) rc=(\d+) wall=(\d+)s\s+(\d+)/20 identical")
CNT = re.compile(r"counters: moves (\d+) acc ([\d.]+) transopt_calls (\d+) "
                 r"transopt_steps (\d+) commits (\d+)")


def read_arm(prefix):
    """{seed: dict(identical, wall, moves, acc, calls, steps, commits)}"""
    out = {}
    for f in glob.glob(os.path.join(LOGDIR, "poolcheck_%s_*.txt" % prefix)):
        for line in open(f, errors="replace"):
            m = POOL.search(line)
            if not m:
                continue
            seed = int(m.group(1))
            d = {"identical": int(m.group(4)), "wall": int(m.group(3))}
            c = CNT.search(line)
            if c:
                d.update(moves=int(c.group(1)), acc=float(c.group(2)),
                         calls=int(c.group(3)), steps=int(c.group(4)),
                         commits=int(c.group(5)))
            out[seed] = d
    return out


def main():
    a, b = read_arm(A), read_arm(B)
    seeds = sorted(set(a) & set(b))
    print("arm %s: %d pools   arm %s: %d pools   common seeds: %d"
          % (A, len(a), B, len(b), len(seeds)))
    if not seeds:
        print("nothing to compare yet")
        return
    print()
    hdr = ("seed      %s ident   %s ident | %s moves   %s moves | d_acc        "
           "| %s calls  %s calls | d_calls" % (A[-4:], B[-4:], A, B, A, B))
    print(hdr)
    rows = []
    for s in seeds:
        x, y = a[s], b[s]
        if "acc" not in x or "acc" not in y:
            continue
        rows.append((s, x["identical"], y["identical"], x["moves"], y["moves"],
                     x["acc"], y["acc"], x["calls"], y["calls"], x["steps"], y["steps"],
                     x["commits"], y["commits"]))
        print("%-9d %5d %8d | %9d %9d | %+.6f | %8d %8d | %+7d"
              % (s, x["identical"], y["identical"], x["moves"], y["moves"],
                 y["acc"] - x["acc"], x["calls"], y["calls"], y["calls"] - x["calls"]))
    if not rows:
        print("no counter lines yet (the pools may still be running)")
        return
    r = np.array(rows, dtype=float)
    d_acc = r[:, 6] - r[:, 5]
    d_calls = r[:, 8] - r[:, 7]
    d_steps = r[:, 10] - r[:, 9]
    d_commits = r[:, 12] - r[:, 11]

    def stat(name, d):
        return ("%-16s n=%2d  mean %+10.6f  SD %9.6f  SE %9.6f  2sigma %+10.6f"
                % (name, len(d), np.mean(d), np.std(d), np.std(d) / np.sqrt(len(d)),
                   2 * np.std(d) / np.sqrt(len(d))))

    lines = [stat("d_accept_rate", d_acc), stat("d_transopt_calls", d_calls),
             stat("d_transopt_steps", d_steps), stat("d_transopt_commits", d_commits), "",
             "replicas bit-identical to the baseline: %s %d/%d pools fully identical "
             "(mean %.1f of 20 replicas), %s %d/%d, mean %.1f of 20"
             % (A, int(np.sum(r[:, 1] == 20)), len(r), np.mean(r[:, 1]),
                B, int(np.sum(r[:, 2] == 20)), len(r), np.mean(r[:, 2]))]
    text = "\n".join(lines)
    print()
    print(text)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1))
    ax = axes[0]
    ax.hist(d_acc, bins=11, color="#2d6a2d", alpha=0.85)
    ax.axvline(0, color="#b00", ls="--", lw=1)
    ax.set_xlabel("arm %s - arm %s: acceptance rate" % (B, A))
    ax.set_ylabel("pools")
    ax.set_title("paired acceptance rate (n=%d, mean %+.1e)" % (len(d_acc), np.mean(d_acc)),
                 fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    w = 0.35
    ax.bar(np.arange(len(r)) - w / 2, r[:, 1], w, color="#1f4e79", label=A)
    ax.bar(np.arange(len(r)) + w / 2, r[:, 2], w, color="#b06a00", label=B)
    ax.axhline(20, color="#666", ls=":", lw=1)
    ax.set_xticks(np.arange(len(r))[::2])
    ax.set_xticklabels([int(s) for s in r[:, 0]][::2], rotation=45, fontsize=7)
    ax.set_ylabel("replicas bit-identical to the baseline (of 20)")
    ax.set_xlabel("seed base")
    ax.set_title("the sharpest number: how much of each pool is untouched", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "arm_counters.png"), dpi=150)
    plt.close(fig)
    with open(os.path.join(OUT, "arm_counters.txt"), "w") as fh:
        fh.write(text + "\n")
    print()
    print("figures in", OUT)


if __name__ == "__main__":
    main()
