#!/usr/bin/env python3
"""The MC chain: what runs where, and at what precision.

Every label is read from the source, not assumed:
  * the scorer accumulates in double and returns double, but stages the moved
    coordinates in float (energy_device.h:920, :978; the flat kernel's
    per-rotamer reduction is float too, sycl_score.cpp:321)
  * the clash is double by default and float when the device probe picks it
    (energy_device.h, clash_scan vs clash_scan_f32; docs/throughput.md 8)
  * the chain kernel covers the whole ADenergyNoClash call, backbone included
    (sycl_score.cpp:1083); the flat path covers the side chain alone, leaving
    the backbone grid energy on the host (energy_device.h:305)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.path.expanduser("~/MetaNovas/figs_arm")
os.makedirs(OUT, exist_ok=True)
F32, F64, INT = "#8fce8f", "#9ecbe8", "#d9d9d9"
DEV, HOST = "#2d6a2d", "#999"

fig, ax = plt.subplots(figsize=(13.6, 10.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")


def box(y, text, color, host, x=30, w=54, h=6.4, fs=9.3):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.45,rounding_size=0.9",
                       linewidth=2.0 if not host else 1.4,
                       linestyle="--" if host else "-",
                       edgecolor=HOST if host else DEV, facecolor=color, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, zorder=4)
    return (x + w / 2, y)


def arrow(y_from, y_to, x=57, label=""):
    ax.add_patch(FancyArrowPatch((x, y_from), (x, y_to), arrowstyle="-|>",
                                 mutation_scale=15, lw=1.6, color="#333", zorder=2))
    if label:
        ax.text(x + 1.2, (y_from + y_to) / 2, label, fontsize=8, va="center", color="#333")


ax.text(50, 97.5, "one Metropolis step: where it runs, and at what precision",
        ha="center", fontsize=14)

box(88, "[1] pick the move: crankshaft / crankshaftcyclic / transmove / transopt\n"
        "RNG drawn from the engine's rand()  —  integer, host", INT, True)
arrow(88, 82.4)
box(76, "[2] build the trial residue: rotation.c (rotation, carbonate,\n"
        "acidate, gammalate, fling, sphereframe)  —  fp64, host", F64, True)
ax.text(85.5, 79, "chaint->aat", fontsize=8, color="#333", style="italic")
arrow(76, 70.4)

# the device block
ax.add_patch(FancyBboxPatch((6, 30.5), 88, 39, boxstyle="round,pad=0.6,rounding_size=1.2",
                            linewidth=2.6, edgecolor=DEV, facecolor="#f2f8f2", zorder=1))
ax.text(50, 67.2, "DEVICE  —  one launch per call  (chain kernel: the whole ADenergyNoClash;"
                  " flat path: the side chain alone)", ha="center", fontsize=9.6, color=DEV)

box(58.5, "[3a] rotamer search: scoreSideChainNoClash  (nbRot rotamers)\n"
          "accumulates in fp64, stages the moved coordinates in fp32", F64, False, x=12, w=76)
box(51.4, "[3a-i] transform: float mat[3][4], tc = m*coords + CA      fp32\n"
          "[3a-ii] clash: clash_scan fp64  |  clash_scan_f32 fp32 (device-probed)\n"
          "[3a-iii] gridenergy_core: maps fp64 (fp32 under 1a), arithmetic fp64 (fp32 under 1b)",
    F32, False, x=12, w=76, fs=8.6)
box(44.6, "[3b] backbone gridenergy: on the device in the chain kernel,\n"
          "on the HOST in the flat path  —  fp64", F64, False, x=12, w=76, fs=8.8)
box(38.0, "[3c] pairwise vdw / hbond / contact: read from the energy matrix\n"
          "(built on the host at checkpoints)  —  fp64", F64, False, x=12, w=76, fs=8.8)
ax.text(50, 33.4, "returns ADEnergies for the moved window  —  fp64   "
                  "(the flat path's per-rotamer reduction is fp32)",
        ha="center", fontsize=8.8, color="#333", style="italic")
arrow(30.5, 25.4)

box(19, "[4] assemble totenergy / extenergy / Erg  —  fp64, host", F64, True)
arrow(19, 13.6)
# these two are side by side: accepting or not is the step itself, the matrix
# work is periodic
box(7.2, "[5] allowed(): the Metropolis test\n— fp64, host\n"
         "[6] accept: commit the chain (6 KB back)\nreject: revert",
    F64, True, x=6, w=42, h=10.0, fs=8.6)
box(7.2, "[7] periodic, every 100k steps:\nenergy_matrix_calculate + all_vdw (fp64, host)\n"
         "flex.c, swap pool, nested.c, checkpoint I/O",
    F64, True, x=52, w=42, h=10.0, fs=8.6)

# legend
ax.add_patch(FancyBboxPatch((1.5, 1.0), 27, 4.6, boxstyle="round,pad=0.3",
                            facecolor="white", edgecolor="#ccc"))
for i, (c, t) in enumerate([(F32, "fp32"), (F64, "fp64"), (INT, "integer / text")]):
    ax.add_patch(plt.Rectangle((2.6 + i * 8.6, 2.4), 2.2, 2.2, facecolor=c, edgecolor="#666"))
    ax.text(5.2 + i * 8.6, 3.5, t, fontsize=8.6, va="center")
ax.text(31, 3.5, "solid border = device        dashed = host", fontsize=8.6, va="center")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "mc_flow.png"), dpi=150)
print("wrote mc_flow.png")
