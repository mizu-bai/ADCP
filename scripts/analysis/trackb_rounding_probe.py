#!/usr/bin/env python3
"""Track B risk probe: does recomputing a translation-invariant quantity from
translated coordinates change it -- and does that flip a clash decision?

The candidate change caches quantities a rigid translation cannot change and
reuses them at the translated pose; the engine today recomputes them from the
translated coordinates.  The two differ only in rounding, but the clash test is a
*threshold* comparison (d2 < CLASH_R2), so rounding can flip a discrete decision
-- and that discrete part is what the pool protocol would have to absorb.

Reads a real pose (PDB), takes the intra-chain atom pairs the clash scan can see,
and for each translation magnitude compares d2 at the original and translated
coordinates.  No engine change, no rebuild: this is the arithmetic itself.

Usage, on master (the test case and a native binary live there):

    cd ~/adcp-test/3NJG
    for s in 700000 800000 900000 990000; do
        ~/MetaNovas/ADCP-vibe/adcp_Linux-x86_64 -t 2 -s $s "$(cat seq.txt)" \
            -r 1x50000 -p "Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0" \
            -o /tmp/pose_$s.pdb
        python3 trackb_rounding_probe.py /tmp/pose_$s.pdb
    done

Measured 2026-10-15 on five poses (the check case's and four pool seeds): 145,000
pairs inside +-0.5 of the CLASH_R2 cutoff, 45 million comparisons over
translations of 0.05 to 3.0 A -- zero clash decisions flipped, largest difference
7.1e-12 relative.  A probe, not the licence: docs/precision-protocol.md decides
whether a change that moves bits may land.
"""
import math
import random
import sys

CLASH_R2 = 4.84
PDB = sys.argv[1] if len(sys.argv) > 1 else "/tmp/pose.pdb"
MAGS = [0.05, 0.1, 0.3, 1.0, 3.0]


def ulp(x):
    try:
        return math.ulp(x)
    except AttributeError:          # python < 3.9
        return math.ldexp(1.0, math.frexp(x)[1] - 53)


def atoms(path):
    out = []
    for line in open(path):
        if line.startswith("ATOM"):
            out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return out


A = atoms(PDB)
print("pose: %d atoms from %s" % (len(A), PDB))

pairs = []
for i in range(len(A)):
    xi, yi, zi = A[i]
    for j in range(i + 1, len(A)):
        xj, yj, zj = A[j]
        dx, dy, dz = xi - xj, yi - yj, zi - zj
        d2 = dx * dx + dy * dy + dz * dz
        if d2 < 100.0:
            pairs.append((i, j, d2))
print("pairs within 10 A: %d  (of %d)" % (len(pairs), len(A) * (len(A) - 1) // 2))
band = [p for p in pairs if abs(p[2] - CLASH_R2) < 0.5]
print("pairs with d2 within 0.5 of the cutoff %.2f: %d" % (CLASH_R2, len(band)))

random.seed(20261015)
for mag in MAGS:
    dirs = [(0.5773502691896258, 0.5773502691896258, 0.5773502691896258)]
    for _ in range(4):
        v = [random.gauss(0, 1) for _ in range(3)]
        n = math.sqrt(sum(c * c for c in v)) or 1.0
        dirs.append(tuple(c / n for c in v))
    nbit = ntot = flips = flips_band = 0
    maxulp = 0.0
    maxrel = 0.0
    for t in dirs:
        tx, ty, tz = (mag * c for c in t)
        for i, j, d2 in pairs:
            xi, yi, zi = A[i]
            xj, yj, zj = A[j]
            ex = (xi + tx) - (xj + tx)
            ey = (yi + ty) - (yj + ty)
            ez = (zi + tz) - (zj + tz)
            e2 = ex * ex + ey * ey + ez * ez
            ntot += 1
            if e2 != d2:
                nbit += 1
                maxulp = max(maxulp, abs(e2 - d2) / ulp(d2))
                maxrel = max(maxrel, abs(e2 - d2) / d2)
            if (e2 < CLASH_R2) != (d2 < CLASH_R2):
                flips += 1
                if abs(d2 - CLASH_R2) < 0.5:
                    flips_band += 1
    print("|t|=%.2f A over %d directions: %d/%d d2 changed (%.4f%%), max %.1f ULP / %.2e rel; "
          "clash decisions flipped %d (%d of them within 0.5 of the cutoff)"
          % (mag, len(dirs), nbit, ntot, 100.0 * nbit / ntot, maxulp, maxrel, flips, flips_band))
