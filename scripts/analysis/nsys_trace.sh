#!/bin/bash
# nsys: the measured per-call picture -- every cudaMemcpy with its direction,
# byte count and duration, and every kernel -- instead of arithmetic on the
# source.  nsys ships with the CUDA 12.4 toolkit on this cluster.
#
# usage: nsys_trace.sh <binary> <steps> <tag>
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
BIN=${1:?usage: nsys_trace.sh <binary> <steps> <tag>}
STEPS=${2:-5000}
TAG=${3:-trace}
which nsys || { echo "no nsys"; exit 1; }

D=$HOME/MetaNovas/nsys_$TAG
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
S=$HOME/MetaNovas/adcp-stat3/20x1000000_700000
cp -a "$S"/{constrains,pep.pdb,pepH.pdb,ramaprob.data,seq.txt} . 2>/dev/null
cp "$S/3NJG.trg" .; unzip -o -q 3NJG.trg; find . -name '*.map' -exec cp {} . \; 2>/dev/null
$HOME/.conda/envs/openmm-env/bin/python - 3NJG.trg 3NJG <<'PY'
import io, sys, zipfile
import numpy as np
z = zipfile.ZipFile(sys.argv[1]); t = sys.argv[2]
pts = np.load(io.BytesIO(z.read(t + "/translationPoints.npy")))
with open("transpoints", "w") as fh:
    fh.write("%d\n" % len(pts))
    for p in pts:
        fh.write(" %.3f  %.3f  %.3f\n" % (p[0], p[1], p[2]))
PY
P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
echo "=== device assertion: run once without nsys ==="
"$BIN" -t 3NJG.trg "$(cat seq.txt)" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device"
echo
echo "=== nsys over $STEPS steps ==="
nsys profile --stats=true --force-overwrite=true -o "$D/prof" \
	"$BIN" -t 3NJG.trg "$(cat seq.txt)" -r 1x${STEPS} -p "$P" -s 700000 -o "$D/r.pdb" \
	> "$D/nsys.log" 2>&1
echo "  rc=$?  log: $D/nsys.log"
echo
echo "=== CUDA API (memcpy) summary ==="
sed -n '/CUDA API Statistics/,/^$/p' "$D/nsys.log" | head -14
echo
echo "=== the top kernels ==="
sed -n '/CUDA Kernel Statistics/,/^$/p' "$D/nsys.log" | head -12
echo
echo "=== GPU memory operations ==="
sed -n '/Memory Operations Statistics/,/^$/p' "$D/nsys.log" | head -12
