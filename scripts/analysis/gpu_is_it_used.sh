#!/bin/bash
# Is the engine actually running on the GPU?  Sample nvidia-smi from inside the
# job while a longer engine run is in flight, so the answer does not depend on
# anyone watching at the right moment.  Also print what the builds targeted.
set -u
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
echo "=== what the GPU arms were built for ==="
grep -hE "^=== AOT" $HOME/MetaNovas/gpu_rebuild.log 2>/dev/null
grep -hE "^=== AOT" $HOME/MetaNovas/gpuarms_build.log 2>/dev/null | tail -2
echo
echo "=== the GPU this job got ==="
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo
D=$HOME/MetaNovas/gpuused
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

echo "=== sampling the GPU while the engine runs 200,000 steps ==="
( for i in $(seq 1 90); do nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv,noheader; sleep 1; done > "$D/smi.log" 2>&1 ) &
SAMPLER=$!
t0=$(date +%s)
$HOME/MetaNovas/bench_aot/g0/adcp_g0 -t 3NJG.trg "$(cat seq.txt)" -r 1x200000 \
	-p "$P" -s 700000 -o "$D/run.pdb" > "$D/run.out" 2> "$D/run.err"
t1=$(date +%s)
kill $SAMPLER 2>/dev/null
echo "  engine wall: $((t1 - t0)) s for 200,000 steps"
echo "  engine's own report: $(grep -h 'SYCL report' "$D/run.err" | tail -1)"
echo
echo "=== GPU samples during the run (util%, mem%) ==="
sort "$D/smi.log" | uniq -c | sort -rn | head -8
echo
echo "=== how many samples were non-zero ==="
awk -F'[,%]' '$1+0 > 0 {n++} END {print "  ", n+0, "of", NR, "samples show GPU utilisation > 0"}' "$D/smi.log"
