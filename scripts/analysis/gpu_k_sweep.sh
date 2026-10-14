#!/bin/bash
# Does K replicas in one process beat 32 separate processes on the GPU?
#
# The baseline is measured: 32 processes on 32 cores reach 37,672 steps/s, and
# the card holds about 48 of them because each costs ~500 MB -- one SYCL
# context plus its own copy of the nine maps.  One process running K replicas
# should keep one context and one copy of the maps, and one MPS client, while
# doing K times the work.
#
# ADCP_REPLICAS=K is the harness from refactor step 5.  Single process per
# point, same 20,000 steps, device asserted, VRAM sampled while it runs.
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
BIN=${1:-$HOME/MetaNovas/bench_aot/g7/adcp_g7}
STEPS=${2:-20000}
D=$HOME/MetaNovas/gpuk
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
S=$HOME/MetaNovas/adcp-stat3/20x1000000_700000
cp -a "$S"/{constrains,pep.pdb,pepH.pdb,ramaprob.data,seq.txt,3NJG.trg} . 2>/dev/null
unzip -oq 3NJG.trg 2>/dev/null
find . -name '*.map' -exec cp {} . \; 2>/dev/null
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
SEQ=$(cat seq.txt)
echo "host $(hostname)  binary $(basename $BIN) $(md5sum $BIN 2>/dev/null | cut -c1-10)  steps $STEPS"
echo
echo "=== device assertion ==="
"$BIN" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device"
echo
echo "   K   wall(s)   steps/s per process   AGGREGATE steps/s   x of 37,672 (32 procs)   VRAM(MB)"
for K in 1 2 4 8; do
	( for i in $(seq 1 60); do
		nvidia-smi --query-compute-apps=used_memory --format=csv,noheader 2>/dev/null | \
			awk '{s+=$1} END {if (s>m) m=s; print m}' >> "$D/vram_$K"
		sleep 1
	  done ) &
	SAM=$!
	t0=$(date +%s.%N)
	ADCP_REPLICAS=$K "$BIN" -t 3NJG.trg "$SEQ" -r 1x${STEPS} -p "$P" -s 700000 \
		-o "$D/k$K.pdb" > "$D/k$K.out" 2> "$D/k$K.err"
	rc=$?
	t1=$(date +%s.%N)
	kill $SAM 2>/dev/null; wait $SAM 2>/dev/null
	w=$(echo "$t1-$t0" | bc)
	per=$(echo "scale=0; $STEPS / $w" | bc)
	agg=$(echo "scale=0; $K * $STEPS / $w" | bc)
	vram=$(sort -n "$D/vram_$K" 2>/dev/null | tail -1)
	printf "%4d %9.2f %22d %21d %23.2fx %11s\n" \
		"$K" "$w" "$per" "$agg" "$(echo "scale=2; $agg / 37672" | bc)" "${vram:-?}"
done
echo
echo "=== the replicas' own output files (only if simulate writes them) ==="
ls k*.pdb k*_r*.pdb 2>/dev/null | tr '\n' ' '; echo
echo "=== engine reports (the chain counters live in one thread's copy) ==="
for K in 1 2 4 8; do printf "  K=%d: %s\n" "$K" "$(grep -h 'SYCL report' "$D/k$K.err" 2>/dev/null | head -1)"; done
