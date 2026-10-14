#!/bin/bash
# The GPU arms of the level-1a probe: the SYCL build with double maps (g0, the
# GPU baseline) against the SYCL build with float maps (g1).  Same seeds, single
# process, and the same decision counters as the CPU probe, so the three ways of
# running the engine can be compared on one axis.
#
# Usage: gpuprobe.sh <steps> [seed ...]
set -u
STEPS=${1:-50000}; shift || true
SEEDS=${*:-"700000 710000 720000"}
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
# Without this the kernels run sequentially on the OpenMP host device and every
# number below is a CPU number: docs/throughput.md 2.4.
export ADCP_SYCL_DEVICE=gpu
G0=$HOME/MetaNovas/bench_aot/g0/adcp_g0
G1=$HOME/MetaNovas/bench_aot/g1/adcp_g1
for b in "$G0" "$G1"; do [ -x "$b" ] || { echo "missing $b"; exit 1; }; done

D=$HOME/MetaNovas/gpuprobe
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
[ -s transpoints ] && [ -s rigidReceptor.C.map ] || { echo "prep failed"; exit 1; }

# the device assertion has to run where the engine can start at all:
# in an unprepared directory it fails for lack of inputs and prints no device
DEV=$("$G0" -t 2 x -r 1x1 2>&1 | grep -m1 "SYCL device" || true)
echo "  device: $DEV"
case "$DEV" in
*"RTX 4090"*|*"TITAN V"*|*"4080"*) : ;;
*) echo "  ABORT: not a GPU -- these would be CPU numbers"; exit 1 ;;
esac


P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
SEQ=$(cat seq.txt)
echo "host $(hostname)  steps $STEPS  seeds: $SEEDS"
echo "  g0 = SYCL, double maps   $(md5sum $G0 | cut -c1-10)"
echo "  g1 = SYCL, float maps    $(md5sum $G1 | cut -c1-10)"
echo
echo "arm seed     moves   accept transacc   reject  acc_rate  top_calls top_steps commits"
for seed in $SEEDS; do
	for arm in g0 g1; do
		bin=$G0; [ "$arm" = g1 ] && bin=$G1
		"$bin" -t 3NJG.trg "$SEQ" -r 1x$STEPS -p "$P" -s "$seed" \
			-o "$D/${arm}_${seed}.pdb" > "$D/$arm-$seed.out" 2> "$D/$arm-$seed.err"
		awk -v a="$arm" -v s="$seed" '
			/ADCP stats/ {
				printf "%-3s %-8s %8s %8s %8s %8s %9.6f %9s %9s %7s\n",
					a, s, $4, $6, $8, $10, $12, $15, $17, $19
			}' "$D/$arm-$seed.err"
	done
done
echo
echo "=== bit comparison: GPU baseline against GPU-float-maps ==="
for seed in $SEEDS; do
	a=$D/g0_$seed.pdb; b=$D/g1_$seed.pdb
	[ -s "$a" ] && [ -s "$b" ] || continue
	cmp -s <(grep -v '^outfile_name' "$a") <(grep -v '^outfile_name' "$b") \
		&& echo "  seed $seed: IDENTICAL" || echo "  seed $seed: differs"
done
