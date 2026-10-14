#!/bin/bash
# The real GPU measurement.  Two things today's runs got wrong, both now
# asserted rather than assumed:
#   * ADCP_SYCL_DEVICE=gpu must be set -- the engine defaults to the CPU, and
#     every GPU script in this project sets it, mine did not;
#   * the device line the engine prints must name the GPU, else abort.
set -u
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
G0=$HOME/MetaNovas/bench_aot/g0/adcp_g0
G1=$HOME/MetaNovas/bench_aot/g1/adcp_g1
D=$HOME/MetaNovas/gpureal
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
SEQ=$(cat seq.txt)

echo "=== device assertion (one step) ==="
"$G0" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/probe.pdb" 2>&1 | grep -m1 "SYCL device" || true
DEV=$("$G0" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/probe.pdb" 2>&1 | grep -m1 "SYCL device")
case "$DEV" in
*"RTX 4090"*|*"TITAN V"*|*"4080"*) echo "  -> on the GPU, proceeding" ;;
*) echo "  -> NOT a GPU ($DEV); aborting instead of reporting CPU numbers as GPU"; exit 1 ;;
esac
echo
echo "=== sampling the GPU while the engine runs ==="
( for i in $(seq 1 200); do nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader; sleep 1; done > "$D/smi.log" 2>&1 ) &
SAM=$!
printf "%-4s %-3s %8s   %s\n" arm run seconds "SYCL report"
for arm in g0 g1; do
	bin=$G0; [ "$arm" = g1 ] && bin=$G1
	for r in 1 2 3; do
		t0=$(date +%s.%N)
		"$bin" -t 3NJG.trg "$SEQ" -r 1x20000 -p "$P" -s 700000 -o "$D/${arm}_$r.pdb" \
			> "$D/$arm-$r.out" 2> "$D/$arm-$r.err"
		t1=$(date +%s.%N)
		printf "%-4s %-3s %8.2f   %s\n" "$arm" "$r" "$(echo "$t1-$t0" | bc)" \
			"$(grep -h 'SYCL report' "$D/$arm-$r.err" | tail -1)"
	done
done
kill $SAM 2>/dev/null
echo
echo "=== GPU utilisation samples during the runs ==="
sort "$D/smi.log" | uniq -c | sort -rn | head -6
awk -F'[,%]' '$1+0 > 0 {n++} END {print "  samples above zero:", n+0, "of", NR}' "$D/smi.log"
