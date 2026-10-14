#!/bin/bash
# Compare two device arms on the same seed, with the device asserted.
#
#   compare_arms.sh <labelA> <labelB> <steps> [defines_for_B]
#
# B is (re)built from the current sources with the given defines; A is whatever
# already sits in bench_aot/<labelA>.  The output of the two must be
# byte-identical whenever the change only moves data around, so this both
# measures and guards: a source change that alters results shows up here first.
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
LA=${1:?usage: compare_arms.sh <labelA> <labelB> <steps> [defines]}
LB=${2:?}
STEPS=${3:-20000}
DEFS=${4:-}
cd $HOME/MetaNovas/ADCP-vibe || exit 1

echo "=== build $LB ${DEFS:+(with $DEFS)} ==="
rm -f $HOME/MetaNovas/bench_aot/$LB/source.md5 $HOME/MetaNovas/bench_aot/$LB/adcp_$LB 2>/dev/null
ADCP_EXTRA="-DADCP_STATS $DEFS" bash scripts/sycl/acpp_build.sh cuda:sm_89 "$LB" 2>&1 | tail -2

A=$HOME/MetaNovas/bench_aot/$LA/adcp_$LA
B=$HOME/MetaNovas/bench_aot/$LB/adcp_$LB
[ -x "$A" ] || { echo "missing $A"; exit 1; }
[ -x "$B" ] || { echo "BUILD FAILED: no $B -- stopping"; exit 1; }
echo "  $LA $(md5sum $A | cut -c1-12)   $LB $(md5sum $B | cut -c1-12)"
echo "  stamps: $LA $(cat $HOME/MetaNovas/bench_aot/$LA/source.md5 2>/dev/null)"
echo "          $LB $(cat $HOME/MetaNovas/bench_aot/$LB/source.md5 2>/dev/null)"

D=$HOME/MetaNovas/cmp_${LA}_${LB}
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
echo
echo "=== device assertion ==="
"$B" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device"
echo
echo "=== $STEPS steps with each, three runs ==="
printf "%-6s %-4s %8s   %s\n" arm run seconds "SYCL report"
for arm in "$LA" "$LB"; do
	bin=$A; [ "$arm" = "$LB" ] && bin=$B
	for r in 1 2 3; do
		t0=$(date +%s.%N)
		"$bin" -t 3NJG.trg "$SEQ" -r 1x${STEPS} -p "$P" -s 700000 -o "$D/${arm}_$r.pdb" \
			> "$D/$arm-$r.out" 2> "$D/$arm-$r.err"
		t1=$(date +%s.%N)
		printf "%-6s %-4s %8.2f   %s\n" "$arm" "$r" "$(echo "$t1-$t0" | bc)" \
			"$(grep -h 'SYCL report' "$D/$arm-$r.err" | head -1)"
	done
done
echo
echo "=== byte identity (required when the change only moves data) ==="
if cmp -s <(grep -v outfile_name "$D/${LA}_1.pdb") <(grep -v outfile_name "$D/${LB}_1.pdb"); then
	echo "  IDENTICAL"
else
	echo "  DIFFERENT"
	diff <(grep -v outfile_name "$D/${LA}_1.pdb") <(grep -v outfile_name "$D/${LB}_1.pdb") | head -5
fi
echo
echo "=== counters ==="
for arm in "$LA" "$LB"; do printf "  %-6s %s\n" "$arm" "$(grep -h 'ADCP stats' "$D/$arm-1.err" | tail -1)"; done
