#!/bin/bash
# Verify the resident-library change, on the GPU:
#   1. build g3 from the current sources (same defines as g0, so the comparison
#      is apples to apples)
#   2. assert g3 carries its own fingerprint and differs from g0
#   3. run both on the same seed and require BYTE-IDENTICAL output -- the change
#      only redirects where the arrays come from, so nothing may move
#   4. compare the submission accounting, which is what the change is for
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
cd $HOME/MetaNovas/ADCP-vibe || exit 1

echo "=== build g3 ==="
rm -f $HOME/MetaNovas/bench_aot/g3/source.md5 $HOME/MetaNovas/bench_aot/g3/adcp_g3 2>/dev/null
ADCP_EXTRA="-DADCP_STATS" bash scripts/sycl/acpp_build.sh cuda:sm_89 g3 2>&1 | tail -2
G0=$HOME/MetaNovas/bench_aot/g0/adcp_g0
G3=$HOME/MetaNovas/bench_aot/g3/adcp_g3
echo "  g0 $(md5sum $G0 | cut -c1-12)   g3 $(md5sum $G3 | cut -c1-12)"
[ -x "$G3" ] || { echo "  BUILD FAILED: no $G3 -- nothing to verify, stopping"; exit 1; }
cmp -s "$G0" "$G3" && { echo "  ASSERTION FAILED: g3 is identical to g0"; exit 1; }
echo "  stamps: g0 $(cat $HOME/MetaNovas/bench_aot/g0/source.md5)  g3 $(cat $HOME/MetaNovas/bench_aot/g3/source.md5)"

D=$HOME/MetaNovas/libcache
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
"$G3" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device"
echo
echo "=== the same 20,000 steps with both ==="
for arm in g0 g3; do
	bin=$G0; [ "$arm" = g3 ] && bin=$G3
	t0=$(date +%s.%N)
	"$bin" -t 3NJG.trg "$SEQ" -r 1x20000 -p "$P" -s 700000 -o "$D/${arm}.pdb" \
		> "$D/$arm.out" 2> "$D/$arm.err"
	t1=$(date +%s.%N)
	printf "  %-3s %7.2f s   %s\n" "$arm" "$(echo "$t1-$t0" | bc)" \
		"$(grep -h 'SYCL report' "$D/$arm.err" | tail -1)"
done
echo
echo "=== byte identity of the output (required: identical) ==="
if cmp -s <(grep -v outfile_name "$D/g0.pdb") <(grep -v outfile_name "$D/g3.pdb"); then
	echo "  IDENTICAL  <- the change redirects the data, it does not change it"
else
	echo "  DIFFERENT  <-- investigate before going further"
	diff <(grep -v outfile_name "$D/g0.pdb") <(grep -v outfile_name "$D/g3.pdb") | head -6
fi
echo
echo "=== counters (must match too) ==="
for arm in g0 g3; do printf "  %-3s %s\n" "$arm" "$(grep -h 'ADCP stats' "$D/$arm.err" | tail -1)"; done
