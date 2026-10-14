#!/bin/bash
# Level 1b on the GPU, device asserted: g0 (1a's baseline, double interpolation)
# against g2 (float interpolation).  Same device, same seeds, same work.
set -u
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
G0=$HOME/MetaNovas/bench_aot/g0/adcp_g0
G2=$HOME/MetaNovas/bench_aot/g2/adcp_g2
D=$HOME/MetaNovas/gpu1b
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
for b in "$G0" "$G2"; do [ -x "$b" ] || { echo "missing $b"; exit 1; }; done
P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
SEQ=$(cat seq.txt)
echo "=== device assertion ==="
DEV=$("$G0" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device")
echo "  $DEV"
case "$DEV" in *"RTX 4090"*|*"TITAN V"*|*"4080"*) echo "  -> on the GPU" ;; *) echo "  ABORT: not a GPU"; exit 1 ;; esac
echo
echo "arm run   seconds   SYCL report"
for arm in g0 g2; do
	bin=$G0; [ "$arm" = g2 ] && bin=$G2
	for r in 1 2 3; do
		t0=$(date +%s.%N)
		"$bin" -t 3NJG.trg "$SEQ" -r 1x20000 -p "$P" -s 700000 -o "$D/${arm}_$r.pdb" \
			> "$D/$arm-$r.out" 2> "$D/$arm-$r.err"
		t1=$(date +%s.%N)
		printf "%-3s %-4s %8.2f   %s\n" "$arm" "$r" "$(echo "$t1-$t0" | bc)" \
			"$(grep -h 'SYCL report' "$D/$arm-$r.err" | tail -1)"
	done
done
echo
echo "=== same output? ==="
cmp -s <(grep -v outfile_name "$D/g0_1.pdb") <(grep -v outfile_name "$D/g2_1.pdb") \
	&& echo "  g0 == g2 (identical)" || echo "  g0 != g2 (differs)"
