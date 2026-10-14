#!/bin/bash
# Does the float-map arm make the GPU faster?  The two arms do *identical work*
# (the probe showed every decision counter equal on all three seeds), so wall
# time is directly comparable -- which is not true in general.
set -u
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
G0=$HOME/MetaNovas/bench_aot/g0/adcp_g0
G1=$HOME/MetaNovas/bench_aot/g1/adcp_g1
D=$HOME/MetaNovas/gputime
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
echo "host $(hostname)  steps 50000, five runs per arm"
printf "%-4s %-3s %10s   %s\n" arm run seconds "counters (first 40 chars)"
for arm in g0 g1; do
	bin=$G0; [ "$arm" = g1 ] && bin=$G1
	for r in 1 2 3 4 5; do
		t0=$(date +%s.%N)
		"$bin" -t 3NJG.trg "$SEQ" -r 1x50000 -p "$P" -s 700000 \
			-o "$D/${arm}_$r.pdb" > "$D/$arm-$r.out" 2> "$D/$arm-$r.err"
		t1=$(date +%s.%N)
		c=$(grep -h "ADCP stats" "$D/$arm-$r.err" | sed 's/ADCP stats: //' | cut -c1-40)
		printf "%-4s %-3s %10.2f   %s\n" "$arm" "$r" "$(echo "$t1-$t0" | bc)" "$c"
	done
done
