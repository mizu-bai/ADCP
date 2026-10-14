#!/bin/bash
# Three arms, one seed set, single process, with wall times:
#   c0  fp64 maps, double interpolation   (the control)
#   c1  float maps, double interpolation  (level 1a, already judged: no gain)
#   c2  float maps, float interpolation   (level 1b, the new one)
set -u
cd $HOME/MetaNovas/ADCP-vibe || exit 1
SRC="nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c probe.c rotation.c vec3.c params.c error.c checkpoint_io.c vdw.c canonicalAA.c"
FP=$(md5sum $SRC *.h | LC_ALL=C sort -k2 | md5sum | cut -d' ' -f1)
build() {
	tag=$(printf '%s' "$2" | tr -d ' -' | cut -c1-20)
	gcc -std=c99 -O3 -mavx2 -Wshadow=local -DENGINE_RANK_WEIGHT=0.25 -DADCP_STATS \
	    -DADCP_BUILD_FP="\"${FP}${tag:+-$tag}\"" $2 $SRC -lm -o "adcp_$1" 2>&1 | grep -E "error" | head -3
	[ -x "adcp_$1" ] || { echo "build $1 FAILED"; exit 1; }
	echo "  $1 $(md5sum adcp_$1 | cut -c1-10)  $(./adcp_$1 -t x 2>&1 | grep -m1 'ADCP build' || echo '(no fp)')"
}
echo "=== arms ==="
build c0 ""
build c1 "-DADCP_F32_MAPS"
build c2 "-DADCP_F32_GE"

D=$HOME/MetaNovas/armprobe3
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

P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
SEQ=$(cat seq.txt)
echo
echo "arm seed     seconds   accept  acc_rate   transopt_calls  commits"
for seed in 700000 710000 720000 730000 740000; do
	for arm in c0 c1 c2; do
		t0=$(date +%s.%N)
		"$HOME/MetaNovas/ADCP-vibe/adcp_$arm" -t 3NJG.trg "$SEQ" -r 1x200000 -p "$P" \
			-s "$seed" -o "$D/${arm}_${seed}.pdb" > "$D/$arm-$seed.out" 2> "$D/$arm-$seed.err"
		t1=$(date +%s.%N)
		awk -v a="$arm" -v s="$seed" -v w="$(echo "$t1-$t0" | bc)" '
			/ADCP stats/ { printf "%-3s %-8s %8.2f %8s %9s %10s %9s\n", a, s, w, $6, $12, $15, $19 }' \
			"$D/$arm-$seed.err"
	done
done
echo
echo "=== poses and energies against the fp64 control ==="
for seed in 700000 710000 720000 730000 740000; do
	for arm in c1 c2; do
		a=$D/c0_$seed.pdb; b=$D/${arm}_$seed.pdb
		atoms=same; bytes=differ
		cmp -s <(grep '^ATOM' "$a") <(grep '^ATOM' "$b") || atoms=DIFFER
		echo "  seed $seed  $arm: ATOM $atoms   file $(cmp -s <(grep -v outfile_name "$a") <(grep -v outfile_name "$b") && echo same || echo differs)"
	done
done
