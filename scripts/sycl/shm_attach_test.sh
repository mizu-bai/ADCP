#!/bin/bash
# Verify the shm fix, judging from artifacts and asserting every precondition:
#   - the build fingerprint must be the FIXED one (this is what caught the last
#     attempt testing an unfixed binary: the fingerprint had not changed)
#   - the second process must really have attached
#   - the runs must be long enough to overlap
# Writes its verdict to $D/verdict.txt so a dropped ssh cannot lose it.
set -u
S=$HOME/MetaNovas/adcp-stat3/20x1000000_700000
BIN=$HOME/MetaNovas/ADCP-vibe/adcp_native
D=$HOME/MetaNovas/ver2
rm -rf "$D"; mkdir -p "$D"; cd "$D" || exit 1
exec > "$D/verdict.txt" 2>&1

cp -a "$S"/{constrains,pep.pdb,pepH.pdb,ramaprob.data,seq.txt} . 2>/dev/null
cp "$S/3NJG.trg" .
unzip -o -q 3NJG.trg
find . -name "*.map" -exec cp {} . \; 2>/dev/null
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
for f in transpoints rigidReceptor.C.map; do [ -s "$f" ] || { echo "prep failed: $f"; exit 1; }; done

P='Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0'
SEQ=$(cat seq.txt)
A=( -t 3NJG.trg "$SEQ" -r 1x300000 -p "$P" -s 700000 )
strip() { grep -v '^outfile_name' "$1"; }

echo "fingerprint check:"
FP=$("$BIN" -t 3NJG.trg "$SEQ" -r 1x10 -p "$P" -s 1 -o /dev/null 2>&1 | grep -m1 'ADCP build')
echo "  $FP"
case "$FP" in
*9ea31bc5*) echo "  -> this is the FIXED build" ;;
*)          echo "  -> NOT the fixed build (expected 9ea31bc5); aborting"; exit 1 ;;
esac

t0=$(date +%s); "$BIN" "${A[@]}" -o solo.pdb > solo.out 2> solo.err; t1=$(date +%s)
echo "solo   wall=$((t1-t0))s  $(grep -m1 'shared segment' solo.err | sed 's/^.*: //')"
( "$BIN" "${A[@]}" -o first.pdb > first.out 2> first.err ) &
sleep 3
t2=$(date +%s); "$BIN" "${A[@]}" -o second.pdb > second.out 2> second.err; t3=$(date +%s)
wait
echo "first  $(grep -m1 'shared segment' first.err | sed 's/^.*: //')"
echo "second wall=$((t3-t2))s  $(grep -m1 'shared segment' second.err | sed 's/^.*: //')"
echo
if ! grep -q 'attached to shared segment' second.err; then
	echo "TEST INVALID: the second process did not attach"; exit 1
fi
if cmp -s <(strip solo.pdb) <(strip second.pdb); then
	echo "VERDICT: attacher attached AND matches the creator -> FIXED"
else
	echo "VERDICT: attacher attached but DIFFERS -> still broken"
	echo "  solo  wall $(stat -c%y solo.pdb | cut -c12-19) size $(stat -c%s solo.pdb)"
	echo "  second wall $(stat -c%y second.pdb | cut -c12-19) size $(stat -c%s second.pdb)"
	diff <(strip solo.pdb) <(strip second.pdb) | head -4
fi
