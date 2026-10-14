#!/bin/bash
# Does a GPU-path engine process actually use a core while it waits?  The
# engine's own timers say its host compute is 4% of the wall, but a SYCL
# runtime that spin-waits on completion shows up as a busy core anyway.  The
# difference decides how many chains a process can drive: if each process pins
# a core, the node's 32 cores bound the process count, and K chains per process
# is the only way to scale.
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
BIN=${1:-$HOME/MetaNovas/bench_aot/g5/adcp_g5}
STEPS=${2:-20000}
D=$HOME/MetaNovas/cpucost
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
echo "=== device assertion ==="
"$BIN" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o "$D/p.pdb" 2>&1 | grep -m1 "SYCL device"
echo
echo "=== one process: wall against CPU time ==="
/usr/bin/time -f "  real %e s   user %U s   sys %S s   cpu %P" \
	"$BIN" -t 3NJG.trg "$SEQ" -r 1x${STEPS} -p "$P" -s 700001 -o "$D/one.pdb" \
	> "$D/one.out" 2> "$D/one.err"
grep -E "real|SYCL report" "$D/one.err" | tail -2
echo
echo "=== eight concurrent processes ==="
/usr/bin/time -f "  real %e s   user %U s   sys %S s   cpu %P  (eight processes together)" \
	bash -c 'for i in 1 2 3 4 5 6 7 8; do "$0" -t 3NJG.trg "$1" -r 1x'"${STEPS}"' -p "$2" -s 700001 -o '$D'/m$i.pdb > /dev/null 2>&1 & done; wait' \
	"$BIN" "$SEQ" "$P" 2> "$D/eight.err"
tail -1 "$D/eight.err"
echo
echo "=== per-process view: is the thread spinning? ==="
"$BIN" -t 3NJG.trg "$SEQ" -r 1x${STEPS} -p "$P" -s 700002 -o "$D/spin.pdb" > /dev/null 2>&1 &
pid=$!
sleep 4
for s in 1 2 3; do
	read -r utime stime < <(awk '{print $14, $15}' /proc/$pid/stat 2>/dev/null)
	echo "  sample $s: utime=$utime stime=$stime ticks ($(( (utime + stime) / 100 )) s of CPU so far)"
	sleep 2
done
wait $pid 2>/dev/null
echo "  (100 ticks = 1 s; a spinning process gains ~200 ticks per 2 s of wall)"
