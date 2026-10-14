#!/bin/bash
# How much does the GPU deliver when many processes share it the way a pool
# does?  This is the number that decides the GPU question.
#
# The bar, measured on the CPU: a pool is 20M steps and takes ~300 s of a node,
# i.e. ~67,000 steps/s of useful work per CPU node.  The GPU has to reach that
# to be worth using, because a GPU pool would free the node rather than add to
# it.
#
# N replica processes, different seeds, 20,000 steps each, one wall clock for
# the batch.  Every process asserts its device.
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
# MPS is not running on these nodes by default, and without it CUDA processes
# timeshare the device: four of them measured 3x *worse* than one.  Start the
# daemon here and let the clients inherit the pipe directory.
BIN=${1:-$HOME/MetaNovas/bench_aot/g0/adcp_g0}
STEPS=${2:-20000}
D=$HOME/MetaNovas/mps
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

# The site's working recipe (a production job on this cluster): MPS needs its
# pipe directory on a LOCAL filesystem.  Under the NFS home it fails silently --
# no daemon, no error, and every number after that is a timesliced one.  The
# control tool comes from the driver, so it only exists on the GPU nodes.
MPSCTL=$(command -v nvidia-cuda-mps-control 2>/dev/null || true)
[ -n "$MPSCTL" ] || MPSCTL=/usr/bin/nvidia-cuda-mps-control
if [ ! -x "$MPSCTL" ]; then
	echo "MPS: $MPSCTL not found on this node -- cannot measure concurrency"
	exit 1
fi
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps_${SLURM_JOB_ID:-$$}
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log_${SLURM_JOB_ID:-$$}
rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

# Readiness is the control SOCKET, not a server process: nvidia-cuda-mps-server
# is started lazily by the first client, so checking for it declares success a
# failure.  The control daemon logs "Starting control daemon using socket ...".
STARTED_MPS=0
if [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ]; then
	echo "MPS: a control daemon is already up on this node"
else
	"$MPSCTL" -d < /dev/null
	for i in 1 2 3 4 5 6 7 8 9 10; do
		[ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] && break
		sleep 1
	done
	STARTED_MPS=1
fi
if [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ]; then
	echo "MPS: control socket up at $CUDA_MPS_PIPE_DIRECTORY/control"
else
	echo "MPS: FAILED TO START -- refusing to report timesliced numbers"
	ls -la "$CUDA_MPS_PIPE_DIRECTORY" 2>/dev/null | head -3
	cat "$CUDA_MPS_LOG_DIRECTORY"/*.log 2>/dev/null | head -5
	exit 1
fi
echo "MPS: server processes appear when the first client connects, so that is not the check"
export CUDA_MPS_LOG_DIRECTORY
[ "$STARTED_MPS" = 1 ] && trap 'echo quit | "$MPSCTL" > /dev/null 2>&1; rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"' EXIT

# On this cluster Slurm hands the batch step an affinity mask of 24 CPUs
# (0,2,4,6,8,10,12,14,16-31) even when the job is allocated all 32 of an
# exclusive node -- the cgroup cpuset allows 0-31, so the mask is what limits
# us, not the allocation.  Widen it to every CPU the cgroup grants, which is
# what "32 processes on 32 logical cores" has to mean.  Children inherit the
# mask, so this is the single place it has to happen.
ALL=$(nproc --all 2>/dev/null || nproc)
taskset -pc 0-$((ALL - 1)) $$ > /dev/null 2>&1 || true
NCORE=$(nproc)
NPROC=$NCORE
echo "cpu set: cgroup $(cat /sys/fs/cgroup/cpuset.cpus.effective 2>/dev/null || echo n/a), affinity now $(taskset -pc $$ 2>/dev/null | sed 's/.*: //')"
echo "         nproc --all $ALL, usable $NCORE"
echo "host $(hostname)  binary $(basename $BIN)  $(md5sum $BIN | cut -c1-10)"
echo "cores: slurm granted $NCORE, nproc sees $NPROC   steps per process $STEPS"
echo "Only sweeps up to the core count are comparable: beyond it the host side is"
echo "oversubscribed and the aggregate falls for a reason that has nothing to do"
echo "with the GPU (32 processes on 24 cores measured 29,568 against 31,442 at 24)."
echo
echo
echo "   N   wall(s)  per-proc steps/s   AGGREGATE steps/s   on GPU   (x of the 67,000 bar)"
# Every process uses the SAME seed on purpose.  Seeds differ in cost by a
# factor of two or more (seed 710000 takes 43 s where 700000 takes 18), so a
# sweep that varies the seed set cannot be compared across N.  Identical work
# and identical access patterns make the aggregate exactly N times the
# per-process rate, which is what a scaling curve needs.
NLIST=${3:-"1 4 8 16 24 32"}
for N in $NLIST; do
	for i in $(seq 1 $N); do
		"$BIN" -t 3NJG.trg "$SEQ" -r 1x${STEPS} -p "$P" -s 700001 \
			-o "$D/p_${N}_$i.pdb" > "$D/o_${N}_$i" 2> "$D/e_${N}_$i" &
	done
	t0=$(date +%s.%N)
	wait
	t1=$(date +%s.%N)
	w=$(echo "$t1-$t0" | bc)
	oncpu=$(grep -l "OpenMP host device" "$D"/e_${N}_* 2>/dev/null | wc -l)
	ok=$(grep -l "successfully finished" "$D"/e_${N}_* 2>/dev/null | wc -l)
	# only the processes that finished did work.  At roughly 500 MB of VRAM
	# each, the card caps how many can exist at once, and charging the
	# aggregate for processes that never started inflates it.
	agg=$(echo "scale=0; $ok * $STEPS / $w" | bc)
	per=$(echo "scale=0; $STEPS / $w" | bc)
	printf "%4d %9.2f %17d %19d %8s   (%.2fx)  finished %d/%d%s\n" \
		"$N" "$w" "$per" "$agg" \
		"$([ "$oncpu" -gt 0 ] && echo "NO:$oncpu" || echo yes)" \
		"$(echo "scale=2; $agg / 67000" | bc)" "$ok" "$N" \
		"$([ "$N" -gt "$NCORE" ] && echo "   <-- N exceeds the $NCORE cores granted: host oversubscribed, GPU number still valid" || echo "")"
done
echo
echo "bar: 67,000 steps/s (what one CPU node delivers as pool work)"
