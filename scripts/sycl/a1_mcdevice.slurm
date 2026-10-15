#!/bin/bash
#SBATCH -J a1mc
#SBATCH -p gworkq
#SBATCH -w node-ada89x1-02
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH -o /home/jhli/MetaNovas/a1mc_%j.out
#
# A1's device gate: run the check case twice with the same SYCL binary -- once
# with the host MC loop, once with the whole loop in one device launch -- and
# require the two outputs to be identical to each other and to the native
# golden.  This is the gate the A1 work exists for: it is not a file hash of a
# header, it is the same case agreeing on every ATOM record.
#
#   STEPS=2000   sbatch scripts/sycl/a1_mcdevice.slurm   # plumbing first
#   STEPS=50000  sbatch scripts/sycl/a1_mcdevice.slurm   # the golden case
#
# The host leg matters as much as the device leg: if the SYCL build's host path
# did not already reproduce the native golden, the comparison would be between
# two unknowns.  Leg-versus-leg identity is the A1 property and does not depend
# on the step count; the golden only means something at 50000.
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
BIN=${BIN:-$HOME/MetaNovas/bench_aot/a1/adcp_a1}
TESTDIR=${TESTDIR:-$HOME/adcp-test/3NJG}
GOLD=a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f
GOLD_STEPS=50000
PARAMS="Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0"
STEPS=${STEPS:-2000}
SEED=${SEED:-424242}

cd "$TESTDIR" || { echo "no $TESTDIR"; exit 1; }
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} steps=$STEPS seed=$SEED"
echo "binary $BIN  md5 $(md5sum "$BIN" | cut -c1-10)  bytes $(stat -c%s "$BIN")"
taskset -pc 0-31 $$ >/dev/null 2>&1

run() {	# $1 = pdb, $2 = log
	local t0 t1
	t0=$(date +%s)
	"$BIN" -t 2 -s "$SEED" "$(cat seq.txt)" -r 1x"$STEPS" -p "$PARAMS" -o "$1" >"$2" 2>&1
	local rc=$?
	t1=$(date +%s)
	echo "  rc=$rc  wall=$((t1 - t0))s"
}
hash() { grep -v '^outfile_name' "$1" | sha256sum | cut -d' ' -f1; }

echo "=== host loop (the SYCL build's own host path) ==="
run /tmp/a1mc_host.pdb /tmp/a1mc_host.log
H=$(hash /tmp/a1mc_host.pdb); echo "  host   $H"

echo "=== device loop, one launch (ADCP_MC_DEVICE=1) ==="
ADCP_MC_DEVICE=1 run /tmp/a1mc_dev.pdb /tmp/a1mc_dev.log
D=$(hash /tmp/a1mc_dev.pdb); echo "  device $D"

echo "=== verdict ==="
if cmp -s /tmp/a1mc_host.pdb /tmp/a1mc_dev.pdb; then
	echo "  host and device byte-identical: YES"
else
	echo "  host and device byte-identical: NO"
	echo "  differing lines: $(diff <(grep -v '^outfile_name' /tmp/a1mc_host.pdb) <(grep -v '^outfile_name' /tmp/a1mc_dev.pdb) | grep -c '^[<>]')"
	diff <(grep -v '^outfile_name' /tmp/a1mc_host.pdb) <(grep -v '^outfile_name' /tmp/a1mc_dev.pdb) | head -30
fi
if [ "$STEPS" = "$GOLD_STEPS" ]; then
	echo "  golden $GOLD"
	[ "$H" = "$GOLD" ] && echo "  host   == golden : YES" || echo "  host   == golden : NO"
	[ "$D" = "$GOLD" ] && echo "  device == golden : YES" || echo "  device == golden : NO"
else
	echo "  (golden not checked: it is the $GOLD_STEPS-step case, this ran $STEPS)"
fi

echo "--- device leg: the lines that matter ---"
grep -iE "sycl|device|buffer|exhaust|A1|backend" /tmp/a1mc_dev.log | head -15
echo "--- device leg: tail ---"
tail -4 /tmp/a1mc_dev.log
