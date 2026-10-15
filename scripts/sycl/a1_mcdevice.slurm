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
# A1's device gate.  Three legs on the same case, same seed, same step count:
#
#   native   the C99 build, the reference trajectory
#   syclhost the SYCL build with the host MC loop
#   sycldevice the SYCL build with the whole loop in one device launch
#
# Two things have to hold.  native == syclhost says the SYCL port is the same
# engine as the reference (it was not: the build was missing
# -DENGINE_RANK_WEIGHT, so ergtot() printed a different totalE).  syclhost ==
# sycldevice is the A1 property.
#
# One difference is structural and expected: the engine's non-NS "tmask |= 0x8800"
# leaves the pdbout and ergtot probes on for every MC run, and ADCP_PROBE is a
# no-op on the device, so a device run writes no in-loop snapshots.  The final
# model -- written by main() after the loop, not by a probe -- is trajectory
# determined in both legs and is compared separately.
#
#   STEPS=2000  sbatch scripts/sycl/a1_mcdevice.slurm
#   STEPS=50000 sbatch scripts/sycl/a1_mcdevice.slurm   # the golden case
set -u
export PATH=/opt/hpc4you/apps/cuda-12.4.0/bin:$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
BIN_SYCL=${BIN_SYCL:-$HOME/MetaNovas/bench_aot/a1/adcp_a1}
BIN_NATIVE=${BIN_NATIVE:-$HOME/MetaNovas/adcp_native}
TESTDIR=${TESTDIR:-$HOME/adcp-test/3NJG}
GOLD=a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f
GOLD_STEPS=50000
PARAMS="Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0"
STEPS=${STEPS:-2000}
SEED=${SEED:-424242}
OUT=$HOME/MetaNovas/a1mc_${SLURM_JOB_ID:-manual}

cd "$TESTDIR" || { echo "no $TESTDIR"; exit 1; }
mkdir -p "$OUT"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} steps=$STEPS seed=$SEED"
echo "sycl   $BIN_SYCL   md5 $(md5sum "$BIN_SYCL" | cut -c1-10)"
echo "native $BIN_NATIVE md5 $(md5sum "$BIN_NATIVE" 2>/dev/null | cut -c1-10)"
echo "artifacts $OUT"
taskset -pc 0-31 $$ >/dev/null 2>&1

run() {	# $1 label, $2 binary, $3 env-assignment or "-"
	local t0 t1
	t0=$(date +%s)
	if [ "$3" = "-" ]; then
		"$2" -t 2 -s "$SEED" "$(cat seq.txt)" -r 1x"$STEPS" -p "$PARAMS" -o "$OUT/$1.pdb" >"$OUT/$1.log" 2>&1
	else
		# unquoted: $3 may carry several assignments
		env $3 "$2" -t 2 -s "$SEED" "$(cat seq.txt)" -r 1x"$STEPS" -p "$PARAMS" -o "$OUT/$1.pdb" >"$OUT/$1.log" 2>&1
	fi
	local rc=$?
	t1=$(date +%s)
	echo "  $1 rc=$rc wall=$((t1 - t0))s  models=$(grep -c '^MODEL' "$OUT/$1.pdb" 2>/dev/null)  lines=$(wc -l < "$OUT/$1.pdb" 2>/dev/null)"
}
hash()  { grep -v '^outfile_name' "$1" | sha256sum | cut -d' ' -f1; }
# the last MODEL block and everything after it: written by main(), not a probe
lastmodel() { awk '/^MODEL/{last=NR} {l[NR]=$0} END{for(i=last;i<=NR;i++) print l[i]}' "$1"; }

# The clean A1 comparison is native against device: the device kernel runs the
# scalar algorithm (the chain, flat and coop paths are all compiled out under
# ADCP_DEVICE), so it is the same algorithm as the C99 build, in a kernel.  The
# SYCL host leg is kept as a third point because the port's own claim lives
# there -- but its default is the stage-3 chain kernel, which is a different
# implementation, so native != syclhost is stage 3's question, not A1's.  A
# "scalar host" leg was tried and abandoned: ADCP_CHAIN=0 does not give the
# scalar algorithm, it gives the flat path, which took minutes for 300 steps.

echo "=== native (C99 reference) ==="
run native "$BIN_NATIVE" -
HN=$(hash "$OUT/native.pdb"); echo "  hash $HN"

echo "=== sycl host loop (default: stage-3 chain kernel) ==="
run hostchain "$BIN_SYCL" -
HC=$(hash "$OUT/hostchain.pdb"); echo "  hash $HC"

echo "=== sycl device loop, one launch ==="
run device "$BIN_SYCL" "ADCP_MC_DEVICE=1"

echo "=== sycl device loop, with the staged diagnostics (markers only) ==="
# The staged leg calls crankshaft before the loop, so it mutates the chain: its
# hash is meaningless, its markers are not.
run devicediag "$BIN_SYCL" "ADCP_MC_DEVICE=1 ADCP_MC_DIAG=1"
HD=$(hash "$OUT/device.pdb"); echo "  hash $HD"

echo "=== verdict ==="
[ "$HN" = "$HD" ] && echo "  native == device            : YES   <- the A1 property" || echo "  native == device            : NO    <- the A1 property"
[ "$HN" = "$HC" ] && echo "  native == syclhost(default) : YES" || echo "  native == syclhost(default) : NO    (stage 3's question, not A1's)"
for p in native hostchain device; do
	lastmodel "$OUT/$p.pdb" > "$OUT/$p.final"
	echo "  $p final model: $(wc -l < "$OUT/$p.final") lines  hash $(sha256sum < "$OUT/$p.final" | cut -c1-16)"
done
for pair in "native device" "hostchain device"; do
	set -- $pair
	if cmp -s "$OUT/$1.final" "$OUT/$2.final"; then
		echo "  $1 and $2 FINAL MODEL identical: YES"
	else
		echo "  $1 and $2 FINAL MODEL identical: NO  ($(diff "$OUT/$1.final" "$OUT/$2.final" | grep -c '^[<>]') differing lines)"
	fi
done
echo "  --- log: the trajectory-determined lines ---"
for p in native hostchain device; do
	printf "  %-9s best: %s\n" "$p" "$(grep -m1 'best target energy' "$OUT/$p.log" || echo '(none)')"
done

if [ "$STEPS" = "$GOLD_STEPS" ]; then
	echo "=== golden ($GOLD_STEPS steps) ==="
	echo "  golden $GOLD"
	[ "$HN" = "$GOLD" ] && echo "  native == golden : YES" || echo "  native == golden : NO"
	[ "$HH" = "$GOLD" ] && echo "  host   == golden : YES" || echo "  host   == golden : NO"
else
	echo "  (golden not checked: it is the $GOLD_STEPS-step case, this ran $STEPS)"
fi
echo "--- staged diagnostic leg ---"
grep -E "SYCL A1" "$OUT/devicediag.log" | head -6
echo "--- device leg: the lines that matter ---"
grep -iE "sycl|device|exhaust|A1|backend" "$OUT/device.log" | head -12
echo "--- device leg tail ---"
tail -3 "$OUT/device.log"
