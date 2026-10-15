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
		env "$3" "$2" -t 2 -s "$SEED" "$(cat seq.txt)" -r 1x"$STEPS" -p "$PARAMS" -o "$OUT/$1.pdb" >"$OUT/$1.log" 2>&1
	fi
	local rc=$?
	t1=$(date +%s)
	echo "  $1 rc=$rc wall=$((t1 - t0))s  models=$(grep -c '^MODEL' "$OUT/$1.pdb" 2>/dev/null)  lines=$(wc -l < "$OUT/$1.pdb" 2>/dev/null)"
}
hash()  { grep -v '^outfile_name' "$1" | sha256sum | cut -d' ' -f1; }
# the last MODEL block and everything after it: written by main(), not a probe
lastmodel() { awk '/^MODEL/{last=NR} {l[NR]=$0} END{for(i=last;i<=NR;i++) print l[i]}' "$1"; }

echo "=== native (C99 reference) ==="
run native "$BIN_NATIVE" -
HN=$(hash "$OUT/native.pdb"); echo "  hash $HN"

echo "=== sycl host loop ==="
run host "$BIN_SYCL" -
HH=$(hash "$OUT/host.pdb"); echo "  hash $HH"

echo "=== sycl device loop, one launch ==="
run device "$BIN_SYCL" ADCP_MC_DEVICE=1
HD=$(hash "$OUT/device.pdb"); echo "  hash $HD"

echo "=== verdict ==="
[ "$HN" = "$HH" ] && echo "  native == syclhost      : YES" || echo "  native == syclhost      : NO"
[ "$HH" = "$HD" ] && echo "  syclhost == sycldevice  : YES" || echo "  syclhost == sycldevice  : NO  (in-loop probe snapshots are expected to differ)"
for p in native host device; do
	lastmodel "$OUT/$p.pdb" > "$OUT/$p.final"
	echo "  $p final model: $(wc -l < "$OUT/$p.final") lines  hash $(sha256sum < "$OUT/$p.final" | cut -c1-16)"
done
if cmp -s "$OUT/host.final" "$OUT/device.final"; then
	echo "  host and device FINAL MODEL identical: YES"
else
	echo "  host and device FINAL MODEL identical: NO"
	echo "  differing final-model lines: $(diff "$OUT/host.final" "$OUT/device.final" | grep -c '^[<>]')"
	diff "$OUT/host.final" "$OUT/device.final" | head -20
fi
echo "  --- log: the trajectory-determined lines ---"
for p in native host device; do
	printf "  %-7s best: %s\n" "$p" "$(grep -m1 'best target energy' "$OUT/$p.log" || echo '(none)')"
done

if [ "$STEPS" = "$GOLD_STEPS" ]; then
	echo "=== golden ($GOLD_STEPS steps) ==="
	echo "  golden $GOLD"
	[ "$HN" = "$GOLD" ] && echo "  native == golden : YES" || echo "  native == golden : NO"
	[ "$HH" = "$GOLD" ] && echo "  host   == golden : YES" || echo "  host   == golden : NO"
else
	echo "  (golden not checked: it is the $GOLD_STEPS-step case, this ran $STEPS)"
fi
echo "--- device leg: the lines that matter ---"
grep -iE "sycl|device|exhaust|A1|backend" "$OUT/device.log" | head -12
echo "--- device leg tail ---"
tail -3 "$OUT/device.log"
