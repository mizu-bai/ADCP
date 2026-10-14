#!/bin/bash
# Build and run the cooperative-search bit-comparison test (stage 3a's gate).
#
#   scripts/sycl/test_coop.sh [label] [trials]
#
# Produces $OUT/adcp_cooptest and runs it.  It must run on the GPU node:
#   srun -p gworkq -w node-ada89x1-02 --gres=gpu:1 -n1 -c8 --time=00:20:00 \
#        bash ~/MetaNovas/ADCP-vibe/scripts/sycl/test_coop.sh coop 20
set -u
LABEL=${1:-coop}
TRIALS=${2:-20}
TGT=${ADCP_TGT:-cuda:sm_89}
SRC=${ADCP_SRC:-$HOME/MetaNovas/ADCP-vibe}
OUT=${ADCP_OUT:-$HOME/MetaNovas/bench_aot/$LABEL}
CUDA_HOME=${CUDA_HOME:-/opt/hpc4you/apps/cuda-11.8.0}
ACPP=${ACPP:-$HOME/.conda/envs/acpp-env/bin/acpp}
export PATH="$(dirname "$ACPP"):$PATH"
export LD_LIBRARY_PATH="$HOME/.conda/envs/acpp-env/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export ADCP_SYCL_DEVICE=${ADCP_SYCL_DEVICE:-gpu}
export ADCP_COOP=${ADCP_COOP:-1}   # the test compares the cooperative path, which is opt-in
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing"

cd "$SRC" || exit 1
mkdir -p "$OUT"

echo "=== source fingerprint (check before believing anything below) ==="
for f in sycl_score.cpp sycl_score.h energy_device.h peptide.h canonicalAA.h \
	 scripts/sycl/test_coop.cpp; do
	printf "  %-28s %s\n" "$f" "$(md5sum "$f" | cut -c1-10)"
done
echo "  目标 $TGT   标签 $LABEL   trials $TRIALS"

echo "=== build ==="
"$ACPP" $COMMON -DUSE_SYCL --acpp-targets="$TGT" --gcc-toolchain=/usr \
	--cuda-path="$CUDA_HOME" -L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
	sycl_score.cpp scripts/sycl/test_coop.cpp -o "$OUT/adcp_cooptest" -lm 2>&1 | tail -25
[ -x "$OUT/adcp_cooptest" ] || { echo "FAIL: build"; exit 1; }
echo "  ok  $OUT/adcp_cooptest  ($(stat -c%s "$OUT/adcp_cooptest") bytes)"

echo "=== run ==="
"$OUT/adcp_cooptest" "$TRIALS"
rc=$?
echo "  exit $rc"
exit $rc
