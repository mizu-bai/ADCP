#!/bin/bash
# Build and run the device-vs-host transcendental comparison.  GPU node.
set -u
TGT=${ADCP_TGT:-cuda:sm_89}
SRC=${ADCP_SRC:-$HOME/MetaNovas/ADCP-vibe}
OUT=${ADCP_OUT:-$HOME/MetaNovas/bench_aot/mathtest}
CUDA_HOME=${CUDA_HOME:-/opt/hpc4you/apps/cuda-11.8.0}
ACPP=${ACPP:-$HOME/.conda/envs/acpp-env/bin/acpp}
export PATH="$(dirname "$ACPP"):$PATH"
export LD_LIBRARY_PATH="$HOME/.conda/envs/acpp-env/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing"
cd "$SRC" || exit 1
mkdir -p "$OUT"
"$ACPP" $COMMON --acpp-targets="$TGT" --gcc-toolchain=/usr --cuda-path="$CUDA_HOME" \
	-L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
	scripts/sycl/test_math.cpp -o "$OUT/adcp_mathtest" -lm 2>&1 | tail -5
[ -x "$OUT/adcp_mathtest" ] || { echo "FAIL build"; exit 1; }
echo "--- device vs host, bit for bit ---"
"$OUT/adcp_mathtest"
