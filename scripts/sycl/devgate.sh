#!/bin/bash
# The real device gate: compile sycl_score.cpp -- the translation unit that
# defines ADCP_DEVICE and includes energy_device.h -- for the GPU with
# AdaptiveCpp.
#
# Neither other gate can judge a header the device pass compiles: make check
# builds the C99 engine only, and scripts/sycl/devcheck.sh is a C++ proxy with
# no SYCL.  A1 step 1 (dd88971) passed both and still failed sm_89 with seven
# errors.
#
# Run it on master, where the acpp env and the CUDA toolkit live:
#
#   ./rsh.sh master scripts/sycl/devgate.sh [cuda:sm_89]
#
# The recipe is acpp_build.sh's sycl_score.cpp step on its own, so a failure
# costs one compile rather than a whole AOT build.  The object is written to
# /tmp and thrown away; this gate answers "does it compile", nothing else.
set -u
SRC=${SRC:-$HOME/MetaNovas/ADCP-vibe}
TGT=${1:-cuda:sm_89}
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:${LD_LIBRARY_PATH:-}
ACPP=$HOME/.conda/envs/acpp-env/bin/acpp
CUDA_HOME=/opt/hpc4you/apps/cuda-11.8.0
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing"

cd "$SRC" || { echo "no $SRC on $(hostname)"; exit 1; }
echo "host=$(hostname)  target=$TGT"
if [ ! -x "$ACPP" ]; then
	echo "no AdaptiveCpp at $ACPP"
	ls "$HOME/.conda/envs" 2>&1
	exit 1
fi
echo "energy_device.h md5 $(md5sum energy_device.h | cut -c1-10)"
echo "sycl_score.cpp   md5 $(md5sum sycl_score.cpp | cut -c1-10)"

rm -f /tmp/sycl_score_gate.o
"$ACPP" $COMMON -DUSE_SYCL --acpp-targets="$TGT" --gcc-toolchain=/usr \
	--cuda-path="$CUDA_HOME" -L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
	-c sycl_score.cpp -o /tmp/sycl_score_gate.o > /tmp/sycl_gate.log 2>&1
rc=$?

echo "acpp rc=$rc"
if [ -f /tmp/sycl_score_gate.o ]; then
	echo "devgate: ok -- device translation unit produced an object ($(stat -c%s /tmp/sycl_score_gate.o) bytes)"
else
	echo "devgate: FAILED -- the device translation unit does not compile"
fi
echo "--- first errors ---"
grep -m 10 "error:" /tmp/sycl_gate.log || echo "(none)"
echo "--- log tail ---"
tail -3 /tmp/sycl_gate.log
exit $rc
