#!/bin/bash
# Build the SYCL engine and say exactly what it was built from.
#
# The point of the header below is the hash line.  A whole day went into
# measurements of a file that had never been copied to the build machine: the
# sync pattern was `*.h *.c` and the SYCL file is `sycl_score.cpp`, so every
# build compiled whatever was already there.  Three readings came back 948, 952,
# 952 -- stable enough to look real -- and all three were the same stale source.
# The binary hash did change, because it was rebuilt; it had just been rebuilt
# from the wrong file.
#
# So: print the hash of every source that goes in, before building.  A
# substitution then shows up as a changed number instead of a plausible one.
#
# usage: sycl_build.sh [target] [label]
set -u
TGT=${1:-cuda:sm_89}
LABEL=${2:-sycl}
SRC=${ADCP_SRC:-$HOME/MetaNovas/ADCP-vibe}
OUT=${ADCP_OUT:-$HOME/MetaNovas/bench_sycl}
CUDA_HOME=${CUDA_HOME:-/opt/hpc4you/apps/cuda-11.8.0}
ACPP=${ACPP:-$HOME/.conda/envs/acpp-env/bin/acpp}
export PATH="$(dirname "$ACPP"):$PATH"
export LD_LIBRARY_PATH="$HOME/.conda/envs/acpp-env/lib:${LD_LIBRARY_PATH:-}"

SERIAL="nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c probe.c \
        rotation.c vec3.c params.c error.c checkpoint_io.c vdw.c canonicalAA.c"
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math"

cd "$SRC" || exit 1
mkdir -p "$OUT"

echo "=== 源码指纹（构建前必须核对）==="
for f in $SERIAL sycl_score.cpp energy_device.h energy.h params.h; do
	printf "  %-18s %s\n" "$f" "$(md5sum "$f" | cut -c1-10)"
done
echo "  目标 $TGT   标签 $LABEL"

echo "=== 引擎对象（g++，-nostdinc++）==="
for f in $SERIAL; do
	g++ $COMMON -nostdinc++ -DUSE_SYCL -I. -c "$f" -o "${f%.c}.$LABEL.o" 2>/dev/null \
		|| { echo "FAIL $f"; exit 1; }
done
echo "  ok"

echo "=== sycl_score.cpp（acpp）==="
"$ACPP" $COMMON -DUSE_SYCL --acpp-targets="$TGT" --gcc-toolchain=/usr \
	--cuda-path="$CUDA_HOME" -L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
	-c sycl_score.cpp -o "sycl_score.$LABEL.o" 2>&1 | grep -E "error" | head -5
[ -f "sycl_score.$LABEL.o" ] || { echo "FAIL sycl_score.cpp"; exit 1; }
echo "  ok"

echo "=== 链接 ==="
OBJS=$(for f in $SERIAL; do echo "${f%.c}.$LABEL.o"; done)
"$ACPP" $COMMON --acpp-targets="$TGT" --gcc-toolchain=/usr --cuda-path="$CUDA_HOME" \
	-L"$CUDA_HOME/lib64" -no-pie $OBJS "sycl_score.$LABEL.o" -lm -o "$OUT/adcp_$LABEL" \
	2>&1 | grep -E "error" | head -5
if [ -f "$OUT/adcp_$LABEL" ]; then
	echo "  产出 $OUT/adcp_$LABEL ($(stat -c%s "$OUT/adcp_$LABEL") 字节)"
	echo "  二进制 md5 $(md5sum "$OUT/adcp_$LABEL" | cut -c1-10)"
else
	echo "  链接失败"; exit 1
fi
