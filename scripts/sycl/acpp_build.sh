#!/bin/bash
# AOT build of the SYCL engine, with a source fingerprint that decides whether
# the cached objects may be reused.
#
# The old version kept an object if a file with its name existed, so a header
# change -- or a failed sycl_score.cpp compile -- silently linked the previous
# object.  That is the same failure as the *.h *.c sync that cost a day: a
# measurement that succeeds against the wrong input.  Now the md5 of every
# source and header decides, and the sycl object is always recompiled from
# scratch so a failed compile cannot leave a usable-looking one behind.
#
# usage: acpp_build.sh [target] [label]
set -u
TGT=${1:-cuda:sm_89}
LABEL=${2:-sm89}
SRC=$HOME/MetaNovas/ADCP-vibe
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:${LD_LIBRARY_PATH:-}
ACPP=$HOME/.conda/envs/acpp-env/bin/acpp
CUDA_HOME=/opt/hpc4you/apps/cuda-11.8.0
D=$HOME/MetaNovas/bench_aot/$LABEL
mkdir -p "$D"
cd "$SRC" || exit 1

SERIAL="nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c probe.c \
        rotation.c vec3.c params.c error.c checkpoint_io.c vdw.c canonicalAA.c random16.c"
# ADCP_EXTRA carries defines that select an experimental arm (-DADCP_F32_MAPS
# and the like).  It is part of the fingerprint so that two arms of the same
# sources cannot report the same build identity.
EXTRA=${ADCP_EXTRA:-}
# ENGINE_RANK_WEIGHT is the Makefile's RANKW (default 0.25).  Without it this
# build is not the same engine as the native one: ergtot() -- enabled by the
# non-NS "tmask |= 0x8800" in main.c, so it is on for every MC run -- prints
# 4*S - 3*extE in the totalE field instead of the raw totenergy(), which is what
# makes the driver's 0.25/0.75 ranking collapse to the weighted score.  A build
# without the define prints a different number in the output PDB, so no hash
# comparison against the golden can pass.  (The value happens to agree when
# extE is exactly 0, which is why a short run hides it.)
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing -DENGINE_RANK_WEIGHT=${RANKW:-0.25} $EXTRA"

# The fingerprint must carry the arm's defines (so two arms cannot claim the
# same identity) and must contain NO SPACES: it is passed as
# -DADCP_BUILD_FP='"..."' and a space splits that argument, leaving the macro
# empty and main.c failing to compile with "expected primary-expression".
# tag by *label*, which is short and readable: stripping the dashes out of the
# defines produced "DADCP_STATSDADCP_F32_MAP" and truncated away the very string
# the build assertion greps for
{ [ -n "$EXTRA" ] && [ "$LABEL" != "sm89" ]; } && EXTRA_TAG="-$LABEL" || EXTRA_TAG=""
FP=$(md5sum $SERIAL sycl_score.cpp *.h | md5sum | cut -d' ' -f1)$EXTRA_TAG
STAMP="$D/source.md5"
REUSE=0
[ -f "$STAMP" ] && [ "$(cat "$STAMP")" = "$FP" ] && [ -f "$D/adcp_$LABEL" ] && REUSE=1

echo "=== AOT $TGT label=$LABEL  指纹 $FP  reuse=$REUSE ==="
for f in energy_device.h sycl_score.cpp sycl_score.h peptide.h canonicalAA.h energy.h; do
	printf "  %-20s %s\n" "$f" "$(md5sum "$f" | cut -c1-10)"
done

if [ "$REUSE" = 1 ]; then
	echo "  源码未变，复用对象（二进制 $(stat -c%s "$D/adcp_$LABEL") 字节，md5 $(md5sum "$D/adcp_$LABEL" | cut -c1-10)）"
	exit 0
fi

rm -f *.aot_$LABEL.o
# Compile each engine source separately and REPORT the error: an earlier
# version sent stderr to /dev/null and printed only "FAIL energy.c", which cost
# two five-minute build cycles to diagnose by hand.
for f in $SERIAL; do
	if ! g++ $COMMON -nostdinc++ -DUSE_SYCL -DADCP_BUILD_FP='"'"'"$FP"'"'"' -I. -c "$f" -o "${f%.c}.aot_$LABEL.o" 2>"$D/cc_$f.log"; then
		echo "FAIL $f -- first errors:"
		grep -E "error:" "$D/cc_$f.log" | head -4 | sed 's/^/    /'
		exit 1
	fi
done
echo "  引擎对象 ok"

$ACPP $COMMON -DUSE_SYCL --acpp-targets="$TGT" --gcc-toolchain=/usr \
      --cuda-path="$CUDA_HOME" -L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
      -c sycl_score.cpp -o "sycl_score.aot_$LABEL.o" 2>&1 | grep -E "error" | head -6
[ -f "sycl_score.aot_$LABEL.o" ] || { echo "FAIL sycl_score.cpp (device)"; exit 1; }
echo "  sycl_score ok"

OBJS=$(for f in $SERIAL; do echo ${f%.c}.aot_$LABEL.o; done)
$ACPP $COMMON --acpp-targets="$TGT" --gcc-toolchain=/usr --cuda-path="$CUDA_HOME" \
      -L"$CUDA_HOME/lib64" -no-pie $OBJS "sycl_score.aot_$LABEL.o" -lm -o "$D/adcp_$LABEL" 2>&1 \
      | grep -E "error" | head -4
[ -f "$D/adcp_$LABEL" ] || { echo "链接失败"; exit 1; }
echo "$FP" > "$STAMP"
echo "  产出 $D/adcp_$LABEL ($(stat -c%s "$D/adcp_$LABEL") 字节, md5 $(md5sum "$D/adcp_$LABEL" | cut -c1-10))"
