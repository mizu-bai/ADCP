#!/bin/bash
# Run ON master (via a1_fastbuild.sh on wsl2).  Recompiles only the two
# translation units a change to energy_device.h can affect -- energy.c, the host
# TU that includes it, and sycl_score.cpp, the device one -- and relinks against
# the engine objects the last full build left.  ~2 minutes against ~5, and it is
# only for iterating on a fault: acpp_build.sh stays the real build.
set -eu
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
ACPP=$HOME/.conda/envs/acpp-env/bin/acpp
CUDA_HOME=/opt/hpc4you/apps/cuda-11.8.0
SRC=$HOME/MetaNovas/ADCP-vibe
LABEL=a1
D=$HOME/MetaNovas/bench_aot/$LABEL
COMMON="-std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -Wno-c++11-narrowing -DENGINE_RANK_WEIGHT=0.25"
SERIAL="nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c probe.c \
        rotation.c vec3.c params.c error.c checkpoint_io.c vdw.c canonicalAA.c random16.c"

cd "$SRC" || exit 1
echo "fastbuild: energy.c"
g++ $COMMON -nostdinc++ -DUSE_SYCL -DADCP_BUILD_FP='"fastbuild"' -I. \
	-c energy.c -o energy.aot_$LABEL.o
echo "fastbuild: sycl_score.cpp"
rm -f sycl_score.aot_$LABEL.o
$ACPP $COMMON -DUSE_SYCL --acpp-targets=cuda:sm_89 --gcc-toolchain=/usr \
	--cuda-path="$CUDA_HOME" -L"$CUDA_HOME/lib64" -I"$CUDA_HOME/include" -I. \
	-c sycl_score.cpp -o sycl_score.aot_$LABEL.o 2>&1 | grep -E "error" | head -6 || true
[ -f sycl_score.aot_$LABEL.o ] || { echo "FAIL sycl_score.cpp"; exit 1; }
echo "fastbuild: link"
OBJS=$(for f in $SERIAL; do echo ${f%.c}.aot_$LABEL.o; done)
$ACPP $COMMON --acpp-targets=cuda:sm_89 --gcc-toolchain=/usr --cuda-path="$CUDA_HOME" \
	-L"$CUDA_HOME/lib64" -no-pie $OBJS sycl_score.aot_$LABEL.o -lm -o "$D/adcp_$LABEL" 2>&1 | tail -4
[ -f "$D/adcp_$LABEL" ] || { echo "link failed"; exit 1; }
echo "FAST BUILD OK  $(md5sum "$D/adcp_$LABEL" | cut -c1-10)"
