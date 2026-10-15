#!/bin/sh
# Cheap device-mode check: compile energy_device.h the way the device pass will
# see it -- C++, ADCP_DEVICE defined -- without SYCL, so it runs anywhere with
# g++ in seconds.
#
# It catches what make check cannot.  sycl_score.cpp includes this header, so a
# header that does not survive C++/ADCP_DEVICE breaks the sm_89 build while the
# host gate stays green -- which is exactly what A1 step 1 (dd88971) did, with
# seven errors that no host build could show.
#
#   sh scripts/sycl/devcheck.sh [source-dir]
#
# It is a proxy, not the real thing: no SYCL, no device code.  For that, run
# scripts/sycl/devgate.sh on master, where the acpp env lives.
set -u
here=$(cd "$(dirname "$0")" 2>/dev/null && pwd)
SRC=${1:-${SRC:-$(cd "$here/../.." 2>/dev/null && pwd)}}
[ -f "$SRC/energy_device.h" ] || SRC=$HOME/MetaNovas/ADCP-vibe
[ -f "$SRC/energy_device.h" ] || { echo "no energy_device.h under $SRC"; exit 2; }

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# The include order and the defines sycl_score.cpp uses, minus SYCL itself; the
# C++ headers stand in for what <sycl/sycl.hpp> pulls in (sqrt, RAND_MAX, NULL).
#
# USE_SYCL is defined even though there is no SYCL here, so that the device-only
# mappings guarded by it are exercised: energy_device.h routes sin/cos/exp/atan2
# to sycl:: on the device, and a proxy that skipped that would pass on a header
# the sm_89 build rejects -- which is exactly what happened (an f64
# transcendental reached the NVPTX backend: "Cannot select: f64 = fsin").
cat > "$TMP/devcheck.cpp" <<'EOF'
#define ADCP_DEVICE 1
#define USE_SYCL 1
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
/* Declarations only: this check is -fsyntax-only.  They stand in for the
   libdevice-lowered functions sycl_score.cpp gets from <sycl/sycl.hpp>. */
namespace sycl {
double sin(double);
double cos(double);
double exp(double);
double atan2(double, double);
}
#include "vec3.h"
#include "rotation.h"
#include "params.h"
#include "peptide.h"
#include "energy.h"
#include "aadict.h"
#include "canonicalAA.h"
#include "energy_device.h"
int main(void) { return 0; }
EOF

cd "$SRC" || exit 2
g++ -std=c++17 -O3 -mavx2 -ffp-contract=off -fno-fast-math -I. \
	-fsyntax-only "$TMP/devcheck.cpp"
rc=$?
if [ $rc -eq 0 ]; then
	echo "devcheck: ok -- energy_device.h compiles as C++ with ADCP_DEVICE"
else
	echo "devcheck: FAILED -- the device pass will not compile this header"
fi
exit $rc
