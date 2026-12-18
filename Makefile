# ADCP -- AutoDock CrankPep
#
#   make               C99 reference build (golden bit-identical, default)
#   make cpu-icx       Intel icx C99 build (golden bit-identical, fastest)
#   make cpu-pgo       GCC PGO+LTO C99 build (golden bit-identical)
#   make release       Production drop-in binary (reconstructed orig2019 physics,
#                      uses icx if in PATH else gcc)
#   make release-fast  High-throughput tuning binary (+TRANSOPT_FAST=1,
#                      uses icx if in PATH else gcc)
#   make release-gcc / make release-fast-gcc   Explicit GCC release builds
#   make check         Verify golden SHA-256 on 3NJG (50k steps)
#   make asan          AddressSanitizer + UndefinedBehaviorSanitizer check
#   make peptcpp       C++17 build (SYCL port groundwork)
#   make peptmpi       MPI parallel-tempering build (needs an MPI compiler)
#   make clean
#
# The C++17 build is verified to be bit-for-bit identical to the C99 build
# (identical ATOM records and identical reported energies), which requires:
#   -ffp-model=precise -ffp-contract=off   no reassociation / no FMA contraction
#   -nostdinc++                            use glibc math.h, not libstdc++'s,
#                                          so sqrt(float) resolves to sqrt(double)
#                                          exactly as it does in C
#   -Wno-c++11-narrowing                   keep C's implicit double->float
#                                          conversions in braced initialisers

CC       = gcc
CXX      = icpx
MPICC    = mpicc
# Compilers this tree has been built with, all producing identical output:
#
#   gcc  -std=c99   -O3 -mavx2 -ffp-contract=off
#   g++  -std=c++17 -O3 -mavx2 -ffp-contract=off -nostdinc++
#   icc  -std=c99   -O3 -mavx2 -fp-model precise
#   icx  -std=c99   -O3 -mavx2 -ffp-model=precise -ffp-contract=off
#   icpx -std=c++17 -O3 -mavx2 -ffp-model=precise -ffp-contract=off -nostdinc++
#
# -nostdinc++ is not optional for the C++ builds.  libstdc++'s <math.h> adds
# float overloads, so sqrt(float) resolves to sqrtf where C promotes it to
# sqrt(double); over a run that changes the last digits of every energy and
# the trajectory drifts (1498 differing ATOM records over 200k steps with
# g++).  Without it the C++ build is not the same program as the C build.
#
# icpc, the classic Intel C++ compiler, cannot build this: it predefines
# _GNU_SOURCE, which switches on glibc's _Float32/_Float64 declarations in
# <stdlib.h>, and its 2021 front end does not know those types.  Every file
# but canonicalAA.c hits it.  icc is fine -- the C front end never takes
# that path -- so there is no useful icc/icpc split either.
#
# icx and icpx run the hot loops about 8% faster than gcc and g++ (32.9G vs
# 35.9G cycles over 100k steps) and produce identical output, so they are
# worth using when available.  gcc stays the default because it is always
# there.

# -O3 is load bearing, not cosmetic: the structure-of-arrays clash scan in
# energy.c only vectorises at -O3.  Compiled at -O2 it is measurably *slower*
# than the scalar loop it replaced (62.4G cycles vs 48.2G over 100k steps).
OPT      = -O3
# Instruction set the hot loops are compiled for.  The scan is written in
# plain C, so this only decides the vector width -- AVX2 gives four doubles
# per iteration.  Override with -march=native or -msse2 as needed; results
# are identical either way.
ARCH     = -mavx2

# -Wshadow=local catches a local shadowing another local, which is how
# transopt()'s mod == 1 branch silently never applied its 30/5 limits.  The
# global-shadowing variant is not enabled: peptide.h keeps single letter
# globals (ca, h, n, c, o) that locals collide with by construction.
# The ranking weight the engine reports to the driver.  clusterADCP.py
# ranks the finished pool with a hardcoded 0.25*totalE + 0.75*extE and
# cannot be told otherwise; probe.c prints 4*S - 3*extE in the totalE
# field so that expression evaluates to S = w*totalE + (1-w)*extE.
#
# w = 0.25 reproduces the shipped behaviour bit for bit and is the default.
# w = 0.15 looked promising on a single run per target (mean top-1 DockQ
# 0.596 -> 0.683) but that compared different seed sets.  Repeating nine
# targets three times each on the SAME seed bases put the two weights within
# 0.022 of each other everywhere, against seed-to-seed spreads of 0.03-0.68,
# so the apparent gain was sampling.  Kept as a knob, not as a new default.
RANKW    ?= 0.25
EXTRA_CFLAGS ?=
CFLAGS   ?= -std=c99 $(OPT) $(ARCH) -Wshadow=local -DENGINE_RANK_WEIGHT=$(RANKW)

# Fingerprint of everything that goes into the binary, printed by the engine at
# startup, so a run can say what it ran.  It is a diagnostic, not a dependency:
# the binary keeps reporting the sources it was actually built from even if the
# tree moves on.  Same idea as the md5 lines the SYCL build scripts print, moved
# from build time to run time.
BUILD_FP = $(shell md5sum $(SERIAL_SRC) *.h 2>/dev/null | LC_ALL=C sort -k2 | md5sum | cut -d' ' -f1)
CXXFLAGS ?= -std=c++17 $(OPT) $(ARCH) -Wno-c++11-narrowing -ffp-model=precise -ffp-contract=off -nostdinc++
SYCLFLAGS = -std=c++17 $(OPT) -w -ffp-model=precise -ffp-contract=off -fsycl

LDLIBS    = -lm

SERIAL_SRC = nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c \
             probe.c rotation.c vec3.c params.c error.c checkpoint_io.c \
             vdw.c canonicalAA.c random16.c
MPI_SRC    = $(SERIAL_SRC)

# (SERIAL_SRC has to exist before BUILD_FP is expanded, hence the order.)
CFLAGS  += -DADCP_BUILD_FP='"$(BUILD_FP)"' $(EXTRA_CFLAGS)

all : adcp_Linux-x86_64

# serial peptide program (MC, nested sampling)
adcp_Linux-x86_64 : $(SERIAL_SRC)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

# CPU convenience and release builds.
# Default `make` keeps all Track B flags OFF so `make check` stays bit-identical
# to scripts/golden.sha256.  `release` enables the reconstructed official 2019
# physics (out-of-box fix, E>10 wall, sidechain center, 20-rotamer cap);
# `release-fast` adds bidirectional single-jitter transopt trials.
ORIG2019_FLAGS = -DADCP_FIX_OUTOFBOX -DADCP_LOWER_E10 -DADCP_SC_CENTER -DADCP_ROTAMER_CAP=20
FAST_FLAGS     = $(ORIG2019_FLAGS) -DADCP_TRANSOPT_FAST=1

CPU_ICX_CFLAGS = -std=c99 -O3 -march=native -ffp-contract=off \
		-DENGINE_RANK_WEIGHT=$(RANKW) -DADCP_BUILD_FP='"$(BUILD_FP)"' $(EXTRA_CFLAGS)
CPU_PGO_CFLAGS = -std=c99 $(OPT) -march=native -ffp-contract=off \
		-DENGINE_RANK_WEIGHT=$(RANKW) -DADCP_BUILD_FP='"$(BUILD_FP)"' $(EXTRA_CFLAGS)
RELEASE_CC     = $(if $(shell command -v icx 2>/dev/null),icx,$(CC))

cpu-icx : $(SERIAL_SRC)
	icx $(CPU_ICX_CFLAGS) $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64

cpu-pgo :
	$(RM) -r adcp_Linux-x86_64 /tmp/adcp_pgo_prof
	mkdir -p /tmp/adcp_pgo_prof
	$(CC) $(CPU_PGO_CFLAGS) -fprofile-generate=/tmp/adcp_pgo_prof $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64
	cd $(TESTDIR) && "$(CURDIR)/adcp_Linux-x86_64" -t 2 -s 424242 "$$(cat seq.txt)" \
		-r 1x50000 -p 'Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0' -o /dev/null
	$(CC) $(CPU_PGO_CFLAGS) -flto=auto -fprofile-use=/tmp/adcp_pgo_prof -fprofile-correction $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64
	$(RM) -r /tmp/adcp_pgo_prof

release : $(SERIAL_SRC)
	$(RELEASE_CC) $(CPU_PGO_CFLAGS) $(ORIG2019_FLAGS) $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64

release-fast : $(SERIAL_SRC)
	$(RELEASE_CC) $(CPU_PGO_CFLAGS) $(FAST_FLAGS) $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64

release-gcc : $(SERIAL_SRC)
	$(CC) $(CPU_PGO_CFLAGS) $(ORIG2019_FLAGS) $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64

release-fast-gcc : $(SERIAL_SRC)
	$(CC) $(CPU_PGO_CFLAGS) $(FAST_FLAGS) $(SERIAL_SRC) $(LDLIBS) -o adcp_Linux-x86_64

.PHONY : cpu-icx cpu-pgo release release-fast release-gcc release-fast-gcc

# C++17 build -- identical numerics, groundwork for the SYCL port
peptcpp : $(SERIAL_SRC)
	$(CXX) $(CXXFLAGS) $^ $(LDLIBS) -o adcp_cpp

# parallel tempering; needs an MPI compiler and mpi.h
peptmpi : $(MPI_SRC)
	$(MPICC) $(CFLAGS) -DPARALLEL $^ $(LDLIBS) -o adcp_mpi

# SYCL offload.  Only sycl_score.cpp needs libstdc++ headers; the engine is
# kept on -nostdinc++ so sqrt(float) keeps resolving to sqrt(double).
SYCL_OBJ  = $(SERIAL_SRC:.c=.sycl.o)

peptsycl : $(SYCL_OBJ) sycl_score.o
	$(CXX) $(SYCLFLAGS) $^ $(LDLIBS) -o adcp_sycl

%.sycl.o : %.c
	$(CXX) $(CXXFLAGS) -DUSE_SYCL -c $< -o $@

sycl_score.o : sycl_score.cpp sycl_score.h
	$(CXX) $(SYCLFLAGS) -DUSE_SYCL -c $< -o $@

# --- regression check -------------------------------------------------
#
# The case directory holds the agfr affinity maps and transpoints, tens of
# megabytes that do not belong in the repository.  Point ADCP_TESTDIR at a
# prepared directory, or drop one in the default location.
TESTDIR ?= $(HOME)/adcp-test/3NJG
GOLDEN   = scripts/golden.sha256

check : adcp_Linux-x86_64
	@h=$$(ADCP_TESTDIR=$(TESTDIR) sh scripts/check.sh ./adcp_Linux-x86_64) || exit $$?; \
	 g=$$(cut -d" " -f1 $(GOLDEN) 2>/dev/null); \
	 if [ "$$h" = "$$g" ]; then echo "check: ok       $$h"; \
	 else echo "check: MISMATCH"; echo "  expected $$g"; echo "  got      $$h"; \
	      echo "  If the change is intended, run 'make rebaseline'."; exit 1; fi

rebaseline : adcp_Linux-x86_64
	@h=$$(ADCP_TESTDIR=$(TESTDIR) sh scripts/check.sh ./adcp_Linux-x86_64) || exit $$?; \
	 printf '%s  %s\n' "$$h" "3NJG, seed 424242, 50000 steps, gcc -O3 -mavx2" > $(GOLDEN); \
	 echo "rebaseline: $(GOLDEN) -> $$h"

# AddressSanitizer + UndefinedBehaviorSanitizer.  Slow, and it changes the
# floating point results, so it cannot be used with 'check' -- it is for
# finding overflows and dangling reads.  The swapChains off-by-one and the
# twelve %256[^,] overflows in params.c were both found this way.
patsan : $(SERIAL_SRC)
	$(CC) -std=c99 -O1 -g $(ARCH) -fsanitize=address,undefined \
	    -fno-omit-frame-pointer $^ $(LDLIBS) -o adcp_asan

asan : patsan
	@ADCP_TESTDIR=$(TESTDIR) STEPS=5000 LSAN_OPTIONS=suppressions=scripts/lsan.supp \
	    sh scripts/check.sh ./adcp_asan >/dev/null \
	    && echo "asan: clean over 5000 steps (see scripts/lsan.supp)"

clean :
	$(RM) adcp_Linux-x86_64 adcp_cpp adcp_mpi adcp_sycl adcp_asan *.o
