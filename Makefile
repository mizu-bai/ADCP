# ADCP -- AutoDock CrankPep
#
#   make            C99 build (reference implementation, default)
#   make peptcpp    C++17 build (SYCL port groundwork)
#   make peptmpi    MPI parallel-tempering build (needs an MPI compiler)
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
# -O3 is load bearing, not cosmetic: the structure-of-arrays clash scan in
# energy.c only vectorises at -O3.  Compiled at -O2 it is measurably *slower*
# than the scalar loop it replaced (62.4G cycles vs 48.2G over 100k steps).
OPT      = -O3
# Instruction set the hot loops are compiled for.  The scan is written in
# plain C, so this only decides the vector width -- AVX2 gives four doubles
# per iteration.  Override with -march=native or -msse2 as needed; results
# are identical either way.
ARCH     = -mavx2

CFLAGS   ?= -std=c99 $(OPT) $(ARCH)
CXXFLAGS ?= -std=c++17 $(OPT) $(ARCH) -Wno-c++11-narrowing -ffp-model=precise -ffp-contract=off -nostdinc++
SYCLFLAGS = -std=c++17 $(OPT) -w -ffp-model=precise -ffp-contract=off -fsycl

LDLIBS    = -lm

SERIAL_SRC = nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c \
             probe.c rotation.c vector.c params.c error.c checkpoint_io.c \
             vdw.c canonicalAA.c
MPI_SRC    = $(SERIAL_SRC) random16.c

all : adcp_Linux-x86_64

# serial peptide program (MC, nested sampling)
adcp_Linux-x86_64 : $(SERIAL_SRC)
	$(CC) $(CFLAGS) $^ $(LDLIBS) -o $@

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

clean :
	$(RM) adcp_Linux-x86_64 adcp_cpp adcp_mpi adcp_sycl *.o
