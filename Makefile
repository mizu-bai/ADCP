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
CFLAGS   ?= -std=c99 -O2
CXXFLAGS ?= -std=c++17 -O2 -Wno-c++11-narrowing -ffp-model=precise -ffp-contract=off -nostdinc++
SYCLFLAGS = -std=c++17 -O2 -w -ffp-model=precise -ffp-contract=off -fsycl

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
