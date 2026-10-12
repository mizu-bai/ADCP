ALL = adcp_Linux-x86_64

# The MPI / parallel-tempering build is OPT-IN:  make peptmpi
# It used to be appended to ALL automatically whenever mpicc was on the PATH,
# but there was no rule for it, so `make` failed outright on any machine that
# had MPI installed.  random16.c is only needed by that build.
MPI_TARGET = peptmpi
MPICC ?= mpicc
MPILDFLAGS ?= -lm

OS = $(shell uname -s)
CFLAGS = -std=c99 -O2
CPP=g++
CPPFLAGS = -Wall -O2
OPENMPFLAGS = -fopenmp
LDFLAGS = -lm
LDFLAGS_DEBUG = -lm

ifeq ($(OS), Linux)
	CFLAGS = -std=c99 -Wall -O2
	CFLAGS_DEBUG = -std=c99 -Wall -O0 -g -DDEBUG
endif

ifeq ($(OS), Darwin)
	CFLAGS = -std=c99 -Wall -O2
	CFLAGS_DEBUG = -std=c99 -Wall -O0 -g -arch i386 -DDEBUG
endif

ifeq ($(OS), SunOS)
	CFLAGS = -xO2
	MPICC = mpcc
	MPILDFLAGS = -lmpi -lm
endif

SERIAL_SRC = nested.c aadict.c energy.c main.c metropolis.c flex.c peptide.c \
             probe.c rotation.c vector.c params.c error.c checkpoint_io.c \
             vdw.c canonicalAA.c
MPI_SRC = $(SERIAL_SRC) random16.c

all : $(ALL)

#serial peptide program (MC, nested sampling)
adcp_Linux-x86_64 : $(SERIAL_SRC)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@ -g

#parallel tempering; needs an MPI compiler and mpi.h
$(MPI_TARGET) : $(MPI_SRC)
	$(MPICC) $(CFLAGS) -DPARALLEL $^ $(MPILDFLAGS) -o $@ -g

clean :
	$(RM) $(ALL) $(MPI_TARGET) $(TOOLS)
