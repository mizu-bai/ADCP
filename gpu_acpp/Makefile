# ADCP AdaptiveCpp (SYCL) Phase 0 Parity & Micro-Benchmark Makefile
#
#   make -C gpu_acpp check      Build ref + omp + generic and run full parity suite
#   make -C gpu_acpp asan       Build & run omp.library-only under ASan + UBSan
#   make -C gpu_acpp clean      Remove build artifacts

ACPP      ?= /home/jh-li/miniforge3/envs/acpp-env/bin/acpp
CLANG     ?= /home/jh-li/miniforge3/envs/acpp-env/bin/clang++-19
CC        ?= gcc
TESTDIR   ?= /home/jh-li/adcp-test/3NJG
OMP_THREADS ?= 14
BENCH_ITERS ?= 50

BUILD     := build
REF_SRCS  := phase0_ref.c ../energy.c ../canonicalAA.c ../vec3.c ../error.c \
             ../peptide.c ../params.c ../aadict.c ../vdw.c ../rotation.c \
             ../flex.c ../probe.c ../metropolis.c ../nested.c ../random16.c \
             ../checkpoint_io.c
REF_FLAGS := -std=c99 -O3 -mavx2 -ffp-contract=off \
             -DADCP_FIX_OUTOFBOX -DADCP_LOWER_E10 -DADCP_SC_CENTER

.PHONY: all ref omp generic asan check clean

all: ref omp generic

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/phase0_ref_cap20: phase0_ref.c acpp_types.h | $(BUILD)
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 $(REF_SRCS) -lm -lrt -o $@

$(BUILD)/phase0_ref_nocap: phase0_ref.c acpp_types.h | $(BUILD)
	$(CC) $(REF_FLAGS) $(REF_SRCS) -lm -lrt -o $@

$(BUILD)/cases_cap20.bin: $(BUILD)/phase0_ref_cap20
	./$(BUILD)/phase0_ref_cap20 $(TESTDIR) $(CURDIR)/$@

$(BUILD)/cases_nocap.bin: $(BUILD)/phase0_ref_nocap
	./$(BUILD)/phase0_ref_nocap $(TESTDIR) $(CURDIR)/$@

ref: $(BUILD)/cases_cap20.bin $(BUILD)/cases_nocap.bin

$(BUILD)/phase0_omp: phase0_acpp.cpp acpp_score_kernel.hpp acpp_types.h | $(BUILD)
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off phase0_acpp.cpp -o $@

omp: $(BUILD)/phase0_omp

$(BUILD)/phase0_generic: phase0_acpp.cpp acpp_score_kernel.hpp acpp_types.h | $(BUILD)
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off phase0_acpp.cpp -o $@

generic: $(BUILD)/phase0_generic

$(BUILD)/phase0_asan: phase0_acpp.cpp acpp_score_kernel.hpp acpp_types.h | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
		-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		phase0_acpp.cpp -o $@

check: ref omp generic
	@echo "=== [omp.accelerated] cap20 ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_omp $(TESTDIR) $(BUILD)/cases_cap20.bin $(BENCH_ITERS)
	@echo "=== [omp.accelerated] nocap ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_omp $(TESTDIR) $(BUILD)/cases_nocap.bin 0
	@echo "=== [generic SSCP] cap20 ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_generic $(TESTDIR) $(BUILD)/cases_cap20.bin $(BENCH_ITERS)
	@echo "=== [generic SSCP] nocap ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_generic $(TESTDIR) $(BUILD)/cases_nocap.bin 0

asan: ref $(BUILD)/phase0_asan
	@echo "=== [ASan+UBSan] cap20 ==="
	ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_asan $(TESTDIR) $(BUILD)/cases_cap20.bin 0
	@echo "=== [ASan+UBSan] nocap ==="
	ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/phase0_asan $(TESTDIR) $(BUILD)/cases_nocap.bin 0

clean:
	rm -rf $(BUILD)
