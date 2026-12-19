# ADCP AdaptiveCpp (SYCL) Phase 0 + M1 Parity & Micro-Benchmark Makefile
#
#   make -C gpu_acpp check      Build ref + omp + generic and run full Phase 0 parity suite
#   make -C gpu_acpp asan       Build & run omp.library-only under ASan + UBSan
#   make -C gpu_acpp ref-m1     Build & run the M1 CPU reference dumper
#   make -C gpu_acpp check-m1   M1 parity on omp.accelerated and generic (SSCP)
#   make -C gpu_acpp asan-m1    M1 under ASan + UBSan
#   make -C gpu_acpp ref-m2     Build & run the M2 CPU reference dumper
#   make -C gpu_acpp check-m2   M2 external energy parity on omp.accelerated and generic (SSCP)
#   make -C gpu_acpp asan-m2    M2 under ASan + UBSan
#   make -C gpu_acpp ref-m3     Build & run the M3 CPU reference dumper
#   make -C gpu_acpp check-m3   M3 geometry-move parity on omp.accelerated and generic (SSCP)
#   make -C gpu_acpp asan-m3    M3 under ASan + UBSan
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

.PHONY: all ref omp generic asan check clean \
        ref-m1 m1-omp m1-generic m1-asan check-m1 asan-m1 \
        ref-m2 m2-omp m2-generic m2-asan check-m2 asan-m2 \
        ref-m3 m3-omp m3-generic m3-asan check-m3 asan-m3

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

# ---------------------------------------------------------------------
# M1: flat POD peptide state + 32-lane internal energy parity
# ---------------------------------------------------------------------

M1_REF_SRCS := m1_ref.c ../energy.c ../canonicalAA.c ../vec3.c ../error.c \
               ../peptide.c ../params.c ../aadict.c ../vdw.c ../rotation.c \
               ../flex.c ../probe.c ../metropolis.c ../nested.c ../random16.c \
               ../checkpoint_io.c
M1_HEADERS  := acpp_peptide_types.h acpp_energy_internal.hpp

$(BUILD)/m1_ref: m1_ref.c acpp_peptide_types.h | $(BUILD)
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 $(M1_REF_SRCS) -lm -lrt -o $@

$(BUILD)/m1_cases.bin: $(BUILD)/m1_ref
	./$(BUILD)/m1_ref $(TESTDIR) $(CURDIR)/$@ 2>$(BUILD)/m1_ref.log

ref-m1: $(BUILD)/m1_cases.bin

$(BUILD)/m1_omp: m1_acpp.cpp $(M1_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off m1_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m1-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m1-omp: $(BUILD)/m1_omp

$(BUILD)/m1_generic: m1_acpp.cpp $(M1_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m1_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m1-generic compile time: $$(( (t1 - t0) / 1000000 )) ms"

m1-generic: $(BUILD)/m1_generic

$(BUILD)/m1_asan: m1_acpp.cpp $(M1_HEADERS) | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
		-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		m1_acpp.cpp -o $@

check-m1: ref-m1 m1-omp m1-generic
	@echo "=== [M1 omp.accelerated] ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m1_omp $(BUILD)/m1_cases.bin $(BENCH_ITERS)
	@echo "=== [M1 generic SSCP] ==="
	ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m1_generic $(BUILD)/m1_cases.bin $(BENCH_ITERS)

asan-m1: ref-m1 $(BUILD)/m1_asan
	@echo "=== [M1 ASan+UBSan] ==="
	ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m1_asan $(BUILD)/m1_cases.bin 0

# ---------------------------------------------------------------------
# M2: ADenergyNoClash external grid energy parity
# ---------------------------------------------------------------------

M2_REF_SRCS := m2_ref.c ../energy.c ../canonicalAA.c ../vec3.c ../error.c \
               ../peptide.c ../params.c ../aadict.c ../vdw.c ../rotation.c \
               ../flex.c ../probe.c ../metropolis.c ../nested.c ../random16.c \
               ../checkpoint_io.c
M2_HEADERS  := acpp_energy_external.hpp acpp_energy_external_types.h \
               acpp_peptide_types.h acpp_types.h acpp_score_kernel.hpp

$(BUILD)/m2_ref: m2_ref.c $(M2_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 $(M2_REF_SRCS) -Wl,--wrap=rand \
		-lm -lrt -o $@; \
	t1=$$(date +%s%N); echo "m2-ref compile time: $$(( (t1 - t0) / 1000000 )) ms"

$(BUILD)/m2_cases.bin: $(BUILD)/m2_ref
	timeout 300 ./$(BUILD)/m2_ref $(TESTDIR) $(CURDIR)/$@ 2>$(BUILD)/m2_ref.log

ref-m2: $(BUILD)/m2_cases.bin

$(BUILD)/m2_omp: m2_acpp.cpp $(M2_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off \
		m2_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m2-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m2-omp: $(BUILD)/m2_omp

$(BUILD)/m2_generic: m2_acpp.cpp $(M2_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m2_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m2-generic compile time: $$(( (t1 - t0) / 1000000 )) ms"

m2-generic: $(BUILD)/m2_generic

$(BUILD)/m2_asan: m2_acpp.cpp $(M2_HEADERS) | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
		-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		m2_acpp.cpp -o $@

check-m2: ref-m2 m2-omp m2-generic
	@echo "=== [M2 omp.accelerated] ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
		./$(BUILD)/m2_omp $(BUILD)/m2_cases.bin $(BENCH_ITERS)
	@echo "=== [M2 generic SSCP] ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
		./$(BUILD)/m2_generic $(BUILD)/m2_cases.bin $(BENCH_ITERS)

asan-m2: ref-m2 $(BUILD)/m2_asan
	@echo "=== [M2 ASan+UBSan] ==="
	timeout 300 env ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp \
		OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m2_asan $(BUILD)/m2_cases.bin 0

clean:
	rm -rf $(BUILD)

# ---------------------------------------------------------------------
# M3: on-device MC geometry moves + Philox-4x32 RNG parity
#
# Link seam: energy.c is compiled with -fno-inline and its allowed /
# ADenergyNoClash definitions are weakened, so m3_ref.c's strong capture
# stubs intercept the move machinery without touching any engine source.
# ---------------------------------------------------------------------

M3_REF_SRCS := m3_ref.c ../canonicalAA.c ../vec3.c ../error.c \
               ../peptide.c ../params.c ../aadict.c ../vdw.c ../rotation.c \
               ../flex.c ../probe.c ../metropolis.c ../nested.c ../random16.c \
               ../checkpoint_io.c
M3_HEADERS  := acpp_mc_moves_types.h acpp_mc_moves.hpp acpp_rng.hpp \
               acpp_peptide_types.h

$(BUILD)/energy_m3.o: ../energy.c ../energy_device.h | $(BUILD)
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 -fno-inline -c ../energy.c -o $@
	objcopy --weaken-symbol=allowed --weaken-symbol=ADenergyNoClash $@

$(BUILD)/m3_ref: m3_ref.c $(M3_HEADERS) $(BUILD)/energy_m3.o | $(BUILD)
	@t0=$$(date +%s%N); \
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 $(M3_REF_SRCS) $(BUILD)/energy_m3.o \
		-Wl,--wrap=rand -Wl,--wrap=rand16 -lm -lrt -o $@; \
	t1=$$(date +%s%N); echo "m3-ref compile time: $$(( (t1 - t0) / 1000000 )) ms"

$(BUILD)/m3_cases.bin: $(BUILD)/m3_ref
	timeout 300 ./$(BUILD)/m3_ref $(TESTDIR) $(CURDIR)/$@ 2>$(BUILD)/m3_ref.log

ref-m3: $(BUILD)/m3_cases.bin

$(BUILD)/m3_omp: m3_acpp.cpp $(M3_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off m3_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m3-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m3-omp: $(BUILD)/m3_omp

$(BUILD)/m3_generic: m3_acpp.cpp $(M3_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m3_acpp.cpp -o $@; \
	t1=$$(date +%s%N); echo "m3-generic compile time: $$(( (t1 - t0) / 1000000 )) ms"

m3-generic: $(BUILD)/m3_generic

$(BUILD)/m3_asan: m3_acpp.cpp $(M3_HEADERS) | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
		-O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
		m3_acpp.cpp -o $@

check-m3: ref-m3 m3-omp m3-generic
	@echo "=== [M3 omp.accelerated] ==="
	timeout 60 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
		./$(BUILD)/m3_omp $(BUILD)/m3_cases.bin $(BENCH_ITERS)
	@echo "=== [M3 generic SSCP] ==="
	timeout 60 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
		./$(BUILD)/m3_generic $(BUILD)/m3_cases.bin $(BENCH_ITERS)

asan-m3: ref-m3 $(BUILD)/m3_asan
	@echo "=== [M3 ASan+UBSan] ==="
	timeout 60 env ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp \
		OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m3_asan $(BUILD)/m3_cases.bin 0
