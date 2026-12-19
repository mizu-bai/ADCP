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
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off m1_acpp.cpp -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m1-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m1-omp: $(BUILD)/m1_omp

$(BUILD)/m1_generic: m1_acpp.cpp $(M1_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m1_acpp.cpp -o $@ || exit 1; \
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
		-lm -lrt -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m2-ref compile time: $$(( (t1 - t0) / 1000000 )) ms"

$(BUILD)/m2_cases.bin: $(BUILD)/m2_ref
	timeout 300 ./$(BUILD)/m2_ref $(TESTDIR) $(CURDIR)/$@ 2>$(BUILD)/m2_ref.log

ref-m2: $(BUILD)/m2_cases.bin

$(BUILD)/m2_omp: m2_acpp.cpp $(M2_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off \
		m2_acpp.cpp -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m2-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m2-omp: $(BUILD)/m2_omp

$(BUILD)/m2_generic: m2_acpp.cpp $(M2_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m2_acpp.cpp -o $@ || exit 1; \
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
		-Wl,--wrap=rand -Wl,--wrap=rand16 -lm -lrt -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m3-ref compile time: $$(( (t1 - t0) / 1000000 )) ms"

$(BUILD)/m3_cases.bin: $(BUILD)/m3_ref
	timeout 300 ./$(BUILD)/m3_ref $(TESTDIR) $(CURDIR)/$@ 2>$(BUILD)/m3_ref.log

ref-m3: $(BUILD)/m3_cases.bin

$(BUILD)/m3_omp: m3_acpp.cpp $(M3_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off m3_acpp.cpp -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m3-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m3-omp: $(BUILD)/m3_omp

$(BUILD)/m3_generic: m3_acpp.cpp $(M3_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m3_acpp.cpp -o $@ || exit 1; \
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
# ---------------------------------------------------------------------
# M4a-1: resident multi-replica SYCL MC engine + C99 host bridge
#
# The C99 bridge links the real ADCP engine objects (release flags +
# ADCP_ROTAMER_CAP=20) into a static library; the SYCL CLI links that lib.
# ---------------------------------------------------------------------

M4_C_SRCS := acpp_host_bridge.c ../energy.c ../canonicalAA.c ../vec3.c ../error.c \
             ../peptide.c ../params.c ../aadict.c ../vdw.c ../rotation.c \
             ../flex.c ../probe.c ../metropolis.c ../nested.c ../random16.c \
             ../checkpoint_io.c
M4_HEADERS := acpp_mc_engine_types.h acpp_mc_engine.hpp acpp_host_bridge.h \
              acpp_fp32_types.hpp \
              acpp_energy_internal.hpp acpp_energy_external.hpp acpp_mc_moves.hpp \
              acpp_rng.hpp acpp_peptide_types.h acpp_mc_moves_types.h acpp_types.h \
              acpp_score_kernel.hpp acpp_energy_external_types.h

.PHONY: m4-omp m4-generic m4-asan check-m4-e2e asan-m4-e2e

$(BUILD)/m4_engine.a: $(M4_C_SRCS) $(M4_HEADERS) | $(BUILD)
	@for src in $(M4_C_SRCS); do \
	  obj=$(BUILD)/m4_$$(basename $$src .c).o; \
	  $(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 -c $$src -o $$obj || exit 1; \
	done
	ar rcs $@ $(BUILD)/m4_*.o

$(BUILD)/m4_engine_asan.a: $(M4_C_SRCS) $(M4_HEADERS) | $(BUILD)
	@for src in $(M4_C_SRCS); do \
	  obj=$(BUILD)/m4as_$$(basename $$src .c).o; \
	  $(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 -O2 -g -fsanitize=address,undefined \
	    -fno-omit-frame-pointer -c $$src -o $$obj || exit 1; \
	done
	ar rcs $@ $(BUILD)/m4as_*.o

$(BUILD)/m4_omp: adcp_acpp_mc.cpp $(M4_HEADERS) $(BUILD)/m4_engine.a | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off \
	  adcp_acpp_mc.cpp $(BUILD)/m4_engine.a -lm -lrt -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m4-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m4-omp: $(BUILD)/m4_omp

$(BUILD)/m4_generic: adcp_acpp_mc.cpp $(M4_HEADERS) $(BUILD)/m4_engine.a | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off \
	  adcp_acpp_mc.cpp $(BUILD)/m4_engine.a -lm -lrt -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m4-generic compile time: $$(( (t1 - t0) / 1000000 )) ms"

m4-generic: $(BUILD)/m4_generic

$(BUILD)/m4_asan: adcp_acpp_mc.cpp $(M4_HEADERS) $(BUILD)/m4_engine_asan.a | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
	  -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	  adcp_acpp_mc.cpp $(BUILD)/m4_engine_asan.a -lm -lrt -o $@

m4-asan: $(BUILD)/m4_asan

check-m4-e2e: m4-omp m4-generic
	@mkdir -p /tmp/m4_e2e_pdb
	@echo "=== [M4 omp.accelerated] fp32 fast R16 x 10000 ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_omp --dir $(TESTDIR) --seq pqiinrp --replicas 16 --steps 10000 \
	  --mode fast --precision fp32 --out /tmp/m4_e2e_pdb/omp_fp32
	@echo "=== [M4 generic SSCP] fp32 fast R16 x 10000 ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_generic --dir $(TESTDIR) --seq pqiinrp --replicas 16 --steps 10000 \
	  --mode fast --precision fp32 --out /tmp/m4_e2e_pdb/generic_fp32
	@echo "=== [M4 omp.accelerated] fp64 orig2019 smoke R4 x 2000 ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_omp --dir $(TESTDIR) --seq pqiinrp --replicas 4 --steps 2000 \
	  --mode orig2019 --precision fp64 --out /tmp/m4_e2e_pdb/omp_fp64
	@echo "=== [M4 generic SSCP] fp64 orig2019 smoke R4 x 2000 ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_generic --dir $(TESTDIR) --seq pqiinrp --replicas 4 --steps 2000 \
	  --mode orig2019 --precision fp64 --out /tmp/m4_e2e_pdb/generic_fp64
	@echo "=== [M4 PDB validation] ==="
	@for f in /tmp/m4_e2e_pdb/*.pdb; do \
	  m=$$(grep -c '^MODEL' $$f); a=$$(grep -c '^ATOM' $$f); \
	  echo "  $$f MODEL=$$m ATOM=$$a"; \
	  if [ "$$m" -lt 1 ] || [ "$$a" -lt 1 ]; then echo "  FAIL: empty PDB"; exit 1; fi; \
	done

asan-m4-e2e: $(BUILD)/m4_asan
	@echo "=== [M4 ASan+UBSan] fp32 fast R4 x 500 ==="
	timeout 120 env ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp \
	  OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m4_asan --dir $(TESTDIR) --seq pqiinrp \
	  --replicas 4 --steps 500 --mode fast --precision fp32

# ---------------------------------------------------------------------
# M4a-2: exact 50-step consecutive MC trajectory parity
#
# The CPU reference links the live engine (energy.c built -fno-inline so
# move/crankshaft/transmove/transopt/transmutate stay wrappable) and records
# the exact rand() tape plus per-step checkpoints via --wrap seams.  The SYCL
# replay drives acpp_mc_step_device<double,double,false,1,AcMoveTapeRng> over
# that tape and compares every step.  No engine source is modified.
# ---------------------------------------------------------------------

M4_SEED ?= 9
M4P_ENGINE_SRCS := ../canonicalAA.c ../vec3.c ../error.c ../peptide.c ../params.c \
                   ../aadict.c ../vdw.c ../rotation.c ../flex.c ../probe.c \
                   ../metropolis.c ../nested.c ../random16.c ../checkpoint_io.c
M4P_HEADERS := m4_parity_types.h acpp_mc_engine.hpp acpp_mc_engine_types.h \
               acpp_fp32_types.hpp \
               acpp_energy_internal.hpp acpp_energy_external.hpp acpp_mc_moves.hpp \
               acpp_rng.hpp acpp_peptide_types.h acpp_mc_moves_types.h acpp_types.h \
               acpp_score_kernel.hpp acpp_energy_external_types.h
M4P_WRAPS := -Wl,--wrap=rand
# move/crankshaft/transmove/transopt/transmutate are defined in the same
# energy.o as their callers, so --wrap cannot intercept the intra-object calls.
# Instead: weaken each symbol (the strong wrappers in m4_parity_ref.c then
# override them for every caller) and add a __real_<sym> alias at the original
# function's .text offset so the wrapper can still call the authentic body.
M4P_WEAKEN = @for sym in move crankshaft transmove transopt transmutate; do \
	  off=$$(nm $(1) | awk -v s=$$sym '$$3==s{print $$1}'); \
	  objcopy --weaken-symbol=$$sym --add-symbol __real_$$sym=.text:0x$$off,function $(1) || exit 1; \
	  objcopy --globalize-symbol=__real_$$sym $(1) || exit 1; \
	done

.PHONY: ref-m4 m4-parity-omp m4-parity-generic m4-parity-asan check-m4 asan-m4

$(BUILD)/m4_parity_ref_orig: m4_parity_ref.c m4_parity_types.h acpp_host_bridge.c $(M4P_HEADERS) | $(BUILD)
	@for src in ../energy.c $(M4P_ENGINE_SRCS); do \
	  obj=$(BUILD)/m4p_orig_$$(basename $$src .c).o; \
	  extra=""; if [ "$$src" = "../energy.c" ]; then extra="-fno-inline"; fi; \
	  $(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 $$extra -c $$src -o $$obj || exit 1; \
	done
	$(call M4P_WEAKEN,$(BUILD)/m4p_orig_energy.o)
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 m4_parity_ref.c $(BUILD)/m4p_orig_*.o \
	  $(M4P_WRAPS) -lm -lrt -o $@

$(BUILD)/m4_parity_ref_fast: m4_parity_ref.c m4_parity_types.h acpp_host_bridge.c $(M4P_HEADERS) | $(BUILD)
	@for src in ../energy.c $(M4P_ENGINE_SRCS); do \
	  obj=$(BUILD)/m4p_fast_$$(basename $$src .c).o; \
	  extra=""; if [ "$$src" = "../energy.c" ]; then extra="-fno-inline"; fi; \
	  $(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 -DADCP_TRANSOPT_FAST=1 $$extra -c $$src -o $$obj || exit 1; \
	done
	$(call M4P_WEAKEN,$(BUILD)/m4p_fast_energy.o)
	$(CC) $(REF_FLAGS) -DADCP_ROTAMER_CAP=20 -DADCP_TRANSOPT_FAST=1 m4_parity_ref.c $(BUILD)/m4p_fast_*.o \
	  $(M4P_WRAPS) -lm -lrt -o $@

$(BUILD)/m4_parity_orig.bin: $(BUILD)/m4_parity_ref_orig
	timeout 120 ./$(BUILD)/m4_parity_ref_orig $(TESTDIR) $(CURDIR)/$@ $(M4_SEED)

$(BUILD)/m4_parity_fast.bin: $(BUILD)/m4_parity_ref_fast
	timeout 120 ./$(BUILD)/m4_parity_ref_fast $(TESTDIR) $(CURDIR)/$@ $(M4_SEED)

ref-m4: $(BUILD)/m4_parity_orig.bin $(BUILD)/m4_parity_fast.bin

$(BUILD)/m4_parity_omp: m4_parity_acpp.cpp $(M4P_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=omp.accelerated -O3 -mavx2 -ffp-contract=off m4_parity_acpp.cpp -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m4-parity-omp compile time: $$(( (t1 - t0) / 1000000 )) ms"

m4-parity-omp: $(BUILD)/m4_parity_omp

$(BUILD)/m4_parity_generic: m4_parity_acpp.cpp $(M4P_HEADERS) | $(BUILD)
	@t0=$$(date +%s%N); \
	$(ACPP) --acpp-targets=generic -O3 -ffp-contract=off m4_parity_acpp.cpp -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "m4-parity-generic compile time: $$(( (t1 - t0) / 1000000 )) ms"

m4-parity-generic: $(BUILD)/m4_parity_generic

$(BUILD)/m4_parity_asan: m4_parity_acpp.cpp $(M4P_HEADERS) | $(BUILD)
	$(ACPP) --acpp-targets=omp.library-only --acpp-cpu-cxx=$(CLANG) \
	  -O2 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
	  m4_parity_acpp.cpp -o $@

m4-parity-asan: $(BUILD)/m4_parity_asan

check-m4: ref-m4 m4-parity-omp m4-parity-generic
	@echo "=== [M4a-2 omp.accelerated] orig2019 + fast ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_parity_omp $(BUILD)/m4_parity_orig.bin $(BUILD)/m4_parity_fast.bin
	@echo "=== [M4a-2 generic SSCP] orig2019 + fast ==="
	timeout 120 env ACPP_VISIBILITY_MASK=omp OMP_NUM_THREADS=$(OMP_THREADS) \
	  ./$(BUILD)/m4_parity_generic $(BUILD)/m4_parity_orig.bin $(BUILD)/m4_parity_fast.bin

asan-m4: ref-m4 $(BUILD)/m4_parity_asan
	@echo "=== [M4a-2 ASan+UBSan] orig2019 + fast ==="
	timeout 120 env ASAN_OPTIONS=detect_leaks=0 ACPP_VISIBILITY_MASK=omp \
	  OMP_NUM_THREADS=$(OMP_THREADS) ./$(BUILD)/m4_parity_asan $(BUILD)/m4_parity_orig.bin $(BUILD)/m4_parity_fast.bin
# ---------------------------------------------------------------------
# v3: native-FP32 1,000,000-step geometry drift gate (host-only, no SYCL)
# ---------------------------------------------------------------------
CXX ?= g++

.PHONY: check-fp32-drift

$(BUILD)/test_fp32_drift: test_fp32_drift.cpp acpp_fp32_types.hpp acpp_mc_moves.hpp \
                         acpp_rng.hpp $(M4_HEADERS) $(BUILD)/m4_engine.a | $(BUILD)
	@t0=$$(date +%s%N); \
	$(CXX) -std=c++17 -O2 -DACPP_HOST_ONLY -I. test_fp32_drift.cpp \
	  $(BUILD)/m4_engine.a -lm -lrt -o $@ || exit 1; \
	t1=$$(date +%s%N); echo "fp32-drift compile time: $$(( (t1 - t0) / 1000000 )) ms"

check-fp32-drift: $(BUILD)/test_fp32_drift
	@echo "=== [FP32 drift] 1,000,000 consecutive crankshaft rotations ==="
	timeout 120 ./$(BUILD)/test_fp32_drift $(TESTDIR)
