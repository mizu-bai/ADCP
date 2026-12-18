# ADCP (`cpu-perf`) — High-Performance Drop-In CPU Engine for AutoDock CrankPep

This branch delivers a memory-safe, SIMD-accelerated C99 drop-in replacement for the `adcp_Linux-x86_64` engine used by `ADFRsuite` (`runADCP.py`), preserving the original external CLI and driver contract unchanged.

## Quick Build & Drop-In Replacement

```sh
# Optional: activate Intel oneAPI if installed (provides ~10% extra speedup over GCC)
source /opt/intel/oneapi/setvars.sh --force

# 1. Production drop-in binary (reconstructed official 2019 physics, 2x-2.8x faster than orig2019)
make -B release

# 2. High-throughput screening/tuning binary (+TRANSOPT_FAST=1, ~4x faster makespan than orig2019)
make -B release-fast

# 3. 100% golden bit-identical reference builds (all opt-in physics knobs OFF)
make -B             # GCC -O3 -mavx2
make -B cpu-icx     # Intel icx
make cpu-pgo        # GCC PGO + LTO
make check          # Verify golden SHA-256 on 3NJG (50k steps)
make asan           # AddressSanitizer + UndefinedBehaviorSanitizer check (5k steps)
```

`make release` and `make release-fast` automatically use Intel `icx` when present in `PATH` and fall back cleanly to `gcc` (`make release-gcc` / `make release-fast-gcc` force GCC explicitly).

To deploy into an existing `ADFRsuite` installation without touching `runADCP.py`:

```sh
cp /path/to/ADFRsuite/bin/adcp_Linux-x86_64 /path/to/ADFRsuite/bin/adcp_Linux-x86_64.bak
cp adcp_Linux-x86_64 /path/to/ADFRsuite/bin/adcp_Linux-x86_64
```

## Key Improvements Over Upstream `ccsb-scripps/ADCP` (`1c1a330`)

1. **Memory-Safety & Stability Fixes (Always ON)**:
   - Fixed `swapChains[swapLength]` out-of-bounds crash (`SIGSEGV`), `params.c` `%256[^,]` and `main.c` `%256s` stack buffer overflows, `ramabias` out-of-bounds indexing, unbounded swap-pool loops, and cross-build `/dev/shm` grid-map key collisions. Clean under ASan + UBSan over 5,000 steps.
2. **Bit-Identical Host CPU Optimizations (Track A — Always ON)**:
   - Eliminated the 10+ KB `tc[nbRot][nbAtoms][3]` stack array in `scoreSideChainNoClash`, added immediate early-break on suffix lower-bound pruning, pre-grid clash pruning, per-residue bounding-sphere clash filtering + O(1) padded bbox reject, POSIX shared-memory interleaved `{e, d}` grid map with fused SSE2 `__m128d` evaluation, precomputed `invSpacing`, and cold-path splitting.
3. **Reconstructed Official 2019 Binary Physics (Opt-In Knobs, Enabled in `make release`)**:
   - `-DADCP_FIX_OUTOFBOX`: Removes the premature `return 0` out-of-box bug and `+1` boundary read bug; restores the quadratic restoring wall (`outD^2 / 100`, cap `10000`) and `1000.0` penalty when `bestScore > 90000`.
   - `-DADCP_LOWER_E10`: Restores `E > 10.0 ? log(E - 9.0) + 10.0 : E` grid steric compression.
   - `-DADCP_SC_CENTER`: Restores `a->g = bestSideChainCenter` for non-`I/S/P/T/V` residues with zero inner-loop overhead (achieves 100% bit-for-bit 1,000-step trajectory parity with the closed-source 2019 binary).
   - `-DADCP_ROTAMER_CAP=20`: Restores 20-rotamer random sub-sampling when `nbRot > 20`.
   - `-DADCP_TRANSOPT_FAST=1` (`make release-fast`): Keeps bidirectional sidechain packing (`numDir=2`) while trimming redundant backbone jitter (`numRand=1`) on `transopt` trial steps (`step >= 1`).

## Verified Performance Summary (Intel Xeon E5-2680 v4, 14 Physical Cores)

| Target / Build | Single-Core `3NJG 1x100k` | Speedup vs `stock` (`21.69 s`) | Speedup vs `orig2019` (`10.33 s`) | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `make` (Track A GCC) | **`9.78 s`** | `2.22x` | `1.06x` | 100% golden bit-identical |
| `make cpu-pgo` (Track A GCC PGO+LTO) | **`9.39 s`** | `2.31x` | `1.10x` | 100% golden bit-identical |
| `make cpu-icx` (Track A Intel `icx`) | **`8.99 s`** | `2.41x` | `1.15x` | 100% golden bit-identical |
| **`make release`** (`icx`) | **`5.23 s`** | **`4.15x`** | **`1.98x`** | 14-core 4-target makespan `2.76x` vs `orig2019`, Mean Best-5 DockQ `0.791` |
| **`make release-fast`** (`icx`) | **`2.79 s`** | **`7.77x`** | **`3.70x`** | 14-core 4-target makespan `4.10x` vs `orig2019`, `4/4` Top-1 Medium+ DockQ |

Full profiling methodology, memory-layout ablations, and the 40-run paired-seed DockQ benchmark are documented in [`docs/cpu-perf-ablation.md`](docs/cpu-perf-ablation.md). Original upstream notes remain in [`README`](README).

## License

GNU Lesser General Public License v2.0 (see [`COPYING.LESSER`](COPYING.LESSER)).
