# AdaptiveCpp v3 (Native FP32 + Gram-Schmidt) Benchmark and 1M-Step DockQ Audit

This report summarizes hardware verification, steady-state throughput, and production-length (1,000,000-step) DockQ accuracy for the resident AdaptiveCpp (SYCL 2020) GPU Monte Carlo peptide docking engine (`gpu_acpp/`) at `acpp-v2@e9bb87b`.

## 1. Hardware, Compiler, and Verification Gates

- **GPU node**: NVIDIA GeForce RTX 4090 (`sm_89`, 128 SMs, 24 GiB VRAM, driver `570.124.04`), compiled with AdaptiveCpp `--acpp-targets=generic` (`--gcc-toolchain=/usr`, `-no-pie`).
- **CPU reference node**: Intel Xeon E5-2680 v4 (Broadwell, 14 physical cores) on WSL2 (`icx` oneAPI / GCC).
- **DockQ evaluator**: Official `DockQ` v2.1.3 (`DockQ.DockQ.run_on_all_native_interfaces`), reporting both standard CAPRI DockQ (`Acceptable >= 0.23`, `Medium >= 0.49`, `High >= 0.80`) and `--capri_peptide`.
- **Correctness gates**:
  - Root C99 golden hash (`make check`): `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` (PASS, untouched C99 engine).
  - RTX 4090 `sm_89` M4a-2 50-step exact trajectory parity (`m4_parity_generic`): `orig2019` `max_totE_err = 5.684e-14`, `pool_rank_err = 0.000e+00`; `fast` `final_coord/frame/erg_max = 0.000e+00`, `0` cursor/accept/scrot mismatches (PASS).
  - 1,000,000-step FP32 geometry drift gate (`make -C gpu_acpp check-fp32-drift`):
    - Gram-Schmidt OFF: `caca_err = 1.113e-02 A` after 100k moves.
    - Gram-Schmidt ON: `caca_err = 6.706e-07 A`, `ortho_err = 3.659e-07`, `det_err = 3.959e-07`, `cb_float_err = 3.201e-06 A`, `NaN/Inf = 0` after 1,000,000 consecutive moves (PASS).
  - Compiled `sm_89` PTX `.f64` reduction (`.acpp/apps/**/*.jit`):
    - v1: `10,804` `.f64` ops
    - v2: `5,636` `.f64` ops
    - **v3 (`WG=32` / `WG=128`)**: **`130` `.f64` ops (`-97.7%` vs v2)**, `12,611–12,714` `.f32` ops (`99.0%` native FP32), `0` `ld.global.f64` / `st.global.f64`.

## 2. Steady-State 50,000-Step RTX 4090 Throughput

### 2.1 `3NJG` (`pqiinrp`, 7-mer, `WG=32`, `chunk=5000`, `50,000` steps)

| Mode | Replicas `R` | v3 FP32 `wall (s)` | v3 FP32 (`steps/s`) | v2 FP32 (`steps/s`) | v3 / v2 | v3 FP64 (`steps/s`) | FP32 / FP64 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fast` | 64 | 28.278 | 113,162 | 138,400 | 0.82x | — | — |
| `fast` | 128 | — | — | — | — | 76,080 | — |
| `fast` | 256 | 31.849 | 401,892 | 465,800 | 0.86x | — | — |
| `fast` | 512 | 36.938 | 693,061 | 776,400 | 0.89x | 227,071 | 3.05x |
| `fast` | 1024 | 46.550 | 1,099,885 | 1,042,100 | 1.06x | 322,669 | 3.41x |
| `fast` | 2048 | 65.067 | 1,573,752 | 1,117,200 | 1.41x | 422,503 | 3.72x |
| `fast` | 4096 | 104.111 | 1,967,127 | 1,268,200 | 1.55x | — | — |
| `fast` | 8192 | 182.401 | 2,245,602 | — | 1.77x (vs v2 peak) | — | — |
| `orig2019` | 512 | 55.716 | 459,475 | 579,400 | 0.79x | — | — |
| `orig2019` | 1024 | 66.649 | 768,199 | 847,100 | 0.91x | — | — |
| `orig2019` | 2048 | 88.174 | 1,161,341 | 1,050,700 | 1.11x | — | — |
| `orig2019` | 4096 | 129.463 | 1,581,920 | — | — | — | — |

### 2.2 Multi-Target Peak (`R=4096`, `fast`, `fp32`, `WG=32`, `50,000` steps)

| Target | Sequence (Length) | `wall (s)` | Throughput (`steps/s`) | `accept_rate` | `best_S` | `NaN/Inf` |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `2HPL` | `ddlyg` (5-mer) | 66.055 | 3,100,432 | 0.8088 | -19.0448 | 0 |
| `4NNM` | `yptsii` (6-mer) | 88.730 | 2,308,128 | 0.7673 | -18.8429 | 0 |
| `3NJG` | `pqiinrp` (7-mer) | 104.111 | 1,967,127 | 0.6949 | -34.5924 | 0 |
| `1ELW` | `gptieevd` (8-mer) | 111.143 | 1,842,678 | 0.7395 | -22.0942 | 0 |

### 2.3 Speedup vs Broadwell 14-Core CPU (`3NJG` 7-mer)

Reference CPU baselines on Intel Xeon E5-2680 v4 (14 physical cores):
- Upstream `stock` ADCP (`21.69 s` / 100k): `4,610 steps/s` (1-core), `64,546 steps/s` (14-core ideal).
- Official `orig2019` binary release (`10.33 s` / 100k): `9,681 steps/s` (1-core), `135,528 steps/s` (14-core ideal).
- Optimized `icx release` (`5.23 s` / 100k): `19,120 steps/s` (1-core), `267,686 steps/s` (14-core).
- Optimized `icx release-fast` (`2.79 s` / 100k): `35,842 steps/s` (1-core), `501,792 steps/s` (14-core).

| CPU Reference | RTX 4090 `orig2019 fp32` (`R=4096`, `1.58M/s`) | RTX 4090 `fast fp32` (`R=4096->8192`, `1.97M->2.25M/s`) |
| :--- | :--- | :--- |
| Upstream `stock` ADCP (14-core / 1-core) | 24.5x / 343x | 30.5x–34.8x / 427x–487x |
| Official `orig2019` binary (14-core / 1-core) | 11.7x / 163x | 14.5x–16.6x / 203x–232x |
| Optimized `icx release` (14-core / 1-core) | 5.9x / 82.7x | 7.3x–8.4x / 103x–117x |
| Optimized `icx release-fast` (14-core / 1-core) | 3.2x / 44.1x | 3.9x–4.5x / 54.9x–62.7x |

Note on small-batch regime: at low replica counts (`R=80–128`, 1 warp per SM on RTX 4090), single-replica latency limits throughput (`354k steps/s` on `3NJG` `R=128 x 1M`). The crossover above 14-core `icx release-fast` occurs around `R = 512` (`693k steps/s`), with full GPU utilization at `R = 2048–8192`.

## 3. Production 1,000,000-Step Official DockQ v2.1.3 Audit (FP64 vs v3 FP32+GS)

Matched RTX 4090 runs (`--mode fast --wg 32 --chunk 20000 --seed 10001`, `R = 128 x 1,000,000` steps per target, `384,000,000` MC steps per precision; replicas `1..80` match the CPU `EXP 1` seeds `10001..10080` 1-to-1). Every run finished with `NaN/Inf = 0`.

### 3.1 Per-Target GPU FP64 vs v3 FP32+GS (`N = 128` Replicas x `1,000,000` Steps)

| Target | Precision | `wall (s)` | Top-1 DockQ (`fnat/iR/LR`) | Best DockQ | `RepMean` (Std / `capri_pep`) | `Acc% / Med% / High%` | MWU `p` (Std / `pep`) | 1M-Step `CA-CA` (A) |
| :--- | :--- | ---: | :--- | ---: | :--- | :--- | :--- | :--- |
| `3NJG` (7-mer) | `C_GPU_FP64` | 992.2 | `0.887` (`0.84/0.6/1.9`) | `0.951` | `0.413` / `0.361` | `58.6 / 37.5 / 12.5` | `0.809` / `0.857` | `3.8190 [3.8178, 3.8201]` |
| `3NJG` (7-mer) | `D_GPU_v3_FP32` | 361.6 (2.74x) | `0.891` (`0.84/0.6/1.8`) | `0.950` | `0.413` / `0.364` | `56.2 / 36.7 / 11.7` | — | `3.8190 [3.8179, 3.8201]` |
| `4NNM` (6-mer) | `C_GPU_FP64` | 1018.1 | `0.931` (`0.92/0.5/1.7`) | `0.954` | `0.547` / `0.461` | `97.7 / 52.3 / 23.4` | `0.546` / `0.529` | `3.8190 [3.8178, 3.8200]` |
| `4NNM` (6-mer) | `D_GPU_v3_FP32` | 353.3 (2.88x) | `0.918` (`0.87/0.4/1.6`) | `0.954` | `0.521` / `0.435` | `98.4 / 49.2 / 18.0` | — | `3.8190 [3.8180, 3.8202]` |
| `2HPL` (5-mer) | `C_GPU_FP64` | 750.8 | `0.968` (`0.96/0.3/1.0`) | `0.970` | `0.619` / `0.510` | `100.0 / 60.9 / 23.4` | `0.801` / `0.712` | `3.8190 [3.8179, 3.8202]` |
| `2HPL` (5-mer) | `D_GPU_v3_FP32` | 263.6 (2.85x) | `0.929` (`0.91/0.5/1.6`) | `0.971` | `0.615` / `0.504` | `100.0 / 65.6 / 21.9` | — | `3.8190 [3.8179, 3.8202]` |

### 3.2 Pooled Production 1M-Step Summary (`3NJG + 4NNM + 2HPL`)

| Ensemble | Replicas `N` | `RepMean` | `Acc% (>=0.23)` | `Med% (>=0.49)` | `High% (>=0.80)` | Pooled MWU `p` vs `D_GPU_v3_FP32` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `A_CPU_orig` (`R=80/tgt`, unpatched `indMoved`) | 240 | 0.513 | 84.6% | 49.6% | 17.1% | — |
| `B_CPU_fix` (`R=80/tgt`, patched `indMoved`, `orig2019`) | 240 | 0.550 | 85.4% | 61.2% | 17.9% | `0.125` |
| `C_GPU_FP64` (`R=80/tgt`, matched seeds, `--mode fast`) | 240 | 0.526 | 86.2% | 49.6% | 20.0% | `0.517` |
| `D_GPU_v3_FP32` (`R=80/tgt`, matched seeds, `--mode fast`) | 240 | 0.513 | 82.1% | 48.8% | 17.5% | — |
| `C_GPU_FP64_all` (`R=128/tgt`) | 384 | 0.526 | 85.4% | 50.3% | 19.8% | `0.588` |
| `D_GPU_FP32_all` (`R=128/tgt`) | 384 | 0.516 | 84.9% | 50.5% | 17.2% | — |

## 4. Conclusion

1. **No statistically significant DockQ degradation from native FP32 + Gram-Schmidt** across 384 production 1,000,000-step trajectories per precision (`MWU p = 0.588` pooled; `p = 0.809 / 0.546 / 0.801` per target; all three targets reach High-CAPRI clustered `Top-1 DockQ = 0.891–0.929`; `CA-CA` bond distance stays at `3.8190 A` to four decimal places).
2. **At equal wall-clock budget, v3 FP32 provides 3.0x–3.7x more trajectories than FP64** on RTX 4090 and reaches `1.58M–3.10M steps/s` across 5–8-mer linear peptides in high-throughput batched docking.
