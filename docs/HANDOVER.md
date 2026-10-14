# Handover

State of the ADCP fork and everything needed to pick it up cold.  Updated at the
point where the precision line is closed, the GPU path's ceilings are measured,
and the resident-kernel project has finished its host-side phase (A0) -- read
`docs/device-resident-loop.md` for that, and section 7 for the one-page brief a
fresh session needs.

## 1. Where things are

| | |
|---|---|
| repo | `wsl2:~/MetaNovas/ADCP-vibe`, branch `cpp-port` |
| HEAD | `dd88971 A1 step 1: the erg accessors are device-ready` |
| tree | clean |
| regression | `make check` passes, golden `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` |
| main doc | `docs/device-chain.md`, 828 lines |
| stage 3a | `docs/stage3a.md` -- the cooperative search; its conclusion was overtaken: the chain kernel **was** built, is now the device default, and is byte-identical |
| resident kernel | `docs/device-resident-loop.md` -- why the MC loop has to move into one kernel, its four phases and the gate for each, A0 done, A1's dependency list |
| precision | `docs/fp-decisions.md` section 8 -- level 1a and 1b measured and rejected, with the numbers |
| also | `docs/throughput.md` (scheduling and throughput), `docs/mpi-parallel-tempering.md` |

**The golden hash is the contract.** Every change to engine code must leave it
unchanged unless the change is *meant* to alter behaviour, in which case the
reason has to be argued from DockQ statistics over 30-40 pools, not from a
single run.

## 2. The two tracks, and why they are separate

* **Track A** is engineering: scheduling, pruning, the SYCL port, the device work.
  A Track A change must be **bit-identical**, verified by `make check`.
* **Track B** changes the physics or the search.  Floating-point rounding moves,
  so `make check` cannot judge it, and the ensemble method has to: the pool is
  the unit of analysis, never the seed, and detecting an effect of 0.05-0.15
  DockQ needs 30-40 pools per arm at 2-3 hours each.

Almost everything in this port is Track A.  The one Track B candidate left is in
section 6.

## 3. What has been measured, and what it settled

### Throughput and scheduling

* Default `20x1M` on 3NJG fails 6/40 = 15% of the time.  `20x4M` and `80x1M` fail
  0/30.  Pooled: 0/60 against 6/40, Fisher p = 0.0032; mean +0.061 and +0.055
  (p = 0.024, 0.038); variance F = 19.4 and 32.9 (p = 1.6e-12, 1.3e-15).
* `20x4M` and `80x1M` are indistinguishable (delta -0.006, p = 0.479).  Sampling
  is what matters, and how it is split is free.
* On a 40-core node, `20x4M` takes 1880 s using 20 cores; `80x1M` takes 941 s
  using all 40.  Oversubscribing turned a 941 s job into 1875 s.
* The driver ignores Slurm's `-c` and probes cores itself, so replicas should be
  a whole multiple of the cores available.  `--exclusive` works on node13-24 but
  is **rejected on node01-10**.
* The biggest free win is not in the code: **run multiple dockings per node**.
  Two concurrent `20x1M` on a 40-core node is 10.8 dockings/hour against 3.8 for
  one `80x1M`, and the machine is currently half idle with the default.

### Rotamer pruning (v2) — done, 1.23x

9 targets, 1.12-1.31x, mean 1.23x, with ATOM, Energy and Rotamers byte-identical
in all 18 runs.  Rejected alternatives, all measured at zero: AoS e/d
interleave, MADV_HUGEPAGE, a transform-skip variant (+3% but wrong), MPI, and a
direct SYCL transcription (36x slower).

Measured afterwards on 3NJG: 83.9 rotamers visited per call, 8.2 atoms per
rotamer, **65.6% of atom visits actually scored** — so the bound is skipping
34.4%, which is where the 1.23x comes from.

### The GPU path

**The port works.**  `sycl_score.cpp` renders rotamer scoring on the GPU; the
best build is 1435-1446 steps/s on a 4090 against 623 for the original SYCL
transcription, 2.3x, from three changes: packed transfers (7 submissions to 2,
1.21x), the per-atom work split (81 lanes to 891, 1.66x), and **one warp per work
group (1.17x)**.

**The single most useful number**: a SYCL call costs about 29.4 us, of which
**15 us is fixed kernel overhead, 12.6 us is submission, and 2 us is the actual
work.**  93% overhead.  Measured by capping atoms per rotamer: 11 atoms to 7
removes 36% of the work and changes nothing; 11 to 5 removes 55% and buys 6%.

Consequences:

* **Device-side pruning is not worth building.**  It saves work, and work is 2 us
  of 29.4.  All the chunked-cooperative and hierarchical-bound designs are aimed
  at the wrong 7%.
* **Moving the chain on device is the only thing that touches the 93%.**

**Ceilings**, from three purpose-built microbenchmarks rather than any profiler:
32 work groups of 891 run concurrently (64 with a blocked grid layout); the
scattered-read ceiling is 79 G reads/s.  One chain-step is 427,680 reads, so the
GPU can sustain about 184,700 chain-steps/s against a 40-core node's 83,200 —
**roughly 1x to 2x a node**, bounded below by the measured 32-64 chains at
0.4x to 2.3x.

**And every GPU process holds a CPU core at 99.8% busy-waiting for its kernels.**
A 40-core node runs 40 such processes and no more, and those cores are gone.
That axis was missed for a long time: the question is not only steps per second
per chain but **cores consumed per chain**, and the on-device chain is what
removes the second one.

**Measured since, with MPS actually running** (2026-10-14; the recipe matters --
MPS is not started by default on these nodes and its pipe directory must be on a
local filesystem, `/tmp/nvidia-mps_${SLURM_JOB_ID}`, or it fails silently and
every number afterwards is a timesliced one):

| | |
|---|---|
| one process, quiet card | 3188 steps/s |
| 32 processes on 32 cores, one 4090 | **37,672 steps/s**, aggregate |
| a CPU node's pool work, the bar | 67,000 steps/s |
| therefore | the GPU path is **0.56x a CPU node** |
| per process VRAM | **404 MB** -- one context plus its own copy of the nine maps |
| processes per card | ~48, and that is the VRAM ceiling, not the CPU count |
| the ceiling's cause | the device dispatches ~55,000 tiny launches/s and the chain path needs 1.28 per step: 55,000/1.28 = 43,000 |
| the flat path for comparison | 5,028 steps/s, 11 submissions per step |
| **K replicas in one process** | **dead on this stack**: every K > 1 segfaults, AdaptiveCpp's runtime is not thread-safe, and serialising the lazy setup and the queue creation did not help (`afd25e3`).  The harness works on the native path (eight replicas, flat wall) and stays for what it taught |

The consequence: the ceilings are charged **per process** (VRAM, one CPU core at
99% busy-waiting, one MPS client) and **per launch** (dispatch).  Nothing that
changes bytes, arithmetic or the grid shape of one chain moves either -- which is
what four measured null results settled (float maps, float interpolation,
`setCoords` in shared memory, and any grid-shape question about a single chain).
The one lever left is to put the MC loop inside a kernel, where K chains are K
work-groups of a single launch: one context, one MPS client, and the dispatch
charged once per chain instead of once per energy call.

### Rejected, with numbers

| | measured |
|---|---|
| Grid layout as 2x2x2 blocks | GPU 1.4-2.7x, CPU 1.05x — not worth the change |
| Warm-starting the rotamer search from the incumbent | 1.8%, and not bit-identical |
| Skipping `transopt`'s zero-move first iteration | not bit-identical; see section 6 |
| The reduction kernel's work-group size | 0% |
| **Why ADCP resists the GPU where Vina does not** | Vina reads a few hundred grid values per MC step; ADCP reads about a million. Four orders of magnitude |

## 4. The servers

```
mac ──ssh──> wsl2 (154.44.25.21:6000) ──ssh──> master (10.236.56.49) ──> nodes
              user jh-li                         user jhli
```

`ssh wsl2` then `ssh master` from there.  Both hops need
`-o ControlMaster=no -o ControlPath=none` from the mac, because the shared
socket in `~/.ssh/config` gets confused.  Slurm is at `/usr/local/slurm/bin`,
which is not on the default PATH.

**Partitions**: `workq` (node01-10 64-core, node13-16 96-core and ~3x slower per
core, **node17-24 40-core — prefer these**), `gworkq` (GPU, needs
`--gres=gpu:N` or the device is invisible), `vip` (in use by others, leave it).

**GPU node**: `node-ada89x1-02`, RTX 4090, 24 GB.  `node-volta70x3-01` has Titan
Vs (sm_70, half-rate fp64) and `node-ada89x4-01` three 4080 SUPERs.

**Working directory must be under `~/MetaNovas`.**  `/tmp` is node-local, and a
script written there on the login node is invisible to a compute node — this has
cost real time more than once.  Scripts meant for `srun`/`sbatch` go in
`~/MetaNovas/scripts/`.

**AdaptiveCpp** lives in `~/.conda/envs/acpp-env` on the cluster, installed from
the conda-forge mirror because there is no direct internet.  Building needs
`--gcc-toolchain=/usr` (the conda environment ships GCC 16 headers that clang 16
cannot parse) and a CUDA toolkit it knows (11.8 at
`/opt/hpc4you/apps/cuda-11.8.0`).

**Build and bench**:

```sh
# on the cluster, from ~/MetaNovas/ADCP-vibe
bash ~/MetaNovas/scripts/acpp_build.sh cuda:sm_89 mylabel   # -> bench_aot/mylabel/adcp_mylabel
bash ~/MetaNovas/scripts/acpp_bench.sh <binary> 20000       # steps/s + SYCL report

# GPU jobs
srun -p gworkq -w node-ada89x1-02 --gres=gpu:1 -n1 -c8 --time=00:20:00 bash -c '...'
```

The repo also carries `scripts/sycl/build.sh` and `scripts/sycl/README.md`, which
record the same toolchain quirks and, more importantly, **print the md5 of every
source file before compiling**.

**Intel Advisor** is at
`/opt/hpc4you/apps/intel/oneapi/advisor/2023.2.0/bin64/advisor`.  `perf` is not
reliably present.  Traps: `--search-dir all:r` fails with "Cannot find search
directory" (omit it), `--report-output=-` is unsupported (write a file), and
Intel's `setvars.sh` aborts silently under `set -u` — bracket it with `set +u`
and `set -u`.

**GPU telemetry**: `nvidia-smi dmon -s pucvmte -o T > nvdmon_job-$SLURM_JOB_ID.log &`
at the top of the job, with an explicit `exit 0` at the end so it does not
outlive the work.  It samples once per second, so it is only meaningful for jobs
of tens of seconds; on short jobs it returns the idle values and says nothing.

## 5. Disciplines that were paid for

**State what you read, and compare it, before believing a number.**  The same
failure happened twice: a measurement that succeeds against the wrong input.  The
sync pattern was `*.h *.c` and the SYCL file is `sycl_score.cpp`, so a whole day
of readings were of a source that had never been copied.  Four later attempts at
instrumentation produced nothing because the patch was applied on wsl2 and the
binary was run on the cluster, where an older one sat — the giveaway was in the
file sizes all along.  **Sync with `*.h *.c *.cpp`, and check md5 on both sides
before and after.**

**An early return does not keep host-only code out of a device pass.**  The body
still has to compile, and it will reference state that does not exist there.  The
body has to be inside `#ifdef ADCP_DEVICE ... #else ... #endif`.  Wrapping the
whole function *including its braces* breaks the preprocessor; wrapping only the
body is fine.

**`const` propagates.**  Making the rotamer tables `static const` forced a const
qualifier through every signature that takes them, and C++ will not convert a
const array to `void *`.  They are `static struct` now — nothing writes them, and
per-translation-unit copies of 12.6 KB are cheaper than the propagation.

**A header that mentions a type must be able to see it.**  The device pass forces
self-containment that the C build never did: in C the files happened to be
compiled in a workable order, and a SYCL translation unit pulls them in
differently and exposes every latent dependency at once.  A `conflicting types`
or `unknown type name` error during this work is a real finding about the
headers, not an obstacle to route around locally.

**The engine is C compiled as C++ in the device pass.**  `float x[3] = {someDouble}`
is legal C and rejected by C++ list-initialisation; `-Wno-c++11-narrowing`.

**Check the execution configuration before optimising anything else.**  Four
times a default that had never been measured was treated as optimal.  One of them
— the scoring kernel's work-group size — was worth 17%.  On a working port, sweep
the tunables first; it takes hours where an algorithmic change takes weeks and an
ensemble.

## 6. What is next: the MC loop inside one kernel

Everything in section 3's GPU part points the same way.  The ceilings are charged
per process and per launch, so the fix is a single kernel that holds the sampling
loop and never returns to the host: K chains become K work-groups of one launch,
one context carries them all, and the dispatch is paid once per chain rather than
once per energy call.  The design, the four phases and the gate each one has to
pass are in `docs/device-resident-loop.md`; in short:

| phase | what | gate |
|---|---|---|
| **A0** | the stepping loop becomes a function with an explicit interface | **done**: `adcp_mc_loop`, `efcd981`, golden hash unmoved |
| **A1** | that function compiled for the device, whole chain in one kernel, RNG draws still from a host-filled buffer | byte-identical output against the host path |
| **A2** | K chains as K work-groups of one launch | a K=4 run equals four single-chain runs |
| **B** | the RNG on the device -- this changes the science | the ensemble licence: 30 pool pairs, the counters, the candidate distributions |

Scope is smaller than it looks: only the **`Opt == 1`** branch of `simulate()` has
to be supported, and every production invocation in this project passes `Opt=1`.
The expected payoff is 150,000-234,000 steps/s, or 2.3x to 3.5x a CPU node,
bounded by SM occupancy (one chain is 891 lanes, so K ~ 6 fills a 4090) and by
the host, which still spends a core per process but no longer spends it waiting.

--- The pre-3a plan that used to sit here is in `docs/stage3a.md`.  Its premise
("the chain kernel is not worth building") was overtaken: the kernel was built,
is byte-identical, is now the device default, and lifted the 32-process
aggregate from 5,028 to 37,672 steps/s.

## 7. A one-page brief for a fresh session

Read three things: this file, `docs/device-resident-loop.md`, and the last ten
commits.  Nothing else in the history is needed -- that is the point of the
commit messages.

**State.**  HEAD `dd88971`, tree clean, `make check` green with
`a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f`.  All three
hosts agree (`./adcp_sync.sh full` verifies it and refuses while Slurm has jobs
in the queue).

**Next action.**  A1: move the move machinery out of `metropolis.c`
(`move`, `transmutate`, `transopt`, `rotate_cyclic`, and through them `allowed`
and the `energy1`/`energy2` graph) into a header that both the host and the
device translation unit include, and mark each `ADCP_DEV_INLINE`.  One function
at a time, `make check` after each.  The pattern is proven: `totenergy`,
`extenergy` and `locenergy` moved that way in `dd88971` with the hash unmoved.

The other two items on A1's list are the host-only diagnostics (`pdbprint`,
`sprintf`, `fopen`, `fclose`, `tests` -- the `ADCP_LOG`/`ADCP_PROBE` treatment
A0 used) and the RNG, whose draws must keep arriving from a host-filled buffer in
the order the host takes them, or byte-identity is impossible and the gate
disappears.

**Disciplines, all paid for.**  Read the file, never recall it -- every one of the
five bugs in the A0 session was a remembered value rather than a checked one, and
the constants' values had to come from the committed text, not from a line number
in a file that had been edited.  Assert every anchor and every replacement count;
assertions turned all five into failures instead of silent damage.  Commit each
gated increment *before* touching the file again: `git checkout -- main.c` once
discarded a gated state move along with the change being reverted.  And run every
GPU job with `ADCP_SYCL_DEVICE=gpu` and a device assertion: the engine defaults
to the CPU, and a whole afternoon of "GPU" numbers were CPU numbers before that
was noticed (`docs/throughput.md` 2.4).
