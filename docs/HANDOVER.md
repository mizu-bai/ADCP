# Handover

State of the ADCP fork and everything needed to pick it up cold.  Written at the
point where stages 1 and 2 of the device port are done and stage 3a's
single-residue half was designed but not written; **stage 3a has since been
written, measured and closed** -- read `docs/stage3a.md` first, section 6 below
is superseded by it.

## 1. Where things are

| | |
|---|---|
| repo | `wsl2:~/MetaNovas/ADCP-vibe`, branch `cpp-port` |
| HEAD | `4d91319 Stage 3a: a cooperative residue search, verified bit-identical, 0.72x` |
| tree | clean |
| regression | `make check` passes, golden `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` |
| main doc | `docs/device-chain.md`, 828 lines |
| stage 3a | `docs/stage3a.md` -- the cooperative search, its measurements, and why the chain kernel was not built |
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

## 6. What is next

**Stage 3a is done.  Read `docs/stage3a.md`, including section 7: the answer
depends on the card.**  On the 4090 the cooperative path is 0.72x and the chain
kernel is not worth building; on the Titan V it is **1.36x** (969 against 711
steps/s, bit-identical output) and the chain kernel projects to 3.7-4.3x,
because GV100 runs fp64 at 1/2 rate where AD102 runs it at 1/64 and the whole
cooperative search is fp64 bound.  Build stage 3 for sm_70, not for sm_89.

One work group can
hold `coordsSet` across residues, and the cooperative single-residue search is
built, bit-identical, and 0.72x (1042 steps/s against 1432).  The chain kernel
was not built: its device work is unchanged by collapsing the launches, and the
projection is +11% to -3%, not 4x.  The measured reason is that one work group
is one SM, and on one SM the clash test runs at the SM's fp64 rate (2.4 of 2
ops/cycle measured) while the flat path spreads the same work over up to 28.

Also note `6aaff00` below: the tree did not build with `make` from `1310425`
until then, so any measurement claiming a `make check` after that commit was
reading a binary built before it.

--- The text below is the pre-3a plan, kept for context. ---

**Stage 3a: score every residue of the chain in one launch.**  Today the host
calls `scoreSideChainNoClash` once per residue and each launches a kernel, so one
`ADenergyNoClash` is six round trips and an MC step is about twenty.  Collapsing
six launches into one is worth roughly 4x on the scoring path given the 15 us
fixed cost against 2 us of work.

The design:

```c
nd_range<1>(WI, WI)                       // one work group, 891 items
[=](nd_item<1> it) {
    for (i = 1; i < NAA; i++) {           // residues, sequential by necessity
        // 1. build the frame matrix for residue i (all items, redundantly)
        // 2. cooperative rotamer search: this group's items take the
        //    (rotamer, atom) pairs, grid-stride, then reduce to the best
        // 3. barrier
        // 4. item 0 accumulates the chosen rotamer into coordsSet
        // 5. barrier
    }
}
```

Why this shape and not the existing flat kernel: residue *j* is optimised against
the rotamers already chosen for 1..j-1, so the residues cannot be independent
launches; and `coordsSet` is shared accumulating state, which needs a barrier,
which needs the whole search inside one group.  That pins the group at 891, which
was measured to be 17% slower than 32 for the flat case — **the chain shape costs
that, and it is inherent rather than avoidable.**

**Start with one residue.**  A cooperative search for a single residue, checked
bit-for-bit against the existing flat kernel, before the residue loop is added.
If that does not match, nothing above it will.

**Stage 3b and 3c**: `transopt`, `allowed`, `transmutate` (moderate closure), then
`transmove` (large — crankshaft, dihedrals, rotation matrices).  **`simulate` and
`nestedsampling` stay on the host**: they do file I/O, MPI and checkpointing,
which cannot move, and the split is the natural one anyway — device for the inner
loop, host for the orchestration and the file contract.

**The one Track B candidate left** is worth more than any of the above in
principle.  `transopt` is a rigid-body translation search: each trial shifts the
whole chain and re-scores every residue.  Under a rigid translation the clash
test (21.4% of runtime) and the side-chain geometry cannot change; only the grid
interpolation (18.6%) does.  **Up to 80% of a trial is recomputation of
translation-invariant quantities.**  It is Track B because recomputing from
translated coordinates rounds differently, so it needs the ensemble method.

One related finding, which is a real inconsistency rather than an optimisation:
`chain->Erg(0,0)` and the freshly summed `currExtE` **do not agree to the last
bit**, so `transopt`'s zero-move first iteration can "accept" on rounding,
resetting `noImprovStep` and drawing a new movement direction.  If those two were
made to agree, that iteration would become the free lunch it appears to be
(roughly 13%) and `make check` would be the test of whether they do.
