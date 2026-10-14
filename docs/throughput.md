# Throughput: what actually makes a docking faster

Everything here is measured, on 3NJG unless stated otherwise, with the stock
driver and the `w025` engine. The numbers come from three sources: the cluster's
workq nodes (Xeon E5-2682 v4, 40/64/96 cores), the i9-13900KF node in `gworkq`,
and wsl2 (Xeon E5-2680 v4).

**Verdict up front:** the cost per docking is dominated by how the job is
scheduled, not by the engine. Two scheduling mistakes cost more than every code
optimisation found so far, and one of them — running fewer replicas than the
node has cores — is in the current default.


## 1. Sampling budget is the knob that decides reliability

30–40 independent pools per configuration, one pool = one full docking
(20 or 80 replicas + clustering). Unit of analysis is the pool; seeds are never
compared one-to-one.

| config | pools | mean DockQ | SD | worst | failures |
|---|---:|---:|---:|---:|---:|
| `20 x 1M` (the default) | 40 | 0.798 | 0.159 | 0.165 | **6/40 = 15%** (CI 7–29%) |
| `20 x 4M` | 30 | 0.859 | 0.036 | 0.759 | **0/30 = 0%** (CI 0–11%) |
| `80 x 1M` | 30 | 0.853 | 0.028 | 0.760 | **0/30 = 0%** (CI 0–11%) |

Pooling both 4x arms against the baseline: `0/60 vs 6/40`, Fisher one-sided
**p = 0.0032**. Mean improves by +0.061 (p = 0.024) and +0.055 (p = 0.038);
the spread collapses, F = 19.4 (p = 1.6e-12) and F = 32.9 (p = 1.3e-15).

The failure composition matters for anyone hoping to fix this in the ranking:
**4 of the 6 failures are generation failures** (the pool never contained a good
pose), only 2 are selection failures (a good pose was present and ranked badly).
Better ranking can address at most a third of the problem.

### Replicas vs steps does not matter; total sampling does

`20 x 4M` and `80 x 1M` are the same 80M steps split differently, and they are
statistically indistinguishable: mean difference -0.006, t = -0.71, **p = 0.479**;
SD 0.036 vs 0.028. That is the ergodic hypothesis holding — the time average
over few long chains equals the ensemble average over many short ones. It means
the split can be chosen freely for scheduling reasons, which is what makes
section 2 free.


## 2. Scheduling: the two mistakes

### 2.1 Fewer replicas than cores wastes half the machine

The driver runs `min(nbRuns, ncpu)` replicas concurrently and starts the next
one as soon as one finishes, so the node stays busy as long as replicas >= cores.
Below that, the idle cores are simply lost.

On a 40-core node, for the same 80M total steps:

| config | cores busy | wall |
|---|---:|---:|
| `20 x 4M` | 20 of 40 | **1,880 s** |
| `80 x 1M` | 40 of 40 | **941 s** |

Exactly 2x, and it is not a subtle effect. `20 x 4M` also has the same
reliability as `80 x 1M`, so there is no trade-off being bought — the current
default just runs at half occupancy on any modern node.

Replicas should be **at least the core count, and a whole multiple of it**: a
remainder wave (say 80 replicas on 64 cores) leaves most of the node idle while
the last 16 run. Dynamic scheduling keeps the machine busy; it cannot conjure
work that does not exist.

### 2.2b Testing a different engine means installing a different ADFRsuite

`bin/adcp` is a shell wrapper that **writes its own install path into itself at
install time and exports it**:

```sh
ADS_ROOT="/home/jhli/MetaNovas/ADFRsuite_w025"
export ADS_ROOT
...
exec $python $pyflags $ADS_ROOT/CCSBpckgs/ADCP/runADCP.py $@
```

so the engine is always `$ADS_ROOT/bin/adcp_Linux-x86_64` and anything the caller
sets is overwritten.  Copying a suite does not help -- the copy's wrapper still
names the original path -- and hard-linking one (`cp -al`, to save 400 MB) makes
it worse, because then the copy *is* the same file.

A run on 2026-10-14 did exactly that and spent 25 minutes reporting "the current
build reproduces the corpus, 20 of 20 replicas identical" when the driver had in
fact loaded the old binary from `ADFRsuite_w025`; the only thing that caught it
was the build fingerprint being absent from the run's stdout.

To test a different engine, install a suite for it:

```sh
tar xzf ADFRsuite_x86_64Linux_1.0.tar.gz -C ~/MetaNovas/suite-src
cd ~/MetaNovas/suite-src && ./install.sh -d ~/MetaNovas/suites/<name> -c 1
cp <engine> ~/MetaNovas/suites/<name>/bin/adcp_Linux-x86_64
```

400 MB per suite, which is the right thing to spend.
`scripts/sycl/install_suite.sh` does it and verifies that the wrapper points at
itself and that the installed engine identifies itself.  `ADFRsuite_w015` and
`ADFRsuite_w025` both point at themselves, so those two comparisons used the
engines they claim (their binaries differ: 843293ef and f49432b6).

### 2.2c The shared map segment, and the pruning bound it broke

Twenty replicas of a pool each need the same 17.3 MB of grid maps, so the first
process to call `gridmap_shm_init()` creates a POSIX shared segment, parses the
files into it and publishes a `ready` flag; the other nineteen attach, wait for
`ready`, and skip the parse.  One writer, nineteen readers, plus an atomic
refcount that unlinks the segment when the last process exits (`atexit`).

The trap is that any *derived* quantity must live in the shared header too.
`g_map.mapMin/mapMax` are computed while parsing -- they are the per-map extrema
that `gridenergy_lower_bound()` reads -- and the attaching path returned from
`gridmap_initialise()` **before** that assignment, so nineteen of every twenty
replicas ran with `mapMin = mapMax = 0`:

* `gridenergy_lower_bound()` returned `min(0, 0+0+0) = 0` instead of a negative
  bound, so `suffix[]` was 0 for every `j`;
* the v2 pruning test `score + suffix[j+1] >= bestScore` therefore degenerated to
  `score >= bestScore` at *every* atom instead of only at the last one;
* and since the remaining atoms can still lower the score (grid energies are
  negative), that prunes rotamers which would have won.

Measured, one seed, 300,000 steps: the attaching process took **13 s against the
creator's 63 s** and produced a different trajectory, while the *previous*
build's attaching process matched its creator exactly.  In a pool this is
invisible except as a fivefold speed-up and a different answer -- it is a
performance claim's evil twin.  Single-process runs are always their own
creator, which is why `make check`, every GPU measurement and every Advisor
profile are unaffected.

The fix keeps `mapMin/mapMax` in the header (the creator writes them before
publishing `ready`, attachers read them after waiting for it) and adds
`sizeof(gridmap_shm_hdr)` to the segment name, so a segment left behind by a
killed run -- no `atexit`, no unlink -- cannot be attached by a binary that lays
the header out differently.  `make check`'s golden hash is unchanged, because it
runs one process.

### 2.2 The driver ignores the Slurm allocation

`runADCP.py` detects cores itself (`Detected 64 cores, using 64 cores`) and does
not read the `-c` value from Slurm. Submitting several dockings per node with
`-c 40` therefore oversubscribes: every job's driver still spawns 64 processes.
A measured `80 x 1M` job took **1,875 s** under that contention against the 941 s
it takes alone.

**How to ask for a whole node.**  `--exclusive` is the clean way and works on
node13-24, but **node01-10 refuse it** (`sbatch --test-only --exclusive` there
answers "Requested node configuration is not available").  On those nodes ask
for every core instead:

```sh
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32      # 32 cores on node01-10 (64 CPUs = 32 x 2 threads)
#SBATCH --cpus-per-task=1
```

The batch script still runs **once** -- `--ntasks` is an allocation statement,
not a multiplier for the script -- and the driver then sees the whole node.  Each
pool is one job on one node; because the job asks for all 32 cores, a node
cannot take a second one, so extra jobs queue rather than oversubscribe.

`-c 32` (one task, 32 CPUs) looks equivalent but is not what this cluster wants
to see; and `-c 64` is simply refused, because the allocation unit is the core,
not the thread.

**Use `sbatch`, not `srun`.**  Backgrounding `srun` inside an ssh session leaves
a job that dies when the session closes -- one batch of twenty pools never
started that way -- whereas `sbatch` is detached by construction.

Use `--exclusive`. That also turns the "detects all cores" behaviour from a bug
into the correct thing to do.


## 2.4 Running on the GPU: three things must be true, and they fail silently

Every one of these failed on 2026-10-14 in the same afternoon, and none of them
produced an error -- the runs simply executed the kernels somewhere else and
reported plausible numbers.

### (a) `ADCP_SYCL_DEVICE=gpu` must be set

`pick_device()` in `sycl_score.cpp` returns `cpu_selector_v` **by default**, so
the SYCL build can be run anywhere; `ADCP_SYCL_DEVICE=gpu` (or `default`) is what
selects the card.  Without it the kernels run through AdaptiveCpp's OpenMP host
device -- **sequentially, on one core** -- and the engine's own accounting still
looks like work: `SYCL report: 220386 calls, kernel 3.7 s, data movement 2.8 s`
was *host* time.  Every GPU script in the tree sets the variable
(`scripts/sycl/s3a_*.sh`, `test_coop.sh`, and the cluster's `gpu_*.sh`); a new
script that forgets it is the failure mode.

### (b) The build must target the architecture, and the object must be fresh

`scripts/sycl/acpp_build.sh <target> <label>` with `cuda:sm_89` for the 4090 and
4080 SUPER, `cuda:sm_70` for the Titan V.  Check the compile did what you meant:

```sh
acpp ... --acpp-targets=cuda:sm_89 -c sycl_score.cpp -o probe.o 2>&1 | head
#   ptxas warning : Unresolved extern variable 'g_map_dev' ...   <- ptxas ran
strings probe.o | grep -c cuda_queue                               # > 0
```

**Do not** check the *binary* this way: it legitimately contains both backends
(57 `cuda_queue` and 48 `omp` symbols), which is exactly why a binary that
carries CUDA kernels can still run on the host.

### (c) The device must be asserted at run time

The engine prints the device it selected, so every GPU job should check it and
abort if it is not the card:

```sh
DEV=$("$BIN" -t 3NJG.trg "$SEQ" -r 1x1 -p "$P" -s 1 -o /dev/null 2>&1 | grep -m1 "SYCL device")
case "$DEV" in
*"RTX 4090"*|*"TITAN V"*|*"4080"*) : ;;
*) echo "NOT a GPU: $DEV"; exit 1 ;;
esac
```

`scripts/analysis/gpu_real.sh` does exactly this.

### The cluster's own gotchas

* `libcuda.so.1` exists **only on the compute nodes** (`/usr/lib64/libcuda.so.1`,
  the 570.x driver).  The login node has none, so `acpp-info` there reports only
  `AdaptiveCpp OpenMP host device` -- expected, not a bug.  On a GPU node it
  reports `Loaded backend 0: CUDA / Found device: NVIDIA GeForce RTX 4090`.
* The job needs the toolkit on `LD_LIBRARY_PATH`; the cluster's
  `/opt/hpc4you/scripts/enable_cuda_*.sh` set `CUDA_HOME` and `lib64`.
* A working prologue:

```sh
export PATH=$HOME/.conda/envs/acpp-env/bin:$PATH
export LD_LIBRARY_PATH=$HOME/.conda/envs/acpp-env/lib:/opt/hpc4you/apps/cuda-11.8.0/lib64:${LD_LIBRARY_PATH:-}
export ADCP_SYCL_DEVICE=gpu
```

### The smoke test: one number tells you where you ran

Measured on the 4090, single process, 20,000 steps, same seed:

| where | wall | kernel | transfer | steps/s | GPU util |
|---|---:|---:|---:|---:|---:|
| **RTX 4090** (`ADCP_SYCL_DEVICE=gpu`) | 6.76 s | 3.7 s | 2.8 s | **~2,960** | **57-60%** |
| OpenMP host device (the default) | 4.0 s | -- | -- | **~5,000** | 0% |

If you see ~5,000 steps/s you are on the host, not on the card.  Note that the
host device is *faster* for a single process: that is the whole reason the port
needs many processes in flight (MPS), not one.

## 3. Rotamer pruning: 1.23x, bit-identical

`scoreSideChainNoClash` scored every rotamer of a residue in full — 891
`gridenergy()` calls for an 81-rotamer arginine — although most cannot beat the
incumbent. The trilinear weights are non-negative and sum to one, so an
interpolated value always lies inside the table range; with the clash term and
the out-of-box branches being >= 0, each atom has a rigorous lower bound

    L = min(0, min_type + charge*min_or_max_elec + |charge|*min_desolv)

so a rotamer's scan can stop as soon as
`score_so_far + sum of the remaining atoms' bounds >= bestScore`. See commit
`Prune rotamers that cannot win, exactly`.

The coordinate transform must keep running for every atom: `tc[a->SCRot]` is
read after the loop to place the side chain, and `SCRot` can name a rotamer that
a later perturbation pruned. A partially written row leaks stale coordinates —
the first attempt did exactly that and changed 11,515 atom lines while every
bound check still passed.

Measured on nine targets, same seed, 300k steps, unpatched vs patched:

| target | len | unpatched | patched | speedup | identical |
|---|---:|---:|---:|---:|---|
| 2HPL | 5 | 10.32 s | 8.45 s | 1.22x | yes |
| 1SVZ | 6 | 25.25 s | 19.78 s | 1.28x | yes |
| 4NNM | 6 | 17.28 s | 14.38 s | 1.20x | yes |
| 3D1E | 6 | 16.31 s | 12.55 s | 1.30x | yes |
| 3IDG | 6 | 44.54 s | 34.31 s | 1.30x | yes |
| 3NJG | 7 | 74.77 s | 57.02 s | 1.31x | yes |
| 3Q47 | 7 | 15.76 s | 13.72 s | 1.15x | yes |
| 3UPV | 7 | 37.90 s | 31.49 s | 1.20x | yes |
| 1ELW | 8 | 21.59 s | 19.32 s | 1.12x | yes |

Every run is byte-identical in ATOM, Energy and Rotamers output, so the change
is free in precision terms.


## 4. Clustering is not a bottleneck

The driver calls `clusterADCP` in-process after the search, so its cost is
invisible in the log. Replica PDB mtimes mark the end of the search; everything
after is clustering and post-processing.

| config | pool | search | cluster + post | share |
|---|---:|---:|---:|---:|
| `20 x 1M` | 2,994 | 661 s | **6 s** | 0.9% |
| `80 x 1M` | 11,577 | 941 s | **9 s** | 0.95% |

A 3.9x larger pool costs 1.5x more time — sub-linear. Extrapolating to a paper
protocol pool (~240k poses) still leaves it around a hundred seconds against
hours of search. The Python side is not where the time goes, and a bad
`80 x 1M` measurement (1,875 s) should not be attributed to it; that was the
oversubscription of 2.2.


## 5. The GPU path: slower on every card, and the host decides by how much

One SYCL process per GPU, 20,000 steps, all three GPU types exposed by `gworkq`,
with the host recorded. Steps/s is for a single process.

| node | host CPU | GPU | GPU steps/s | kernel | data movement |
|---|---|---|---:|---:|---:|
| node-ada89x1-02 | i9-13900KF | RTX 4090 | **681** | 17.9 s | **10.4 s** |
| node-ada89x4-01 | EPYC 7302P | RTX 4080 SUPER | 413 | 20.1 s | 27.3 s |
| node-volta70x3-01 | EPYC 7302P | TITAN V | 468 | 14.1 s | 27.6 s |

**The RTX 4090 wins despite having the worst fp64 of the three** (1/64 versus
the Titan V's 1/2). The arithmetic is not what limits this port.

Estimated single-core CPU throughput on the same machines — measured 28,200
steps/s on the 13900KF (200k steps in 7.09 s) and 2,080 on the Xeon workq nodes,
with the EPYC extrapolated to ~3,300 from those two — gives:

| host | GPU | CPU | GPU is |
|---|---:|---:|---:|
| i9-13900KF | 681 | 28,200 | **41x slower** |
| EPYC 7302P | 413-468 | ~3,300 | **~8x slower** |

Same binary, same target: the faster host makes the GPU look *worse*, because it
lifts the CPU baseline. It also cuts the port's own overhead — data movement is
10.4 s on the 13900KF against 27.3 s on the EPYC, a 2.6x host effect.

The per-call accounting explains the whole port: 407,440 submissions for 20,000
steps, 44 us of kernel launch plus 26 us of data movement each. A kernel holding
~50 work items cannot amortise 44 us, and the GPU is idle between submissions
regardless of how many processes share it. **Multi-process aggregation (MPS)
overlaps the host-side submissions but cannot lower their number**; 24 cores'
worth of overlap on the 13900KF lands near 16,000 steps/s, still below one CPU
core of that machine. Making the GPU worthwhile needs two to three orders of
magnitude fewer submissions — batched or persistent kernels — which is a
different program, not a faster card.


## 6. Compiler and precision options are numerically inert

Every combination below was built from the same sources and run on the same
seed; ATOM, Energy and Rotamers output compared byte for byte.

| build | verdict |
|---|---|
| gcc, g++, icc, icx, icpx | identical |
| icpx `-O1`, `-ipo` (LTO), `-xHost`, `-funroll-loops` | identical |
| gcc `-mfma`, `-march=native` | identical |
| icpx `-ffast-math`, `-Ofast` | **differs** — and 28% slower |

Two things keep it stable: `-std=c99` leaves `-ffp-contract` off, and `-mavx2`
does not include FMA, so there is nothing for the compiler to fuse. Enabling
fast-math breaks that and changes results, but it is also the slowest variant
measured, so there is no reason to use it and no reason to spend ensembles
measuring its bias.

The practical consequence: the C++ path is numerically transparent. No
systematic precision effect exists, and none can, because identical seeds still
produce identical output.


## 7. Methodology notes, for whoever repeats this

- **The pool is the unit of analysis, never the seed.** Two pools from different
  configurations are independent samples; the same seed does not make them
  paired, because the two builds consume random numbers differently.
- **Compare distributions, not single runs.** 3NJG spans 0.15–0.86 across seeds.
  A three-seed comparison can only detect effects around 0.5; the effects worth
  acting on are 0.05–0.15, which needs roughly 30–40 pools per arm. The failure
  rate is worse still: at 10 pools, "0/10 vs 1/10" has confidence intervals that
  almost entirely overlap.
- **Use within-pool pairing where the variable allows it.** Ranking weight
  changes which pose is picked from a finished pool, so one pool serves both
  arms. That is why the weight question could be settled with a handful of
  pools: the paired difference is -0.001 against a pool-to-pool SD of 0.159.
- **Bit-identity is the right test only when the floating-point operations are
  unchanged.** It proves a great deal when it holds — no bias is possible — but
  it says nothing useful when a change alters rounding on purpose. For those,
  only the distribution tells you whether the result moved.

## 8. The SYCL port: what was optimised, and what actually limits it

Section 5 left the port at ~70 us per submission and blamed launch overhead. That
explanation was **wrong**, and the correction matters because it changes what is
worth doing.

### What the wrapper was doing

Each `scoreSideChainNoClash` call issued **seven queue operations** — four input
memcpys (coords, atypes, charges, setCoords), the kernel, and three output ones
(tc, score, centre). Packing the arrays into one host staging buffer each way
turns seven submissions into two, with the arithmetic untouched. On the RTX 4090:

| build | steps/s | kernel per call | transfer per call | total per call |
|---|---:|---:|---:|---:|
| `cuda:sm_70` (original, PTX JIT on Ada) | 681 | 43.9 us | 25.5 us | 69.4 us |
| `cuda:sm_89` (AOT for the actual arch) | 620 | 44.5 us | 25.4 us | 69.9 us |
| `cuda:sm_89` + packed transfers | **753** | 45.1 us | **12.6 us** | **57.7 us** |

Transfer halves exactly as intended; **1.21x** overall, and ahead-of-time
compilation for the real architecture changes nothing (so the 44 us is not a JIT
artefact either way).

### Why the 45 us is execution, not launch

A kernel holding three to eighty-one work items should take well under a
microsecond to *launch into*. It takes 45 us because of what it computes:
`dev_checkClash` is a **linear scan over every placed atom**, and it runs for
every atom of every rotamer:

```c
for (int i = 0; i < ind; i = i + 3) {          /* the whole setCoords array */
        dist = (x-setCoords[i])^2 + ... ;
        if (dist < 4.84) return 1;
}
```

The CPU version does not do this — it uses the SoA spatial grid built during the
A-track work (`clash_soa_query`), branchless and AVX2-vectorised. The device side
never got that optimisation, so each call performs

    nbRot x nbAtoms x (ind / 3)

distance tests, each loading three doubles, with every work item re-reading the
entire `setCoords` array. For an 81-rotamer arginine with eleven atoms that is
hundreds of thousands of tests and megabytes of global traffic **per call**, and
about twenty calls per MC step. Observing the GPU during a run shows it busy,
which is consistent: this is a bandwidth-bound kernel, not an idle one waiting on
its launcher.

That also explains why AOT and JIT are indistinguishable here. Compilation
strategy affects launch cost; this kernel's cost is in its loop.

### What is left

The port is still **37x slower than one CPU core** of the i9-13900KF (753 against
28,200 steps/s), but for a different reason than the earlier note claimed, and
with a concrete fix that has not been tried:

1. **Put `setCoords` in shared memory.** It is a few kilobytes; every block can
   load it once and then serve all of its work items from on-chip memory
   instead of re-reading it per atom. This attacks the measured bottleneck
   directly.
2. **Port the SoA spatial grid to the device**, so the test count stops scaling
   with `ind` at all. This is what the CPU side already does, and it is the
   larger but more complete fix.
3. Only after those, the structural options from the earlier note — a whole step
   on the device, or several replicas batched per submission — become the
   remaining levers.

The distinction matters: the earlier version of this section called the cheap
wins spent and pointed at rewrites. The cheap wins were spent on the *transfer*
path, which was never the bottleneck.
