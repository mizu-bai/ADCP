# Running one MC chain on the device: what has to move

The port puts only `scoreSideChainNoClash` on the GPU. The chain itself — nested
sampling, the swap pool, Metropolis, `transopt` — runs on the host, so every
scoring call is a synchronous round trip. Where the time goes, and therefore
what this step is worth, was misread twice before being measured properly; the
corrected accounting is below because it changes the plan.

## Where the time actually goes

A step on the RTX 4090 with the current best build costs 796 us across about
twenty scoring calls. Two candidate explanations were tested and both were
wrong:

* **Not the clash scan.** `dev_checkClash` walks `setCoords`, but that array is
  `double coordsSet[30 * chain->NAA]` filled with at most three atoms per
  residue, so `ind` is at most 9*NAA doubles — 63 doubles, twenty-one atoms, for
  a 7-mer. The whole scan is roughly 190 instructions per rotamer atom. A
  spatial index here would optimise something that is already 0.1 us.
* **Not, mostly, the launch.** Launch and synchronisation are real but small;
  the parallelism change below cut the kernel time in half without touching the
  submission count, which a pure launch cost could not explain.

What is left is **memory latency on the grid maps**: each atom interpolates
three tables at eight scattered indices, so a call issues about
891 * 11 * 24 = 21,000 scattered reads against a 17.3 MB resident map set.
At a couple of hundred cycles each, and with only `nbRot` work items to hide
them, that lands in the tens of microseconds — the measured figure.

This is why giving the kernel more lanes helped: `nbRot` work items meant 3 to
81 lanes trying to hide that latency, and going to `nbRot * nbAtoms` (up to 891)
gave eleven times the warps for the same memory traffic. Measured: 20.4 s of
kernel time down to 9.7 s, 753 to 1256 steps/s.

**The consequence for planning: the lever is occupancy, not algorithmic
cleverness. There is no scan to index away; there is latency to hide, and hiding
it needs warps.**

## What this step is worth, and what it is not

Moving the chain onto the device removes the ~15 us per call that is pure
crossing cost — about 2.1x on a single chain, which on its own is not enough to
beat a CPU core (about 2,632 against 28,200 steps/s on the i9-13900KF).

Its real value is different: **it takes the host off the critical path.** Today
each process runs the whole chain and spends roughly 0.7 of a host core doing
it, so sixteen processes need sixteen cores and MPS aggregation dies at about
2,645 steps/s for reasons that have nothing to do with the GPU. With the chain
resident on the device a process only launches a kernel and collects, and the
ceiling moves from "host cores available" to "what the GPU can execute" — a
change of two orders of magnitude in what is worth attempting.

So this step is a prerequisite for running many chains, not a performance item
in its own right.

## Must move: state

| item | where it lives now | note |
|---|---|---|
| `Chain` (one per run) | `peptide.h` | `xaa`, `aa[]`, `Erg`, `NAA`, `Nchains` |
| the energy matrix `Erg` | in `Chain` | `(NAA+1)^2` doubles; 64 for a 7-mer |
| swap pool: `swapChains[11]`, `swapEnergy[11]` | `simulate()` locals | eleven `Chain`s |
| nested-sampling threshold | `nested.c` | the shrinking energy bound |
| `bestEnergy`, counters | `simulate()` locals | includes the dead-lock guard from the A-track work |

Tens of kilobytes. Fitting this in device memory is not the problem.

## Must move: control flow

| item | file |
|---|---|
| the step loop (1M iterations) | `main.c` |
| `metropolis()` accept-reject | `metropolis.c` |
| `transopt()` hill climbing | `metropolis.c` — the 72% hotspot, calls the scorer |
| `crankshaft`, `transMutate`, `flipChain` | `metropolis.c` |
| `nestedsampling()` | `nested.c` |
| swap-pool logic | `main.c` — five rejection samplers, now bounded |
| `energy_matrix_calculate`, `energy1`, `energy2` | `energy.c` |
| `ramabias`, bias-map interactions | `energy.c` |

## Must move or be replaced

| item | problem |
|---|---|
| `rand()` | glibc's generator does not exist on device. A device-side generator changes the trajectory — acceptable, since this path already differs numerically, but it must be stated rather than discovered |
| `printf`/`fprintf` diagnostics | scattered through the loop; must go or be buffered |
| `swapFile`, `sprintf("swap%d.pdb")` | file I/O inside the run |
| output frames | written whenever the pose improves, ~150 per 1M steps; needs a device buffer (150 x 50 x 3 floats, 90 KB) copied back at the end |
| `stop()` / `exit()` | called from deep inside; a device path cannot abort |
| `malloc`/`free` in the loop | hoist or replace with fixed buffers |

## Can stay on the host

* reading the `.trg`, maps, `transpoints`, sequence, `constrains`;
* the one-time upload of the nine maps (17.3 MB, already resident);
* writing frames and the results table at the end;
* the driver's orchestration.

## The structural decision

A work group can synchronise itself; a grid cannot, without cooperative groups.
So the unit is **one work group per chain**, with `group_barrier` between the
phases of a step — caps a chain at the device work-group size (1024), which is
what the scoring needs anyway (at most 891).

Occupancy is *not* fixed by this step. One work group of 891 lanes uses 5% of
the card. Lanes get filled by running many chains, either as many work groups in
one submission or as many processes under MPS — equivalent for occupancy, and
the second is far less work to reach.

## Verify before porting

1. **Barrier cost.** A work group looping over `group_barrier` many times,
   timed. Twenty barriers per step must be cheap against the 300 us of crossing
   cost they replace. This is the one number that could invalidate the step.
2. **Register and local memory pressure** for `Chain`, the swap pool and the
   frame buffer, per work group.
3. **Replacing `rand()`** without disturbing the swap-pool samplers or the
   proposal moves. This is the only item that touches correctness rather than
   speed.

## Barrier cost, measured

The gating question was whether a work-group barrier is cheap enough to replace
the host round trip. It is — but the first attempt to measure it was wrong and
the error is worth recording, because the wrong number would have killed the
plan.

The bad measurement differenced two benchmarks that differed in more than the
barrier (264 scattered reads against a 16 MB table versus none) and attributed
the whole 79 us to the barrier. A sweep over work-group size, with the memory
work held constant at zero, gives the real figure:

| work items | barrier only (us/round) |
|---:|---:|
| 64 | 0.022 |
| 128 | 0.023 |
| 256 | 0.026 |
| 512 | 0.034 |
| 891 | 0.042 |
| 1024 | 0.045 |

Twenty to forty-five nanoseconds, and almost flat in the number of work items —
the signature of a hardware barrier. A software barrier would grow with the
group. AdaptiveCpp maps `group_barrier` onto the hardware one, so there is no
reason to leave SYCL for CUDA on this account.

The 79 us was real, but it belongs to something else: **a barrier exposes the
memory latency of the round instead of letting it overlap with the next round.**
The reads themselves cost about 13 us per round either way; the barrier stops
them pipelining across rounds. That is inherent to a synchronous algorithm and
is not an argument against the port.

### What the port is therefore worth

| | per step | per chain |
|---|---:|---:|
| now (chain on host) | 20 x (13.3 compute + 8 launch/sync + 12.6 transfer) = 796 us | 1,256 steps/s |
| chain on device | 20 x 13.3 us of exposed latency + 20 x 0.04 us of barrier = 267 us | **3,750 steps/s** |

About 3x, with a floor set by memory latency: 266 us per step is what one work
group, confined to one SM, needs to absorb 264 scattered reads per lane. That
floor is the argument for many chains rather than a faster single chain — one
work group cannot use more than one SM, and the reads parallelise across SMs
only if there are more chains.

Still short of a CPU core (28,200 steps/s on the i9-13900KF), which is why the
value of this step remains what the earlier section said: it takes the host off
the critical path so that many chains become possible at all.

## What fits in L2, and why it changes what the latency means

The chain state turns out to be tiny — one contiguous block per chain, measured
at 2,664 bytes for a 7-mer (aa 1.6 KB, erg 0.4 KB, xaa and xaa_prev 0.6 KB), so
the whole eleven-chain swap pool is **28.6 KB**. Against any modern L2 that is
nothing. But the more useful comparison is with the maps, because they are what
the kernel actually reads:

| | size | RTX 4090 (72 MB L2) | Titan V (6 MB L2) |
|---|---:|---|---|
| chain pool (11 chains) | 28.6 KB | fits | fits |
| **pocket grid, 9 tables** | **17.3 MB** | **fits entirely** | does not |
| whole-receptor grid, 9 tables | 510 MB | does not | does not |

**The 17.3 MB pocket grid is already L2-resident on a 4090.** That reframes the
bottleneck measured earlier: the benchmark that put 264 scattered reads at
13.3 us used a 16 MB table, almost exactly the size of the real pocket grid, and
50 ns per read is about 90 cycles. That is L2 latency, not DRAM latency, which
is 400-600 cycles. So the memory cost is already as good as caching can make it
— it cannot be reduced further by better locality, only hidden by more warps.

That is not a new obstacle; it is the same argument for many chains that the
latency floor already made, and it points the same way. Latency that cannot be
shortened has to be covered, and covering it is a matter of how many warps are
in flight.

There is one case that does not hold, and it should be checked before promising
anything: **whole-receptor grids are 510 MB and do not fit.** Blind docking would
run against DRAM instead of L2, four to six times the latency per read. That is
consistent with what the docking runs themselves showed — the blind pools reach
much worse poses than the redocking ones on the same target. If the GPU path is
pursued, redocking is the case to validate it on; blind needs its own
measurement rather than an assumption that it inherits the result.

### Concurrency is not limited by memory

At 28.6 KB a pool, and the maps shared by every chain, the number of concurrent
chains is set by compute resources rather than by memory:

| factor | estimate |
|---|---|
| register and local usage per work group | measured to fit |
| SMs available (128 on a 4090) | 1-4 work groups each -> **128-512 chains** |
| L2 footprint of the maps | 17.3 MB, independent of chain count |

So a few hundred chains is plausible, each a work group absorbing its own 264
reads. At that width the L2 stops being a latency problem and becomes a
bandwidth problem, and bandwidth is something concurrency can actually feed.

## Two ways this port wasted a day, and how to notice

Both cost real time and neither announced itself with an error, so they are
recorded here rather than in a commit message nobody will read.

**The source sync dropped a file.** The command that carried edits to the build
machine was `tar czf - *.h *.c`, and the SYCL file is `sycl_score.cpp`. It was
never in the archive. Every build after that compiled whatever version happened
to be sitting on the cluster, which is a version that had been patched there
directly and so looked plausible. Three consecutive measurements came back
948, 952, 952 steps/s, stable enough to look credible, and they were readings of
a file that had not changed in hours. The tell was chasing a 1.5x regression
that made no sense, and checking an md5.

*Fix:* include `*.cpp` in the sync, and **print the source md5 in the build
log**. The job scripts already printed the engine binary's md5, which is why the
binary changing never looked suspicious — the binary *had* changed, it had just
been built from the wrong source.

**`/tmp` is per-node.** Scripts, backups and intermediate files written to `/tmp`
on the login node are invisible to a compute node, because `srun`/`sbatch` run
elsewhere. A backup taken there read as missing, so a script silently fell back
to whatever was in the working tree, and later a patch ran against a file that
was not the one intended. Anything a job needs must live under `~/MetaNovas/`.

*Fix:* nothing under `/tmp` for anything a job touches. And when a script relies
on a backup, have it fail loudly if the backup is absent rather than proceeding
— the first version printed "cannot stat" and carried on, which is worse than
stopping.

The general shape of both: **a build or measurement that succeeds against the
wrong input**, which is harder to catch than one that fails. The defence is to
have each step state what it read — source md5, file size, patch markers — so a
silent substitution shows up as a changed number instead of a plausible one.

## GPU utilisation is the wrong instrument here

Watching a run in `nvidia-smi` shows something that looks backwards: the *slow*
builds sit at high utilisation and the fast one sits lower.

| build | work items | kernel | steps/s | what the GPU is doing |
|---|---:|---:|---:|---|
| original, and with packed transfers | **81** (3 warps) | 20.1-20.3 s | 623-754 | three warps waiting on memory, kernel resident the whole time |
| with the per-atom split | **891** (28 warps) | **9.8 s** | **1,254** | 28 warps hiding the same latency, same work done in half the time |

`nvidia-smi` reports residency, not efficiency: one resident kernel reads as
busy whether it is issuing arithmetic or stalled on a load. A kernel with three
warps that spends its life waiting therefore looks *busier* than one with
twenty-eight that finishes in half the time. The metric is unusable for this
workload, and it briefly sent the diagnosis the wrong way — "the GPU is busy"
was read as "the GPU is computing", when it was waiting.

The useful number is the SYCL report's kernel time, which measures device
execution directly. That, plus the arithmetic in the section above — 594k
distance tests per call spread over only `nbRot` lanes — is what identified the
real limit.

**This is a second, independent line of evidence for the same conclusion.** The
first was arithmetic: 7337 sequential iterations per lane at roughly nine
instructions each is about 38 us, which is the kernel time measured. The second
is this: the GPU reports busy precisely because so few warps are available to
hide the latency. Two different instruments, same answer.

It also says what the many-chain step is really for. The bottleneck is warps
available to cover L2 latency, and one work group is confined to one SM, so a
single chain cannot supply more than 891 work items' worth. Chains multiply the
warps per SM, which is why many chains are not only about throughput — they are
what makes each individual scoring call efficient.

## Traps hit while moving the engine's own code, and how to avoid them

Recorded because each one cost a build cycle and none of them is specific to
this engine — any C codebase being made callable from a SYCL kernel will hit the
same three.

**A macro that replaces a libc call has to live where the callers can see it.**
The per-chain RNG started as `#define adcp_rand(c)` in `energy_device.h`, which
is the natural home for device-shareable code and is included by `energy.c`.
But `rand()` is called from `main.c`, `metropolis.c` and `peptide.c` as well,
and none of those include that header, so the host build failed to link with
`undefined reference to adcp_rand`.  It belongs in `peptide.h`, next to the
`Chain` definition whose field it reads — the header everything already
includes because it has to.

**Changing a definition is not changing its declaration.** `scoreSideChain` and
`scoreSideChainNoClash` gained a parameter in `energy.c`, and the build then
failed with `conflicting types` because `energy.h` declares both.  The
declarations did not match a naive search either: they spell the parameters
`acharges`, `aTypes`, `coords` where the definitions say `charges`, `atypes`,
`coords_`.  Search for the *function name* in the headers, never for the
signature text.

**A header that mentions a type must be able to see it.**  Giving the two
functions a `Chain *` parameter meant `energy.h` needed `Chain`, and it is
included before `peptide.h` in some translation units, so the typedef was not
visible.  The fix is the C idiom: declare the parameter as `struct _Chain *`
with a `struct _Chain;` forward declaration, and use the same tag in the
definition.  Identical type, no include-order dependency.

The common thread: **the device pass forces the engine's headers to be
self-contained in a way the C build never did.**  In C, files were compiled in
an order that happened to work; a SYCL translation unit pulls headers in a
different order and exposes every latent dependency at once.  Treat a
`conflicting types` or `unknown type name` error during this work as a real
finding about the headers rather than an obstacle to be worked around locally.

## SYCL_EXTERNAL only exists on one of the two targets

This was found early, used to decide the whole approach, and then not written
down — so it is written down now, because it is the single fact that determines
how the engine's code gets onto the device.

AdaptiveCpp defines the macro only here, in `hipSYCL/sycl/sycl.hpp`:

```c
#if ACPP_LIBKERNEL_IS_DEVICE_PASS_SSCP && !defined(__ACPP_USE_ACCELERATED_CPU__)
  #define SYCL_EXTERNAL [[clang::annotate("hipsycl_sscp_outlining")]]
#endif
// Support SYCL_EXTERNAL for library-only host backend
// Support SYCL_EXTERNAL for nvc++
// TODO: Need to investigate to what extent we can support SYCL_EXTERNAL
//       for cuda and hip multipass targets.
```

The comment is upstream's own.  The consequence: a function compiled in one
translation unit cannot be called from a kernel in another **when building for
`cuda:sm_89`**, which is the target everything else here uses.  Verified both
ways: with `--acpp-targets=generic` a two-file test links and the kernel calls
across the boundary correctly (`ext_fn(3,4) = 26.0`), and with `cuda:sm_89` the
same source fails with `unknown type name 'SYCL_EXTERNAL'`.

### What that leaves

| | A: move the code into headers | B: `SYCL_EXTERNAL` + generic |
|---|---|---|
| engine files | each function moves to a header as `static inline`, with its transitive closure | unchanged, plus the attribute |
| build target | `cuda:sm_89` (AOT) | `generic` (SSCP, JIT at run time) |
| speed | 1,240 steps/s measured | 953 steps/s measured, 1.3x slower |
| **numerics** | **bit-identical to the native build** | **diverges from it** |
| effort | grows with the closure | small |

B is far less work and was tempting for that reason.  It is ruled out by the
numbers row: on the CPU backend a generic build and an AOT build agree for
5,000 steps and then diverge, while the AOT build is bit-identical to the native
engine.  A docking tool whose answer depends on which compiler target it was
built with cannot be used for the ensemble comparisons this project depends on,
where the whole point is attributing a difference to the change under test.

So: **A**, and the closure is why the work looks large.  The kernel needs
`simulate`, and `simulate` needs `transopt`, `nestedsampling`, `metropolis`,
`ADenergyNoClash`, `scoreSideChainNoClash`, `gridenergy`, `copybetween`,
`build_peptide_from_sequence`, `casttriplet` — most of the engine.  That is not
a reason to prefer B; it is the size of the job.

### Done so far

`gridenergy`, `getindex`, `clash_query`, `clash_scan`, `casttriplet` and
`copybetween` are in headers.  `ADenergyNoClash` is next and is the awkward one:
349 lines, and it reaches `gridmap_initialise`, which is setup code a device
call should not be able to reach at all.

## What to measure with what

A list of the instruments used on this port, what each one actually answers, and
the traps each has.  Kept because the wrong instrument gave a wrong answer more
than once here, and the cost of that was days.

### CPU: where the time goes

**Intel Advisor**, from `/opt/hpc4you/apps/intel/`.  `perf` is not reliably
present on these nodes; Advisor is, and it attributes rather than just counts.

```sh
source /opt/hpc4you/apps/intel/oneapi/setvars.sh    # wrap in set +u / set -u
advisor --collect survey -project-dir adv_x -- ./adcp_Linux-x86_64 <args>
advisor --report=survey --format=text --report-output=adv_x/report.txt \
        -project-dir adv_x
```

Survey answers: which functions dominate self time, and which loops the compiler
vectorised and with what instruction set.  It is what showed `clash_soa_query`
at 7.5% of runtime after the AVX2 rewrite, and `gridenergy`'s map reads as the
largest single cost.

For cache behaviour specifically, Survey is not enough — it reports time, not
misses.  Use the memory-level collections (`--collect uarch`, or Roofline
`--collect roofline`) when the question is whether a loop is missing in L1, L2
or LLC.  That distinction is what decides whether a layout change is worth
anything: an L1 miss costs a few cycles and a layout that fixes it buys little,
while an LLC miss costs hundreds and the same change buys a lot.

Two traps, both hit: `--search-dir all:r` fails with "Cannot find search
directory" (omit it), and `--report-output=-` is not supported (write a file).
`source setvars.sh` also aborts silently under `set -u`, because Intel's script
references unset variables — bracket it with `set +u` / `set -u`.

### GPU: how long each part takes

The engine prints its own breakdown, and it is the most useful number on the
device side:

```
SYCL report: 451987 calls, kernel 9.8 s, data movement 5.7 s
```

Kernel versus transfer, and the call count, per run.  This is what separated
"the kernel is slow" from "the transfers are slow" — they needed opposite fixes
— and the call count doubles as a trajectory check: if two builds disagree on
it, they are not computing the same thing.

### GPU: whether the hardware is actually busy

`nvidia-smi dmon`, run inside the job:

```sh
nvidia-smi dmon -s pucvmte -o T > nvdmon_job-$SLURM_JOB_ID.log &
# ... work ...
exit 0        # explicit, so dmon does not outlive the work
```

**It samples once per second by default, so it is only meaningful for jobs that
run for tens of seconds.**  Both attempts here were jobs whose GPU work lasted
tens of milliseconds, and the logs came back at 0% utilisation and 25 W — the
idle values — which says nothing about the phases that mattered.

Also worth knowing: on this workload `nvidia-smi`'s utilisation number reads
**backwards**.  It reports residency, not efficiency, so a kernel with three
warps stalled on memory looks busier than one with twenty-eight that finishes in
half the time.  The slow builds showed higher utilisation than the fast one.

### GPU: ceilings, which no profiler gives directly

The limits that decided this port are not reported by any tool; they were
measured with purpose-built kernels, all of which are short and cheap:

| question | kernel | what it found |
|---|---|---|
| how many chain-shaped groups run at once | 891-item groups, scattered reads, sweep N | flat to N=32, then linear: 32 |
| is that a concurrency or a throughput limit | same shape, correct instruction/memory mix | 32, and it is memory traffic that sets it |
| how much does the grid layout cost | same reads scattered vs in 2x2x2 blocks | 1.4-2.7x, and 64 groups instead of 32 |

**Sweep N and look for where the total time stops being flat.**  That endpoint is
the concurrency.  The per-group time cannot show this: it is `T_group / G` in
both regimes and looks constant either way.  Getting that wrong here produced a
confident "2048 groups at once" that was pure artefact.

**Match the instruction/memory mix, or the answer is about a different kernel.**
The first attempt used a tight read loop, saturated the memory system with 32
groups, and said nothing about a kernel that is nowhere near that ceiling.

## Track B: what transopt is actually doing, and how much of it is redundant

Reading the loop rather than instrumenting it turned out to be the productive
part, so it is recorded here.

`transopt` is a **rigid-body translation search**.  Each trial shifts the whole
chain by a small vector and then re-scores every residue:

```c
for (step = 0; step < maxStep; step++) {          /* maxStep = 10 */
    if (noImprovStep >= maxNoImprovStep) break;    /* 3 */
    for (i = 0; i < 3; i++) {
        movement[i] = (step == 0) ? 0 : (step == 1) ? random : unchanged;
        for (j = 1; j < chain->NAA; j++)          /* every atom of every residue */
            chaint->aat[j].n[i] += movement[i];   /* ... and ca, c, o, cb, g, g2, h */
    }
    ADenergyNoClash(currADEnergy, 1, chain->NAA - 1, chain, chaint, ...);
    ...
}
```

One trial is one `ADenergyNoClash` call, which is one `scoreSideChainNoClash`
call per residue.  At 45 calls per MC step for a 7-mer that is about 7.5 trials
of 6 residues.

### What a translation leaves unchanged

| term | under a rigid translation |
|---|---|
| side-chain internal energy | **unchanged** |
| residue-residue interactions | **unchanged** |
| **clash test** | **unchanged** -- all atoms move together, so every pair distance is identical |
| grid interaction | changes |

The clash test is the single largest item in the profile at **21.4%**, and it is
being recomputed on every trial to get an answer that cannot have changed.  The
side-chain geometry is likewise recomputed.  Only the grid interpolation, at
18.6%, genuinely has to be redone.

So up to about 80% of a translation trial is recomputation of translation-
invariant quantities.  That is the largest algorithmic headroom found anywhere
in this investigation, and it is much larger than anything the GPU work offered.

### Why it is not done

Two reasons, both about cost rather than difficulty.

**It is Track B, not Track A.**  The terms are translation-invariant
analytically, but recomputing them from translated coordinates does not produce
the same floating-point rounding.  The result would differ in the last bits, so
`make check` cannot validate it and the ensemble method has to: 30 to 40 pools
per arm at roughly 2-3 hours each, per candidate change.  That is affordable
once, not for a sequence of experiments.

**The prize is not yet measured.**  The reasoning above says the work is
redundant; it does not say what fraction of it survives the v2 rotamer pruning
already in place, nor whether the rotamer argmax genuinely stays put under a
small translation (it need not -- the grid interaction does change, so a
different rotamer could win).  A counter in `scoreSideChainNoClash` would settle
it in one run.  Four attempts at instrumenting it are recorded below as a
caution, not as a result.

### The instrumentation that did not report

A counter incremented at the top of `scoreSideChainNoClash` and at the head of
its rotamer loop, with `atexit(g_rot_report)` in `main` and an unconditional
print, produced no output across four builds.  The symbols were present in the
binary, the patch points were in the source, and the engine exited normally
printing its usual "Bye-bye!" -- so the report simply was not reached.  That was
not chased further because the reading above already gives the answer to the
question that mattered, and the counters were reverted rather than left in the
tree.

If someone does pick this up: start by checking whether `main` is the main that
runs, since a normal exit that skips an `atexit` handler suggests the process
doing the work is not the one that registered it.

### What the counters eventually said

Two numbers, from a run of 2,000 steps on 3NJG:

```
ROTSTAT noClash: calls=40210  rotamers=3403985 (84.7/call)
        clash:   calls=15388
```

**27.8 scoring calls per MC step** -- 20.1 without the clash-aware variant and 7.7
with it -- and **84.7 rotamer iterations per call**, which is essentially the
whole library each time.

That second number is not the one wanted.  The counter sits at the top of the
rotamer loop, so it counts iterations, and the v2 pruning does not remove
iterations: it skips the *work* inside them by bounding what a rotamer could
score.  So 84.7 says the loop always runs the full library and says nothing
about how much of it is being scored, which is the quantity that decides whether
a warm start would pay.

To answer that, the counter has to go *after* the pruning test, counting
rotamers that were actually scored rather than visited.  That is one more build
and one more run.

What the numbers already establish is the shape of the cost: about 28 calls a
step, each walking a full rotamer library.  That is where an MC step's time goes
and why the per-step memory traffic is what it is.

### Why the instrumentation took five attempts

Both failures are worth recording because neither announced itself.

**The first patch landed inside a comment.**  The function contains a
commented-out rotamer loop before the real one, and the pattern that found "the
first `for` in the body" found that one.  The counter sat in dead code and read
zero, which looks exactly like "the function is never called".  Counters that
read zero are ambiguous between not running and not being reachable; print
something unconditional alongside them.

**The binary being run was not the binary being built.**  The patch was applied
and compiled on wsl2, and the run was executed on the cluster, where an older
`adcp_Linux-x86_64` still sat.  Four attempts produced no output for that
reason, and the `atexit` handler was blamed, then a missing `main`, then a
skipped exit path -- none of which was the problem.  The giveaway was there all
along: the two binaries were different sizes.

This is the same failure as the `*.h *.c` sync that cost a day earlier in this
port.  **A build or a measurement that succeeds against the wrong input is the
recurring trap here**, and the defence is the same both times: state what you
read, and compare it, before believing a number.

### The warm start, tried and rejected

With the counters working, the numbers were:

```
calls=40210  rotamers=3373209 (83.9/call)
atoms_visited=27550143  atoms_scored=18061501  ->  65.6% scored
```

So the v2 bound is doing real work -- it skips **34.4%** of the atom-level
scoring, which is the 1.23x measured earlier -- while the loop still walks the
whole library every time, at 8.2 atoms per rotamer.

That looked like an opening.  `bestScore` starts at 99999.0 and the bound prunes
against it, so whichever rotamers come first are scored with no useful bound at
all, and the loop walks the library in index order.  Trying `a->SCRot` first
should make `bestScore` realistic immediately and tighten every later bound.

**It is worth 1.8%, which is nothing.**

```
ref :  6857  6742  6801  steps/s
warm:  6853  6931  6993  steps/s
```

**And it is not bit-identical.**  A 5,000-step run matched the reference exactly,
atom for atom and energy for energy; the 50,000-step check did not.  Divergence
between those two points is the signature of tie-breaking: `if (score <
bestScore)` keeps the first of two equal scores, so reordering changes which
rotamer wins when they tie, and the chain then walks a slightly different path.

The reason the reordering buys nothing is that the bound is a **global** one.
`suffix[]` is computed once before the loop from whole-map minima, so it does
not depend on `bestScore` at all -- and any single rotamer scored gives a
realistic `bestScore` for everything after it.  Which rotamer goes first barely
matters.  The opening was not there.

### What is left in Track B

The one candidate that survives is the one the profile pointed at: **about 80%
of a `transopt` trial recomputes quantities a rigid translation cannot change**
-- the clash test at 21.4% and the side-chain geometry -- while only the grid
interpolation, at 18.6%, genuinely differs.  That is a much larger prize than
anything tried here, it is a real change rather than a reordering, and it needs
the ensemble method to validate because the rounding differs.

It has not been attempted.  The two cheap things that could have been done
instead are now both done and both negative: the GPU path is closed on
measurement, and the rotamer ordering is worth 1.8%.  What remains is the one
change big enough to be worth 30 to 40 pools per arm.

### The candidate, measured

Three measurements, 2026-10-15, all on the native build and reproducible from the
recipes in `scripts/analysis/`.

**The prize, by two independent methods.**  `-DNO_TRANSOPT` against the normal
build, 500,000 steps of the check case on node17: 29 s against 52 s, 17,241
against 9,615 steps/s -- **transopt is 44% of runtime**, and removing it entirely
is 1.79x.  Advisor's survey of the same run agrees: `[loop in transopt]` 23.4 s
of 52.7 s, with `scoreSideChainNoClash`'s loops carrying 20.4 s of self time
(39%).  The 72% in the NO_TRANSOPT comment is "at the paper's goodEnergyDiff";
production is 5.0 (main.c:620), and that comment records why lowering it is not
an option (3UPV top-1 DockQ 0.905 -> 0.230).

Note also that the 21.4% and 18.6% above are shares **of a trial**, not of total
runtime.  Read as shares of the total they would sum to 40%, consume the whole
44% transopt has, and leave nothing for the side-chain geometry the 80% needs.

So the first-order prize is 44% x 80% ~ **35% of runtime, about 1.5x**, on this
case at production parameters.

**The risk, measured on five real poses.**  The candidate is Track B because
recomputing from translated coordinates rounds differently, and that is
confirmed: 25 to 44% of pair d2 values change, by up to 8,388 ULP.  The size,
though, is 1e-13 to 7e-12 relative -- seven orders below level 1a's ~1e-6 -- and
the *discrete* part does not move: across five poses (the check case's and four
pool seeds), 145,000 pairs inside +-0.5 of the CLASH_R2 cutoff and 45 million
comparisons, over translations of 0.05 to 3.0 A, **zero clash decisions
flipped**.  At this error the expected number of flips is ~1e-8, so that is
structural rather than a small sample.  `scripts/analysis/trackb_rounding_probe.py`
is the probe.

What this does *not* cover: the other half of the hoist caches accumulated
energies and rotamer transform matrices.  The mechanism and the magnitude are the
same, but they were not measured bit for bit here; levels 1 to 3 of
`docs/precision-protocol.md` are what would cover them.

**What is still unknown.**  The 35% is an upper bound: a cache has a lookup cost,
and the geometry is recomputed per trial for a reason.  The decisive number is a
prototype's engine-reported seconds (`scripts/analysis/engine_seconds.sh`).  Only
if that is worth having does the 30-pool licence follow.

### transopt's first iteration is not the free lunch it looks like

At step 0 `movement` is set to 0.0 on all three axes, so the chain is not moved,
`ADenergyNoClash` re-scores a chain that has not changed, and the rejection
branch undoes a translation of zero.  It looks like one wasted scoring round out
of the roughly 7.5 a `transopt` call makes, and one wasted slot of the
three-step no-improvement budget.

Removing it makes `make check` fail, and the reason is worth recording.

`extE` is read from `chain->Erg(0, 0)` before the loop; `currExtE` is recomputed
from `ADenergyNoClash`.  Those two do not agree to the last bit, so with the
chain unmoved `currExtE < extE` can still be true, and step 0 then **accepts**:

```c
extE = currExtE;
noImprovStep = 0;                                    /* reset, not incremented */
movement[i] = 0.2 * adcp_rand(chain) / RAND_MAX - 0.1;   /* a new direction */
```

So step 0 is a re-evaluation that fires on rounding, and the version that
skipped it while keeping three draws and incrementing the counter took a
different path immediately.

Two things follow.  It is not an optimisation available for free, and the search
is partly driven by a discrepancy between two ways of computing the same energy
-- `chain->Erg(0,0)` against a fresh summation -- which is worth knowing before
touching anything near it.  If those two were made to agree, step 0 would become
the free lunch it looks like, and `make check` would be the test of whether they
do.

Reverted.  `make check` passes with the same golden hash.

## Untuned defaults, and what is left on the GPU path

The work-group size had never been set.  `parallel_for(range)` leaves it to the
runtime, and the runtime's choice was **17% off**: 1234 steps/s against 1446 at
one warp per group, the kernel falling from 10.0 s to 7.6 s.  The work items are
independent, so nothing but the default stood in the way.

That is worth generalising: **the execution configuration is part of the code,
and leaving it to the runtime is a decision that has not been measured.**  Two
more places in this file are in the same state.

**The reduction kernel is still `parallel_for(range<1>(nbRot))`** -- 81 work
items, launched the same way the scoring kernel was before the sweep.  It is
much smaller than the scoring kernel so the prize is smaller, but it has not
been tried and the same measurement applies.

**The queue is `in_order`.**  Everything submitted waits for everything before
it.  With 451,987 calls, each a transfer in, a kernel, and a transfer out, that
is a lot of serialisation -- but it may be unavoidable, because the dependency
is real: a call's scoring needs the chain state the previous call produced, so
consecutive calls cannot overlap.  Worth checking rather than assuming, but the
algorithm's shape argues against a win here.

The measured split is `kernel 7.6 s, data movement 5.7 s` for 451,987 calls,
which is 16.8 us and 12.6 us per call.  The transferred payload is about 21 KB
per call, which at 25 GB/s takes under a microsecond, so **the 12.6 us is
runtime submission cost, not bandwidth** -- the same conclusion the packing
change reached when it cut seven submissions to two for a 1.21x.  There are two
submissions left per call, so the remaining headroom there is small.

### What that leaves, in order of size

| | measured on the GPU | status |
|---|---|---|
| Grid layout as 2x2x2 blocks | 1.4-2.7x, and 64 concurrent chains instead of 32 | measured, not implemented |
| Work-group size, one warp per group | **1.17x** | done |
| Reduction kernel's work-group size | untried, small | open |
| `in_order` queue | untried, and the dependency chain argues against it | open |

Even taking all of them, the arithmetic does not change: the memory system feeds
32 to 64 of these chains, which is 0.39 to 0.78 of a 40-core node.  The
execution configuration was worth finding and is worth 1.17x, but it does not
move that conclusion.

### The reduction kernel's work-group size: no difference

Tried, for the same reason the scoring kernel's was tried -- same untested
default, same launch form.

```
baseline (runtime)   1442 steps/s   kernel 7.7 s
local = 32           1442            7.6 s
local = 64           1451            7.6 s
```

Nothing.  The difference between the two kernels is the size of the work: 891
independent items pinned into one group cost 17%, while 81 items were already
being placed sensibly by the runtime, so there was nothing to recover.  One warp
per group is not a general rule, it is what this particular kernel wanted.

That closes the untuned-defaults line: one real win, one nil.

## The per-call cost is almost entirely fixed, and what that decides

An attempt to price device-side pruning produced a number that matters far more
than the pruning did.

The host's v2 pruning exits the atom loop partway through, skipping 34.4% of
atom visits.  A flat kernel cannot do that, one work item seeing one atom of one
rotamer, so the plan was to cap the atom index and measure what the skipping
would be worth.  The first attempt tried to read the cap from a device-side
static, which fails in ptxas; the cap has to be read on the host and captured by
value.

With that fixed, the result:

| atoms per rotamer | steps/s | calls | kernel | us per call |
|---|---:|---:|---:|---:|
| 11 (all) | 1448 | 451,987 | 7.6 s | 17.0 |
| 9 | 804 | 823,626 | 13.9 s | 16.9 |
| 7 | 1194 | 546,731 | 9.3 s | 17.0 |
| 5 | 365 | 1,892,293 | 30.1 s | 15.9 |

**The measurement is invalid as a price for pruning**, because corrupting the
score changes the workload: the chain stops converging, `transopt` keeps
iterating, and the call count rises from 452k to 1.9M.  Total time is not
comparable across those rows.

**But the last column is comparable, and it is the important one.** Cutting the
atoms per rotamer from eleven to seven removes 36% of the work and changes the
per-call kernel time not at all; cutting to five removes 55% and buys 6%.
Solving those two: a fixed cost of about 15 us per call and a work-dependent
part of about 2 us.

```
452k calls x 15 us  =  6.8 s   of the 7.6 s kernel time   (88%)
452k calls x 12.6 us =  5.7 s   of data movement          (all of it, per call)
```

**So 93% of what a call costs is overhead** -- launch, synchronisation,
submission -- and 7% is the arithmetic and the map reads it exists to do.

### What that kills

**Device-side pruning is not worth building.**  It saves work, and work is 2 us
of a 30 us call.  Skipping the host's 34.4% on the device would be worth well
under 3%.  The chunked-cooperative and hierarchical-bound designs sketched
earlier are all aimed at the wrong 7%.

### What that revives

**Moving the chain on device is the only thing that touches the 93%.**  It
replaces 452k submissions with one, and the argument against it was built on
per-chain step rates that are themselves dominated by those 452k submissions.

The earlier arithmetic ran: one chain measures 1446 steps/s, 32 to 64 chains fit,
therefore 0.39 to 0.78 of a 40-core node.  Every term of that is a measurement of
the overhead, not of the work.

Corrected, and bounded above by the memory system rather than by anything else:

```
one chain-step = 20 calls x 891 lanes x 24 reads = 427,680 reads
measured scattered-read ceiling                 = 79 G reads/s
therefore the GPU can sustain                   = 184,700 chain-steps/s
a 40-core node                                  =  83,200 steps/s
                                                =  2.2x a node
```

and bounded below by the concurrency that was actually measured, 32 to 64 chains
at the per-chain rate this machine achieves once a call is not paying overhead:

```
32-64 chains x 1,000-3,000 steps/s  =  32,000 to 190,000 steps/s
                                    =  0.4x to 2.3x a node
```

So the honest range is **roughly 1x to 2x a node**, not 0.4 to 0.8.  And that
excludes the part the screenshot showed: **every GPU process holds a CPU core at
99.8% while it busy-waits for its kernels.**  A node with 40 cores can therefore
run 40 such processes and no more, and those cores are gone.  With the chain
resident the host is idle, so the process count stops being limited by cores and
the same node can run its CPU dockings as well.

That is the axis that was missed: not steps per second per chain, but **cores
consumed per chain**, which the same measurement measures and which the fix
removes.
