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
| HEAD | check it: `git log --oneline -3`.  A1 is under way, so engine-code commits sit above `dd88971`; the anchor that must not move is the golden hash below, never a commit name. |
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

## 4. The servers: the operating manual

```
mac ──ssh──> wsl2 (154.44.25.21:6000, DESKTOP-1D9QDE1) ──ssh──> master (10.236.56.49) ──sbatch──> nodes
              user jh-li, the repo of record                    user jhli, /home is 30T at 90%
```

**Getting there.**  `ssh wsl2`, then from wsl2 `ssh -i $HOME/.ssh/jhli-private.key
master`.  Plain `ssh master` answers "Permission denied (publickey)" even though
the server accepts the key -- use the `-i` form.  Both hops want
`-o ControlMaster=no -o ControlPath=none` from the mac.  **The compute nodes are
not reachable from an agent session at all** (no key, no agent): only a human can
ssh to a node, so any job has to go through Slurm, and anything that needs a
login shell on a node has to be asked of the user.

**Do not edit on master.**  The repo of record is `wsl2:~/MetaNovas/ADCP-vibe`;
master is a copy.  Use the sync:

```sh
./adcp_sync.sh full      # mac -> wsl2 -> master, then verifies every file on both
./rsh.sh master <script> # one-shot script on master, output prefixed [host: master]
./rsh.sh wsl2  <script>  # ... or on wsl2
```

`full` **refuses while Slurm has jobs in the queue**, because the jobs execute
scripts out of that tree and overwriting them mid-run has cost a pool batch.  It
also retries transient read errors (this link drops) and fails loudly if the
trees differ.  Authoring a script on master directly is how stale copies happen.

**Slurm.**  It is at `/usr/local/slurm/bin` and not on PATH
(`sbatch`, `squeue`, `sacct`, `scontrol`, `sinfo`).  **Use `sbatch`, never
`srun`**: an `srun` backgrounded inside an ssh session dies with the session.
Request what a node actually has:

| where | recipe |
|---|---|
| node01-10 (32 cores, `--exclusive` refused) | `--nodes=1 --ntasks-per-node=32 --cpus-per-task=1` |
| node13-16 (48 cores / 96 threads, ~3x slower per core) | `--ntasks-per-node=48` |
| node17-24 (20 cores / 40 threads, fast) | `--ntasks-per-node=20` |
| GPU, `gworkq` | `-w node-ada89x1-02 --gres=gpu:1 --exclusive --mem=0 --cpus-per-task=32` |

**A 32-CPU exclusive node can still give the batch step 24 CPUs.**  `nproc` then
reads 24 while the cgroup allows 0-31, so the mask is the limit, not the
allocation; `taskset -pc 0-31 $$` inside the script widens it and the children
inherit it.  The pools report `nproc=32`, which is the proof it works.

**GPU jobs, the three things that fail silently.**  First, `ADCP_SYCL_DEVICE=gpu`
is **mandatory**: `pick_device()` defaults to the CPU, and without it the kernels
run sequentially on the host while the engine still reports plausible kernel
times -- an afternoon of "GPU" numbers were CPU numbers before this was noticed.
Assert the device line in every job.  Second, **MPS is not started by default**
and must be started inside the job, with its pipe directory on a **local**
filesystem:

```sh
export CUDA_MPS_PIPE_DIRECTORY=/tmp/nvidia-mps_${SLURM_JOB_ID}
export CUDA_MPS_LOG_DIRECTORY=/tmp/nvidia-log_${SLURM_JOB_ID}
mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
/usr/bin/nvidia-cuda-mps-control -d        # from the driver, GPU nodes only
[ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] || exit 1   # readiness is the SOCKET
```

Readiness is the **control socket**, not `pgrep nvidia-cuda-mps-server`: the
server starts lazily with the first client, so checking for it declares success a
failure.  Under the NFS home MPS fails silently and everything afterwards is
timesliced.  Third, **the build target**: `acpp --acpp-targets=cuda:sm_89` for the
4090 and 4080 SUPER, `cuda:sm_70` for the Titan V, and check that the object was
really rebuilt (`scripts/sycl/acpp_build.sh` stamps the source hash and reports
reuse; a stale object looks exactly like a successful build).

**Where things are, on master** unless said otherwise:

| | |
|---|---|
| pool inputs | `~/MetaNovas/adcp-stat3/20x1000000_<seed>/` (pdb, maps, `constrains`, `transpoints` -- the last is generated from the `.trg`) |
| the stored baseline | the same directory, 30 seed bases 700000-990000 in the docs |
| per-arm suites | `~/MetaNovas/suites/<arm>/bin/adcp_Linux-x86_64` -- one suite per engine, because the wrapper hardcodes its own path |
| device arms | `~/MetaNovas/bench_aot/<label>/adcp_<label>` |
| measurements | `~/MetaNovas/scripts/*.slurm`, outputs `~/MetaNovas/*.out`, per-process logs beside them |
| instruments | `~/MetaNovas/ADCP-vibe/scripts/analysis/` -- 40 scripts, in the repo, so they sync |

**Costs, so nobody spends the user's machine time by accident.**  A pool is 20
replicas x 1M steps: about 300 s of a CPU node, 67,000 steps/s of useful work.
On the GPU a process costs **404 MB** of VRAM and a full CPU core at 99%
busy-waiting, so a card holds about 48 of them and 32 of them reach 37,672
steps/s -- 0.56x a CPU node (section 3).  Single-process probes cost seconds;
pool runs cost node-hours.  **Prefer a probe over a pool**, and check the engine's
fingerprint in the log head before trusting any pool result.

**The contract with `runADCP.py`, which is never edited.**  One process writes one
`pl_N.pdb` and prints exactly one line starting `best target energy` with the
energy as the fourth token, then exits 0.  The engine's other output goes to the
same file through `> job_N.out 2>&1`, so extra lines are harmless as long as they
never start with those three words.  Anything that changes this -- K replicas in
one process, for instance -- has to decide what a process reports (the best of
its K) and what the pool's replica count becomes (processes x K).

**Toolchain.**  `~/.conda/envs/acpp-env` (AdaptiveCpp), `~/.conda/envs/openmm-env`
(python, numpy, DockQ), `nsys`/`ncu` in `/opt/hpc4you/apps/cuda-12.4.0/bin`, the
site's `enable_*.sh` under `/opt/hpc4you/scripts`.  Building needs
`--gcc-toolchain=/usr` (conda's GCC 16 headers defeat clang 16) and a CUDA toolkit
it knows (11.8 at `/opt/hpc4you/apps/cuda-11.8.0`).  Intel Advisor is at
`/opt/hpc4you/apps/intel/oneapi/advisor/2023.2.0/bin64/advisor`; `perf` is not
reliably present; `setvars.sh` aborts under `set -u`.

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

**Never place runtime scripts or scratch files in /tmp across machines.**  /tmp is
node-local and is not on the NFS home: a script staged in /tmp on the login node
does not exist on the compute nodes, and a diagnostic that lives only in /tmp is
lost when the job ends and cannot be archived.  Runtime scripts belong in the
repository (`scripts/sycl/`), staged data in `$HOME` (which is shared).

**A change must be compiled and smoke-tested where it was made, before it is
pushed anywhere.**  The device arm was rebuilt on master from a tree that had
drifted from wsl2 (two headers were never pushed), and three device runs were
spent diagnosing a binary that did not exist on the machine that gated it.
`scripts/sycl/a1_push_build.sh` (or `a1_fastbuild.sh` for iterating) pushes, then
verifies every file of both trees with md5, and only then builds.  The verification
runs *after* the push, so a failure stops the chain before anything is built.

**Build switches that define an arm must be written down with the binary.**  The
Track-B device arm is built with seven `-D` switches (RAMA/AMP/AXIS/VDW/HYDRO/
SIDECHAIN/ERG_RESTORE, see `docs/precision-protocol.md` section 2 and
`/tmp/buildclamp.sh` on master).  Rewriting the build script from memory dropped
one, and a run was spent on an arm that silently lacked a guard.  The switches are
part of the arm's identity, like the engine md5.

**Async device errors are invisible without an async_handler.**  A kernel that
faults at launch does not fail the host: `queue::wait()` does not rethrow
asynchronous exceptions, the launcher prints rc=0, and the GPU sits idle while the
run "completes".  The A1 queue is therefore created with an async_handler and the
kernel is followed by `wait_and_throw()` (see `dev_queue()` in sycl_score.cpp).
Any new SYCL submission that matters must do the same.

## 6. What is next: the MC loop inside one kernel

Everything in section 3's GPU part points the same way.  The ceilings are charged
per process and per launch, so the fix is a single kernel that holds the sampling
loop and never returns to the host: K chains become K work-groups of one launch,
one context carries them all, and the dispatch is paid once per chain rather than
once per energy call.  The design, the four phases and the gate each one has to
pass are in `docs/device-resident-loop.md`; in short:

| phase | what | outcome |
|---|---|---|
| **A0** | the stepping loop becomes a function with an explicit interface | **done**: `adcp_mc_loop`, `efcd981`, golden hash unmoved |
| **A1** | that function compiled for the device, whole chain in one kernel, RNG draws from a host-filled buffer | **built and running** (`adcp_mc_run_device`, 2026-10-15).  Not byte-identical, and the gate written here was unachievable -- see below |
| **A2** | K chains as K work-groups of one launch | not attempted |
| **B** | the RNG on the device -- this changes the science | not attempted; the arm tooling is ready (`scripts/analysis/install_suite_arm.sh`, `submit_a1_pools.sh`) |

**A1's gate was wrong, and measuring said so.**  The device's `sin/cos/exp/atan2`
are libdevice's and the host's are glibc's; they differ in the last place for
15.8%, 15.7%, 6.2% and 27.9% of 200 000 inputs (`scripts/sycl/test_math.sh`).  The
energy path uses only `+ - * /` and `sqrt` and agrees exactly -- totE and extE for
the same chain match to the last digit -- but the move path draws through
`sin_cos`, `atan2` and `exp`, so one ULP flips an accept/reject and the
trajectories separate.  Byte identity is available for the energy and not for the
sampling, which is exactly the split section 2 draws between the tracks.

**And the kernel found five engine fragilities**, invisible on the host because
its trajectory misses them.  `RAND_MAX` was **0 in the device translation unit**
(so `discrete = 2.0 / RAND_MAX` and every `adcp_rand(chain) / RAND_MAX` in the
machinery were inf, which silently invalidated every device number taken before
it), and `ramabias`'s table index (32580 of 32400), the amplitude clamp (negative
direction only), `normalize`'s zero-length axis, `vdw_lj`'s `Rmin2/dis2` and
`hydrophobic_low`'s zero cutoff range are all undefined.  Each is now behind a
build switch (`ADCP_RAMA_CLAMP`, `ADCP_AMP_CLAMP`, `ADCP_AXIS_GUARD`,
`ADCP_VDW_GUARD`, `ADCP_HYDRO_GUARD`) so a control arm stays byte-identical to the
stored baseline, and each guard revealed the next.

**The number that is still missing.**  On a quiet card, single process: the host
loop 2 000 steps/s, the device loop 625.  At the pool shape the comparison needs
MPS (section 4), and the twenty-process jobs run for this did not start it -- so
their aggregates are timesliced and say nothing about a node.  The bar is section
3's own measurement of the host path with MPS: 37 672 steps/s aggregate, **0.56x a
CPU node**.  The device loop's pool-shape figure is therefore **open**, and
measuring it with MPS is the first thing a session that resumes this should do;
the guards are already written.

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

Read three things: this file (**section 4 is the operating manual**),
`docs/device-resident-loop.md`, and the last ten
commits.  Nothing else in the history is needed -- that is the point of the
commit messages.

**State.**  A1 is **built and stopped** (2026-10-15).  `adcp_mc_run_device()` runs
the whole MC loop in one device launch; the USM mirror, the host-filled RNG buffer
and the diagnostics are in `sycl_score.cpp`.  `docs/device-resident-loop.md`
carries the eight device faults it took to get it running at all, the
transcendental measurement that makes byte identity impossible on the move path,
the five engine fragilities it exposed with the build switches that guard them,
and the throughput question that is still open.  The line stopped on the
robustness cost -- each guard revealed the next -- and **not** on speed: its
pool-shape number needs MPS and nobody has run it.  Tree clean, `make check` green with
`a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f` -- that hash is
the anchor, not any commit name: **check it, do not read one here** (`git log
--oneline -3`).  Three gates are needed now: `make check` (host), `sh
scripts/sycl/devcheck.sh` (C++ with ADCP_DEVICE, seconds), and
`scripts/sycl/devgate.sh` on master (the real sm_89 compile) -- `make check` cannot
see a header the device pass compiles, which is how A1 step 1 broke sm_89 with the
gate green.  Note also that the device path is **not** byte-identical to the host
on make check's case: ATOM records and counters match, 7 of 2287 lines differ in
`extE`'s last digit, and the pre-A1 tree behaves the same -- so A1's gate is
"same trajectory, same counters, energies within 1 ULP", as phase A1 now states.
The three copies agree.  `adcp_sync.sh` and `rsh.sh` are **Mac-side**
scripts and do not exist on wsl2: run them from the Mac workspace root, one level
above the repo copy.  `./adcp_sync.sh full` pushes mac -> wsl2 -> master, verifies
every file on both trees, and refuses while Slurm has jobs in the queue (section 4).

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
