# A precision policy for ADCP, and the calibration that would license it

A proposal, for review before any of it is built.  It exists because the GPU
port has run out of room that does not change the numbers: the cooperative and
chain kernels are fp64 bound (measured 2.4 of an AD102 SM's 2 fp64 ops/cycle),
the same kernel is 1.9x faster on a card with real fp64, and the remaining
wins -- float maps, float geometry, float staging -- are all precision changes.

The reason they need a policy rather than a patch is the current contract:

> **The SYCL build must be bit-identical to the native build bit for bit.**

That is what chose "move the code into headers" over `SYCL_EXTERNAL` +
`generic` (docs/device-chain.md), and it is what `make check` enforces.  It is
also what forbids the two things every GPU port reaches for first: `atomicAdd`
force/score accumulation, and reordering a reduction to suit the hardware.
Both change the last bits by construction.

## 1. What GROMACS does, since it is the closest precedent

GROMACS has shipped MD on GPUs, including SYCL, for years, with float state
vectors.  Its policy, from `docs/reference-manual/definitions.rst`:

* mixed precision stores **all state vectors -- coordinates, velocities, forces
  -- in single precision**, and keeps double only for *critical variables*, the
  virial being the example: "a sum over all forces in the system, which have
  varying signs";
* accuracy is stated in **decimals of the observable**: "the energies in mixed
  precision are accurate up to the last decimal, the last one or two decimals of
  the forces are non-significant";
* **trajectories are expected to diverge**: "MD is chaotic ... the divergence is
  faster in mixed precision than in double precision", and the reproducible
  object is the *observable*, not the trajectory
  (`docs/user-guide/managing-simulations.rst`: "all the important observables
  ... are reproducible.  Each individual trajectory is not reproducible");
* bit-reproducibility is a **mode**, not the contract: `gmx mdrun -reprod`
  removes every source it can, and the docs name the only users who need it --
  developers debugging, and hunting a rare event;
* double is required for a **short, named list**: normal mode analysis,
  minimization and Hessians, long-term energy conservation in large systems;
* the SYCL kernels contain **no `GMX_DOUBLE` handling at all**: the non-bonded
  kernel is float, full stop, and `Float3` is `gmx::RVec`.

One more line is worth stealing: they avoided double "by paying attention to
summation order or reorganization of mathematical expressions" -- i.e. they
bought accuracy with *reordering*, the very thing ADCP's contract forbids.

The structural difference to be honest about: GROMACS accumulates forces with
`atomicAdd` and does not require a deterministic order.  ADCP's ordered float
sum per rotamer does, and that is the real reason this port is harder than
theirs -- not the precision itself.

## 2. The proposed policy

Two tiers, both enforced by something that exists.

**Tier 1, the default: observable-equivalent.**  The device may use single
precision for storage and for the leaf arithmetic.  What is guaranteed is:

* same binary + same hardware + same inputs + same seed = same result
  (GROMACS's `-reprod` scope, and what `make check` already gives per build);
* the *observables* of section 4 stay within their stated bounds of the fp64
  reference;
* `make check`'s golden hash is **not** a Tier 1 test.  It stops being the
  contract for the SYCL build, and becomes the Tier 2 test.

**Tier 2, the precision mode: bit-identical.**  A build flag keeps the present
fp64 path, bit-identical to the native engine, and is what `make check`,
debugging, and any single-run attribution use.  Ensemble work is done in Tier 1,
because that is where the answer lives.

This is GROMACS's split, with the twist that ADCP already has the fp64 path
written and tested, so Tier 2 costs nothing to keep.

## 3. The surface: what goes float, what stays double

From docs/fp-precision-survey.md, with the measuring done.  Ordered by what it
is worth on the device.

| # | what | now | proposed | why |
|---|---|---|---|---|
| 1a | the 9 grid maps: storage and the 24 reads per atom | `double`, 17.3 MB | `float`, 8.6 MB | the file is ASCII with 3-4 significant digits (measured: 5-6 characters per value); halves the L2 footprint, which is what bounds the number of resident chains |
| 1b | the interpolation's accumulation | `double` | `float` | same data; the sum of 8 corners x 3 tables carries ~1e-7 relative against a 1e-3 quantisation |
| 2a | `vec3` / `AA` atom coordinates, `Chain.xaa` | `double` | `float` | the coordinates come from PDB at 1e-3 A; `AA` goes 232 -> ~124 bytes |
| 2b | rotations, dihedrals, the geometry helpers | `double` | `float` | feeds every decision, so it is the riskiest single item; 1e-6 A error at 10 A coordinates |
| 3 | the transform and `tc` staging: float inputs, double intermediate, float result | mixed | `float` | currently the worst of both: it pays fp64 rates for a float result |
| 4 | rotamer library coordinates and charges | `double` | `float` | 3 decimals in the source (measured: `0.138`, `-6.424`, `0.241`) |

**Stays double, and this list is the point of writing it down:**

| what | why |
|---|---|
| the per-residue energies and `ΔE` that enter the Metropolis test | the one place with cancellation: totals of order 1e3, differences of order RT.  Float carries ~1e-4 on that difference, which is 0.02% of the exponent -- affordable, but this is the term the calibration is aimed at |
| the v2 pruning bound (`suffix[]`, `score + suffix[j+1] >= bestScore`) | rounding it the wrong way prunes a winner; it must remain a *lower* bound |
| the total energy reported to the driver, and `Chain.erg` | read back by `clusterADCP.py`; it is an external interface |
| `nested.c`'s logL / evidence | an accumulation over the whole run: error grows with steps while the signal is a difference |
| checkpoints, swap files, PDB output | a float round trip would not read back what was written |
| the random number stream | not a precision question, but the same class of "must not move" |

## 4. The observables, and what "accurate enough" means

Each observable gets a target, and the target is a *number of decimals*, the
way GROMACS states it.  The right-hand column is what has to be measured to
validate it -- and note that most of it is deterministic, needing no ensemble.

| observable | target vs the fp64 reference | how |
|---|---|---|
| per-atom `gridenergy` value | abs error < 1e-4 kcal/mol (float is ~1e-5 on values of order 1) | direct: evaluate both precisions on the same coordinates, histogram the difference |
| per-residue AD energy | abs error < 1e-3 kcal/mol | same |
| `ΔE` at each Metropolis test | abs error < 1e-3 RT (vs an exponent of order 1) | same, on the actual `ΔE`s the run consumes |
| clash decision | 0 differing decisions outside the bound; the bound covers the flips | already built and measured: 30 flips in 2.29e9, all within 5.9e-6 of the cutoff |
| rotamer argmin | flip rate < 1e-4 of rotamer visits | direct: score both ways, compare `SCRot` |
| pruning decision | 0 flips, by construction (the bound stays double) | direct |
| acceptance rate | shift < 1e-3 absolute | ensemble, paired seeds, against a null arm |
| final pose quality | no shift beyond the null arm's spread | ensemble, DockQ, as the fallback only |

The first six are deterministic measurements on a single run and settle the
*magnitude* of the perturbation.  Only the last two are sampling questions.

## 5. The calibration, sized to what is being asked

The question is **not** "is there a 0.05 DockQ effect" -- that needs 30-40 pools
per arm and is the price of a physics change.  The question is "does narrowing
the arithmetic shift the sampling", and the expected answer is no, because the
measured perturbation is 1e-4 RT against a landscape whose own noise is RT.
That is a *bias* test, and bias tests are cheap when the observable is quiet.

**Arm 0 is the null arm: baseline against baseline.**  Ten pool-pairs, same
seeds in both arms, no code difference.  This measures the resolution of every
observable -- the paired-difference spread that any real effect has to clear.
Without it there is no way to read the other arms, and it is the mistake the
w=0.15 episode in the Makefile comments records: comparing arms on different
seed sets.

Then, each against the baseline, paired seeds, ten pool-pairs:

* **1a** float map storage, double accumulation;
* **1b** 1a plus float accumulation;
* **2** float geometry (`vec3`);
* **3** float transform/`tc`;
* optionally the clash arm (`ADCP_CLASH_F32`), which is exact and already
  measured, as a control that should show *zero*.

Criterion: for every cheap observable, the paired mean difference must be
inside the null arm's spread.  If it is, and section 4's deterministic errors
are within their targets, Tier 1 is licensed for that arm.  If a cheap
observable moves, that arm goes to the 30-40 pool DockQ test before it ships --
and that is the only path that spends the big budget.

Order matters: 1a first (biggest device win, least entangled), 3 and 2 next
(they are where the remaining fp64 on the device lives), 1b last (it is the one
that touches the Metropolis difference directly).

## 6. What this buys, from measurements already in hand

* float maps: the L2 footprint goes 17.3 -> 8.6 MB.  On a 4090 (72 MB L2) that
  is not a footprint problem today; on a Titan V (6 MB) it is, and for the
  many-chain case it doubles the number of resident chains the L2 can feed.
* float staging and geometry: this is the fp64 that remains in the cooperative
  and chain kernels after the clash was moved.  The clash alone was 32%; the
  rest of the per-pair cost measured 0.077 us against the clash's 0.041, so the
  same move on the remainder is the difference between the 4090 losing at 0.72x
  and the Titan V winning at 2.6x.
* nothing here changes the CPU's position: on a CPU fp64 and fp32 issue at the
  same rate, and the clash experiment measured the bound as a 1.63x *loss*
  there.  The CPU is the calibration vehicle, not the beneficiary.

## 7. What is deliberately not proposed

* Not making the device arithmetic *different* where it can be avoided: the
  ordered per-rotamer sum stays ordered, so the argmin is stable even though the
  bits are not guaranteed.
* Not `atomicAdd` for the rotamer sums while Tier 2 exists: atomics make even
  the same binary non-reproducible run to run, which would break Tier 2 as well
  as `make check`.
* Not touching the pruning bound, `nested.c`, the checkpoint format, or the
  driver-facing energies.
* Not claiming a DockQ result from this work.  If the sampling shows no shift,
  the claim is "no detectable change in the observables", which is what
  GROMACS claims and what the data supports.
