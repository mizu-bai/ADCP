# Precision vs decisions: which sites can move the sampling

The question this answers: which floating-point sites in ADCP can a narrowing
change the *results* at, and of those, which can shift the sampling
distribution systematically rather than just re-drawing the trajectory.

It exists because "which doubles can be float" is the wrong question.  A
narrowing is only visible to the science if it flips a **discrete decision**.
Values that merely move in the last bits, with no decision downstream, are
free; values that sit on a comparison with no margin are not, and no amount of
ensemble averaging licenses them -- an ensemble cannot see a 1e-5 shift, as
section 5 shows.  What it *can* catch is a change in how often a structural
event fires, which is the actual risk.

Three sources: the code itself (line numbers below), the measured record in
docs/throughput.md and docs/stage3a.md, and the data-path audit.

## 1. What the reference engine already is

Two facts that set the baseline, both verified in the code:

* **The golden-hash engine is already mixed precision.** `energy_device.h` is
  compiled into *both* builds (`ADCP_DEV_INLINE` is `static inline` natively),
  and its scorer `scoreSideChainNoClash` -- used for every residue except
  proline -- narrows the PDB-derived backbone to `float N[3], CA[3], CB[3]` on
  entry (948-950) and rotates the canonical rotamer coordinates through a
  `float mat[3][4]` into a `float tc[nbRot][nbAtoms][3]` (952), copying the
  winner's float coordinates back into the double `AA.g/g2`.
  `scoreSideChain` (proline) is fp32 end to end, **including its argmin**
  (`float score`, `float bestScore`, line 867).

  So "geometry in float" is not a proposal, it is the current state of the hot
  path.  Every measured result in this project -- the golden hash, the DockQ
  tables, the throughput numbers -- sits on top of it.

* **The maps are transformed at load, by default.**
  `lower_gridenergy()` (energy.c:342) is guarded by
  `#ifndef GRID_NO_LOG_COMPRESSION`, and nothing in any build script defines
  that macro, so every map value above e becomes `log(E)+1.718`.  Its own
  comment records the consequence: 45-53% of the values move, the repulsive
  wall compresses about fourfold, and the ranking is not preserved (it is
  monotonic per value, not on the sum).  Measured top-1 DockQ, compressed
  against raw: 2HPL 0.808/0.808, 3D1E 0.823/0.823, 3UPV 0.905/0.889,
  **3NJG 0.158/0.831**, **1ELW 0.284/0.609**.

  Two consequences.  Every baseline in the project was produced with this
  transform on, so a precision experiment must keep it on or it is comparing
  two different physics.  And relative to a 1e0 transform that moves half the
  values, storing the maps in float (1e-7) is not a physics change at all.

The data itself is coarse: all 21 maps are 3 decimals per value (measured, 21 x
252,121 values), all 6,937 fractional literals in `canonicalAA.h` are exactly 3
decimals, PDB input is `%8.3f`, translation points are written `%.3f`; only
`aadict.c`'s parameters reach 4 decimals.  Float's ulp at 100 A is 7.6e-6,
about 100x finer than the coarsest input.

## 2. The decision sites, and their margins

Margins are what matters: a flip needs the compared quantities to be within
`eps` of the threshold.  `eps` is the narrowing's error at that site.

| site | test | types | margin |
|---|---|---|---|
| metropolis.c:203 | `exp(thermobeta*loss*external_k)*RAND_MAX < adcp_rand()` | double, int->double | **RNG-quantised, wide**: flip probability per call ~ `P_acc * 1e-4` for a 1e-4-relative error |
| **metropolis.c:222** | NS: `(-logLstar > *currE && -logLstar < *currE - loss) \|\| (... && loss < 0)` | double | **structurally zero.** This is the *only* acceptance test in NS mode (`!NS` disables :203). `logLstar` is the removed worst sample's `ll` (nested.c:382) and the walker starts at `*currE = -ll` of a survivor, so `-logLstar == *currE` is a live case and `delta = -logLstar - *currE` sits at ~0. No epsilon. **One-sided filter -> a shift here biases the evidence, not just the path.** |
| metropolis.c:492 | `externalloss*RAND_MAX*external_k < -adcp_rand()` | double | linearised, saturates; same RNG class |
| metropolis.c:631 | `currExtE < extE` (transopt) | double | **zero, and systematic**: at `step==0` both sides are the *same geometry* evaluated by two different code paths (625-629 vs 578), so the tie is decided by which path rounds higher -- and this test runs at every transopt start, not once |
| **metropolis.c:673** | `if (extE - chain->Erg(0,0) > -0.00001) return 0;` | double | epsilon **1e-5** against differences of O(1e2-1e3), i.e. 1000x below the noise an fp32 accumulator would add |
| metropolis.c:184 / :486 | `loss < -10` / `externalloss < -10` -> rescale `external_k` | double | 0.01-wide band in a distribution spanning O(1e2); a flip changes the exponent by 6.7x / 20x |
| metropolis.c:928 | `Erg(0,0) > 1000` -> double the rotation range | double | 0.01-0.1 wide for totals of O(1e2-1e3) |
| main.c:326 | `\|currTargetEnergy - lastTargetEnergy\| < 0.001` -> "stuck" counter | double | **band 10x narrower than the 1e-4-relative noise**; at 1000 it **evicts the chain into the pool and reloads a colder pose** |
| main.c:353 | `currTargetEnergy - targetBest < -0.001` -> new global best | double | same band; **resets the pool, the temperature and the output branch** |
| main.c:311/465/436/551 | `... <= goodEnergyDiff` (=5.0) -> run the expensive transopt | double | the comment at main.c:226-246 records that lowering this to 1.0 wrecked sampling reach (DockQ 0.23 -> 0.905), so the threshold is behaviour-critical; 0.01-level error at the edge |
| main.c:334/372/474/495/521/578 | pool slot comparisons, no epsilon | double | observed pool gaps as small as 0.037 against a 0.01-level error |
| nested.c:402 | `fabs(logZnew - logZ) < 1e-8` -> converged | double | 1e-8 on an accumulated logZ of O(1e2-1e3); a 1e-4-relative shift moves logZ by ~1e-2, so **the stopping iteration flips** |
| nested.c:51/53/75 | heap ordering on `ll` | double | adjacent order statistics in an N~100 run are ~1e-2 apart |
| flex.c:979/995 | `input_chains[i].ll > logLstar` | double | strict, between a recomputed `-totenergy` and the heap bound |
| peptide.c:1197 | `distance(x,y) > touch2` (38.44 = 6.2 A^2) in `contact()` | double | single expression, precise -- but the gate is **discontinuous**: on gives `-kauzmann*intensity` (0.1-0.4 kT), off gives 0. A coordinate error of 1e-3 A flips it inside a 0.012-wide shell of d^2 |
| peptide.c:635-656 | chi quantiser to {-60, 60, 180} (PRO: +/-30) | double | hard 120-degree jump; a value within ~1e-3 rad of a boundary selects a different rotamer (setup and FLEX read-in paths) |
| peptide.c:299-304 | psi -> PSI flag (helix vs strand) at exactly -120/+60 deg | double | hard boundary on an `atan2` result (build path) |
| energy_device.h:1020 | `score + suffix[j+1] >= bestScore` (v2 pruning) | double | must stay a *lower* bound; see section 4 |
| energy_device.h:1093/867 | rotamer argmin `score < bestScore` | double (NoClash) / **float (PRO)** | competing rotamer scores differ by O(0.1-1); an fp32 accumulator's 1e-4 error gives a flip rate ~1e-4 -- and the PRO path already lives there |

Also in this class, both measured: the fp32 clash with the derived bound (0
flips in 2.29e9 tests, all 30 near-flips within 5.9e-6 of the cutoff) and the
Pro-residue accumulator bug (**8e-7 in one residue's energy moved the whole
trajectory within about ten calls**).  The second is the empirical proof that
this engine's trajectory is decided at the 1e-7 level -- which is why "does it
change bits" is not a useful question.

## 3. The classification

**A. Free (no decision consumes the value, or the construction is exact).**
* the fp32 clash with the derived bound and the fp64 fallback: identical
  decisions by construction, measured to be so;
* arguments and diagnostics that never reach a branch (mapMin/mapMax are used,
  but the loader's arithmetic is not on the decision path);
* anything only written out, where the write is coarser than the error (PDB at
  3 decimals: 5e-4 quantisation against a 1e-6 error).
* Note what is *not* in this class even though it looks like it: a value that
  is "only" a coordinate.  It reaches `contact()`'s discontinuous gate.

**B. Re-draw (bits change, the distribution does not).**
* the four Metropolis accept tests: each call flips with probability
  `P_acc * |exponent| * delta_rel` (~1e-4 for a 1e-4-relative energy error), so
  a 1e6-move run flips ~100 times -- enough to move the golden hash, and each
  flip is a fresh draw from the same distribution;
* the rotamer argmin in the NoClash scorer (same shape: a near-tie broken the
  other way);
* the random-number-driven structure of the moves (integer tests, exact).
This class is why a narrowed build cannot be `make check`-identical, and why
that is not evidence of harm.

**C. Structural and one-sided (the ensemble can shift).**
* **the NS constrained-likelihood test (metropolis.c:222)** -- the only NS
  acceptance test, with `delta = 0` a live case and no epsilon.  In NS the
  likelihood constraint *is* the estimator: a threshold that fires slightly
  too often or too rarely biases `logZ`, `H` and the surviving population
  systematically, not symmetrically;
* **the "stuck" detector (main.c:326)** and **"new global best"
  (main.c:353)** -- 1e-3 bands on O(1e2) differences, both triggering
  structural events (pool eviction, reload, temperature reset, output);
* **the two transopt gates (metropolis.c:631, :673)** -- the first compares one
  geometry through two code paths (a systematic, not symmetric, tie-break),
  the second has a 1e-5 epsilon against 1e-2 noise;
* **the `goodEnergyDiff` window** -- documented as behaviour-critical;
* **the pool slot comparisons** -- decided by gaps as small as 0.037;
* **`nested.c:402` convergence** -- decides when the run stops;
* **`contact()`'s 0/1 gate** -- a discontinuous 0.1-0.4 kT jump in the energy
  matrix;
* **the chi and psi quantisers** -- value-to-state conversions with 120-degree
  and helix/strand consequences.

These are the sites where a precision change could move an *ensemble*, and
they are all of one shape: **a near-zero difference deciding a one-sided
structural event.**  A round-to-nearest error is close to zero-mean, so the
per-flip effect is a re-draw; the bias comes from the *rate* at which the
event fires, which shifts by ~`eps/band`.  For a 1e-6 perturbation on a 1e-3
band that is 1e-3 of the event rate; for a 1e-2 perturbation (an fp32
accumulator on O(1e2) totals) it is 10 -- i.e. the event fires all the time.

**D. Never (not a perturbation but a different algorithm or interface).**
* the v2 pruning bound's *direction*: it must stay a lower bound.  Narrowing it
  naively can round it upward and prune a winner -- fixable exactly by widening
  it conservatively, after which it belongs in class A;
* `nested.c`'s `logZ`/`H` accumulation itself (class C's threshold is a
  separate matter);
* the RNG stream -- changing it is a different sample, not a biased one, but it
  destroys the paired comparison with the baseline;
* checkpoint I/O: `%12.8f` (8 decimals) on coordinates *and* the whole energy
  matrix, read back at `checkpoint_io.c:412` to recompute `ll`.  Float is
  1500x too coarse for that format.  (Note this is already lossy today: a
  checkpoint-resumed run is not bit-identical to an uninterrupted one.)
* the driver-facing energies (`totalE`, `extE`, `Chain.erg`) and the PDB
  output: an external contract.

## 4. What this means for the three narrowing levels

| level | error | does it reach the class-C gates? | verdict |
|---|---|---|---|
| 1. maps to float (storage + interpolation) | ~1e-6 on values of O(1) | every energy shifts by ~1e-6; the 1e-3 bands see a 1e-3-relative change in event rate, the NS test flips at delta~0 as it already does | **the memory and bandwidth win; the arithmetic risk is small but not zero, and it is measurable through event counts** |
| 2. geometry to float (`AA`, `Chain.xaa`, `rotation.c`) | ~1e-6 A | via `contact()`'s 0.012-wide shell and the chi/psi quantisers (both boundary events) | **partly already the case in the scorer; the remaining part is the state and the perturbation machinery** |
| 3. accumulators to float (`erg`, totals, `loss`) | **1e-4 to 1e-2** on totals of O(1e2-1e3) | yes, and hard: the 1e-3 bands and the 1e-5 epsilon are *inside* this error | **do not.** It is also the level with the least payoff -- the accumulation is not where the time goes |

The ordering is the opposite of "leaves are safe, sums are not" taken as a
blanket rule: levels 1 and 2 perturb every *value* by 1e-6 and the class-C
gates see it as a 1e-3-relative change in event rate, while level 3 perturbs
the *differences the gates compare* by 10-1000x their bands.  Since level 3
also buys almost nothing, the decision is easy.

## 5. Why the ensemble test is not the licence

For a Metropolis sampler with stationary distribution `pi ~ exp(-beta E)`, a
perturbation `dE` shifts any ensemble average by

    d(pi)/pi ~ -beta (dE - <dE>) ,   beta = 1/RT = 1.69 mol/kcal

so `beta*dE` is 1.7e-6 for the map/geometry levels and 1.7e-4 for the
accumulator level.  The baseline's own resolution is much coarser: across 30
pools of the same configuration the pool-to-pool SD of the reported score is
0.41-1.18, so the standard error of a 30-pool mean is 0.1-0.2 -- four to six
orders of magnitude above the effect being looked for.

Conclusion: **the ensemble cannot license a smooth perturbation; the bound
does.**  What the ensemble can do is detect that a *structural* event rate
moved (class C), because those events are countable and their rates are
low-variance observables.  So the test to run is not "does DockQ move" but:

* event counts, per replica: transopt calls and their iteration counts, pool
  swaps, stuck-evictions, new-best events, `tests()` emissions;
* the acceptance counters (accept/reject/transaccept) the engine already
  keeps but never prints;
* in NS mode, `logZ`, `H`, the number of iterations to convergence and the
  surviving-sample `ll` distribution;
* the energy observables (mean/best target energy, the `loss` distribution);
* the deterministic probes, which need no ensemble at all: for a fixed set of
  configurations, evaluate both precisions and count flips at each class-C
  gate -- exactly what the clash bound test does today (2.6M cases) and what
  the `CLASH_F32_STATS` instrumentation counts in situ.

And the baseline for all of it is the existing original-precision runs: they
fix the seeds, so the paired difference cancels the seed variance, and any
change in an event rate is attributable to the narrowing.  That is the whole
reason to keep them.

## 6. Side findings that are not about precision

* **No NaN or infinity check exists anywhere** in the engine.  NaN compares
  false against everything, so a NaN energy silently *passes* every `<`/`>`
  gate and propagates.  This is a correctness hazard independent of narrowing.
* `distance()` in vec3.c returns a **squared** distance, so `rmsdCutoff = 4` in
  main.c:369 is really 2 A RMSD, and `touch2 = 38.44` is 6.2 A.  Worth knowing
  before reading any threshold.
* The loader never checks `nseen` against `gridTotal` (energy.c:641-647), nor
  `i` against `transPtsCount` (686-702): a short file leaves the tail of a
  malloc'd array uninitialised on the non-shm path.
* `ramabias()` quantises phi/psi to **2-degree bins** (energy.c:824-825) and
  `sidechain_dihedral()` returns one of three discrete chi values: both are
  far coarser quantisations than any floating-point question here.

## 7. Level 1a, implemented and probed

**The change** (`-DADCP_F32_MAPS`, off by default): `adcp_map_t` is `float`, so
the nine grid tables are *stored* and *read* as float -- half the bytes, 24
reads x 4 instead of x 8 per atom -- while every interpolation weight, every
accumulator and the whole energy path stay double.  Three details that are not
optional:

* the per-table extrema are computed from the **stored** values, so
  `gridenergy_lower_bound()` describes the data actually interpolated;
* that bound is then widened by a relative hair, because the interpolation runs
  in double over float-rounded corners and could otherwise sit below its own
  minimum -- the v2 pruning test rests on it being a *lower* bound;
* the shm segment key now includes the element size, so a segment created by a
  double-map build cannot be attached by a float-map one.

**The probe** (single process, five seed bases, 200,000 moves each, both arms
built from the same sources with the counters on):

| seed | moves | accept | transaccept | reject | acceptance rate | decisions flipped |
|---|---:|---:|---:|---:|---:|---:|
| 700000 | 199999 | 107157 | 3864 | 88978 | 0.555108 | 0 |
| 710000 | 199999 | 83083 | 3458 | 113458 | 0.432707 | 0 |
| 720000 | 199999 | 86960 | 2481 | 110558 | 0.447207 | 0 |
| 730000 | 199999 | 83511 | 4780 | 111708 | 0.441457 | 0 |
| 740000 | 199999 | 99341 | 3700 | 96958 | 0.515208 | 0 |

Every counter is **identical** between the arms across a million moves: not one
Metropolis accept, transaccept or reject decision flipped.  The PDBs do differ,
as they must -- the energies themselves moved in the last digits -- but the
*decisions* did not, which puts the per-decision flip rate below 1e-6 and puts
this squarely in the "smooth, unbiased perturbation" class of section 3 rather
than the structural one.

That is the cheap half of the answer.  What it cannot show is the pooled
distribution, where a pool of twenty replicas x 1M steps contains twenty million
decisions and a handful of flips is therefore expected: those are what the paired
pool comparison against the stored baseline is for, and the baseline's own
resolution (`docs/baseline-distributions.md`) says a systematic DockQ shift of
0.05 is detectable at 20 x 1M and 0.01 at 80 x 1M.

## 8. Level 1a, measured at pool scale: no shift, and no speed either

Thirty seed bases, twenty replicas of 1M steps each, three arms -- the stored
baseline, an fp64 control built with the counters, and the float-map arm -- all
from the same sources and the same seeds.  The control reproduces the stored
baseline **30 of 30 pools byte for byte**, so the pairing is sound.

### The observables do not move

| observable | paired difference over 30 pools |
|---|---|
| reported score | **+0.0000, SD 0.0000** |
| ref. rmsd of the reported pose | **+0.0000, SD 0.0000** |
| DockQ of the reported pose | **+0.0000, SD 0.0000** |

### The decisions barely move, and not systematically

| counter | paired mean | SD | SE | verdict |
|---|---:|---:|---:|---|
| acceptance rate | -0.000253 | 0.001123 | 0.000205 | 1.2 sigma, not significant |
| transopt calls | -8335 | 51003 | 9312 | 0.45 sigma |
| transopt steps | -35535 | 228372 | 41695 | 0.45 sigma |
| transopt commits | -904 | 11751 | 2145 | 0.42 sigma |

Ten of the thirty pools have a **completely zero** difference in every counter:
twenty million decisions with not one flip.  The rest differ with mixed signs.

### The candidate distributions are indistinguishable

Every MODEL of every replica, ~101,000 poses per arm, CA-RMSD to the native
peptide:

| arm | candidates | median | p10 | p90 | under 2 A | pools with a pose under 2 A |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 100,960 | 12.38 | 4.82 | 15.99 | 2.0% | 27/30 |
| fp64 control | 100,960 | 12.38 | 4.82 | 15.99 | 2.0% | 27/30 |
| float maps | 100,930 | 12.38 | 4.81 | 16.01 | 1.8% | 27/30 |

The good-pose *count* per pool, paired by seed: 65.8 against 61.8, difference
-3.97 +- 2.49 (SE) = **1.59 sigma**, and only 3 of the 30 pools moved at all --
those are the three whose trajectories diverged.  (Read unpaired, that same
number looks like 3.3 sigma: pairing is what makes it interpretable.)

### And it costs speed on both sides

| where | fp64 | float maps | ratio |
|---|---:|---:|---:|
| CPU, 30 paired pools, engine seconds | 107,373 s | 111,875 s | **1.042 (slower)** |
| RTX 4090, device asserted, kernel time | 3.7 s | 3.8 s | no change |

The GPU numbers here are the *real* ones -- `ADCP_SYCL_DEVICE=gpu` set and the
device line asserted (docs/throughput.md 2.4); an earlier pass of this same
comparison ran on the OpenMP host device and reported CPU numbers as GPU ones.

### Verdict

**Do not take level 1a.** It changes nothing measurable in the science, and it
costs 4% on the CPU and nothing on the GPU, because the maps are not what limits
either: per docs/throughput.md 8 the device kernel's cost is the linear clash
scan, and the wall clock is 55% kernel and **41% data movement**.  The code stays
behind `-DADCP_F32_MAPS`, off by default, as a measured dead end.

What the exercise did produce: the GPU-usage documentation and its smoke test
(throughput.md 2.4), the real single-process GPU baseline (2,960 steps/s, 57-60%
utilisation, kernel 3.7 s + transfer 2.8 s), and a paired baseline validated to
the byte across 30 pools -- which is the instrument the remaining precision
questions would need.
