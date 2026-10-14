# Where the engine is double, where float would do, and how to calibrate it

A survey, no code changed.  Written to decide whether narrowing the engine's
floating point is worth an ensemble calibration, and if so which parts first.

## 1. The data is an order of magnitude coarser than float

Measured from the files the engine actually reads:

| input | what is in the file | carrier in memory |
|---|---|---|
| 9 grid maps | ASCII text, **5-6 characters per value** (`0.001`, `-0.012`) = 3-4 significant digits | `double *gridmapvalues[9]`, 17.3 MB for 3NJG (53x71x67x9) |
| canonical rotamer libraries | **at most 3 decimals** (`0.138`, `-0.227`, `-6.424`), 1e-3 A | `double coords[81][11][3]`, ~53 KB for all 17 |
| atomic charges | 3 decimals (`0.241`, `-0.346`) | `double charges[11]` |
| PDB coordinates, transpoints | 3 decimals, 1e-3 A | `double` throughout `AA`, `Chain.xaa` |

`float` carries 1.2e-7 relative, `double` 2.2e-16.  So the engine is spending
**nine orders of magnitude more precision than the input has**, and four more
than `float` would.  That is the whole argument, and it is also why this cannot
be judged by `make check`: any narrowing moves the last bits, the decisions that
sit on those bits flip, and the trajectory diverges.  It is Track B by
construction, whatever the physics says.

## 2. Inventory

### 2.1 Storage (`double` in the structs)

| where | what | bytes |
|---|---|---|
| `vec3.h:44-45` | `typedef double scalar; typedef double vec3[3];` — everything below follows from this | |
| `peptide.h:35-42` | `AA`: 8 x `vec3` (h, n, ca, c, o, cb, g, g2) | 192 |
| `peptide.h:47-48` | `AA.chi1`, `AA.chi2` | 16 |
| `peptide.h:69-71` | `Chain.xaa`, `xaa_prev`, `erg` (NAA^2) | 72/res, 8*NAA^2 |
| `peptide.h:111-114` | `Chaint`: same again for the trial chain | |
| `energy.h:44-59` | `map_state`: centre, spacing, 9 map pointers, `mapMin/mapMax[9]` | 17.3 MB of maps |
| `canonicalAA.h` | 17 rotamer libraries, coords + charges | ~53 KB, static |

### 2.2 Hot arithmetic (all `double` today)

| where | note |
|---|---|
| `energy_device.h:1114` `gridenergy_core` | 8 corners x 3 maps = **24 double reads / 192 B per atom**, trilinear weights, out-of-box penalties |
| `energy_device.h:530/560` `clash_scan` / `clash_query` | squared distances against `CLASH_R2`; the device already has an fp32 fast path |
| `energy_device.h:693/846` `scoreSideChain*` | mixed already: `mat` and `tc` are `float`, the transform and grid energy are `double` |
| `rotation.c`, `vec3.c` | dihedrals, rotation matrices, crankshaft, flipChain — all `double` |
| `energy.c` `energy1`/`energy2`, `vdw.c`, `ramabias` | the force field and the ramp tables |
| `nested.c` | logL / evidence accumulation |

### 2.3 Decision points (where precision changes the trajectory, not just the value)

| where | test |
|---|---|
| `metropolis.c:203` | `exp(thermobeta * loss * external_k) * RAND_MAX < adcp_rand(chain)` — the Metropolis accept |
| `metropolis.c:492` | the same for `externalloss` |
| `energy_device.h:801/978/1027` | `score < bestScore` — the rotamer argmin |
| `energy_device.h:1020` | `score + suffix[j+1] >= bestScore` — the v2 pruning bound |
| `energy_device.h:550/627`, 511 | `d2 < CLASH_R2` |
| `metropolis.c:631` | `currExtE < extE` — transopt's improvement test |
| `main.c` swap pool, `nested.c` thresholds | five samplers and the shrinking bound |

## 3. Three different things, three different error sizes

The question "which double can be float" is really three questions.

**(i) Carriage of coarse data.**  Storing a 3-decimal map value or a 3-decimal
rotamer coordinate in `float` loses nothing that is in the file: the added
relative error is 1e-7 against the 1e-3 quantisation already there.  The
rounding is different, so the golden hash moves, but no information is lost.

**(ii) Leaf arithmetic.**  Interpolation, dot products, distances.  Error is
~1e-7 relative: at coordinates of 10 A that is 1e-6 A, against a 1e-3 A input
grid and a 0.375 A map spacing.  Four orders of magnitude of headroom.

**(iii) Sums and differences — the only place with amplification.**  The
Metropolis test compares an *energy difference*: `loss` is dE between two
conformations, of order RT = 0.59219, computed as a difference of totals of
order 500-1000 (measured: `aaa 7 338.7`, swap energies 553.053 in the 3NJG
run).  In `float`, an energy of 1e3 carries ~1e-4 absolute error, so dE carries
~1e-4 against RT 0.6 -- 0.02% of the exponent.  It stays safe until the totals
reach ~1e7 RT, which nothing here does.  But this is the term to watch, and the
one that argues for keeping the *accumulators* in double even if the leaves go
to float.

The expected ensemble effect of (i) and (ii) is therefore nil, and of (iii) is
nil at these magnitudes.  "Expected" is doing a lot of work in that sentence,
which is what the calibration is for.

## 4. Ranked candidates

| level | change | info lost | est. CPU gain | effort | risk |
|---|---|---|---|---|---|
| 0 | nothing further: `mat`, `tc`, `h_score` are already float | — | — | — | — |
| **1** | **grid maps to float**: storage, the 24 reads, the interpolation weights | 1e-7 vs 1e-3 data | **1.15-1.4x** (map reads are the profile's largest single item; traffic per atom halves, 192 -> 96 B) | medium: `gridenergy_core`, the shm loader, the upload path | low |
| **2** | **geometry to float**: `vec3` -> float, so `AA` 232 -> ~124 B, rotations and dihedrals in float | 1e-6 A vs 1e-3 A input | 1.1-1.3x (SIMD width doubles, memory halves) | large: `vec3` is everywhere | medium: it feeds *every* decision |
| 3 | energy accumulators (`erg`, totals, `loss`) to float | ~1e-4 RT on dE vs RT 0.6 | small (little of the time is here) | small | higher: cancellation |
| 4 | leave alone: the comparisons themselves, the pruning bound, the nested logL accumulation, all I/O and checkpoints | — | — | — | — |

Gains are estimates to be measured, not measurements.  Level 1 is the one worth
doing first on both counts: it is the biggest single memory structure in the
program and the least entangled.

There is a second, independent reason to do level 1 and 2: on the GPU, fp64 runs
at 1/64 rate on Ada, and the measured fp32 clash fast path was worth 32% of the
cooperative kernel for exactly that reason.  Anything that moves the physics
onto the fp32 pipe helps the port far more than it helps the CPU.

## 5. Calibrating it: measure bias, not DockQ

A precision change cannot be validated by one run -- it is chaotic by
construction.  Measured twice here:

* the Pro residue bug in the chain kernel: a **8e-7** difference in one
  residue's energy moved the whole trajectory within about ten calls;
* the naive fp32 clash test: **30 decisions differ in 2,290,624,280** (1.3e-8),
  every one within 5.9e-6 of the cutoff, and that is enough to change the run.

So the calibration has to be an ensemble.  But it does not have to be a DockQ
ensemble, because the expected effect is zero and DockQ is the noisiest
observable available.  Detecting a *systematic* shift is much cheaper on
low-variance observables:

| observable | variance | what it would catch |
|---|---|---|
| Metropolis acceptance rate | tiny | any bias in dE or in the exponent |
| mean / best target energy | small | a shifted energy landscape |
| transopt iterations, MC steps to converge | small | a rougher or smoother landscape |
| rotamer pruning rate, clash hit rate | tiny | boundary shifts in the two filters |
| DockQ of the final pose | large | the fallback, only if something above moves |

Design, in the order the budget should be spent:

1. **One pool, both arms, before anything else.**  Confirms the narrowed build
   runs, and gives the first divergence step -- the check that the change moved
   the last bits rather than a branch.  A change that diverges at call 10 is a
   bug, not precision (that is exactly how the Pro bug presented).
2. **10 pools per arm, paired seeds**, on the cheap observables above.  A
   systematic shift in acceptance rate or mean energy would show here at far
   below the 0.05 DockQ that 30-40 pools is sized for.  Fix the same seed bases
   in both arms; the w = 0.15 episode in the Makefile comments is what happens
   when the arms get different seeds.
3. **Escalate to 30-40 pools on DockQ only if step 2 moves something.**

Mechanically: make the narrowing a compile-time typedef
(`adcp_real` = float or double) and change **one level at a time** (maps, then
geometry, then accumulators).  Changing all three at once leaves no way to
attribute a shift, and the levels have different risk profiles.  The clash scan
already has a runtime switch (`ADCP_CLASH_F32`, auto-probed per device) and can
ride along as a fourth arm in the same calibration.

## 6. What must not be narrowed

* the comparisons in section 2.3 themselves, even if their operands are float;
* the pruning bound in `scoreSideChainNoClash`, whose correctness rests on the
  bound being a lower bound -- rounding it the wrong way prunes a winner;
* `nested.c`'s logL: an accumulation over the whole run, so the error grows
  with the number of steps while the signal (the evidence) is a sum of
  differences;
* file I/O and checkpoints: a round trip through float would not read back what
  was written, and the swap files are part of the driver's contract;
* `Chain.erg` and the swap-pool energies read back by the driver
  (`clusterADCP.py` parses them), which is an external interface.
