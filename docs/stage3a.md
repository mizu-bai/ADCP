# Stage 3a: one launch per residue, and why it is not a win

Stage 3a asked for the whole of `ADenergyNoClash` in a single kernel launch.  A
cooperative search that does one residue per launch was built, proved
bit-identical to the flat two-kernel path, and measured on two cards:

| | flat | cooperative |
|---|---:|---:|
| RTX 4090 (sm_89) | **1441 steps/s** | 1042 steps/s — 0.72x |
| Titan V (sm_70) | 711 steps/s | **969 steps/s — 1.36x** |

**The answer depends on the card, and on which of its two pipes the work has to
use.**  The 4090 runs fp64 at 1/64 rate and the cooperative search is fp64
bound; the Titan V runs it at 1/2 rate and the same kernel is 1.9x faster than
it is on the 4090 (7.3 s against 14.2 s for the same 111,761,172 pairs).  Both
cards produce the *same* output file, byte for byte.

The chain kernel (one launch per `ADenergyNoClash`) was **not** built.  On the
4090 it projects to a tie and is not worth the code; on the Titan V it projects
to 3.7-5x and is the obvious next step.  Sections 1-6 are the 4090; section 7
is the Titan V and the revised recommendation.

Everything in sections 1-6 is measured on `node-ada89x1-02` (RTX 4090, sm_89,
ACPP AOT) unless it says otherwise.

## 1. What is in the tree

| | |
|---|---|
| `sycl_score.cpp` | `coop_pass()`, the cooperative search (staging + ordered reduction in one work group); `sycl_score_rotamers_coop()`; the library table that lets a kernel pick a residue's rotamers itself |
| `energy_device.h` | `scoreSideChainNoClash()` calls the cooperative entry when it is available |
| `scripts/sycl/test_coop.cpp` | bit-for-bit comparison against the flat path, plus a timing mode |
| `scripts/sycl/test_coop.sh` | builds and runs it on the GPU node |
| `scripts/sycl/s3a_ab.sh`, `s3a_sweep.sh` | the engine A/B and the work-group sweep |
| `scripts/sycl/acpp_build.sh` | the build script, with the fingerprint fix in section 5 |

The cooperative path is **off by default** (`ADCP_COOP=1` enables it).  It is
kept because it is the only shape that can hold `coordsSet` across residues —
a chain resident on the device needs exactly this — and because its measured
cost is the number that shape has to beat.

## 2. Verification: it is bit-identical

Three levels, all bit patterns, not tolerances.

**Unit level.** `test_coop.cpp` compares the cooperative search against the
flat kernel for every library in `canonicalAA.h`, with random backbone, random
`setCoords` of length 0-39, and random draws, comparing the transformed
coordinates of *every* perturbation, the per-rotamer scores, the side-chain
centres, the best score, `SCRot`, `a->g` and `a->g2`:

```
coop test: 9900 cases, 0 mismatched (tc 0, score 0, centre 0, best 0, rot 0, gamma 0)
coop test: PASS
```

**Engine level.** One binary, one seed, 20,000 steps, `ADCP_COOP=0` against
`ADCP_COOP=1`:

```
flat  rc=0 wall=  14.0s   1432 steps/s  SYCL report: 451987 calls, kernel 7.7 s, data movement 5.8 s
coop  rc=0 wall=  19.2s   1042 steps/s  SYCL report: 184507 cooperative launches (111761172 pairs)
PDB: IDENTICAL (4073 lines)   sha256 f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf
```

**Against the pre-change binary.** The `st2m` build, made before any of this
work, produces the same file:

```
st2m (pre-change binary):  f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf
s3a  (static path):        f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf
s3a  (cooperative path):   f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf
```

That the *random stream* survives is part of the design, not luck: the
perturbation draws are taken on the host, from `rand()`, in the same order the
flat loop takes them, and `sycl_score_rotamers_coop_ready()` is checked first so
that falling back to the host cannot consume a draw (section 5.5).

## 3. It is slower, and the reason is one work group = one SM

| run | wall | steps/s | kernel | data movement |
|---|---:|---:|---:|---:|
| flat (default) | 13.9-14.0 s | 1432-1441 | 7.6-7.7 s | 5.7-5.8 s |
| cooperative, one launch per residue | 19.2-19.9 s | 1007-1044 | 14.2-14.3 s | 4.5-5.1 s |

Both do 111,761,172 (rotamer, atom) pair-stagings.  The cooperative path removes
two thirds of the launches (451,987 -> 184,507) and a fifth of the data
movement, and is still 1.4x slower, because its kernel takes 14.3 s where the
flat one takes 7.6 s.

The flat kernel spreads a residue's `nbRot * nbAtoms` pairs over
`nbRot*nbAtoms/32` blocks — up to 28 SMs.  A cooperative search cannot: the
barrier and the shared `coordsSet` pin it to one group, hence one SM.

**Per-stage accounting.**  A "stage" is one perturbation of one residue.

```
flat:  451,987 stages in 13.4 s of SYCL time  = 29.4 us per stage (everything, including transfers)
coop:  451,987 stages in 14.3 s of kernel     = 31.6 us per stage (device work alone)
```

The round trip the cooperative design removes costs about what the one-SM
execution of the same work costs.  The "93% is overhead" decomposition was a
correct description of where the flat path's *time* goes, but a wrong price
list for removing it: the 2 us of "work" in that decomposition was the
*marginal* cost of extra atoms when the work is spread over 28 SMs.  Confined
to one SM, the same stage's work costs ~26.5 us.

### Per-library timing (measured, `test_coop.cpp` timing mode)

Microseconds per residue, `numRand = 3`, cooperative / flat.  The maps here are
the test's 1.1 MB synthetic set, so absolute values are lower than the engine's;
the shapes are the point.

```
ind= 0   I:  42/ 25  L:  42/ 25  V:  41/ 25  F:  42/ 25  W:  44/ 26  Y:  43/ 25
         D:  42/ 25  E:  47/ 26  R: 108/ 30  H:  42/ 25  K:  86/ 28  S:  41/ 25
         T:  41/ 25  M:  45/ 25  N:  44/ 25  Q:  54/ 26  P:  40/ 25
ind=21   R: 148/ 31  K: 112/ 29  Q:  66/ 27  E:  55/ 26   (others 43-51 / 25-27)
```

* The flat path costs **25-31 us per residue whatever the library is** — 4 pairs
  (PRO) or 891 (ARG).  It is pure launch and transfer cost, which is what
  `docs/device-chain.md` concluded from the atom-cap experiment.
* The cooperative path has a ~40 us floor (one kernel plus the transfers) and a
  real per-pair slope: ~0.118 us per pair per residue at `numRand = 3`.
* The clash scan's share of that slope is 0.041 us per pair per residue
  (`ind` 0 -> 21), i.e. 252 double-precision operations in 41 ns.
* The same table with 2 MB maps (18 MB total, the engine's 17.3 MB) instead of
  the test's 125 KB ones moves nothing: I 44/27 against 42/25, R 110/31 against
  108/30.  The tile reads are not what the cooperative kernel is paying for;
  the clash scan is, and it does not touch the maps.

**That last number is the mechanism.** 252 fp64 ops in 41 ns is 6.1 G fp64
ops/s, and at the 4090's ~2.5 GHz boost that is **2.4 fp64 ops per cycle per
SM** — AD102's fp64 rate is 2 per cycle, 1/64 of its fp32 rate.  The clash test
is double-precision work, and one SM's fp64 pipe is the roof.  The flat path
never meets that roof: the same ops spread over 28 SMs have 28 fp64 pipes to
feed.

This also explains why nothing else moved the number: the work-group sweep is
flat, because more warps cannot help a throughput roof.

### Work-group size (measured)

```
wg128   19.4 s  1031 steps/s   kernel 14.2 s   IDENTICAL to flat
wg256   19.4 s  1031           kernel 14.2     IDENTICAL
wg512   19.8 s  1012           kernel 14.3     IDENTICAL
wg891   19.2 s  1044           kernel 14.3     IDENTICAL
wg1024  19.9 s  1007           kernel 14.3     IDENTICAL
```

Flat for reference: 14.0 s, 1432 steps/s.  891 is exactly the flat kernel's
largest item count (ARG, 81 rotamers x 11 atoms) and is *not* special: with the
matrix out of the per-item path the kernel uses 58 registers, so up to 1024
items fit and every size is correct.  Before that change it used 80 registers,
891 x 80 = 71,280 overflowed the 65,536-register file, and 891 and 1024
**failed silently** — no error, the output buffers left as the driver zeroed
them, a best score of 0.  Section 5.3.

## 4. Why the chain kernel was not built

The chain kernel would keep one work group for the whole chain, so it inherits
the 31.6 us per stage above and only removes the per-launch part.

The engine's own cooperative numbers decompose against the same model, and
they have to, or the model is wrong:

```
engine cooperative launches                                     184,507
stages per launch (451,987 / 184,507)                              2.45
pairs staged per launch (111,761,172 / 184,507)                     606
per-launch floor, measured from a 4-pair library in the test       ~16 us
device work  184,507 x 16 us + 606 x 0.10 us x 184,507   3.0 s + 11.2 s = 14.2 s
measured kernel time                                                      14.2 s
```

(The 0.10 us per pair is higher than the test's 0.039 because the engine's
`coordsSet` is 21 clash points to the test's 7 — the clash scan is three times
the work, and it is the slope.)

A chain kernel keeps all 11.2 s of that device work — the residues are
sequential, so one launch does no more per stage than one launch per residue
did — and replaces the rest:

```
device work (unchanged)                                    11.2 s
launch floor      ~15,400 x 16 us                           0.25 s
transfers         ~15,400 x 25 us                           0.4 s
host-side backbone work, now on one SM (was ~0.5 s on 40)   0.5-1 s
```
= **12.4-13.5 s against the flat path's 13.9 s, or +11% to -3%.  Computed, not
measured.**  That is the whole prize: the 3.0 s of launch floor is the only
thing collapsing the launches removes, and 11.2 s of device work survives it
untouched.  The plan's 4x came from reading the flat path's 29.4 us per stage
as 27.6 us of removable overhead; on one SM the same stage's work is 24.8 us
(11.2 s / 451,987), so there is almost nothing left to remove.

What would change the answer is making one stage's work cheaper on one SM, and
the fp64 measurement says where: the clash scan, at 0.041 us per pair per
residue, is 2.4 fp64 ops/cycle on a part that has no fp64 to spare.  Anything
that keeps a chain on one SM has to get the clash test off the fp64 pipe, or
accept the roof — **or run on a card that has an fp64 pipe.  That is section 7,
and it reverses the conclusion.**

## 5. Things that were wrong, and cost time

### 5.1 The tree did not build, and had not for the last commit

`make` on HEAD (`02ebb3d`) fails:

```
energy_device.h:78: conflicting types for 'scoreSideChainNoClash'
energy.h:118: note: previous declaration ... 'const double *, const int *, ...'
```

`1310425` added `const` to the declaration in `energy.h` and left the
definition in `energy_device.h` without it.  C++ accepts that as an overload, so
every SYCL build linked and ran; C rejects it, so the native build — and with it
`make check` — was dead from that commit on.  The `adcp_Linux-x86_64` in the
tree was built **before** it.

Fixed by giving the device header the same qualifiers.  It cannot change
behaviour (the function only reads both arrays), and:

```
check: ok       a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f
```

The general lesson is in `docs/device-chain.md` already — "changing a
definition is not changing its declaration" — with the corollary that a C++
build cannot be the only witness for a C contract.

### 5.2 The build script linked stale objects

`scripts/acpp_build.sh` kept `<file>.aot_<label>.o` if the name existed.  A
header change therefore kept every engine object, and a *failed*
`sycl_score.cpp` compile still printed `产出 ... 字节` because the link found the
previous object.  Both happened here: the first run of the cooperative hook was
built against the energy object from before it.

Rewritten (`scripts/sycl/acpp_build.sh`): the md5 of every source and header is
the reuse key, the sycl object is always recompiled after `rm -f`, and a missing
object aborts the build.  Same failure as the `*.h *.c` sync, same defence.

### 5.3 A silent launch failure

`cuobjdump -res-usage` on the first cooperative build: `REG:80`.  891 items x 80
registers is 71,280 against 65,536, so the launch never happens and nothing
says so — `best score 0`, and the PDB comes out with a different call count
because the scores are garbage.  Sizes 64-512 were correct throughout, which is
what made it look like a work-group-size question rather than a resource one.

Moving the transform matrix from a private copy per work item into local memory
written once by item 0 took the kernel to `REG:58`, made 891 and 1024 correct,
and — measured separately — was worth nothing at all in time: 14.2-14.3 s
either way.  It was a *correctness* fix (the fp64 redundancy was the theory, and
it was wrong): one item computing the matrix in double is ~2 us, not the 1.9x
the per-pair slope suggested.

### 5.4 `ADCP_DEVICE` reaches into host code in the same file

`sycl_score.cpp` is compiled with `ADCP_DEVICE`, where `peptide.h` makes
`adcp_rand(c)` the device generator `adcp_rng_next(&(c)->rng)`.  The host-side
entry point used it to draw the perturbations, with a NULL chain: SIGSEGV.  It
has to call `rand()` directly — which is what `adcp_rand` means on the host,
and therefore the same stream.

### 5.5 Drawing before knowing whether the device path runs

The first hook drew the perturbations and *then* asked whether the cooperative
path was available, so the `ADCP_COOP=0` control run consumed draws the flat
path would not have: 861,975 calls instead of 451,987, a different best energy,
and a day of comparing two different trajectories.  `sycl_score_rotamers_coop_ready()`
exists so the check comes first; the two guard sets must stay in step.

## 6. What this means for the rest of the port

* **One chain on the device is 0.72x a chain on the host.**  The measured
  per-chain rate is 1042-1044 steps/s against the flat path's 1432-1441.
* **The multi-chain case starts from that number, not from a projection.**
  32-64 chains x 1042 = 33,000-67,000 steps/s, or 0.4x-0.8x of a 40-core node's
  83,200 — the lower half of the range `docs/device-chain.md` estimated.  The
  argument for the device is unchanged and is not about steps per second: it is
  that a chain resident on the device stops holding a host core at 99.8%.
* **The clash test is the thing to attack.**  It is 21.4% of the CPU profile,
  and here it is 2.4 fp64 ops/cycle on an SM whose fp64 rate is 2 — the
  single largest measured obstacle to any design that keeps a chain on one SM.
  The v2 pruning skips 34.4% of its atom visits on the host; the cooperative
  search scores every rotamer in full, as the flat kernel did.
* `simulate` and `nestedsampling` stay on the host, as planned.

## 7. The Titan V reverses it

`node-volta70x3-01`, 3 x Titan V (sm_70, GV100), built with
`scripts/acpp_build.sh cuda:sm_70 s3a_v70`.  One binary, one seed, 20,000
steps, same case as everything above:

```
flat  28.1 s   711 steps/s   SYCL report: 451987 calls, kernel 12.7 s, data movement 14.4 s
coop  20.6 s   969 steps/s   SYCL report: 184507 launches, kernel 7.3 s, data movement 12.4 s
PDB: IDENTICAL, sha256 f8686894420803bd8c1494909c2269cb9301667765444189a81c33843c82afbf
```

That hash is the same one the 4090 produces.  The cooperative search is
bit-identical to the flat path **across two architectures**, and the residue
level test agrees: 3300 cases, 0 mismatched, on sm_70.

**The kernel halves**, which is the fp64 diagnosis tested directly:

| same 111,761,172 pairs, one launch per residue | kernel time |
|---|---:|
| RTX 4090, 2 fp64 ops/cycle/SM | 14.2 s |
| Titan V, 32 fp64 ops/cycle/SM | **7.3 s** |

And the per-pair slope from the timing mode drops with it: 0.117 us per pair per
residue on the 4090 against 0.016 on the Titan V, 7.4x cheaper, for a card whose
fp64 ratio is 16x better.  Nothing else about the kernel changed.

So on the Titan V the cooperative path is **1.36x faster than the flat path**,
and the flat path is slower there for a second, independent reason: submissions
cost 2.5x what they cost on the 4090.  The flat call is 60 us of SYCL time
(28 kernel + 32 data movement) against 17 us on the 4090, and the cooperative
launch is 107 us against 103.

### What stage 3 projects to on the Titan V (computed, not measured)

```
device work          7.3 s - 184,507 x ~11 us of launch floor   5.3 s
launch floor         ~15,400 x 11 us                            0.17 s
transfers            ~15,400 x 70 us (7 memcpys -> 2)           1.1 s
host-side backbone work, now on one SM                          0.5-1 s
```
= **6.6-7.5 s against the flat path's 28.1 s, or 3.7x to 4.3x.**  The transfers
are the swing term and they are the one number stage 3 removes outright: on
this card the flat path spends 14.4 s of its 28.1 s moving data, because
AdaptiveCpp's per-submission cost on Volta is what it is.  Unlike the 4090
estimate, the uncertainty here is in the size of the win, not in its sign.

### Group size is card-specific, and exceeding it is silent

`cuobjdump -res-usage` on the cooperative kernel:

| target | registers | largest correct group | measured |
|---|---:|---:|---|
| `cuda:sm_89` (4090) | 58 | 1024 | 64, 128, 256, 512, 891, 1024 all identical to flat |
| `cuda:sm_70` (Titan V) | 96 | **640** | 128, 256, 512, 640 identical; 672 and 704 produce a different PDB |

96 x 672 = 64,512 looks like it fits the 65,536-register file and does not;
640 x 96 = 61,440 does.  The failure is silent, leaves zeroed outputs, and
produces the *same* garbage trajectory hash (`76873c56...`) that the 4090
produced when 80 registers overflowed at 891 — a launch that never happens
looks the same on both cards.  `ADCP_COOP_WG` is a hazard above these numbers;
`s3a_sweep.sh` checks every run against the flat output, which is why the two
bad sizes were caught rather than measured as "slower".

### Recommendation

* **Titan V / any card with real fp64**: the cooperative shape is the right
  one, it already wins by 1.36x, and the chain kernel is worth building — that
  is where the plan's 4x is.
* **RTX 4090 / any 1/64-fp64 consumer card**: keep the flat path.  The same
  kernel is fp64 bound there and loses.  If a chain has to be resident on such
  a card, the clash test has to come off the fp64 pipe first (section 3), and
  the many-chain case does not need the chain resident in one group anyway.

## 8. What an fp32 clash test would cost in precision, and why it need not cost anything

Section 7 ends with "keep the flat path on a 1/64-fp64 card", which raises the
question the fp64 roof makes obvious: how much precision would testing the
clash in fp32 actually cost?  Measured, with `-DCLASH_F32_STATS` (counters in
`energy.c`, arithmetic in `clash_query()`), on the 50,000-step `make check`
case:

```
CLASH_F32_STATS: 2290624280 point-tests, 30 fp32/fp64 decisions differ (1.31e-08)
CLASH_F32_STATS: flipped decisions up to 5.86e-06 from the cutoff; 0 of them outside 1e-2
CLASH_F32_STATS: within 1e-3 of the cutoff 8930 (3.9e-06), 1e-2 82664 (3.61e-05),
                 1e-1 904292 (0.000395), 1.0 9261243 (0.00404)
```

Two things follow.

**One: the naive change is Track B, and its cost is the ensemble, not the
precision.**  30 decisions in 2.29 billion is 1.3e-8, and every one of them sits
within 5.9e-6 of the cutoff — the fp32 error, with nothing amplifying it.  But
a flipped decision moves that rotamer's score by 6.5 (11 kcal/mol, the clash
penalty), which is enough to change the argmin, and the chain is chaotic: 30 of
them in 50,000 steps is a different trajectory, `make check` fails, and the
question "does it dock worse" can only be answered by 30-40 pools per arm.  That
budget is currently reserved for the transopt candidate in
`docs/device-chain.md`, so spending it here is a real decision, not a free one.

**Two: it does not have to be spent.**  The fp32 error is bounded, the bound is
measurable, and outside it the two tests *cannot* disagree — so the fast path
can be exact by construction:

```
f2 = fp32 squared distance
if      f2 < 4.84 - band   -> no clash, decided (fp64 would agree)
else if f2 > 4.84 + band   -> clash,    decided (fp64 would agree)
else                       -> recompute in fp64, exactly as today
```

With `band = 1e-2` — 1700x the largest flip distance actually observed, and
still ~350x the fp64 rounding it has to cover even for 1000 A coordinates — the
fallback rate is **3.6e-5**: 99.996% of the clash tests move to the fp32 pipe
and the golden hash does not move, because every fallback computes what the
current code computes.  A tighter 1e-3 band still covers the measured flips
with 170x of margin and falls back 3.9e-6 of the time.

That makes it **Track A**, verifiable by `make check` rather than by an
ensemble, and it is the change section 7 asks for.  On the 4090 the clash is
about 60% of the cooperative kernel's per-pair cost (the `ind` 0 -> 21 slope is
0.077 -> 0.118 us per pair for 7 points; the engine runs 21 points), and
measured at 2.4 of the SM's 2 fp64 ops/cycle it is exactly what the roof is
made of.  Moving 99.996% of it to a pipe with 64x the rate should take that
kernel from 14.2 s to roughly 6-7 s, which would put the cooperative path ahead
of the flat path on the 4090 as well — **computed, not measured; it has not
been built.**  The same trick applies to the host's AVX2 `clash_query`, where
the clash is 21.4% of the CPU profile.

Left in the tree as the instrument it is: `-DCLASH_F32_STATS` counts the flips
and the distance band, and prints at exit.

## 9. The fp32 clash fast path, built and measured on both cards

`clash_scan_f32()` (energy_device.h) makes the clash decision in fp32 whenever
fp32 can make it, and in fp64 inside a band around the cutoff where it cannot.
The band is the derived bound on the fp32 error, so the decision is the one
fp64 would have made: not an approximation, the same answer reached on a
cheaper pipe.  `ADCP_CLASH_F32=1` selects it for the cooperative search;
`ADCP_CLASH_F32=0` keeps the fp64 scan.  **Off by default**, for the reason
below.

Verified, in four independent ways:

* `scripts/sycl/test_clash_f32.c`: 2.6M cases against a fp64-only reference —
  random with coordinate magnitudes spread over 0.1 to 1000 A, and adversarial
  cases built to put d2 exactly on the cutoff (0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1
  away), near the origin and 1000 A from it.  `0 mismatched`, with 347,908
  cases landing in the band and taking the fp64 path.
* `make check`, the same golden hash.
* The 20,000-step 3NJG run: `f8686894...` on both cards, byte for byte.
* `test_coop.cpp` on both cards: the cooperative search now uses fp32 and the
  flat kernel it is compared against uses fp64, so the 3,300-case comparison in
  section 2 became an independent check of the fast path. `0 mismatched`.

Measured effect — and it is not the same on the two cards, which is the whole
point of it being a switch:

| cooperative kernel, 111,761,172 pairs | fp64 scan | fp32 fast path |
|---|---:|---:|
| RTX 4090 (fp64 at 1/64 rate) | 14.2 s | **9.6 s** (-32%) |
| Titan V (fp64 at 1/2 rate) | 7.1 s | 10.8 s (+52%) |

End to end, 20,000 steps:

| | flat | coop, fp64 scan | coop, fp32 scan |
|---|---:|---:|---:|
| RTX 4090 | 1426-1444 | 1043 (0.72x) | **1372 (0.96x)** |
| Titan V | 711 | **969 (1.36x)** | 831 (1.17x) |

Both cards' outputs are `f8686894...` in every column.

**The fast path is used by the cooperative search only, and that split is
itself a measurement.**  Applied to `clash_scan()` as well — so the flat kernel
got it too — the flat staging kernel went from 7.6 s to 8.3 s on the 4090
(-9%) while the cooperative one kept its gain.  The flat kernel is latency
bound, not fp64 bound: there the conversions of `setCoords` to fp32 and the
bound's arithmetic are simply more work, and moving the fallback out of the hot
loop did not change that.  So `clash_scan()` is unchanged, byte for byte, and
the flat path on both cards is untouched (7.7 s / 12.6 s).

### What it does to stage 3 (computed, not measured)

The fp32 path removes a third of the cooperative kernel's device work, which is
exactly the term stage 3 cannot remove, so it changes the projection:

* **RTX 4090**: device work 9.6 - 3.0 s of launch floor = 6.6 s; plus ~15,400
  launches of floor and transfers (0.5 s) is **~7.2 s against the flat path's
  13.4 s, or 1.9x** — where section 4 had it at a tie.
* **Titan V** (fp64 scan, since fp32 loses there): 7.1 - 2.0 = 5.1 s, plus 1.3 s
  is **~6.4 s against 28.1 s, or 4.4x**.

So the chain kernel is worth building on both cards now, with the clash scan
chosen per card.  The switch is the honest form of that until something
measures the device's fp64:fp32 ratio at startup and picks — which is the
obvious next step, and the one place where a default is still being assumed
rather than measured.

## 10. The fp32 clash is a device technique: on a CPU it costs 1.63x

Section 9's fast path exists because an AD102 SM runs fp64 at 2 ops/cycle
against 128 for fp32.  A CPU does not: it issues fp64 and fp32 at the same rate
and only the vector width differs (4 doubles against 8 floats in AVX2).  The
bound that makes the fast path exact costs about ten extra vector instructions
per batch, so on a CPU the width cannot pay for it.  Measured, 50,000 steps,
node17, interleaved A/B on the same node:

| native build | wall | note |
|---|---:|---|
| before, fp64 scan | 15.29 s | |
| after, fp64 scan, fp32 path present but off | 15.16 s | the default is unchanged |
| `-DCLASH_F32_CPU`, fp32 scan | **24.70 s** | **1.63x slower** |

All three produce the same PDB, byte for byte, and `make check` passes either
way -- it is exact, it is just not faster.  The instruction count predicts it:
about 2.5 vector instructions per point for the fp64 scan against ~3.9 for the
fp32 one (three double-to-float conversions, six absolute values and the
bound's multiply-adds per batch of eight).  3.9/2.5 = 1.55, measured 1.63.

So `clash_query_f32()` stays in the header, is covered by
`scripts/sycl/test_clash_f32.c` (2.6M cases, adversarial on-cutoff included),
and is off unless `-DCLASH_F32_CPU` is defined.  `clash_scan_f32()` -- the
interleaved, device-side one -- is what the cooperative and chain kernels use,
and it is worth 32% there.

The general rule, and the reason the port cannot reuse CPU intuition: **the
same construction is a win where fp64 is starved and a loss where it is not.**
It is the same lesson the two cards taught in section 7, one level down.

### What the CPU profile says now, and why it is the narrowing priority list

Advisor survey of the native build, 30,000 steps, 10.66 s total (node17):

| where | time | share |
|---|---:|---:|
| grid interpolation in `gridenergy` (inferred: the rotamer loop's total less its self time less the clash loop) | ~4.69 s | ~44% |
| the AVX2 SoA clash loop | 2.89 s | 27% |
| the rotamer loop's own scalar work: transform, bound test, `tc` stores | 2.07 s | 19% |
| everything else (MC step, transopt, `coordsSet`, setup) | ~1.0 s | 9% |

The three top items are the same three that meet the fp64 roof on the device,
so this profile doubles as the priority order for narrowing: interpolation
first, then the clash (already done there), then the transform.  It also says
what is left on the CPU: **nothing that does not change the numbers.**  The
clash was the last exact candidate, and it lost.  The interpolation's remaining
win is to store the maps as float -- half the bytes, no conversions, and 8-wide
arithmetic -- which is level 1 of docs/fp-precision-survey.md and needs the
ensemble calibration before it can be used.


## The pre-3a plan, kept because it is the design this document measures

Recovered from `docs/HANDOVER.md` as it stood at `dd88971`, where it had been
kept for context after stage 3a was written.  Its premise -- that the chain
kernel was not worth building -- was overtaken by the measurements in this
document: the kernel was built, is byte-identical, is the device default, and
lifted the 32-process aggregate from 5,028 to 37,672 steps/s.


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
