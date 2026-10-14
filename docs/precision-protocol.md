# Does this change move the ensemble?  A protocol, not an opinion

Copy this into a fresh session.  It is the whole method, with the file names and
the thresholds that were actually used.

## 0. The rule

A change that moves floating-point results **cannot** be judged by one run, and
**cannot** be judged by byte comparison.  Judge it by the pool: pair a seed's two
arms, and ask whether the *reported observables* moved.  If they did not move,
and the decision counters' paired mean is inside two standard errors, the change
is a re-draw, not a drift.

## 1. Which track

* **Track A** -- scheduling, pruning, data layout, the device port.  It must be
  **bit-identical**: `make check` prints the golden hash
  `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f`.  If it
  matches, you are done; if it does not, the change is wrong, not the baseline.
  **Never run `make rebaseline`** for a change that was supposed to be neutral.
  For the SYCL side, `make check` does not cover it (that file only enters the
  device build), so the gate is `scripts/analysis/compare_arms.sh <old> <new>`:
  it demands byte-identical output and identical counters.
* **Track B** -- anything that changes rounding, the RNG, or the algorithm.  It
  needs the licence below.

## 2. Build the arms

One suite per engine, because the wrapper hardcodes its path:

```sh
bash scripts/analysis/install_1b_suite.sh          # pattern for a new arm
# each pool job asserts its engine:  export ADCP_EXPECT_MD5=<md5 -c1-10 of the engine>
bash scripts/analysis/submit_1b_pools.sh           # 30 pools, seeds 700000-990000
```

Each arm gets its **own** pool directory (`poolcheck/<arm>_<seed>/`); two arms
writing one directory is how a batch gets silently voided.

## 3. The control arm is not optional

One arm must be **the current engine unchanged**.  It has to reproduce the stored
baseline **30 of 30 pools byte for byte**.  If it does not, the pipeline is
broken -- stop and fix that, and do not interpret anything else.  (On 2026-10-14
it was 30/30, which is what makes the other arm's numbers mean anything.)

## 4. Compare four levels, in this order

```sh
cd ~/MetaNovas
python3 scripts/arm_counters.py  fp64stats <arm>   # decision counters, paired by seed
python3 scripts/arm_compare.py   ~/MetaNovas/poolcheck <arm>   # score / ref.rmsd / DockQ
python3 scripts/analysis/pose_vs_bytes.py <arm>    # ATOM-level pose identity
python3 scripts/analysis/candidate_distributions.py  # ~100k candidate poses per arm
```

1. **Reported observables** (score, ref. rmsd, DockQ).  These must be
   **identical**: the paired difference's SD should be exactly 0.0000.  If the
   SD is zero and the mean is zero, nothing the engine *reports* moved.
2. **Poses.**  Compare the ATOM records only.  **Byte identity is the wrong
   lens**: the energies are printed at six decimals, so a 1e-6 shift makes every
   file differ while every pose is untouched.  Expect most replicas identical
   (1a: 18.7 of 20; 1b: 12.3 of 20) and, for the best changes, whole pools with
   all 20 identical.
3. **Decision counters** (moves, accept, transaccept, transopt calls/steps/
   commits).  **Pair by seed** and require |mean| < 2 SE.  Sign mix matters more
   than the mean: a systematic gate shows up as a one-sided shift.
4. **Candidate distributions** -- every MODEL of every replica, CA-RMSD to the
   native peptide.  Report the median, the p10/p90, the fraction under 2 A, and
   the good-pose *count per pool*, **paired**.  Also check the pool reach: how
   many pools contain any pose under 2 A.

## 5. Speed, separately

Timing uses the **engine's own seconds**, not the pool's wall clock: the wall
includes the driver's clustering and the queue.  `scripts/analysis/engine_seconds.sh`.
On the GPU, every job needs `ADCP_SYCL_DEVICE=gpu` and a device assertion
(`docs/HANDOVER.md` section 4); a job without it measures the CPU.

## 6. What the answer looks like, from the worked example

Level 1a (float grid maps), 30 paired pools, 20 replicas of 1M steps:

| | |
|---|---|
| control arm | 30/30 pools byte-identical to the stored baseline |
| score, ref. rmsd, DockQ | paired difference **+0.0000, SD 0.0000** |
| poses | 18.7 of 20 replicas ATOM-identical; 10 of 30 pools fully untouched |
| acceptance rate | mean **-0.000253**, SE 0.000205 -> **1.23 sigma** |
| good-pose count | 65.8 against 61.8, paired **1.59 sigma** |
| **verdict** | no drift -- and no speed either (CPU engine seconds 1.0419, GPU kernel 3.7 -> 3.6 s), so it was rejected |

Level 1b (float interpolation) came out the same way at 1.32 sigma, with 3.6x
the perturbation (12.3 of 20 poses, 2,965 energy lines per pool against 814) and
a neutral CPU time -- also rejected.

## 7. Traps, each of which cost real time

* **Byte identity is not the test.**  See level 2 above; the first plot drawn
  from it was wrong and had to be redrawn counting ATOM records separately.
* **Never judge from one run or one seed.**  The engine is deterministic, so a
  paired comparison has *zero* null spread: any non-zero difference is real, and
  a single unpaired pair is meaningless.
* **Pair by seed, always.**  The same good-pose count read unpaired looks like
  3.3 sigma and paired is 1.59 sigma.
* **Check the engine's fingerprint in the log head** before trusting a pool
  result; a batch once ran the wrong engine twice.
* **A pool is ~300 s of a CPU node; a single-process probe is seconds.**  Prefer
  probes while iterating, pools only for the licence.
* Machine constraints -- where to run, how to submit, what fails silently -- are
  in `docs/HANDOVER.md` section 4.  Read it before running anything.
