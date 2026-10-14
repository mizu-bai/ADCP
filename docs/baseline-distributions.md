# The baseline distributions, and what resolution they give the calibration

Drawn from data that already existed: 90 stored pools on 3NJG (30 seed bases x
three configurations), no engine runs.  `scripts/analysis/pool_distributions.py`
draws them into `~/MetaNovas/figs/`; the numbers below are its summary.

| configuration | pools | reported score (mean +- SD) | ref. rmsd of the reported pose | DockQ of the reported pose | above 0.23 |
|---|---:|---|---|---|---:|
| 20 x 1M steps | 30 | -23.683 +- 1.156 | 2.10 (SD 2.14) | **0.802 +- 0.136** | 29/30 |
| 20 x 4M steps | 30 | -25.030 +- 0.439 | 1.42 (SD 0.27) | **0.859 +- 0.036** | 30/30 |
| 80 x 1M steps | 30 | -24.593 +- 0.406 | 1.44 (SD 0.23) | **0.853 +- 0.027** | 30/30 |

Four times the sampling moves the mean DockQ by +0.05 and, more usefully, takes
the pool-to-pool spread from 0.136 to 0.027 -- a factor of five -- and removes
the one outright failure.  The paired view (figure 5, right) makes the mechanism
plain: at the same seed base the 80 x 1M and 20 x 4M arms sit flat and high
wherever the 20 x 1M arm dips, so the failures of the smaller budget are budget
failures, not seed luck.

## Why this is the number the precision calibration needed

The engine is deterministic (measured: same binary, same seed, same inputs gives
byte-identical output), so a comparison that fixes the seed bases has **no null
spread at all**: every non-zero paired difference is a real consequence of the
change, and the only question is whether the differences look like a re-draw
(mean zero) or a bias (mean non-zero).

That question is answerable at these pool sizes:

| baseline | pool-to-pool SD | SE of a 30-pool mean | systematic shift detectable at 2 sigma |
|---|---:|---:|---:|
| 20 x 1M | 0.136 | 0.025 | ~0.05 |
| 20 x 4M | 0.036 | 0.007 | ~0.013 |
| **80 x 1M** | **0.027** | **0.005** | **~0.010** |

So a narrowed arm run at 80 x 1M, compared against the same 30 seed bases, would
detect a systematic DockQ shift of about 0.01 -- an order of magnitude finer than
the w = 0.15 effect that mattered enough to be re-measured, and far finer than
the 0.05 that a DockQ ensemble was previously assumed to cost.

What that does *not* license is the smooth energy-shift argument: a 1e-6 change
in every energy moves beta*dE by 1e-6 and no ensemble will ever see it.  The
ensemble's job is to catch a change in the rate at which the one-sided
structural gates fire (docs/fp-decisions.md 3), and at these spread levels it can
do that too.

## Figures

| file | what it shows |
|---|---|
| `1_score_per_pool.png` | the reported score per pool, by configuration |
| `2_rmsd_per_pool.png` | quality of the reported pose, by configuration |
| `3_score_vs_seed.png` | score against seed base: the spread that pairing removes |
| `4_within_pool.png` | the 20 replicas' best energies inside a pool |
| `5_dockq.png` | DockQ against rmsd for all 90 pools, and the paired view across configurations |
