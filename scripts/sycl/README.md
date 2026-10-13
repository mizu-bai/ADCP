# The SYCL path: how to build it, and what is here

`build.sh` is the only thing needed to rebuild the engine with the SYCL
backend.  It prints the md5 of every source file it compiles **before** it
compiles them, which is the part that matters — see the note at the bottom.

```sh
scripts/sycl/build.sh cuda:sm_89 mylabel      # NVIDIA, ahead-of-time
scripts/sycl/build.sh generic mylabel         # portable, JIT at run time
```

Requires AdaptiveCpp (`acpp`), which is not in the tree.  On this cluster it is
a conda environment: `~/conda/envs/acpp-env`, installed from the conda-forge
mirror because the cluster has no direct internet.  The build needs the system
GCC 11 headers (`--gcc-toolchain=/usr`), because the conda environment ships GCC
16 headers that clang 16 cannot parse, and a CUDA toolkit clang 16 knows about
(11.8).

## The other files

`factor_gridenergy.py` and `share_clash.py` are the scripts that moved the
physics out of `sycl_score.cpp` and into `energy_device.h`.  They are kept for
the record; the result is committed, so they do not need running.

## Why the hash line exists

A day went into measurements of a file that had never reached the build machine.
The sync pattern was `*.h *.c` and the SYCL file is `sycl_score.cpp`, so it was
never in the archive, and every build compiled whatever happened to be sitting
there.  Three consecutive readings came back 948, 952, 952 steps/s — stable
enough to look credible — and all three were the same stale source.  The binary
hash did change, because the binary was rebuilt; it had just been rebuilt from
the wrong file.

A build that succeeds against the wrong input is harder to notice than one that
fails, so `build.sh` states what it read.  If a number moves without a commit to
explain it, compare the fingerprint lines first.
