# The MPI build: parallel tempering, evaluated and not adopted

`make peptmpi` produces `adcp_mpi` from the same sources plus `random16.c` and
`-DPARALLEL`. It is a **different sampling algorithm**, not a parallelised
version of the default one, and it does not fit the driver contract in
`PIPELINE.md`. It is left buildable for reference; nothing in the production
path uses it.

## What it actually does

`main.c` under `-DPARALLEL`:

```
MPI_Init; MPI_Comm_rank -> rank
each rank reads a different initial conformation   (i < rank)
each rank gets its own thermobeta                  ("Rank = %d  ThermoBeta = %f")
replica exchange via thermoswap()
only the lowest-temperature rank (thermobeta == beta1) runs the normal path
outputs:  <rank>_last.pdb  per rank, and every rank appends to the -o file
```

So `mpirun -np N` means **N temperatures exchanging conformations**, i.e.
parallel tempering. The default engine is Nested Sampling (`nestedsampling()`,
energy-threshold shrinkage). Those are different statistical frameworks, so
swapping one for the other changes what the program computes, not just how fast
it computes it.

## How to run it

```sh
mpirun -np 20 adcp_mpi -t <target>.trg <sequence> -r 1x1000000 \
    -p 'Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0' \
    -s 100000 -o m.pdb
```

The working directory needs what the engine always needs: the unpacked
`rigidReceptor.*.map` files, `transpoints`, `ramaprob.data`, `constrains`.

## Measured, 2HPL, 1M steps per rank

| | serial (1 run) | MPI (20 ranks) |
|---|---:|---:|
| wall clock | 26 s | 36 s |
| total steps | 1M | **20M** (20x the work) |
| pool size | 148 | 160 |
| best DockQ in pool | 0.548 | 0.560 |
| median DockQ in pool | **0.340** | 0.316 |
| worst DockQ in pool | **0.247** | 0.190 |
| best target energy | **-17.34** | -15.58 |

Twenty times the compute buys +0.012 on the best pose while the median and the
worst pose get worse. The temperature ladder in this build runs from beta 1.0
down to about 0.6 across 20 ranks; whether a different ladder would help was
not explored, because the median moving the wrong way is not encouraging.

## Why it is not wired into the pipeline

1. **It changes the algorithm.** Per the two-track rule, that makes it a
   behaviour change to be judged on DockQ with fixed steps and seeds -- and the
   measurement above says it does not win.
2. **Its output does not match the contract.** `runADCP.py` needs
   `<job>_<n>.pdb` plus a `best target energy` line per run in
   `<job>_<n>.out`, and `clusterADCP.py` needs the results table that the
   normal engine prints. The MPI build writes `<rank>_last.pdb` and appends
   every rank to one `-o` file, and prints no results table. Adopting it would
   mean changing the Python driver, which is deliberately out of bounds here.
3. **There is no speed argument for it either.** It is N-way parallel like the
   current 20-process scheme, with replica-exchange communication on top, so it
   cannot be faster; the only question was accuracy, and it does not answer it
   favourably.

## History

The swapping work is from 2018-05 (`d233834 initialize with swapping version`,
`8a82f2f test swapping with more individuals`, `8a6bffd rewrite the main loop,
now only one loop`) and the last swap-related commit is `d0ce892` (2018-10).
The 2019-02 commit `8db1393 modify Makefile to only compile adcp` then narrowed
the build to the default target. The 2019 release binary contains **no MPI
symbols at all** (`nm | grep -c MPI_` = 0), the shipped `install.sh` never calls
`make`, and `runADCP.py` never mentions MPI -- so this path was never part of a
release. Dropping it looks deliberate, and the measurement here agrees with
that call.
