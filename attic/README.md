# attic — code that is not part of the build

These files are kept for reference but are **not compiled**. They were moved
out of the top level so that "what actually runs" is unambiguous.

Nothing here is referenced by the live sources, by any live header, or by the
Makefile (verified by symbol and include scanning plus a clean rebuild).

| file | lines | what it is |
|---|---|---|
| `cdlearn.c` / `cdlearn.h` | 920 | "CD learn" parameter-learning driver; needs a GUI-era workflow |
| `metropolis_old.c` | 626 | previous Metropolis implementation, superseded by `metropolis.c` |
| `pauling.c` | 291 | Pauling-style bond angle helpers |
| `dssp2cm.c` | 277 | DSSP secondary structure -> contact map converter |
| `ramachandran.c` | 237 | Ramachandran plot utilities |
| `cm.c` | 236 | contact map tools (`.cm`/`.pbm` I/O) |
| `bfactor.c` | 160 | B-factor analysis |
| `oops.c` | 154 | misc helpers |
| `statistics.c` | 113 | histogram/statistics helpers |
| `mergie.c` | 64 | merge utility |
| `nma.h` | 14 | orphan header, included by nothing |

`random16.c` / `random16.h` are **not** here: they are used by the MPI build
(`make peptmpi`), which defines `-DPARALLEL`.

To resurrect anything, move it back and add it to `SERIAL_SRC` in the Makefile,
then check for duplicate symbols — several of these define functions that also
exist in the live sources (which is why they cannot simply be compiled in).
