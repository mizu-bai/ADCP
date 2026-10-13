# How ADCP is driven, and the contract between the C engine and the Python

`adcp_Linux-x86_64` (C) and the ADFRsuite Python wrappers talk to each other
**entirely through files and through stdout/stderr**. There is no FFI, no
socket, no shared memory, no stdin protocol. The C engine does not know that
Python exists; it only knows a few fixed filenames and a command line.

That is why the binary can be swapped out (a rebuilt or instrumented engine
works with the stock Python unchanged), and why replacing the engine — with
an MPI build, a GPU batch runner, anything — only requires reproducing the
files and the few parsed lines listed under *Contract* below.

## Call chain

```
bin/adcp                              POSIX sh; only sets ADS_ROOT / PATH / LD_LIBRARY_PATH
  `- exec python2.7 CCSBpckgs/ADCP/runADCP.py "$@"

     runADCP.py
       |- unpacks <target>.trg (a zip) -> rigidReceptor.*.map, translationPoints.npy
       |- copies the .map files into the working directory
       |- rewrites translationPoints.npy -> transpoints   (plain text)
       |- writes constrains                               (plain text)
       |- copies ramaprob.data if it is missing
       |- launches N independent engine processes   <-- the only Python -> C step
       |     subprocess.Popen(" ".join(argv), stdout=outfile, stderr=outfile,
       |                      shell=True, cwd=os.getcwd())
       |- polls proc.poll(); keeps at most `ncpu` running
       |- greps "best target energy" out of each <job>_<n>.out
       |- concatenates the <job>_<n>.pdb files whose energy is within
       |  (best + 20) into <job>.pdb                       (shutil.copyfileobj)
       `- from clusterADCP import clusterADCP; runner(**kw)   <-- same process, not a subprocess
```

Each run is a **separate OS process**, one peptide chain each. There is no
communication between runs; that is what makes the driver trivial to replace
and, incidentally, what makes the parallelism easy to move onto a GPU.

## The command line the driver builds

```python
self._argv = ["%s/%s -t 2" % (self._ADFRpath, binaryName)]  # note: ONE string, path + "-t 2"
argv.append(sequence)                    # or  "-f", some.pdb
argv.append("-r"); argv.append("1x%d" % numSteps)
argv.append(ADCPDefaultOptions)          # "-p Bias=NULL,external=5,constrains,1.0,1.0[,external2=..][,SSbond=..],Opt=1,0.25,0.75,0.0"
argv.extend(["-s", "-1", "-o", jobName, " "])
...
argv[-4] = str(seed + jobNum - 1)        # per-run seed, addressed BY INDEX
argv[-2] = "%s_%d.pdb" % (jobName, jobNum)
```

so the shell ends up running

```
<ADS_ROOT>/bin/adcp_Linux-x86_64 -t 2 <sequence> -r 1x<steps> -p <options> -s <seed> -o <job>_<n>.pdb
```

Lower-case sequence letters are the standard L-amino acids; upper case selects
the D forms (`runADCP.py` has a `partition` option that flips the case).

## Contract

### Python -> C: files with fixed names in the working directory

| file | format | written by |
|---|---|---|
| `rigidReceptor.<element>.map` | binary AutoDock grid map, read in `energy.c:gridmap_initialise()` | unpacked from `.trg` |
| `transpoints` | text: first line = point count, then one `x y z` per line (`%7.3f`, space separated) | derived from `translationPoints.npy` |
| `constrains` | text: residue numbers to constrain, one per line (normally just `1`) | written directly |
| `ramaprob.data` | text table | copied from `$ADS_ROOT/CCSBpckgs/ADCP/` |

`transpoints` is what actually bounds the search: ADCP only ever starts
translations at those points, and they come from AutoSite fill points inside
the box that `agfr` computed. If `agfr` had `-l ligand.pdbqt`, the box hugs
that ligand, i.e. the run is *site-known*; without `-l` the box covers the
whole receptor.

### C -> Python: files

| file | contents |
|---|---|
| `<job>_<n>.pdb` | one `MODEL`/`ENDMDL` block per accepted pose, `ATOM` records (backbone first, then side chains, residue numbering restarts at 1 for the side-chain block), plus `REMARK ENERGY <f>` per model |
| `<job>_<n>.out` | the engine's stdout+stderr for that run |

### C -> Python: the lines that are actually parsed

| string | where | parsed by |
|---|---|---|
| `best target energy %g` | stderr | `runADCP.py` (to rank runs) |
| `Energy = totalE <f> ( diagnolE <f> extE <f> firstlastE <f>) Rotamers: ...` | in the PDB, written *after* each `ENDMDL` | `clusterADCP.py:getEnergy()` |
| `-+- TEST BLOCK <step> -+-` | in the PDB, before each model | nothing, but it carries the MC step index |
| the cluster table | stdout of `clusterADCP.py` | humans |

`clusterADCP.py` does not use `totalE` directly: with the default weights
`Opt=1,0.25,0.75,0.0` it recomputes the ranking energy as
`extE_effective = 0.25 * totalE + 0.75 * extE`, and the "affinity" column of
the results table is that value multiplied by 0.59219 to report kcal/mol.
Clusters are seeded in order of it, so **mode 1 is simply the pose family with
the lowest `extE_effective`** — the ranking is entirely a property of the
scoring function, not of any clustering heuristic.

## Fragile spots worth knowing about

* `" ".join(argv)` with `shell=True`, and `_argv[0]` being one string that
  contains both the binary path and `-t 2`. Any path containing a space breaks it.
* Parameters are addressed by negative index (`argv[-4]`, `argv[-2]`,
  `argv[-1]`); adding or removing an option anywhere shifts them silently.
* `clusterADCP.py` is imported into the driver's process rather than run as a
  subprocess, so driver and analysis state share one interpreter.
* The engine writes its `Energy =` record *after* `ENDMDL`, not inside the
  model block. Anything that parses these files has to expect that order.
* A peptide given as a sequence must be at least **5 residues**; 4-mers abort
  with `Something has gone wrong.  Maybe too short chains?` (or a segfault)
  in both the stock release and this tree. `metropolis.c` builds an MC lookup
  table that assumes a four-bond crankshaft move exists.
* `agfr` decides the search box: `boxMode=receptor` is the default *unless*
  `-l/--ligand` is given, in which case it becomes `boxMode=ligand`. Passing
  the native ligand is what turns a run into site-known docking.

## Replacing the engine

Anything that produces the files and the parsed lines above can substitute for
`adcp_Linux-x86_64`. In particular:

* the **MPI build** (`make peptmpi`) exists, compiles and runs — it implements
  parallel tempering (`thermoset`/`thermoswap`); `runADCP.py` does not use it,
  it launches independent serial processes instead.  Measured against the
  serial engine it is slower per unit of accuracy and its output does not
  satisfy the contract above, so it is kept buildable for reference only; see
  `docs/mpi-parallel-tempering.md` for the numbers and the reasoning;
* because each run is independent, the natural unit of parallelism is *many
  chains*, not one chain: the current driver already treats a run as a black
  box.  That makes the schedule matter more than the engine does -- replicas
  should be at least the node's core count, since the driver runs
  `min(nbRuns, ncpu)` of them concurrently and a 20-replica job therefore uses
  half of a 40-core node, and each docking should own its node, because
  `runADCP.py` detects cores itself and ignores the Slurm allocation.
  `docs/throughput.md` has those measurements, the pool counts behind the
  15%-against-0% failure rate, and why the GPU port is limited by submission
  count rather than by fp64 throughput or by the card.
