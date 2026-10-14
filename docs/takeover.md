# Norms for taking over

Not a description of the project -- that is in `HANDOVER.md`.  These are the rules
of engagement.  Follow them literally; they exist because each was paid for.

## Read, then act

1. Read `HANDOVER.md` sections 4 and 7, `device-resident-loop.md` and
   `precision-protocol.md` before your first edit.  In that order.
2. Never ask for, and never trust, a summary of an earlier conversation.  Read
   the repository instead: it is the memory.
3. Do not start work that is not the next action in `HANDOVER.md` section 7.  If
   you think the order is wrong, say so and stop; do not improvise.

## Verify, then believe

4. Before trusting any state: `git log --oneline -15`, `make check` (it must
   print `a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f`), and
   `./adcp_sync.sh full` from the mac.
5. A gate that fails means **your change is wrong**, not that the baseline is
   stale.  Never `make rebaseline`, never relax a threshold, never skip a step to
   get past a red gate.  Stop and report.
6. Never report a result you did not observe, or a job you did not submit.

## Edit

7. Read the file you are about to change.  Act on what it says, never on what you
   remember.
8. Assert the anchor text and the replacement count of every edit.  Take values
   from the committed text, never from a line number in a file that has been
   edited.  Recompute indices after any length-changing insertion.
9. One gated increment at a time: edit, build, gate, **commit**, then the next.
   Never leave gated work uncommitted in a file you are about to touch again.

## Spend

10. The machine time is the user's.  A single-process probe costs seconds; a pool
    costs node-hours.  Probe while iterating; run pools only to grant an ensemble
    licence.
11. Everything goes through `sbatch` on the cluster; the compute nodes are not
    reachable from your session, so ask the user for anything that needs one.
12. Say what you submitted and where.  Do not start long jobs the user has not
    been told about.

## Do not relitigate

13. Settled: fp32 clash is kept; levels 1a and 1b are rejected; the precision
    line is closed; K replicas in one process is dead on this stack; the device
    bottleneck is dispatch; the GPU path is 0.56x a CPU node and is not for
    production; the resident kernel is the only route left, `Opt == 1` only.
14. Anything that moves floating point is Track B and needs the ensemble licence
    in `precision-protocol.md`.  Anything else must be bit-identical.

## A rule this project learned the hard way (2026-10-15)

`make check` runs the existing `adcp_Linux-x86_64`; it only rebuilds if make
believes the sources are newer.  A tree synced from another machine can carry
mtimes that make it skip the build, and then the gate reports the hash of an
OLD binary -- a false green.  Step 81 of A1 passed that way and was wrong: the
gate said ok, and a forced rebuild said 2e509b05, deterministically.

So: before trusting `make check`, force the rebuild --

    rm -f adcp_Linux-x86_64 && make adcp_Linux-x86_64 && make check

or at least confirm the binary's mtime is newer than every source file.  A
mismatch should also be read twice: it can be a stale binary rather than a
changed trajectory, and the two need different responses.
