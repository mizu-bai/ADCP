# Taking over mid-stream

For a model arriving cold, with no access to the conversation that produced the
current state.  The short version: the repository is the memory, the gates are
the judge, and neither depends on remembering anything.

## Read first, in this order

1. `docs/HANDOVER.md` section 4 -- the operating manual: which hosts, how to
   submit, what fails silently.
2. `docs/HANDOVER.md` section 7 -- one page: where things are, the next action,
   the disciplines.
3. `docs/device-resident-loop.md` -- the plan you are executing, its phases and
   the gate for each.
4. `docs/precision-protocol.md` -- how to judge anything that moves floating
   point, which is Track B and needs the ensemble licence.

Do not ask for, and do not trust, a summary of the previous conversation.  Today
proved why: every one of five bugs came from acting on a remembered specific
instead of a checked one, and a summary loses exactly the verbatim details that
matter.

## Verify before believing

```sh
cd ~/MetaNovas/ADCP-vibe
git log --oneline -15
make check                     # must print a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f
```
From the mac: `./adcp_sync.sh full` -- pushes, verifies both trees, retries this
link's transient errors, and **refuses while Slurm has jobs** because they
execute scripts out of that tree.

A stale build looks exactly like a successful one.  If the hash differs, the
change is wrong, not the baseline.  **Never `make rebaseline`** for a change that
was supposed to be neutral.

## The rules that keep a takeover safe

* **Read the file, never recall it.**  Anchors and replacement counts get
  asserted on every edit, so a stale memory becomes a failed assertion instead of
  silent damage.  Values come from the committed text, never from a line number
  in a file that has been edited.
* **Compute indices after any length-changing edit.**  Slicing with
  pre-insertion offsets once cut a file in half; the compiler reported it as an
  invalid storage class on a function that was fine.
* **Commit each gated increment before touching the file again.**
  `git checkout -- main.c` discards every uncommitted change in that file,
  including ones already gated -- which is how a gated state move was lost once.
* **Small steps, one gate each.**  For A1: one function at a time, `make check`
  after each, commit, then the next.
* **Work top-down from section 7's next action.**  Do not improvise a different
  order; the phases are ordered because each one's gate depends on the previous.

## With the user

The machine time is theirs.  A pool is about 300 s of a CPU node; a
single-process probe is seconds -- probe while iterating, and run pools only to
grant an ensemble licence.  The compute nodes cannot be reached from an agent
session at all, so anything that needs a login shell on a node has to be asked
of the user, and every job goes through `sbatch`.  Say what you submitted and
where, and never report a job you did not submit.

## Settled, do not relitigate

fp32 clash is kept (4090 -32%).  Level 1a and 1b are measured and rejected.  The
precision line is closed.  K replicas in one process is dead on this stack
(AdaptiveCpp's runtime is not thread-safe).  The device bottleneck is dispatch,
not bandwidth and not precision.  The GPU path as it stands is 0.56x a CPU node
and is not for production; the resident kernel is the only route left, its scope
is the `Opt == 1` branch only, and its expected payoff is 2.3x to 3.5x a node.

Open: A1 (move `metropolis.c`'s machinery into a header both sides include and
mark each `ADCP_DEV_INLINE`, one function at a time), then A2 (K chains as K
work-groups), then B (the RNG on the device, which needs the ensemble licence).
