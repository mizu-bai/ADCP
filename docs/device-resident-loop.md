# The MC loop resident in one kernel

The measured case
-----------------

The GPU path today answers each energy call with one launch and needs 1.28
submissions per step (chain kernel, docs/throughput.md 2.4).  One process
reaches 3,188 steps/s on a quiet card, and thirty-two of them sharing it through
MPS reach 37,672 -- 0.56x what a CPU node delivers as pool work, 67,000.  The
aggregate stops there because the device dispatches about 55,000 launches a
second and 55,000 / 1.28 is 43,000: it is charged per launch, not per unit of
work.

Two other ceilings were measured on the way.  A process costs 404 MB of VRAM (one
SYCL context plus its own copy of the nine maps), so 48 fit where 128 did not.
And K replicas in one process -- which would amortise both -- cannot work on this
stack: every K > 1 segfaults, because AdaptiveCpp's runtime is not thread-safe.
Serialising the lazy setup and the queue creation did not help (commit afd25e3).

What is left is the design that enters the runtime once and never comes back:
the sampling loop inside a single kernel, with K chains as K work-groups of one
launch.  Parallelism lives inside the kernel, so no threads are needed; one
launch carries K chains, so the dispatch ceiling is charged once per chain
instead of once per energy call.

Why this is now cheaper than it was
-----------------------------------

Refactor steps 2 to 5 built the pieces this needs, each behind a gate:

  * a replica's sampling state is one struct (step 2, replica.h) -- a kernel has
    no locals that survive, so state has to be explicit
  * g_sim and the generator are thread-local (3a, 3b) and become per-chain
  * the device state is split into what is built once (grid maps, library) and
    what each call writes (queue, staging, counters) (step 4)

The loop's control flow does NOT have to be re-architected.  Inside the kernel
the order of the energy calls is what it always was; the propose/decide split
that the K-chains-in-threads design needed was only needed because a host had to
interleave other chains' work.  A kernel does not.

What has to become device code
------------------------------

This is the honest list, and it is the size of the project:

  * the move machinery in metropolis.c -- crankshaft, crankshaftcyclic,
    transmove, transmutate, transopt, allowed, move -- which today is host code
    and would have to be compiled into the device translation unit
    (sycl_score.cpp) or marked ADCP_DEV_INLINE
  * the geometry in rotation.c, already partly device-inlined through
    energy_device.h
  * the RNG: Track B.  Phase A keeps the draws on the host, so the stream and
    therefore the output stay identical (see the phases below)
  * everything that cannot exist in a kernel has to leave the loop: the swap
    pool's malloc/realloc, the swap%d.pdb writes, the fprintf diagnostics, the
    checkpoint I/O

Phases, each with a gate
------------------------

Phase A0 (host refactor, no device code).  Extract the body of simulate() into a
pure step function that takes the replica, writes nothing to files, allocates
nothing, and touches no global.  This is mechanical, and the gate is the one
everything else has used: make check's golden hash, plus a PDB compared byte for
byte against a pre-refactor run.

Phase A1 (single chain in the kernel).  The same step function compiled for the
device, driven by a kernel that runs the whole chain, with the RNG draws still
supplied from a host-filled buffer in exactly the order the host takes them.
Gate: identical counters, every ATOM record byte for byte, and the reported
energies to the last ULP -- **not** a byte-identical file.  Measured before A1
had moved anything (2026-10-15): on make check's own case the sm_89 device binary
and the host agree on every ATOM record, every rotamer count, totalE and
diagnolE, and differ on 7 of 2287 lines by one digit of extE (-5.837335 against
-5.837336).  That is the external energy accumulated on a narrower pipe, and it
is not A1's doing: the pre-A1 tree (ed35d3e) builds to the same device hash,
52dc825a, and the fp32 clash path is not the cause either (ADCP_CLASH_F32=0
gives the same hash).  A literal file hash would therefore fail a port that is
exact where it matters, so the gate is stated in the terms above; on the host
path the file hash stays the gate, and that is what make check enforces.

Phase A2 (K chains).  K work-groups, one chain each, one launch.  Gate: the
output of a K=4 run must equal four separate single-chain runs, chain by chain --
the same test the K-thread harness would have needed, and it does not depend on
the RNG change.

Phase B (the RNG on the device).  Only now, and only if the speed justifies it:
xorshift per chain, seeded from the host seed.  This changes every trajectory, so
it needs the ensemble licence the project already has instruments for: the thirty
pool pairs against the stored baseline, the decision counters, and the
candidate-pose distributions (docs/fp-decisions.md 8, scripts/analysis/
candidate_distributions.py).

The RNG buffer, concretely
--------------------------

Phase A1's "host-filled buffer, in exactly the order the host takes them" needs
one number before it stops being a wish: how many draws one step costs.  The
surface is 49 adcp_rand(chain) sites in the loop (main.c 21, metropolis.c 28),
8 more in energy_device.h, and 7 raw rand() calls -- metropolis.c 5 and energy.c
2, the last two being bias()'s alpha/beta elasticity coin, which is a graph term
and so is reached on every energy2 evaluation.

The mechanism, as it should be built:

  * the stream is the host's, the one make check already pins: glibc rand() from
    whatever -s seeds it with.  The host draws it, the device consumes it.
  * the device side is one array and one cursor per chain: adcp_rand(c) becomes
    a read of g_randbuf[c->randcursor++].  Nothing on the device may bypass it
    -- a single unconverted rand() desynchronises every later draw, and the
    failure looks like trajectory drift rather than like an error.
  * the host does not have to know how many draws a step takes, and this is what
    makes the design work: the kernel runs the same step function, so it takes
    its draws at the same code points, in the same order, as the host would.
    Filling the buffer means calling rand() N times without running the engine
    -- the same values land on the same code points because the code that
    consumes them is the same code.  The count has to be sufficient, not
    predicted.
  * so the contract is a refill protocol, not a precomputation: launch a batch of
    S steps with B draws available; if the batch exhausts B, it yields with the
    cursor written back, and the host refills and relaunches.  The cheapest A1
    form sizes B so generously that exhaustion cannot happen, with the assertion
    that proves it -- but that is a decision to make from the measured number.
  * the number to measure is the maximum draws per step, with the mean and the
    tail, because B = max x S and a draw is 4 bytes: at 1,000 draws a step and
    S = 1,000 the buffer is 4 MB; at 100,000 it is 400 MB and the batch has to
    shrink instead.  The instrument is a counter in the host build, printed at
    exit -- no behaviour change, so it lands as an ordinary Track A step, and its
    number is what decides the batch size.

    MEASURED (2026-10-15, temporary instrumented build, 500,000 steps of the
    check case with both draw macros counting, cluster-scripts/a1_rngcount.slurm):
    10,639,487 draws, so about 21.3 draws per step on average.  At four bytes a
    draw that is 85 KB per 1,000-step batch, 850 KB per 10,000, and even a
    hundred-fold margin over the mean stays under ten megabytes.  The buffer is
    not a constraint on this design; the tail only matters for picking the refill
    threshold.

What this is not: phase B's per-chain xorshift, seeded from the same seed, which
changes the stream and therefore every trajectory.  That is the version to reach
for if the buffer's cost ever binds, and the version that needs the thirty-pool
licence.

Expected
--------

With the loop resident, submissions per chain fall from 33,375 to about 1, so the
dispatch ceiling stops being the binding constraint.  What is left is SM
occupancy (one chain is 891 lanes, so K ~ 6 fills a 4090) and the host, which
still spends a core per process but no longer spends it waiting.  The arithmetic
puts the aggregate at 150,000 to 234,000 steps/s, or 2.3x to 3.5x a CPU node.

Risks
-----

  * the move machinery is control flow, and control flow is the algorithm.  A0's
    gate is what keeps that honest; A1's byte-identity is what proves the device
    version of it.
  * the persistent kernel must not spin the SMs into a livelock when K chains
    contend; the work-group size and the local memory per group need the same
    measurement discipline as everything else here.
  * the contract with runADCP.py does not move: one process still writes its
    pl_N.pdb and prints one "best target energy" line, so with K chains inside a
    process the host reports the best of its K and the pool's replica count
    becomes processes x K.

A0 in detail: where the seams are
---------------------------------

simulate() is 206..1107 in main.c, and the three pieces are visible in the
source:

  prologue   206..316   the trial chain and the swap pool are allocated here
                        (malloc at 201 and 288), the constants live here
  the loop   317..629   the stepping loop, for (i = 1; i < stretch*pace; i++),
                        about 313 lines -- this is the only part destined for a
                        kernel
  epilogue   630..1107  the pool is torn down (the free loop at 630, free(chain2)
                        at 738) and the run is reported

A0 step 1 (done, commit 3a5168d): the fifty print statements inside the loop are
ADCP_LOG/ADCP_LOGF, which are fprintf on the host and nothing under ADCP_DEVICE.

A0 step 2 (done, commit 4ca894a): the nine live tests() calls are ADCP_PROBE, the
same arrangement.  tests() is a dispatcher over reporters that write files and
compute nothing the sampling reads, and its mask defaults to 0x0, so production
runs never enter it.

What is left in A0 is the split: move 317..629 verbatim into a function taking
the replica, the chain and its trial, the biasmap and the parameters.  It is a
text move, so the gate is the one that has been used all along:

  make check   ->  a52978d8b2fd2addd214c7e0d855319b0eeddc562e796d1edcd11e468f5a347f

Two things to watch, both caught by the compiler and the hash rather than by
review: any value the loop reads that was declared in the prologue has to be
passed rather than re-derived, and any global it touches resolves silently --
which is correct at one replica and is exactly what the thread-local work in
steps 3a/3b and the Replica struct in step 2 were for.

Scope: only the opt == 1 branch
--------------------------------

simulate() branches on sim_params->protein_model.opt, and each branch carries its
own full MC implementation.  The stepping loop that A0 is extracting (main.c
317..626) belongs to the opt == 1 branch; an else-if (opt == 3) branch starts at
639 and has its own, and there may be more after it.

Production runs with Opt=1 -- every pool invocation in this project passes
Opt=1 in its -p string -- so the resident kernel only has to support that branch.
The others stay host-only paths.  That is a real reduction in scope, and worth
knowing before anyone starts cutting: the seam is not "one loop in simulate", it
is "one branch of simulate, and only the one production uses".

It also explains why the loop's boundaries were worth finding rather than
assuming: the three closing braces at 626..628 close the stepping loop, its
enclosing block and the branch, in that order, and the cleanup at 629..635 is
outside all three.

What the extraction actually needs (from the compiler, not from review)
----------------------------------------------------------------------

Cutting main.c 317..629 into adcp_mc_loop and letting gcc name the gaps produced
a short list, and it is not mechanical:

  rep. -> rep->            170 uses, done by substitution; the function takes a
                           pointer so the moved text has to follow
  swapLength, goodEnergyDiff, annealSteps, annealFactor
                           constants that live in the prologue; they can be
                           re-declared in the extracted function or passed
  swapInd, lastTargetEnergy, external_k
                           MUTABLE STATE, and this is the real work.  These are
                           the prologue locals that step 2 deliberately left
                           behind (the ones with more than one declaration
                           scope), so the extraction cannot be finished without
                           moving them into the replica first -- which is the
                           rest of the step-3 refactor
  one further error worth a look before anything else: an int initialised from
                           something of type void (unsigned int), i.e. a function
                           name, in the moved text

This passage used to say the extraction was reverted rather than half-finished.
It was finished: commit efcd981 ("A0 complete: the stepping loop is its own
function, byte-for-byte unchanged") landed it, main.c has `adcp_mc_loop` at 207,
and simulate() calls it at 657.  The order it had to happen in was state first
(swapInd, lastTargetEnergy, external_k into the replica, each behind the hash),
then the text move, then the device compilation -- which is the order the
sections below describe.

State moved; the extraction itself still has a delta
----------------------------------------------------

The four state variables the extraction needed are in the replica now
(targetBestTemp, lastTargetEnergy, swapInd, external_k -- the last one via an
addition to replica.h), each behind the hash, and the collision that nearly went
unnoticed is worth remembering: renaming the local external_k also hit
sim_params->protein_model.external_k, sixteen uses of a model parameter that
happens to share the name.  The compiler caught it in one pass.

With that state in place the extraction compiles, and everything the compiler
then names is a constant, not state: swapLength, goodEnergyDiff, annealSteps,
annealFactor, heatFactor, swapAneal, swapGoodProb, swapBadProb, swapTransMutate,
swapFlipChain.  Each is declared exactly once, in the branch's prologue, and
re-declaring them with those values in the extracted function is enough to make
it build.

It builds but the golden hash moves, so something in the move is not text for
text.  Ruled out already: the constants (their values were copied from the same
single declaration), i and temp (the epilogue assigns both before use), and the
four state variables (each gated separately before the extraction).  What is
left to bisect is the extraction itself -- most plausibly its boundaries, since
three closing braces sit at the end of the branch (626 closes the stepping loop,
627 and 628 close its enclosing block and the branch) and a move that starts or
ends one brace off is still a compiling program with different behaviour.

The bisect was finished too, and it is what the constants list above settled on;
A0 landed in efcd981 with the golden hash unmoved, so the passage above is
history rather than a to-do.  What is left of A0 in the tree is nothing:
`adcp_mc_loop` is the stepping loop, and the diagnostics inside it are macros.

A1's dependency set, measured the same way A0's was
---------------------------------------------------

adcp_mc_loop calls sixteen distinct functions.  Sorted by what has to happen to
each, that is the whole of A1:

  already device-ready     copybetween (a static inline in peptide.h), and
                           adcp_rand is per-chain already -- but for A1 the
                           draws must come from a host-filled buffer in the
                           order the host takes them, or the stream changes and
                           byte-identity is impossible
  small, make device       totenergy, extenergy, locenergy -- sums over
                           chain->erg, a few lines each, so ADCP_DEV_INLINE
  the move machinery       move, transmutate, transopt, rotate_cyclic, and
                           through them allowed and the energy1/energy2 call
                           graph.  This is the bulk, and it is the same kind of
                           work A0 was: the functions they already call
                           (ADenergyNoClash and the device-side scorer) have
                           had device hooks since stage 3a
  host-only diagnostics    pdbprint (writes a file), sprintf, fopen, fclose,
                           tests -- neutralised with macros, as in A0

So A1 is: annotate, macro, and move one file's worth of machinery into the device
translation unit, with the phase A1 gate above -- same trajectory, same counters,
energies to the last ULP.  The same shape as A0, which also looked large and
turned out to be fifty print statements, nine probes and four variables.

Where A1 stands
---------------

Steps 2 to 16 are in (2026-10-15, branch cpp-port), each behind all three gates:
make check's golden hash, scripts/sycl/devcheck.sh, and scripts/sycl/devgate.sh.

  647dcf8  step 2   the device translation unit compiles again.  dd88971 had put
                    `chain->Erg(...)`, and a `static` definition after a
                    non-static declaration, into the header the device pass
                    compiles -- which no host gate can see.  energy.h now guards
                    the three prototypes under ADCP_DEVICE, and the header
                    carries the Erg macro.
  415e0ee  step 3   distance()
  37e26e0  6-13     subtract, dotprod, square, crossprod, angle, dihedral,
                    dihedral_4, dihedral_rama -- the geometry chain
  41dd3a3  step 5   reModNum, moved out of metropolis.c rather than copied
  4243796  4,14-16  cyclic_energy, stress, ramabias, proline

Steps 17 to 35 are in too (through 2026-10-15 late): subtract, dotprod, square,
crossprod, angle, dihedral, dihedral_4, dihedral_rama (the geometry chain),
reModNum, add, scale, cosangle, cosine (vec3), convert_to_index, charge,
hbond_donor, hbond_acceptor, sidechain_vdw_radius, sidechain_vdw_depth_sqrt (the
aadict family), contact, hydrophobic_low, hydrophobic_contact_radius,
hydrophobic_interaction_intensity (hydrophobic's leaves), linear_decay,
cyclic_energy, stress, ramabias, proline, electrostatic, hbond,
sidechain_hbond (163 lines), hydrophobic, calculateRMSD.  The move tool is
scripts/analysis/move_to_header.py with the six disciplines in code.

Still to move, in the order the dependencies allow (verified by the tool's
--check mode, 2026-10-15):

  * hydrophobic() is DONE (step 34).  What remains of energy2's terms is bias()
    only, which calls rand() -- it waits on the phase-A RNG buffer design.
  * global_energy() waits on sbond_energy() and
    secondary_radius_of_gyration(); sbond_energy() calls lowlevel_sbond() and
    needs malloc/free replaced with fixed buffers; secondary_radius_of_gyration()
    calls castvec/fling/malloc.
  * energy1() waits on the vdw_fn dispatch rewrite: clash(), exclude() and
    exclude_neighbor() (vdw.c) select vdw_hard_cutoff/vdw_lj through a function
    pointer at ~150 call sites across five functions.  The rewrite is NOT
    per-call-site: the potential is fixed for the whole run, so energy_device.h
    gains one ADCP_DEV_INLINE vdw_dispatch(pot, ...) that branches once, and the
    five functions keep their call sites by defining vdw_fn as a macro over
    vdw_dispatch with the potential as the first argument.  Zero call-site
    edits; five dispatch blocks removed.
  * the loop's two live host-only calls: calculateRMSD() is moved (step 35);
    energy_matrix_print() still needs the macro treatment (it writes a file and
    recurses, so it is a no-op candidate, not a move).
  * then allowed() -- the VLA, the thread-local g_sim, and the context-dependent
    Ergt macro -- and the machinery itself.

In the loop the only live host-only calls left are energy_matrix_print (main.c:238)
and calculateRMSD (main.c:192, pure); every sprintf/fopen/pdbprint/fclose/tests
site inside adcp_mc_loop is already commented out.

Where A1 stands, 2026-10-15 (second sitting)
-------------------------------------------

Steps 36-49 landed after the section above was written, every one behind both
gates: cosdihedral, lowlevel_sbond, sbond_energy and secondary_radius_of_gyration
(the last two after their malloc/free became MAX_SSBOND_RES / MAX_RGY_RES fixed
buffers), external and external2, global_energy, fling, calculateRMSD, HHvDW,
clash, and energy1.  Thirty-nine functions are in energy_device.h now.

Two things from this sitting are worth more than the function count:

  * the vdw dispatch rewrite is TRACK A, not Track B.  An earlier attempt
    reported a 1.35-1.39x speedup and a trajectory diverging from the first
    round, and was filed as Track B.  Both numbers were artifacts of a missing
    prototype: vdw.c does not include energy_device.h, so vdw_dispatch() was
    implicitly declared, C99 assumed an int return, and the energies were
    garbage (totalE +2436 where the case gives 13.28).  With the guarded
    prototype in vdw.h the rewrite is bit-identical -- golden hash unchanged --
    and clash() and energy1() followed it into the header.  The speed number
    still has to be re-measured cleanly; the earlier one is void.

  * vdw.c has two implementations behind `#ifdef LJ_NEIGHBOUR_HARD` (50-260) and
    `#else` (260-496), and neither LJ_NEIGHBOUR_HARD nor LJ_HBONDED_HARD is
    defined anywhere in the tree.  exclude_neighbor is defined twice, at line
    208 (dead branch) and 264 (live); a find-the-first-definition move takes the
    dead one.  Moving a function out of a conditional branch also makes it
    unconditional, so the live-in-branch ones have to carry their guard.

Still to move, in dependency order: exclude (live at vdw.c:797, unguarded) and
exclude_neighbor (live at 264, inside the `#else` -- carry `#ifndef
LJ_NEIGHBOUR_HARD`), the Distb macro, then bias() once the RNG buffer exists,
then energy2/energy2cyclic, then allowed() with its VLA, its thread-local g_sim
and its Ergt macro, then the machinery -- move, transmutate, transopt,
rotate_cyclic, crankshaft, crankshaftcyclic, transmove, flipChain.

A1 is complete, 2026-10-15 (third sitting, steps 50-77)
-------------------------------------------------------

Every function that list named is in energy_device.h, and metropolis.c no longer
defines any of them (grep: zero).  The last one was move() itself (step 77);
before it crankshaft() (436 lines, the largest move in the project) and
crankshaftcyclic(), and before them exclude, exclude_neighbor, bias,
energy2/energy2cyclic, transmutate, transopt, rotate_cyclic, flipChain, acidate,
gammalate, beta_gamma_dist, branch, castvec, normalize, rotmatrix, randvector,
matrixvector, sidechain_dihedral, sidechain_dihedral2, rotation, sphereframe and
vectortriplet.  make check's golden hash did not move once in seventy-six
increments, and devcheck compiled the header as C++ with ADCP_DEVICE after each.

Four things the sitting learned, all in the commit messages:

  * the Ergt macro was the reason allowed() failed the first time.  energy.c and
    metropolis.c define it differently -- (I) against (I - start) -- and a body
    compiled into energy.c's unit silently took the wrong one.  ADCP_ERGT carries
    the machinery's meaning, unconditionally.
  * line-by-line #ifndef ADCP_DEVICE wrapping splits an if/else when the
    diagnostic sits between them ("expected primary-expression before else",
    twice).  Diagnostics that are statements are replaced with (void)0 instead:
    silent on both sides, structure preserved, and the PDB the golden hash covers
    carries none of them.  crankshaft alone had 72.
  * crankshaft's lookup table is fixed storage now (MAX_MC_LOOKUP), with
    MC_lookup_table_filled replacing the NULL test -- that test was also the flag
    saying whether the table had been built, and building it DRAWS RANDOM
    NUMBERS, so it could not simply be dropped.
  * a gate result is only evidence when the sync that precedes it reported the
    same file count.  One castvec gate run said ok on a tree the sync had failed
    to update.

What A1 still owes the device (none of it is a move):

  * g_randbuf and g_randidx are declared, never defined.  ADCP_RAND's device
    branch reads them; the kernel side has to own them and the host has to fill
    the buffer (see "The RNG buffer, concretely" above).
  * g_sim is __thread and shared through extern today, which is why allowed()
    moved as a plain move.  A kernel needs it per replica, not per thread.
  * the driver: adcp_mc_loop is the step function; nothing calls it from a kernel
    yet.

Beyond A1: simulate() and the swap pool stay in metropolis.c -- phase A2/A3.

What the kernel wrapper needs (the piece after A1, measured 2026-10-15)
---------------------------------------------------------------------

A1 put every machine function, the energy graph and adcp_mc_loop() in
energy_device.h, and all three gates pass (make check's golden, devcheck,
devgate).  What does not exist yet is anything that runs on a device.  The first
version of this list was wrong in three places; each correction came from
reading the code, not from a gate:

  * the two RNG macros did not read one stream.  ADCP_RAND() (vec3.h) read the
    host-filled buffer while adcp_rand() (peptide.h) was still the phase-B
    per-chain xorshift -- and the machinery uses both, 7 live adcp_rand sites
    against 5 ADCP_RAND sites in energy_device.h.  A device run would have
    diverged at the first draw with every gate green, because each macro is
    right in isolation.  Both read g_randbuf under ADCP_DEVICE now (428211f).
  * "no live g_sim reference is left in it" was true of allowed() after step 82,
    but never of adcp_mc_loop(): step 81 moved the loop's state to the replica,
    moved the golden hash, and was reverted (90a34a8), leaving 35 live g_sim
    references in the loop.  Under ADCP_DEVICE the name now maps to rep->sim
    (448e6be) -- per-replica state, exact because adcp_mc_loop() is the only
    device code that names g_sim and `rep` is in scope there.  The launcher
    fills rep->sim from g_sim before the launch and reads it back after; the
    earlier failure was reading a replica field main.c never initialises.
  * g_randbuf and g_randidx are defined (sycl_score.cpp, step 79), compiled
    (devgate passes) and now filled by adcp_rng_fill() (5410173, 12dca9a).  The
    fill is host code: draw rand() into the buffer in the order the host engine
    would take it.  The size is known -- 21.3 draws per step on average, so
    85 KB per 1,000-step batch.  The *cursor* is still a single global: correct
    for A1's one-work-item launch, wrong for A2's K, and left explicit rather
    than guessed at.
  * the verification harness does not exist either.  A1's device gate is not a
    file hash: the same case must agree on every counter and every ATOM record,
    with energies to the last ULP (measured before A1: 7 of 2287 output lines
    differed in extE's last digit).  Something has to run the kernel and diff
    that against the host run.

The memory plan, measured
-------------------------

What the kernel touches was extracted mechanically: strip comments and string
literals from energy_device.h, collect every `X->field` for the five parameters,
and intersect with the struct definitions.  The counts are distinct fields, not
uses:

    chain->         4 real    NAA aa xaa xaa_prev        (Erg is a macro)
    chaint->        3 real    xaat xaat_prev aat         (ADCP_ERGT is a macro)
    biasmap->       2         NAA distb
    sim_params->    21        of which seq, sequence are char *
    protein_model.  7         of which sidechain_properties is a pointer
    mod_params->    93        of which two are pointers (below)
    rep->           17        of which swapChains is 11 Chains

So the upload is three layers:

  * read-only, identical for every chain, uploaded once: simulation_params by
    value with seq and sequence copied; protein_model.sidechain_properties
    (31 entries, indexed by convert_to_index() = id - 'A' + 1);
    protein_model.vdw_gamma_gamma_cutoff and vdw_gamma_nongamma_cutoff (702
    doubles each, index (a->id - '@') * 26 + (b->id - '@') - 1, and NULL when
    use_gamma_atoms == NO_GAMMA -- the mirror has to keep them NULL, not
    allocate zeroes); plus the grid maps and rotamer libraries that are already
    resident.  simulation_params is ~20 KB (MC_lookup_table is 4096 ints), past
    the 4 KB kernel-argument limit, so it is passed as a pointer into device
    memory whose pointer fields already hold device addresses.
  * per-chain mutable state: Chain's four arrays -- aa[NAA], xaa[NAA],
    xaa_prev[Nchains+1], erg[NAA*NAA] -- and Chaint's four -- xaat[NAA],
    xaat_prev[Nchains+1], aat[NAA], ergt[NAA*NAA].  AA is flat (eight vec3, two
    doubles, three ints, a char; no pointers) and triplet is double[3][3], so
    both arrays are byte-copyable.  Sizes from allocmem_chain() and main.c:752.
  * per-replica: the 17 scalar fields, swapEnergy[11], and swapChains[11] --
    each a full Chain needing the per-chain treatment.

Two things the first list got wrong in the other direction:

  * protein_model.vdw_function is a function pointer, and it is NULL and never
    called: params.c sets it NULL, probe.c builds its own local pointer, and
    step 46's dispatch rewrite turned the call sites into a branch.  Nothing to
    upload -- and the upload must not try.
  * Chain.flex_data is a pointer the machinery never reads (four fields above),
    so NMA's per-residue flex data does not travel.

A1 uses USM *shared* memory for the per-chain and per-replica arrays: the host
builds the mirror in place, the kernel dereferences the same addresses, and the
host reads the result back with no explicit copy.  Slower than device memory,
and irrelevant for one work-item -- correctness first, and the pointer fields
inside the structs mean "copy the struct as bytes" was never on the table.

Order that avoids the trap this project has hit twice: settle the cursor and the
memory plan first, then write the kernel.  A kernel that compiles and runs with
a shared cursor, or with half-copied chains, does not fail loudly -- it drifts,
and drift looks like a numerics problem.

The first device launch: what it took, and where bit-identity stops
------------------------------------------------------------------

A1's kernel exists now: adcp_mc_run_device() mirrors the host objects into USM
shared memory, launches adcp_mc_loop() once, and copies the results back, with
the RNG drawn from a host-filled buffer in host order.  scripts/sycl/
a1_mcdevice.slurm is the gate: native (C99) versus the device launch, same seed,
same step count, artifacts kept under ~/MetaNovas/a1mc_<jobid>/.

Getting the kernel to *run at all* took eight fixes, none of which any existing
gate could see, because a kernel that faults in this setup does not fail loudly:
the launch returns, the host writes its output, rc=0, and the GPU is idle.

  1. canonicalAA.h defines the eighteen rotamer libraries as `static` arrays *in
     the header*, so the device translation unit's ILE/LEU/ARG are host objects.
     `ILE.nbRot` in device code loads from a host address: the first
     ADenergyNoClash() faulted there.  Under ADCP_DEVICE the names now map to the
     table sycl_score.cpp already uploads (adcp_lib_dev, published by
     adcp_libs_publish()).
  2. g_randbuf/g_randidx/g_randcap are *device* globals; the host writing them is
     invisible to a kernel, so the first adcp_rand() dereferenced a null cursor.
     The launcher passes the three shared pointers as kernel arguments and the
     kernel assigns them.  (g_map_dev works only because a kernel fills it.)
  3. map_state's ramaprob/alaprob/glyprob and Xpts/Ypts/Zpts are host pointers;
     ramabias() read one and faulted.  sycl_rama_upload() uploads 3 x 32400
     doubles and the transpoint list -- and it has to be called from AD_init(),
     not from main() after ramaprob_initialise(), or the transpoints are still 0.
  4. `abs` is not in libdevice (ADCP_IABS), NVPTX has no f64 sin/cos/exp/atan2
     (mapped to sycl:: under ADCP_DEVICE), variable-length arrays cannot exist on
     the device (energy.h's ADCP_SCRATCH_* bounds, host keeps its VLAs),
     gridenergy() is energy.c's and not linked into a kernel (a two-line adapter
     onto gridenergy_core()), vdw_hard_cutoff()/vdw_lj() were plain definitions
     and clashed at link time (ADCP_DEV_INLINE), and
     sidechain_hbond_donor_radius()/sidechain_hbond_acceptor_radius() were still
     in aadict.c.

Then the *trajectory*: the device's energies are exact -- totE and extE for the
same chain agree with the host to the last digit -- but the sampling path
diverges, and the reason is measurable:

    scripts/sycl/test_math.sh, 200 000 inputs over [-50, 50], bit for bit:
        sin   differs in 15.8%    cos   15.7%
        exp   differs in  6.2%    atan2 27.9%

The device's sin/cos/exp/atan2 are libdevice's (__nv_*), the host's are glibc's,
and they round differently in the last place.  The energy path is unaffected
(+ - * / and sqrt only, which is why the port's rotamer work was bit-identical);
the move path is not: sidechain_dihedral() and randvector() draw through
sin_cos(), the dihedral geometry goes through atan2(), and the acceptance test
through exp().  One ULP anywhere in those flips an accept/reject and the
trajectories separate.

What that costs in practice: ramabias() indexes its 32400-entry table with
segphi * 180 + segpsi, which reaches 32580 for a dihedral at exactly +-pi.  On the
host that reads past the allocation and gets heap (measured: never happens on the
host in 300 steps).  On the device the same bin, reached because a dihedral
landed one ULP the other side of the boundary, reads past the *device* table,
and from there the energies go NaN and the kernel dies.

So A1's "byte-identical" goal is reachable for the energy path and not for the
move path, and that is a property of the engine (glibc's transcendentals and an
out-of-bounds rama read), not of the port.  The options are the ones
docs/precision-protocol.md exists for: licence a Track-B device run and compare
pools rather than bytes, or keep the moves on the host and put only the energy on
the device -- which is what the flat path already does.

Where this stops: the device loop is valid, and slower than what it replaces
----------------------------------------------------------------------------

The A1 kernel runs.  Getting there took the fixes above plus five more that only
showed up once the loop executed a real trajectory, and one of them was a port
bug that had silently invalidated every device number taken so far:

  * **RAND_MAX is 0 in the device translation unit.**  AdaptiveCpp's device
    <cstdlib> does not define it the way the host does, so `discrete = 2.0 /
    RAND_MAX` was inf -- and so was every `adcp_rand(chain) / RAND_MAX` in the
    machinery.  The acceptance tests were comparing against infinity.  Measured
    before the fix: discrete inf, 35 of 64 energy-matrix entries NaN.  Pinned to
    the host's 2147483647 under ADCP_DEVICE; it now measures 9.3132257504915938e-10,
    the host's value.
  * four engine edge cases, each a build switch so the control arm of a Track-B
    licence stays byte-identical to the stored baseline:
      - ADCP_RAMA_CLAMP: ramabias() indexes a 32400-entry table with
        segphi * 180 + segpsi, which reaches 32580 for a dihedral at exactly
        +-pi.  The host reads heap there; the device read past its table.
      - ADCP_AMP_CLAMP: the amplitude is clamped only in the negative direction
        and only inside move()'s changeamp block, so a positive amplitude can
        reach inf, and alpha = inf * (0 - 1) is inf, sin(inf) is NaN.
      - ADCP_AXIS_GUARD: normalize() divides by the axis length with no guard; a
        zero-length axis (two CA atoms coincident) makes the rotation matrix NaN.
      - ADCP_VDW_GUARD: vdw_lj()'s p6 = Rmin2/dis2 is 0/0 when two atoms coincide
        exactly and Rmin is 0 (49 of 64 matrix entries NaN before, 28 after).
      - ADCP_HYDRO_GUARD: hydrophobic_low() divides by a cutoff range that can be
        zero.

    They are all pre-existing fragilities.  The host's trajectory misses them;
    the device's does not, because it *must* differ -- see the transcendental
    measurement above.  Each guard revealed the next, and there is no reason to
    think the last one has been found.

Then throughput -- and this paragraph has been wrong twice, in a way worth
keeping in the file, because both mistakes are easy to repeat.

The first version compared *single-process* numbers and concluded the resident
kernel was slower than the host loop.  The second compared *twenty-process*
numbers and concluded the opposite, by 4.8x.  Both are wrong:

  * a resident kernel runs one work-item, so a single process leaves the card
    idle and a single-process figure understates it badly; and
  * **these nodes do not start MPS by default** (HANDOVER section 4).  The
    twenty-process jobs run for this did not start it, so their aggregates are
    *timesliced* -- the processes took turns -- and cannot be compared with a CPU
    node at all.  The numbers were:

        path                                 1 process   20 processes
        native CPU engine (node01, 20 cores)    7 692       27 397 steps/s
        SYCL host loop (GPU node, 20 cores)     2 000        1 058   <- timesliced
        SYCL device loop (GPU node)               625        5 128   <- timesliced

What is valid from those runs is the single-process column, on a quiet card (the
HANDOVER's own quiet-card figure for the host path is 3 188).  What is valid at
the pool shape is the HANDOVER's MPS measurement of the *host* path: 32 processes
on one 4090, 37 672 steps/s aggregate against a CPU node's ~67 000, **0.56x a
node**.  That is the bar.  **The device loop's pool-shape figure has not been
measured** -- it needs the MPS recipe in HANDOVER section 4 -- and it is the first
thing any session resuming this should run.

So the line stops for the reason that is established, and not for speed: the
kernel needs an open-ended robustness pass on the engine -- five guards so far,
each revealing the next -- because its trajectory *must* differ from the host's
and the engine is undefined on the configurations that opens up.  That is
unbounded work in what is supposed to be a port, and what it buys is a path whose
production number nobody has taken.  Whoever resumes: measure it with MPS first;
if it beats 0.56x a node by a useful margin, the guards are already written.

So the device-resident line stops here, on measurement rather than on effort.  The
kernel, the mirror, the RNG buffer and the diagnostics stay in the tree: the
RAND_MAX fix is a real port bug, the guards make the engine defined where it was
not, and scripts/sycl/test_math.sh is the measurement any future device work has
to start from.  The Track-B arm tooling (scripts/analysis/install_suite_arm.sh,
submit_a1_pools.sh) is ready if the licence is ever wanted for something else.
