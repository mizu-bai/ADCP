#ifndef ADCP_ACPP_MC_ENGINE_HPP
#define ADCP_ACPP_MC_ENGINE_HPP

/* M4a-1 resident multi-replica SYCL Monte Carlo engine.
 *
 * One cooperative 32-lane team per replica.  Lane 0 owns the serial move
 * proposal / Metropolis decision / pool bookkeeping; the team parallelizes the
 * expensive external rotamer search (M2 ad_energy_noclash_team) and the trial
 * internal-energy delta (M1 energy1_eval / energy2_pair_eval).  Replica state
 * stays resident in device global memory across chunks: there are zero
 * host<->device state copies between chunk launches.
 *
 * Single-call-site flat phase loop (the critical SSCP CBS fix):
 *   acpp_mc_step_device runs ONE outer MC step as a single flat while loop.
 *   Every iteration has EXACTLY ONE unconditional ad_energy_noclash_team call
 *   and ONE unconditional mc_internal_delta_team call.  There are ZERO
 *   conditional branches or nested loops wrapping any barrier: the loop
 *   condition (need_eval) is broadcast so all 32 lanes exit uniformly, and the
 *   non-crank phases pass d_start=1/d_end=0 to the internal delta so it computes
 *   zero terms while still hitting the identical barrier/shuffle sequence.
 *   Lane 0 advances a phase state machine (PH_CRANK -> PH_TRANSMOVE ->
 *   PH_TRANSOPT_0/1 -> PH_TRANSMUTATE -> PH_DONE) between evaluations; all glue
 *   logic (Metropolis, post-move gate, S recompute, pool/anneal/restarts) runs
 *   on lane 0 only, with no barriers, so replicas diverge freely.
 *
 * Barrier design (the GPU/CPU split):
 *   - RepsPerWg > 1 (GPU, sub-group size >= 32, WG = 128): the MC loop uses
 *     ONLY sub-group barriers (m2_barrier -> sycl::group_barrier(sg)) and
 *     sycl::permute_group_by_xor / group_broadcast(sg).  Each replica owns a
 *     whole 32-lane sub-group, so divergent MC branches never synchronize
 *     across replicas.  sm_len[0] is fixed once at kernel entry to NAA-1 so
 *     every external evaluation runs an identical sub-group barrier sequence.
 *   - RepsPerWg == 1 (CPU OpenMP / SSCP host, or GPU with 1 warp = 1 replica =
 *     1 work-group, WG = 32): all 32 lanes belong to the SAME replica, so
 *     sycl::group_barrier(group) is always deadlock-free and the external search
 *     uses tight exact loop bounds (dir < ndir, pert < num_rand, step < len).
 *     Lane 0 refreshes sm_len[0] = end-start+1 before the barrier preceding each
 *     external evaluation.  On a 32-lane GPU sub-group this still uses hardware
 *     warp shuffles and 4x less shared memory than RepsPerWg = 4.
 *
 * Authentic ADCP physics (Opt=1, 0.25, 0.75, 0.0; external=5, non-cyclic):
 *   allowed() Metropolis, move() control flow, transmove()/transopt()/
 *   transmutate(), and the adcp_mc_loop() 11-slot clustered pool / external_k
 *   annealing / stuck / heat / good / bad restarts are transcribed verbatim
 *   from energy_device.h.  The SS/global term (erg[NAA-1,0]) and the cyclic
 *   bond term (erg[1,0]) are zero in this scope, so SSloss=0 and
 *   S = 0.25*(tot_internal+extE) + 0.75*extE.
 *
 * chaint persistence audit: the live crankshaft() refreshes only
 * etc/num/id/chainid/SCRot (+chi) in chaint->aat and leaves coordinates outside
 * [start..end] stale.  In the linear scope every read of chaint outside the
 * moved segment is either freshly cast inside crankshaft (fixed ends,
 * xaa[start-1], xaa_prev) or never read (allowed() reads chain->aa for unmoved
 * j; ADenergyNoClash reads chain->aa for unmoved atoms; the commit copies only
 * [start..end]; transmove/transopt/transmutate refresh chaint fully at entry).
 * Stale chi2 for non-V/I/T and parked H/CB/G atoms are never read or are
 * deterministic constants.  The M3-verified full pre-copy convention is
 * therefore observably identical to a persistent chaint, so no persistent
 * AcM3State chaint is required for M4a-2 parity.
 *
 * acpp_mc_step_device is templated on Rng so M4a-2 can plug AcMoveTapeRng in
 * for exact 50-step trajectory parity without duplicating the step loop.
 */

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

#include "acpp_mc_engine_types.h"
#include "acpp_energy_internal.hpp"
#include "acpp_energy_external.hpp"
#include "acpp_mc_moves.hpp"
#include "acpp_rng.hpp"

namespace adcp_acpp {

/* Per-replica device scratch: move geometry, the M2 external task/result, and
   the transopt best-energy / movement scratch.  Lives in global memory, reused
   every step.  Keeping opt_mv[3] here (not as a stack double[3] across barriers)
   also avoids AdaptiveCpp CBS arrayizing a 24-byte alloca with align 16
   (stride 24 breaks 16-byte alignment on odd lanes and triggers #GP on AVX vmovdqa). */
struct AcReplicaWork {
	AcM3State m3in;
	AcM3State m3trial;
	AcM2Case task;
	AcM2Result res;
	double best_ade[ACPP_MAX_NAA];
	double opt_mv[3];
	/* BugCompatIndMoved parity scratch (global memory, never a double[3] across
	   a barrier): persistent chaint->ergt and chaint->aat mirrors used only by
	   the M4a-2 exact-parity replay to reproduce the upstream indMoved() bug. */
	double ergt[ACPP_MAX_NAA * ACPP_MAX_NAA];
	AcAA chaint_aa[ACPP_MAX_NAA];
	/* Opt 1: trial internal-energy matrix captured by mc_internal_delta_team
	   during the already-parallel 32-lane delta loop and reused verbatim by the
	   PH_CRANK accept commit.  Global memory, never a stack array across a
	   barrier (the CBS 24-byte rule). */
	double trial_erg[ACPP_MAX_NAA][ACPP_MAX_NAA];
	/* Opt 4: lane-0 Philox tape-batch snapshot consumed by the parallel fill. */
	uint64_t philox_ctr;
	uint32_t philox_k0, philox_k1;
	int philox_need;
};

/* Verbatim mirror of energy_device.h indMoved(): when start >= end (a
   one-residue terminal pivot) the guard (ind > end && ind < start) is always
   false, so EVERY residue reports "moved".  The production engine never uses
   this; only the BugCompatIndMoved parity path does. */
inline int mc_ind_moved(int ind, int start, int end)
{
	if (start >= end)
		return (ind > end && ind < start) ? 0 : 1;
	return (ind >= start && ind <= end) ? 1 : 0;
}

/* Local-memory pointers shared by the team helpers (layout matches M2). */
template <typename Real>
struct McScratchPtrs {
	Real *coords, *ef, *eb, *aux, *scores, *best, *prev_h, *prev_cb, *sm_loc;
	int *indices, *ords, *rot, *cursor, *gflag, *sm_fixed, *sm_ind, *sm_len, *sm_bcast;
	float *win, *last;
	double *center;
};

/* Phase state machine for one MC step (lane 0). */
enum {
	PH_CRANK = 0,     /* crankshaft proposal + allowed() Metropolis */
	PH_TRANSMOVE,     /* rigid transmove fallback (linear acceptance) */
	PH_TRANSOPT_0,    /* post-move 1% Solis-Wets (continuation: recompute S) */
	PH_TRANSOPT_1,    /* good-energy / post-mutate Solis-Wets */
	PH_TRANSMUTATE,   /* rigid jump to a transpoint (always accept) */
	PH_DONE           /* step finished */
};

/* ----------------------------------------------------------- RNG seam --- */

/* Move-side adapter: the M3 moves call rng.next_int(); Philox exposes
   next_rand31().  The external rotamer search reads a recorded-style tape, so
   for Philox we materialize a fresh batch from the same stream before each
   evaluation.  AcMoveTapeRng already carries .draws/.cursor and shares them. */
struct AcPhiloxMoveRng {
	AcPhiloxRng *p;
	inline int next_int() { return p->next_rand31(); }
	inline double next_uniform() { return p->next_uniform(); }
};

template <typename Rng> struct McRngTraits { static constexpr bool is_tape = false; };
template <> struct McRngTraits<AcMoveTapeRng> { static constexpr bool is_tape = true; };

/* Direction draw for mod==0: for Philox, consume from move stream; for a shared
   CPU rand() tape (M4a-2), peek draws[cursor] without advancing because
   ad_energy_noclash_team starts its cursor at 1 to skip that slot. */
inline int mc_draw_mod0_direction(AcPhiloxMoveRng &rng)
{
	return (rng.next_int() % 100 < 50) ? 1 : 0;
}
inline int mc_draw_mod0_direction(AcMoveTapeRng &rng)
{
	return (rng.draws[rng.cursor] % 100 < 50) ? 1 : 0;
}

/* Lane-0 int broadcast to the replica team.  Sub-group broadcast on the GPU
   shuffle path (no work-group barrier); two-barrier local scan on CPU. */
template <typename Sg, typename Gr>
inline int mc_bcast_int(int v, bool shuffle, const Sg &sg, const Gr &group,
                        int rep, int lane, int *sm_bcast)
{
	if (shuffle) {
		return sycl::group_broadcast(sg, v, 0);
	}
	if (lane == 0) sm_bcast[rep] = v;
	sycl::group_barrier(group);
	const int r = sm_bcast[rep];
	sycl::group_barrier(group);
	return r;
}

/* --------------------------------------------------- external task prep --- */

/* Lane 0 stages the M2 task from src_aa and (for Philox) materializes the
   rotamer tape.  For mod==0 the reference ADenergyNoClash draws direction as
   its first rand(); the team tape cursor starts at 1 to skip that slot.  For
   Philox the direction draw is consumed from the move stream here (after the
   crankshaft draws, before the tape), matching the reference draw order; for a
   shared move tape (M4a-2) direction is read from draws[cursor] without
   advancing, and the team base is offset by cursor so the skip lands correctly. */
template <typename Real, int RepsPerWg, typename Rng>
inline void mc_prep_task(AcReplicaWork &w, const AcAA *src_aa, int naa, int nchains,
                         int start, int end, int mod, int direction, Rng &rng,
                         int rep, int lane, const McScratchPtrs<Real> &L)
{
	if (lane != 0) return;
	w.task.input.NAA = naa;
	w.task.input.Nchains = nchains;
	for (int i = 0; i < naa; ++i) w.task.input.aa[i] = src_aa[i];
	w.task.start = start;
	w.task.end = end;
	w.task.mod = mod;
	w.task.direction = direction;
	if constexpr (RepsPerWg == 1) L.sm_len[0] = end - start + 1;
	if constexpr (!McRngTraits<Rng>::is_tape) {
		/* Opt 4: exact draw budget (both directions for mod>=1, 3 jitters for
		   mod=1).  Lane 0 reserves ceil(need/4) whole Philox blocks and flushes
		   idx so the move stream resumes cleanly after the batch; all 32 lanes
		   fill w.task.draws in parallel inside the flat phase loop. */
		const int ndir = (mod == 0) ? 1 : 2;
		const int nrand = (mod == 1) ? 3 : 1;
		int need = ndir * (end - start + 1) * nrand * 24 + 8;
		if (need > ACPP_M2_MAX_DRAWS) need = ACPP_M2_MAX_DRAWS;
		w.philox_need = need;
		w.philox_k0 = rng.p->key[0];
		w.philox_k1 = rng.p->key[1];
		const uint64_t ctr0 = (static_cast<uint64_t>(rng.p->ctr[1]) << 32) | rng.p->ctr[0];
		w.philox_ctr = ctr0;
		const uint64_t next = ctr0 + static_cast<uint64_t>((need + 3) / 4);
		rng.p->ctr[0] = static_cast<uint32_t>(next);
		rng.p->ctr[1] = static_cast<uint32_t>(next >> 32);
		rng.p->idx = 4;
	}
}

/* Lane 0 folds the winning SCRot/G1/G2 back into dst_aa over [start..end]. */
inline void mc_fold_winner(AcReplicaWork &w, AcAA *dst_aa, int start, int end)
{
	for (int j = start; j <= end; ++j) {
		dst_aa[j].SCRot = w.res.state.aa[j].SCRot;
		for (int d = 0; d < 3; ++d) {
			dst_aa[j].g[d] = w.res.state.aa[j].g[d];
			dst_aa[j].g2[d] = w.res.state.aa[j].g2[d];
		}
	}
}

/* Opt 3: bounded copies that touch only the live 0..naa-1 rows/cols (and
   0..nchains chain-start frames) instead of the full 33-slot blocks.  Every
   downstream reader (allowed(), mc_recompute_totals, the PDB writer, the M2/M4
   verifiers) is bounded by naa, so the stale tail is never observed. */
inline void mc_copy_m3_bounded(AcM3State &dst, const AcM3State &src, int naa, int nchains)
{
	dst.NAA = src.NAA;
	dst.Nchains = src.Nchains;
	for (int k = 0; k < naa; ++k) dst.aa[k] = src.aa[k];
	for (int k = 0; k < naa; ++k)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa[k][a][b] = src.xaa[k][a][b];
	for (int c = 0; c <= nchains && c < ACPP_MAX_NAA; ++c)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa_prev[c][a][b] = src.xaa_prev[c][a][b];
	for (int j = 0; j < naa; ++j) dst.erg0[j] = src.erg0[j];
}

inline void mc_copy_state_bounded(AcPeptideState &dst, const AcPeptideState &src, int naa)
{
	dst.NAA = src.NAA;
	dst.Nchains = src.Nchains;
	for (int k = 0; k < naa; ++k) dst.aa[k] = src.aa[k];
	for (int i = 0; i < naa; ++i)
		for (int j = 0; j < naa; ++j) dst.erg[i][j] = src.erg[i][j];
	dst.tot_internal = src.tot_internal;
	dst.loc_energy = src.loc_energy;
}

inline void mc_copy_frames_bounded(AcReplicaFrames &dst, const AcReplicaFrames &src,
                                   int naa, int nchains)
{
	for (int k = 0; k < naa; ++k)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa[k][a][b] = src.xaa[k][a][b];
	for (int c = 0; c <= nchains && c < ACPP_MAX_NAA; ++c)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa_prev[c][a][b] = src.xaa_prev[c][a][b];
}

/* ---------------------------------------------------- internal delta --- */

/* Trial-minus-current internal energy over the moved segment [start..end],
   striped across the 32 lanes.  Mirrors allowed(): moved diagonals (energy1 +
   interior ramabias, termini excluded in the non-cyclic scope), moved-unmoved
   pairs, and moved-moved pairs counted once (j > i).  No loop-carried barrier:
   the term loop is barrier-free, so replicas with different segment lengths
   never deadlock on the GPU shuffle path.  Non-crank phases pass start=1/end=0
   so zero terms are computed while the reduction still runs uniformly.
   Opt 1: each computed e1/e2 is also stored into trial_erg (Real precision,
   widened to double) so the PH_CRANK accept commit reuses it instead of a
   serial lane-0 double re-evaluation.  The BugCompatIndMoved parity path keeps
   its own w.ergt semantics and skips these writes. */
template <typename Real, int RepsPerWg, bool BugCompatIndMoved>
inline Real mc_internal_delta_team(const AcAA *cur_aa, const AcAA *trial_aa,
                                   const double (*cur_erg)[ACPP_MAX_NAA],
                                   double (*trial_erg)[ACPP_MAX_NAA],
                                   const AcInternalParams &p, const AcRamaTables &rama,
                                   int naa, int start, int end,
                                   sycl::nd_item<1> it, int rep, int lane, Real *sm_loc)
{
	const auto sg = it.get_sub_group();
	const auto group = it.get_group();
	const bool shuffle = static_cast<int>(sg.get_local_range()[0]) >= ACPP_MC_LANES;
	const VdwConsts<Real> vc = make_vdw_consts<Real>(p);
	const int nreal = naa - 1;
	const int ndiag = nreal;
	const int nterm = ndiag + nreal * nreal;

	Real part = static_cast<Real>(0);
	for (int t = lane; t < nterm; t += ACPP_MC_LANES) {
		if (t < ndiag) {
			const int i = t + 1;
			if (i >= start && i <= end) {
				Real e1 = energy1_eval<Real>(trial_aa[i], p, vc);
				if (i >= 2 && i <= naa - 2)
					e1 += ramabias_eval<Real>(trial_aa[i - 1], trial_aa[i], trial_aa[i + 1], rama);
				if constexpr (!BugCompatIndMoved) trial_erg[i][i] = static_cast<double>(e1);
				part += e1 - static_cast<Real>(cur_erg[i][i]);
			}
		} else {
			const int q = t - ndiag;
			const int i = q / nreal + 1;
			const int j = q % nreal + 1;
			const bool mi = (i >= start && i <= end);
			const bool mj = (j >= start && j <= end);
			if (mi && j != i && (!mj || j > i)) {
				const AcAA &ri = mi ? trial_aa[i] : cur_aa[i];
				const AcAA &rj = mj ? trial_aa[j] : cur_aa[j];
				/* allowed() evaluates energy2(chaint[i], ...[j]) with a = the
				   moved residue i (order-asymmetric terms), not the higher index. */
				const AcAA &a = ri;
				const AcAA &b = rj;
				const Real e2 = energy2_pair_eval<Real>(a, b, p, vc, rama);
				if constexpr (!BugCompatIndMoved) {
					trial_erg[i][j] = static_cast<double>(e2);
					if (mj && j > i) trial_erg[j][i] = static_cast<double>(e2);
				}
				part += e2 - static_cast<Real>(cur_erg[i][j]);
			}
		}
	}

	if (shuffle) {
		for (int mask = ACPP_MC_LANES / 2; mask > 0; mask >>= 1)
			part += sycl::permute_group_by_xor(sg, part, mask);
		return part;
	}
	sm_loc[rep * ACPP_MC_LANES + lane] = part;
	sycl::group_barrier(group);
	Real r = static_cast<Real>(0);
	if (lane == 0) {
		for (int k = 0; k < ACPP_MC_LANES; ++k) r += sm_loc[rep * ACPP_MC_LANES + k];
	}
	sycl::group_barrier(group);
	return r;
}

/* --------------------------------------------------------- pool / sums --- */

inline void mc_recompute_totals(AcReplicaState &r)
{
	const int naa = r.cur.NAA;
	double ext = 0.0;
	for (int j = 1; j < naa; ++j) {
		r.cur_ade[j] = r.cur.erg[0][j];
		ext += r.cur.erg[0][j];
	}
	r.cur_ext_e = ext;
	double ti = 0.0;
	for (int i = 1; i < naa; ++i)
		for (int j = 1; j <= i; ++j) ti += r.cur.erg[i][j];
	r.cur_tot_internal = ti;
}

/* External-only refresh after a rigid translation (internal energy invariant). */
inline void mc_refresh_ext(AcReplicaState &r)
{
	const int naa = r.cur.NAA;
	double ext = 0.0;
	for (int j = 1; j < naa; ++j) {
		r.cur_ade[j] = r.cur.erg[0][j];
		ext += r.cur.erg[0][j];
	}
	r.cur_ext_e = ext;
}

/* calculateRMSD(): unaligned CA mean-squared distance, (1/(NAA-1)) * sum |dCA|^2. */
inline double mc_rmsd(const AcPeptideState &a, const AcPeptideState &b)
{
	const int naa = a.NAA;
	double s = 0.0;
	for (int i = 1; i < naa; ++i) {
		const double dx = a.aa[i].ca[0] - b.aa[i].ca[0];
		const double dy = a.aa[i].ca[1] - b.aa[i].ca[1];
		const double dz = a.aa[i].ca[2] - b.aa[i].ca[2];
		s += dx * dx + dy * dy + dz * dz;
	}
	return s / (naa - 1);
}

/* copybetween(pool[k], cur): snapshot pose + frames + energies into slot k. */
inline void mc_pool_store(AcReplicaState &r, const AcReplicaFrames &fr, int k,
                          double S, double T)
{
	const int naa = r.cur.NAA;
	mc_copy_state_bounded(r.pool[k].state, r.cur, naa);
	mc_copy_frames_bounded(r.pool[k].frames, fr, naa, r.cur.Nchains);
	r.pool[k].rank_s = S;
	r.pool[k].tot_e = T;
	r.pool[k].ext_e = r.cur_ext_e;
	r.pool[k].valid = 1;
}

/* copybetween(cur, pool[k]): restore pose + frames + energies from slot k. */
inline void mc_pool_load(AcReplicaState &r, AcReplicaFrames &fr, int k)
{
	const int naa = r.pool[k].state.NAA;
	mc_copy_state_bounded(r.cur, r.pool[k].state, naa);
	mc_copy_frames_bounded(fr, r.pool[k].frames, naa, r.pool[k].state.Nchains);
	mc_recompute_totals(r);
}

/* The adcp_mc_loop candidate-slot picker: draw rand%11, then up to 1000 redraws
   until the slot energy satisfies the call-site condition.  mode 0: e < ref;
   mode 1: e <= ref; mode 2: e - target_best <= 5. */
template <typename Rng>
inline int mc_pick_slot(AcReplicaState &r, Rng &rng, int mode, double ref)
{
	int cand = rng.next_int() % ACPP_POOL_SLOTS;
	int tries = 1000;
	while (tries-- > 0) {
		const double e = r.pool[cand].rank_s;
		bool ok;
		if (mode == 0) ok = (e < ref);
		else if (mode == 1) ok = (e <= ref);
		else ok = (e - r.target_best <= 5.0);
		if (ok) break;
		cand = rng.next_int() % ACPP_POOL_SLOTS;
	}
	r.swap_ind = cand;
	return cand;
}

/* Tournament replacement: worse of two random pool[0..9] slots. */
template <typename Rng>
inline int mc_tournament(AcReplicaState &r, Rng &rng)
{
	const int a = rng.next_int() % (ACPP_POOL_SLOTS - 1);
	const int b = rng.next_int() % (ACPP_POOL_SLOTS - 1);
	return (r.pool[a].rank_s > r.pool[b].rank_s) ? a : b;
}

/* ---------------------------------------------------------- one MC step --- */

/* BugCompatIndMoved: lane-0 verbatim mirror of allowed()'s internal loop
   (energy_device.h:5623-5684).  Returns internalloss and writes the persistent
   w.ergt exactly as the CPU does, including the indMoved() start>=end bug that
   skips j<i pairs (leaving stale ergt) for one-residue terminal pivots.  chaint
   residues read w.chaint_aa; unmoved partners read r.cur.aa. */
template <typename Real>
inline double mc_allowed_bug_internal(AcReplicaState &r, AcReplicaWork &w,
                                      const AcInternalParams &p, const AcRamaTables &rama,
                                      int naa, int start, int end)
{
	const VdwConsts<Real> vc = make_vdw_consts<Real>(p);
	double loss = 0.0;
	for (int i = start; i <= end; ++i) {
		for (int j = 1; j < naa; ++j) {
			double q;
			if (j == i) {
				q = energy1_eval<Real>(w.chaint_aa[i], p, vc);
				if (i == 1 || i == naa - 1) {
					/* non-cyclic termini: q += 0 */
				} else if (i == start) {
					q += ramabias_eval<Real>(r.cur.aa[i - 1], w.chaint_aa[i], w.chaint_aa[i + 1], rama);
				} else if (i == end) {
					q += ramabias_eval<Real>(w.chaint_aa[i - 1], w.chaint_aa[i], r.cur.aa[i + 1], rama);
				} else {
					q += ramabias_eval<Real>(w.chaint_aa[i - 1], w.chaint_aa[i], w.chaint_aa[i + 1], rama);
				}
			} else if (mc_ind_moved(j, start, end)) {
				if (j > i) {
					q = energy2_pair_eval<Real>(w.chaint_aa[i], w.chaint_aa[j], p, vc, rama);
					w.ergt[(j - start) * naa + i] = q;
				} else {
					continue; /* CPU skips j<i "moved" pairs: stale ergt survives */
				}
			} else {
				q = energy2_pair_eval<Real>(w.chaint_aa[i], r.cur.aa[j], p, vc, rama);
			}
			w.ergt[(i - start) * naa + j] = q;
			loss += r.cur.erg[i][j] - q;
		}
	}
	return loss;
}

/* Mirror crankshaft()'s chaint->aat refresh: etc/num/id/chainid/SCRot copied
   from chain for every residue, chi from the trial chi sub-event, coordinates
   rebuilt only over [start..end] (outside stays persistent/stale). */
inline void mc_chaint_refresh_crank(AcReplicaState &r, AcReplicaWork &w, int naa, int start, int end)
{
	for (int i = 1; i < naa; ++i) {
		w.chaint_aa[i].etc = r.cur.aa[i].etc;
		w.chaint_aa[i].num = r.cur.aa[i].num;
		w.chaint_aa[i].id = r.cur.aa[i].id;
		w.chaint_aa[i].chainid = r.cur.aa[i].chainid;
		w.chaint_aa[i].SCRot = r.cur.aa[i].SCRot;
		w.chaint_aa[i].chi1 = w.m3trial.aa[i].chi1;
		w.chaint_aa[i].chi2 = w.m3trial.aa[i].chi2;
	}
	for (int i = start; i <= end; ++i) w.chaint_aa[i] = w.m3trial.aa[i];
}

/* transmove/transopt/transmutate refresh chaint fully at entry and commit
   chain = chaint, so afterwards chaint == chain. */
inline void mc_chaint_full(AcReplicaState &r, AcReplicaWork &w, int naa)
{
	for (int i = 1; i < naa; ++i) w.chaint_aa[i] = r.cur.aa[i];
}

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg, typename Rng, bool BugCompatIndMoved = false>
inline void acpp_mc_step_device(AcReplicaState &r, AcReplicaFrames &fr, AcReplicaWork &w,
                                const DeviceGridView<MapT> &grid, const AcRotamerTable *tbl,
                                const AcInternalParams &p, const AcRamaTables &rama,
                                const AcGeomConsts &geom, const AcMcMoveParams &mv,
                                const AcMcConfig &cfg, const AcTransPts *d_transpts,
                                int global_step, Rng &rng,
                                sycl::nd_item<1> it, int rep, int lane, const McScratchPtrs<Real> &L)
{
	const auto sg = it.get_sub_group();
	const auto group = it.get_group();
	const bool shuffle = static_cast<int>(sg.get_local_range()[0]) >= ACPP_MC_LANES;
	const int naa = r.cur.NAA;
	const int i = global_step + 1; /* adcp_mc_loop step index is 1-based */

	/* Lane-0 control state for the phase state machine (scalars only across barriers). */
	int phase = PH_CRANK;
	int moved = 0;
	int start = 0, end = 0, is_crank = 1;
	int opt_step = 0, opt_noimprov = 0, opt_next = 0;
	double opt_ext_best = 0.0, opt_old_ext = 0.0;
	double S = 0.0, T = 0.0;

	/* Snapshot the current pose + frames into the move input (lane 0). */
	auto snapshot_in = [&]() {
		w.m3in.NAA = naa;
		w.m3in.Nchains = r.cur.Nchains;
		for (int k = 0; k < naa; ++k) w.m3in.aa[k] = r.cur.aa[k];
		for (int k = 0; k < naa; ++k)
			for (int a = 0; a < 3; ++a)
				for (int b = 0; b < 3; ++b) w.m3in.xaa[k][a][b] = fr.xaa[k][a][b];
		for (int c = 0; c <= r.cur.Nchains && c < ACPP_MAX_NAA; ++c)
			for (int a = 0; a < 3; ++a)
				for (int b = 0; b < 3; ++b) w.m3in.xaa_prev[c][a][b] = fr.xaa_prev[c][a][b];
		for (int j = 0; j < naa; ++j) w.m3in.erg0[j] = r.cur.erg[0][j];
		mc_copy_m3_bounded(w.m3trial, w.m3in, naa, r.cur.Nchains);
	};

	/* Enter a Solis-Wets transopt run (lane 0).  next: 4 = recompute S + good
	   gate after, 1 = recompute S + bookkeep after, 2 = done after (post-mutate). */
	auto enter_opt = [&](int ph, int next) {
		snapshot_in();
		for (int j = 0; j < naa; ++j) w.best_ade[j] = r.cur.erg[0][j];
		opt_step = 0; opt_noimprov = 0; opt_next = next;
		opt_old_ext = r.cur_ext_e; opt_ext_best = r.cur_ext_e;
		w.opt_mv[0] = w.opt_mv[1] = w.opt_mv[2] = 0.0;
		phase = ph;
		is_crank = 0; start = 1; end = naa - 1;
		/* substep 0: zero movement, mod=1 probe. */
		const int mod = 1;
		mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
		                              1, naa - 1, mod, 1, rng, rep, lane, L);
	};

	/* Prepare the next transopt substep (lane 0). */
	auto prep_opt_substep = [&]() {
		for (int axis = 0; axis < 3; ++axis) {
			if (opt_step == 0) w.opt_mv[axis] = 0.0;
			if (opt_step == 1) w.opt_mv[axis] = 0.2 * rng.next_int() / kAcRandMax - 0.1;
			for (int j = 1; j < naa; ++j)
				m3_translate_atom(w.m3trial.aa[j], axis, w.opt_mv[axis]);
		}
		const int mod = (opt_step == 0) ? 1 : (cfg.transopt_fast ? 2 : 1);
		mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
		                              1, naa - 1, mod, 1, rng, rep, lane, L);
	};

	/* ---- initial PH_CRANK proposal (lane 0) ---- */
	if (lane == 0) {
		if (r.stopped) {
			phase = PH_DONE;
		} else {
			snapshot_in();
			acpp_move_crankshaft(w.m3trial, w.m3in, geom, mv.mc_table, mv.mc_table_n,
			                     mv.ampl, mv.use_gamma_atoms, mv.fix_chi_angles,
			                     mv.fix_CA_atoms, rng, start, end, true);
			/* mod==0 direction draw: adcp_rand()%100<50 ? 1 : 0 (energy_device.h). */
			const int direction = mc_draw_mod0_direction(rng);
			is_crank = 1;
			mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
			                              start, end, 0, direction, rng, rep, lane, L);
		}
	}

	int need_eval = (lane == 0) ? ((phase != PH_DONE) ? 1 : 0) : 0;
	need_eval = mc_bcast_int(need_eval, shuffle, sg, group, rep, lane, L.sm_bcast);

	/* ===================== single-call-site flat phase loop ===================== */
	while (need_eval) {
		/* Publish lane-0 task writes (sub-group barrier on GPU, work-group on CPU). */
		m2_barrier(shuffle, sg, group);
		start = mc_bcast_int(start, shuffle, sg, group, rep, lane, L.sm_bcast);
		end = mc_bcast_int(end, shuffle, sg, group, rep, lane, L.sm_bcast);
		is_crank = mc_bcast_int(is_crank, shuffle, sg, group, rep, lane, L.sm_bcast);

		/* Opt 4: fill the rotamer tape in parallel across all 32 lanes from the
		   lane-0 Philox snapshot published by the barrier above, then barrier so
		   lane 0's tape reads see every lane's writes.  Tape replay (parity) skips
		   this entirely, keeping its barrier sequence unchanged. */
		if constexpr (!McRngTraits<Rng>::is_tape) {
			const int need = w.philox_need;
			const uint64_t ctr0 = w.philox_ctr;
			const uint32_t pk0 = w.philox_k0, pk1 = w.philox_k1;
			for (int blk = lane; blk * 4 < need; blk += ACPP_MC_LANES) {
				uint32_t words[4];
				AcPhiloxRng::philox4x32_block(pk0, pk1, ctr0 + static_cast<uint64_t>(blk), words);
				const int base = blk * 4;
				for (int t = 0; t < 4 && base + t < need; ++t)
					w.task.draws[base + t] = static_cast<int32_t>(words[t] & 0x7fffffffu);
			}
			m2_barrier(shuffle, sg, group);
		}

		/* ONE unconditional external evaluation. */
		const int32_t *tape;
		if constexpr (McRngTraits<Rng>::is_tape) { tape = rng.draws + rng.cursor; }
		else { tape = w.task.draws; }
		ad_energy_noclash_team<MapT, Real, F32Mode, RepsPerWg>(
			grid, tbl, w.task, true, w.res, AcTapeRng{tape, 0}, it, rep, lane,
			L.coords, L.ef, L.eb, L.indices, L.aux, L.scores, L.ords, L.best, L.rot,
			L.win, L.last, L.center, L.cursor, L.sm_fixed, L.sm_ind, L.sm_len,
			L.prev_h, L.prev_cb, L.gflag);

		if (lane == 0) {
			mc_fold_winner(w, w.m3trial.aa, start, end);
			if constexpr (McRngTraits<Rng>::is_tape) rng.cursor += L.cursor[rep];
			/* allowed() reads chaint AFTER ADenergyNoClash writes the winning
			   rotamers, so refresh chaint_aa from the post-fold trial here. */
			if constexpr (BugCompatIndMoved)
				if (is_crank) mc_chaint_refresh_crank(r, w, naa, start, end);
		}
		m2_barrier(shuffle, sg, group);

		/* ONE unconditional internal delta (zero terms for non-crank phases). */
		const int d_start = is_crank ? start : 1;
		const int d_end = is_crank ? end : 0;
		const Real d_int = mc_internal_delta_team<Real, RepsPerWg, BugCompatIndMoved>(
			r.cur.aa, w.m3trial.aa, r.cur.erg, w.trial_erg, p, rama, naa, d_start, d_end,
			it, rep, lane, L.sm_loc);

		/* ---- lane-0 result processing + phase advance (no barriers) ---- */
		if (lane == 0) {
			int glue = -1; /* -1 = an eval phase is ready; >=0 = run glue state */

			if (phase == PH_CRANK) {
				/* allowed() Metropolis (energy_device.h:5515-5823). */
				double externalloss = 0.0;
				for (int j = start; j <= end; ++j)
					externalloss += r.cur.erg[0][j] - w.res.ade[j];
				double internalloss;
				if constexpr (BugCompatIndMoved)
					internalloss = mc_allowed_bug_internal<double>(r, w, p, rama, naa, start, end);
				else
					internalloss = -static_cast<double>(d_int);
				const double loss = internalloss + externalloss; /* SSloss=0 */
				double ek = r.cur_ext_k;
				if (loss < -10.0) ek *= 0.15;
				int accept;
				if (loss >= 0.0) {
					accept = 1; /* no RNG draw */
				} else {
					accept = (sycl::exp(cfg.beta * loss * ek) * kAcRandMax
					          >= static_cast<double>(rng.next_int())) ? 1 : 0;
				}
				if (accept) {
					/* Commit the whole moved segment coordinates first. */
					for (int k = start; k <= end; ++k) r.cur.aa[k] = w.m3trial.aa[k];
					if constexpr (BugCompatIndMoved) {
						/* allowed() commits erg[i][j] = erg[j][i] = chaint->ergt
						   (energy_device.h:5796-5798), including stale entries the
						   indMoved() bug left untouched for terminal pivots. */
						for (int i = start; i <= end; ++i)
							for (int j = 1; j < naa; ++j) {
								const double q = w.ergt[(i - start) * naa + j];
								r.cur.erg[i][j] = q;
								r.cur.erg[j][i] = q;
							}
					} else {
						/* Opt 1: reuse the energies mc_internal_delta_team already
						   computed in parallel across the 32 lanes (Real precision,
						   captured in w.trial_erg).  No serial lane-0 double
						   re-evaluation of energy1/ramabias/energy2 here. */
						for (int k = start; k <= end; ++k) {
							r.cur.erg[k][k] = w.trial_erg[k][k];
							for (int j = 1; j < naa; ++j) {
								if (j == k) continue;
								const bool mj = (j >= start && j <= end);
								if (mj && j < k) continue; /* counted at (j,k) */
								const double e2 = w.trial_erg[k][j];
								r.cur.erg[k][j] = e2;
								r.cur.erg[j][k] = e2;
							}
						}
					}
					/* crankshaft frame commit: xaa[start-1] or xaa_prev, xaa[start..end]. */
					for (int k = start; k <= end; ++k)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b) fr.xaa[k][a][b] = w.m3trial.xaa[k][a][b];
					for (int c = 0; c <= r.cur.Nchains && c < ACPP_MAX_NAA; ++c)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b) fr.xaa_prev[c][a][b] = w.m3trial.xaa_prev[c][a][b];
					if (start >= 1 && start - 1 < ACPP_MAX_NAA)
						for (int a = 0; a < 3; ++a)
							for (int b = 0; b < 3; ++b) fr.xaa[start - 1][a][b] = w.m3trial.xaa[start - 1][a][b];
					for (int j = start; j <= end; ++j) r.cur.erg[0][j] = w.res.ade[j];
					double sum = 0.0;
					for (int j = 1; j < naa; ++j) sum += r.cur.erg[0][j];
					r.cur.erg[0][0] = sum;
					mc_recompute_totals(r);
					++r.accept_crank;
					moved = 1;
				} else {
					moved = 0;
					/* move(): crank reject -> 10% transmove gate. */
					if (rng.next_int() % 100 < 10) {
						snapshot_in();
						const int vecind1 = rng.next_int() % (naa - 1) + 1;
						int vecind2 = vecind1;
						while (vecind2 == vecind1) vecind2 = rng.next_int() % (naa - 1) + 1;
						double transvec[3];
						m3_subtract(transvec, w.m3in.aa[vecind1].c, w.m3in.aa[vecind2].c);
						const double length = static_cast<double>(rng.next_int()) / kAcRandMax;
						int di = vecind2 - vecind1;
						if (di < 0) di = -di;
						for (int axis = 0; axis < 3; ++axis) {
							const double mvv = (length > 0.4)
								? 2.0 * rng.next_int() / kAcRandMax - 1.0
								: transvec[axis] * length / di;
							for (int j = 1; j < naa; ++j) m3_translate_atom(w.m3trial.aa[j], axis, mvv);
						}
						phase = PH_TRANSMOVE;
						is_crank = 0; start = 1; end = naa - 1;
						mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
						                              1, naa - 1, 1, 1, rng, rep, lane, L);
					} else {
						++r.reject_crank;
						glue = 0; /* post-move gate */
					}
				}
				if (accept) glue = 0; /* post-move gate */
			} else if (phase == PH_TRANSMOVE) {
				/* transmove() linear acceptance (energy_device.h:3650-3704). */
				double externalloss = 0.0;
				for (int j = 1; j < naa; ++j)
					externalloss += r.cur.erg[0][j] - w.res.ade[j];
				double ek = r.cur_ext_k;
				if (externalloss < -10.0) ek *= 0.05;
				if (externalloss < 0.0
				    && externalloss * kAcRandMax * ek < -static_cast<double>(rng.next_int())) {
					moved = 0;
					++r.reject_crank; /* move() folds transmove reject into reject_counter */
				} else {
					for (int k = 1; k < naa; ++k) r.cur.aa[k] = w.m3trial.aa[k];
					double sum = 0.0;
					for (int j = 1; j < naa; ++j) { r.cur.erg[0][j] = w.res.ade[j]; sum += w.res.ade[j]; }
					r.cur.erg[0][0] = sum;
					mc_refresh_ext(r);
					++r.accept_trans;
					moved = 1;
					if constexpr (BugCompatIndMoved) mc_chaint_full(r, w, naa);
				}
				glue = 0; /* post-move gate */
			} else if (phase == PH_TRANSOPT_0 || phase == PH_TRANSOPT_1) {
				/* transopt() Solis-Wets step result (energy_device.h:6027-6118). */
				double curr_ext = 0.0;
				for (int j = 1; j < naa; ++j) curr_ext += w.res.ade[j];
				if (curr_ext < opt_ext_best) {
					opt_ext_best = curr_ext;
					for (int j = 1; j < naa; ++j) w.best_ade[j] = w.res.ade[j];
					opt_noimprov = 0;
					for (int axis = 0; axis < 3; ++axis)
						w.opt_mv[axis] = 0.2 * rng.next_int() / kAcRandMax - 0.1;
				} else {
					for (int axis = 0; axis < 3; ++axis) {
						for (int j = 1; j < naa; ++j)
							m3_translate_atom_undo(w.m3trial.aa[j], axis, w.opt_mv[axis]);
						if (rng.next_int() % 100 > 20) w.opt_mv[axis] = -w.opt_mv[axis] / 2;
					}
					++opt_noimprov;
				}
				++opt_step;
				if (opt_step < 10 && opt_noimprov < 3) {
					prep_opt_substep(); /* stay in phase, next substep */
				} else {
					/* Commit the trial pose at exit (best backbone position; side
					   chains carry the last evaluation's rotamers, exactly as the
					   live transopt commits chaint->aat) plus the best energies. */
					if (!(opt_ext_best - opt_old_ext > -0.00001)) {
						for (int k = 1; k < naa; ++k) r.cur.aa[k] = w.m3trial.aa[k];
						double sum = 0.0;
						for (int j = 1; j < naa; ++j) { r.cur.erg[0][j] = w.best_ade[j]; sum += w.best_ade[j]; }
						r.cur.erg[0][0] = sum;
						mc_refresh_ext(r);
						if constexpr (BugCompatIndMoved) mc_chaint_full(r, w, naa);
					}
					if (opt_next == 4) glue = 4;       /* recompute S, good gate */
					else if (opt_next == 1) glue = 1;  /* recompute S, then bookkeep */
					else glue = 2;                     /* post-mutate: done */
				}
			} else if (phase == PH_TRANSMUTATE) {
				/* transmutate() always accepts (energy_device.h:5914-5930). */
				for (int k = 1; k < naa; ++k) r.cur.aa[k] = w.m3trial.aa[k];
				double sum = 0.0;
				for (int j = 1; j < naa; ++j) { r.cur.erg[0][j] = w.res.ade[j]; sum += w.res.ade[j]; }
				r.cur.erg[0][0] = sum;
				mc_refresh_ext(r);
				if constexpr (BugCompatIndMoved) mc_chaint_full(r, w, naa);
				enter_opt(PH_TRANSOPT_1, 2); /* post-mutate transopt, then done */
			}

			/* move() persistence: adcp_mc_loop assigns rep->moved = move()
			   only on the normal path; the i==1 changeamp=-1 reset path leaves
			   rep->moved at its prior value (0 for a fresh replica), so the 1%
			   post-move transopt gate below skips its draw on step 1. */
			if (global_step != 0) r.moved = moved;

			/* ---- lane-0 glue (no barriers): post-move gate / S / bookkeeping ---- */
			while (glue >= 0) {
				if (glue == 0) {
					/* post-move 1% transopt gate (evaluated once, after move()). */
					if (r.moved && rng.next_int() % 1000 < 10) {
						enter_opt(PH_TRANSOPT_0, 4);
						glue = -1;
						break;
					}
					glue = 4;
				} else if (glue == 4) {
					/* recompute S, then the good-energy hard-minimization gate. */
					T = r.cur_tot_internal + r.cur_ext_e;
					S = 0.25 * T + 0.75 * r.cur_ext_e;
					if (S - r.target_best <= 5.0) {
						enter_opt(PH_TRANSOPT_1, 1);
						glue = -1;
						break;
					}
					glue = 3;
				} else if (glue == 1) {
					/* recompute S after a good-energy transopt, then bookkeep. */
					T = r.cur_tot_internal + r.cur_ext_e;
					S = 0.25 * T + 0.75 * r.cur_ext_e;
					glue = 3;
				} else if (glue == 2) {
					phase = PH_DONE;
					glue = -1;
				} else { /* glue == 3: adcp_mc_loop bookkeeping */
					/* external_k annealing. */
					if (r.cur_ext_k < r.base_ext_k && i % 10000 == 0)
						r.cur_ext_k *= 1.02;
					else if (r.cur_ext_k > r.base_ext_k)
						r.cur_ext_k = r.base_ext_k;

					/* stuck detection. */
					if (sycl::fabs(S - r.last_target_e) < 0.001) {
						++r.stuckcount;
						if (r.stuckcount >= 1000) {
							const int k = mc_pick_slot(r, rng, 0, S);
							mc_pool_load(r, fr, k);
							r.last_target_e = r.pool[k].rank_s;
							r.last_index = i;
							r.stuckcount = 0;
						}
						phase = PH_DONE; /* continue: skip pool/restart */
						glue = -1;
						break;
					}
					r.stuckcount = 0;
					r.last_target_e = S;

					if (S - r.target_best < -0.001) {
						/* new global best. */
						if (r.cur_ext_k != r.base_ext_k && i > 100000)
							r.cur_ext_k = r.base_ext_k;
						r.reset_index = i; r.best_index = i;
						r.last_index = i; r.last_good_index = i;
						int in_cache = 0;
						for (int k = 0; k < ACPP_POOL_SLOTS - 1; ++k) {
							if (r.pool[k].rank_s == 9999.0) r.swap_ind = k;
							if (mc_rmsd(r.pool[k].state, r.cur) < 4.0) {
								in_cache = 1;
								if (S < r.pool[k].rank_s) {
									r.target_best = S;
									mc_pool_store(r, fr, k, S, T);
								}
								break;
							}
						}
						if (!in_cache) {
							if (r.pool[r.swap_ind].rank_s != 9999.0)
								r.swap_ind = mc_tournament(r, rng);
							/* demote the old best slot into the chosen slot. */
							AcPoolSlot &dst = r.pool[r.swap_ind];
							const AcPoolSlot &src = r.pool[ACPP_POOL_SLOTS - 1];
							const int naa = src.state.NAA;
							mc_copy_state_bounded(dst.state, src.state, naa);
							mc_copy_frames_bounded(dst.frames, src.frames, naa, src.state.Nchains);
							dst.rank_s = src.rank_s;
							dst.tot_e = src.tot_e;
							dst.ext_e = src.ext_e;
							dst.valid = src.valid;
						}
						r.target_best = S;
						r.best_rank_s = S;
						mc_pool_store(r, fr, ACPP_POOL_SLOTS - 1, S, T);
						phase = PH_DONE; glue = -1;
					} else if (i - r.best_index > 10000000) {
						r.stopped = 1;
						phase = PH_DONE; glue = -1;
					} else if (i - r.reset_index > 1000000 && i - r.mutate_index > 200000
					           && r.cur_ext_k == r.base_ext_k) {
						/* heat restart. */
						r.cur_ext_k = r.base_ext_k * 0.5;
						const int k = mc_pick_slot(r, rng, 1, r.target_best + 5.0);
						mc_pool_load(r, fr, k);
						int do_mutate = (rng.next_int() % 10000 > 9500) ? 1 : 0;
						if (!do_mutate) (void)rng.next_int(); /* always-false flip gate draw */
						r.last_good_index = i; r.reset_index = i; r.last_index = i;
						if (do_mutate && d_transpts->count > 1) {
							r.mutate_index = i;
							snapshot_in();
							const int tid = rng.next_int() % d_transpts->count;
							const int centerAAID = (naa + 1) / 2;
							double transvec[3];
							transvec[0] = -w.m3in.aa[centerAAID].c[0] + d_transpts->Xpts[tid];
							transvec[1] = -w.m3in.aa[centerAAID].c[1] + d_transpts->Ypts[tid];
							transvec[2] = -w.m3in.aa[centerAAID].c[2] + d_transpts->Zpts[tid];
							for (int axis = 0; axis < 3; ++axis)
								for (int j = 1; j < naa; ++j)
									m3_translate_atom(w.m3trial.aa[j], axis, transvec[axis]);
							phase = PH_TRANSMUTATE;
							is_crank = 0; start = 1; end = naa - 1;
							const int direction = mc_draw_mod0_direction(rng);
							mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
							                              1, naa - 1, 0, direction, rng, rep, lane, L);
							glue = -1;
						} else {
							if (do_mutate) r.mutate_index = i;
							phase = PH_DONE; glue = -1;
						}
					} else if (S - r.target_best <= 5.0) {
						/* good energy: cluster update + good-pool swap. */
						int in_cache = 0;
						for (int k = 0; k < ACPP_POOL_SLOTS - 1; ++k) {
							if (r.pool[k].rank_s == 9999.0) r.swap_ind = k;
							if (mc_rmsd(r.pool[k].state, r.cur) < 4.0) {
								in_cache = 1;
								if (S < r.pool[k].rank_s) {
									mc_pool_store(r, fr, k, S, T);
									r.last_good_index = i;
								}
								break;
							}
						}
						if (!in_cache) {
							if (r.pool[r.swap_ind].rank_s != 9999.0)
								r.swap_ind = mc_tournament(r, rng);
							if (r.pool[r.swap_ind].rank_s > S) {
								mc_pool_store(r, fr, r.swap_ind, S, T);
								r.last_good_index = i;
							}
						}
						if (i - r.last_good_index > 100000 && i - r.mutate_index > 200000
						    && rng.next_int() % 10000 < 5000) {
							const int k = mc_pick_slot(r, rng, 1, S);
							mc_pool_load(r, fr, k);
							(void)rng.next_int(); /* flip gate draw (swapFlipChain=0) */
							r.last_good_index = i;
						}
						r.last_index = i;
						phase = PH_DONE; glue = -1;
					} else if (i - r.last_index > 50000 && i - r.mutate_index > 200000) {
						/* bad-pool restart. */
						if (rng.next_int() % 10000 < 9500) {
							const int k = mc_pick_slot(r, rng, 2, 0.0);
							mc_pool_load(r, fr, k);
							(void)rng.next_int(); /* always-false flip gate draw */
							r.last_index = i;
							phase = PH_DONE; glue = -1;
						} else {
							const int k = mc_pick_slot(r, rng, 1, S);
							mc_pool_load(r, fr, k);
							r.last_index = i; r.mutate_index = i;
							if (d_transpts->count > 1) {
								snapshot_in();
								const int tid = rng.next_int() % d_transpts->count;
								const int centerAAID = (naa + 1) / 2;
								double transvec[3];
								transvec[0] = -w.m3in.aa[centerAAID].c[0] + d_transpts->Xpts[tid];
								transvec[1] = -w.m3in.aa[centerAAID].c[1] + d_transpts->Ypts[tid];
								transvec[2] = -w.m3in.aa[centerAAID].c[2] + d_transpts->Zpts[tid];
								for (int axis = 0; axis < 3; ++axis)
									for (int j = 1; j < naa; ++j)
										m3_translate_atom(w.m3trial.aa[j], axis, transvec[axis]);
								phase = PH_TRANSMUTATE;
								is_crank = 0; start = 1; end = naa - 1;
								const int direction = mc_draw_mod0_direction(rng);
								mc_prep_task<Real, RepsPerWg>(w, w.m3trial.aa, naa, r.cur.Nchains,
								                              1, naa - 1, 0, direction, rng, rep, lane, L);
								glue = -1;
							} else {
								enter_opt(PH_TRANSOPT_1, 2);
								glue = -1;
							}
						}
					} else {
						phase = PH_DONE; glue = -1;
					}
				}
			}
			need_eval = (phase != PH_DONE) ? 1 : 0;
		}
		need_eval = mc_bcast_int(need_eval, shuffle, sg, group, rep, lane, L.sm_bcast);
	}
}

/* ------------------------------------------------------- chunk launcher --- */

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg>
class McChunkKernel;

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg = 1>
sycl::event launch_mc_chunk(sycl::queue &q, const DeviceGridView<MapT> &grid,
                            const AcRotamerTable *tbl, const AcInternalParams *d_params,
                            const AcRamaTables *d_rama, const AcGeomConsts *d_geom,
                            const AcMcMoveParams *d_move, const AcTransPts *d_transpts,
                            AcReplicaState *d_reps, AcReplicaFrames *d_frames,
                            AcReplicaWork *d_work, const AcMcConfig &cfg, int num_replicas)
{
	constexpr int wg = ACPP_MC_LANES * RepsPerWg;
	const int nw = (num_replicas + RepsPerWg - 1) / RepsPerWg;

	return q.submit([&](sycl::handler &h) {
		sycl::local_accessor<Real, 1> coords(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS * 3), h);
		sycl::local_accessor<Real, 1> ef(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), h);
		sycl::local_accessor<Real, 1> eb(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), h);
		sycl::local_accessor<int, 1> indices(sycl::range<1>(RepsPerWg * 3 * ACPP_MAX_ROTAMERS), h);
		sycl::local_accessor<int, 1> ords(sycl::range<1>(wg), h);
		sycl::local_accessor<int, 1> rot(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> cursor(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> gflag(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> aux(sycl::range<1>(RepsPerWg * 10), h);
		sycl::local_accessor<Real, 1> scores(sycl::range<1>(wg), h);
		sycl::local_accessor<Real, 1> best(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> prev_h(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> prev_cb(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<float, 1> win(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<float, 1> last(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<double, 1> center(sycl::range<1>(RepsPerWg * 3), h);
		sycl::local_accessor<int, 1> sm_fixed(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> sm_ind(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> sm_len(sycl::range<1>(1), h);
		sycl::local_accessor<Real, 1> sm_loc(sycl::range<1>(wg), h);
		sycl::local_accessor<int, 1> sm_bcast(sycl::range<1>(RepsPerWg), h);

		h.parallel_for<McChunkKernel<MapT, Real, F32Mode, RepsPerWg>>(
			sycl::nd_range<1>(sycl::range<1>(nw * wg), sycl::range<1>(wg)),
			[=](sycl::nd_item<1> it) {
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep = lid / ACPP_MC_LANES;
				const int lane = lid % ACPP_MC_LANES;
				const int idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep;
				const bool active = (idx < num_replicas);

				McScratchPtrs<Real> L;
				L.coords = &coords[0]; L.ef = &ef[0]; L.eb = &eb[0];
				L.indices = &indices[0]; L.aux = &aux[0]; L.scores = &scores[0];
				L.ords = &ords[0]; L.best = &best[0]; L.rot = &rot[0];
				L.win = &win[0]; L.last = &last[0]; L.center = &center[0];
				L.cursor = &cursor[0]; L.sm_fixed = &sm_fixed[0]; L.sm_ind = &sm_ind[0];
				L.sm_len = &sm_len[0]; L.prev_h = &prev_h[0]; L.prev_cb = &prev_cb[0];
				L.gflag = &gflag[0]; L.sm_loc = &sm_loc[0]; L.sm_bcast = &sm_bcast[0];

				/* GPU path: fix the team step count once (work-group-uniform)
				   so every external evaluation hits an identical sub-group
				   barrier sequence regardless of segment length. */
				if constexpr (RepsPerWg > 1) {
					if (lid == 0) L.sm_len[0] = d_reps[0].cur.NAA - 1;
					sycl::group_barrier(it.get_group());
				}
				if (!active) return;

				AcReplicaState &r = d_reps[idx];
				AcReplicaFrames &fr = d_frames[idx];
				AcReplicaWork &w = d_work[idx];
				AcPhiloxMoveRng rng{&r.rng};

				for (int s = 0; s < cfg.num_steps_this_chunk; ++s) {
					const int global_step = cfg.start_step + s;
					acpp_mc_step_device<MapT, Real, F32Mode, RepsPerWg>(
						r, fr, w, grid, tbl, *d_params, *d_rama, *d_geom, *d_move,
						cfg, d_transpts, global_step, rng, it, rep, lane, L);
				}
			});
	});
}

} // namespace adcp_acpp

#endif /* ADCP_ACPP_MC_ENGINE_HPP */