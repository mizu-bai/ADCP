#ifndef ADCP_M4_PARITY_TYPES_H
#define ADCP_M4_PARITY_TYPES_H

/* M4a-2 exact 50-step consecutive MC trajectory parity format.
 *
 * A compact pointer-free POD dump of one authentic adcp_mc_loop run (50 steps,
 * Opt=1,0.25,0.75,0.0; external=5,constrains,1.0,1.0) on a real receptor.  The
 * CPU reference (m4_parity_ref.c) links the live C99 engine and records every
 * rand() draw plus a per-step checkpoint; the SYCL replay (m4_parity_acpp.cpp)
 * loads this dump and drives acpp_mc_step_device<double,double,false,1,
 * AcMoveTapeRng> over the identical tape, comparing every step.
 *
 * File layout:
 *   AcM4Header            (fixed POD: static tables + initial/final states +
 *                          per-step checkpoints + pool energies)
 *   int32_t draws[num_draws]   (the exact rand() tape, steps 1..50)
 *   double  maps[9 * npts]     (lower_gridenergy-transformed receptor maps)
 *
 * checks[s-1] holds the state at the END of step s (s = 1..N_STEPS).  The
 * initial post-transmutate pose is `start`; the swap pool is initialized from
 * `pool_start` (the PRE-transmutate pose, exactly as main.c simulate() copies
 * the pool before the initial transmutate).
 */

#include <stdint.h>
#include "acpp_types.h"
#include "acpp_peptide_types.h"
#include "acpp_mc_moves_types.h"
#include "acpp_mc_engine_types.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ACPP_M4_MAGIC        0x41434D34u /* "ACM4" */
#define ACPP_M4_N_STEPS      50
#define ACPP_M4_MAX_DRAWS    1000000
#define ACPP_M4_MODE_ORIG    0
#define ACPP_M4_MODE_FAST    1

/* One end-of-step checkpoint.  Counters mirror move(): accept_crank =
   sim.accept_counter, reject_crank = sim.reject_counter (crank rejects plus
   transmove rejects), accept_trans = the static transaccept counter.  rank_s
   is g_sim.currTargetEnergy = 0.25*totE + 0.75*extE; target_best is
   g_sim.targetBest; cur_ext_k is the annealing external_k[0]. */
typedef struct AcM4StepCheck {
	int64_t accept_crank;
	int64_t reject_crank;
	int64_t accept_trans;
	int64_t draw_cursor;
	double tot_internal;
	double ext_e;
	double rank_s;
	double target_best;
	double cur_ext_k;
} AcM4StepCheck;

typedef struct AcM4Header {
	uint32_t magic;
	int32_t mode;            /* ACPP_M4_MODE_ORIG / ACPP_M4_MODE_FAST */
	int32_t n_steps;
	int32_t max_naa;
	int32_t rotamer_cap;
	int32_t naa, nchains, n_res;
	int32_t num_draws;
	int32_t seed;
	int32_t transopt_fast;   /* compile-switch ADCP_TRANSOPT_FAST (0 or 1) */
	int32_t _pad0;

	AcGridMeta grid;
	AcInternalParams params;
	AcRamaTables rama;
	AcGeomConsts geom;
	AcTransPoints transpts;
	AcRotamerTable rot;
	AcMcMoveParams move;

	AcPeptideState start;        /* initial committed pose (post-transmutate) */
	AcReplicaFrames frames;      /* initial peptide bond frames */
	AcPeptideState pool_start;   /* pre-transmutate swap-pool pose */
	AcReplicaFrames pool_frames;
	double init_tot_internal;
	double init_ext_e;

	AcM4StepCheck checks[ACPP_M4_N_STEPS]; /* checks[s-1] = end of step s */
	double step_erg[ACPP_M4_N_STEPS][ACPP_MAX_NAA][ACPP_MAX_NAA]; /* end-of-step erg */
	AcAA step_aa[ACPP_M4_N_STEPS][ACPP_MAX_NAA]; /* end-of-step residues */
	double init_ergt[ACPP_MAX_NAA * ACPP_MAX_NAA]; /* chaint->ergt before step 1 */

	AcPeptideState final_state;
	AcReplicaFrames final_frames;
	double pool_rank_s[ACPP_POOL_SLOTS];
	double pool_tot_e[ACPP_POOL_SLOTS];
	double pool_ext_e[ACPP_POOL_SLOTS];
	int32_t pool_valid[ACPP_POOL_SLOTS];
	int32_t _pad1;

	/* Event coverage counters (proof the seed exercises every active path). */
	int64_t ev_crank_calls;
	int64_t ev_crank_accept;
	int64_t ev_transmove_calls;
	int64_t ev_transmove_accept;
	int64_t ev_transopt_calls;
	int64_t ev_transmutate_calls;

	uint64_t tape_checksum;
	size_t npts;             /* grid points per map (NX*NY*NZ) */
} AcM4Header;

#ifdef __cplusplus
}
static_assert(std::is_trivially_copyable_v<AcM4StepCheck>, "AcM4StepCheck must be POD");
static_assert(std::is_trivially_copyable_v<AcM4Header>, "AcM4Header must be POD");
#endif

#endif /* ADCP_M4_PARITY_TYPES_H */