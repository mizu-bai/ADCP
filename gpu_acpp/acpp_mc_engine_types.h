#ifndef ADCP_ACPP_MC_ENGINE_TYPES_H
#define ADCP_ACPP_MC_ENGINE_TYPES_H

/* M4a-1 resident multi-replica MC engine types.
 *
 * Pointer-free POD state shared by the host CLI and the SYCL device kernel.
 * The C-compatible structs (AcPoolSlot, AcMcConfig, AcMcMoveParams,
 * AcReplicaFrames) are usable from the C99 host bridge; AcReplicaState embeds
 * the C++ AcPhiloxRng and is therefore C++-only.  Every constant the moves
 * read is copied verbatim from the live CPU engine by acpp_host_bridge.c.
 *
 * Index convention matches ADCP: NAA = n_res + 1, aa[0] is a dummy, real
 * residues are aa[1..NAA-1].  The internal energy matrix lives in
 * AcPeptideState.erg; row 0 carries the external (grid) energy.  The peptide
 * bond frames (xaa / xaa_prev) that crankshaft rotates live in AcReplicaFrames
 * so AcPeptideState stays the M1-verified layout.  Each pool slot carries its
 * own frames so a pool swap restores the exact bond geometry (copybetween).
 */

#include <stdint.h>
#include "acpp_peptide_types.h"
#include "acpp_mc_moves_types.h"

#ifdef __cplusplus
#include <type_traits>
#include "acpp_rng.hpp"
extern "C" {
#endif

#define ACPP_POOL_SLOTS        11   /* 10 clustered alternatives + best slot */
#define ACPP_MC_LANES          32   /* one cooperative team per replica */
#define ACPP_POOL_EMPTY        9999.0 /* adcp_mc_loop swapEnergy empty sentinel */

/* Peptide bond frames kept resident alongside AcPeptideState.  xaa[i] is the
   CA(i)->CA(i+1) frame triplet; xaa_prev[c] is the chain-start frame. */
typedef struct AcReplicaFrames {
	double xaa[ACPP_MAX_NAA][3][3];
	double xaa_prev[ACPP_MAX_NAA][3][3];
} AcReplicaFrames;

/* One best-pool slot: a full pose snapshot plus its bond frames and ranking
   energies.  rank_s = 0.25 * totE + 0.75 * extE (the ADCP ranking objective).
   rank_s == ACPP_POOL_EMPTY marks an unfilled slot (still holding init pose). */
typedef struct AcPoolSlot {
	AcPeptideState state;
	AcReplicaFrames frames;
	double rank_s;
	double tot_e;   /* totalE = tot_internal + extE */
	double ext_e;   /* extE = erg[0,0] */
	int32_t valid;
	int32_t _pad;
} AcPoolSlot;

/* Per-run MC configuration.  transopt_fast selects the external evaluation
   mode inside transopt: 0 = orig2019 (mod=1), 1 = fast (mod=2).  ext_k_start
   (0.5) seeds each replica's cur_ext_k; ext_k_end (1.0) is base_ext_k. */
typedef struct AcMcConfig {
	int32_t total_steps;
	int32_t chunk_steps;
	int32_t transopt_fast;
	int32_t start_step;            /* global step index of this chunk */
	int32_t num_steps_this_chunk;
	double beta;                   /* thermobeta = 1.0 */
	double ext_k_start;            /* 0.5 */
	double ext_k_end;              /* 1.0 */
} AcMcConfig;

/* Move machinery constants packed from the live CPU engine: the crankshaft
   segment lookup table, the model flags, and the rotation amplitude. */
typedef struct AcMcMoveParams {
	int32_t use_gamma_atoms;
	int32_t fix_chi_angles;
	int32_t fix_CA_atoms;
	int32_t external_type;
	double ampl;                   /* model amplitude (-0.1 in standard Opt=1) */
	int32_t mc_table[ACPP_M3_MC_TABLE_LEN];
	int32_t mc_table_n[4];
} AcMcMoveParams;

/* The transpoint table type (M3 name AcTransPoints); alias for the M4 seam. */
typedef AcTransPoints AcTransPts;

#ifdef __cplusplus
} /* extern "C" */

/* Full resident replica state.  cur is the committed pose; trial is scratch.
   The Philox stream is keyed by (seed, replica_id) so replicas are
   deterministic and uncorrelated across backends.  Counters match move():
   accept_crank (crankshaft accepts), accept_trans (transmove accepts), and
   reject_crank (crank rejects that did not become an accepted transmove);
   reject_trans stays 0 because move() folds transmove rejects into
   reject_counter.  The pool/anneal/restart fields mirror adcp_replica. */
typedef struct AcReplicaState {
	AcPeptideState cur;
	AcPeptideState trial;
	adcp_acpp::AcPhiloxRng rng;
	double cur_tot_internal;
	double cur_ext_e;
	double cur_ade[ACPP_MAX_NAA];
	uint64_t accept_crank;
	uint64_t reject_crank;
	uint64_t accept_trans;
	uint64_t reject_trans;
	AcPoolSlot pool[ACPP_POOL_SLOTS];
	double best_rank_s;     /* mirror of target_best, for reporting */
	double cur_ext_k;       /* annealing external_k[0], starts 0.5 */
	double base_ext_k;      /* rep->external_k, 1.0 */
	double target_best;     /* g_sim.targetBest, starts 9999 */
	double last_target_e;   /* rep->lastTargetEnergy */
	int32_t stuckcount;
	int32_t swap_ind;       /* rep->swapInd, persists across steps */
	int32_t reset_index;
	int32_t best_index;
	int32_t last_index;
	int32_t last_good_index;
	int32_t mutate_index;
	int32_t moved;
	int32_t stopped;
} AcReplicaState;

static_assert(std::is_trivially_copyable_v<AcPoolSlot>, "AcPoolSlot must be POD");
static_assert(std::is_trivially_copyable_v<AcMcConfig>, "AcMcConfig must be POD");
static_assert(std::is_trivially_copyable_v<AcMcMoveParams>, "AcMcMoveParams must be POD");
static_assert(std::is_trivially_copyable_v<AcReplicaFrames>, "AcReplicaFrames must be POD");
static_assert(std::is_trivially_copyable_v<AcReplicaState>, "AcReplicaState must be POD");
#endif

#endif /* ADCP_ACPP_MC_ENGINE_TYPES_H */