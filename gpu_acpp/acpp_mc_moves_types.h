#ifndef ADCP_ACPP_MC_MOVES_TYPES_H
#define ADCP_ACPP_MC_MOVES_TYPES_H

/* M3 flat POD move types: transpoints, peptide geometry constants, move
 * state, and the binary reference dump layout (gpu_acpp/build/m3_cases.bin).
 *
 * Pure C/C++ shared header: no pointers inside any struct, no engine
 * includes.  Every constant is copied verbatim from the live CPU globals
 * (peptide_init()) and model_params by m3_ref.c after ADCP's own
 * initialization, so the device moves use the authentic geometry.
 *
 * Index convention matches ADCP: NAA = n_res + 1, aa[0] is a dummy, real
 * residues are aa[1..NAA-1].  xaa[i] is the CA(i)->CA(i+1) frame triplet;
 * xaa_prev[c] holds the chain-start frame of chain c.  erg0[j] is row 0 of
 * the energy matrix (the external row), the only row the geometry moves
 * read or write.
 */

#include <stdint.h>
#include "acpp_peptide_types.h"

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

#define ACPP_M3_MAGIC            0x41434D33u /* "ACM3" */
#define ACPP_M3_MAX_DRAWS        256
#define ACPP_M3_MAX_SCRIPT_CALLS 12
#define ACPP_M3_MC_TABLE_LEN     (4 * ACPP_MAX_NAA)
#define ACPP_M3_MAX_TRANSPTS     512   /* 3NJG has 184 transpoints (~4.4 KB) */

/* Residue class flags (peptide.h) not already in acpp_peptide_types.h. */
#define ACPP_COD         0x1F
#define ACPP_PSI         0x20
#define ACPP_LEV         0x40
#define ACPP_CONSTRAINED 0x80000
#define ACPP_FIXED       0x200000

/* Move kinds (the active set for Bias=NULL,external=5,Opt=1 linear docking). */
#define ACPP_M3_CRANKSHAFT  0  /* crankshaft(): internal crankshaft + terminal pivots */
#define ACPP_M3_TRANSMUTATE 1  /* transmutate(): rigid jump to a transpoint */
#define ACPP_M3_TRANSOPT    2  /* transopt(): Solis-Wets local rigid perturbation */
#define ACPP_M3_TRANSLATION 3  /* transmove(): rigid translation proposal */

/* Flat transpoint table (g_map.Xpts/Ypts/Zpts, transPtsCount entries). */
typedef struct AcTransPoints {
	int32_t count;
	int32_t _pad;
	double Xpts[ACPP_M3_MAX_TRANSPTS];
	double Ypts[ACPP_M3_MAX_TRANSPTS];
	double Zpts[ACPP_M3_MAX_TRANSPTS];
} AcTransPoints;

/* Exact peptide bond geometry constants from peptide.c / peptide_init(),
   plus the per-AA sidechain properties gamma construction and chi sampling
   read (beta_gamma_dist, sidechain_dihedral, sidechain_dihedral2). */
typedef struct AcGeomConsts {
	double cacb, caca, caca_;
	double ca[3], h[3], n[3], c[3], o[3];       /* trans local frame */
	double ca_[3], h_[3], n_[3];                /* cis local frame */
	double n1[3], c1[3], n1_[3], cn1[3], cn1_[3];
	double ican, icac, ican_, skew, skew_;
	double FAR;                                 /* meaningless-atom parking scale */
	AcSidechainProps sc[ACPP_SIDECHAIN_PROPS_LEN];
} AcGeomConsts;

/* Full move state: atoms, frames, and the external energy row.  Pointer-free
   and trivially copyable so a replica team can snapshot/commit it by value. */
typedef struct AcM3State {
	int32_t NAA;
	int32_t Nchains;
	AcAA aa[ACPP_MAX_NAA];
	double xaa[ACPP_MAX_NAA][3][3];
	double xaa_prev[ACPP_MAX_NAA][3][3];
	double erg0[ACPP_MAX_NAA];
} AcM3State;

/* Binary reference dump layout: AcM3Header then num_cases AcM3Case.
   script_ade is the deterministic external-energy feedback the CPU dumper
   substitutes for ADenergyNoClash (M2 scope); the device replay uses the
   identical table, so both sides see the same energy sequence. */
typedef struct AcM3Header {
	uint32_t magic;
	int32_t num_cases;
	int32_t max_naa;
	int32_t use_gamma_atoms;
	int32_t fix_chi_angles;
	int32_t fix_CA_atoms;
	int32_t external_type;
	int32_t _pad;
	AcGeomConsts geom;
	AcTransPoints transpts;
	uint64_t geom_checksum;
	uint64_t case_checksum;
} AcM3Header;

typedef struct AcM3Case {
	int32_t suite_tag;   /* 0 real 3NJG, 1 synthetic all-20, 2 rigid moves */
	int32_t case_id;
	int32_t seed;        /* srand seed before the move */
	int32_t move_type;
	int32_t ref_start;   /* adjusted segment start (crankshaft) or 1 */
	int32_t ref_end;     /* adjusted segment end (crankshaft) or NAA-1 */
	int32_t ref_moved;   /* crankshaft 0/1, transmove 0/1, transopt steps, transmutate 1 */
	int32_t num_draws;
	int32_t draws[ACPP_M3_MAX_DRAWS];
	int32_t num_draws16; /* rand16 draws: always 0 for these moves (asserted) */
	int32_t _pad;
	int32_t mc_table[ACPP_M3_MC_TABLE_LEN]; /* crankshaft segment lookup */
	int32_t mc_table_n[4];
	double ampl;         /* input amplitude */
	double external_k0;  /* transmove acceptance multiplier */
	int32_t script_calls;
	int32_t ref_calls; /* scripted ADenergyNoClash calls the CPU move consumed */
	double script_ade[ACPP_M3_MAX_SCRIPT_CALLS][ACPP_MAX_NAA];
	AcM3State input;
	AcM3State output;    /* crankshaft: proposal == committed; trans*: committed */
	int32_t sentinel;    /* post-move rand() sentinel (pass 1 == pass 2) */
	int32_t _pad3[3];
} AcM3Case;

/* Kernel output for one case. */
typedef struct AcM3Result {
	AcM3State state;
	int32_t start;
	int32_t end;
	int32_t moved;
	int32_t draws_used;
	int32_t script_calls_used;
	int32_t _pad[3];
} AcM3Result;

#ifdef __cplusplus
}
static_assert(std::is_trivially_copyable_v<AcTransPoints>, "AcTransPoints must be POD");
static_assert(std::is_trivially_copyable_v<AcGeomConsts>, "AcGeomConsts must be POD");
static_assert(std::is_trivially_copyable_v<AcM3State>, "AcM3State must be POD");
static_assert(std::is_trivially_copyable_v<AcM3Header>, "AcM3Header must be POD");
static_assert(std::is_trivially_copyable_v<AcM3Case>, "AcM3Case must be POD");
static_assert(std::is_trivially_copyable_v<AcM3Result>, "AcM3Result must be POD");
#endif

#endif /* ADCP_ACPP_MC_MOVES_TYPES_H */