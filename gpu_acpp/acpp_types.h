#ifndef ADCP_ACPP_TYPES_H
#define ADCP_ACPP_TYPES_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ACPP_PHASE0_MAGIC       0x41435030u /* "ACP0" */
#define ACPP_NUM_AA_LIBS        18
#define ACPP_NUM_ATOM_MAPS      7
#define ACPP_MAX_ROTAMERS       81
#define ACPP_MAX_ATOMS          11
#define ACPP_MAX_NUM_RAND       3
#define ACPP_MAX_CLASH_ATOMS    256
#define ACPP_TOTAL_LIB_ATOMS_CAP 128
#define ACPP_TOTAL_LIB_COORDS_CAP 2560

#define ACPP_CLASH_R2           4.84
#define ACPP_CLASH_PENALTY      6.5
#define ACPP_BEST_SCORE_INIT    99999.0
#define ACPP_OOB_SCORE_CAP      90000.0
#define ACPP_OOB_RETURN_VAL     1000.0

/* Canonical amino acid library indices (order matches canonicalAA.h). */
enum AcAALib {
	ACPP_AA_ARG = 0,
	ACPP_AA_ASN = 1,
	ACPP_AA_ASP = 2,
	ACPP_AA_CYS = 3,
	ACPP_AA_GLN = 4,
	ACPP_AA_GLU = 5,
	ACPP_AA_HIS = 6,
	ACPP_AA_ILE = 7,
	ACPP_AA_LEU = 8,
	ACPP_AA_LYS = 9,
	ACPP_AA_MET = 10,
	ACPP_AA_PHE = 11,
	ACPP_AA_PRO = 12,
	ACPP_AA_SER = 13,
	ACPP_AA_THR = 14,
	ACPP_AA_TRP = 15,
	ACPP_AA_TYR = 16,
	ACPP_AA_VAL = 17
};

static inline int acpp_aa_id_to_lib(char id)
{
	switch (id) {
	case 'R': return ACPP_AA_ARG;
	case 'N': return ACPP_AA_ASN;
	case 'D': return ACPP_AA_ASP;
	case 'C': return ACPP_AA_CYS;
	case 'Q': return ACPP_AA_GLN;
	case 'E': return ACPP_AA_GLU;
	case 'H': return ACPP_AA_HIS;
	case 'I': return ACPP_AA_ILE;
	case 'L': return ACPP_AA_LEU;
	case 'K': return ACPP_AA_LYS;
	case 'M': return ACPP_AA_MET;
	case 'F': return ACPP_AA_PHE;
	case 'P': return ACPP_AA_PRO;
	case 'S': return ACPP_AA_SER;
	case 'T': return ACPP_AA_THR;
	case 'W': return ACPP_AA_TRP;
	case 'Y': return ACPP_AA_TYR;
	case 'V': return ACPP_AA_VAL;
	default:  return -1;
	}
}

static inline char acpp_lib_to_aa_id(int lib)
{
	static const char ids[ACPP_NUM_AA_LIBS] = {
		'R', 'N', 'D', 'C', 'Q', 'E',
		'H', 'I', 'L', 'K', 'M', 'F',
		'P', 'S', 'T', 'W', 'Y', 'V'
	};
	return (lib >= 0 && lib < ACPP_NUM_AA_LIBS) ? ids[lib] : '?';
}

/* Pointer-free receptor grid metadata (mirrors map_state geometry). */
typedef struct AcGridMeta {
	int32_t NX, NY, NZ;
	int32_t planeXY;
	int32_t gridTotal;
	int32_t lower_e10;
	double centerX, centerY, centerZ;
	double spacing;
	double invSpacing;
	double gridHalfX, gridHalfY, gridHalfZ;
	double gridMaxX, gridMaxY, gridMaxZ;
	uint64_t map_checksum;
} AcGridMeta;

/* Pointer-free contiguous rotamer library for all 18 canonical amino acids.
   Total footprint: ~27.5 KB (f32 coords) / ~55 KB (f64 coords). */
typedef struct AcRotamerTable {
	int32_t nbRot[ACPP_NUM_AA_LIBS];
	int32_t nbAtoms[ACPP_NUM_AA_LIBS];
	int32_t nbHeavy[ACPP_NUM_AA_LIBS];
	int32_t atomOffset[ACPP_NUM_AA_LIBS];
	int32_t coordOffset[ACPP_NUM_AA_LIBS];
	int32_t totalAtoms;
	int32_t totalCoords;
	int32_t atypes[ACPP_TOTAL_LIB_ATOMS_CAP];
	double  charges_f64[ACPP_TOTAL_LIB_ATOMS_CAP];
	float   charges_f32[ACPP_TOTAL_LIB_ATOMS_CAP];
	double  coords_f64[ACPP_TOTAL_LIB_COORDS_CAP][3];
	float   coords_f32[ACPP_TOTAL_LIB_COORDS_CAP][3];
} AcRotamerTable;

/* Pointer-free task descriptor for one scoreSideChainNoClash evaluation. */
typedef struct AcSideChainTask {
	double  n[3];
	double  ca[3];
	double  cb[3];
	double  pert_rand[6]; /* 3 draws for pertInd=1, 3 draws for pertInd=2 */
	int32_t aa_lib;
	int32_t num_rand;     /* 1 or 3 */
	int32_t n_eval_rots[ACPP_MAX_NUM_RAND];
	int32_t rot_indices[ACPP_MAX_NUM_RAND][ACPP_MAX_ROTAMERS];
	int32_t n_clash_atoms;
	int32_t task_tag;     /* 0=real_3njg, 1=all18_pocket, 2=clash, 3=oob, 4=nocap */
	char    aa_id;
	char    _pad[3];
	double  clash_coords[ACPP_MAX_CLASH_ATOMS][3];
} AcSideChainTask;

/* Pointer-free result matching CPU scoreSideChainNoClash output + AA updates. */
typedef struct AcSideChainResult {
	double  best_score;
	double  g[3];
	double  g2[3];
	int32_t best_rot;
	int32_t has_g2;
} AcSideChainResult;

typedef struct AcPhase0Header {
	uint32_t magic;
	int32_t  num_tasks;
	int32_t  rotamer_cap;
	int32_t  _pad;
} AcPhase0Header;

#ifdef __cplusplus
}
#endif

#endif /* ADCP_ACPP_TYPES_H */
