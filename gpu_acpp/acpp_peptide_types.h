#ifndef ADCP_ACPP_PEPTIDE_TYPES_H
#define ADCP_ACPP_PEPTIDE_TYPES_H

/* M1 flat POD peptide state and internal-energy parameter types.
 *
 * Pure C/C++ shared header: no pointers inside AcPeptideState or
 * AcInternalParams, no engine includes.  Every constant and lookup table is
 * copied verbatim from the live CPU model_params / g_map by m1_ref.c after
 * ADCP's own initialization, so the device evaluates the authentic force
 * field.  The ~0.76 MB Ramachandran tables live in a separate AcRamaTables
 * device buffer, keeping AcInternalParams small (~18 KB).
 *
 * Index convention matches ADCP: NAA = n_res + 1, aa[0] is a dummy, real
 * residues are aa[1..NAA-1], and erg is a flat row-major NAA x NAA matrix
 * stored here as a fixed 33 x 33 block.
 */

#include <stdint.h>

#ifdef __cplusplus
#include <type_traits>
extern "C" {
#endif

#define ACPP_MAX_NAA            33   /* dummy aa[0] + up to 32 real residues */
#define ACPP_RAMA_BINS          180
#define ACPP_RAMA_TABLE_LEN     32400 /* 180 * 180 */
#define ACPP_VDW_CUTOFF_LEN     702   /* 26 * 26 + 26 blank row */
#define ACPP_SIDECHAIN_PROPS_LEN 31   /* sidechain_properties[0..30] */

#define ACPP_M1_MAGIC           0x41434D31u /* "ACM1" */

/* Atom presence flags (aadict.h) and residue class flags (peptide.h). */
#define ACPP_H__   0x100
#define ACPP_N__   0x200
#define ACPP_C__   0x400
#define ACPP_O__   0x800
#define ACPP_CA_   0x1000
#define ACPP_CB_   0x2000
#define ACPP_G__   0x4000
#define ACPP_G2_   0x8000
#define ACPP_CIS   0x80
#define ACPP_HYDROPHOBIC   0x10000
#define ACPP_AMPHIPATHIC   0x20000
#define ACPP_ELECTROSTATIC 0x40000

/* One residue: eight coordinate triples + chi angles + flags, pointer-free.
   Layout mirrors ADCP's AA (peptide.h) with fixed-width integers. */
typedef struct AcAA {
	double h[3], n[3], ca[3], c[3], o[3], cb[3], g[3], g2[3];
	double chi1, chi2;
	int32_t etc, num, chainid, SCRot;
	char id;
	char _pad[3];
} AcAA;

/* Full peptide state: input coordinates plus the energy matrix and the two
   reduced sums.  The M1 kernel writes erg[i][j] for i,j >= 1 (both triangles,
   matching ADCP), zeroes row/column 0, and fills tot_internal / loc_energy. */
typedef struct AcPeptideState {
	int32_t NAA;       /* n_res + 1, dummy aa[0] included */
	int32_t Nchains;
	AcAA aa[ACPP_MAX_NAA];
	double erg[ACPP_MAX_NAA][ACPP_MAX_NAA];
	double tot_internal; /* totenergy() minus external entries (erg[0,0], erg[1,0]) */
	double loc_energy;   /* locenergy(): sum of diagonal erg[i,i], i = 1..NAA-1 */
} AcPeptideState;

/* Per-amino-acid side-chain properties, flattened from sidechain_properties_
   (params.h), indexed by convert_to_index(id) = id - 'A' + 1 (1..26). */
typedef struct AcSidechainProps {
	char id;
	char _pad[3];
	int32_t number_of_gamma;
	/* geometry */
	double beta_gamma1_distance;
	double alpha_beta_gamma1_angle;
	double beta_gamma2_distance;
	double alpha_beta_gamma2_angle;
	double sidechain_dihedral_gauche_plus_prob;
	double sidechain_dihedral_gauche_minus_prob;
	/* vdW */
	double sidechain_vdw_radius1;
	double sidechain_vdw_radius2;
	double sidechain_vdw_depth1;
	double sidechain_vdw_depth2;
	double sidechain_vdw_depth1_sqrt;
	double sidechain_vdw_depth2_sqrt;
	/* hydrophobic */
	int32_t hydrophobic_atoms;
	double hydrophobic_contact_radius_CB;
	double hydrophobic_contact_radius_G1;
	double hydrophobic_contact_radius_G2;
	/* electrostatic */
	int32_t charged_atom;
	double charged_atom_charge;
	/* H-bonds */
	int32_t hydrogen_bond_donor_atoms;
	int32_t hydrogen_bond_acceptor_atoms;
	double hydrogen_bond_donor_radius;
	double hydrogen_bond_acceptor_radius;
} AcSidechainProps;

/* Flat, pointer-free copy of every model_params constant and precomputed
   lookup table the internal energy reads.  Filled by m1_ref.c from the live
   CPU model_params after set_lj_default_params + model_param_read +
   initialize_sidechain_properties + vdw_cutoff_distances_calculate. */
typedef struct AcInternalParams {
	int32_t use_gamma_atoms;
	int32_t vdw_potential;             /* LJ_VDW_POTENTIAL = 2 */
	int32_t vdw_uniform_depth;
	int32_t hydrophobic_min_separation;
	int32_t electrostatic_min_separation;
	int32_t sidechain_hbond_min_separation;
	/* atomic radii */
	double rca, rcb, rc, rn, ro, rs, rring;
	double rel_vdw_cutoff;
	/* per-type depths and their square roots */
	double vdw_depth_ca, vdw_depth_cb, vdw_depth_c, vdw_depth_n, vdw_depth_o, vdw_depth_s, vdw_depth_ring;
	double vdw_depth_ca_sqrt, vdw_depth_cb_sqrt, vdw_depth_c_sqrt, vdw_depth_n_sqrt, vdw_depth_o_sqrt, vdw_depth_s_sqrt, vdw_depth_ring_sqrt;
	/* pairwise depths */
	double vdw_depth_ca_ca, vdw_depth_ca_cb, vdw_depth_ca_c, vdw_depth_ca_n, vdw_depth_ca_o;
	double vdw_depth_cb_cb, vdw_depth_cb_c, vdw_depth_cb_n, vdw_depth_cb_o;
	double vdw_depth_c_c, vdw_depth_c_n, vdw_depth_c_o;
	double vdw_depth_n_n, vdw_depth_n_o, vdw_depth_o_o;
	/* shift at the relative cutoff and pairwise energy shifts */
	double vdw_shift;
	double vdw_Eshift_ca_ca, vdw_Eshift_ca_cb, vdw_Eshift_ca_c, vdw_Eshift_ca_n, vdw_Eshift_ca_o;
	double vdw_Eshift_cb_cb, vdw_Eshift_cb_c, vdw_Eshift_cb_n, vdw_Eshift_cb_o;
	double vdw_Eshift_c_c, vdw_Eshift_c_n, vdw_Eshift_c_o;
	double vdw_Eshift_n_n, vdw_Eshift_n_o, vdw_Eshift_o_o;
	/* CA-CA squared-distance cutoffs */
	double vdw_backbone_cutoff;
	double vdw_extended_cutoff;
	double vdw_clash_energy_at_hard_cutoff;
	double vdw_gamma_gamma_cutoff[ACPP_VDW_CUTOFF_LEN];
	double vdw_gamma_nongamma_cutoff[ACPP_VDW_CUTOFF_LEN];
	/* stress */
	double stress_k, stress_angle;
	/* backbone hydrogen bond */
	double hboh2, hbohn, hbcoh, hbs;
	double hbond_cutoff; /* squared CA-CA cutoff (energy.c global, 49.0) */
	/* hydrophobic */
	double kauzmann_param, hydrophobic_cutoff_range;
	/* electrostatic */
	double recip_dielectric_param, debye_length_param;
	/* side-chain hydrogen bond */
	double sidechain_hbond_strength_s2b, sidechain_hbond_strength_b2s, sidechain_hbond_strength_s2s;
	double sidechain_hbond_cutoff, sidechain_hbond_decay_width, sidechain_hbond_angle_cutoff;
	/* contact (inactive NO_GAMMA branch, kept for completeness) */
	double touch2, part, split;
	/* S-bond (hbond fact gate; zero here) */
	double Sbond_strength;
	/* per-AA library */
	AcSidechainProps sc[ACPP_SIDECHAIN_PROPS_LEN];
} AcInternalParams;

/* Ramachandran probability tables (energy.c ramaprob_initialise), verbatim
   doubles: 3 x 32400 entries, ~0.76 MB.  Kept in a separate device buffer. */
typedef struct AcRamaTables {
	double ramaprob[ACPP_RAMA_TABLE_LEN];
	double alaprob[ACPP_RAMA_TABLE_LEN];
	double glyprob[ACPP_RAMA_TABLE_LEN];
} AcRamaTables;

/* Binary reference dump layout (gpu_acpp/build/m1_cases.bin):
   AcM1Header, AcInternalParams, AcRamaTables, then num_cases AcM1Case. */
typedef struct AcM1Header {
	uint32_t magic;
	int32_t  num_cases;
	int32_t  max_naa;
	int32_t  rotamer_cap;
	uint64_t rama_checksum;   /* FNV-1a over the three tables */
	uint64_t params_checksum; /* FNV-1a over AcInternalParams */
} AcM1Header;

/* One test conformation.  state.aa holds the CPU chain AFTER external
   scoring (ADenergyNoClash writes G1/G2/SCRot before the internal terms);
   state.erg / tot_internal / loc_energy hold the CPU internal reference
   (row/column 0 zeroed, external energy excluded). */
typedef struct AcM1Case {
	int32_t suite_tag; /* 0 = real 3NJG, 1 = all-20 synthetic, 2 = adversarial clash */
	int32_t case_id;
	int32_t seed;      /* srand seed used before energy_matrix_calculate */
	int32_t n_res;     /* NAA - 1 */
	/* CPU external total erg[0,0] (erg[1,0] and erg[NAA-1,0] are zero in this
	   configuration).  Recorded so the kernel can reproduce totenergy() -
	   extenergy() bit-exactly, including its external round-trip. */
	double ext_energy_ref;
	AcPeptideState state;
} AcM1Case;

/* Kernel output for one case: internal energy matrix + reduced sums. */
typedef struct AcM1Result {
	double erg[ACPP_MAX_NAA][ACPP_MAX_NAA];
	double tot_internal;
	double loc_energy;
} AcM1Result;

#ifdef __cplusplus
}
static_assert(std::is_trivially_copyable_v<AcAA>, "AcAA must be POD");
static_assert(std::is_trivially_copyable_v<AcPeptideState>, "AcPeptideState must be POD");
static_assert(std::is_trivially_copyable_v<AcSidechainProps>, "AcSidechainProps must be POD");
static_assert(std::is_trivially_copyable_v<AcInternalParams>, "AcInternalParams must be POD");
static_assert(std::is_trivially_copyable_v<AcRamaTables>, "AcRamaTables must be POD");
static_assert(std::is_trivially_copyable_v<AcM1Header>, "AcM1Header must be POD");
static_assert(std::is_trivially_copyable_v<AcM1Case>, "AcM1Case must be POD");
static_assert(std::is_trivially_copyable_v<AcM1Result>, "AcM1Result must be POD");
#endif

#endif /* ADCP_ACPP_PEPTIDE_TYPES_H */