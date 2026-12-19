#ifndef ADCP_ACPP_FP32_TYPES_HPP
#define ADCP_ACPP_FP32_TYPES_HPP

/* v3 native-FP32 device state mirrors and Real-templated type traits.
 *
 * C++-only header (never included by a C99 reference dumper).  For
 * Real = double the AcTypes<double> traits alias the existing verified C POD
 * structs verbatim, so the FP64 path keeps its exact layout and bit-exact
 * parity.  For Real = float the *F32 mirrors below replace every coordinate,
 * energy, frame, parameter, rama-table, geometry-constant and transpoint
 * double with a float, halving the device state footprint and removing the
 * ld/st.global.f64 + cvt.rn.f32.f64 traffic that dominated the v2 FP32 PTX.
 *
 * The mirrors keep identical field names and declaration order so the
 * templated device kernels compile against either precision with no source
 * duplication.  Host converters (acpp_pack_* / acpp_unpack_*) run once at
 * upload / download in adcp_acpp_mc.cpp; the device never converts.
 *
 * The "no chi angle" sentinel DBL_MAX is not representable in float, so the
 * F32 mirrors use FLT_MAX and the converters map DBL_MAX <-> FLT_MAX.  The
 * templated moves compare against std::numeric_limits<Real>::max(), which is
 * DBL_MAX for double (bit-exact) and FLT_MAX for float.
 */

#include <cstdint>
#include <cfloat>
#include <limits>
#include <type_traits>

#include "acpp_types.h"
#include "acpp_peptide_types.h"
#include "acpp_mc_moves_types.h"
#include "acpp_mc_engine_types.h"
#include "acpp_rng.hpp"

namespace adcp_acpp {

/* AcM2Case / AcM2Result live in this namespace (the external header is
   included inside namespace adcp_acpp by acpp_energy_external.hpp).  Pull it
   in here too so the traits can name the FP64 M2 types; the include guard
   makes this a no-op when the external header was already processed. */
#include "acpp_energy_external_types.h"

/* ------------------------------------------------------- F32 mirrors --- */

struct AcSidechainPropsF32 {
	char id;
	char _pad[3];
	int32_t number_of_gamma;
	float beta_gamma1_distance;
	float alpha_beta_gamma1_angle;
	float beta_gamma2_distance;
	float alpha_beta_gamma2_angle;
	float sidechain_dihedral_gauche_plus_prob;
	float sidechain_dihedral_gauche_minus_prob;
	float sidechain_vdw_radius1;
	float sidechain_vdw_radius2;
	float sidechain_vdw_depth1;
	float sidechain_vdw_depth2;
	float sidechain_vdw_depth1_sqrt;
	float sidechain_vdw_depth2_sqrt;
	int32_t hydrophobic_atoms;
	float hydrophobic_contact_radius_CB;
	float hydrophobic_contact_radius_G1;
	float hydrophobic_contact_radius_G2;
	int32_t charged_atom;
	float charged_atom_charge;
	int32_t hydrogen_bond_donor_atoms;
	int32_t hydrogen_bond_acceptor_atoms;
	float hydrogen_bond_donor_radius;
	float hydrogen_bond_acceptor_radius;
};

struct AcAAF32 {
	float h[3], n[3], ca[3], c[3], o[3], cb[3], g[3], g2[3];
	float chi1, chi2;
	int32_t etc, num, chainid, SCRot;
	char id;
	char _pad[3];
};

struct AcPeptideStateF32 {
	int32_t NAA;
	int32_t Nchains;
	AcAAF32 aa[ACPP_MAX_NAA];
	float erg[ACPP_MAX_NAA][ACPP_MAX_NAA];
	float tot_internal;
	float loc_energy;
};

struct AcReplicaFramesF32 {
	float xaa[ACPP_MAX_NAA][3][3];
	float xaa_prev[ACPP_MAX_NAA][3][3];
};

struct AcInternalParamsF32 {
	int32_t use_gamma_atoms;
	int32_t vdw_potential;
	int32_t vdw_uniform_depth;
	int32_t hydrophobic_min_separation;
	int32_t electrostatic_min_separation;
	int32_t sidechain_hbond_min_separation;
	float rca, rcb, rc, rn, ro, rs, rring;
	float rel_vdw_cutoff;
	float vdw_depth_ca, vdw_depth_cb, vdw_depth_c, vdw_depth_n, vdw_depth_o, vdw_depth_s, vdw_depth_ring;
	float vdw_depth_ca_sqrt, vdw_depth_cb_sqrt, vdw_depth_c_sqrt, vdw_depth_n_sqrt, vdw_depth_o_sqrt, vdw_depth_s_sqrt, vdw_depth_ring_sqrt;
	float vdw_depth_ca_ca, vdw_depth_ca_cb, vdw_depth_ca_c, vdw_depth_ca_n, vdw_depth_ca_o;
	float vdw_depth_cb_cb, vdw_depth_cb_c, vdw_depth_cb_n, vdw_depth_cb_o;
	float vdw_depth_c_c, vdw_depth_c_n, vdw_depth_c_o;
	float vdw_depth_n_n, vdw_depth_n_o, vdw_depth_o_o;
	float vdw_shift;
	float vdw_Eshift_ca_ca, vdw_Eshift_ca_cb, vdw_Eshift_ca_c, vdw_Eshift_ca_n, vdw_Eshift_ca_o;
	float vdw_Eshift_cb_cb, vdw_Eshift_cb_c, vdw_Eshift_cb_n, vdw_Eshift_cb_o;
	float vdw_Eshift_c_c, vdw_Eshift_c_n, vdw_Eshift_c_o;
	float vdw_Eshift_n_n, vdw_Eshift_n_o, vdw_Eshift_o_o;
	float vdw_backbone_cutoff;
	float vdw_extended_cutoff;
	float vdw_clash_energy_at_hard_cutoff;
	float vdw_gamma_gamma_cutoff[ACPP_VDW_CUTOFF_LEN];
	float vdw_gamma_nongamma_cutoff[ACPP_VDW_CUTOFF_LEN];
	float stress_k, stress_angle;
	float hboh2, hbohn, hbcoh, hbs;
	float hbond_cutoff;
	float kauzmann_param, hydrophobic_cutoff_range;
	float recip_dielectric_param, debye_length_param;
	float sidechain_hbond_strength_s2b, sidechain_hbond_strength_b2s, sidechain_hbond_strength_s2s;
	float sidechain_hbond_cutoff, sidechain_hbond_decay_width, sidechain_hbond_angle_cutoff;
	float touch2, part, split;
	float Sbond_strength;
	AcSidechainPropsF32 sc[ACPP_SIDECHAIN_PROPS_LEN];
};

struct AcRamaTablesF32 {
	float ramaprob[ACPP_RAMA_TABLE_LEN];
	float alaprob[ACPP_RAMA_TABLE_LEN];
	float glyprob[ACPP_RAMA_TABLE_LEN];
};

struct AcGeomConstsF32 {
	float cacb, caca, caca_;
	float ca[3], h[3], n[3], c[3], o[3];
	float ca_[3], h_[3], n_[3];
	float n1[3], c1[3], n1_[3], cn1[3], cn1_[3];
	float ican, icac, ican_, skew, skew_;
	float FAR;
	AcSidechainPropsF32 sc[ACPP_SIDECHAIN_PROPS_LEN];
};

struct AcTransPtsF32 {
	int32_t count;
	int32_t _pad;
	float Xpts[ACPP_M3_MAX_TRANSPTS];
	float Ypts[ACPP_M3_MAX_TRANSPTS];
	float Zpts[ACPP_M3_MAX_TRANSPTS];
};

struct AcM3StateF32 {
	int32_t NAA;
	int32_t Nchains;
	AcAAF32 aa[ACPP_MAX_NAA];
	float xaa[ACPP_MAX_NAA][3][3];
	float xaa_prev[ACPP_MAX_NAA][3][3];
	float erg0[ACPP_MAX_NAA];
};

struct AcM2CaseF32 {
	int32_t suite_tag, case_id, seed;
	int32_t start, end, mod, direction, num_draws;
	int32_t draws[ACPP_M2_MAX_DRAWS];
	AcPeptideStateF32 input, output;
	float ade[ACPP_MAX_NAA], ext_sum;
	int32_t selected_direction, _pad[3];
};

struct AcM2ResultF32 {
	AcPeptideStateF32 state;
	float ade[ACPP_MAX_NAA], ext_sum;
	int32_t selected_direction, _pad[3];
};

struct AcPoolSlotF32 {
	AcPeptideStateF32 state;
	AcReplicaFramesF32 frames;
	float rank_s;
	float tot_e;
	float ext_e;
	int32_t valid;
	int32_t _pad;
};

struct AcReplicaStateF32 {
	AcPeptideStateF32 cur;
	AcPeptideStateF32 trial;
	AcPhiloxRng rng;
	float cur_tot_internal;
	float cur_ext_e;
	float cur_ade[ACPP_MAX_NAA];
	uint64_t accept_crank;
	uint64_t reject_crank;
	uint64_t accept_trans;
	uint64_t reject_trans;
	AcPoolSlotF32 pool[ACPP_POOL_SLOTS];
	float best_rank_s;
	float cur_ext_k;
	float base_ext_k;
	float target_best;
	float last_target_e;
	int32_t stuckcount;
	int32_t swap_ind;
	int32_t reset_index;
	int32_t best_index;
	int32_t last_index;
	int32_t last_good_index;
	int32_t mutate_index;
	int32_t moved;
	int32_t stopped;
};

static_assert(std::is_trivially_copyable_v<AcSidechainPropsF32>, "AcSidechainPropsF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcAAF32>, "AcAAF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcPeptideStateF32>, "AcPeptideStateF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcReplicaFramesF32>, "AcReplicaFramesF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcInternalParamsF32>, "AcInternalParamsF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcRamaTablesF32>, "AcRamaTablesF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcGeomConstsF32>, "AcGeomConstsF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcTransPtsF32>, "AcTransPtsF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcM3StateF32>, "AcM3StateF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcM2CaseF32>, "AcM2CaseF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcM2ResultF32>, "AcM2ResultF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcPoolSlotF32>, "AcPoolSlotF32 must be POD");
static_assert(std::is_trivially_copyable_v<AcReplicaStateF32>, "AcReplicaStateF32 must be POD");

/* ---------------------------------------------------- Real type traits --- */

template <typename Real> struct AcTypes;

template <> struct AcTypes<double> {
	using SidechainProps = ::AcSidechainProps;
	using AA             = ::AcAA;
	using State          = ::AcPeptideState;
	using Frames         = ::AcReplicaFrames;
	using Params         = ::AcInternalParams;
	using Rama           = ::AcRamaTables;
	using Geom           = ::AcGeomConsts;
	using TransPts       = ::AcTransPts;
	using M3State        = ::AcM3State;
	using M2Case         = ::adcp_acpp::AcM2Case;
	using M2Result       = ::adcp_acpp::AcM2Result;
	using PoolSlot       = ::AcPoolSlot;
	using ReplicaState   = ::AcReplicaState;
};

template <> struct AcTypes<float> {
	using SidechainProps = AcSidechainPropsF32;
	using AA             = AcAAF32;
	using State          = AcPeptideStateF32;
	using Frames         = AcReplicaFramesF32;
	using Params         = AcInternalParamsF32;
	using Rama           = AcRamaTablesF32;
	using Geom           = AcGeomConstsF32;
	using TransPts       = AcTransPtsF32;
	using M3State        = AcM3StateF32;
	using M2Case         = AcM2CaseF32;
	using M2Result       = AcM2ResultF32;
	using PoolSlot       = AcPoolSlotF32;
	using ReplicaState   = AcReplicaStateF32;
};

/* ---------------------------------------------------- host converters --- */

/* The chi "unset" sentinel: DBL_MAX in the C structs, FLT_MAX in the mirrors. */
constexpr double kAcChiNoneF64 = DBL_MAX;
constexpr float  kAcChiNoneF32 = FLT_MAX;

inline float acpp_chi_to_f32(double x)
{
	return (x == kAcChiNoneF64) ? kAcChiNoneF32 : static_cast<float>(x);
}
inline double acpp_chi_to_f64(float x)
{
	return (x == kAcChiNoneF32) ? kAcChiNoneF64 : static_cast<double>(x);
}

inline AcSidechainPropsF32 acpp_pack_sc_f32(const AcSidechainProps &s)
{
	AcSidechainPropsF32 d{};
	d.id = s.id;
	d.number_of_gamma = s.number_of_gamma;
	d.beta_gamma1_distance = static_cast<float>(s.beta_gamma1_distance);
	d.alpha_beta_gamma1_angle = static_cast<float>(s.alpha_beta_gamma1_angle);
	d.beta_gamma2_distance = static_cast<float>(s.beta_gamma2_distance);
	d.alpha_beta_gamma2_angle = static_cast<float>(s.alpha_beta_gamma2_angle);
	d.sidechain_dihedral_gauche_plus_prob = static_cast<float>(s.sidechain_dihedral_gauche_plus_prob);
	d.sidechain_dihedral_gauche_minus_prob = static_cast<float>(s.sidechain_dihedral_gauche_minus_prob);
	d.sidechain_vdw_radius1 = static_cast<float>(s.sidechain_vdw_radius1);
	d.sidechain_vdw_radius2 = static_cast<float>(s.sidechain_vdw_radius2);
	d.sidechain_vdw_depth1 = static_cast<float>(s.sidechain_vdw_depth1);
	d.sidechain_vdw_depth2 = static_cast<float>(s.sidechain_vdw_depth2);
	d.sidechain_vdw_depth1_sqrt = static_cast<float>(s.sidechain_vdw_depth1_sqrt);
	d.sidechain_vdw_depth2_sqrt = static_cast<float>(s.sidechain_vdw_depth2_sqrt);
	d.hydrophobic_atoms = s.hydrophobic_atoms;
	d.hydrophobic_contact_radius_CB = static_cast<float>(s.hydrophobic_contact_radius_CB);
	d.hydrophobic_contact_radius_G1 = static_cast<float>(s.hydrophobic_contact_radius_G1);
	d.hydrophobic_contact_radius_G2 = static_cast<float>(s.hydrophobic_contact_radius_G2);
	d.charged_atom = s.charged_atom;
	d.charged_atom_charge = static_cast<float>(s.charged_atom_charge);
	d.hydrogen_bond_donor_atoms = s.hydrogen_bond_donor_atoms;
	d.hydrogen_bond_acceptor_atoms = s.hydrogen_bond_acceptor_atoms;
	d.hydrogen_bond_donor_radius = static_cast<float>(s.hydrogen_bond_donor_radius);
	d.hydrogen_bond_acceptor_radius = static_cast<float>(s.hydrogen_bond_acceptor_radius);
	return d;
}

inline AcSidechainProps acpp_unpack_sc_f32(const AcSidechainPropsF32 &s)
{
	AcSidechainProps d{};
	d.id = s.id;
	d.number_of_gamma = s.number_of_gamma;
	d.beta_gamma1_distance = s.beta_gamma1_distance;
	d.alpha_beta_gamma1_angle = s.alpha_beta_gamma1_angle;
	d.beta_gamma2_distance = s.beta_gamma2_distance;
	d.alpha_beta_gamma2_angle = s.alpha_beta_gamma2_angle;
	d.sidechain_dihedral_gauche_plus_prob = s.sidechain_dihedral_gauche_plus_prob;
	d.sidechain_dihedral_gauche_minus_prob = s.sidechain_dihedral_gauche_minus_prob;
	d.sidechain_vdw_radius1 = s.sidechain_vdw_radius1;
	d.sidechain_vdw_radius2 = s.sidechain_vdw_radius2;
	d.sidechain_vdw_depth1 = s.sidechain_vdw_depth1;
	d.sidechain_vdw_depth2 = s.sidechain_vdw_depth2;
	d.sidechain_vdw_depth1_sqrt = s.sidechain_vdw_depth1_sqrt;
	d.sidechain_vdw_depth2_sqrt = s.sidechain_vdw_depth2_sqrt;
	d.hydrophobic_atoms = s.hydrophobic_atoms;
	d.hydrophobic_contact_radius_CB = s.hydrophobic_contact_radius_CB;
	d.hydrophobic_contact_radius_G1 = s.hydrophobic_contact_radius_G1;
	d.hydrophobic_contact_radius_G2 = s.hydrophobic_contact_radius_G2;
	d.charged_atom = s.charged_atom;
	d.charged_atom_charge = s.charged_atom_charge;
	d.hydrogen_bond_donor_atoms = s.hydrogen_bond_donor_atoms;
	d.hydrogen_bond_acceptor_atoms = s.hydrogen_bond_acceptor_atoms;
	d.hydrogen_bond_donor_radius = s.hydrogen_bond_donor_radius;
	d.hydrogen_bond_acceptor_radius = s.hydrogen_bond_acceptor_radius;
	return d;
}

inline AcAAF32 acpp_pack_aa_f32(const AcAA &s)
{
	AcAAF32 d{};
	for (int k = 0; k < 3; ++k) {
		d.h[k] = static_cast<float>(s.h[k]);
		d.n[k] = static_cast<float>(s.n[k]);
		d.ca[k] = static_cast<float>(s.ca[k]);
		d.c[k] = static_cast<float>(s.c[k]);
		d.o[k] = static_cast<float>(s.o[k]);
		d.cb[k] = static_cast<float>(s.cb[k]);
		d.g[k] = static_cast<float>(s.g[k]);
		d.g2[k] = static_cast<float>(s.g2[k]);
	}
	d.chi1 = acpp_chi_to_f32(s.chi1);
	d.chi2 = acpp_chi_to_f32(s.chi2);
	d.etc = s.etc; d.num = s.num; d.chainid = s.chainid; d.SCRot = s.SCRot;
	d.id = s.id;
	return d;
}

inline AcAA acpp_unpack_aa_f32(const AcAAF32 &s)
{
	AcAA d{};
	for (int k = 0; k < 3; ++k) {
		d.h[k] = s.h[k]; d.n[k] = s.n[k]; d.ca[k] = s.ca[k]; d.c[k] = s.c[k];
		d.o[k] = s.o[k]; d.cb[k] = s.cb[k]; d.g[k] = s.g[k]; d.g2[k] = s.g2[k];
	}
	d.chi1 = acpp_chi_to_f64(s.chi1);
	d.chi2 = acpp_chi_to_f64(s.chi2);
	d.etc = s.etc; d.num = s.num; d.chainid = s.chainid; d.SCRot = s.SCRot;
	d.id = s.id;
	return d;
}

inline AcPeptideStateF32 acpp_pack_state_f32(const AcPeptideState &s)
{
	AcPeptideStateF32 d{};
	d.NAA = s.NAA; d.Nchains = s.Nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) d.aa[i] = acpp_pack_aa_f32(s.aa[i]);
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int j = 0; j < ACPP_MAX_NAA; ++j)
			d.erg[i][j] = static_cast<float>(s.erg[i][j]);
	d.tot_internal = static_cast<float>(s.tot_internal);
	d.loc_energy = static_cast<float>(s.loc_energy);
	return d;
}

inline AcPeptideState acpp_unpack_state_f32(const AcPeptideStateF32 &s)
{
	AcPeptideState d{};
	d.NAA = s.NAA; d.Nchains = s.Nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) d.aa[i] = acpp_unpack_aa_f32(s.aa[i]);
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int j = 0; j < ACPP_MAX_NAA; ++j)
			d.erg[i][j] = s.erg[i][j];
	d.tot_internal = s.tot_internal;
	d.loc_energy = s.loc_energy;
	return d;
}

inline AcReplicaFramesF32 acpp_pack_frames_f32(const AcReplicaFrames &s)
{
	AcReplicaFramesF32 d{};
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				d.xaa[i][a][b] = static_cast<float>(s.xaa[i][a][b]);
				d.xaa_prev[i][a][b] = static_cast<float>(s.xaa_prev[i][a][b]);
			}
	return d;
}

inline AcReplicaFrames acpp_unpack_frames_f32(const AcReplicaFramesF32 &s)
{
	AcReplicaFrames d{};
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				d.xaa[i][a][b] = s.xaa[i][a][b];
				d.xaa_prev[i][a][b] = s.xaa_prev[i][a][b];
			}
	return d;
}

inline AcInternalParamsF32 acpp_pack_params_f32(const AcInternalParams &s)
{
	AcInternalParamsF32 d{};
	d.use_gamma_atoms = s.use_gamma_atoms;
	d.vdw_potential = s.vdw_potential;
	d.vdw_uniform_depth = s.vdw_uniform_depth;
	d.hydrophobic_min_separation = s.hydrophobic_min_separation;
	d.electrostatic_min_separation = s.electrostatic_min_separation;
	d.sidechain_hbond_min_separation = s.sidechain_hbond_min_separation;
	d.rca = static_cast<float>(s.rca); d.rcb = static_cast<float>(s.rcb);
	d.rc = static_cast<float>(s.rc); d.rn = static_cast<float>(s.rn);
	d.ro = static_cast<float>(s.ro); d.rs = static_cast<float>(s.rs);
	d.rring = static_cast<float>(s.rring);
	d.rel_vdw_cutoff = static_cast<float>(s.rel_vdw_cutoff);
	d.vdw_depth_ca = static_cast<float>(s.vdw_depth_ca);
	d.vdw_depth_cb = static_cast<float>(s.vdw_depth_cb);
	d.vdw_depth_c = static_cast<float>(s.vdw_depth_c);
	d.vdw_depth_n = static_cast<float>(s.vdw_depth_n);
	d.vdw_depth_o = static_cast<float>(s.vdw_depth_o);
	d.vdw_depth_s = static_cast<float>(s.vdw_depth_s);
	d.vdw_depth_ring = static_cast<float>(s.vdw_depth_ring);
	d.vdw_depth_ca_sqrt = static_cast<float>(s.vdw_depth_ca_sqrt);
	d.vdw_depth_cb_sqrt = static_cast<float>(s.vdw_depth_cb_sqrt);
	d.vdw_depth_c_sqrt = static_cast<float>(s.vdw_depth_c_sqrt);
	d.vdw_depth_n_sqrt = static_cast<float>(s.vdw_depth_n_sqrt);
	d.vdw_depth_o_sqrt = static_cast<float>(s.vdw_depth_o_sqrt);
	d.vdw_depth_s_sqrt = static_cast<float>(s.vdw_depth_s_sqrt);
	d.vdw_depth_ring_sqrt = static_cast<float>(s.vdw_depth_ring_sqrt);
	d.vdw_depth_ca_ca = static_cast<float>(s.vdw_depth_ca_ca);
	d.vdw_depth_ca_cb = static_cast<float>(s.vdw_depth_ca_cb);
	d.vdw_depth_ca_c = static_cast<float>(s.vdw_depth_ca_c);
	d.vdw_depth_ca_n = static_cast<float>(s.vdw_depth_ca_n);
	d.vdw_depth_ca_o = static_cast<float>(s.vdw_depth_ca_o);
	d.vdw_depth_cb_cb = static_cast<float>(s.vdw_depth_cb_cb);
	d.vdw_depth_cb_c = static_cast<float>(s.vdw_depth_cb_c);
	d.vdw_depth_cb_n = static_cast<float>(s.vdw_depth_cb_n);
	d.vdw_depth_cb_o = static_cast<float>(s.vdw_depth_cb_o);
	d.vdw_depth_c_c = static_cast<float>(s.vdw_depth_c_c);
	d.vdw_depth_c_n = static_cast<float>(s.vdw_depth_c_n);
	d.vdw_depth_c_o = static_cast<float>(s.vdw_depth_c_o);
	d.vdw_depth_n_n = static_cast<float>(s.vdw_depth_n_n);
	d.vdw_depth_n_o = static_cast<float>(s.vdw_depth_n_o);
	d.vdw_depth_o_o = static_cast<float>(s.vdw_depth_o_o);
	d.vdw_shift = static_cast<float>(s.vdw_shift);
	d.vdw_Eshift_ca_ca = static_cast<float>(s.vdw_Eshift_ca_ca);
	d.vdw_Eshift_ca_cb = static_cast<float>(s.vdw_Eshift_ca_cb);
	d.vdw_Eshift_ca_c = static_cast<float>(s.vdw_Eshift_ca_c);
	d.vdw_Eshift_ca_n = static_cast<float>(s.vdw_Eshift_ca_n);
	d.vdw_Eshift_ca_o = static_cast<float>(s.vdw_Eshift_ca_o);
	d.vdw_Eshift_cb_cb = static_cast<float>(s.vdw_Eshift_cb_cb);
	d.vdw_Eshift_cb_c = static_cast<float>(s.vdw_Eshift_cb_c);
	d.vdw_Eshift_cb_n = static_cast<float>(s.vdw_Eshift_cb_n);
	d.vdw_Eshift_cb_o = static_cast<float>(s.vdw_Eshift_cb_o);
	d.vdw_Eshift_c_c = static_cast<float>(s.vdw_Eshift_c_c);
	d.vdw_Eshift_c_n = static_cast<float>(s.vdw_Eshift_c_n);
	d.vdw_Eshift_c_o = static_cast<float>(s.vdw_Eshift_c_o);
	d.vdw_Eshift_n_n = static_cast<float>(s.vdw_Eshift_n_n);
	d.vdw_Eshift_n_o = static_cast<float>(s.vdw_Eshift_n_o);
	d.vdw_Eshift_o_o = static_cast<float>(s.vdw_Eshift_o_o);
	d.vdw_backbone_cutoff = static_cast<float>(s.vdw_backbone_cutoff);
	d.vdw_extended_cutoff = static_cast<float>(s.vdw_extended_cutoff);
	d.vdw_clash_energy_at_hard_cutoff = static_cast<float>(s.vdw_clash_energy_at_hard_cutoff);
	for (int i = 0; i < ACPP_VDW_CUTOFF_LEN; ++i) {
		d.vdw_gamma_gamma_cutoff[i] = static_cast<float>(s.vdw_gamma_gamma_cutoff[i]);
		d.vdw_gamma_nongamma_cutoff[i] = static_cast<float>(s.vdw_gamma_nongamma_cutoff[i]);
	}
	d.stress_k = static_cast<float>(s.stress_k);
	d.stress_angle = static_cast<float>(s.stress_angle);
	d.hboh2 = static_cast<float>(s.hboh2); d.hbohn = static_cast<float>(s.hbohn);
	d.hbcoh = static_cast<float>(s.hbcoh); d.hbs = static_cast<float>(s.hbs);
	d.hbond_cutoff = static_cast<float>(s.hbond_cutoff);
	d.kauzmann_param = static_cast<float>(s.kauzmann_param);
	d.hydrophobic_cutoff_range = static_cast<float>(s.hydrophobic_cutoff_range);
	d.recip_dielectric_param = static_cast<float>(s.recip_dielectric_param);
	d.debye_length_param = static_cast<float>(s.debye_length_param);
	d.sidechain_hbond_strength_s2b = static_cast<float>(s.sidechain_hbond_strength_s2b);
	d.sidechain_hbond_strength_b2s = static_cast<float>(s.sidechain_hbond_strength_b2s);
	d.sidechain_hbond_strength_s2s = static_cast<float>(s.sidechain_hbond_strength_s2s);
	d.sidechain_hbond_cutoff = static_cast<float>(s.sidechain_hbond_cutoff);
	d.sidechain_hbond_decay_width = static_cast<float>(s.sidechain_hbond_decay_width);
	d.sidechain_hbond_angle_cutoff = static_cast<float>(s.sidechain_hbond_angle_cutoff);
	d.touch2 = static_cast<float>(s.touch2); d.part = static_cast<float>(s.part);
	d.split = static_cast<float>(s.split);
	d.Sbond_strength = static_cast<float>(s.Sbond_strength);
	for (int i = 0; i < ACPP_SIDECHAIN_PROPS_LEN; ++i) d.sc[i] = acpp_pack_sc_f32(s.sc[i]);
	return d;
}

inline AcRamaTablesF32 acpp_pack_rama_f32(const AcRamaTables &s)
{
	AcRamaTablesF32 d{};
	for (int i = 0; i < ACPP_RAMA_TABLE_LEN; ++i) {
		d.ramaprob[i] = static_cast<float>(s.ramaprob[i]);
		d.alaprob[i] = static_cast<float>(s.alaprob[i]);
		d.glyprob[i] = static_cast<float>(s.glyprob[i]);
	}
	return d;
}

inline AcGeomConstsF32 acpp_pack_geom_f32(const AcGeomConsts &s)
{
	AcGeomConstsF32 d{};
	d.cacb = static_cast<float>(s.cacb); d.caca = static_cast<float>(s.caca);
	d.caca_ = static_cast<float>(s.caca_);
	for (int k = 0; k < 3; ++k) {
		d.ca[k] = static_cast<float>(s.ca[k]); d.h[k] = static_cast<float>(s.h[k]);
		d.n[k] = static_cast<float>(s.n[k]); d.c[k] = static_cast<float>(s.c[k]);
		d.o[k] = static_cast<float>(s.o[k]);
		d.ca_[k] = static_cast<float>(s.ca_[k]); d.h_[k] = static_cast<float>(s.h_[k]);
		d.n_[k] = static_cast<float>(s.n_[k]);
		d.n1[k] = static_cast<float>(s.n1[k]); d.c1[k] = static_cast<float>(s.c1[k]);
		d.n1_[k] = static_cast<float>(s.n1_[k]); d.cn1[k] = static_cast<float>(s.cn1[k]);
		d.cn1_[k] = static_cast<float>(s.cn1_[k]);
	}
	d.ican = static_cast<float>(s.ican); d.icac = static_cast<float>(s.icac);
	d.ican_ = static_cast<float>(s.ican_); d.skew = static_cast<float>(s.skew);
	d.skew_ = static_cast<float>(s.skew_);
	d.FAR = static_cast<float>(s.FAR);
	for (int i = 0; i < ACPP_SIDECHAIN_PROPS_LEN; ++i) d.sc[i] = acpp_pack_sc_f32(s.sc[i]);
	return d;
}

inline AcTransPtsF32 acpp_pack_transpts_f32(const AcTransPoints &s)
{
	AcTransPtsF32 d{};
	d.count = s.count;
	for (int i = 0; i < ACPP_M3_MAX_TRANSPTS; ++i) {
		d.Xpts[i] = static_cast<float>(s.Xpts[i]);
		d.Ypts[i] = static_cast<float>(s.Ypts[i]);
		d.Zpts[i] = static_cast<float>(s.Zpts[i]);
	}
	return d;
}

inline AcM3StateF32 acpp_pack_m3_f32(const AcM3State &s)
{
	AcM3StateF32 d{};
	d.NAA = s.NAA; d.Nchains = s.Nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) d.aa[i] = acpp_pack_aa_f32(s.aa[i]);
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				d.xaa[i][a][b] = static_cast<float>(s.xaa[i][a][b]);
				d.xaa_prev[i][a][b] = static_cast<float>(s.xaa_prev[i][a][b]);
			}
	for (int j = 0; j < ACPP_MAX_NAA; ++j) d.erg0[j] = static_cast<float>(s.erg0[j]);
	return d;
}

inline AcPoolSlotF32 acpp_pack_pool_f32(const AcPoolSlot &s)
{
	AcPoolSlotF32 d{};
	d.state = acpp_pack_state_f32(s.state);
	d.frames = acpp_pack_frames_f32(s.frames);
	d.rank_s = static_cast<float>(s.rank_s);
	d.tot_e = static_cast<float>(s.tot_e);
	d.ext_e = static_cast<float>(s.ext_e);
	d.valid = s.valid;
	return d;
}

inline AcPoolSlot acpp_unpack_pool_f32(const AcPoolSlotF32 &s)
{
	AcPoolSlot d{};
	d.state = acpp_unpack_state_f32(s.state);
	d.frames = acpp_unpack_frames_f32(s.frames);
	d.rank_s = s.rank_s;
	d.tot_e = s.tot_e;
	d.ext_e = s.ext_e;
	d.valid = s.valid;
	return d;
}

inline AcReplicaStateF32 acpp_pack_replica_f32(const AcReplicaState &s)
{
	/* AcPhiloxRng has no default ctor: aggregate-init it from the source. */
	AcReplicaStateF32 d{{}, {}, s.rng};
	d.cur = acpp_pack_state_f32(s.cur);
	d.trial = acpp_pack_state_f32(s.trial);
	d.rng = s.rng;
	d.cur_tot_internal = static_cast<float>(s.cur_tot_internal);
	d.cur_ext_e = static_cast<float>(s.cur_ext_e);
	for (int j = 0; j < ACPP_MAX_NAA; ++j) d.cur_ade[j] = static_cast<float>(s.cur_ade[j]);
	d.accept_crank = s.accept_crank; d.reject_crank = s.reject_crank;
	d.accept_trans = s.accept_trans; d.reject_trans = s.reject_trans;
	for (int k = 0; k < ACPP_POOL_SLOTS; ++k) d.pool[k] = acpp_pack_pool_f32(s.pool[k]);
	d.best_rank_s = static_cast<float>(s.best_rank_s);
	d.cur_ext_k = static_cast<float>(s.cur_ext_k);
	d.base_ext_k = static_cast<float>(s.base_ext_k);
	d.target_best = static_cast<float>(s.target_best);
	d.last_target_e = static_cast<float>(s.last_target_e);
	d.stuckcount = s.stuckcount; d.swap_ind = s.swap_ind;
	d.reset_index = s.reset_index; d.best_index = s.best_index;
	d.last_index = s.last_index; d.last_good_index = s.last_good_index;
	d.mutate_index = s.mutate_index; d.moved = s.moved; d.stopped = s.stopped;
	return d;
}

inline AcReplicaState acpp_unpack_replica_f32(const AcReplicaStateF32 &s)
{
	/* AcPhiloxRng has no default ctor: aggregate-init it from the source. */
	AcReplicaState d{{}, {}, s.rng};
	d.cur = acpp_unpack_state_f32(s.cur);
	d.trial = acpp_unpack_state_f32(s.trial);
	d.rng = s.rng;
	d.cur_tot_internal = s.cur_tot_internal;
	d.cur_ext_e = s.cur_ext_e;
	for (int j = 0; j < ACPP_MAX_NAA; ++j) d.cur_ade[j] = s.cur_ade[j];
	d.accept_crank = s.accept_crank; d.reject_crank = s.reject_crank;
	d.accept_trans = s.accept_trans; d.reject_trans = s.reject_trans;
	for (int k = 0; k < ACPP_POOL_SLOTS; ++k) d.pool[k] = acpp_unpack_pool_f32(s.pool[k]);
	d.best_rank_s = s.best_rank_s;
	d.cur_ext_k = s.cur_ext_k;
	d.base_ext_k = s.base_ext_k;
	d.target_best = s.target_best;
	d.last_target_e = s.last_target_e;
	d.stuckcount = s.stuckcount; d.swap_ind = s.swap_ind;
	d.reset_index = s.reset_index; d.best_index = s.best_index;
	d.last_index = s.last_index; d.last_good_index = s.last_good_index;
	d.mutate_index = s.mutate_index; d.moved = s.moved; d.stopped = s.stopped;
	return d;
}

/* Precision-dispatching pack/unpack used once at upload/download.  For
   Real = double these are identity copies (zero FP64 layout change). */

template <typename Real>
inline typename AcTypes<Real>::Params acpp_pack_params(const AcInternalParams &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_params_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::Rama acpp_pack_rama(const AcRamaTables &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_rama_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::Geom acpp_pack_geom(const AcGeomConsts &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_geom_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::TransPts acpp_pack_transpts(const AcTransPoints &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_transpts_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::Frames acpp_pack_frames(const AcReplicaFrames &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_frames_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::State acpp_pack_state(const AcPeptideState &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_state_f32(s);
	else return s;
}
template <typename Real>
inline typename AcTypes<Real>::ReplicaState acpp_pack_replica(const AcReplicaState &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_pack_replica_f32(s);
	else return s;
}
template <typename Real>
inline AcReplicaState acpp_unpack_replica(const typename AcTypes<Real>::ReplicaState &s)
{
	if constexpr (std::is_same_v<Real, float>) return acpp_unpack_replica_f32(s);
	else return s;
}

} // namespace adcp_acpp

#endif /* ADCP_ACPP_FP32_TYPES_HPP */