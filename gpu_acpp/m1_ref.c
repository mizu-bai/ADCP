#define _POSIX_C_SOURCE 200809L
/* M1 CPU reference dumper.
 *
 * Links the real compiled CPU ADCP engine and initializes model_params
 * exactly like main() does for
 *   -p Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0
 * (param_initialise -> set_lj_default_params -> model_param_read ->
 *  ramaprob_initialise -> initialize_sidechain_properties ->
 *  vdw_cutoff_distances_calculate -> peptide_init), so every constant and
 * every ramaprob / vdw cutoff / sidechain_properties entry is authentic.
 *
 * Suites:
 *   0: all 38 real 3NJG (pqiinrp) conformations from check.pdb, loaded with
 *      ADCP's own pdbin + fixpeptide + initialize path; external scoring
 *      (external=5) runs first and its G1/G2/SCRot writes are recorded.
 *   1: synthetic 20-residue all-20-AA peptides (extended, helix, compact
 *      hairpin, CIS proline, multi-chain) plus short terminal-rule probes.
 *   2: adversarial tight-clash conformations built by coordinate surgery;
 *      external scoring is disabled (type 0) so the surgically placed
 *      atoms survive into the internal evaluation.
 *
 * Writes gpu_acpp/build/m1_cases.bin: AcM1Header, AcInternalParams,
 * AcRamaTables, then one AcM1Case per conformation holding the CPU internal
 * energy matrix (row/column 0 zeroed), tot_internal and loc_energy.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "../canonicalAA.h"
#include "../error.h"
#include "../params.h"
#include "../vec3.h"
#include "../rotation.h"
#include "../aadict.h"
#include "../peptide.h"
#include "../vdw.h"
#include "../energy.h"
#include "acpp_peptide_types.h"

/* Satisfy extern symbols normally provided by main.c */
int size = 1;
int rank = 0;

static const char *kPrmString = "Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0";

static uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t n)
{
	const uint8_t *p = (const uint8_t *)ptr;
	for (size_t i = 0; i < n; i++) {
		h ^= (uint64_t)p[i];
		h *= 1099511628211ULL;
	}
	return h;
}

/* ------------------------------------------------------------------ */
/* Parameter / table packing                                           */
/* ------------------------------------------------------------------ */

static void pack_params(AcInternalParams *out, const model_params *m)
{
	memset(out, 0, sizeof(*out));
	out->use_gamma_atoms = m->use_gamma_atoms;
	out->vdw_potential = m->vdw_potential;
	out->vdw_uniform_depth = m->vdw_uniform_depth;
	out->hydrophobic_min_separation = m->hydrophobic_min_separation;
	out->electrostatic_min_separation = m->electrostatic_min_separation;
	out->sidechain_hbond_min_separation = m->sidechain_hbond_min_separation;
	out->rca = m->rca; out->rcb = m->rcb; out->rc = m->rc;
	out->rn = m->rn; out->ro = m->ro; out->rs = m->rs; out->rring = m->rring;
	out->rel_vdw_cutoff = m->rel_vdw_cutoff;
	out->vdw_depth_ca = m->vdw_depth_ca; out->vdw_depth_cb = m->vdw_depth_cb;
	out->vdw_depth_c = m->vdw_depth_c; out->vdw_depth_n = m->vdw_depth_n;
	out->vdw_depth_o = m->vdw_depth_o; out->vdw_depth_s = m->vdw_depth_s;
	out->vdw_depth_ring = m->vdw_depth_ring;
	out->vdw_depth_ca_sqrt = m->vdw_depth_ca_sqrt; out->vdw_depth_cb_sqrt = m->vdw_depth_cb_sqrt;
	out->vdw_depth_c_sqrt = m->vdw_depth_c_sqrt; out->vdw_depth_n_sqrt = m->vdw_depth_n_sqrt;
	out->vdw_depth_o_sqrt = m->vdw_depth_o_sqrt; out->vdw_depth_s_sqrt = m->vdw_depth_s_sqrt;
	out->vdw_depth_ring_sqrt = m->vdw_depth_ring_sqrt;
	out->vdw_depth_ca_ca = m->vdw_depth_ca_ca; out->vdw_depth_ca_cb = m->vdw_depth_ca_cb;
	out->vdw_depth_ca_c = m->vdw_depth_ca_c; out->vdw_depth_ca_n = m->vdw_depth_ca_n;
	out->vdw_depth_ca_o = m->vdw_depth_ca_o; out->vdw_depth_cb_cb = m->vdw_depth_cb_cb;
	out->vdw_depth_cb_c = m->vdw_depth_cb_c; out->vdw_depth_cb_n = m->vdw_depth_cb_n;
	out->vdw_depth_cb_o = m->vdw_depth_cb_o; out->vdw_depth_c_c = m->vdw_depth_c_c;
	out->vdw_depth_c_n = m->vdw_depth_c_n; out->vdw_depth_c_o = m->vdw_depth_c_o;
	out->vdw_depth_n_n = m->vdw_depth_n_n; out->vdw_depth_n_o = m->vdw_depth_n_o;
	out->vdw_depth_o_o = m->vdw_depth_o_o;
	out->vdw_shift = m->vdw_shift;
	out->vdw_Eshift_ca_ca = m->vdw_Eshift_ca_ca; out->vdw_Eshift_ca_cb = m->vdw_Eshift_ca_cb;
	out->vdw_Eshift_ca_c = m->vdw_Eshift_ca_c; out->vdw_Eshift_ca_n = m->vdw_Eshift_ca_n;
	out->vdw_Eshift_ca_o = m->vdw_Eshift_ca_o; out->vdw_Eshift_cb_cb = m->vdw_Eshift_cb_cb;
	out->vdw_Eshift_cb_c = m->vdw_Eshift_cb_c; out->vdw_Eshift_cb_n = m->vdw_Eshift_cb_n;
	out->vdw_Eshift_cb_o = m->vdw_Eshift_cb_o; out->vdw_Eshift_c_c = m->vdw_Eshift_c_c;
	out->vdw_Eshift_c_n = m->vdw_Eshift_c_n; out->vdw_Eshift_c_o = m->vdw_Eshift_c_o;
	out->vdw_Eshift_n_n = m->vdw_Eshift_n_n; out->vdw_Eshift_n_o = m->vdw_Eshift_n_o;
	out->vdw_Eshift_o_o = m->vdw_Eshift_o_o;
	out->vdw_backbone_cutoff = m->vdw_backbone_cutoff;
	out->vdw_extended_cutoff = m->vdw_extended_cutoff;
	out->vdw_clash_energy_at_hard_cutoff = m->vdw_clash_energy_at_hard_cutoff;
	memcpy(out->vdw_gamma_gamma_cutoff, m->vdw_gamma_gamma_cutoff, ACPP_VDW_CUTOFF_LEN * sizeof(double));
	memcpy(out->vdw_gamma_nongamma_cutoff, m->vdw_gamma_nongamma_cutoff, ACPP_VDW_CUTOFF_LEN * sizeof(double));
	out->stress_k = m->stress_k; out->stress_angle = m->stress_angle;
	out->hboh2 = m->hboh2; out->hbohn = m->hbohn; out->hbcoh = m->hbcoh; out->hbs = m->hbs;
	out->hbond_cutoff = hbond_cutoff;
	out->kauzmann_param = m->kauzmann_param;
	out->hydrophobic_cutoff_range = m->hydrophobic_cutoff_range;
	out->recip_dielectric_param = m->recip_dielectric_param;
	out->debye_length_param = m->debye_length_param;
	out->sidechain_hbond_strength_s2b = m->sidechain_hbond_strength_s2b;
	out->sidechain_hbond_strength_b2s = m->sidechain_hbond_strength_b2s;
	out->sidechain_hbond_strength_s2s = m->sidechain_hbond_strength_s2s;
	out->sidechain_hbond_cutoff = m->sidechain_hbond_cutoff;
	out->sidechain_hbond_decay_width = m->sidechain_hbond_decay_width;
	out->sidechain_hbond_angle_cutoff = m->sidechain_hbond_angle_cutoff;
	out->touch2 = m->touch2; out->part = m->part; out->split = m->split;
	out->Sbond_strength = m->Sbond_strength;
	for (int i = 0; i < ACPP_SIDECHAIN_PROPS_LEN; i++) {
		const sidechain_properties_ *s = &m->sidechain_properties[i];
		AcSidechainProps *d = &out->sc[i];
		d->id = s->id;
		d->number_of_gamma = s->number_of_gamma;
		d->beta_gamma1_distance = s->beta_gamma1_distance;
		d->alpha_beta_gamma1_angle = s->alpha_beta_gamma1_angle;
		d->beta_gamma2_distance = s->beta_gamma2_distance;
		d->alpha_beta_gamma2_angle = s->alpha_beta_gamma2_angle;
		d->sidechain_dihedral_gauche_plus_prob = s->sidechain_dihedral_gauche_plus_prob;
		d->sidechain_dihedral_gauche_minus_prob = s->sidechain_dihedral_gauche_minus_prob;
		d->sidechain_vdw_radius1 = s->sidechain_vdw_radius1;
		d->sidechain_vdw_radius2 = s->sidechain_vdw_radius2;
		d->sidechain_vdw_depth1 = s->sidechain_vdw_depth1;
		d->sidechain_vdw_depth2 = s->sidechain_vdw_depth2;
		d->sidechain_vdw_depth1_sqrt = s->sidechain_vdw_depth1_sqrt;
		d->sidechain_vdw_depth2_sqrt = s->sidechain_vdw_depth2_sqrt;
		d->hydrophobic_atoms = s->hydrophobic_atoms;
		d->hydrophobic_contact_radius_CB = s->hydrophobic_contact_radius_CB;
		d->hydrophobic_contact_radius_G1 = s->hydrophobic_contact_radius_G1;
		d->hydrophobic_contact_radius_G2 = s->hydrophobic_contact_radius_G2;
		d->charged_atom = s->charged_atom;
		d->charged_atom_charge = s->charged_atom_charge;
		d->hydrogen_bond_donor_atoms = s->hydrogen_bond_donor_atoms;
		d->hydrogen_bond_acceptor_atoms = s->hydrogen_bond_acceptor_atoms;
		d->hydrogen_bond_donor_radius = s->hydrogen_bond_donor_radius;
		d->hydrogen_bond_acceptor_radius = s->hydrogen_bond_acceptor_radius;
	}
}

/* ------------------------------------------------------------------ */
/* Map slot selection (AD_init rules, without re-reading files)        */
/* ------------------------------------------------------------------ */

static adcp_map_t *g_map_ptr[9];
static double g_map_min[9], g_map_max[9];

static void select_maps_for_chain(const Chain *chain)
{
	int hasCYS = 0, hasAroC = 0, hasNA = 0;
	for (int i = 1; i < chain->NAA; i++) {
		if (chain->aa[i].id == 'C') hasCYS = 1;
		if (chain->aa[i].id == 'F' || chain->aa[i].id == 'Y' || chain->aa[i].id == 'H') hasAroC = 1;
		if (chain->aa[i].id == 'H') hasNA = 1;
	}
	g_map.gridmapvalues[4] = hasCYS ? g_map_ptr[4] : g_map_ptr[0];
	g_map.gridmapvalues[5] = hasAroC ? g_map_ptr[5] : g_map_ptr[0];
	g_map.gridmapvalues[6] = hasNA ? g_map_ptr[6] : g_map_ptr[0];
	g_map.mapMin[4] = hasCYS ? g_map_min[4] : g_map_min[0];
	g_map.mapMax[4] = hasCYS ? g_map_max[4] : g_map_max[0];
	g_map.mapMin[5] = hasAroC ? g_map_min[5] : g_map_min[0];
	g_map.mapMax[5] = hasAroC ? g_map_max[5] : g_map_max[0];
	g_map.mapMin[6] = hasNA ? g_map_min[6] : g_map_min[0];
	g_map.mapMax[6] = hasNA ? g_map_max[6] : g_map_max[0];
}

/* ------------------------------------------------------------------ */
/* Rama index guard: the release build does not clamp, so keep every   */
/* test conformation strictly inside the 180x180 tables.               */
/* ------------------------------------------------------------------ */

static void guard_rama_indices(Chain *chain)
{
	for (int i = 2; i < chain->NAA - 1; i++) {
		for (int tries = 0; tries < 16; tries++) {
			double phi = dihedral_rama(chain->aa[i - 1].c, chain->aa[i].n,
			                           chain->aa[i].ca, chain->aa[i].c, 1.46);
			double psi = dihedral_rama(chain->aa[i].n, chain->aa[i].ca,
			                           chain->aa[i].c, chain->aa[i + 1].n, 1.53);
			int sp = (int)((phi + M_PI) / (2 * M_PI_180));
			int sq = (int)((psi + M_PI) / (2 * M_PI_180));
			int ind = sp * 180 + sq;
			if (ind >= 0 && ind < ACPP_RAMA_TABLE_LEN)
				break;
			/* Nudge away from an exact +-pi dihedral (measure-zero edge). */
			chain->aa[i].n[0] += 1e-6 * (tries + 1);
		}
	}
}

/* ------------------------------------------------------------------ */
/* Recording                                                           */
/* ------------------------------------------------------------------ */

static void record_case(AcM1Case *cs, const Chain *chain, int suite, int id, int seed)
{
	memset(cs, 0, sizeof(*cs));
	cs->suite_tag = suite;
	cs->case_id = id;
	cs->seed = seed;
	cs->n_res = chain->NAA - 1;
	cs->ext_energy_ref = chain->erg[0]; /* erg[0,0]; erg[1,0] = erg[NAA-1,0] = 0 */
	cs->state.NAA = chain->NAA;
	cs->state.Nchains = chain->Nchains;
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++) {
		const AA *s = &chain->aa[i];
		AcAA *d = &cs->state.aa[i];
		memcpy(d->h, s->h, sizeof(d->h)); memcpy(d->n, s->n, sizeof(d->n));
		memcpy(d->ca, s->ca, sizeof(d->ca)); memcpy(d->c, s->c, sizeof(d->c));
		memcpy(d->o, s->o, sizeof(d->o)); memcpy(d->cb, s->cb, sizeof(d->cb));
		memcpy(d->g, s->g, sizeof(d->g)); memcpy(d->g2, s->g2, sizeof(d->g2));
		d->chi1 = s->chi1; d->chi2 = s->chi2;
		d->etc = s->etc; d->num = s->num; d->chainid = s->chainid; d->SCRot = s->SCRot;
		d->id = s->id;
	}
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++)
		for (int j = 0; j < chain->NAA && j < ACPP_MAX_NAA; j++)
			cs->state.erg[i][j] = (i >= 1 && j >= 1) ? chain->erg[i * chain->NAA + j] : 0.0;
	/* Internal total: totenergy minus the external entries (erg[0,0],
	   erg[1,0]) and the global-energy slot erg[NAA-1,0] (zero here). */
	cs->state.tot_internal = totenergy((Chain *)chain) - extenergy((Chain *)chain)
	                         - chain->erg[(chain->NAA - 1) * chain->NAA + 0];
	cs->state.loc_energy = locenergy((Chain *)chain);
}

/* ------------------------------------------------------------------ */
/* Geometry surgery helpers (Suite 1 folds / Suite 2 clashes)          */
/* ------------------------------------------------------------------ */

static void place_off(vec3 dst, const vec3 base, double dx, double dy, double dz)
{
	dst[0] = base[0] + dx;
	dst[1] = base[1] + dy;
	dst[2] = base[2] + dz;
}

static void translate_aa(AA *a, const double d[3])
{
	vec3 *vs[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
	for (int k = 0; k < 8; k++)
		for (int j = 0; j < 3; j++)
			(*vs[k])[j] += d[j];
}

/* Rodrigues rotation of every atom of a residue about pivot + axis*theta. */
static void rotate_aa(AA *a, const double pivot[3], const double axis[3], double theta)
{
	const double ct = cos(theta), st = sin(theta);
	vec3 *vs[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
	for (int k = 0; k < 8; k++) {
		double w[3], kw[3], kd;
		for (int j = 0; j < 3; j++) w[j] = (*vs[k])[j] - pivot[j];
		kw[0] = axis[1] * w[2] - axis[2] * w[1];
		kw[1] = axis[2] * w[0] - axis[0] * w[2];
		kw[2] = axis[0] * w[1] - axis[1] * w[0];
		kd = axis[0] * w[0] + axis[1] * w[1] + axis[2] * w[2];
		for (int j = 0; j < 3; j++)
			(*vs[k])[j] = pivot[j] + w[j] * ct + kw[j] * st + axis[j] * kd * (1.0 - ct);
	}
}

static void build_base(Chain *chain, Chaint *chaint, simulation_params *sim,
                       const char *seq, unsigned seed)
{
	srand(seed);
	build_peptide_from_sequence(chain, chaint, (char *)seq, sim);
}

/* Common post-build steps shared by all suites. */
static void finish_chain_setup(Chain *chain, simulation_params *sim, Biasmap *biasmap)
{
	mark_fixed_aa_from_file(chain, sim);
	mark_constrained_aa_from_file(chain, sim);
	chkpeptide(chain->aa, chain->NAA, &sim->protein_model);
	update_sim_params_from_chain(chain, sim);
	if (biasmap->distb) {
		free(biasmap->distb);
		biasmap->distb = NULL;
	}
	biasmap_initialise(chain, biasmap, &sim->protein_model);
	select_maps_for_chain(chain);
}

int main(int argc, char **argv)
{
	const char *testdir = (argc > 1) ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const char *outpath = (argc > 2) ? argv[2] : "m1_cases.bin";

	if (chdir(testdir) != 0) {
		perror("chdir");
		return 1;
	}

	/* --- authentic parameter initialization, exactly main()'s order --- */
	simulation_params sim;
	param_initialise(&sim);
	set_lj_default_params(&sim.protein_model);
	sim.prm = strdup(kPrmString);
	model_param_read(sim.prm, &sim.protein_model, &sim.flex_params);
	ramaprob_initialise();
	initialize_sidechain_properties(&sim.protein_model);
	vdw_cutoff_distances_calculate(&sim, stderr, 0);
	peptide_init();

	/* --- grid environment (AD_init equivalent, all 9 maps resident) --- */
	transpts_initialise();
	gridbox_initialise();
	gridmap_initialise("rigidReceptor.C.map", 0);
	gridmap_initialise("rigidReceptor.N.map", 1);
	gridmap_initialise("rigidReceptor.OA.map", 2);
	gridmap_initialise("rigidReceptor.HD.map", 3);
	gridmap_initialise("rigidReceptor.SA.map", 4);
	gridmap_initialise("rigidReceptor.A.map", 5);
	gridmap_initialise("rigidReceptor.NA.map", 6);
	gridmap_initialise("rigidReceptor.e.map", 7);
	gridmap_initialise("rigidReceptor.d.map", 8);
	gridmap_pack_host();
	for (int t = 0; t < 9; t++) {
		g_map_ptr[t] = g_map.gridmapvalues[t];
		g_map_min[t] = g_map.mapMin[t];
		g_map_max[t] = g_map.mapMax[t];
	}

	AcInternalParams params;
	pack_params(&params, &sim.protein_model);
	AcRamaTables rama;
	memcpy(rama.ramaprob, g_map.ramaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(rama.alaprob, g_map.alaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(rama.glyprob, g_map.glyprob, ACPP_RAMA_TABLE_LEN * sizeof(double));

	const int MAX_CASES = 256;
	AcM1Case *cases = (AcM1Case *)calloc((size_t)MAX_CASES, sizeof(AcM1Case));
	if (!cases) {
		fprintf(stderr, "OOM\n");
		return 1;
	}
	int ncases = 0;

	Chain chain;
	memset(&chain, 0, sizeof(chain));
	Chaint chaint;
	memset(&chaint, 0, sizeof(chaint));
	Biasmap biasmap;
	memset(&biasmap, 0, sizeof(biasmap));

	/* ================= Suite 0: real 3NJG conformations ================ */
	FILE *pdb = fopen("check.pdb", "r");
	if (!pdb) {
		perror("check.pdb");
		return 1;
	}
	int nmodels = 0;
	for (int m = 0; m < 64; m++) {
		rewind(pdb);
		int ok = 1;
		for (int k = 0; k <= m; k++) {
			if (pdbin(&chain, &sim, pdb) == EOF) {
				ok = 0;
				break;
			}
		}
		if (!ok)
			break;
		nmodels++;
		if (sim.protein_model.fixit)
			fixpeptide(chain.aa, chain.NAA, &sim.protein_model);
		chkpeptide(chain.aa, chain.NAA, &sim.protein_model);
		mark_fixed_aa_from_file(&chain, &sim);
		mark_constrained_aa_from_file(&chain, &sim);
		update_sim_params_from_chain(&chain, &sim);
		if (biasmap.distb) {
			free(biasmap.distb);
			biasmap.distb = NULL;
		}
		biasmap_initialise(&chain, &biasmap, &sim.protein_model);
		initialize(&chain, &chaint, &sim);
		select_maps_for_chain(&chain);
		guard_rama_indices(&chain);
		unsigned seed = 5000003u + (unsigned)m * 104729u;
		srand(seed);
		energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);
		record_case(&cases[ncases], &chain, 0, m, (int)seed);
		ncases++;
	}
	fclose(pdb);
	fprintf(stdout, "Suite 0: %d real 3NJG conformations\n", nmodels);

	/* ================= Suite 1: synthetic all-20-AA peptides =========== */
	/* CIS proline: the engine flags CIS from geometry (check_chain_connectivity),
	   not from sequence bytes.  Build with a normal 'P', then set CIS and
	   rebuild that residue with acidate(), which uses the cis H/N frame. */
	struct S1Var {
		const char *seq;
		unsigned build_seed;
		int fold;       /* 0 none, 1 hairpin pi, 2 hairpin 2.6, 3 multichain shift */
		int cis_idx;    /* residue to flag CIS and rebuild (0 = none) */
	} s1vars[] = {
		{"acdefghiklmnpqrstvwy", 6100003u, 0, 0},
		{"ACDEFGHIKLMNPQRSTVWY", 6200003u, 0, 0},
		{"ACDEFGHIKLMNPQRSTVWY", 6200017u, 0, 0},
		{"acdefghiklmnpqrstvwy", 6100017u, 0, 0},
		{"ACDEFGHIKLMNPQRSTVWY", 6300003u, 0, 13},
		{"acdefghiklmnpqrstvwy", 6400003u, 0, 13},
		{"ACDEFGHIKLMNPQRSTVWY", 6500003u, 1, 0},
		{"ACDEFGHIKLMNPQRSTVWY", 6500017u, 2, 0},
		{"ACDEFGHIKL_MNPQRSTVWY", 6600003u, 3, 0},
		{"acdefghikl_mnpqrstvwy", 6700003u, 3, 0},
		{"ACDEFGHIKLMNPQRSTVWY", 6200031u, 0, 0},
		{"WYVILMFWYV",           6800003u, 0, 0},
		{"AG",                   6900003u, 0, 0},
		{"GGG",                  6900017u, 0, 0},
		{"PPP",                  6900031u, 0, 0},
		{"AAA",                  6900045u, 0, 0},
	};
	const int ns1 = (int)(sizeof(s1vars) / sizeof(s1vars[0]));
	for (int v = 0; v < ns1 && ncases < MAX_CASES; v++) {
		build_base(&chain, &chaint, &sim, s1vars[v].seq, s1vars[v].build_seed);
		if (s1vars[v].fold == 1 || s1vars[v].fold == 2) {
			/* Fold the C-terminal half back onto the N-terminal half:
			   rigid rotation of residues 11..NAA-1 about CA[10]. */
			const double theta = (s1vars[v].fold == 1) ? M_PI : 2.6;
			double pivot[3], axis[3], norm = 0.0;
			for (int j = 0; j < 3; j++) {
				pivot[j] = chain.aa[10].ca[j];
				axis[j] = chain.aa[11].ca[j] - chain.aa[10].ca[j];
				norm += axis[j] * axis[j];
			}
			norm = sqrt(norm);
			for (int j = 0; j < 3; j++) axis[j] /= norm;
			for (int i = 11; i < chain.NAA; i++)
				rotate_aa(&chain.aa[i], pivot, axis, theta);
		} else if (s1vars[v].fold == 3) {
			/* Bring chain 2 next to chain 1 (inter-chain contacts). */
			double d[3];
			for (int j = 0; j < 3; j++)
				d[j] = chain.aa[1].ca[j] + (j == 0 ? 5.0 : 0.0) - chain.aa[11].ca[j];
			for (int i = 11; i < chain.NAA; i++)
				translate_aa(&chain.aa[i], d);
		}
		finish_chain_setup(&chain, &sim, &biasmap);
		if (s1vars[v].cis_idx > 0) {
			int ci = s1vars[v].cis_idx;
			chain.aa[ci].etc |= CIS;
			acidate(&chain.aa[ci], chain.xaa[ci - 1], chain.xaa[ci], &sim);
		}
		guard_rama_indices(&chain);
		unsigned seed = 7000003u + (unsigned)v * 104729u;
		srand(seed);
		energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);
		record_case(&cases[ncases], &chain, 1, v, (int)seed);
		ncases++;
	}
	fprintf(stdout, "Suite 1: %d synthetic conformations\n", ns1);

	/* ================= Suite 2: adversarial clash conformations ======== */
	/* External scoring is disabled for these cases so the surgically
	   placed atoms (including gamma atoms) survive into the internal
	   evaluation; the internal terms themselves are unchanged. */
	const char *b12 = "ACDEFGHIKLMN";       /* 12-mer, all atom classes */
	const char *bcys = "CGCGCGCGCG";       /* Cys/Gly: Cys-Cys skip rules */
	const char *bmix = "CACDEFGHIK";       /* Cys vs non-Cys gamma pairs */
	const char *bpro = "IPGLVDVKIR";       /* Pro + charged + hydrophobic */
	const char *bhyd = "WYVILMFWYV";       /* hydrophobic-rich, V/I G2 atoms */
	int s2id = 0;

#define S2_BEGIN(base, bseed)                                                    \
	do {                                                                       \
		build_base(&chain, &chaint, &sim, (base), (bseed));                    \
	} while (0)

#define S2_END()                                                               \
	do {                                                                       \
		finish_chain_setup(&chain, &sim, &biasmap);                            \
		guard_rama_indices(&chain);                                            \
		unsigned seed = 8000003u + (unsigned)s2id * 104729u;                   \
		srand(seed);                                                           \
		int saved_type = sim.protein_model.external_potential_type;            \
		sim.protein_model.external_potential_type = 0;                         \
		energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);         \
		sim.protein_model.external_potential_type = saved_type;                \
		record_case(&cases[ncases], &chain, 2, s2id, (int)seed);               \
		ncases++;                                                              \
		s2id++;                                                                \
	} while (0)

	/* Backbone-backbone overlaps: |i-j| = 2, neighbor, and |i-j| = 3. */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].o, chain.aa[2].n, 0.3, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].n, chain.aa[2].o, 0.25, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].ca, chain.aa[2].ca, 0.5, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].c, chain.aa[2].c, 0.4, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].o, chain.aa[2].o, 0.35, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].n, chain.aa[2].n, 0.3, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].cb, chain.aa[2].cb, 0.4, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].o, chain.aa[2].cb, 0.3, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[5].o, chain.aa[4].n, 0.3, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[5].cb, chain.aa[4].cb, 0.4, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[6].o, chain.aa[3].n, 0.3, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[6].ca, chain.aa[3].ca, 1.0, 0.0, 0.0); S2_END();

	/* Backbone-gamma overlaps (both directions, all partner atoms). */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].o, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[8].g2, chain.aa[2].o, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].cb, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].c, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].n, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].ca, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[2].g, chain.aa[4].o, 0.2, 0.0, 0.0); S2_END();

	/* Gamma-gamma overlaps, including the Cys-Cys skip rules. */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[2].g, 0.15, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].g, chain.aa[8].g2, 0.15, 0.0, 0.0); S2_END();
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].g2, chain.aa[3].g2, 0.15, 0.0, 0.0); S2_END();
	S2_BEGIN(bcys, 8200003u); place_off(chain.aa[3].g, chain.aa[1].g, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(bcys, 8200003u); place_off(chain.aa[3].g, chain.aa[1].cb, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(bmix, 8500003u); place_off(chain.aa[1].g, chain.aa[4].g, 0.2, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[3].g, chain.aa[5].g, 0.2, 0.0, 0.0); S2_END();

	/* LJ hard-cutoff cap and relative-cutoff boundary (CA-CA, Rmin = 4.86). */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].ca, chain.aa[2].ca, 0.3 * 4.86, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].ca, chain.aa[2].ca, 2.0 * 4.86, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].ca, chain.aa[2].ca, 2.0 * 4.86 + 0.01, 0.0, 0.0); S2_END();

	/* HHvDW: close H-H, boundary at d2 = 9, and the Pro skip. */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].h, chain.aa[2].h, 0.4, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].h, chain.aa[2].h, 2.9, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[4].h, chain.aa[2].h, 3.0, 0.0, 0.0); S2_END();
	S2_BEGIN(bpro, 8300003u); place_off(chain.aa[2].h, chain.aa[1].h, 0.4, 0.0, 0.0); S2_END();

	/* Hydrophobic contact ramp boundaries (CB radii 2.0 + 2.0 = 4.0). */
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].cb, chain.aa[2].cb, 3.0, 0.0, 0.0); S2_END();
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].cb, chain.aa[2].cb, 5.0, 0.0, 0.0); S2_END();
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].cb, chain.aa[2].cb, 6.8, 0.0, 0.0); S2_END();
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].cb, chain.aa[2].cb, 7.0, 0.0, 0.0); S2_END();
	S2_BEGIN(bhyd, 8400003u); place_off(chain.aa[4].g, chain.aa[2].g, 3.5, 0.0, 0.0); S2_END();

	/* Strong backbone H-bond: O placed along N->H, C behind O (cos = 1). */
	{
		S2_BEGIN(b12, 8100003u);
		double dir[3], norm = 0.0;
		for (int j = 0; j < 3; j++) {
			dir[j] = chain.aa[4].h[j] - chain.aa[4].n[j];
			norm += dir[j] * dir[j];
		}
		norm = sqrt(norm);
		for (int j = 0; j < 3; j++) dir[j] /= norm;
		for (int j = 0; j < 3; j++) {
			chain.aa[2].o[j] = chain.aa[4].h[j] + dir[j] * 1.9;
			chain.aa[2].c[j] = chain.aa[2].o[j] + dir[j] * 1.23;
		}
		S2_END();
	}
	{
		S2_BEGIN(b12, 8100003u);
		double dir[3], norm = 0.0;
		for (int j = 0; j < 3; j++) {
			dir[j] = chain.aa[4].h[j] - chain.aa[4].n[j];
			norm += dir[j] * dir[j];
		}
		norm = sqrt(norm);
		for (int j = 0; j < 3; j++) dir[j] /= norm;
		for (int j = 0; j < 3; j++) {
			chain.aa[2].o[j] = chain.aa[4].h[j] + dir[j] * 2.5;
			chain.aa[2].c[j] = chain.aa[2].o[j] + dir[j] * 1.23;
		}
		S2_END();
	}

	/* Charged side chains at close range (electrostatics off, class rules). */
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[3].g, chain.aa[5].g, 2.0, 0.0, 0.0); S2_END();
	S2_BEGIN(bpro, 8300003u); place_off(chain.aa[8].g, chain.aa[10].g, 2.0, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[3].g, chain.aa[9].g, 2.0, 0.0, 0.0); S2_END();
	S2_BEGIN(b12, 8100003u); place_off(chain.aa[8].cb, chain.aa[3].g, 3.0, 0.0, 0.0); S2_END();

	/* Proline phi restraint on sequential pairs (trans and CIS). */
	S2_BEGIN(bpro, 8300003u); S2_END();
	{
		/* CIS proline at residue 2: flag + acidate rebuild after setup. */
		build_base(&chain, &chaint, &sim, bpro, 8300017u);
		finish_chain_setup(&chain, &sim, &biasmap);
		chain.aa[2].etc |= CIS;
		acidate(&chain.aa[2], chain.xaa[1], chain.xaa[2], &sim);
		guard_rama_indices(&chain);
		unsigned seed = 8000003u + (unsigned)s2id * 104729u;
		srand(seed);
		int saved_type = sim.protein_model.external_potential_type;
		sim.protein_model.external_potential_type = 0;
		energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);
		sim.protein_model.external_potential_type = saved_type;
		record_case(&cases[ncases], &chain, 2, s2id, (int)seed);
		ncases++;
		s2id++;
	}

#undef S2_BEGIN
#undef S2_END
	fprintf(stdout, "Suite 2: %d adversarial conformations\n", s2id);

	/* ---------------------------- write dump --------------------------- */
	FILE *out = fopen(outpath, "wb");
	if (!out) {
		perror(outpath);
		return 1;
	}
	AcM1Header hdr;
	memset(&hdr, 0, sizeof(hdr));
	hdr.magic = ACPP_M1_MAGIC;
	hdr.num_cases = ncases;
	hdr.max_naa = ACPP_MAX_NAA;
#if defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
	hdr.rotamer_cap = ADCP_ROTAMER_CAP;
#else
	hdr.rotamer_cap = 0;
#endif
	uint64_t hr = 14695981039346656037ULL;
	hr = fnv1a_bytes(hr, rama.ramaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	hr = fnv1a_bytes(hr, rama.alaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	hr = fnv1a_bytes(hr, rama.glyprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	hdr.rama_checksum = hr;
	hdr.params_checksum = fnv1a_bytes(14695981039346656037ULL, &params, sizeof(params));

	fwrite(&hdr, sizeof(hdr), 1, out);
	fwrite(&params, sizeof(params), 1, out);
	fwrite(&rama, sizeof(rama), 1, out);
	fwrite(cases, sizeof(AcM1Case), (size_t)ncases, out);
	fclose(out);

	printf("Wrote %d M1 reference cases (params=%zu B, rama=%zu B, case=%zu B, rama_checksum=0x%016llx) -> %s\n",
	       ncases, sizeof(params), sizeof(rama), sizeof(AcM1Case),
	       (unsigned long long)hr, outpath);

	free(cases);
	freemem_chain(&chain);
	freemem_chaint(&chaint);
	if (biasmap.distb) free(biasmap.distb);
	gridmap_free_host();
	return 0;
}