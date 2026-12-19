#define _POSIX_C_SOURCE 200809L
/* M4a-1 C99 host bridge: authentic ADCP initialization + multi-MODEL PDB output.
 *
 * Reuses the M1 reference dumper's parameter packing and map-selection helpers
 * by including m1_ref.c with its main() renamed (the same seam m2_ref.c uses),
 * so every constant and lookup table is copied verbatim from the live CPU
 * engine after ADCP's own initialization.  No engine source is modified.
 */
#define main m1_reference_unused_main
#include "m1_ref.c"
#undef main

#include "../metropolis.h"
#include "acpp_host_bridge.h"

/* crankshaft() is defined in the engine but not exposed in a public header. */
int crankshaft(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl,
               double logLstar, double *currE, simulation_params *sim_params);

/* ------------------------------------------------------------------ */
/* Rotamer library packing (verbatim from the M2 reference dumper)     */
/* ------------------------------------------------------------------ */

typedef struct LibView {
	char id;
	int nbRot;
	int nbAtoms;
	const int *atypes;
	const double *charges;
	void *coords;
} LibView;

static void get_lib_views(LibView out[ACPP_NUM_AA_LIBS])
{
	LibView v[ACPP_NUM_AA_LIBS] = {
		{'R', ARG.nbRot, ARG.nbAtoms, ARG.atypes, ARG.charges, (void *)ARG.coords},
		{'N', ASN.nbRot, ASN.nbAtoms, ASN.atypes, ASN.charges, (void *)ASN.coords},
		{'D', ASP.nbRot, ASP.nbAtoms, ASP.atypes, ASP.charges, (void *)ASP.coords},
		{'C', CYS.nbRot, CYS.nbAtoms, CYS.atypes, CYS.charges, (void *)CYS.coords},
		{'Q', GLN.nbRot, GLN.nbAtoms, GLN.atypes, GLN.charges, (void *)GLN.coords},
		{'E', GLU.nbRot, GLU.nbAtoms, GLU.atypes, GLU.charges, (void *)GLU.coords},
		{'H', HIS.nbRot, HIS.nbAtoms, HIS.atypes, HIS.charges, (void *)HIS.coords},
		{'I', ILE.nbRot, ILE.nbAtoms, ILE.atypes, ILE.charges, (void *)ILE.coords},
		{'L', LEU.nbRot, LEU.nbAtoms, LEU.atypes, LEU.charges, (void *)LEU.coords},
		{'K', LYS.nbRot, LYS.nbAtoms, LYS.atypes, LYS.charges, (void *)LYS.coords},
		{'M', MET.nbRot, MET.nbAtoms, MET.atypes, MET.charges, (void *)MET.coords},
		{'F', PHE.nbRot, PHE.nbAtoms, PHE.atypes, PHE.charges, (void *)PHE.coords},
		{'P', PRO.nbRot, PRO.nbAtoms, PRO.atypes, PRO.charges, (void *)PRO.coords},
		{'S', SER.nbRot, SER.nbAtoms, SER.atypes, SER.charges, (void *)SER.coords},
		{'T', THR.nbRot, THR.nbAtoms, THR.atypes, THR.charges, (void *)THR.coords},
		{'W', TRP.nbRot, TRP.nbAtoms, TRP.atypes, TRP.charges, (void *)TRP.coords},
		{'Y', TYR.nbRot, TYR.nbAtoms, TYR.atypes, TYR.charges, (void *)TYR.coords},
		{'V', VAL.nbRot, VAL.nbAtoms, VAL.atypes, VAL.charges, (void *)VAL.coords}
	};
	memcpy(out, v, sizeof(v));
}

static void pack_rotamer_table(AcRotamerTable *tbl, const LibView views[ACPP_NUM_AA_LIBS])
{
	memset(tbl, 0, sizeof(*tbl));
	int aoff = 0, coff = 0;
	for (int k = 0; k < ACPP_NUM_AA_LIBS; k++) {
		int nbRot = views[k].nbRot, nbAtoms = views[k].nbAtoms, nbHeavy = 0;
		tbl->nbRot[k] = nbRot;
		tbl->nbAtoms[k] = nbAtoms;
		tbl->atomOffset[k] = aoff;
		tbl->coordOffset[k] = coff;
		for (int j = 0; j < nbAtoms; j++) {
			tbl->atypes[aoff + j] = views[k].atypes[j];
			tbl->charges_f64[aoff + j] = views[k].charges[j];
			tbl->charges_f32[aoff + j] = (float)views[k].charges[j];
			if (views[k].atypes[j] != 3) nbHeavy++;
		}
		tbl->nbHeavy[k] = nbHeavy;
		const double (*c3)[3] = (const double (*)[3])views[k].coords;
		int ncoords = nbRot * nbAtoms;
		for (int idx = 0; idx < ncoords; idx++)
			for (int d = 0; d < 3; d++) {
				tbl->coords_f64[coff + idx][d] = c3[idx][d];
				tbl->coords_f32[coff + idx][d] = (float)c3[idx][d];
			}
		aoff += nbAtoms;
		coff += ncoords;
	}
	tbl->totalAtoms = aoff;
	tbl->totalCoords = coff;
}

/* Peptide geometry constants (verbatim from the M3 reference dumper). */
static void pack_geom(AcGeomConsts *gc, const simulation_params *sim)
{
	gc->cacb = cacb;
	gc->caca = caca;
	gc->caca_ = caca_;
	memcpy(gc->ca, ca, sizeof(gc->ca));
	memcpy(gc->h, h, sizeof(gc->h));
	memcpy(gc->n, n, sizeof(gc->n));
	memcpy(gc->c, c, sizeof(gc->c));
	memcpy(gc->o, o, sizeof(gc->o));
	memcpy(gc->ca_, ca_, sizeof(gc->ca_));
	memcpy(gc->h_, h_, sizeof(gc->h_));
	memcpy(gc->n_, n_, sizeof(gc->n_));
	memcpy(gc->n1, n1, sizeof(gc->n1));
	memcpy(gc->c1, c1, sizeof(gc->c1));
	memcpy(gc->n1_, n1_, sizeof(gc->n1_));
	memcpy(gc->cn1, cn1, sizeof(gc->cn1));
	memcpy(gc->cn1_, cn1_, sizeof(gc->cn1_));
	gc->ican = ican;
	gc->icac = icac;
	gc->ican_ = ican_;
	gc->skew = skew;
	gc->skew_ = skew_;
	gc->FAR = 14887843.138588;
	AcInternalParams ip;
	pack_params(&ip, &sim->protein_model);
	memcpy(gc->sc, ip.sc, sizeof(gc->sc));
}

/* ------------------------------------------------------------------ */
/* Scratch / packing helpers                                           */
/* ------------------------------------------------------------------ */

static model_params g_pdb_model;

static void precopy_chaint(Chain *chain, Chaint *chaint)
{
	memcpy(chaint->aat, chain->aa, (size_t)chain->NAA * sizeof(AA));
	memcpy(chaint->xaat, chain->xaa, (size_t)chain->NAA * sizeof(triplet));
	memcpy(chaint->xaat_prev, chain->xaa_prev, (size_t)(chain->Nchains + 1) * sizeof(triplet));
}

static void pack_aa_bridge(AcAA *d, const AA *s)
{
	memcpy(d->h, s->h, sizeof(d->h)); memcpy(d->n, s->n, sizeof(d->n));
	memcpy(d->ca, s->ca, sizeof(d->ca)); memcpy(d->c, s->c, sizeof(d->c));
	memcpy(d->o, s->o, sizeof(d->o)); memcpy(d->cb, s->cb, sizeof(d->cb));
	memcpy(d->g, s->g, sizeof(d->g)); memcpy(d->g2, s->g2, sizeof(d->g2));
	d->chi1 = s->chi1; d->chi2 = s->chi2;
	d->etc = s->etc; d->num = s->num; d->chainid = s->chainid;
	d->SCRot = s->SCRot; d->id = s->id;
}

static void ac_aa_to_aa(AA *d, const AcAA *s)
{
	memcpy(d->h, s->h, sizeof(d->h)); memcpy(d->n, s->n, sizeof(d->n));
	memcpy(d->ca, s->ca, sizeof(d->ca)); memcpy(d->c, s->c, sizeof(d->c));
	memcpy(d->o, s->o, sizeof(d->o)); memcpy(d->cb, s->cb, sizeof(d->cb));
	memcpy(d->g, s->g, sizeof(d->g)); memcpy(d->g2, s->g2, sizeof(d->g2));
	d->chi1 = s->chi1; d->chi2 = s->chi2;
	d->etc = s->etc; d->num = s->num; d->chainid = s->chainid;
	d->SCRot = s->SCRot; d->id = s->id;
}

/* ------------------------------------------------------------------ */
/* Initialization                                                      */
/* ------------------------------------------------------------------ */

int acpp_host_init_docking(const char *testdir, const char *seq, unsigned seed,
                           AcHostDocking *out)
{
	memset(out, 0, sizeof(*out));
	if (chdir(testdir) != 0) { perror("chdir(testdir)"); return 1; }

	/* Authentic parameter initialization, exactly main()'s order. */
	simulation_params sim;
	param_initialise(&sim);
	set_lj_default_params(&sim.protein_model);
	sim.prm = strdup(kPrmString);
	model_param_read(sim.prm, &sim.protein_model, &sim.flex_params);
	ramaprob_initialise();
	initialize_sidechain_properties(&sim.protein_model);
	vdw_cutoff_distances_calculate(&sim, stderr, 0);
	peptide_init();

	/* Grid environment: all nine maps resident, lower_gridenergy applied. */
	transpts_initialise();
	gridbox_initialise();
	const char *maps[9] = {"rigidReceptor.C.map", "rigidReceptor.N.map", "rigidReceptor.OA.map",
	                       "rigidReceptor.HD.map", "rigidReceptor.SA.map", "rigidReceptor.A.map",
	                       "rigidReceptor.NA.map", "rigidReceptor.e.map", "rigidReceptor.d.map"};
	for (int t = 0; t < 9; t++) gridmap_initialise((char *)maps[t], t);
	gridmap_pack_host();
	for (int t = 0; t < 9; t++) {
		g_map_ptr[t] = g_map.gridmapvalues[t];
		g_map_min[t] = g_map.mapMin[t];
		g_map_max[t] = g_map.mapMax[t];
	}

	pack_params(&out->params, &sim.protein_model);
	memcpy(out->rama.ramaprob, g_map.ramaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(out->rama.alaprob, g_map.alaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(out->rama.glyprob, g_map.glyprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	LibView views[ACPP_NUM_AA_LIBS];
	get_lib_views(views);
	pack_rotamer_table(&out->rot, views);
	pack_geom(&out->geom, &sim);

	out->transpts.count = g_map.transPtsCount;
	if (g_map.transPtsCount > ACPP_M3_MAX_TRANSPTS) {
		fprintf(stderr, "FATAL: transPtsCount=%d exceeds cap\n", g_map.transPtsCount);
		return 1;
	}
	memcpy(out->transpts.Xpts, g_map.Xpts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(out->transpts.Ypts, g_map.Ypts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(out->transpts.Zpts, g_map.Zpts, (size_t)g_map.transPtsCount * sizeof(double));

	out->grid.NX = g_map.NX; out->grid.NY = g_map.NY; out->grid.NZ = g_map.NZ;
	out->grid.planeXY = g_map.planeXY; out->grid.gridTotal = g_map.gridTotal;
	out->grid.lower_e10 = 1;
	out->grid.centerX = g_map.centerX; out->grid.centerY = g_map.centerY; out->grid.centerZ = g_map.centerZ;
	out->grid.spacing = g_map.spacing; out->grid.invSpacing = g_map.invSpacing;
	out->grid.gridHalfX = g_map.gridHalfX; out->grid.gridHalfY = g_map.gridHalfY; out->grid.gridHalfZ = g_map.gridHalfZ;
	out->grid.gridMaxX = g_map.gridMaxX; out->grid.gridMaxY = g_map.gridMaxY; out->grid.gridMaxZ = g_map.gridMaxZ;

	/* Build the peptide from the sequence with ADCP's own builder. */
	Chain chain; memset(&chain, 0, sizeof(chain));
	Chaint chaint; memset(&chaint, 0, sizeof(chaint));
	Biasmap biasmap; memset(&biasmap, 0, sizeof(biasmap));
	build_base(&chain, &chaint, &sim, seq, seed);
	finish_chain_setup(&chain, &sim, &biasmap);
	initialize(&chain, &chaint, &sim);
	srand(seed);
	energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);

	out->move.use_gamma_atoms = sim.protein_model.use_gamma_atoms;
	out->move.fix_chi_angles = sim.protein_model.fix_chi_angles;
	out->move.fix_CA_atoms = sim.protein_model.fix_CA_atoms;
	out->move.external_type = sim.protein_model.external_potential_type;
	out->move.ampl = sim.amplitude;

	/* Populate the crankshaft segment lookup table on a throwaway move,
	   saving and restoring the live chain so the starting pose is intact. */
	{
		AA saved_aa[ACPP_MAX_NAA];
		double saved_xaa[ACPP_MAX_NAA][3][3];
		double saved_xprev[ACPP_MAX_NAA][3][3];
		double saved_erg[ACPP_MAX_NAA * ACPP_MAX_NAA];
		memcpy(saved_aa, chain.aa, (size_t)chain.NAA * sizeof(AA));
		memcpy(saved_xaa, chain.xaa, (size_t)chain.NAA * sizeof(triplet));
		memcpy(saved_xprev, chain.xaa_prev, (size_t)(chain.Nchains + 1) * sizeof(triplet));
		memcpy(saved_erg, chain.erg, (size_t)(chain.NAA * chain.NAA) * sizeof(double));
		sim.MC_lookup_table_filled = 0;
		precopy_chaint(&chain, &chaint);
		srand(1);
		double currE = 0.0;
		crankshaft(&chain, &chaint, &biasmap, 0.5, 0.0, &currE, &sim);
		const int N = (chain.NAA - 1) + chain.Nchains;
		memcpy(out->move.mc_table, sim.MC_lookup_table, (size_t)(4 * N) * sizeof(int32_t));
		memcpy(out->move.mc_table_n, sim.MC_lookup_table_n, sizeof(out->move.mc_table_n));
		memcpy(chain.aa, saved_aa, (size_t)chain.NAA * sizeof(AA));
		memcpy(chain.xaa, saved_xaa, (size_t)chain.NAA * sizeof(triplet));
		memcpy(chain.xaa_prev, saved_xprev, (size_t)(chain.Nchains + 1) * sizeof(triplet));
		memcpy(chain.erg, saved_erg, (size_t)(chain.NAA * chain.NAA) * sizeof(double));
	}

	/* Initial transmutate places the peptide into the binding pocket. */
	precopy_chaint(&chain, &chaint);
	double temp = 0.0;
	transmutate(&chain, &chaint, &biasmap, 0, 0, &temp, &sim);

	/* Pack the starting pose and frames. */
	out->naa = chain.NAA;
	out->nchains = chain.Nchains;
	out->n_res = chain.NAA - 1;
	out->start.NAA = chain.NAA;
	out->start.Nchains = chain.Nchains;
	for (int i = 0; i < chain.NAA && i < ACPP_MAX_NAA; i++)
		pack_aa_bridge(&out->start.aa[i], &chain.aa[i]);
	for (int i = 0; i < chain.NAA && i < ACPP_MAX_NAA; i++)
		for (int j = 0; j < chain.NAA && j < ACPP_MAX_NAA; j++)
			out->start.erg[i][j] = chain.erg[i * chain.NAA + j];
	out->ext_energy = chain.erg[0];
	out->tot_internal = totenergy(&chain) - extenergy(&chain)
	                    - chain.erg[(chain.NAA - 1) * chain.NAA + 0];
	out->start.tot_internal = out->tot_internal;
	out->start.loc_energy = locenergy(&chain);
	for (int i = 0; i < chain.NAA && i < ACPP_MAX_NAA; i++)
		memcpy(out->frames.xaa[i], chain.xaa[i], sizeof(out->frames.xaa[i]));
	for (int c = 0; c <= chain.Nchains && c < ACPP_MAX_NAA; c++)
		memcpy(out->frames.xaa_prev[c], chain.xaa_prev[c], sizeof(out->frames.xaa_prev[c]));

	/* Copy the nine transformed maps for device upload. */
	size_t npts = (size_t)g_map.NX * g_map.NY * g_map.NZ;
	out->npts = npts;
	out->maps = (double *)malloc(9 * npts * sizeof(double));
	if (!out->maps) { fprintf(stderr, "FATAL: map alloc\n"); return 1; }
	for (int t = 0; t < 9; t++)
		memcpy(out->maps + (size_t)t * npts, g_map_ptr[t], npts * sizeof(double));
	snprintf(out->seq, sizeof(out->seq), "%s", seq);

	g_pdb_model = sim.protein_model;

	freemem_chain(&chain);
	freemem_chaint(&chaint);
	if (biasmap.distb) free(biasmap.distb);
	free(sim.prm);
	gridmap_free_host();
	return 0;
}

void acpp_host_free_docking(AcHostDocking *d)
{
	if (d->maps) { free(d->maps); d->maps = NULL; }
}

/* ------------------------------------------------------------------ */
/* Multi-MODEL PDB output (ADCP pdbrecord atom format)                 */
/* ------------------------------------------------------------------ */

int acpp_host_write_replica_pdb(const char *out_path, const char *seq,
                                const AcPoolSlot *slots, int n_slots)
{
	(void)seq;
	FILE *f = fopen(out_path, "w");
	if (!f) { perror(out_path); return -1; }
	/* Collect valid slots and sort best-first by rank_s so the docked models
	   appear cleanly ranked in the output PDB. */
	int order[ACPP_POOL_SLOTS];
	int nvalid = 0;
	for (int k = 0; k < n_slots && k < ACPP_POOL_SLOTS; k++)
		if (slots[k].valid) order[nvalid++] = k;
	for (int a = 1; a < nvalid; a++) {
		const int key = order[a];
		int b = a - 1;
		while (b >= 0 && slots[order[b]].rank_s > slots[key].rank_s) {
			order[b + 1] = order[b];
			b--;
		}
		order[b + 1] = key;
	}
	int model = 0, written = 0;
	for (int oi = 0; oi < nvalid; oi++) {
		const int k = order[oi];
		++model;
		fprintf(f, "MODEL     %4d\n", model);
		const double S = slots[k].rank_s, E = slots[k].ext_e;
		fprintf(f, "REMARK ENERGY %.6f %.6f %.6f\n", 4.0 * S - 3.0 * E, E, S);
		AA aa[ACPP_MAX_NAA];
		int naa = slots[k].state.NAA;
		for (int i = 0; i < naa && i < ACPP_MAX_NAA; i++)
			ac_aa_to_aa(&aa[i], &slots[k].state.aa[i]);
		int j = 0;
		for (int i = 1; i < naa; i++) {
			if (i > 1 && aa[i].chainid != aa[i - 1].chainid)
				fprintf(f, "TER   %5d      %3s %c%4d\n", j, aa123(aa[i].id), 'A', i);
			j = pdbrecord(&aa[i], j, &g_pdb_model, f);
		}
		fprintf(f, "TER   %5d      %3s %c%4d\n", ++j, aa123(aa[naa - 1].id), 'A', naa - 1);
		fprintf(f, "ENDMDL\n");
		++written;
	}
	fprintf(f, "END\n");
	fclose(f);
	return written;
}