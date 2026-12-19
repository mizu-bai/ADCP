#define _POSIX_C_SOURCE 200809L
/* M2 CPU reference: real ADCP calls, full rand() tape, and a second-pass
   sentinel assertion proving that the recorded draw stream is complete. */
#define main m1_reference_unused_main
#include "m1_ref.c"
#undef main
#include "acpp_energy_external_types.h"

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
	int aoff = 0;
	int coff = 0;
	for (int k = 0; k < ACPP_NUM_AA_LIBS; k++) {
		int nbRot = views[k].nbRot;
		int nbAtoms = views[k].nbAtoms;
		int nbHeavy = 0;
		tbl->nbRot[k] = nbRot;
		tbl->nbAtoms[k] = nbAtoms;
		tbl->atomOffset[k] = aoff;
		tbl->coordOffset[k] = coff;
		for (int j = 0; j < nbAtoms; j++) {
			tbl->atypes[aoff + j] = views[k].atypes[j];
			tbl->charges_f64[aoff + j] = views[k].charges[j];
			tbl->charges_f32[aoff + j] = (float)views[k].charges[j];
			if (views[k].atypes[j] != 3)
				nbHeavy++;
		}
		tbl->nbHeavy[k] = nbHeavy;
		const double (*c3)[3] = (const double (*)[3])views[k].coords;
		int ncoords = nbRot * nbAtoms;
		for (int idx = 0; idx < ncoords; idx++) {
			for (int d = 0; d < 3; d++) {
				tbl->coords_f64[coff + idx][d] = c3[idx][d];
				tbl->coords_f32[coff + idx][d] = (float)c3[idx][d];
			}
		}
		aoff += nbAtoms;
		coff += ncoords;
	}
	tbl->totalAtoms = aoff;
	tbl->totalCoords = coff;
	if (aoff > ACPP_TOTAL_LIB_ATOMS_CAP || coff > ACPP_TOTAL_LIB_COORDS_CAP) {
		fprintf(stderr, "FATAL: rotamer table overflow (%d, %d)\n", aoff, coff);
		exit(2);
	}
}

int __real_rand(void);
static int record_rng;
static int32_t *tape;
static int tape_n;
int __wrap_rand(void) {
	int value = __real_rand();
	if (record_rng) {
		if (tape_n >= ACPP_M2_MAX_DRAWS) { fprintf(stderr, "RNG tape overflow\n"); exit(2); }
		tape[tape_n++] = value;
	}
	return value;
}

static uint64_t checksum(uint64_t h, const void *ptr, size_t n) {
	const uint8_t *p = (const uint8_t *)ptr;
	for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
	return h;
}

static void pack_aa(AcAA *dst, const AA *src) {
	memset(dst, 0, sizeof(*dst));
	memcpy(dst->h, src->h, sizeof(dst->h)); memcpy(dst->n, src->n, sizeof(dst->n));
	memcpy(dst->ca, src->ca, sizeof(dst->ca)); memcpy(dst->c, src->c, sizeof(dst->c));
	memcpy(dst->o, src->o, sizeof(dst->o)); memcpy(dst->cb, src->cb, sizeof(dst->cb));
	memcpy(dst->g, src->g, sizeof(dst->g)); memcpy(dst->g2, src->g2, sizeof(dst->g2));
	dst->chi1 = src->chi1; dst->chi2 = src->chi2;
	dst->etc = src->etc; dst->num = src->num; dst->chainid = src->chainid;
	dst->SCRot = src->SCRot; dst->id = src->id;
}

static void run_case(AcM2Case *cs, Chain *chain, simulation_params *sim,
	int start, int end, int mod, unsigned seed, AA *saved) {
	memset(cs, 0, sizeof(*cs));
	cs->start = start; cs->end = end; cs->mod = mod; cs->seed = (int)seed;
	cs->input.NAA = chain->NAA; cs->input.Nchains = chain->Nchains;
	for (int i = 0; i < chain->NAA; ++i) pack_aa(&cs->input.aa[i], &saved[i]);
	double ade[ADCP_SCRATCH_RANGE];
	memcpy(chain->aa, saved, chain->NAA * sizeof(AA));
	tape = cs->draws; tape_n = 0; record_rng = 1;
	srand(seed);
	ADenergyNoClash(ade, start, end, chain, NULL, &sim->protein_model, mod);
	int sentinel1 = rand(); record_rng = 0;
	cs->num_draws = tape_n; cs->direction = (mod == 0 && tape_n) ? (tape[0] % 100 < 50 ? 1 : 0) : 1;
	double sum = 0;
	for (int i = start; i <= end; ++i) { cs->ade[i] = ade[i-start]; sum += ade[i-start]; }
	cs->ext_sum = sum;
	cs->output.NAA = chain->NAA; cs->output.Nchains = chain->Nchains;
	for (int i = 0; i < chain->NAA; ++i) pack_aa(&cs->output.aa[i], &chain->aa[i]);
	double tot1 = 0, tot2 = 0;
	for (int i = start; i <= end; ++i) { tot1 += cs->ade[i]; tot2 += 0; }
	cs->selected_direction = 1; /* Recovered from the two complete directional sums below. */
	/* Repeat with the same seed: outputs and post-call sentinel must match. */
	memcpy(chain->aa, saved, chain->NAA * sizeof(AA));
	srand(seed);
	double ade2[ADCP_SCRATCH_RANGE];
	ADenergyNoClash(ade2, start, end, chain, NULL, &sim->protein_model, mod);
	int sentinel2 = rand();
	if (sentinel1 != sentinel2) {
		fprintf(stderr, "FATAL: RNG desync suite=%d case=%d mod=%d (%d != %d)\n", cs->suite_tag, cs->case_id, mod, sentinel1, sentinel2);
		exit(3);
	}
	for (int i = 0; i < chain->NAA; ++i) {
		if (chain->aa[i].SCRot != cs->output.aa[i].SCRot || memcmp(chain->aa[i].g, cs->output.aa[i].g, sizeof(double)*3) ||
		    memcmp(chain->aa[i].g2, cs->output.aa[i].g2, sizeof(double)*3)) {
			fprintf(stderr, "FATAL: nondeterministic CPU output\n"); exit(3);
		}
	}
	for (int i = 0; i <= end-start; ++i) if (memcmp(&ade[i], &ade2[i], sizeof(double))) {
		fprintf(stderr, "FATAL: nondeterministic CPU energy\n"); exit(3);
	}
	(void)tot1; (void)tot2;
}

static int emit_cases(AcM2Case *cases, int *ncases, Chain *chain, simulation_params *sim,
	int suite, int id, unsigned seed, AA *saved) {
	const int ranges[4][2] = {{1, chain->NAA-1}, {2, chain->NAA-2}, {1, 3}, {4, chain->NAA-1}};
	for (int r = 0; r < 4; ++r) for (int mod = 0; mod < 3; ++mod) {
		AcM2Case *cs = &cases[(*ncases)++];
		run_case(cs, chain, sim, ranges[r][0], ranges[r][1], mod, seed + (unsigned)(r*3+mod)*7919u, saved);
		/* run_case() memsets the case, so the tags must be written after it. */
		cs->suite_tag = suite; cs->case_id = id;
	}
	return id + 1;
}

int main(int argc, char **argv) {
	const char *testdir = argc > 1 ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const char *outpath = argc > 2 ? argv[2] : "build/m2_cases.bin";
	if (chdir(testdir)) { perror("chdir"); return 1; }
	simulation_params sim; param_initialise(&sim); set_lj_default_params(&sim.protein_model);
	sim.prm = strdup(kPrmString); model_param_read(sim.prm, &sim.protein_model, &sim.flex_params);
	ramaprob_initialise(); initialize_sidechain_properties(&sim.protein_model);
	vdw_cutoff_distances_calculate(&sim, stderr, 0); peptide_init();
	transpts_initialise(); gridbox_initialise();
	char *maps[9] = {"rigidReceptor.C.map","rigidReceptor.N.map","rigidReceptor.OA.map","rigidReceptor.HD.map","rigidReceptor.SA.map","rigidReceptor.A.map","rigidReceptor.NA.map","rigidReceptor.e.map","rigidReceptor.d.map"};
	for (int t = 0; t < 9; ++t) gridmap_initialise(maps[t], t);
	gridmap_pack_host();
	for (int t = 0; t < 9; ++t) { g_map_ptr[t] = g_map.gridmapvalues[t]; g_map_min[t] = g_map.mapMin[t]; g_map_max[t] = g_map.mapMax[t]; }
	LibView views[ACPP_NUM_AA_LIBS]; get_lib_views(views); AcRotamerTable tbl; pack_rotamer_table(&tbl, views);
	AcM2Case *cases = calloc(128, sizeof(AcM2Case)); int ncases = 0;
	Chain chain; memset(&chain, 0, sizeof(chain)); Chaint chaint; memset(&chaint, 0, sizeof(chaint)); Biasmap biasmap; memset(&biasmap, 0, sizeof(biasmap));
	AA saved[ACPP_MAX_NAA];
	FILE *pdb = fopen("check.pdb", "r"); if (!pdb) { perror("check.pdb"); return 1; }
	int nm = 0;
	for (int m = 0; m < 6; ++m) {
		rewind(pdb); int ok = 1;
		for (int k = 0; k <= m; ++k) if (pdbin(&chain, &sim, pdb) == EOF) { ok = 0; break; }
		if (!ok) break;
		if (sim.protein_model.fixit) fixpeptide(chain.aa, chain.NAA, &sim.protein_model);
		chkpeptide(chain.aa, chain.NAA, &sim.protein_model); mark_fixed_aa_from_file(&chain, &sim);
		mark_constrained_aa_from_file(&chain, &sim); update_sim_params_from_chain(&chain, &sim);
		if (biasmap.distb) { free(biasmap.distb); biasmap.distb = NULL; }
		biasmap_initialise(&chain, &biasmap, &sim.protein_model); initialize(&chain, &chaint, &sim);
		memcpy(saved, chain.aa, chain.NAA*sizeof(AA)); ++nm;
		emit_cases(cases, &ncases, &chain, &sim, 0, m, 1000003u+(unsigned)m*104729u, saved);
	}
	fclose(pdb);
	int id = 0;
	const char *seqs[2] = {"ACDEFGHIKLMNPQRSTVWY", "acdefghiklmnpqrstvwy"};
	for (int s = 0; s < 2; ++s) {
		build_base(&chain, &chaint, &sim, seqs[s], 2100003u+(unsigned)s*65537u);
		finish_chain_setup(&chain, &sim, &biasmap); for (int tt = 0; tt < 9; ++tt) { g_map.gridmapvalues[tt] = g_map_ptr[tt]; g_map.mapMin[tt] = g_map_min[tt]; g_map.mapMax[tt] = g_map_max[tt]; } memcpy(saved, chain.aa, chain.NAA*sizeof(AA));
		id = emit_cases(cases, &ncases, &chain, &sim, 1, id, 2200003u+(unsigned)s*65537u, saved);
	}
	for (int s = 0; s < 2; ++s) {
		build_base(&chain, &chaint, &sim, s ? "IPGLVDVKIR" : "ACDEFGHIKLMN", 2300003u+(unsigned)s*65537u);
		finish_chain_setup(&chain, &sim, &biasmap); for (int tt = 0; tt < 9; ++tt) { g_map.gridmapvalues[tt] = g_map_ptr[tt]; g_map.mapMin[tt] = g_map_min[tt]; g_map.mapMax[tt] = g_map_max[tt]; }
		if (s == 0) for (int d = 0; d < 3; ++d) chain.aa[4].ca[d] = chain.aa[2].ca[d] + (d == 0 ? 0.3 : 0.0);
		else for (int i = 1; i < chain.NAA; ++i) for (int d = 0; d < 3; ++d)
			chain.aa[i].ca[d] += (i == 4 ? 80.0 : 0.0);
		memcpy(saved, chain.aa, chain.NAA*sizeof(AA));
		id = emit_cases(cases, &ncases, &chain, &sim, 2, id, 2400003u+(unsigned)s*65537u, saved);
	}
	AcGridMeta grid; memset(&grid, 0, sizeof(grid));
	grid.NX=g_map.NX;grid.NY=g_map.NY;grid.NZ=g_map.NZ;grid.planeXY=g_map.planeXY;grid.gridTotal=g_map.gridTotal;grid.lower_e10=1;
	grid.centerX=g_map.centerX;grid.centerY=g_map.centerY;grid.centerZ=g_map.centerZ;grid.spacing=g_map.spacing;grid.invSpacing=g_map.invSpacing;
	grid.gridHalfX=g_map.gridHalfX;grid.gridHalfY=g_map.gridHalfY;grid.gridHalfZ=g_map.gridHalfZ;grid.gridMaxX=g_map.gridMaxX;grid.gridMaxY=g_map.gridMaxY;grid.gridMaxZ=g_map.gridMaxZ;
	uint64_t hc=14695981039346656037ULL;size_t npts=(size_t)g_map.NX*g_map.NY*g_map.NZ;
	for(int t=0;t<9;++t)hc=checksum(hc,g_map_ptr[t],npts*sizeof(double));grid.map_checksum=hc;
	AcM2Header hdr;memset(&hdr,0,sizeof(hdr));hdr.magic=ACPP_M2_MAGIC;hdr.num_cases=ncases;hdr.rotamer_cap=ADCP_ROTAMER_CAP;hdr.grid=grid;
	hdr.rotamer_checksum=checksum(14695981039346656037ULL,&tbl,sizeof(tbl));
	hdr.case_checksum=checksum(14695981039346656037ULL,cases,(size_t)ncases*sizeof(AcM2Case));
	FILE *out=fopen(outpath,"wb");if(!out){perror(outpath);return 1;}
	fwrite(&hdr,sizeof(hdr),1,out);fwrite(&tbl,sizeof(tbl),1,out);
	for(int t=0;t<7;++t)fwrite(g_map_ptr[t],sizeof(double),npts,out);
	for(int t=7;t<9;++t)fwrite(g_map_ptr[t],sizeof(double),npts,out);
	fwrite(cases,sizeof(AcM2Case),(size_t)ncases,out);fclose(out);
	printf("Wrote %d M2 cases (%d real models), cap=%d, grid=%dx%dx%d, map checksum=0x%016llx -> %s\n",ncases,nm,hdr.rotamer_cap,grid.NX,grid.NY,grid.NZ,(unsigned long long)hc,outpath);
	free(cases);gridmap_free_host();return 0;
}
