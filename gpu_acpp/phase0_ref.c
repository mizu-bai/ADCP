#define _POSIX_C_SOURCE 200809L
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
#include "acpp_types.h"

/* Satisfy extern symbols normally provided by main.c */
int size = 1;
int rank = 0;

static uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t n)
{
	const uint8_t *p = (const uint8_t *)ptr;
	for (size_t i = 0; i < n; i++) {
		h ^= (uint64_t)p[i];
		h *= 1099511628211ULL;
	}
	return h;
}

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

typedef struct PdbRes {
	char id;
	int has_n, has_ca, has_cb;
	double n[3], ca[3], cb[3];
	int n_heavy;
	double heavy[16][3];
} PdbRes;

typedef struct PdbModel {
	int nres;
	PdbRes res[32];
} PdbModel;

static char resname3_to_1(const char *r3)
{
	if (strncmp(r3, "ARG", 3) == 0) return 'R';
	if (strncmp(r3, "ASN", 3) == 0) return 'N';
	if (strncmp(r3, "ASP", 3) == 0) return 'D';
	if (strncmp(r3, "CYS", 3) == 0) return 'C';
	if (strncmp(r3, "GLN", 3) == 0) return 'Q';
	if (strncmp(r3, "GLU", 3) == 0) return 'E';
	if (strncmp(r3, "HIS", 3) == 0) return 'H';
	if (strncmp(r3, "ILE", 3) == 0) return 'I';
	if (strncmp(r3, "LEU", 3) == 0) return 'L';
	if (strncmp(r3, "LYS", 3) == 0) return 'K';
	if (strncmp(r3, "MET", 3) == 0) return 'M';
	if (strncmp(r3, "PHE", 3) == 0) return 'F';
	if (strncmp(r3, "PRO", 3) == 0) return 'P';
	if (strncmp(r3, "SER", 3) == 0) return 'S';
	if (strncmp(r3, "THR", 3) == 0) return 'T';
	if (strncmp(r3, "TRP", 3) == 0) return 'W';
	if (strncmp(r3, "TYR", 3) == 0) return 'Y';
	if (strncmp(r3, "VAL", 3) == 0) return 'V';
	if (strncmp(r3, "ALA", 3) == 0) return 'A';
	if (strncmp(r3, "GLY", 3) == 0) return 'G';
	return '?';
}

static int parse_pdb_models(const char *path, PdbModel *models, int max_models)
{
	FILE *fp = fopen(path, "r");
	if (!fp) {
		perror(path);
		return 0;
	}
	char line[256];
	int nm = 0;
	int in_model = 0;
	while (fgets(line, sizeof(line), fp)) {
		if (strncmp(line, "MODEL", 5) == 0) {
			if (nm >= max_models) break;
			memset(&models[nm], 0, sizeof(PdbModel));
			in_model = 1;
		} else if (strncmp(line, "ENDMDL", 6) == 0) {
			if (in_model) {
				nm++;
				in_model = 0;
			}
		} else if (in_model && strncmp(line, "ATOM", 4) == 0) {
			char aname[8] = {0}, rname[8] = {0};
			int resseq = 0;
			double x = 0.0, y = 0.0, z = 0.0;
			if (sscanf(line + 12, "%4s %3s %*c %d %lf %lf %lf",
			           aname, rname, &resseq, &x, &y, &z) < 6) {
				continue;
			}
			if (resseq < 1 || resseq > 32) continue;
			PdbModel *m = &models[nm];
			if (resseq > m->nres) m->nres = resseq;
			PdbRes *r = &m->res[resseq - 1];
			r->id = resname3_to_1(rname);
			if (strcmp(aname, "N") == 0) {
				r->has_n = 1; r->n[0] = x; r->n[1] = y; r->n[2] = z;
			} else if (strcmp(aname, "CA") == 0) {
				r->has_ca = 1; r->ca[0] = x; r->ca[1] = y; r->ca[2] = z;
			} else if (strcmp(aname, "CB") == 0) {
				r->has_cb = 1; r->cb[0] = x; r->cb[1] = y; r->cb[2] = z;
			}
			if (aname[0] != 'H' && r->n_heavy < 16) {
				r->heavy[r->n_heavy][0] = x;
				r->heavy[r->n_heavy][1] = y;
				r->heavy[r->n_heavy][2] = z;
				r->n_heavy++;
			}
		}
	}
	fclose(fp);
	return nm;
}

static void run_and_record_task(AcSideChainTask *task,
                                AcSideChainResult *res,
                                const LibView views[ACPP_NUM_AA_LIBS],
                                unsigned int seed)
{
	const LibView *lv = &views[task->aa_lib];
	const int nbRot = lv->nbRot;
	const int nbAtoms = lv->nbAtoms;

	/* Pass 1: record the exact rand() draws scoreSideChainNoClash will consume. */
	srand(seed);
	memset(task->pert_rand, 0, sizeof(task->pert_rand));
	memset(task->n_eval_rots, 0, sizeof(task->n_eval_rots));
	memset(task->rot_indices, 0, sizeof(task->rot_indices));

	for (int p = 0; p < task->num_rand; p++) {
		if (p != 0) {
			task->pert_rand[(p - 1) * 3 + 0] = 0.5 * rand() / (double)RAND_MAX;
			task->pert_rand[(p - 1) * 3 + 1] = 0.5 * rand() / (double)RAND_MAX;
			task->pert_rand[(p - 1) * 3 + 2] = 0.5 * rand() / (double)RAND_MAX;
		}
		int n_eval = 0;
#if defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
		int rotCount = 0;
#endif
		for (int i = 0; i < nbRot; i++) {
#if defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
			if (nbRot > ADCP_ROTAMER_CAP) {
				i = rand() % nbRot;
				rotCount++;
				if (rotCount > ADCP_ROTAMER_CAP)
					break;
			}
#endif
			task->rot_indices[p][n_eval++] = i;
		}
		task->n_eval_rots[p] = n_eval;
	}
	int sentinel_pass1 = rand();

	/* Pass 2: call the real CPU scoreSideChainNoClash with the exact same seed. */
	AA a;
	memset(&a, 0, sizeof(a));
	a.id = task->aa_id;
	a.num = 2;
	for (int d = 0; d < 3; d++) {
		a.n[d] = task->n[d];
		a.ca[d] = task->ca[d];
		a.cb[d] = task->cb[d];
		a.g[d] = -12345.0;
		a.g2[d] = -12345.0;
	}
	a.SCRot = -1;

	double flat_clash[ACPP_MAX_CLASH_ATOMS * 3];
	for (int k = 0; k < task->n_clash_atoms; k++) {
		flat_clash[3 * k + 0] = task->clash_coords[k][0];
		flat_clash[3 * k + 1] = task->clash_coords[k][1];
		flat_clash[3 * k + 2] = task->clash_coords[k][2];
	}

	Chain dummy_chain;
	memset(&dummy_chain, 0, sizeof(dummy_chain));

	srand(seed);
	double score = scoreSideChainNoClash(
		nbRot, nbAtoms, lv->charges, lv->atypes, lv->coords,
		&a, flat_clash, task->n_clash_atoms * 3, task->num_rand, &dummy_chain);
	int sentinel_pass2 = rand();

	if (sentinel_pass1 != sentinel_pass2) {
		fprintf(stderr, "FATAL: RNG stream desync for AA=%c nbRot=%d numRand=%d (%d != %d)\n",
		        task->aa_id, nbRot, task->num_rand, sentinel_pass1, sentinel_pass2);
		exit(3);
	}

	memset(res, 0, sizeof(*res));
	res->best_score = score;
	res->best_rot = a.SCRot;
	for (int d = 0; d < 3; d++) {
		res->g[d] = a.g[d];
		res->g2[d] = a.g2[d];
	}
	res->has_g2 = (task->aa_id == 'I' || task->aa_id == 'T' || task->aa_id == 'V') ? 1 : 0;
}

int main(int argc, char **argv)
{
	const char *testdir = (argc > 1) ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const char *outpath = (argc > 2) ? argv[2] : "/tmp/phase0_cases.bin";

	if (chdir(testdir) != 0) {
		perror("chdir");
		return 1;
	}

	gridbox_initialise();
	/* Load all 9 distinct real affinity maps so all 18 canonical AAs use real channels. */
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

	AcGridMeta meta;
	memset(&meta, 0, sizeof(meta));
	meta.NX = g_map.NX;
	meta.NY = g_map.NY;
	meta.NZ = g_map.NZ;
	meta.planeXY = g_map.planeXY;
	meta.gridTotal = g_map.gridTotal;
#ifdef ADCP_LOWER_E10
	meta.lower_e10 = 1;
#else
	meta.lower_e10 = 0;
#endif
	meta.centerX = g_map.centerX;
	meta.centerY = g_map.centerY;
	meta.centerZ = g_map.centerZ;
	meta.spacing = g_map.spacing;
	meta.invSpacing = g_map.invSpacing;
	meta.gridHalfX = g_map.gridHalfX;
	meta.gridHalfY = g_map.gridHalfY;
	meta.gridHalfZ = g_map.gridHalfZ;
	meta.gridMaxX = g_map.gridMaxX;
	meta.gridMaxY = g_map.gridMaxY;
	meta.gridMaxZ = g_map.gridMaxZ;

	uint64_t h = 14695981039346656037ULL;
	size_t npts = (size_t)g_map.NX * (size_t)g_map.NY * (size_t)g_map.NZ;
	for (int t = 0; t < 9; t++) {
		h = fnv1a_bytes(h, g_map.gridmapvalues[t], npts * sizeof(double));
	}
	meta.map_checksum = h;

	LibView views[ACPP_NUM_AA_LIBS];
	get_lib_views(views);
	AcRotamerTable tbl;
	pack_rotamer_table(&tbl, views);

	PdbModel models[64];
	int nmodels = parse_pdb_models("check.pdb", models, 64);
	if (nmodels <= 0) {
		fprintf(stderr, "FATAL: failed to parse models from check.pdb\n");
		return 1;
	}

	const int MAX_TASKS = 2048;
	AcSideChainTask *tasks = (AcSideChainTask *)calloc((size_t)MAX_TASKS, sizeof(AcSideChainTask));
	AcSideChainResult *results = (AcSideChainResult *)calloc((size_t)MAX_TASKS, sizeof(AcSideChainResult));
	if (!tasks || !results) {
		fprintf(stderr, "OOM\n");
		return 1;
	}
	int ntasks = 0;

	/* Suite 0: Real 3NJG pocket poses across all 38 models (numRand=1 and 3). */
	for (int m = 0; m < nmodels && ntasks < MAX_TASKS - 256; m++) {
		for (int ri = 0; ri < models[m].nres; ri++) {
			PdbRes *r = &models[m].res[ri];
			int lib = acpp_aa_id_to_lib(r->id);
			if (lib < 0 || !r->has_n || !r->has_ca || !r->has_cb) continue;

			for (int nr_idx = 0; nr_idx < 2; nr_idx++) {
				AcSideChainTask *tk = &tasks[ntasks];
				memset(tk, 0, sizeof(*tk));
				tk->aa_lib = lib;
				tk->aa_id = r->id;
				tk->num_rand = (nr_idx == 0) ? 1 : 3;
				tk->task_tag = 0;
				memcpy(tk->n, r->n, sizeof(tk->n));
				memcpy(tk->ca, r->ca, sizeof(tk->ca));
				memcpy(tk->cb, r->cb, sizeof(tk->cb));

				int nc = 0;
				for (int o = 0; o < models[m].nres; o++) {
					if (o == ri) continue;
					for (int a = 0; a < models[m].res[o].n_heavy && nc < ACPP_MAX_CLASH_ATOMS; a++) {
						memcpy(tk->clash_coords[nc], models[m].res[o].heavy[a], 3 * sizeof(double));
						nc++;
					}
				}
				tk->n_clash_atoms = nc;
				run_and_record_task(tk, &results[ntasks], views, 1000003u + (unsigned)ntasks * 7919u);
				ntasks++;
			}
		}
	}

	/* Suite 1: All 18 canonical AAs on 4 real 3NJG pocket frames (numRand=1 and 3). */
	int frame_models[4] = {0, 9, 19, 30};
	for (int f = 0; f < 4; f++) {
		int fm = frame_models[f] < nmodels ? frame_models[f] : 0;
		PdbRes *anchor = &models[fm].res[2]; /* ILE 3 in pocket */
		for (int lib = 0; lib < ACPP_NUM_AA_LIBS; lib++) {
			for (int nr_idx = 0; nr_idx < 2; nr_idx++) {
				AcSideChainTask *tk = &tasks[ntasks];
				memset(tk, 0, sizeof(*tk));
				tk->aa_lib = lib;
				tk->aa_id = acpp_lib_to_aa_id(lib);
				tk->num_rand = (nr_idx == 0) ? 1 : 3;
				tk->task_tag = 1;
				memcpy(tk->n, anchor->n, sizeof(tk->n));
				memcpy(tk->ca, anchor->ca, sizeof(tk->ca));
				memcpy(tk->cb, anchor->cb, sizeof(tk->cb));
				int nc = 0;
				for (int o = 0; o < models[fm].nres; o++) {
					if (o == 2) continue;
					for (int a = 0; a < models[fm].res[o].n_heavy && nc < ACPP_MAX_CLASH_ATOMS; a++) {
						memcpy(tk->clash_coords[nc], models[fm].res[o].heavy[a], 3 * sizeof(double));
						nc++;
					}
				}
				tk->n_clash_atoms = nc;
				run_and_record_task(tk, &results[ntasks], views, 2000003u + (unsigned)ntasks * 7919u);
				ntasks++;
			}
		}
	}

	/* Suite 2: Adversarial tight-clash and near-CLASH_R2-cutoff (2.2 A) cases. */
	int clash_libs[8] = {ACPP_AA_ARG, ACPP_AA_ILE, ACPP_AA_TRP, ACPP_AA_TYR,
	                     ACPP_AA_LYS, ACPP_AA_SER, ACPP_AA_THR, ACPP_AA_VAL};
	for (int ci = 0; ci < 8; ci++) {
		int lib = clash_libs[ci];
		PdbRes *anchor = &models[0].res[2];
		for (int mode = 0; mode < 4; mode++) {
			AcSideChainTask *tk = &tasks[ntasks];
			memset(tk, 0, sizeof(*tk));
			tk->aa_lib = lib;
			tk->aa_id = acpp_lib_to_aa_id(lib);
			tk->num_rand = (mode % 2 == 0) ? 1 : 3;
			tk->task_tag = 2;
			memcpy(tk->n, anchor->n, sizeof(tk->n));
			memcpy(tk->ca, anchor->ca, sizeof(tk->ca));
			memcpy(tk->cb, anchor->cb, sizeof(tk->cb));
			int nc = 0;
			/* Dense cage of clash spheres around CB + boundary offsets near 2.20 A */
			double offs[4] = {1.2, 2.199, 2.201, 2.5};
			double r = offs[mode];
			for (int dx = -1; dx <= 1; dx++) {
				for (int dy = -1; dy <= 1; dy++) {
					for (int dz = -1; dz <= 1; dz++) {
						if (dx == 0 && dy == 0 && dz == 0) continue;
						double norm = sqrt((double)(dx * dx + dy * dy + dz * dz));
						tk->clash_coords[nc][0] = anchor->cb[0] + r * dx / norm;
						tk->clash_coords[nc][1] = anchor->cb[1] + r * dy / norm;
						tk->clash_coords[nc][2] = anchor->cb[2] + r * dz / norm;
						nc++;
					}
				}
			}
			tk->n_clash_atoms = nc;
			run_and_record_task(tk, &results[ntasks], views, 3000003u + (unsigned)ntasks * 7919u);
			ntasks++;
		}
	}

	/* Suite 3: Out-of-box (partial edge + far OOB) cases. */
	double oob_shifts[4][3] = {
		{10.5, 0.0, 0.0},      /* near +X boundary */
		{-11.0, 12.5, 0.0},    /* outside -X, +Y */
		{0.0, 0.0, -14.0},     /* outside -Z */
		{80.0, -90.0, 100.0}   /* deep OOB -> hits 10000 cap / >90000 */
	};
	int oob_libs[6] = {ACPP_AA_ARG, ACPP_AA_GLN, ACPP_AA_ILE, ACPP_AA_PHE, ACPP_AA_SER, ACPP_AA_VAL};
	for (int s = 0; s < 4; s++) {
		for (int oi = 0; oi < 6; oi++) {
			int lib = oob_libs[oi];
			PdbRes *anchor = &models[0].res[2];
			AcSideChainTask *tk = &tasks[ntasks];
			memset(tk, 0, sizeof(*tk));
			tk->aa_lib = lib;
			tk->aa_id = acpp_lib_to_aa_id(lib);
			tk->num_rand = (s % 2 == 0) ? 1 : 3;
			tk->task_tag = 3;
			for (int d = 0; d < 3; d++) {
				tk->n[d] = anchor->n[d] + oob_shifts[s][d];
				tk->ca[d] = anchor->ca[d] + oob_shifts[s][d];
				tk->cb[d] = anchor->cb[d] + oob_shifts[s][d];
			}
			tk->n_clash_atoms = 0;
			run_and_record_task(tk, &results[ntasks], views, 4000003u + (unsigned)ntasks * 7919u);
			ntasks++;
		}
	}

	FILE *out = fopen(outpath, "wb");
	if (!out) {
		perror(outpath);
		return 1;
	}
	AcPhase0Header hdr;
	hdr.magic = ACPP_PHASE0_MAGIC;
	hdr.num_tasks = ntasks;
#if defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
	hdr.rotamer_cap = ADCP_ROTAMER_CAP;
#else
	hdr.rotamer_cap = 0;
#endif
	hdr._pad = 0;

	fwrite(&hdr, sizeof(hdr), 1, out);
	fwrite(&meta, sizeof(meta), 1, out);
	fwrite(&tbl, sizeof(tbl), 1, out);
	fwrite(tasks, sizeof(AcSideChainTask), (size_t)ntasks, out);
	fwrite(results, sizeof(AcSideChainResult), (size_t)ntasks, out);
	fclose(out);

	printf("Wrote %d reference tasks (rotamer_cap=%d, models=%d, grid=%dx%dx%d, checksum=0x%016llx) -> %s\n",
	       ntasks, hdr.rotamer_cap, nmodels, meta.NX, meta.NY, meta.NZ,
	       (unsigned long long)meta.map_checksum, outpath);

	free(tasks);
	free(results);
	gridmap_free_host();
	return 0;
}
