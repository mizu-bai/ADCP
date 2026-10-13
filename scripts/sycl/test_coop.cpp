/* test_coop.cpp -- bit-for-bit comparison of the cooperative single-residue
 * search (sycl_score_rotamers_coop) against the flat two-kernel path
 * (sycl_score_rotamers + the host's summation and winner selection).
 *
 * This is the gate for stage 3a.  The cooperative kernel moves three things
 * that used to happen elsewhere -- the transform matrix (it was built on the
 * host), the per-rotamer summation (it was a second kernel) and the argmin
 * (it was a host loop) -- so "it looks right" is not a test.  Every one of
 * those is compared as a bit pattern, per perturbation, over every library in
 * canonicalAA.h with random backbone, random setCoords and random draws.
 *
 * The host matrix code below is transcribed from scoreSideChainNoClash()
 * (energy.c:700).  It is deliberately a copy: the point is to compare the
 * device's own matrix against the one the engine builds, and a shared helper
 * would hide exactly the difference being looked for.  The engine as a whole
 * is checked by a full run, not by this file.
 *
 * usage: adcp_cooptest [trials]        (default 20 per library and numRand)
 */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>

#include "vec3.h"
#include "rotation.h"
#include "params.h"
#include "error.h"	/* peptide.h's copybetween() calls stop() */
#include "peptide.h"
#include "canonicalAA.h"
#include "sycl_score.h"

/* --- copies of the two tiny vector helpers (energy.c, host build) -------- */

static void vectorProduct(float *a, float *b, float *c)
{
	c[0] = a[1] * b[2] - a[2] * b[1];
	c[1] = a[2] * b[0] - a[0] * b[2];
	c[2] = a[0] * b[1] - a[1] * b[0];
}

static void normalizedVector(float *a, float *b, float *v)
{
	int i;
	float n;

	for (i = 0; i < 3; i++)
		v[i] = b[i] - a[i];
	n = 1. / sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	for (i = 0; i < 3; i++)
		v[i] = v[i] * n;
}

/* scoreSideChainNoClash()'s matrix, verbatim: double n, double randx. */
static void host_mat_noclash(const AA *a, const double *rnd, float mat[3][4])
{
	int i;
	double n;
	float N[3]  = {a->n[0], a->n[1], a->n[2]};
	float CA[3] = {a->ca[0], a->ca[1], a->ca[2]};
	float CB[3] = {a->cb[0], a->cb[1], a->cb[2]};
	float v1[3], v2[3], v3[3];

	if (rnd != NULL) {
		double randx = rnd[0], randy = rnd[1], randz = rnd[2];
		N[0] = a->n[0] + randx - 0.25;
		N[1] = a->n[1] + randy - 0.25;
		N[2] = a->n[2] + randz - 0.25;
	}
	normalizedVector(N, CA, v1);
	normalizedVector(CA, CB, v3);
	vectorProduct(v3, v1, v2);
	n = 1. / sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
	for (i = 0; i < 3; i++)
		v2[i] = v2[i] * n;
	vectorProduct(v1, v2, v3);
	n = 1. / sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
	for (i = 0; i < 3; i++)
		v3[i] = v3[i] * n;
	for (i = 0; i < 3; i++) {
		mat[i][0] = v1[i];
		mat[i][1] = v2[i];
		mat[i][2] = v3[i];
		mat[i][3] = CA[i];
	}
}

/* scoreSideChain()'s matrix, verbatim: float n, float randx. */
static void host_mat_plain(const AA *a, const double *rnd, float mat[3][4])
{
	int i;
	float n;
	float N[3]  = {a->n[0], a->n[1], a->n[2]};
	float CA[3] = {a->ca[0], a->ca[1], a->ca[2]};
	float CB[3] = {a->cb[0], a->cb[1], a->cb[2]};
	float v1[3], v2[3], v3[3];

	if (rnd != NULL) {
		float randx = 0.5 * rand() / (double)RAND_MAX;
		float randy = 0.5 * rand() / (double)RAND_MAX;
		float randz = 0.5 * rand() / (double)RAND_MAX;
		N[0] = a->n[0] + randx - 0.25;
		N[1] = a->n[1] + randy - 0.25;
		N[2] = a->n[2] + randz - 0.25;
	}
	normalizedVector(N, CA, v1);
	normalizedVector(CA, CB, v3);
	vectorProduct(v3, v1, v2);
	n = 1. / sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
	for (i = 0; i < 3; i++)
		v2[i] = v2[i] * n;
	vectorProduct(v1, v2, v3);
	n = 1. / sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
	for (i = 0; i < 3; i++)
		v3[i] = v3[i] * n;
	for (i = 0; i < 3; i++) {
		mat[i][0] = v1[i];
		mat[i][1] = v2[i];
		mat[i][2] = v3[i];
		mat[i][3] = CA[i];
	}
}

/* the a->g / a->g2 switch of scoreSideChainNoClash() */
static void host_set_gamma(AA *a, const float *tc, int nbAtoms, int rot, int plain)
{
	const float *t0 = tc + ((size_t)rot * nbAtoms + 0) * 3;
	const float *t1 = tc + ((size_t)rot * nbAtoms + 1) * 3;
	const float *t2 = tc + ((size_t)rot * nbAtoms + 2) * 3;

	if (plain) {
		switch (a->id) {
		case 'I':
			a->g[0] = (t0[0] + t1[0]) / 2;
			a->g[1] = (t0[1] + t1[1]) / 2;
			a->g[2] = (t0[2] + t1[2]) / 2;
			a->g2[0] = t2[0]; a->g2[1] = t2[1]; a->g2[2] = t2[2];
			break;
		case 'S':
		case 'P':
		default:
			a->g[0] = t0[0]; a->g[1] = t0[1]; a->g[2] = t0[2];
			break;
		}
		return;
	}
	switch (a->id) {
	case 'I':
		a->g[0] = (t0[0] + t1[0]) / 2;
		a->g[1] = (t0[1] + t1[1]) / 2;
		a->g[2] = (t0[2] + t1[2]) / 2;
		a->g2[0] = t2[0]; a->g2[1] = t2[1]; a->g2[2] = t2[2];
		break;
	case 'S':
	case 'P':
		a->g[0] = t0[0]; a->g[1] = t0[1]; a->g[2] = t0[2];
		break;
	case 'T':
	case 'V':
		a->g[0] = t1[0]; a->g[1] = t1[1]; a->g[2] = t1[2];
		a->g2[0] = t0[0]; a->g2[1] = t0[1]; a->g2[2] = t0[2];
		break;
	default:
		a->g[0] = t0[0]; a->g[1] = t0[1]; a->g[2] = t0[2];
		break;
	}
}

/* --- the libraries, as the engine's switch sees them -------------------- */

struct TLib {
	char aa;
	int nbRot, nbAtoms;
	const double *coords;
	const int *atypes;
	const double *charges;
	int plain;	/* scoreSideChain() rather than scoreSideChainNoClash() */
};

static const TLib LIBS[] = {
	{'I',  9,  3, &ILE.coords[0][0][0], ILE.atypes, ILE.charges, 0},
	{'L',  9,  3, &LEU.coords[0][0][0], LEU.atypes, LEU.charges, 0},
	{'V',  3,  2, &VAL.coords[0][0][0], VAL.atypes, VAL.charges, 0},
	{'F',  6,  6, &PHE.coords[0][0][0], PHE.atypes, PHE.charges, 0},
	{'W',  9, 10, &TRP.coords[0][0][0], TRP.atypes, TRP.charges, 0},
	{'Y',  6,  8, &TYR.coords[0][0][0], TYR.atypes, TYR.charges, 0},
	{'D',  9,  3, &ASP.coords[0][0][0], ASP.atypes, ASP.charges, 0},
	{'E', 27,  4, &GLU.coords[0][0][0], GLU.atypes, GLU.charges, 0},
	{'R', 81, 11, &ARG.coords[0][0][0], ARG.atypes, ARG.charges, 0},
	{'H',  9,  5, &HIS.coords[0][0][0], HIS.atypes, HIS.charges, 0},
	{'K', 81,  7, &LYS.coords[0][0][0], LYS.atypes, LYS.charges, 0},
	{'S',  3,  2, &SER.coords[0][0][0], SER.atypes, SER.charges, 0},
	{'T',  3,  3, &THR.coords[0][0][0], THR.atypes, THR.charges, 0},
	{'M', 27,  3, &MET.coords[0][0][0], MET.atypes, MET.charges, 0},
	{'N', 18,  5, &ASN.coords[0][0][0], ASN.atypes, ASN.charges, 0},
	{'Q', 36,  6, &GLN.coords[0][0][0], GLN.atypes, GLN.charges, 0},
	{'P',  2,  2, &PRO.coords[0][0][0], PRO.atypes, PRO.charges, 1},
};

#define NLIB ((int)(sizeof(LIBS) / sizeof(LIBS[0])))
#define MAXROT 81
#define MAXATOMS 11
#define MAXIND 39	/* setCoords doubles, a multiple of 3 */

static double frand(double lo, double hi)
{
	return lo + (hi - lo) * (rand() / (double)RAND_MAX);
}

#include <chrono>

/* Time one cooperative call against the flat pair of kernels doing the same
   work, per library and per setCoords length.  The point is not a benchmark of
   the engine but of the shape: how much does confining one residue's search to
   a single work group cost, and how much of that is the clash scan. */
static void time_mode(int reps, int mapN)
{
	AA A;

	/* The engine's nine maps are 17.3 MB together, ~1.9 MB each; the default
	   test maps are 125 KB each, which makes the tile reads look far cheaper
	   than they are in a docking run.  A mapN of 64 is 2 MB each. */
	if (mapN > 0) {
		double *m[9];
		int n3 = mapN * mapN * mapN;
		for (int t = 0; t < 9; t++) {
			m[t] = (double *)malloc((size_t)n3 * sizeof(double));
			for (int i2 = 0; i2 < n3; i2++)
				m[t][i2] = frand(-1.0, 1.0);
		}
		sycl_maps_upload(m, mapN, mapN, mapN, 0.0, 0.0, 0.0, 1.0);
	}
	double setc[MAXIND];
	double rnd[6] = {0, 0, 0, 0, 0, 0};
	int ind;

	for (ind = 0; ind <= MAXIND - 3; ind += 21) {  /* multiples of 3, in range */
		printf("ind=%2d  ", ind);
		for (int li = 0; li < NLIB; li++) {
			const TLib *L = &LIBS[li];
			const int np = L->nbRot * L->nbAtoms;
			float *tc = (float *)malloc((size_t)np * 3 * sizeof(float));
			float *sc = (float *)malloc((size_t)L->nbRot * sizeof(float));
			float *ct = (float *)malloc((size_t)L->nbRot * 3 * sizeof(float));
			AA Ab;
			double best;
			int i, p;

			memset(&A, 0, sizeof(A));
			A.id = L->aa;
			A.num = 3;
			A.chainid = 1;
			for (p = 0; p < 3; p++) {
				/* near the box centre for whatever size the maps are */
				A.n[p] = 1.0 + p;
				A.ca[p] = 3.0 + p;
				A.cb[p] = 5.0 + p;
			}
			for (i = 0; i < ind; i++)
				setc[i] = 0.1 * i;
			Ab = A;

			/* warm up both paths; the cooperative call is timed without the
			   dump buffers, which want numRand times the space */
			sycl_score_rotamers_coop(L->nbRot, L->nbAtoms, L->coords, L->atypes, L->charges,
						 &Ab, 3, setc, ind, rnd, !L->plain, &best,
						 NULL, NULL, NULL);
			{
				float mat[3][4];
				host_mat_noclash(&A, rnd, mat);
				sycl_score_rotamers(L->nbRot, L->nbAtoms, L->coords, L->atypes, L->charges,
						    (const float (*)[4])mat, setc, ind, tc, sc, ct);
			}

			auto t0 = std::chrono::steady_clock::now();
			for (i = 0; i < reps; i++)
				sycl_score_rotamers_coop(L->nbRot, L->nbAtoms, L->coords, L->atypes,
							 L->charges, &Ab, 3, setc, ind, rnd, !L->plain,
							 &best, NULL, NULL, NULL);
			auto t1 = std::chrono::steady_clock::now();
			for (i = 0; i < reps; i++) {
				float mat[3][4];
				host_mat_noclash(&A, rnd, mat);
				sycl_score_rotamers(L->nbRot, L->nbAtoms, L->coords, L->atypes, L->charges,
						    (const float (*)[4])mat, setc, ind, tc, sc, ct);
			}
			auto t2 = std::chrono::steady_clock::now();
			double us_coop = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
			double us_flat = std::chrono::duration<double, std::micro>(t2 - t1).count() / reps;
			printf("%c:%4.0f/%4.0f ", L->aa, us_coop, us_flat);
			free(tc); free(sc); free(ct);
		}
		printf("\n   (cooperative us / flat us per residue, numRand=3)\n");
	}
}

int main(int argc, char **argv)
{
	const int trials = (argc > 1) ? atoi(argv[1]) : 20;
	const int trace = getenv("COOP_TRACE") != NULL;
	const int skip_b = getenv("COOP_SKIP_COOP") != NULL;
	const int skip_a = getenv("COOP_SKIP_FLAT") != NULL;
	const int N = 25;	/* synthetic grid, 25^3, spacing 1, centred on 0 */
	int NX = N, NY = N, NZ = N;
	double *maps[9];

	for (int t = 0; t < 9; t++) {
		maps[t] = (double *)malloc((size_t)NX * NY * NZ * sizeof(double));
		for (int i = 0; i < NX * NY * NZ; i++)
			maps[t][i] = frand(-1.0, 1.0);
	}
	sycl_maps_upload(maps, NX, NY, NZ, 0.0, 0.0, 0.0, 1.0);

	if (argc > 2 && strcmp(argv[2], "time") == 0) {
		time_mode(trials > 10 ? trials : 200, (argc > 3) ? atoi(argv[3]) : 0);
		return 0;
	}

	srand(20241014);

	float *tc_a = (float *)malloc((size_t)MAXROT * MAXATOMS * 3 * 3 * sizeof(float));
	float *tc_b = (float *)malloc((size_t)MAXROT * MAXATOMS * 3 * 3 * sizeof(float));
	float *sc_a = (float *)malloc((size_t)MAXROT * 3 * sizeof(float));
	float *sc_b = (float *)malloc((size_t)MAXROT * 3 * sizeof(float));
	float *ct_a = (float *)malloc((size_t)MAXROT * 3 * sizeof(float));
	float *ct_b = (float *)malloc((size_t)MAXROT * 3 * sizeof(float));
	double setc[MAXIND];
	double rnd[6];

	int cases = 0, bad = 0, bad_tc = 0, bad_sc = 0, bad_best = 0, bad_rot = 0, bad_g = 0, bad_ctr = 0;
	double worst = 0.0;

	for (int li = 0; li < NLIB; li++) {
		const TLib *L = &LIBS[li];
		const int np = L->nbRot * L->nbAtoms;

		for (int numRand = 1; numRand <= (L->plain ? 1 : 3); numRand += 2) {
			for (int tr = 0; tr < trials; tr++) {
				AA A, Aa, Ab;
				int ind = 3 * (rand() % (MAXIND / 3 + 1));
				int i, p, k;

				memset(&A, 0, sizeof(A));
				A.id = L->aa;
				A.num = 1 + rand() % 7;
				A.chainid = 1;
				A.etc = 0;
				A.SCRot = rand() % L->nbRot;
				for (k = 0; k < 3; k++) {
					A.n[k]  = frand(-8.0, 8.0);
					A.ca[k] = frand(-8.0, 8.0);
					A.cb[k] = frand(-8.0, 8.0);
					A.c[k]  = frand(-8.0, 8.0);
					A.o[k]  = frand(-8.0, 8.0);
					A.h[k]  = frand(-8.0, 8.0);
					A.g[k]  = frand(-8.0, 8.0);
					A.g2[k] = frand(-8.0, 8.0);
				}
				/* keep the two frame axes non-degenerate */
				A.ca[0] += (A.ca[0] >= A.n[0]) ? 1.0 : -1.0;
				A.cb[1] += (A.cb[1] >= A.ca[1]) ? 1.0 : -1.0;

				for (i = 0; i < ind; i += 3) {
					setc[i]     = frand(-8.0, 8.0);
					setc[i + 1] = frand(-8.0, 8.0);
					setc[i + 2] = frand(-8.0, 8.0);
				}
				/* scoreSideChain() has no clash term and the engine never hands it
				   a setCoords; the flat kernel always adds one, so the plain
				   variant is compared with an empty set. */
				if (L->plain)
					ind = 0;
				for (i = 0; i < 3 * (numRand - 1); i++)
					rnd[i] = frand(0.0, 0.5);

				Aa = A;
				Ab = A;
				if (trace)
					fprintf(stderr, "[%c numRand=%d trial=%d ind=%d] A...\n", L->aa, numRand, tr, ind);

				/* ---- path A: the flat two-kernel path + the host loop -- */
				double bestA = 99999.0;
				if (skip_a) bestA = 0.0;
				int rotA = Aa.SCRot;
				for (int pert = 0; !skip_a && pert < numRand; pert++) {
					float mat[3][4];
					if (L->plain)
						host_mat_plain(&Aa, pert == 0 ? NULL : rnd + 3 * (pert - 1), mat);
					else
						host_mat_noclash(&Aa, pert == 0 ? NULL : rnd + 3 * (pert - 1), mat);

					sycl_score_rotamers(L->nbRot, L->nbAtoms, L->coords, L->atypes, L->charges,
							    (const float (*)[4])mat, setc, ind,
							    tc_a + (size_t)pert * np * 3,
							    sc_a + (size_t)pert * L->nbRot,
							    ct_a);
					for (i = 0; i < L->nbRot; i++) {
						double score = sc_a[(size_t)pert * L->nbRot + i];
						if (score < bestA) {
							bestA = score;
							rotA = i;
						}
					}
				}
				if (L->plain) {
					Aa.SCRot = rotA;
					host_set_gamma(&Aa, tc_a + (size_t)(numRand - 1) * np * 3,
						       L->nbAtoms, rotA, 1);
				} else if (bestA > 90000.0) {
					bestA = 10.0;
				} else {
					Aa.SCRot = rotA;
					host_set_gamma(&Aa, tc_a + (size_t)(numRand - 1) * np * 3,
						       L->nbAtoms, rotA, 0);
				}

				if (trace) fprintf(stderr, "  A done (bestA=%.9g rotA=%d)\n", bestA, rotA);
				/* ---- path B: one cooperative launch ------------------- */
				double bestB = 0.0;
				if (skip_b) {
					bestB = bestA;
					Ab = Aa;
				} else {
					if (!sycl_score_rotamers_coop(L->nbRot, L->nbAtoms, L->coords,
								      L->atypes, L->charges, &Ab, numRand,
								      setc, ind, rnd, !L->plain, &bestB,
								      tc_b, sc_b, ct_b)) {
						printf("SKIP %c: device path declined\n", L->aa);
						continue;
					}
					if (trace) fprintf(stderr, "  B done (bestB=%.9g)\n", bestB);
				}

				cases++;
				int this_bad = 0;
				for (p = 0; p < numRand * np * 3; p++) {
					if (memcmp(&tc_b[p], &tc_a[p], sizeof(float)) != 0) {
						bad_tc++;
						this_bad = 1;
						break;
					}
				}
				for (p = 0; p < numRand * L->nbRot; p++) {
					if (memcmp(&sc_b[p], &sc_a[p], sizeof(float)) != 0) {
						bad_sc++;
						this_bad = 1;
						double d = fabs((double)sc_a[p] - (double)sc_b[p]);
						if (d > worst) worst = d;
						break;
					}
				}
				for (p = 0; p < L->nbRot * 3; p++) {
					if (memcmp(&ct_b[p], &ct_a[p], sizeof(float)) != 0) {
						bad_ctr++;
						this_bad = 1;
						break;
					}
				}
				if (memcmp(&bestA, &bestB, sizeof(double)) != 0) {
					bad_best++;
					this_bad = 1;
				}
				if (Aa.SCRot != Ab.SCRot) {
					bad_rot++;
					this_bad = 1;
				}
				if (memcmp(Aa.g, Ab.g, sizeof(Aa.g)) != 0 ||
				    memcmp(Aa.g2, Ab.g2, sizeof(Aa.g2)) != 0) {
					bad_g++;
					this_bad = 1;
				}
				bad += this_bad;

				if (this_bad) {
					printf("FAIL %c numRand=%d ind=%d trial=%d: tc=%d sc=%d ctr=%d best=%d rot=%d g=%d\n",
					       L->aa, numRand, ind, tr,
					       memcmp(tc_a, tc_b, (size_t)numRand * np * 3 * sizeof(float)) != 0,
					       memcmp(sc_a, sc_b, (size_t)numRand * L->nbRot * sizeof(float)) != 0,
					       memcmp(ct_a, ct_b, (size_t)L->nbRot * 3 * sizeof(float)) != 0,
					       memcmp(&bestA, &bestB, sizeof(double)) != 0,
					       Aa.SCRot != Ab.SCRot,
					       memcmp(Aa.g, Ab.g, sizeof(Aa.g)) != 0 ||
					       memcmp(Aa.g2, Ab.g2, sizeof(Aa.g2)) != 0);
					printf("   bestA=%.17g bestB=%.17g rotA=%d rotB=%d\n",
					       bestA, bestB, Aa.SCRot, Ab.SCRot);
				}
			}
		}
	}

	printf("coop test: %d cases, %d mismatched (tc %d, score %d, centre %d, best %d, rot %d, gamma %d)\n",
	       cases, bad, bad_tc, bad_sc, bad_ctr, bad_best, bad_rot, bad_g);
	if (worst > 0.0)
		printf("coop test: largest score difference %.17g\n", worst);
	printf("coop test: %s\n", bad == 0 ? "PASS" : "FAIL");
	return bad == 0 ? 0 : 1;
}
