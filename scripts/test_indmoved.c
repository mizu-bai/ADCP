/* test_indmoved.c -- dedicated verification for the indMoved single-residue fix.
 *
 * Part 1: unit tests of indMoved() (single-residue pivots, linear intervals,
 *         cyclic wraparound).  indMoved has external linkage in the host C99
 *         build (ADCP_DEV_INLINE is empty off-device), so it links straight
 *         from energy.o -- patched or unpatched depending on the tree built.
 *
 * Part 2: live 3NJG (pqiinrp) energy-matrix consistency proof.  The bug only
 *         corrupts the moved row of a single-residue pivot: allowed() skips the
 *         (start, j) pairs with j < start in loss and then commits stale
 *         chaint->ergt over chain->erg[start][j] and chain->erg[j][start].
 *         The clean invariant to check is therefore the moved row itself:
 *         after a single-residue pivot at residue s, every off-diagonal
 *         erg[s][j] must equal energy2(aa[s], aa[j]) (s first -- exactly the
 *         argument order allowed() uses, since every other residue is unmoved),
 *         and erg[s][s] must equal energy1(aa[s]) plus the interior ramabias.
 *         Unmoved residues' diagonals are deliberately NOT refreshed by the
 *         incremental engine, so a whole-matrix recomputation would flag normal
 *         behavior; this test checks only the moved row, which isolates the bug.
 *
 *         Phase A runs 50 consecutive steps of the authentic adcp_mc_loop
 *         (seed 9).  Phase B drives move() directly and verifies immediately
 *         after each accepted move, before any transopt, so the crankshaft
 *         commit is observed cleanly; it runs long enough to hit several
 *         single-residue terminal pivots.
 *
 * Build (from the tree root, host C99):
 *   cc -std=c99 -O2 -g -I. scripts/test_indmoved.c \
 *      nested.c aadict.c energy.c metropolis.c flex.c peptide.c probe.c \
 *      rotation.c vec3.c params.c error.c checkpoint_io.c vdw.c canonicalAA.c \
 *      random16.c main_test.o -lm -o test_indmoved
 * where main_test.o is main.c compiled with -Dmain=adcp_main_unused so the
 * engine's own setup helpers (read_options, thermoset, set_random_seed,
 * AD_init) are reused verbatim.  Run with ADCP_TESTDIR pointing at the prepared
 * 3NJG case (maps + seq.txt); the test chdir's there.
 *
 * American English throughout; upstream symbol names preserved.
 */
#define _POSIX_C_SOURCE 200809L

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <unistd.h>

#include "canonicalAA.h"
#include "error.h"
#include "params.h"
#include "aadict.h"
#include "vec3.h"
#include "rotation.h"
#include "peptide.h"
#include "vdw.h"
#include "energy.h"
#include "metropolis.h"
#include "probe.h"
#include "nested.h"
#include "replica.h"
#include "checkpoint_io.h"
#include "flex.h"
#include "random16.h"

/* Engine setup helpers defined in main.c (linked via main_test.o). */
extern char *read_options(int argc, char *argv[], simulation_params *sim_params);
extern void thermoset(simulation_params *sim_params);
extern void set_random_seed(simulation_params *sim_params);
extern void AD_init(Chain *chain, simulation_params *sim_params);

/* indMoved is a global symbol in the host build. */
extern int indMoved(int ind, int start, int end);

#define ERG(c, i, j) ((c)->erg[(size_t)(i) * (c)->NAA + (j)])

static int unit_failures = 0;

static void expect(const char *name, int got, int want)
{
	if (got != want) {
		fprintf(stderr, "UNIT FAIL %s: got %d want %d\n", name, got, want);
		unit_failures++;
	}
}

static void unit_tests(void)
{
	char buf[128];
	int j;
	/* Single-residue pivots: only the pivot residue itself is moved. */
	for (j = 1; j <= 7; j++) {
		snprintf(buf, sizeof buf, "indMoved(%d,7,7)", j);
		expect(buf, indMoved(j, 7, 7), j == 7 ? 1 : 0);
		snprintf(buf, sizeof buf, "indMoved(%d,1,1)", j);
		expect(buf, indMoved(j, 1, 1), j == 1 ? 1 : 0);
		snprintf(buf, sizeof buf, "indMoved(%d,4,4)", j);
		expect(buf, indMoved(j, 4, 4), j == 4 ? 1 : 0);
	}
	/* Multi-residue linear interval [2..5]. */
	for (j = 1; j <= 7; j++) {
		snprintf(buf, sizeof buf, "indMoved(%d,2,5)", j);
		expect(buf, indMoved(j, 2, 5), (j >= 2 && j <= 5) ? 1 : 0);
	}
	/* Full chain [1..7]. */
	for (j = 1; j <= 7; j++) {
		snprintf(buf, sizeof buf, "indMoved(%d,1,7)", j);
		expect(buf, indMoved(j, 1, 7), 1);
	}
	/* Cyclic wraparound [6..2] over NAA-1==7: moved {6,7,1,2}. */
	for (j = 1; j <= 7; j++) {
		int moved = (j >= 6 || j <= 2);
		snprintf(buf, sizeof buf, "indMoved(%d,6,2)", j);
		expect(buf, indMoved(j, 6, 2), moved);
	}
	if (unit_failures == 0)
		fprintf(stderr, "UNIT: all indMoved cases pass\n");
	else
		fprintf(stderr, "UNIT: %d indMoved case(s) FAILED\n", unit_failures);
}

/* ---- live case state ---- */
typedef struct {
	simulation_params sp;
	Chain *chain;
	Chaint *chaint;
	Biasmap *biasmap;
	struct adcp_replica rep;
} case_t;

static void case_setup(case_t *c, const char *seq, const char *outpdb)
{
	simulation_params *sp = &c->sp;
	char *argv[] = {
		"adcp", "-t", "2", "-s", "9", (char *)seq,
		"-r", "1x50",
		"-p", "Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0",
		"-o", (char *)outpdb, NULL
	};
	int argc = (int)(sizeof argv / sizeof argv[0]) - 1;

	param_initialise(sp);
	set_lj_default_params(&sp->protein_model);
	read_options(argc, argv, sp);
	set_random_seed(sp);

	if (sp->tmask == 0x0)
		sp->tmask = 0x3;
	sp->tmask |= 0x8800;
	if (sp->pace == 0) {
		sp->pace = 4096;
		sp->stretch = 16;
	}
	thermoset(sp);

	model_param_read(sp->prm, &sp->protein_model, &sp->flex_params);
	ramaprob_initialise();
	initialize_sidechain_properties(&sp->protein_model);
	vdw_cutoff_distances_calculate(sp, stderr, 0);
	peptide_init();

	c->chain = (Chain *)malloc(sizeof(Chain));
	c->chain->aa = NULL;
	c->chain->xaa = NULL;
	c->chain->erg = NULL;
	c->chain->xaa_prev = NULL;
	c->chain->NAA = 0;
	c->chaint = (Chaint *)malloc(sizeof(Chaint));
	c->chaint->aat = NULL;
	c->chaint->xaat = NULL;
	c->chaint->ergt = NULL;
	c->chaint->xaat_prev = NULL;
	c->biasmap = (Biasmap *)malloc(sizeof(Biasmap));
	c->biasmap->distb = NULL;

	build_peptide_from_sequence(c->chain, c->chaint, sp->seq, sp);
	AD_init(c->chain, sp);
	mark_fixed_aa_from_file(c->chain, sp);
	mark_constrained_aa_from_file(c->chain, sp);
	chkpeptide(c->chain->aa, c->chain->NAA, &sp->protein_model);
	update_sim_params_from_chain(c->chain, sp);
	biasmap_initialise(c->chain, c->biasmap, &sp->protein_model);
	energy_matrix_calculate(c->chain, c->biasmap, &sp->protein_model);

	/* simulate()'s pre-loop state, mirrored exactly. */
	g_sim.targetBest = 99999.;
	g_sim.currTargetEnergy = 99999.;
	struct adcp_replica *rep = &c->rep;
	rep->lastIndex = rep->resetIndex = rep->lastGoodIndex = rep->bestIndex = 0;
	rep->mutateIndex = -999999;
	rep->moved = rep->stopSignal = rep->swapInd2 = rep->inCache = rep->ind = 0;
	rep->currIndex = rep->stuckcount = rep->swapInd = 0;
	rep->targetBestTemp = g_sim.targetBest;
	rep->lastTargetEnergy = 9999.;
	int swapLength = 10;
	for (int i = 0; i < swapLength + 1; i++) {
		rep->swapChains[i] = (Chain *)malloc(sizeof(Chain));
		rep->swapChains[i]->aa = NULL;
		rep->swapChains[i]->xaa = NULL;
		rep->swapChains[i]->erg = NULL;
		rep->swapChains[i]->xaa_prev = NULL;
		allocmem_chain(rep->swapChains[i], c->chain->NAA, c->chain->Nchains);
		copybetween(rep->swapChains[i], c->chain);
		rep->swapEnergy[i] = 9999.;
	}
	rep->external_k = sp->protein_model.external_k[0];
	sp->protein_model.external_k[0] = rep->external_k * 0.5;
	double temp;
	transmutate(c->chain, c->chaint, c->biasmap, 0, 0, &temp, sp);
}

/* The moved residues are exactly those whose diagonal entry changed: allowed()
 * recomputes erg[i][i] only for i in [start, end].  Returns the count and, when
 * exactly one residue moved, its index in *single. */
static int moved_set(case_t *c, const double *before, int *single)
{
	int M = c->chain->NAA - 1;
	int n = 0;
	*single = -1;
	for (int i = 1; i <= M; i++) {
		if (ERG(c->chain, i, i) != before[(size_t)i * c->chain->NAA + i]) {
			n++;
			*single = i;
		}
	}
	return n;
}

/* For a single-residue pivot at s, every other residue is unmoved, so allowed()
 * writes erg[s][j] = energy2(aa[s], aa[j]) (s first) for all j != s, and
 * erg[s][s] = energy1(aa[s]) + interior ramabias.  Returns the max deviation.
 * Pure under Bias=NULL, so the rand() stream is untouched. */
static double single_pivot_err(case_t *c, int s, int *wj)
{
	Chain *chain = c->chain;
	model_params *mod = &c->sp.protein_model;
	int M = chain->NAA - 1;
	double maxerr = 0.0;
	*wj = -1;
	double refd = energy1(chain->aa + s, mod);
	if (s >= 2 && s <= M - 1)
		refd += ramabias(chain->aa + s - 1, chain->aa + s, chain->aa + s + 1);
	double d = fabs(ERG(chain, s, s) - refd);
	if (d > maxerr) {
		maxerr = d;
		*wj = s;
	}
	for (int j = 1; j <= M; j++) {
		if (j == s)
			continue;
		double r = energy2(c->biasmap, chain->aa + s, chain->aa + j, mod, chain);
		double e = fabs(ERG(chain, s, j) - r);
		if (e > maxerr) {
			maxerr = e;
			*wj = j;
		}
	}
	return maxerr;
}

/* Phase A: authentic adcp_mc_loop, one iteration per call (stretch*pace==2),
 * checking the moved row after every step.  Re-entering at i==1 is
 * behavior-identical to a single 50-step run for the first 50 steps: the
 * changeamp=-1 counter reset and the i%1000000 energy_matrix_print are pure,
 * and every currIndex-gated branch (anneal/swap) needs >10000 steps. */
static double phase_loop(case_t *c, int *single_steps)
{
	double maxerr = 0.0;
	*single_steps = 0;
	size_t nb = sizeof(double) * c->chain->NAA * c->chain->NAA;
	double *before = (double *)malloc(nb);
	for (int step = 1; step <= 50; step++) {
		memcpy(before, c->chain->erg, nb);
		c->sp.stretch = 1;
		c->sp.pace = 2; /* one iteration: i==1 */
		adcp_mc_loop(&c->rep, c->chain, c->chaint, c->biasmap, &c->sp);
		int s, wj;
		int n = moved_set(c, before, &s);
		if (n == 1) {
			(*single_steps)++;
			double e = single_pivot_err(c, s, &wj);
			if (e > maxerr)
				maxerr = e;
			fprintf(stderr, "  step %2d: single-residue pivot s=%d err=%.6e (worst j=%d)\n",
				step, s, e, wj);
		}
	}
	free(before);
	return maxerr;
}

/* Phase B: drive move() directly and verify immediately after each accepted
 * move, before any transopt -- isolates the crankshaft-accept commit.  Runs up
 * to 500 moves so several single-residue terminal pivots are observed. */
static double phase_move(case_t *c, int *single_steps)
{
	double maxerr = 0.0;
	*single_steps = 0;
	size_t nb = sizeof(double) * c->chain->NAA * c->chain->NAA;
	double *before = (double *)malloc(nb);
	double temp;
	for (int step = 1; step <= 500; step++) {
		memcpy(before, c->chain->erg, nb);
		int moved = move(c->chain, c->chaint, c->biasmap, 0, &temp, 0, &c->sp);
		if (!moved)
			continue;
		int s, wj;
		int n = moved_set(c, before, &s);
		if (n == 1) {
			(*single_steps)++;
			double e = single_pivot_err(c, s, &wj);
			if (e > maxerr)
				maxerr = e;
			fprintf(stderr, "  move %3d: single-residue pivot s=%d err=%.6e (worst j=%d)\n",
				step, s, e, wj);
		}
	}
	free(before);
	return maxerr;
}

int main(void)
{
	const char *testdir = getenv("ADCP_TESTDIR");
	if (!testdir)
		testdir = "/home/jh-li/adcp-test/3NJG";
	if (chdir(testdir) != 0) {
		fprintf(stderr, "cannot chdir to %s\n", testdir);
		return 2;
	}
	FILE *sf = fopen("seq.txt", "r");
	if (!sf) {
		fprintf(stderr, "seq.txt missing in %s\n", testdir);
		return 2;
	}
	char seq[4096];
	if (!fgets(seq, sizeof seq, sf)) {
		fprintf(stderr, "empty seq.txt\n");
		return 2;
	}
	fclose(sf);
	seq[strcspn(seq, "\r\n")] = 0;

	unit_tests();

	fprintf(stderr, "=== Phase B: direct move(), verify immediately after accept (seed 9) ===\n");
	case_t cb;
	case_setup(&cb, seq, "/tmp/test_indmoved_b.pdb");
	int singleB;
	double maxB = phase_move(&cb, &singleB);
	fprintf(stderr, "PHASE_B max_err=%.6e single_residue_accepts=%d\n", maxB, singleB);

	fprintf(stderr, "=== Phase A: authentic adcp_mc_loop, 50 steps (seed 9) ===\n");
	case_t ca;
	case_setup(&ca, seq, "/tmp/test_indmoved_a.pdb");
	int singleA;
	double maxA = phase_loop(&ca, &singleA);
	fprintf(stderr, "PHASE_A max_err=%.6e single_residue_steps=%d\n", maxA, singleA);

	printf("RESULT unit_failures=%d phaseB_max_err=%.6e phaseB_singles=%d phaseA_max_err=%.6e phaseA_singles=%d\n",
	       unit_failures, maxB, singleB, maxA, singleA);
	/* Nonzero exit if a moved row is inconsistent or unit tests fail, so the
	 * patched build is a clean pass and the unpatched build is a clean fail. */
	int fail = (unit_failures != 0) || (maxB > 1e-9) || (maxA > 1e-9);
	return fail ? 1 : 0;
}