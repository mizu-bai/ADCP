#define _POSIX_C_SOURCE 200809L
/* M3 CPU reference dumper: real ADCP move machinery, exact rand() tape, and
   a second-pass sentinel assertion proving the recorded draw stream is
   complete.

   Link seam (no engine source is modified): energy.c is compiled with
   -fno-inline and its allowed / ADenergyNoClash definitions are weakened
   with objcopy, so the strong definitions below intercept every call from
   crankshaft / transmove / transmutate / transopt:

   - allowed() captures the crankshaft proposal (chaint snapshot + adjusted
     [start, end]) and returns the scripted accept/reject decision.  Pass A
     rejects (proposal capture + tape), pass B accepts (commit); the two
     post-call rand() sentinels must match, and the committed chain must
     equal the proposal bit for bit.
   - ADenergyNoClash() returns the per-case scripted external energies
     without drawing RNG or touching coordinates.  External grid scoring
     is M2 scope; both the CPU reference and the device replay see the
     identical feedback table, so M3 isolates move geometry + RNG order.

   rand() is intercepted with --wrap=rand (as in M2); rand16() with
   --wrap=rand16 and is asserted never to fire for these moves.

   Suites:
     0: crankshaft/pivot on 8 real 3NJG check.pdb models, four guaranteed
        categories each (internal+chi, internal, N-pivot, C-pivot).
     1: crankshaft/pivot on synthetic all-20-AA peptides (upper/lower,
        CIS proline, multi-chain) plus short terminal-rule probes.
     2: rigid transmutate jumps, transmove translation proposals (both
        length branches, accept/reject), and transopt Solis-Wets scripts
        (improve-then-stall, no-improve, late-improve, all-improve).

   Writes gpu_acpp/build/m3_cases.bin: AcM3Header then AcM3Case records.
*/
#include <float.h>

#define main m1_reference_unused_main
#include "m1_ref.c"
#undef main

#include "../metropolis.h"
#include "acpp_mc_moves_types.h"

int crankshaft(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl,
	       double logLstar, double *currE, simulation_params *sim_params);
int transmove(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl,
	      double logLstar, double *currE, simulation_params *sim_params);

/* ------------------------------------------------------------------ */
/* RNG tape                                                            */
/* ------------------------------------------------------------------ */

int __real_rand(void);
unsigned int __real_rand16(void);
static int record_rng;
static int32_t *tape;
static int tape_n;
static int rand16_calls;

int __wrap_rand(void)
{
	int value = __real_rand();
	if (record_rng) {
		if (tape_n >= ACPP_M3_MAX_DRAWS) {
			fprintf(stderr, "FATAL: RNG tape overflow\n");
			exit(2);
		}
		tape[tape_n++] = value;
	}
	return value;
}

unsigned int __wrap_rand16(void)
{
	rand16_calls++;
	return __real_rand16();
}

/* ------------------------------------------------------------------ */
/* Capture seam: strong definitions over the weakened energy.o bodies  */
/* ------------------------------------------------------------------ */

static void pack_state(AcM3State *st, Chain *chain, Chaint *chaint, int from_chaint);

static AcM3State *cap_proposal;
static int cap_start, cap_end, cap_accept, cap_fired;

int allowed(Chain *chain, Chaint *chaint, Biasmap *biasmap, int start, int end,
	    double logLstar, double *currE, simulation_params *sim_params)
{
	(void)biasmap;
	(void)logLstar;
	(void)currE;
	(void)sim_params;
	cap_fired = 1;
	cap_start = start;
	cap_end = end;
	if (cap_proposal) {
		pack_state(cap_proposal, chain, chaint, 1);
	}
	return cap_accept;
}

static const double (*cur_script)[ACPP_MAX_NAA];
static int cur_script_calls, cur_script_idx;

void ADenergyNoClash(double *ADE, int start, int end, Chain *chain, Chaint *chaint,
		     model_params *mod_params, int mod)
{
	(void)chain;
	(void)chaint;
	(void)mod_params;
	(void)mod;
	const int c = cur_script_idx++;
	if (c >= cur_script_calls) {
		fprintf(stderr, "FATAL: scripted ADenergyNoClash overflow (%d >= %d)\n", c, cur_script_calls);
		exit(2);
	}
	for (int i = start; i <= end; i++) {
		ADE[i - start] = cur_script[c][i - 1];
	}
}

/* ------------------------------------------------------------------ */
/* Packing / scratch conventions                                       */
/* ------------------------------------------------------------------ */

static void pack_aa_m3(AcAA *d, const AA *s)
{
	memcpy(d->h, s->h, sizeof(d->h));
	memcpy(d->n, s->n, sizeof(d->n));
	memcpy(d->ca, s->ca, sizeof(d->ca));
	memcpy(d->c, s->c, sizeof(d->c));
	memcpy(d->o, s->o, sizeof(d->o));
	memcpy(d->cb, s->cb, sizeof(d->cb));
	memcpy(d->g, s->g, sizeof(d->g));
	memcpy(d->g2, s->g2, sizeof(d->g2));
	d->chi1 = s->chi1;
	d->chi2 = s->chi2;
	d->etc = s->etc;
	d->num = s->num;
	d->chainid = s->chainid;
	d->SCRot = s->SCRot;
	d->id = s->id;
}

static void pack_state(AcM3State *st, Chain *chain, Chaint *chaint, int from_chaint)
{
	memset(st, 0, sizeof(*st));
	st->NAA = chain->NAA;
	st->Nchains = chain->Nchains;
	const AA *aa = from_chaint ? chaint->aat : chain->aa;
	const triplet *xaa = from_chaint ? chaint->xaat : chain->xaa;
	const triplet *xprev = from_chaint ? chaint->xaat_prev : chain->xaa_prev;
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++) {
		pack_aa_m3(&st->aa[i], &aa[i]);
		memcpy(st->xaa[i], xaa[i], sizeof(st->xaa[i]));
	}
	for (int c = 0; c <= chain->Nchains && c < ACPP_MAX_NAA; c++) {
		memcpy(st->xaa_prev[c], xprev[c], sizeof(st->xaa_prev[c]));
	}
	for (int j = 0; j < chain->NAA && j < ACPP_MAX_NAA; j++) {
		st->erg0[j] = chain->erg[0 * chain->NAA + j];
	}
}

/* The scratch chain is fully pre-copied from the live chain before every
   move call, on both sides of the parity test, so untouched slots (e.g. Pro
   H in transmove's conditional copy) are well-defined and identical. */
static void precopy_chaint(Chain *chain, Chaint *chaint)
{
	memcpy(chaint->aat, chain->aa, (size_t)chain->NAA * sizeof(AA));
	memcpy(chaint->xaat, chain->xaa, (size_t)chain->NAA * sizeof(triplet));
	memcpy(chaint->xaat_prev, chain->xaa_prev, (size_t)(chain->Nchains + 1) * sizeof(triplet));
}

static AA saved_aa[ACPP_MAX_NAA];
static double saved_xaa[ACPP_MAX_NAA][3][3];
static double saved_xprev[ACPP_MAX_NAA][3][3];
static double saved_erg[ACPP_MAX_NAA * ACPP_MAX_NAA];

static void save_chain(Chain *c)
{
	memcpy(saved_aa, c->aa, (size_t)c->NAA * sizeof(AA));
	memcpy(saved_xaa, c->xaa, (size_t)c->NAA * sizeof(triplet));
	memcpy(saved_xprev, c->xaa_prev, (size_t)(c->Nchains + 1) * sizeof(triplet));
	memcpy(saved_erg, c->erg, (size_t)(c->NAA * c->NAA) * sizeof(double));
}

static void restore_chain(Chain *c)
{
	memcpy(c->aa, saved_aa, (size_t)c->NAA * sizeof(AA));
	memcpy(c->xaa, saved_xaa, (size_t)c->NAA * sizeof(triplet));
	memcpy(c->xaa_prev, saved_xprev, (size_t)(c->Nchains + 1) * sizeof(triplet));
	memcpy(c->erg, saved_erg, (size_t)(c->NAA * c->NAA) * sizeof(double));
}

/* The geometry moves read only row 0 of the energy matrix; set it to a
   controlled external row (gate value at [0,0], -1.0 per residue). */
static void set_erg_row0(Chain *c, double gate)
{
	memset(c->erg, 0, (size_t)(c->NAA * c->NAA) * sizeof(double));
	c->erg[0] = gate;
	for (int j = 1; j < c->NAA; j++) {
		c->erg[j] = -1.0;
	}
}

/* ------------------------------------------------------------------ */
/* Crankshaft cases                                                    */
/* ------------------------------------------------------------------ */

static void run_crank_case(AcM3Case *cs, Chain *chain, Chaint *chaint, Biasmap *bm,
			   simulation_params *sim, unsigned seed, double ampl, double gate,
			   int suite, int id)
{
	memset(cs, 0, sizeof(*cs));
	cs->suite_tag = suite;
	cs->case_id = id;
	cs->seed = (int)seed;
	cs->move_type = ACPP_M3_CRANKSHAFT;
	cs->ampl = ampl;
	cs->external_k0 = 1.0;

	restore_chain(chain);
	set_erg_row0(chain, gate);
	sim->MC_lookup_table_filled = 0; /* rebuild for this chain */
	pack_state(&cs->input, chain, chaint, 0);

	/* Pass A: reject, capture the proposal and the exact draw tape. */
	AcM3State proposal;
	precopy_chaint(chain, chaint);
	tape = cs->draws;
	tape_n = 0;
	record_rng = 1;
	rand16_calls = 0;
	cap_proposal = &proposal;
	cap_accept = 0;
	cap_fired = 0;
	srand(seed);
	double currE = 0.0;
	int rcA = crankshaft(chain, chaint, bm, ampl, 0.0, &currE, sim);
	record_rng = 0;
	int sentA = rand();
	if (!cap_fired || rcA != 0) {
		fprintf(stderr, "FATAL: crank pass A seam (fired=%d rc=%d)\n", cap_fired, rcA);
		exit(3);
	}
	if (rand16_calls != 0) {
		fprintf(stderr, "FATAL: rand16 drawn during crankshaft\n");
		exit(3);
	}
	cs->num_draws = tape_n;
	cs->num_draws16 = 0;
	cs->ref_start = cap_start;
	cs->ref_end = cap_end;
	cs->ref_moved = 1; /* pass B accepts */
	cs->ref_calls = 0;
	cs->sentinel = sentA;
	const int N = (chain->NAA - 1) + chain->Nchains;
	memcpy(cs->mc_table, sim->MC_lookup_table, (size_t)(4 * N) * sizeof(int32_t));
	memcpy(cs->mc_table_n, sim->MC_lookup_table_n, sizeof(cs->mc_table_n));
	if (memcmp(chain->aa, saved_aa, (size_t)chain->NAA * sizeof(AA))) {
		fprintf(stderr, "FATAL: rejected crankshaft mutated the chain\n");
		exit(3);
	}

	/* Pass B: same seed, accept; sentinel and committed state must match. */
	precopy_chaint(chain, chaint);
	cap_proposal = NULL;
	cap_accept = 1;
	srand(seed);
	int rcB = crankshaft(chain, chaint, bm, ampl, 0.0, &currE, sim);
	int sentB = rand();
	if (rcB != 1 || sentA != sentB) {
		fprintf(stderr, "FATAL: crank sentinel desync suite=%d case=%d (%d != %d, rc=%d)\n",
			suite, id, sentA, sentB, rcB);
		exit(3);
	}
	AcM3State committed;
	pack_state(&committed, chain, chaint, 0);
	/* The reference output is the committed chain.  The moved segment must
	   equal the captured proposal bit for bit; residues outside [start,end]
	   keep their input chi (the chi sub-event mutates the whole trial, but
	   only the moved segment is committed). */
	for (int i = cs->ref_start; i <= cs->ref_end; i++) {
		if (memcmp(&proposal.aa[i], &committed.aa[i], sizeof(AcAA))
		    || memcmp(proposal.xaa[i], committed.xaa[i], sizeof(proposal.xaa[i]))) {
			fprintf(stderr, "FATAL: moved segment proposal != committed suite=%d case=%d res=%d\n",
				suite, id, i);
			exit(3);
		}
	}
	memcpy(&cs->output, &committed, sizeof(AcM3State));
}

/* Replay the crankshaft draw order to classify a seed without running the
   move: chi gate, per-eligible-residue chi draws, then the segment toss. */
static int classify_seed(Chain *chain, simulation_params *sim, unsigned seed, int *chi_on)
{
	srand(seed);
	const double gate = (double)rand() / RAND_MAX;
	*chi_on = (gate < 0.25);
	if (*chi_on) {
		for (int i = 1; i < chain->NAA; i++) {
			if (chain->aa[i].id != 'G' && chain->aa[i].id != 'A' && chain->aa[i].chi1 != DBL_MAX) {
				rand();
			}
		}
	}
	const int toss = rand();
	int len = toss & 0x3;
	if (len > chain->NAA - 2) {
		len = chain->NAA - 2;
	}
	const int N = (chain->NAA - 1) + chain->Nchains;
	const int N_len = sim->MC_lookup_table_n[len];
	const int start = sim->MC_lookup_table[len * N + (toss >> 2) % N_len];
	const int end = start + len + 1;
	if (start == 0) {
		return 2; /* N-terminal pivot */
	}
	if (end == chain->NAA) {
		return 3; /* C-terminal pivot */
	}
	return *chi_on ? 0 : 1;
}

static void ensure_mc_table(Chain *chain, Chaint *chaint, Biasmap *bm, simulation_params *sim)
{
	if (sim->MC_lookup_table_filled) {
		return;
	}
	precopy_chaint(chain, chaint);
	cap_proposal = NULL;
	cap_accept = 0;
	record_rng = 0;
	srand(1);
	double currE = 0.0;
	crankshaft(chain, chaint, bm, 0.5, 0.0, &currE, sim);
}

static unsigned find_seed(Chain *chain, simulation_params *sim, unsigned base, int want)
{
	for (unsigned s = base; s < base + 400000u; s++) {
		int chi_on;
		if (classify_seed(chain, sim, s, &chi_on) == want) {
			return s;
		}
	}
	fprintf(stderr, "FATAL: no seed found for crankshaft category %d\n", want);
	exit(3);
}

/* ------------------------------------------------------------------ */
/* Rigid move cases                                                    */
/* ------------------------------------------------------------------ */

static void run_trans_case(AcM3Case *cs, Chain *chain, Chaint *chaint, Biasmap *bm,
			   simulation_params *sim, unsigned seed, int move_type,
			   double external_k0, const double script[][ACPP_MAX_NAA],
			   int script_calls, int suite, int id)
{
	memset(cs, 0, sizeof(*cs));
	cs->suite_tag = suite;
	cs->case_id = id;
	cs->seed = (int)seed;
	cs->move_type = move_type;
	cs->ampl = 0.5;
	cs->external_k0 = external_k0;
	cs->script_calls = script_calls;
	memcpy(cs->script_ade, script, sizeof(cs->script_ade));

	restore_chain(chain);
	set_erg_row0(chain, -(chain->NAA - 1));
	sim->protein_model.external_k[0] = external_k0;
	pack_state(&cs->input, chain, chaint, 0);
	cur_script = script;
	cur_script_calls = script_calls;

	/* Pass 1: record the tape and the committed state. */
	precopy_chaint(chain, chaint);
	tape = cs->draws;
	tape_n = 0;
	record_rng = 1;
	rand16_calls = 0;
	cur_script_idx = 0;
	srand(seed);
	double currE = 0.0;
	int rc = 0;
	if (move_type == ACPP_M3_TRANSMUTATE) {
		transmutate(chain, chaint, bm, 0.5, 0.0, &currE, sim);
		rc = 1;
	} else if (move_type == ACPP_M3_TRANSOPT) {
		rc = transopt(chain, chaint, bm, 0.5, 0.0, &currE, sim, 1);
	} else {
		rc = transmove(chain, chaint, bm, 0.5, 0.0, &currE, sim);
	}
	record_rng = 0;
	int sent1 = rand();
	if (rand16_calls != 0) {
		fprintf(stderr, "FATAL: rand16 drawn during rigid move\n");
		exit(3);
	}
	cs->num_draws = tape_n;
	cs->num_draws16 = 0;
	cs->ref_moved = rc;
	cs->ref_start = 1;
	cs->ref_end = chain->NAA - 1;
	cs->ref_calls = cur_script_idx;
	cs->sentinel = sent1;
	pack_state(&cs->output, chain, chaint, 0);

	/* Pass 2: same seed from the same input; sentinel + output must match. */
	restore_chain(chain);
	set_erg_row0(chain, -(chain->NAA - 1));
	sim->protein_model.external_k[0] = external_k0;
	precopy_chaint(chain, chaint);
	cur_script_idx = 0;
	srand(seed);
	int rc2 = 0;
	if (move_type == ACPP_M3_TRANSMUTATE) {
		transmutate(chain, chaint, bm, 0.5, 0.0, &currE, sim);
		rc2 = 1;
	} else if (move_type == ACPP_M3_TRANSOPT) {
		rc2 = transopt(chain, chaint, bm, 0.5, 0.0, &currE, sim, 1);
	} else {
		rc2 = transmove(chain, chaint, bm, 0.5, 0.0, &currE, sim);
	}
	int sent2 = rand();
	if (sent1 != sent2 || rc != rc2) {
		fprintf(stderr, "FATAL: rigid sentinel desync suite=%d case=%d (%d != %d)\n",
			suite, id, sent1, sent2);
		exit(3);
	}
	AcM3State out2;
	pack_state(&out2, chain, chaint, 0);
	if (memcmp(&out2, &cs->output, sizeof(AcM3State))) {
		fprintf(stderr, "FATAL: nondeterministic rigid output suite=%d case=%d\n", suite, id);
		exit(3);
	}
}

/* transmove seed classes: length branch (>0.4 random vs transvec), and for
   the accept-with-draw class the acceptance draw must clear the 0.5 loss. */
static int transmove_class(Chain *chain, unsigned seed, int want_branch, int want_accept_draw)
{
	srand(seed);
	const int n = chain->NAA - 1;
	const int v1 = rand() % n + 1;
	int v2 = v1;
	while (v2 == v1) {
		v2 = rand() % n + 1;
	}
	const double length = (double)rand() / RAND_MAX;
	const int branch = (length > 0.4);
	if (branch != want_branch) {
		return 0;
	}
	if (want_accept_draw) {
		if (branch) {
			rand();
			rand();
			rand();
		}
		const double acc = (double)rand() / RAND_MAX;
		return acc >= 0.5;
	}
	return 1;
}

static unsigned find_transmove_seed(Chain *chain, unsigned base, int want_branch, int want_accept_draw)
{
	for (unsigned s = base; s < base + 400000u; s++) {
		if (transmove_class(chain, s, want_branch, want_accept_draw)) {
			return s;
		}
	}
	fprintf(stderr, "FATAL: no transmove seed (branch=%d draw=%d)\n", want_branch, want_accept_draw);
	exit(3);
}

/* ------------------------------------------------------------------ */
/* Chain setup helpers                                                 */
/* ------------------------------------------------------------------ */

static void setup_real_model(Chain *chain, Chaint *chaint, simulation_params *sim,
			     Biasmap *biasmap, FILE *pdb, int model)
{
	rewind(pdb);
	for (int k = 0; k <= model; k++) {
		if (pdbin(chain, sim, pdb) == EOF) {
			fprintf(stderr, "FATAL: check.pdb model %d missing\n", model);
			exit(1);
		}
	}
	if (sim->protein_model.fixit) {
		fixpeptide(chain->aa, chain->NAA, &sim->protein_model);
	}
	chkpeptide(chain->aa, chain->NAA, &sim->protein_model);
	mark_fixed_aa_from_file(chain, sim);
	mark_constrained_aa_from_file(chain, sim);
	update_sim_params_from_chain(chain, sim);
	if (biasmap->distb) {
		free(biasmap->distb);
		biasmap->distb = NULL;
	}
	biasmap_initialise(chain, biasmap, &sim->protein_model);
	initialize(chain, chaint, sim);
}

static void setup_synthetic(Chain *chain, Chaint *chaint, simulation_params *sim,
			    Biasmap *biasmap, const char *seq, unsigned build_seed, int cis_idx)
{
	build_base(chain, chaint, sim, seq, build_seed);
	finish_chain_setup(chain, sim, biasmap);
	initialize(chain, chaint, sim);
	if (cis_idx > 0) {
		chain->aa[cis_idx].etc |= CIS;
		acidate(&chain->aa[cis_idx], chain->xaa[cis_idx - 1], chain->xaa[cis_idx], sim);
	}
}

int main(int argc, char **argv)
{
	const char *testdir = argc > 1 ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const char *outpath = argc > 2 ? argv[2] : "build/m3_cases.bin";
	if (chdir(testdir) != 0) {
		perror("chdir");
		return 1;
	}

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
	transpts_initialise();
	gridbox_initialise();
	const char *maps[9] = {"rigidReceptor.C.map", "rigidReceptor.N.map", "rigidReceptor.OA.map",
			       "rigidReceptor.HD.map", "rigidReceptor.SA.map", "rigidReceptor.A.map",
			       "rigidReceptor.NA.map", "rigidReceptor.e.map", "rigidReceptor.d.map"};
	for (int t = 0; t < 9; t++) {
		gridmap_initialise((char *)maps[t], t);
	}
	gridmap_pack_host();
	for (int t = 0; t < 9; t++) {
		g_map_ptr[t] = g_map.gridmapvalues[t];
		g_map_min[t] = g_map.mapMin[t];
		g_map_max[t] = g_map.mapMax[t];
	}
	if (g_map.transPtsCount <= 1 || g_map.transPtsCount > ACPP_M3_MAX_TRANSPTS) {
		fprintf(stderr, "FATAL: transPtsCount=%d out of range\n", g_map.transPtsCount);
		return 1;
	}

	Chain chain;
	memset(&chain, 0, sizeof(chain));
	Chaint chaint;
	memset(&chaint, 0, sizeof(chaint));
	Biasmap biasmap;
	memset(&biasmap, 0, sizeof(biasmap));

	const int MAX_CASES = 160;
	AcM3Case *cases = calloc((size_t)MAX_CASES, sizeof(AcM3Case));
	if (!cases) {
		fprintf(stderr, "OOM\n");
		return 1;
	}
	int ncases = 0;

	/* ================= Suite 0: real 3NJG crankshaft/pivot ============ */
	FILE *pdb = fopen("check.pdb", "r");
	if (!pdb) {
		perror("check.pdb");
		return 1;
	}
	const double crank_ampl[4] = {0.5, 1.0, 0.75, 2.0};
	int nmodels = 0;
	for (int m = 0; m < 8; m++) {
		setup_real_model(&chain, &chaint, &sim, &biasmap, pdb, m);
		save_chain(&chain);
		ensure_mc_table(&chain, &chaint, &biasmap, &sim);
		nmodels++;
		for (int cat = 0; cat < 4; cat++) {
			restore_chain(&chain);
			unsigned base = 9000003u + (unsigned)m * 104729u + (unsigned)cat * 1000u;
			unsigned seed = find_seed(&chain, &sim, base, cat);
			double gate = (cat == 3) ? 1500.0 : -(chain.NAA - 1);
			run_crank_case(&cases[ncases], &chain, &chaint, &biasmap, &sim, seed,
				       crank_ampl[cat], gate, 0, m * 4 + cat);
			ncases++;
		}
	}
	fclose(pdb);
	fprintf(stdout, "Suite 0: %d real models x 4 crankshaft categories = %d cases\n", nmodels, nmodels * 4);

	/* ================= Suite 1: synthetic all-20-AA =================== */
	struct S1Var {
		const char *seq;
		unsigned bseed;
		int cis;
		int cats[4];
		int ncats;
	} s1vars[] = {
		{"ACDEFGHIKLMNPQRSTVWY", 9100003u, 0, {0, 1, 2, 3}, 4},
		{"acdefghiklmnpqrstvwy", 9100017u, 0, {0, 1, 2, 3}, 4},
		{"ACDEFGHIKLMNPQRSTVWY", 9100031u, 13, {0, 1, 2, 3}, 4},
		{"acdefghiklmnpqrstvwy", 9100045u, 13, {0, 1, 2, 3}, 4},
		{"AGAG", 9100059u, 0, {2, 3, 0, 0}, 2},
		{"GGGG", 9100073u, 0, {1, 2, 0, 0}, 2},
		{"PPPP", 9100087u, 0, {0, 2, 0, 0}, 2},
		{"WYVILMFWYV", 9100101u, 0, {0, 3, 0, 0}, 2},
	};
	const int ns1 = (int)(sizeof(s1vars) / sizeof(s1vars[0]));
	int s1cases = 0;
	for (int v = 0; v < ns1; v++) {
		setup_synthetic(&chain, &chaint, &sim, &biasmap, s1vars[v].seq, s1vars[v].bseed, s1vars[v].cis);
		save_chain(&chain);
		ensure_mc_table(&chain, &chaint, &biasmap, &sim);
		for (int c = 0; c < s1vars[v].ncats; c++) {
			const int cat = s1vars[v].cats[c];
			restore_chain(&chain);
			unsigned base = 9500003u + (unsigned)v * 104729u + (unsigned)c * 1000u;
			unsigned seed = find_seed(&chain, &sim, base, cat);
			double gate = (cat == 3) ? 1500.0 : -(chain.NAA - 1);
			run_crank_case(&cases[ncases], &chain, &chaint, &biasmap, &sim, seed,
				       crank_ampl[cat], gate, 1, v * 4 + c);
			ncases++;
			s1cases++;
		}
	}
	fprintf(stdout, "Suite 1: %d synthetic chains = %d cases\n", ns1, s1cases);

	/* ================= Suite 2: rigid moves =========================== */
	int s2id = 0;
	double script[ACPP_M3_MAX_SCRIPT_CALLS][ACPP_MAX_NAA];

	/* --- transmutate on model 0, model 1, and the synthetic 20-mer --- */
	for (int which = 0; which < 3; which++) {
		if (which < 2) {
			pdb = fopen("check.pdb", "r");
			if (!pdb) {
				perror("check.pdb");
				return 1;
			}
			setup_real_model(&chain, &chaint, &sim, &biasmap, pdb, which);
			fclose(pdb);
		} else {
			setup_synthetic(&chain, &chaint, &sim, &biasmap, "ACDEFGHIKLMNPQRSTVWY", 9200003u, 0);
		}
		save_chain(&chain);
		for (int k = 0; k < 3; k++) {
			memset(script, 0, sizeof(script));
			for (int j = 1; j < chain.NAA; j++) {
				script[0][j - 1] = -2.0;
			}
			unsigned seed = 9800003u + (unsigned)which * 104729u + (unsigned)k * 7919u;
			run_trans_case(&cases[ncases], &chain, &chaint, &biasmap, &sim, seed,
				       ACPP_M3_TRANSMUTATE, 1.0, script, 1, 2, s2id);
			ncases++;
			s2id++;
		}
	}

	/* --- transmove on model 0 and the synthetic 20-mer (5 classes) --- */
	for (int which = 0; which < 2; which++) {
		if (which == 0) {
			pdb = fopen("check.pdb", "r");
			if (!pdb) {
				perror("check.pdb");
				return 1;
			}
			setup_real_model(&chain, &chaint, &sim, &biasmap, pdb, 0);
			fclose(pdb);
		} else {
			setup_synthetic(&chain, &chaint, &sim, &biasmap, "ACDEFGHIKLMNPQRSTVWY", 9200017u, 0);
		}
		save_chain(&chain);
		const int nres = chain.NAA - 1;
		struct TMClass {
			int branch;
			int accept_draw;
			double delta; /* script = erg0 + delta; loss = -delta*nres */
		} tmclasses[5] = {
			{1, 0, 0.0},    /* random branch, loss 0 -> accept, no draw */
			{1, 0, 1000.0}, /* random branch, huge loss -> reject */
			{0, 0, 0.0},    /* transvec branch, accept, no draw */
			{0, 0, 1000.0}, /* transvec branch, reject */
			{1, 1, 0.5 / nres}, /* random branch, loss -0.5 -> accept with draw */
		};
		for (int c = 0; c < 5; c++) {
			memset(script, 0, sizeof(script));
			for (int j = 1; j < chain.NAA; j++) {
				script[0][j - 1] = -1.0 + tmclasses[c].delta;
			}
			unsigned base = 9850003u + (unsigned)which * 104729u + (unsigned)c * 1000u;
			unsigned seed = find_transmove_seed(&chain, base, tmclasses[c].branch, tmclasses[c].accept_draw);
			run_trans_case(&cases[ncases], &chain, &chaint, &biasmap, &sim, seed,
				       ACPP_M3_TRANSLATION, 1.0, script, 1, 2, s2id);
			ncases++;
			s2id++;
		}
	}

	/* --- transopt on model 0 and the synthetic 20-mer (4 scripts) --- */
	for (int which = 0; which < 2; which++) {
		if (which == 0) {
			pdb = fopen("check.pdb", "r");
			if (!pdb) {
				perror("check.pdb");
				return 1;
			}
			setup_real_model(&chain, &chaint, &sim, &biasmap, pdb, 0);
			fclose(pdb);
		} else {
			setup_synthetic(&chain, &chaint, &sim, &biasmap, "ACDEFGHIKLMNPQRSTVWY", 9200031u, 0);
		}
		save_chain(&chain);
		for (int sc = 0; sc < 4; sc++) {
			memset(script, 0, sizeof(script));
			int calls = 0;
			if (sc == 0) { /* improve then stall: commit at step 4 */
				for (int j = 1; j < chain.NAA; j++) {
					script[0][j - 1] = -1.5;
				}
				calls = 4;
			} else if (sc == 1) { /* no improvement: return 0 */
				calls = 3;
			} else if (sc == 2) { /* late improvement at call 2 */
				for (int j = 1; j < chain.NAA; j++) {
					script[2][j - 1] = -2.0;
				}
				calls = 6;
			} else { /* all 10 steps improve */
				for (int c = 0; c < 10; c++) {
					for (int j = 1; j < chain.NAA; j++) {
						script[c][j - 1] = -1.0 - 0.1 * (c + 1);
					}
				}
				calls = 10;
			}
			unsigned seed = 9900003u + (unsigned)which * 104729u + (unsigned)sc * 7919u;
			run_trans_case(&cases[ncases], &chain, &chaint, &biasmap, &sim, seed,
				       ACPP_M3_TRANSOPT, 1.0, script, calls, 2, s2id);
			ncases++;
			s2id++;
		}
	}
	fprintf(stdout, "Suite 2: %d rigid move cases (transmutate/transmove/transopt)\n", s2id);

	/* ---------------------------- header ----------------------------- */
	AcM3Header hdr;
	memset(&hdr, 0, sizeof(hdr));
	hdr.magic = ACPP_M3_MAGIC;
	hdr.num_cases = ncases;
	hdr.max_naa = ACPP_MAX_NAA;
	hdr.use_gamma_atoms = sim.protein_model.use_gamma_atoms;
	hdr.fix_chi_angles = sim.protein_model.fix_chi_angles;
	hdr.fix_CA_atoms = sim.protein_model.fix_CA_atoms;
	hdr.external_type = sim.protein_model.external_potential_type;

	AcGeomConsts *gc = &hdr.geom;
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
	pack_params(&ip, &sim.protein_model);
	memcpy(gc->sc, ip.sc, sizeof(gc->sc));

	hdr.transpts.count = g_map.transPtsCount;
	memcpy(hdr.transpts.Xpts, g_map.Xpts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(hdr.transpts.Ypts, g_map.Ypts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(hdr.transpts.Zpts, g_map.Zpts, (size_t)g_map.transPtsCount * sizeof(double));

	hdr.geom_checksum = fnv1a_bytes(14695981039346656037ULL, gc, sizeof(*gc));
	hdr.case_checksum = fnv1a_bytes(14695981039346656037ULL, cases, (size_t)ncases * sizeof(AcM3Case));

	FILE *out = fopen(outpath, "wb");
	if (!out) {
		perror(outpath);
		return 1;
	}
	fwrite(&hdr, sizeof(hdr), 1, out);
	fwrite(cases, sizeof(AcM3Case), (size_t)ncases, out);
	fclose(out);
	printf("Wrote %d M3 cases (transpoints=%d, case=%zu B, geom_checksum=0x%016llx) -> %s\n",
	       ncases, hdr.transpts.count, sizeof(AcM3Case),
	       (unsigned long long)hdr.geom_checksum, outpath);

	free(cases);
	freemem_chain(&chain);
	freemem_chaint(&chaint);
	if (biasmap.distb) {
		free(biasmap.distb);
	}
	gridmap_free_host();
	return 0;
}