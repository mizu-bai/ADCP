#define _POSIX_C_SOURCE 200809L
/* M4a-2 CPU reference: record an authentic 50-step adcp_mc_loop trajectory.
 *
 * Links the live C99 ADCP engine (no engine source is modified).  Two clean
 * interposition seams, exactly the m3_ref.c pattern:
 *   --wrap=rand   captures every rand() draw the engine makes during steps
 *                 1..50 into an exact int32_t tape (zero missed draws).
 *   --wrap=move   move() is called exactly once per step at the start of the
 *                 move phase, so its entry is a clean end-of-previous-step
 *                 checkpoint boundary.  The wrapper only snapshots state and
 *                 forwards to __real_move; it changes no behavior.
 *   --wrap=crankshaft/transmove/transopt/transmutate count events to prove the
 *                 chosen seed exercises every active move path.
 *
 * energy.c is compiled with -fno-inline so move/crankshaft/transmove/transopt/
 * transmutate stay real calls the linker can wrap.
 *
 * Two builds (see Makefile ref-m4):
 *   m4_parity_ref_orig : -DADCP_ROTAMER_CAP=20                 -> m4_parity_orig.bin
 *   m4_parity_ref_fast : -DADCP_ROTAMER_CAP=20 -DADCP_TRANSOPT_FAST=1 -> m4_parity_fast.bin
 *
 * Usage: m4_parity_ref_{orig,fast} TESTDIR OUTPATH [SEED]
 */

/* Reuse the host bridge's packing helpers (get_lib_views, pack_rotamer_table,
   pack_geom, precopy_chaint, pack_aa_bridge) and, transitively, m1_ref.c's
   pack_params / build_base / finish_chain_setup / select_maps_for_chain.  The
   bridge has no main() of its own; m1_ref.c's main is renamed inside it. */
#include "acpp_host_bridge.c"

#include "../replica.h"
#include "m4_parity_types.h"

/* ------------------------------------------------------------------ */
/* Interposed engine symbols                                           */
/* ------------------------------------------------------------------ */

int __real_rand(void);
int __real_move(Chain *, Chaint *, Biasmap *, double, double *, int, simulation_params *);
int __real_crankshaft(Chain *, Chaint *, Biasmap *, double, double, double *, simulation_params *);
int __real_transmove(Chain *, Chaint *, Biasmap *, double, double, double *, simulation_params *);
int __real_transopt(Chain *, Chaint *, Biasmap *, double, double, double *, simulation_params *, int);
void __real_transmutate(Chain *, Chaint *, Biasmap *, double, double, double *, simulation_params *);

static int g_record_rng;
static int32_t *g_tape;
static int g_tape_n;
static int g_count_events;
static int g_move_calls;
static AcM4StepCheck *g_checks;
static double (*g_step_erg)[ACPP_MAX_NAA][ACPP_MAX_NAA];
static AcAA (*g_step_aa)[ACPP_MAX_NAA];

static int64_t g_ev_crank_calls, g_ev_crank_accept;
static int64_t g_ev_transmove_calls, g_ev_transmove_accept;
static int64_t g_ev_transopt_calls, g_ev_transmutate_calls;

int __wrap_rand(void)
{
	int value = __real_rand();
	if (g_record_rng) {
		if (g_tape_n >= ACPP_M4_MAX_DRAWS) {
			fprintf(stderr, "FATAL: M4 RNG tape overflow (%d)\n", g_tape_n);
			exit(2);
		}
		g_tape[g_tape_n++] = value;
	}
	return value;
}

/* Snapshot the end-of-step state.  `step` is the 1-based step just finished.
   accept_trans is derived from the move() counter invariant: each step bumps
   exactly one of accept_counter / reject_counter / transaccept, and step 1
   resets them first, so after step s their sum is s. */
static void record_check(AcM4StepCheck *ck, Chain *chain, simulation_params *sim, int step)
{
	const int naa = chain->NAA;
	ck->accept_crank = sim->accept_counter;
	ck->reject_crank = sim->reject_counter;
	ck->accept_trans = (int64_t)step - sim->accept_counter - sim->reject_counter;
	ck->draw_cursor = g_tape_n;
	ck->ext_e = extenergy(chain);
	ck->tot_internal = totenergy(chain) - extenergy(chain)
	                   - chain->erg[(naa - 1) * naa + 0];
	ck->rank_s = g_sim.currTargetEnergy;
	ck->target_best = g_sim.targetBest;
	ck->cur_ext_k = sim->protein_model.external_k[0];
	if (g_step_erg && step >= 1 && step <= ACPP_M4_N_STEPS)
		for (int i = 0; i < naa && i < ACPP_MAX_NAA; i++)
			for (int j = 0; j < naa && j < ACPP_MAX_NAA; j++)
				g_step_erg[step - 1][i][j] = chain->erg[i * naa + j];
	if (g_step_aa && step >= 1 && step <= ACPP_M4_N_STEPS)
		for (int i = 0; i < naa && i < ACPP_MAX_NAA; i++)
			pack_aa_bridge(&g_step_aa[step - 1][i], &chain->aa[i]);
}

int move(Chain *chain, Chaint *chaint, Biasmap *bm, double logLstar,
         double *currE, int changeamp, simulation_params *sim)
{
	g_move_calls++;
	/* Entry of move() for step k holds the end-of-step-(k-1) state. */
	if (g_count_events && g_move_calls >= 2)
		record_check(&g_checks[g_move_calls - 2], chain, sim, g_move_calls - 1);
	return __real_move(chain, chaint, bm, logLstar, currE, changeamp, sim);
}

int crankshaft(Chain *c, Chaint *ct, Biasmap *bm, double ampl, double ll,
               double *ce, simulation_params *sim)
{
	int rc = __real_crankshaft(c, ct, bm, ampl, ll, ce, sim);
	if (g_count_events) { g_ev_crank_calls++; g_ev_crank_accept += (rc == 1); }
	return rc;
}

int transmove(Chain *c, Chaint *ct, Biasmap *bm, double ampl, double ll,
              double *ce, simulation_params *sim)
{
	int rc = __real_transmove(c, ct, bm, ampl, ll, ce, sim);
	if (g_count_events) { g_ev_transmove_calls++; g_ev_transmove_accept += (rc == 1); }
	return rc;
}

int transopt(Chain *c, Chaint *ct, Biasmap *bm, double ampl, double ll,
             double *ce, simulation_params *sim, int mod)
{
	if (g_count_events) g_ev_transopt_calls++;
	return __real_transopt(c, ct, bm, ampl, ll, ce, sim, mod);
}

void transmutate(Chain *c, Chaint *ct, Biasmap *bm, double ampl, double ll,
                 double *ce, simulation_params *sim)
{
	if (g_count_events) g_ev_transmutate_calls++;
	__real_transmutate(c, ct, bm, ampl, ll, ce, sim);
}

/* ------------------------------------------------------------------ */
/* Packing helpers                                                     */
/* ------------------------------------------------------------------ */

static void pack_state_full(AcPeptideState *st, Chain *chain)
{
	memset(st, 0, sizeof(*st));
	st->NAA = chain->NAA;
	st->Nchains = chain->Nchains;
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++)
		pack_aa_bridge(&st->aa[i], &chain->aa[i]);
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++)
		for (int j = 0; j < chain->NAA && j < ACPP_MAX_NAA; j++)
			st->erg[i][j] = chain->erg[i * chain->NAA + j];
	st->tot_internal = totenergy(chain) - extenergy(chain)
	                   - chain->erg[(chain->NAA - 1) * chain->NAA + 0];
	st->loc_energy = locenergy(chain);
}

static void pack_frames_full(AcReplicaFrames *fr, Chain *chain)
{
	memset(fr, 0, sizeof(*fr));
	for (int i = 0; i < chain->NAA && i < ACPP_MAX_NAA; i++)
		memcpy(fr->xaa[i], chain->xaa[i], sizeof(fr->xaa[i]));
	for (int c = 0; c <= chain->Nchains && c < ACPP_MAX_NAA; c++)
		memcpy(fr->xaa_prev[c], chain->xaa_prev[c], sizeof(fr->xaa_prev[c]));
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
	const char *testdir = argc > 1 ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const char *outpath = argc > 2 ? argv[2] : "build/m4_parity.bin";
	unsigned seed = argc > 3 ? (unsigned)strtoul(argv[3], NULL, 10) : 424242u;
	const char *seq = "pqiinrp";
#if defined(ADCP_TRANSOPT_FAST) && (ADCP_TRANSOPT_FAST == 1)
	const int mode = ACPP_M4_MODE_FAST;
#else
	const int mode = ACPP_M4_MODE_ORIG;
#endif

	if (chdir(testdir) != 0) { perror("chdir"); return 1; }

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
	/* main.c thermoset() sets thermobeta = beta1 = 1.0 for a single replica;
	   param_initialise leaves it 0, which would make exp(beta*loss)=1 and
	   accept every proposal.  Match the authentic value. */
	sim.thermobeta = 1.0;
	sim.NS = 0;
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

	AcM4Header *hdr = calloc(1, sizeof(*hdr));
	g_tape = calloc(ACPP_M4_MAX_DRAWS, sizeof(int32_t));
	g_checks = hdr->checks;
	g_step_erg = hdr->step_erg;
	g_step_aa = hdr->step_aa;
	if (!hdr || !g_tape) { fprintf(stderr, "OOM\n"); return 1; }

	pack_params(&hdr->params, &sim.protein_model);
	memcpy(hdr->rama.ramaprob, g_map.ramaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(hdr->rama.alaprob, g_map.alaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	memcpy(hdr->rama.glyprob, g_map.glyprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	LibView views[ACPP_NUM_AA_LIBS];
	get_lib_views(views);
	pack_rotamer_table(&hdr->rot, views);
	pack_geom(&hdr->geom, &sim);
	hdr->transpts.count = g_map.transPtsCount;
	memcpy(hdr->transpts.Xpts, g_map.Xpts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(hdr->transpts.Ypts, g_map.Ypts, (size_t)g_map.transPtsCount * sizeof(double));
	memcpy(hdr->transpts.Zpts, g_map.Zpts, (size_t)g_map.transPtsCount * sizeof(double));
	hdr->grid.NX = g_map.NX; hdr->grid.NY = g_map.NY; hdr->grid.NZ = g_map.NZ;
	hdr->grid.planeXY = g_map.planeXY; hdr->grid.gridTotal = g_map.gridTotal;
	hdr->grid.lower_e10 = 1;
	hdr->grid.centerX = g_map.centerX; hdr->grid.centerY = g_map.centerY; hdr->grid.centerZ = g_map.centerZ;
	hdr->grid.spacing = g_map.spacing; hdr->grid.invSpacing = g_map.invSpacing;
	hdr->grid.gridHalfX = g_map.gridHalfX; hdr->grid.gridHalfY = g_map.gridHalfY; hdr->grid.gridHalfZ = g_map.gridHalfZ;
	hdr->grid.gridMaxX = g_map.gridMaxX; hdr->grid.gridMaxY = g_map.gridMaxY; hdr->grid.gridMaxZ = g_map.gridMaxZ;
	hdr->npts = (size_t)g_map.NX * g_map.NY * g_map.NZ;

	/* Build the peptide with ADCP's own builder. */
	Chain chain; memset(&chain, 0, sizeof(chain));
	Chaint chaint; memset(&chaint, 0, sizeof(chaint));
	Biasmap biasmap; memset(&biasmap, 0, sizeof(biasmap));
	build_base(&chain, &chaint, &sim, seq, seed);
	finish_chain_setup(&chain, &sim, &biasmap);
	initialize(&chain, &chaint, &sim);
	srand(seed);
	energy_matrix_calculate(&chain, &biasmap, &sim.protein_model);

	hdr->move.use_gamma_atoms = sim.protein_model.use_gamma_atoms;
	hdr->move.fix_chi_angles = sim.protein_model.fix_chi_angles;
	hdr->move.fix_CA_atoms = sim.protein_model.fix_CA_atoms;
	hdr->move.external_type = sim.protein_model.external_potential_type;
	hdr->move.ampl = sim.amplitude;

	/* Populate the crankshaft segment lookup on a throwaway move, restoring
	   the live chain so the starting pose is intact (host-bridge convention). */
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
		memcpy(hdr->move.mc_table, sim.MC_lookup_table, (size_t)(4 * N) * sizeof(int32_t));
		memcpy(hdr->move.mc_table_n, sim.MC_lookup_table_n, sizeof(hdr->move.mc_table_n));
		memcpy(chain.aa, saved_aa, (size_t)chain.NAA * sizeof(AA));
		memcpy(chain.xaa, saved_xaa, (size_t)chain.NAA * sizeof(triplet));
		memcpy(chain.xaa_prev, saved_xprev, (size_t)(chain.Nchains + 1) * sizeof(triplet));
		memcpy(chain.erg, saved_erg, (size_t)(chain.NAA * chain.NAA) * sizeof(double));
	}

	/* Swap pool is initialized from the PRE-transmutate pose (main.c order). */
	pack_state_full(&hdr->pool_start, &chain);
	pack_frames_full(&hdr->pool_frames, &chain);

	struct adcp_replica rep;
	memset(&rep, 0, sizeof(rep));
	rep.lastIndex = 0; rep.resetIndex = 0; rep.lastGoodIndex = 0; rep.bestIndex = 0;
	rep.mutateIndex = -999999; rep.moved = 0; rep.stopSignal = 0; rep.swapInd2 = 0;
	rep.inCache = 0; rep.ind = 0; rep.currIndex = 0; rep.stuckcount = 0;
	rep.lastTargetEnergy = 9999.; rep.swapInd = 0;
	g_sim.targetBest = 99999.; g_sim.currTargetEnergy = 99999.;
	for (int i = 0; i < ADCP_REPLICA_SWAP_LENGTH + 1; i++) {
		rep.swapChains[i] = (Chain *)malloc(sizeof(Chain));
		rep.swapChains[i]->aa = NULL; rep.swapChains[i]->xaa = NULL;
		rep.swapChains[i]->erg = NULL; rep.swapChains[i]->xaa_prev = NULL;
		allocmem_chain(rep.swapChains[i], chain.NAA, chain.Nchains);
		copybetween(rep.swapChains[i], &chain);
		rep.swapEnergy[i] = 9999.;
	}
	rep.external_k = sim.protein_model.external_k[0];
	sim.protein_model.external_k[0] = rep.external_k * 0.5;

	/* Initial transmutate places the peptide into the binding pocket. */
	precopy_chaint(&chain, &chaint);
	double temp = 0.0;
	transmutate(&chain, &chaint, &biasmap, 0, 0, &temp, &sim);

	pack_state_full(&hdr->start, &chain);
	pack_frames_full(&hdr->frames, &chain);
	hdr->init_tot_internal = totenergy(&chain) - extenergy(&chain)
	                         - chain.erg[(chain.NAA - 1) * chain.NAA + 0];
	hdr->init_ext_e = extenergy(&chain);
	/* Persistent chaint->ergt state entering step 1 (carries the setup throwaway
	   crankshaft's writes); the BugCompat replay seeds w.ergt from this. */
	if (chaint.ergt)
		memcpy(hdr->init_ergt, chaint.ergt, (size_t)ACPP_MAX_NAA * ACPP_MAX_NAA * sizeof(double));
	hdr->naa = chain.NAA; hdr->nchains = chain.Nchains; hdr->n_res = chain.NAA - 1;

	/* Run exactly 50 consecutive steps: i = 1..50. */
	sim.stretch = 1;
	sim.pace = ACPP_M4_N_STEPS + 1;
	g_tape_n = 0; g_move_calls = 0;
	g_record_rng = 1; g_count_events = 1;
	adcp_mc_loop(&rep, &chain, &chaint, &biasmap, &sim);
	g_record_rng = 0; g_count_events = 0;
	record_check(&hdr->checks[ACPP_M4_N_STEPS - 1], &chain, &sim, ACPP_M4_N_STEPS);

	pack_state_full(&hdr->final_state, &chain);
	pack_frames_full(&hdr->final_frames, &chain);
	for (int k = 0; k < ACPP_POOL_SLOTS; k++) {
		hdr->pool_rank_s[k] = rep.swapEnergy[k];
		hdr->pool_tot_e[k] = totenergy(rep.swapChains[k]);
		hdr->pool_ext_e[k] = extenergy(rep.swapChains[k]);
		hdr->pool_valid[k] = (rep.swapEnergy[k] != 9999.) ? 1 : 0;
	}

	hdr->magic = ACPP_M4_MAGIC;
	hdr->mode = mode;
	hdr->n_steps = ACPP_M4_N_STEPS;
	hdr->max_naa = ACPP_MAX_NAA;
#if defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
	hdr->rotamer_cap = ADCP_ROTAMER_CAP;
#else
	hdr->rotamer_cap = 0;
#endif
	hdr->seed = (int)seed;
	hdr->transopt_fast = (mode == ACPP_M4_MODE_FAST) ? 1 : 0;
	hdr->num_draws = g_tape_n;
	hdr->ev_crank_calls = g_ev_crank_calls;
	hdr->ev_crank_accept = g_ev_crank_accept;
	hdr->ev_transmove_calls = g_ev_transmove_calls;
	hdr->ev_transmove_accept = g_ev_transmove_accept;
	hdr->ev_transopt_calls = g_ev_transopt_calls;
	hdr->ev_transmutate_calls = g_ev_transmutate_calls;
	hdr->tape_checksum = fnv1a_bytes(14695981039346656037ULL, g_tape, (size_t)g_tape_n * sizeof(int32_t));

	FILE *out = fopen(outpath, "wb");
	if (!out) { perror(outpath); return 1; }
	fwrite(hdr, sizeof(*hdr), 1, out);
	fwrite(g_tape, sizeof(int32_t), (size_t)g_tape_n, out);
	/* Dump the SELECTED maps the CPU scoring actually reads (select_maps_for_chain
	   may redirect SA/A/NA to the C map for sequences without CYS/aromatics). */
	for (int t = 0; t < 9; t++)
		fwrite(g_map.gridmapvalues[t], sizeof(double), hdr->npts, out);
	fclose(out);

	printf("M4 ref mode=%s seed=%u steps=%d draws=%d tape_checksum=0x%016llx\n",
	       mode == ACPP_M4_MODE_FAST ? "fast" : "orig2019", seed, ACPP_M4_N_STEPS,
	       g_tape_n, (unsigned long long)hdr->tape_checksum);
	printf("  events: crank_calls=%lld crank_accept=%lld transmove_calls=%lld "
	       "transmove_accept=%lld transopt_calls=%lld transmutate_calls=%lld\n",
	       (long long)g_ev_crank_calls, (long long)g_ev_crank_accept,
	       (long long)g_ev_transmove_calls, (long long)g_ev_transmove_accept,
	       (long long)g_ev_transopt_calls, (long long)g_ev_transmutate_calls);
	printf("  final: accept_crank=%lld reject_crank=%lld accept_trans=%lld "
	       "tot_internal=%.6f ext_e=%.6f rank_s=%.6f target_best=%.6f\n",
	       (long long)hdr->checks[ACPP_M4_N_STEPS - 1].accept_crank,
	       (long long)hdr->checks[ACPP_M4_N_STEPS - 1].reject_crank,
	       (long long)hdr->checks[ACPP_M4_N_STEPS - 1].accept_trans,
	       hdr->checks[ACPP_M4_N_STEPS - 1].tot_internal,
	       hdr->checks[ACPP_M4_N_STEPS - 1].ext_e,
	       hdr->checks[ACPP_M4_N_STEPS - 1].rank_s,
	       hdr->checks[ACPP_M4_N_STEPS - 1].target_best);
	printf("  wrote %s (header=%zu B, maps=%zu pts)\n", outpath, sizeof(*hdr), hdr->npts);

	for (int i = 0; i < ADCP_REPLICA_SWAP_LENGTH + 1; i++) {
		freemem_chain(rep.swapChains[i]);
		free(rep.swapChains[i]);
	}
	freemem_chain(&chain);
	freemem_chaint(&chaint);
	if (biasmap.distb) free(biasmap.distb);
	free(sim.prm);
	gridmap_free_host();
	free(g_tape);
	free(hdr);
	return 0;
}