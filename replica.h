/* replica.h -- one replica's sampling state, gathered in one place.
 *
 * Until now this lived as roughly twenty-five locals inside simulate() plus
 * two globals (g_sim.targetBest, g_sim.currTargetEnergy).  Both the K-chain
 * design and the device-resident-loop design need it explicit: a replica is
 * the unit that gets replicated, and a device kernel has no locals to keep
 * between calls.
 *
 * This is a pure gathering step.  Nothing here changes behaviour: with one
 * replica the values are the same, are assigned in the same order, and
 * make check's golden hash has to keep passing after every field moves.
 *
 * What a replica owns:
 *   - the chain and its trial copy (Chain, Chaint) -- the sampled structure
 *   - the RNG state, so K replicas in one process cannot share a stream
 *   - the annealing and stuck-detector bookkeeping
 *   - the swap pool: swapLength alternative states, their energies, and the
 *     indices that track the best, last good, last reset and last mutation
 *   - the two energies that used to be globals
 */
#ifndef ADCP_REPLICA_H
#define ADCP_REPLICA_H

/* No #include here on purpose: this codebase's headers carry no include
   guards (peptide.h, nested.h), so including one from another new header
   re-defines its types.  Include this file AFTER peptide.h, which is what
   main.c does.  Chain, Chaint and the rest come from there. */

#define ADCP_REPLICA_SWAP_LENGTH 10

struct adcp_replica {
	/* the sampled state */
	Chain			 chain;
	Chaint			 chaint;
	Chain			*trial;		/* chain2 in the old code */

	/* the two former globals.  They are one replica's running best and its
	   current target energy, so on the device they *are* g_sim: energy.h maps
	   the name to this field there, which is what makes adcp_mc_loop()'s
	   writes land in the replica rather than in a thread-local global a kernel
	   cannot have.  Nothing on the host reads this field yet -- main.c still
	   owns g_sim -- so the change of shape is invisible to the C99 build. */
	struct sim_state		 sim;

	/* annealing and stuck detection */
	double			 lastTargetEnergy;
	double			 targetBestTemp;
	int			 lastIndex;
	int			 resetIndex;
	int			 lastGoodIndex;
	int			 bestIndex;
	int			 mutateIndex;
	int			 moved;
	int			 stopSignal;
	int			 stuckcount;
	double			 external_k;	/* the annealing temperature, mutated in the loop */
	int			 noImprovHeatSteps;
	int			 noImprovStopSteps;

	/* the swap pool */
	int			 swapLength;
	int			 swapInd;
	int			 swapInd2;
	int			 swapBadSteps;
	int			 swapMutateSteps;
	int			 swapGoodSteps;
	int			 inCache;
	int			 ind;
	int			 currIndex;
	double			 swapEnergy[ADCP_REPLICA_SWAP_LENGTH + 1];
	Chain			*swapChains[ADCP_REPLICA_SWAP_LENGTH + 1];
	double			 goodEnergyDiff;
	double			 rmsdCutoff;
	char			 swapname[12];
};

/* adcp_mc_loop()'s body is in energy_device.h, which only energy.c includes on
   the host -- so main.c called it through an implicit declaration (it returns
   void, and the implicit int happened to be ignored).  Declared here rather
   than in energy.h because it takes this header's type; guarded because under
   ADCP_DEVICE it is static inline in the including unit, and a non-static
   declaration before a static definition is an error. */
#ifndef ADCP_DEVICE
void adcp_mc_loop(struct adcp_replica *rep, Chain *chain, Chaint *chaint, Biasmap *biasmap, simulation_params *sim_params);
#endif

#ifdef USE_SYCL
/* The same loop in one device launch, defined in sycl_score.cpp (A1).  Declared
   only for a SYCL build, where that translation unit exists; main.c calls it
   when ADCP_MC_DEVICE is set.  Returns 0 when the loop ran on the device. */
int adcp_mc_run_device(struct adcp_replica *rep, Chain *chain, Chaint *chaint, Biasmap *biasmap, simulation_params *sim_params);
#endif

#endif /* ADCP_REPLICA_H */
