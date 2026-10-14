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

	/* the two former globals */
	double			 targetBest;
	double			 currTargetEnergy;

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

#endif /* ADCP_REPLICA_H */
