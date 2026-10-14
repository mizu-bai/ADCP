/*
** Metropolis Monte Carlo sampling procedure for simplified polypeptides.
**
** Copyright (c) 2004 - 2008 Alexei Podtelezhnikov
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

#ifdef USE_SYCL
#include "sycl_score.h"
#endif
/* _POSIX_C_SOURCE before any include: -std=c99 sets __STRICT_ANSI__, which
   hides pthread_* and the POSIX bits we now need outside the PARALLEL build. */
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <pthread.h>
/* Diagnostics inside the sampling loop.  On the host they go where they always
   did; compiled for the device they vanish, because a kernel has no console.
   Step A0 of docs/device-resident-loop.md: separating what the loop computes
   from what it prints, which has to happen before any of it runs in a kernel. */
/* The probe machinery in probe.c (probe.h's tests()) writes files and does
   expensive reporting.  It never feeds the sampling, and its mask defaults to
   0 so the production runs do not call it at all; on the device it vanishes. */
#ifdef ADCP_DEVICE
#define ADCP_PROBE(...) ((void)0)
#else
#define ADCP_PROBE(...) tests(__VA_ARGS__)
#endif

/* ADCP_QUIET silences the diagnostics on the host as well.  It exists because
   stderr is unbuffered, so every ADCP_LOG in the stepping loop is a write(2),
   and the loop has thirty of them -- a cost the PDB hash cannot see either way
   (the log does not go into the output file). */
#if defined(ADCP_DEVICE) || defined(ADCP_QUIET)
#define ADCP_LOG(...)          ((void)0)
#define ADCP_LOGF(params, ...) ((void)0)
#else
#define ADCP_LOG(...)          fprintf(stderr, __VA_ARGS__)
#define ADCP_LOGF(params, ...) fprintf((params)->outfile, __VA_ARGS__)
#endif

#include "random16.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <signal.h>
#include <math.h>

#ifdef PARALLEL
#include <mpi.h>
#include "random16.h"
#endif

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

#define VER "ADCP 0.1, Copyright (c) Yuqi Zhang, Michel Sanner, CCSB Scripps \n\
2004 - 2010 Alexei Podtelezhnikov\n\
Nested Sampling by N.Burkoff\n"
#define USE "Usage: %s [options] [[-f] infile | SEQuenCE] [-o outfile]\n\
Options:\n\
 -f infile            input PDB file with initial conformation\n\
 or SEQuenCE          peptide sequence in ALPHA and beta states\n\
 -o outfile           redirected output file\n\
 -a ACCEPTANCE        crankshaft rotation acceptance rate\n\
 -A AMPLITUDE,FIX_AMP crankshaft rotation amplitude and whether the amplitude should be kept fixed (default is no fixing) \n\
 -b BETA1-BETA2:INT   thermodynamic beta schedule\n\
 -p STRING            undocumented custom parameters\n\
 -d vdw_model         Which vdW model to set the defaults for (default: LJ, could also be hard_cutoff and LJ_hard_cutoff)\n\
 -r PACExSTRETCH      test interval x total number\n\
 -s SEED              random seed\n\
 -t MASK,OPTIONS      hexadecimal mask of active tests\n\
 -c TEMP			  temperature (Celcius) to run serial MC simulation\n\
 \n\
 -n                   nested sampling procedure\n\
 -c	TEMP (NS)	  	  minimum temperature (Celcius)\n\
 -m NUM               number of MC moves between NS sample points\n\
 -r OUTPUTxMAX (NS)   output every OUTPUT sample point x max number of NS iterations\n\
 -C NUM,FILENAME      checkpointing: number NS iterations until checkpoint,checkpointfilename\n\
 -R N                 restart checkpointing - need -C, NUM=checkpointfile number\n"

#define M_LOG2E 1.4426950408889634074

#ifdef PARALLEL
/* parallel job parameters */
int size = 1, rank = 0;

/* set thermodynamic beta for parallel tempering replicas */
void thermoset(simulation_params *sim_params)
{
	int i;
	double beta = 1.0, factor;

	if (size > 1 && sim_params->beta2 > 0.0 && sim_params->beta1 > 0.0)
		factor = pow(sim_params->beta2 / sim_params->beta1, 1.0 / (size - 1));
	else
		factor = 1.0 - 0.5 * M_LOG2E * log(size + 1) / size;

	if (sim_params->beta1 > 0.0)
		beta = sim_params->beta1;

	for (i = 0; i < rank; i++)
		beta *= factor;

	sim_params->thermobeta = beta;
	sim_params->bstp       = factor;

	fprintf(stderr, "Rank = %d  ThermoBeta = %g\n", rank, sim_params->thermobeta);
}

void thermoswap(Chain *chain, simulation_params *sim_params)
{
	int i, j;
	static int swap = 0;
	double loss, p;
	double send[2], recv[2];
	MPI_Status status;

	swap++;

	/* who's up for a swap and what's the probability? */
	j = rand16();
	i = (j >> 8) % size;
	j = j % size;
	p = rand16();

	if ((rank != i && rank != j) || i == j)
		return;

	send[0] = sim_params->thermobeta;
	send[1] = totenergy(chain);

	if (rank == i) {
		MPI_Recv(recv, 2, MPI_DOUBLE, j, j * size + i, MPI_COMM_WORLD,
			 &status);
		MPI_Send(send, 2, MPI_DOUBLE, j, i * size + j, MPI_COMM_WORLD);
	}

	if (rank == j) {
		MPI_Send(send, 2, MPI_DOUBLE, i, j * size + i, MPI_COMM_WORLD);
		MPI_Recv(recv, 2, MPI_DOUBLE, i, i * size + j, MPI_COMM_WORLD,
			 &status);
	}

	loss = (recv[0] - send[0]) * (recv[1] - send[1]);
	if (loss < 0.0 && exp(loss) * RAND16_MAX < p)
		return;

	sim_params->thermobeta = recv[0]; /* swap */

	fprintf(stderr, "swap %d : rank %d : %g x %g <=> %g x %g\n",
		swap, rank, send[0], send[1], recv[0], recv[1]);
}

#else
void thermoset(simulation_params *sim_params)
{
	if (sim_params->beta2 > 0.0 && sim_params->beta1 > 0.0 && sim_params->pace > 0 && sim_params->stretch > 0 && sim_params->intrvl > 0)
		sim_params->bstp = pow(sim_params->beta2 / sim_params->beta1, sim_params->intrvl / ((double)sim_params->pace * sim_params->stretch));
	else
		sim_params->bstp = 1.0;

	if (sim_params->beta1 > 0.0 && sim_params->lowtemp == 0)
		sim_params->thermobeta = sim_params->beta1;
}

void thermoswap(Chain *chain, simulation_params *sim_params)
{
	static int swap = 0;
	//fprintf(stderr, "annealing %d : %g \n ", swap, sim_params->thermobeta);
	if (sim_params->bstp == 1.0)
		return;

	swap++;
	sim_params->thermobeta *= sim_params->bstp;

	fprintf(stderr, "annealing %d : %g\n", swap, sim_params->thermobeta);
}
#endif

static double calculateRMSD(Chain *chain, Chain *chain2)
{
	//return 3.5;
	double RMSD = 0;
	double dist = 0;
	for (int i = 1; i < chain->NAA; i++) {
		dist = (chain->aa[i].ca[0] - chain2->aa[i].ca[0]) * (chain->aa[i].ca[0] - chain2->aa[i].ca[0]);
		dist += (chain->aa[i].ca[1] - chain2->aa[i].ca[1]) * (chain->aa[i].ca[1] - chain2->aa[i].ca[1]);
		dist += (chain->aa[i].ca[2] - chain2->aa[i].ca[2]) * (chain->aa[i].ca[2] - chain2->aa[i].ca[2]);
		RMSD += dist;
	}
	return (RMSD / (chain->NAA - 1));
}


static void adcp_mc_loop(struct adcp_replica *rep, Chain *chain, Chaint *chaint,
			 Biasmap *biasmap, simulation_params *sim_params)
{
	unsigned int i;
	double temp;


	int swapLength		= 10;
	int noImprovHeatSteps	= 1000000;
	int noImprovStopSteps	= 10000000;
	int swapBadSteps	= 50000;
	int swapMutateSteps	= 200000;
	int swapGoodSteps	= 100000;
	double goodEnergyDiff	= 5.0;
	double rmsdCutoff	= 4;
	int annealSteps		= 10000;
	double annealFactor	= 1.02;
	double heatFactor	= 0.5;
	int swapAneal		= 1;
	int swapGoodProb	= 5000;
	int swapBadProb		= 9500;
	int swapTransMutate	= 1;
	int swapFlipChain	= 0;


		for (i = 1; i < sim_params->stretch * sim_params->pace; i++) {
			if (rep->stopSignal)
				break;
			//rep->targetBestTemp = g_sim.targetBest;
			if (!sim_params->keep_amplitude_fixed) { // potentially alter amplitude
				if ((i % 1000000 == 1 && i < 10000000) || (i % 10000000 == 1)) {
					energy_matrix_print(rep->swapChains[swapLength], biasmap, &(sim_params->protein_model));
					/* This bit ensures the amplitude of the moves
					is independent of the chain's history*/
					//copybetween(chain2, chain);
					move(chain, chaint, biasmap, 0.0, &temp, -1, sim_params);
					//for (j = 1; (j < sim_params->pace || j < 1024); j++) {
					//	move(chain2, chaint, biasmap, 0.0, &temp, 1, sim_params);
					//}
				} else {
					rep->moved = move(chain, chaint, biasmap, 0, &temp, 0, sim_params);
				}
			}

			if (rep->moved && adcp_rand(chain) % 1000 < 10)
				transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 0);

			rep->inCache		       = 0;
			rep->currIndex	       = i;
			g_sim.currTargetEnergy = sim_params->protein_model.opt_totE_weight * totenergy(chain) + sim_params->protein_model.opt_extE_weight * extenergy(chain) + sim_params->protein_model.opt_firstlastE_weight * locenergy(chain);

			//do a hard minimization if energy is good
			if (g_sim.currTargetEnergy - g_sim.targetBest <= goodEnergyDiff) {
				// also do a hard minimization
				transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
				// update the energy
				g_sim.currTargetEnergy = sim_params->protein_model.opt_totE_weight * totenergy(chain) + sim_params->protein_model.opt_extE_weight * extenergy(chain) + sim_params->protein_model.opt_firstlastE_weight * locenergy(chain);
			}

			if (sim_params->protein_model.external_k[0] < rep->external_k && rep->currIndex % annealSteps == 0) {
				sim_params->protein_model.external_k[0] = annealFactor * sim_params->protein_model.external_k[0];
				//ADCP_LOG( "annealing %g \n", sim_params->protein_model.external_k[0]);
			} else if (sim_params->protein_model.external_k[0] > rep->external_k) {
				ADCP_LOG( "annealing complete \n");
				sim_params->protein_model.external_k[0] = rep->external_k;
			}

			if (g_sim.currTargetEnergy - rep->lastTargetEnergy < 0.001 && g_sim.currTargetEnergy - rep->lastTargetEnergy > -0.001) {
				rep->stuckcount++;
				if (rep->stuckcount >= 1000) {
					rep->swapInd = adcp_rand(chain) % (swapLength + 1);
					{
						int cand = rep->swapInd;
						int swapTries = 1000;
						while (swapTries-- > 0) {
							if (rep->swapEnergy[cand] <  g_sim.currTargetEnergy)
								break;
							cand = adcp_rand(chain) % (swapLength + 1);
						}
						rep->swapInd = cand;
					}
					//rep->swapInd = swapLength;
					ADCP_LOG( "swap out stuck curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
					copybetween(chain, rep->swapChains[rep->swapInd]);
					rep->lastTargetEnergy = rep->swapEnergy[rep->swapInd];
					rep->lastIndex	 = rep->currIndex;
					rep->stuckcount	 = 0;
				}
				continue;
			} else {
				rep->stuckcount	 = 0;
				rep->lastTargetEnergy = g_sim.currTargetEnergy;
			}
			//best energy found
			if (g_sim.currTargetEnergy - g_sim.targetBest < -0.001) {
				//reset temp;
				if (sim_params->protein_model.external_k[0] != rep->external_k && rep->currIndex > 100000) {
					ADCP_LOG( "best energy found, reset temp\n");
					sim_params->protein_model.external_k[0] = rep->external_k;
				}

				//record energy and reset indices;
				rep->resetIndex    = rep->currIndex;
				rep->bestIndex     = rep->currIndex;
				rep->lastIndex     = rep->currIndex;
				rep->lastGoodIndex = rep->currIndex;
				//write to swap pool
				for (rep->ind = 0; rep->ind < swapLength; rep->ind++) {
					if (rep->swapEnergy[rep->ind] == 9999.)
						rep->swapInd = rep->ind;
					if (calculateRMSD(rep->swapChains[rep->ind], chain) < rmsdCutoff) {
						rep->inCache = 1;
						//ADCP_LOG( "rep->inCache");
						if (g_sim.currTargetEnergy < rep->swapEnergy[rep->ind]) {
							//ADCP_LOG( "rep->inCache %d \n",rep->ind);
							g_sim.targetBest = g_sim.currTargetEnergy;
							ADCP_LOG( "swap between best curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->ind], g_sim.targetBest);
							copybetween(rep->swapChains[rep->ind], chain);
							rep->swapEnergy[rep->ind] = g_sim.currTargetEnergy;
							//sprintf(rep->swapname, "swap%d.pdb", rep->ind);
							//swapFile = fopen(rep->swapname, "w+");
							//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
						}
						break;
					}
				}
				if (rep->inCache != 1) {
					if (rep->swapEnergy[rep->swapInd] != 9999.) {
						rep->swapInd	 = adcp_rand(chain) % swapLength;
						rep->swapInd2 = adcp_rand(chain) % swapLength;
						rep->swapInd	 = rep->swapEnergy[rep->swapInd] > rep->swapEnergy[rep->swapInd2] ? rep->swapInd : rep->swapInd2;
					}

					//sprintf(rep->swapname, "swap%d.pdb", rep->swapInd);
					//swapFile = fopen(rep->swapname, "w+");
					//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
					//fclose(rep->swapname);
					//copybetween(chain, rep->swapChains[rep->swapInd]);
					if (rep->swapEnergy[rep->swapInd] < 0) {
						ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
						ADCP_PROBE(rep->swapChains[rep->swapInd], biasmap, sim_params->tmask, sim_params, 0x11, NULL);
					}

					ADCP_LOG( "swap in best curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
					copybetween(rep->swapChains[rep->swapInd], rep->swapChains[swapLength]);
					rep->swapEnergy[rep->swapInd] = rep->swapEnergy[swapLength];
					//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
					//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
					//copybetween(rep->swapChains[rep->swapInd2], rep->swapChains[swapLength]);
					//rep->swapEnergy[rep->swapInd2] = rep->swapEnergy[swapLength];
				}
				g_sim.targetBest = g_sim.currTargetEnergy;
				//write out best solutions to output pdb
				if (g_sim.currTargetEnergy < 0) {
					ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
					ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
				}

				//write to last element of swap pool;
				copybetween(rep->swapChains[swapLength], chain);
				rep->swapEnergy[swapLength] = g_sim.currTargetEnergy;
				//sprintf(rep->swapname, "swap%d.pdb", swapLength);
				//swapFile = fopen(rep->swapname, "w+");
				//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
				//fclose(rep->swapname);
			} else if ((rep->currIndex - rep->bestIndex) > noImprovStopSteps) {
				ADCP_LOG( "No improvement after %d runs last best %d, stops here.\n", i, rep->bestIndex);
				rep->stopSignal = 1;
				break;
			} else if ((rep->currIndex - rep->resetIndex) > noImprovHeatSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps && sim_params->protein_model.external_k[0] == rep->external_k) {
				sim_params->protein_model.external_k[0] = rep->external_k * heatFactor;
				ADCP_LOG( "No improvement after %d, Heat up system\n", noImprovHeatSteps);
				rep->swapInd = adcp_rand(chain) % (swapLength + 1);
				{
					int cand = rep->swapInd;
					int swapTries = 1000;
					while (swapTries-- > 0) {
						if (rep->swapEnergy[cand] <= g_sim.targetBest + goodEnergyDiff)
							break;
						cand = adcp_rand(chain) % (swapLength + 1);
					}
					rep->swapInd = cand;
				}
				//ADCP_LOG( "swap in best %d \n", rep->swapInd);
				//rep->swapInd = swapLength;

				copybetween(chain, rep->swapChains[rep->swapInd]);

				if (swapTransMutate == 1 && adcp_rand(chain) % 10000 > swapBadProb) {
					ADCP_LOG( "heat and transmutate curr %g best %g curriter %d \n", g_sim.currTargetEnergy, g_sim.targetBest, i);
					transmutate(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					rep->mutateIndex = rep->currIndex;
				} else if (adcp_rand(chain) % 100 < 0 && g_sim.targetBest < 0 && swapFlipChain) {
					ADCP_LOG( "before flip %g \n", extenergy(chain));
					rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					ADCP_LOG( "after flip %g \n", extenergy(chain));
					rep->mutateIndex = rep->currIndex;
				}
				rep->lastGoodIndex = rep->currIndex;
				rep->resetIndex    = rep->currIndex;
				rep->lastIndex     = rep->currIndex;
				ADCP_LOG( "swap out no improv curr %g swap %g best %g \n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
			}
			// good energy found
			else if (g_sim.currTargetEnergy - g_sim.targetBest <= goodEnergyDiff) {
				// check RMSD with the swapping pool
				for (rep->ind = 0; rep->ind < swapLength; rep->ind++) {
					if (rep->swapEnergy[rep->ind] == 9999.)
						rep->swapInd = rep->ind;
					// it is within the clusters
					if (calculateRMSD(rep->swapChains[rep->ind], chain) < rmsdCutoff) {
						rep->inCache = 1;
						// update the energy and swap in if curr has better energy
						if (g_sim.currTargetEnergy < rep->swapEnergy[rep->ind]) {
							copybetween(rep->swapChains[rep->ind], chain);
							ADCP_LOG( "swap between good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->ind], g_sim.targetBest);
							rep->swapEnergy[rep->ind] = g_sim.currTargetEnergy;
							//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
							//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
							//sprintf(rep->swapname, "swap%d.pdb", rep->ind);
							//swapFile = fopen(rep->swapname, "w+");
							//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
							rep->lastGoodIndex = rep->currIndex;
						}
						break;
					}
				}
				// it is a new cluster, swap in
				if (rep->inCache != 1) {
					if (rep->swapEnergy[rep->swapInd] != 9999.) {
						rep->swapInd	 = adcp_rand(chain) % swapLength;
						rep->swapInd2 = adcp_rand(chain) % swapLength;
						rep->swapInd	 = rep->swapEnergy[rep->swapInd] > rep->swapEnergy[rep->swapInd2] ? rep->swapInd : rep->swapInd2;
					}
					if (rep->swapEnergy[rep->swapInd] > g_sim.currTargetEnergy) {
						//copybetween(chain, rep->swapChains[rep->swapInd]);
						ADCP_LOG( "swap in good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
						//sprintf(rep->swapname, "swap%d.pdb", rep->swapInd);
						//swapFile = fopen(rep->swapname, "w+");
						//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
						//fclose(rep->swapname);
						if (rep->swapEnergy[rep->swapInd] < 0) {
							ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
							ADCP_PROBE(rep->swapChains[rep->swapInd], biasmap, sim_params->tmask, sim_params, 0x11, NULL);
						}
						copybetween(rep->swapChains[rep->swapInd], chain);
						rep->swapEnergy[rep->swapInd] = g_sim.currTargetEnergy;
						//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
						//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
						rep->lastGoodIndex = rep->currIndex;
					}
				}

				if (rep->currIndex - rep->lastGoodIndex > swapGoodSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps && adcp_rand(chain) % 10000 < swapGoodProb) {
					if (swapAneal || rep->external_k == sim_params->protein_model.external_k[0]) {
						rep->swapInd = adcp_rand(chain) % (swapLength + 1);
						{
							int cand = rep->swapInd;
							int swapTries = 1000;
							while (swapTries-- > 0) {
								if (rep->swapEnergy[cand] <= g_sim.currTargetEnergy)
									break;
								cand = adcp_rand(chain) % (swapLength + 1);
							}
							rep->swapInd = cand;
						}
						//rep->swapInd = swapLength;
						ADCP_LOG( "swap out good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
						copybetween(chain, rep->swapChains[rep->swapInd]);
						if (adcp_rand(chain) % 100 < 10 && g_sim.targetBest < 0 && swapFlipChain) {
							ADCP_LOG( "before flip %g \n", extenergy(chain));
							rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
							transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
							ADCP_LOG( "after flip %g \n", extenergy(chain));
							rep->mutateIndex = rep->currIndex;
						}
						rep->lastGoodIndex = rep->currIndex;
						//sim_params->protein_model.external_k[0] = rep->external_k;
					}
				}
				rep->lastIndex = rep->currIndex;
			} else if (rep->currIndex - rep->lastIndex > swapBadSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps) {
				if (adcp_rand(chain) % 10000 < swapBadProb) {
					if (swapAneal || rep->external_k == sim_params->protein_model.external_k[0]) {
						//energy_matrix_print(chain, biasmap, &(sim_params->protein_model));
						rep->swapInd = adcp_rand(chain) % (swapLength + 1);
						{
							int cand = rep->swapInd;
							int swapTries = 1000;
							while (swapTries-- > 0) {
								if (rep->swapEnergy[cand] - g_sim.targetBest <= goodEnergyDiff)
									break;
								cand = adcp_rand(chain) % (swapLength + 1);
							}
							rep->swapInd = cand;
						}
						//rep->swapInd = swapLength;
						ADCP_LOG( "swap out bad curr %g swap %g best %g curriter %d \n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest, i);
						copybetween(chain, rep->swapChains[rep->swapInd]);
						if (adcp_rand(chain) % 100 < 0 && g_sim.targetBest < 0 && swapFlipChain) {
							ADCP_LOG( "before flip %g \n", extenergy(chain));
							rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
							transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
							ADCP_LOG( "after flip %g \n", extenergy(chain));
							rep->mutateIndex = rep->currIndex;
						}

						rep->lastIndex = rep->currIndex;
						//sim_params->protein_model.external_k[0] = rep->external_k;
					}
				} else if (swapTransMutate == 1) {
					//energy_matrix_print(chain, biasmap, &(sim_params->protein_model));
					rep->swapInd = adcp_rand(chain) % (swapLength + 1);
					{
						int cand = rep->swapInd;
						int swapTries = 1000;
						while (swapTries-- > 0) {
							if (rep->swapEnergy[cand] <= g_sim.currTargetEnergy)
								break;
							cand = adcp_rand(chain) % (swapLength + 1);
						}
						rep->swapInd = cand;
					}
					//rep->swapInd = swapLength;
					ADCP_LOG( "transmutate bad curr %g best %g curriter %d \n", g_sim.currTargetEnergy, g_sim.targetBest, i);
					copybetween(chain, rep->swapChains[rep->swapInd]);
					transmutate(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					//flipChain(chain, chaint, biasmap, 0, 0, &temp, sim_params);

					rep->lastIndex   = rep->currIndex;
					rep->mutateIndex = rep->currIndex;
				}
			}
		}
}

void simulate(Chain *chain, Chaint *chaint, Biasmap *biasmap, simulation_params *sim_params)
{
	unsigned int i, j, k = sim_params->intrvl;
	double temp;
	Chain *chain2	 = (Chain *)malloc(sizeof(Chain));
	chain2->aa	 = NULL;
	chain2->xaa	 = NULL;
	chain2->erg	 = NULL;
	chain2->xaa_prev = NULL;
	allocmem_chain(chain2, chain->NAA, chain->Nchains);

	energy_matrix_print(chain, biasmap, &(sim_params->protein_model));
	//stop("I will stop here,\n");
	if (sim_params->protein_model.opt == 1) {
		// g_sim.targetBest and g_sim.currTargetEnergy are two global variables
		g_sim.targetBest       = 99999.;
		g_sim.currTargetEnergy = 99999.;
		/* One replica's state, gathered in replica.h: the chain, the RNG, the
		   annealing bookkeeping and the swap pool.  Fields move here one at a
		   time; behaviour is unchanged and make check's hash has to hold. */
		struct adcp_replica rep;
		/* The declarations these replaced carried initial values; a struct does
		   not, and make check caught exactly that.  Same values, same order. */
		rep.lastIndex	    = 0;
		rep.resetIndex	    = 0;
		rep.lastGoodIndex   = 0;
		rep.bestIndex	    = 0;
		rep.mutateIndex	    = -999999;
		rep.moved	    = 0;
		rep.stopSignal	    = 0;
		rep.swapInd2	    = 0;
		rep.inCache	    = 0;
		rep.ind		    = 0;
		rep.currIndex	    = 0;
		rep.stuckcount	    = 0;
		rep.targetBestTemp = g_sim.targetBest;	/* moved into the replica (A0) */
		//double targetBestPrev = g_sim.targetBest;
		rep.lastTargetEnergy = 9999.;	/* moved into the replica (A0) */
		rep.swapInd = 0;	/* moved into the replica (A0) */
		int swapLength		= 10; //size of swapping pool
		FILE *swapFile		= NULL;
		sprintf(rep.swapname, "swap%d.pdb", swapLength);

		/*optimizing parameters*/
		int noImprovHeatSteps = 1000000;
		int noImprovStopSteps = 10000000;
		int swapBadSteps      = 50000;
		int swapMutateSteps   = 200000;
		int swapGoodSteps     = 100000;
		/* Energy window, in kT, used in two places: whether a conformation is
		   close enough to the best to be worth a transopt() hard minimisation,
		   and which poses the swap pool will accept.

		   The paper's value is 3 kcal/mol -- 3 / 0.59219 = 5.07 -- and it pairs
		   with swapGoodSteps below, which is the paper's "100 000 consecutive
		   poses worse than the best" restart rule.  The two were tuned together
		   and changing one without the other redefines when a search restarts.

		   This was briefly lowered to 1.0 to avoid the transopt() calls it
		   gates, which cost about 2.5x the runtime on 1H6W.  That was a
		   mistake.  Over four seeds the final energies looked like a wash, but
		   over twenty runs it wrecks the sampling reach -- the backbone RMSD of
		   the closest model found in 20 runs x 1M steps:

		                    goodEnergyDiff=1.0   goodEnergyDiff=5.0
		        3UPV              2.1 A                0.7 A
		        3NJG              3.2 A                1.6 A
		        1ELW              2.2 A                1.4 A
		        2HPL              0.9 A                1.1 A
		        3D1E              1.2 A                0.6 A

		   and the top-1 DockQ on 3UPV goes from 0.230 to 0.905.  The extra
		   runtime buys the search that finds the native basin, so it is not
		   waste. */
		double goodEnergyDiff = 5.0;
		double rmsdCutoff     = 4;     // swapping clusters rmsd cutoff
		double heatFactor     = 0.5;   // starting temp while annealing
		double annealFactor   = 1.02;  // 2 = 1.02^35 = 1.015^47 = 1.012^58 = 2 ,first 35 *10000 to reach room temperature
		int annealSteps	      = 10000; //temp change step in annealing
		int swapAneal	      = 1;     //swapping while annealing, 0 false, 1 true.
		int swapGoodProb      = 5000;  //chance of swapping a good pose after swapGoodSteps, out of 10000
		int swapBadProb	      = 9500;  //chance of swapping a bad pose after swapBadSteps, out of 10000
		int initTransMutate   = 0;     //initialize with randomize translation
		int swapTransMutate   = 1;     //transMutate during simulation
		int swapFlipChain     = 0;     //flipChain during simulation

		if (sim_params->infile == NULL)
			initTransMutate = 1; //default for seq input initialize with randomize translation

		//initialize swapping pool, last element is with the best energy
		for (i = 0; i < swapLength + 1; i++) {
			rep.swapChains[i]		= (Chain *)malloc(sizeof(Chain));
			rep.swapChains[i]->aa	= NULL;
			rep.swapChains[i]->xaa	= NULL;
			rep.swapChains[i]->erg	= NULL;
			rep.swapChains[i]->xaa_prev = NULL;
			allocmem_chain(rep.swapChains[i], chain->NAA, chain->Nchains);
			copybetween(rep.swapChains[i], chain);
			rep.swapEnergy[i] = 9999.;
		}
		//hack, external2_k overwrite rep.external_k
		if (sim_params->protein_model.external_potential_type2 == 4)
			sim_params->protein_model.external_k[0] = sim_params->protein_model.external_k2[0];
		rep.external_k = sim_params->protein_model.external_k[0];	/* moved into the replica (A0) */
		sim_params->protein_model.external_k[0] = rep.external_k * heatFactor;
		if (initTransMutate == 1) {
			ADCP_LOG( "initial transmutate %s \n", sim_params->sequence);
			transmutate(chain, chaint, biasmap, 0, 0, &temp, sim_params);
		}

		ADCP_LOG( "begin run with pace %d stretch %d \n", sim_params->pace, sim_params->stretch);
		adcp_mc_loop(&rep, chain, chaint, biasmap, sim_params);
		//clean up
		for (i = 0; i < swapLength + 1; i++) {
			ADCP_LOGF(sim_params, "-+- %5d CLUSTERS BLOCK %5d -+-\n", swapLength + 1, i);
			ADCP_PROBE(rep.swapChains[i], biasmap, sim_params->tmask, sim_params, 0x11, NULL);
			freemem_chain(rep.swapChains[i]);
			free(rep.swapChains[i]);
		}

	}
	/* regular MC with bestE recorded */
	else if (sim_params->protein_model.opt == 3) {
		//double targetBestPrev = g_sim.targetBest;
		double targetBestTemp	= g_sim.targetBest;
		g_sim.targetBest	= 9999.;
		double currTE		= 99999.;
		double lastTargetEnergy = 99999.;
		for (i = 1; i < sim_params->stretch; i++) {
			targetBestTemp = g_sim.targetBest;
			if (!sim_params->keep_amplitude_fixed) { // potentially alter amplitude
				if ((i % 100 == 1 && i < 1000) || (i % 1000 == 1)) {
					/* This bit ensures the amplitude of the moves
					is independent of the chain's history*/
					copybetween(chain2, chain);
					move(chain2, chaint, biasmap, 0.0, &temp, -1, sim_params);
					for (j = 1; (j < sim_params->pace || j < 1024); j++) {
						move(chain2, chaint, biasmap, 0.0, &temp, 1, sim_params);
					}
				}
			}
			g_sim.targetBest = targetBestTemp;
			for (j = 1; (j < sim_params->pace || j < 1024); j++) {
				//targetBestPrev = g_sim.targetBest;
				move(chain, chaint, biasmap, 0, &temp, 0, sim_params);
				currTE = sim_params->protein_model.opt_totE_weight * totenergy(chain) + sim_params->protein_model.opt_extE_weight * extenergy(chain) + sim_params->protein_model.opt_firstlastE_weight * locenergy(chain);
				//currTE = targetenergy(chain);
				if (currTE - g_sim.targetBest < 0.0) {
					ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
					ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
					//lastTargetEnergy = currTE;
					g_sim.targetBest = currTE;
					//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), "Gary_Hack.pdb", totenergy(chain));
				}
			}
			ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
			ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
			//lastTargetEnergy = currTE;
			/* annealing or tempering swap */
			if (--k == 0) {
				thermoswap(chain, sim_params);
				k = sim_params->intrvl;
			}
		}
	}
	/*original MC implementation*/
	else {
		for (i = 1; i <= sim_params->stretch; i++) {
			if (!sim_params->keep_amplitude_fixed) { // potentially alter amplitude
				if ((i % 100 == 1 && i < 1000) || (i % 1000 == 1)) {
					/* This bit ensures the amplitude of the moves
					is independent of the chain's history*/
					copybetween(chain2, chain);
					move(chain2, chaint, biasmap, 0.0, &temp, -1, sim_params);
					for (j = 1; (j < sim_params->pace || j < 1024); j++) {
						move(chain2, chaint, biasmap, 0.0, &temp, 1, sim_params);
					}
				}
			}
			//		for (j = 1; (j < sim_params->pace || j < 1024); j++) {
			for (j = 0; j < sim_params->pace; j++) {
				//sim_params->NS = 1;temp = totenergy(chain);
				move(chain, chaint, biasmap, 0, &temp, 0, sim_params);
				/* annealing or tempering swap */
				if (--k == 0) {
					for (int t = 0; t < sim_params->nswap_per_try; t++) {
						thermoswap(chain, sim_params);
					}
					k = sim_params->intrvl;
				}
			}
#ifdef PARALLEL
			//uncomment this part if you want the energies of each replica
			static FILE *fptr;
			if (fptr == NULL) {
				char filename[1024];
				sprintf(filename, "%d.temp", rank);
				fptr = fopen(filename, "w");
				fprintf(fptr, "#T: %f\n", 1000.0 / (1.9858775 * sim_params->thermobeta) - 273.15);
			}
			fprintf(fptr, "%f %f\n", sim_params->thermobeta, totenergy(chain));

			static FILE *fptr_pdb;
			if (fptr_pdb == NULL) {
				char filename_pdb[1024];
				sprintf(filename_pdb, "%d.pdb", rank);
				fptr_pdb = fopen(filename_pdb, "w");
				fprintf(fptr_pdb, "#T: %f\n", 1000.0 / (1.9858775 * sim_params->thermobeta) - 273.15);
				double tttt = totenergy(chain);
				pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), fptr_pdb, &tttt);
			}
			fprintf(fptr, "%f %f\n", sim_params->thermobeta, totenergy(chain));

			if (sim_params->thermobeta != sim_params->beta1)
				continue;
#endif
			ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
			ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
		}
	}
	freemem_chain(chain2);
	free(chain2);
}

char *read_options(int argc, char *argv[], simulation_params *sim_params)
{
	unsigned int pace = 0, stretch = 16, tmask = 0x0, seed = 0;
	double thermobeta;
	int lowtemp;
	double beta1 = 1.0, beta2 = 0.0; //, bstp = 1.0;
	unsigned int intrvl	   = 16384;
	unsigned int nswap_per_try = 16384;
	int NS			   = 0; //1 = yes
	int iter_max		   = 1000;
	int num_NS_per_checkpoint  = 0;
	char checkpoint_filename[256];
	int checkpoint_counter	    = 0;
	int checkpoint		    = 0;
	int restart_from_checkpoint = 0;

	int i, opt;
	char *retval				      = NULL;
	double acceptance_rate			      = sim_params->acceptance_rate;
	double amplitude			      = sim_params->amplitude;
	int keep_amplitude_fixed		      = sim_params->keep_amplitude_fixed;
	char error_string[DEFAULT_LONG_STRING_LENGTH] = "";

	for (i = 1; i < argc; i++) {
		if (argv[i][0] != '-') {
			//if (freopen(argv[i], "r", stdin) == NULL)
			//try to open file
			if ((sim_params->infile = fopen(argv[i], "r")) == NULL)
				//failed: it must be a sequence
				retval = argv[i];
			else if (sim_params->infile_name)
				free(sim_params->infile_name);
			copy_string(&(sim_params->infile_name), argv[i]);
			continue;
		}

		opt = argv[i][1];
		if (++i >= argc && opt != 'n')
			opt = 0;

		switch (opt) {
		case 'a':
			sscanf(argv[i], "%lf", &acceptance_rate);
			if (acceptance_rate > 1.0 || acceptance_rate <= 0.0) {
				ADCP_LOG( "Acceptance rate must be between 0.0 and 1.0, setting it to 0.5\n");
				acceptance_rate = 0.5;
			}
			sim_params->acceptance_rate = acceptance_rate;

			break;
		case 'A': //amplitude
			sscanf(argv[i], "%lf,%d", &amplitude, &keep_amplitude_fixed);
			if (amplitude > 0.0 || amplitude <= -M_PI) {
				ADCP_LOG( "Amplitude must be between -PI and 0.0, setting it to -0.25\n");
				amplitude = -0.25;
			}
			sim_params->amplitude		 = amplitude;
			sim_params->keep_amplitude_fixed = keep_amplitude_fixed;
			break;
		case 'b':
			sscanf(argv[i], "%lf-%lf:%u,%u", &beta1, &beta2, &intrvl, &nswap_per_try);
			sim_params->beta1	  = beta1;
			sim_params->beta2	  = beta2;
			sim_params->intrvl	  = intrvl;
			sim_params->nswap_per_try = nswap_per_try;
			break;
		case 'c':
			sscanf(argv[i], "%lf", &thermobeta);
			thermobeta	       = 298.0 / (thermobeta + 273.0);
			lowtemp		       = 1;
			sim_params->thermobeta = thermobeta;
			sim_params->lowtemp    = lowtemp;
			break;
		case 'C':
			sscanf(argv[i], "%d,%256s", &num_NS_per_checkpoint, checkpoint_filename);
			checkpoint			  = 1;
			sim_params->num_NS_per_checkpoint = num_NS_per_checkpoint;
			sim_params->checkpoint_filename	  = (char *)realloc(sim_params->checkpoint_filename, DEFAULT_SHORT_STRING_LENGTH);
			strcpy(sim_params->checkpoint_filename, checkpoint_filename);
			sim_params->checkpoint = checkpoint;
			break;
		case 'f':
			//if (freopen(argv[i], "r", stdin) == NULL)
			//try to open file
			if ((sim_params->infile = fopen(argv[i], "r")) == NULL)
				//failed: it must be a sequence
				retval = argv[i];
			else if (sim_params->infile_name)
				free(sim_params->infile_name);
			copy_string(&(sim_params->infile_name), argv[i]);
			break;
		case 'm':
			sscanf(argv[i], "%u", &iter_max);
			sim_params->iter_max = iter_max;
			break;
		case 'M':
			sscanf(argv[i], "%u", &(sim_params->number_initial_MC));
			break;
		case 'n':
			NS	       = 1;
			sim_params->NS = NS;
			i--;
			break;
		case 'o':
			//freopen(argv[i], "w", stdout);
			if ((sim_params->outfile = fopen(argv[i], "w")) == NULL)
				stop("Could not open output file.\n");
			else if (sim_params->outfile_name)
				free(sim_params->outfile_name);
			copy_string(&(sim_params->outfile_name), argv[i]);
			break;
		case 'p':
			if (sim_params->prm)
				free(sim_params->prm);
			copy_string(&sim_params->prm, argv[i]);
			break;
		case 'd':
			if (strcmp(argv[i], "hard_cutoff") == 0) {
				sim_params->protein_model.vdw_potential = HARD_CUTOFF_VDW_POTENTIAL;
				set_hard_cutoff_default_params(&(sim_params->protein_model));
			} else if (strcmp(argv[i], "lj") == 0) {
				sim_params->protein_model.vdw_potential = LJ_VDW_POTENTIAL;
				set_lj_default_params(&(sim_params->protein_model));
			} else if (strcmp(argv[i], "lj_hard_cutoff") == 0) {
				sim_params->protein_model.vdw_potential = LJ_VDW_POTENTIAL;
				set_lj_default_params(&(sim_params->protein_model));
				sim_params->protein_model.vdw_lj_neighbour_hard = 1;
				sim_params->protein_model.vdw_lj_hbonded_hard	= 1;
			} else {
				sprintf(error_string, "Unknown value for vdW potential model (%s).  It must be one of hard_cutoff and lj.", argv[i]);
				stop(error_string);
			}
			break;
		case 'r':
			sscanf(argv[i], "%ux%u", &pace, &stretch);
			sim_params->pace    = pace;
			sim_params->stretch = stretch;
			break;
		case 'R':
			sscanf(argv[i], "%d", &checkpoint_counter);
			if (checkpoint_counter != -1) {
				restart_from_checkpoint		    = 1;
				sim_params->checkpoint_counter	    = checkpoint_counter;
				sim_params->restart_from_checkpoint = restart_from_checkpoint;
			}
			break;
		case 's':
			sscanf(argv[i], "%u", &seed);
			sim_params->seed = seed;
			break;
		case 't':
			sscanf(argv[i], "%x", &tmask);
			sim_params->tmask = tmask;
			break;
		default:
			ADCP_LOG( VER USE PARAM_USE, argv[0]);
			helps();
			exit(EXIT_FAILURE);
		}
	}

	if (sim_params->seq)
		free(sim_params->seq);
	copy_string(&(sim_params->seq), retval);

	return sim_params->seq;
}

void graceful_exit(int sig)
{
	exit(EXIT_FAILURE); /* flushes streams too */
}

void single_point_test(Chain *chain, Chaint *chaint, Biasmap *biasmap, simulation_params *sim_params, unsigned int i)
{
	//ADCP_LOG("SINGLE POINT\n");
	//ADCP_LOG("XAA\n");
	//for (int i = 1; i < chain->NAA; i++) {
	//	for (int j=0; j<3; j++) {
	//		for (int k=0; k<3; k++) {
	//			ADCP_LOG("%g ",chain->xaa[i][j][k]);
	//		}
	//	}
	//	ADCP_LOG("\n");
	//}
	//ADCP_LOG("END XAA\n");

	/* correct peptide if needed */
	if (sim_params->protein_model.fixit)
		fixpeptide(chain->aa, chain->NAA, &(sim_params->protein_model)); // PEPTIDE MODIFICATION!!
	chkpeptide(chain->aa, chain->NAA, &(sim_params->protein_model));
	update_sim_params_from_chain(chain, sim_params); // updating NAA and seq

	biasmap_initialise(chain, biasmap, &(sim_params->protein_model));
	energy_matrix_calculate(chain, biasmap, &(sim_params->protein_model));

	/* tests before projecting the peptide onto the CRANKITE model */
	ADCP_LOGF(sim_params, "-+- PLAY BLOCK %5d -+-\n", i);
	//	ADCP_LOGF(sim_params,"-+- before init %5d -+-\n", i);
	ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x1, NULL);
	//	ADCP_LOGF(sim_params,"-+- end before init %5d -+-\n", i);

	initialize(chain, chaint, sim_params); // PEPTIDE MODIFICATION!!
	/* tests before projecting the peptide onto the CRANKITE model */
	energy_matrix_calculate(chain, biasmap, &(sim_params->protein_model));
	//	ADCP_LOGF(sim_params,"-+- after init %5d -+-\n", i);
	ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x10, NULL);
	//	ADCP_LOGF(sim_params,"-+- end after init %5d -+-\n", i);
}

void set_random_seed(simulation_params *sim_params)
{
	if (sim_params->seed == 0)
		sim_params->seed = (unsigned int)time(NULL);

	/*random seed*/
#ifdef PARALLEL
	srand(sim_params->seed + 257 * rank); /* asynchronous RNG */
	/* if MC, not NS, broadcast synchronous RNG */
	if (!sim_params->NS) {
		MPI_Bcast(&(sim_params->seed), 1, MPI_UNSIGNED, 0, MPI_COMM_WORLD);
		srand16(sim_params->seed); /* synchronous RNG */
	}
#else
	srand(sim_params->seed);
#endif
}

void AD_init(Chain *chain, simulation_params *sim_params)
{
	if (sim_params->protein_model.external_potential_type == 5) {
		int hasCYS  = 0;
		int hasAroC = 0;
		int hasNA   = 0;
		for (int i = 1; i < chain->NAA; i++) {
			if (chain->aa[i].id == 'C')
				hasCYS = 1;
			if (chain->aa[i].id == 'F' || chain->aa[i].id == 'Y' || chain->aa[i].id == 'H')
				hasAroC = 1;
			if (chain->aa[i].id == 'H')
				hasNA = 1;
		}

		transpts_initialise();
		gridbox_initialise();
		gridmap_shm_init(9, g_map.NX, g_map.NY, g_map.NZ);
		/* elements are 0:C, 1:N, 2:O, 3:HD, 4:SA, 5:CA, 6:NA ,7:elec 8:desolv      */
		gridmap_initialise("rigidReceptor.C.map", 0);
		gridmap_initialise("rigidReceptor.N.map", 1);
		gridmap_initialise("rigidReceptor.OA.map", 2);
		gridmap_initialise("rigidReceptor.HD.map", 3);
		if (hasCYS)
			gridmap_initialise("rigidReceptor.SA.map", 4);
		else
			gridmap_initialise("rigidReceptor.C.map", 4);
		if (hasAroC)
			gridmap_initialise("rigidReceptor.A.map", 5);
		else
			gridmap_initialise("rigidReceptor.C.map", 5);
		if (hasNA)
			gridmap_initialise("rigidReceptor.NA.map", 6);
		else
			gridmap_initialise("rigidReceptor.C.map", 6);
		gridmap_initialise("rigidReceptor.e.map", 7);
		gridmap_initialise("rigidReceptor.d.map", 8);
		gridmap_shm_publish();
#ifdef USE_SYCL
		sycl_maps_upload(g_map.gridmapvalues, g_map.NX, g_map.NY, g_map.NZ,
				 g_map.centerX, g_map.centerY, g_map.centerZ, g_map.spacing);
#endif
		//printf("transpoints box initialise succuss %i %g %g %g \n", g_map.transPtsCount, g_map.Xpts[0], g_map.Ypts[g_map.transPtsCount - 1], g_map.Zpts[g_map.transPtsCount - 1]);
		ADCP_LOG( "AD Grid maps initialisation finished \n");
	}
}

/* --- K replicas in one process ------------------------------------------
   Opt-in through ADCP_REPLICAS, default 1.  With K == 1 main() runs exactly
   the single simulate() call it always has, which is what keeps make check's
   golden hash meaningful.  With K > 1 the extra replicas are deep copies of
   the prepared chain: their own trial structure, their own parameters (the
   output stream is a FILE*, so K threads sharing one would interleave two
   PDBs) and their own seed.  Replica 0 is the caller's own chain. */
struct adcp_replica_task {
	Chain *chain;
	Chaint *chaint;
	Biasmap *biasmap;
	simulation_params params;
	unsigned int seed;
};

static void *adcp_replica_thread(void *arg)
{
	struct adcp_replica_task *t = (struct adcp_replica_task *)arg;

	/* the generator is thread-local, so the seeding has to happen here and
	   not in main() */
	srand16(t->seed);
	simulate(t->chain, t->chaint, t->biasmap, &t->params);
	return NULL;
}

static void adcp_run_replicas(Chain *chain, Chaint *chaint, Biasmap *biasmap,
			      simulation_params *sim_params, int nrep)
{
	pthread_t *th = (pthread_t *)calloc((size_t)nrep, sizeof(pthread_t));
	struct adcp_replica_task *tk = (struct adcp_replica_task *)
		calloc((size_t)nrep, sizeof(struct adcp_replica_task));
	int k;

	if (th == NULL || tk == NULL)
		stop("adcp_run_replicas: out of memory");

	for (k = 1; k < nrep; k++) {
		char name[512];
		const char *base = sim_params->outfile_name;
		const char *dot;

		tk[k].chain = (Chain *)calloc(1, sizeof(Chain));
		if (tk[k].chain == NULL)
			stop("adcp_run_replicas: out of memory (chain)");
		allocmem_chain(tk[k].chain, chain->NAA, chain->Nchains);
		copybetween(tk[k].chain, chain);

		tk[k].chaint = (Chaint *)calloc(1, sizeof(Chaint));
		if (tk[k].chaint == NULL)
			stop("adcp_run_replicas: out of memory (chaint)");
		tk[k].chaint->aat  = (AA *)malloc((size_t)chain->NAA * sizeof(AA));
		tk[k].chaint->xaat = (triplet *)malloc((size_t)chain->NAA * sizeof(triplet));
		if (tk[k].chaint->aat == NULL || tk[k].chaint->xaat == NULL)
			stop("adcp_run_replicas: out of memory (chaint arrays)");
		memcpy(tk[k].chaint->aat, chaint->aat, (size_t)chain->NAA * sizeof(AA));
		memcpy(tk[k].chaint->xaat, chaint->xaat, (size_t)chain->NAA * sizeof(triplet));

		tk[k].biasmap = biasmap;	/* read-only during sampling */
		tk[k].params  = *sim_params;	/* the struct, so the FILE* can differ */

		if (base != NULL) {
			dot = strrchr(base, '.');
			if (dot != NULL)
				snprintf(name, sizeof(name), "%.*s_r%d%s",
					 (int)(dot - base), base, k, dot);
			else
				snprintf(name, sizeof(name), "%s_r%d", base, k);
		} else {
			snprintf(name, sizeof(name), "replica_r%d.pdb", k);
		}
		/* no strdup: -std=c99 hides it behind __STRICT_ANSI__ */
		tk[k].params.outfile_name = (char *)malloc(strlen(name) + 1);
		if (tk[k].params.outfile_name == NULL)
			stop("adcp_run_replicas: out of memory (name)");
		strcpy(tk[k].params.outfile_name, name);
		tk[k].params.outfile = fopen(name, "w");
		if (tk[k].params.outfile == NULL)
			stop("adcp_run_replicas: cannot open the replica's output file");
		tk[k].seed = sim_params->seed + (unsigned int)k;

		if (pthread_create(&th[k], NULL, adcp_replica_thread, &tk[k]) != 0)
			stop("adcp_run_replicas: pthread_create failed");
	}

	simulate(chain, chaint, biasmap, sim_params);	/* replica 0 */

	for (k = 1; k < nrep; k++)
		pthread_join(th[k], NULL);
}

int main(int argc, char *argv[])
{
	//set a timer
	time_t startTime = time(NULL);

#ifdef ADCP_BUILD_FP
	/* Say what this binary was built from.  Twice in this project's history a
	   measurement was taken against a binary that did not come from the tree
	   in front of it -- a sync that dropped sycl_score.cpp, and a stale
	   adcp_native -- and neither announced itself.  stderr only: the golden
	   hash hashes the pdb, not this. */
	fprintf(stderr, "ADCP build %s\n", ADCP_BUILD_FP);
#endif

	//char *seq;
	simulation_params sim_params;

	signal(SIGTERM, graceful_exit);

#ifdef PARALLEL
	/* initialise MPI */
	MPI_Init(&argc, &argv);
	MPI_Comm_size(MPI_COMM_WORLD, &size);
	MPI_Comm_rank(MPI_COMM_WORLD, &rank);
#endif

	/* SET SIMULATION PARAMS */
	param_initialise(&sim_params);			    //set default
	set_lj_default_params(&(sim_params.protein_model)); // set the default parameters for the LJ model
	read_options(argc, argv, &sim_params);

	//param_print(sim_params,sim_params.outfile); //default + read-in

	set_random_seed(&sim_params);

	/* set different default simulation params for NS and MC */
	if (sim_params.NS) {
		if (sim_params.tmask == 0x0)
			sim_params.tmask = 0x18803;
		if (sim_params.pace == 0) {
			sim_params.pace	   = 1;
			sim_params.stretch = 1000;
		}
	} else {
		if (sim_params.tmask == 0x0)
			sim_params.tmask = 0x3;
		sim_params.tmask |= 0x8800;
		if (sim_params.pace == 0) {
			sim_params.pace	   = 4096;
			sim_params.stretch = 16;
		}
	}

	/* set temperature for MC */
	if (!sim_params.NS) {
		thermoset(&sim_params);
	}

	/* INITIALISE PROTEIN MODEL */

	//model_param_initialise(&(sim_params.protein_model));
	model_param_read(sim_params.prm, &(sim_params.protein_model), &(sim_params.flex_params));

	ramaprob_initialise();

	initialize_sidechain_properties(&(sim_params.protein_model));
	vdw_cutoff_distances_calculate(&sim_params, stderr, 0);
	peptide_init();
	param_print(sim_params, sim_params.outfile); //read-in

	/* HERE STARTS THE ACTUAL SIMULATION */

	if (!sim_params.NS) {
		/* allocate memory for the peptide */
		Chain *chain	  = (Chain *)malloc(sizeof(Chain));
		chain->NAA	  = 0;
		Chaint *chaint	  = (Chaint *)malloc(sizeof(Chaint));
		chain->NAA	  = 0;
		chain->aa	  = NULL;
		chain->xaa	  = NULL;
		chain->erg	  = NULL;
		chain->xaa_prev	  = NULL;
		chaint->aat	  = NULL;
		chaint->xaat	  = NULL;
		chaint->ergt	  = NULL;
		chaint->xaat_prev = NULL;
		/* allocate memory for the biasmap */
		Biasmap *biasmap = (Biasmap *)malloc(sizeof(Biasmap));
		biasmap->distb	 = NULL;

		/* read in / generate the peptide */
		if (sim_params.seq != NULL) {
			//if (sim_params.protein_model.external_constrained_aalist_file) {
			//	stop("constraints unimplemented!");
			//}
			/* build peptide from scratch, do not do tests */
			build_peptide_from_sequence(chain, chaint, sim_params.seq, &sim_params);
			AD_init(chain, &sim_params);
			mark_fixed_aa_from_file(chain, &sim_params);
			mark_constrained_aa_from_file(chain, &sim_params);
			chkpeptide(chain->aa, chain->NAA, &(sim_params.protein_model));
			update_sim_params_from_chain(chain, &sim_params); // updating NAA and seq
			biasmap_initialise(chain, biasmap, &(sim_params.protein_model));
			energy_matrix_calculate(chain, biasmap, &(sim_params.protein_model));

		} else { /* read in peptide */

			unsigned int i;
			int readin = 0;

			if (sim_params.stretch == 0) { /* single point testing */

#ifdef PARALLEL
				if (rank == 0) { // only do the tests and printing on the master node
					fprintf(stderr, "WARNING! Single point tests are done on the master node only!  A parallel call with stretch=0 might waste resources.\n");
#endif
					fprintf(stderr, "INFO: 0 MC step was asked for.  Only doing tests on the PDB entries.\n");
					/* while reading, do test one by one, to save memory */

					for (i = 1; pdbin(chain, &sim_params, sim_params.infile) != EOF; i++) {
						mark_fixed_aa_from_file(chain, &sim_params);
						mark_constrained_aa_from_file(chain, &sim_params);
						single_point_test(chain, chaint, biasmap, &sim_params, i);
					}
#ifdef PARALLEL
				}
#endif

			} else { /* reading in for an MC simulation */
#ifdef PARALLEL
				fprintf(stderr, "INFO: Attempting a parallel tempering simulation.\n");
				/* parallel tempering: upto max(rank) initial configs */
				int i;
				int retv;
				for (i = 0; (retv = pdbin(chain, &sim_params, sim_params.infile)) != EOF && i < rank; i++)
					readin = 1;
				if (!(retv > 0) && readin == 0)
					fprintf(stderr, "WARNING! Rank %d did not read in a PDB\n", rank);
				else
					readin = 1; //fix rank 0 (readin==0) warning

#else
				/* serial MC:  only last entry */
				fprintf(stderr, "INFO: Attempting a serial MC simulation.\n");
				/* ii, not i: the enclosing block already has an i */
				unsigned int ii;

				for (ii = 1; pdbin(chain, &sim_params, sim_params.infile) != EOF; ii++)
					;
				if (ii > 2)
					fprintf(stderr, "WARNING! First %d entries in the input PDB will be ignored, only using last one for the MC simulation.\n", ii - 1);
				if (ii == 1) {
					stop("ERROR! EOF while reading in from input PDB file.");
				}
				readin = 1;
#endif

				/* project the peptide onto the CRANKITE model and do the initial tests for serial MC */
				if (readin) {
					if (sim_params.protein_model.fixit)
						fixpeptide(chain->aa, chain->NAA, &(sim_params.protein_model));
					chkpeptide(chain->aa, chain->NAA, &(sim_params.protein_model));
					mark_fixed_aa_from_file(chain, &sim_params);
					mark_constrained_aa_from_file(chain, &sim_params);
				}
				update_sim_params_from_chain(chain, &sim_params); // updating NAA and seq
										  //fprintf(stderr,"Updated sim_params->seq: %s\n",sim_params.seq); //this also has a starting A which is not part of the polypeptide

#ifndef PARALLEL
				fprintf(sim_params.outfile, "-+- PLAY BLOCK %5d -+-\n", --i);
				/* initialise the biasmap and energy matrix before testing in case some pre-initialisation tests need energies */
				biasmap_initialise(chain, biasmap, &(sim_params.protein_model));
				energy_matrix_calculate(chain, biasmap, &(sim_params.protein_model));
				tests(chain, biasmap, sim_params.tmask, &sim_params, 0x1, NULL);
#endif
				initialize(chain, chaint, &sim_params); // peptide modification
									/* allocate energy matrix and read in biasmap */
				biasmap_initialise(chain, biasmap, &(sim_params.protein_model));
				AD_init(chain, &sim_params);
				energy_matrix_calculate(chain, biasmap, &(sim_params.protein_model));

#ifdef SCORE_TERMS
				/* Diagnostic mode: score the conformation given with -f
				   over the whole chain, split extE into its three
				   components, and exit.  It runs before any Monte Carlo
				   step, so the random number stream is untouched. */
				if (getenv("ADCP_TERMS")) {
					int _n = chain->NAA;
					double *_ae = (double *)calloc((size_t)_n, sizeof(double));
					double _sum = 0.0;
					terms_reset();
					ADenergyNoClash(_ae, 1, _n - 1, chain, NULL,
							&(sim_params.protein_model), 0);
					for (int _i = 1; _i <= _n - 1; _i++)
						_sum += _ae[_i - 1];
					printf("TERMS pt=%.6f es=%.6f ds=%.6f | pt+es+ds=%.6f | sum_residues=%.6f | diff=%.2e\n",
					       g_terms_pt, g_terms_es, g_terms_ds,
					       g_terms_pt + g_terms_es + g_terms_ds, _sum,
					       (g_terms_pt + g_terms_es + g_terms_ds) - _sum);
					fflush(stdout);
					free(_ae);
					exit(0);
				}
#endif
#ifndef PARALLEL
				/* initial test */
				tests(chain, biasmap, sim_params.tmask, &sim_params, 0x10, NULL);
#endif
			}
		}

		/* MC */
		{
			const char *e = getenv("ADCP_REPLICAS");
			int nrep = (e != NULL && atoi(e) > 0) ? atoi(e) : 1;

			if (nrep <= 1)
				simulate(chain, chaint, biasmap, &sim_params);
			else
				adcp_run_replicas(chain, chaint, biasmap, &sim_params, nrep);
		}
		/* print last snapshots for restart */
#ifdef PARALLEL
		FILE *fptr1;
		char filename1[1024];
		sprintf(filename1, "%d_last.pdb", rank);
		fptr1 = fopen(filename1, "w");
		pdbprint(chain->aa, chain->NAA, &(sim_params.protein_model), fptr1, NULL);
		fclose(fptr1);
#endif

		finalize(chain, chaint, biasmap); //free memory allocated in initialize

	} else { /* Nested Sampling, parallel or serial */
		nestedsampling(sim_params.pace, sim_params.stretch, &sim_params);
	}

	param_finalise(&sim_params);

#ifdef PARALLEL
	/* finalise MPI */
	MPI_Finalize();
	if (rank == 0)
		;
#endif

	fprintf(stderr, "best target energy %g\n", g_sim.targetBest);
	// free memory in AutoPK
	if (sim_params.protein_model.external_potential_type == 5) {
		free(g_map.Xpts);
		free(g_map.Ypts);
		free(g_map.Zpts);
		for (int atype = 0; atype < sizeof(g_map.gridmapvalues) / sizeof(g_map.gridmapvalues)[0]; atype++)
			free(g_map.gridmapvalues[atype]);
	}
	free(g_map.ramaprob);
	free(g_map.alaprob);
	free(g_map.glyprob);

	//print out the timing
#ifdef ADCP_STATS
	adcp_stats_print();
#endif
	fprintf(stderr, "The program has successfully finished in %d seconds. :)  Bye-bye!\n", time(NULL) - startTime);
	return EXIT_SUCCESS;
}
