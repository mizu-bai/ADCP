#ifndef ADCP_ACPP_HOST_BRIDGE_H
#define ADCP_ACPP_HOST_BRIDGE_H

/* C99 host bridge between the real ADCP engine and the SYCL MC engine.
 *
 * acpp_host_init_docking links the authentic CPU engine objects and runs the
 * exact main() initialization order (param_initialise -> set_lj_default_params
 * -> model_param_read -> ramaprob_initialise -> initialize_sidechain_properties
 * -> vdw_cutoff_distances_calculate -> peptide_init), loads all nine receptor
 * maps with the hasCYS/hasAroC/hasNA selection, builds the peptide from the
 * sequence with ADCP's own build_peptide_from_sequence, places it into the
 * pocket with an initial transmutate, and packs every pointer-free POD table
 * the device kernel reads.  acpp_host_write_replica_pdb emits multi-MODEL PDB
 * using ADCP's own pdbrecord atom format (clusterADCP.py / DockQ compatible).
 */

#include <stddef.h>
#include "acpp_types.h"
#include "acpp_peptide_types.h"
#include "acpp_mc_moves_types.h"
#include "acpp_mc_engine_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Host-owned docking environment.  Fixed POD tables are embedded; the nine
   receptor maps (9 * npts doubles, lower_gridenergy-transformed) are heap
   allocated and pointed to by maps.  Call acpp_host_free_docking when done. */
typedef struct AcHostDocking {
	AcGridMeta grid;
	AcInternalParams params;
	AcRamaTables rama;
	AcGeomConsts geom;
	AcTransPoints transpts;
	AcRotamerTable rot;
	AcMcMoveParams move;
	AcPeptideState start;     /* initial committed pose (aa + erg) */
	AcReplicaFrames frames;   /* initial peptide bond frames */
	int naa;
	int nchains;
	int n_res;
	double ext_energy;        /* initial erg[0,0] */
	double tot_internal;      /* initial internal total */
	double *maps;             /* 9 * npts doubles, host owned */
	size_t npts;
	char seq[256];
} AcHostDocking;

/* Per-replica initial pose and frames (independent seed + r initialization,
   matching launching R independent CPU ADCP runs with -s (seed + r)). */
typedef struct AcReplicaInit {
	AcPeptideState start;
	AcReplicaFrames frames;
	double ext_energy;
	double tot_internal;
} AcReplicaInit;

/* Initialize the docking environment from a prepared receptor directory.
   Returns 0 on success, nonzero on failure (message on stderr). */
int acpp_host_init_docking(const char *testdir, const char *seq, unsigned seed,
                           AcHostDocking *out);

/* Initialize the docking environment once (receptor maps, rotamers, tables)
   and generate n_replicas independent starting poses with seeds seed + r
   (r = 0..n_replicas-1).  Also populates out->start/frames from replica 0. */
int acpp_host_init_docking_multi(const char *testdir, const char *seq,
                                 unsigned seed, int n_replicas,
                                 AcHostDocking *out, AcReplicaInit *reps_out);

/* Release heap resources owned by the docking environment. */
void acpp_host_free_docking(AcHostDocking *d);

/* Write the valid pool slots as a multi-MODEL PDB.  Each MODEL carries
   REMARK ENERGY <4*S - 3*extE> <extE> <S> and ADCP-format ATOM records.
   Returns the number of models written, or -1 on failure. */
int acpp_host_write_replica_pdb(const char *out_path, const char *seq,
                                const AcPoolSlot *slots, int n_slots);

#ifdef __cplusplus
}
#endif

#endif /* ADCP_ACPP_HOST_BRIDGE_H */