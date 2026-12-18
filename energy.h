#pragma once
/*
** This is an implementation of model interactions between two amino acids
** as well within a single amino acid. This is a rather simple force-field.
**
** Copyright (c) 2004 - 2008 Alexei Podtelezhnikov
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

/* CA-CA distance cutoff for vdW interactions */
//extern const double vdw_cutoff2_without_use_gamma;
//extern const double vdw_cutoff2_gg;
//extern const double vdw_cutoff2_gng;
/* CA-CA distance cutoff for Hbond interactions */
/* Upper bound on the residues sbond_energy() buffers for: one entry per Cys
   residue, so the chain length bounds it.  Fixed buffers, not malloc -- the
   device build has no allocator. */
#define MAX_SSBOND_RES 32
/* Same bound for secondary_radius_of_gyration()'s per-state buffers.  This
   block was inserted once per pass while A1 was moving the buffers, six times
   over; identical redefinitions are legal C, so nothing complained. */
#define MAX_RGY_RES 32

/* Scratch extents for the machinery's per-residue temporaries, and the rotamer
   library bounds.

   81/11 is canonicalAA.h's largest struct -- ARG, coords[81][11][3] -- and the
   same two numbers sycl_score.cpp calls ADCP_MAX_ROT and (81*11) ADCP_MAX_PAIRS.
   64 residues is the device path's chain limit; adcp_mc_run_device() refuses
   anything longer, so the bound cannot be exceeded silently.

   On the host these arrays stay exactly what they were -- sized by the live
   chain -- so nothing about the golden hash can move.  On the device they are
   fixed, because NVPTX cannot select a dynamic alloca: "Cannot select:
   dynamic_stackalloc" stops the sm_89 build, and no gate saw it until a kernel
   actually reached the machinery, since the functions were compiled but never
   code-generated. */
#define ADCP_MAX_NAA	   64
#define ADCP_MAX_LIB_ROT   81
#define ADCP_MAX_LIB_ATOMS 11
#ifdef ADCP_DEVICE
#define ADCP_SCRATCH_NAA   (ADCP_MAX_NAA)
#define ADCP_SCRATCH_RANGE (ADCP_MAX_NAA)
#define ADCP_SCRATCH_ROT   ADCP_MAX_LIB_ROT
#define ADCP_SCRATCH_ATOMS ADCP_MAX_LIB_ATOMS
#else
#define ADCP_SCRATCH_NAA   (chain->NAA)
#define ADCP_SCRATCH_RANGE (end - start + 1)
#define ADCP_SCRATCH_ROT   nbRot
#define ADCP_SCRATCH_ATOMS nbAtoms
#endif

/* Integer absolute value.  The device has no libc abs(): ptxas stops with
   "Unresolved extern function 'abs'".  A macro rather than a static inline
   function, because the device translation unit includes <cstdlib> first and a
   static declaration after the non-static one is an error.  Every call site
   passes a plain int expression with no side effects. */
#ifndef ADCP_IABS
#define ADCP_IABS(x) (((x) < 0) ? -(x) : (x))
#endif

/* A1: de-const'd -- see peptide.h.  The device kernel writes the uploaded
   value into it; the host never assigns it. */
extern double hbond_cutoff;

/* energy matrix and biasmap operations */
void energy_matrix_calculate(Chain *, Biasmap *, model_params *mod_params);
/* The three erg accessors are *defined* in energy_device.h, which
   sycl_score.cpp includes with ADCP_DEVICE defined; there they are
   `static inline`, and a static definition after a non-static declaration is
   ill-formed -- clang refuses it outright, which is how A1 step 1 (dd88971)
   broke the device translation unit while make check stayed green.  The
   device translation unit gets its definitions from that header and calls
   them from the same unit, so it does not need these declarations; every
   host translation unit does. */
#ifndef ADCP_DEVICE
double totenergy(Chain *chain);
double locenergy(Chain *chain);
double extenergy(Chain *chain);
/* Same reason: allowed()'s body is in energy_device.h, which only energy.c
   includes on the host, so metropolis.c was calling it through an implicit
   declaration.  It returns int, which is what the implicit rule assumes, so
   nothing moved -- but the identical mistake on vdw_fn() (a non-int return)
   silently produced garbage energies and a false "Track B" verdict. */
int allowed(Chain *chain, Chaint *chaint, Biasmap *biasmap, int start, int end, double logLstar, double *currE, simulation_params *sim_params);
#endif
double firstlastenergy(Chain *chain);

void energy_matrix_print(Chain *, Biasmap *, model_params *mod_params);
void biasmap_initialise(Chain *, Biasmap *, model_params *mod_params);
void biasmap_finalise(Biasmap *biasmap);

/* ---------------------------------------------------------------------
   Global state.  These used to be defined right here in the header, which
   gave every translation unit that included energy.h its own copy of each
   variable; the program only worked because the linker merged the COMMON
   symbols, and it stopped linking entirely once GCC defaulted to
   -fno-common (GCC >= 10).  They are now members of two structs with a
   single instance each, defined in energy.c.

   Keeping them in structs (rather than loose globals) makes it obvious
   which state belongs to the receptor/map environment and which belongs
   to one simulation; the next step is to pass a pointer to the nine
   energy.c functions that actually use them.
   --------------------------------------------------------------------- */

/* grid box, receptor maps and the tabulated probabilities */
#include "adcp_map.h"

struct map_state {
	double centerX, centerY, centerZ, spacing;
	int NX, NY, NZ;
	/* Precomputed from NX/NY/NZ in gridbox_initialise().  gridenergy()
	   used to recompute (N-1)/2 and NX*NY on every call, and could not
	   keep them in registers because the diagnostic fprintf() calls in
	   its out-of-box branches may legally modify any global.  The values
	   and the arithmetic that produces them are unchanged. */
	int gridHalfX, gridHalfY, gridHalfZ;	/* (N - 1) / 2, integer division */
	int planeXY;				/* NX * NY */
	int gridTotal;				/* NX * NY * NZ */
	double gridMaxX, gridMaxY, gridMaxZ;	/* N - 1, as doubles */
	adcp_map_t *gridmapvalues[9];
	/* Per-table [min,max] of the loaded values.  The trilinear weights are
	   non-negative and sum to one, so an interpolated value can never leave
	   this range -- which makes these usable as a rigorous lower bound. */
	double mapMin[9], mapMax[9];
	int transPtsCount;
	double *Xpts;
	double *Ypts;
	double *Zpts;
	double *ramaprob, *alaprob, *glyprob;
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
	/* Host-only interleaved {e, d} grid map populated by gridmap_pack_host()
	   and reciprocal grid spacing precomputed in gridbox_initialise(). */
	adcp_map_t *edmap;
	double invSpacing;
#endif
};

void gridmap_pack_host(void);
void gridmap_free_host(void);

/* per-simulation state: written by the driver in main.c, read by the
   optimisation code in metropolis.c */
struct sim_state {
	double targetBest, currTargetEnergy;
};

#ifdef ADCP_DEVICE
/* The device keeps its own copy, filled once at upload time.  It is read-only
   and identical for every chain, so it does not need to be passed down the call
   chain -- every function below reads `g_map` exactly as the host does. */
#define g_map g_map_dev
#endif

extern struct map_state g_map;

#ifdef ADCP_DEVICE
/* The device has no thread-local storage and a kernel cannot reach another
   translation unit's globals, so the two values live in the replica -- which is
   what they are: one replica's running best.  adcp_mc_loop() is the only device
   code that names g_sim, and `rep` is in scope there, so the mapping is exact
   and per-replica (K replicas in A2 get K copies for free).  A rename was tried
   before and moved the golden hash: it read rep->targetBest, which main.c never
   initialises.  Here the launcher fills rep->sim from g_sim before the launch
   and reads it back after, so there is nothing uninitialised to read.
   On the host the name stays the thread-local global below, unchanged. */
#define g_sim (rep->sim)
#else
/* Thread-local: with K replicas in one process each thread samples its own
   chain, and this is the only global the sampling code writes.  Declared
   __thread here and defined __thread in energy.c, so a single-threaded run
   is byte-identical to before. */
extern __thread struct sim_state g_sim;
#endif

double lower_gridenergy(double);
void gridbox_initialise();
void transpts_initialise();
void ramaprob_initialise();

void gridmap_initialise(char *, int);
int  gridmap_shm_init(int, int, int, int);
void gridmap_shm_publish(void);

/* The body is in energy_device.h, so the device translation unit must not see
   this declaration: there it is a static inline adapter onto gridenergy_core().
   Same guard as the totenergy() group above, for the same reason. */
#ifndef ADCP_DEVICE
double gridenergy(double X, double Y, double Z, int i, double charge);
#endif

#ifdef SCORE_TERMS
/* Diagnostic only (-DSCORE_TERMS): the three components of gridenergy()'s
   result, accumulated so that extE can be split into shape, electrostatics
   and desolvation.  See the ADCP_TERMS block in main(). */
extern double g_terms_pt, g_terms_es, g_terms_ds;
void terms_reset(void);
#endif

#ifndef ADCP_DEVICE
void vectorProduct(float *a, float *b, float *c);
#endif
#ifndef ADCP_DEVICE
void normalizedVector(float *a, float *b, float *v);
#endif

#ifndef ADCP_DEVICE
int checkClash(double x, double y, double z, double *setCoords, int ind);
#endif
struct _Chain;	/* forward: peptide.h defines it */
#ifndef ADCP_DEVICE
float scoreSideChain(int nbRot, int nbAtoms, double *acharges, int *aTypes, void *coords, AA *a, int numRand, struct _Chain *chain_rng);
#endif
#ifndef ADCP_DEVICE
double scoreSideChainNoClash(int nbRot, int nbAtoms, const double *charges, const int *atypes, void *coords, AA *a, double *setCoords, int ind, int numRand, struct _Chain *chain_rng);
#endif

#ifndef ADCP_DEVICE
double ramabias(AA *, AA *, AA *);
#endif

int getindex(int x, int y, int z);

/* wrappers for energy contributions at the amino acid level: energy contributions summed up */
/* energy of deformations and interactions within one amino acid */
#ifndef ADCP_DEVICE
double energy1(AA *, model_params *mod_params);
#endif
/* the energy of interactions between between two amino acids */
#ifndef ADCP_DEVICE
double energy2(Biasmap *, AA *, AA *, model_params *mod_params, void *rng_owner);
#endif
#ifndef ADCP_DEVICE
double energy2cyclic(Biasmap *, AA *, AA *, model_params *mod_params, void *rng_owner);
#endif
/* the energy terms from terms that don't involve 1 or 2 residues */
#ifndef ADCP_DEVICE
double cyclic_energy(AA *, AA *, int);
#endif
#ifndef ADCP_DEVICE
void ADenergyNoClash(double *, int, int, Chain *, Chaint *, model_params *, int);
#endif

/* Modulo to the range 1..mod, which the move machinery calls on nearly every
   line.  The body is in energy_device.h, so the device translation unit does
   not get the declaration -- it gets the definition, from the same header. */
#ifndef ADCP_DEVICE
int reModNum(int a, int mod);
#endif

#ifndef ADCP_DEVICE
double global_energy(int, int, Chain *, Chaint *, Biasmap *, model_params *mod_params);
#endif
double all_vdw(Biasmap *biasmap, Chain *chain, model_params *mod_params);

/* energy functions */
#ifndef ADCP_DEVICE
double linear_decay(double, double, double);
#endif
#ifndef ADCP_DEVICE
double stress(AA *a, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double proline(AA *a, AA *b);
#endif
#ifndef ADCP_DEVICE
double bias(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params, void *rng_owner);
#endif
#ifndef ADCP_DEVICE
double hbond(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double hydrophobic(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
int hydrophobic_interaction_intensity(AA *a, AA *b, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double hydrophobic_low(double distance, double contact_cutoff, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double electrostatic(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double sidechain_hbond(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params);
/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double lowlevel_sbond(AA *a, AA *b, model_params *mod_params);
#endif

/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double sbond_energy(int start, int end, Chain *chain, Chaint *chaint, Biasmap *biasmap, model_params *mod_params);
#endif

#endif
#ifndef ADCP_DEVICE
double secondary_radius_of_gyration(int start, int end, Chain *chain, Chaint *chaint, Biasmap *biasmap, model_params *mod_params, int which_atom, int only_hydrophobic);
/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double external(AA *a, model_params *mod_params, vec3 molcom);
#endif

/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double external2(AA *a, model_params *mod_params, vec3 molcom);
#endif

#endif

/* custom tests that depend on the energy implementation */
void energy_probe_1(Chain *chain, Biasmap *biasmap, simulation_params *sim_params);
void energy_contributions_in_energy_c(Chain *chain, Biasmap *biasmap, double tote, model_params *mod_params, FILE *outfile);
void exclude_energy_contributions_in_energy_c(Chain *chain, Biasmap *biasmap, double tote, model_params *mod_params, FILE *outfile);