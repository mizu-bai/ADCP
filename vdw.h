/*
** This is an implementation of model interactions between two amino acids
** as well within a single amino acid. This is a rather simple force-field.
**
** Copyright (c) 2004 - 2008 Alexei Podtelezhnikov
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

extern const int skip_14_vdw;
/* energy penalty for clashing atoms */
extern const double clash_energy_at_hard_cutoff;

/* wrappers for energy contributions at the amino acid level: energy contributions summed up */
//double all_vdw(Biasmap *biasmap, Chain *chain, model_params *mod_params);

/* energy functions */
#ifndef ADCP_DEVICE
double clash(AA *a, model_params *mod_params);
#endif

double vdw_hard_cutoff(vec3 r1, vec3 r2, double Rmin, double depth, double vdw_rel_cutoff, double energy_shift, double clash_energy_at_hard_cutoff);
/* Device-shared: defined in energy_device.h, where it is static inline under
   ADCP_DEVICE.  vdw.c calls it through the vdw_fn macro, so without this
   prototype C99 assumes an int return and the energies are garbage. */
#ifndef ADCP_DEVICE
double vdw_dispatch(int vdw_potential, vec3 r1, vec3 r2, double Rmin, double depth,
		    double vdw_rel_cutoff, double energy_shift, double clash_energy_at_hard_cutoff);
#endif
double vdw_lj(vec3 r1, vec3 r2, double Rmin, double depth, double vdw_rel_cutoff, double energy_shift, double clash_energy_at_hard_cutoff);
double exclude_neighbor(AA *a, AA *b, model_params *mod_params);
#ifndef ADCP_DEVICE
double HHvDW(AA *a, AA *b);
#endif
#ifndef ADCP_DEVICE
double exclude(AA *a, AA *b, double d2, model_params *mod_params);
#endif


/* custom tests that depend on the energy implementation */
//void exclude_energy_contributions_in_energy_c(Chain * chain,Biasmap *biasmap, double tote, model_params *mod_params, FILE *outfile);

/* vdw cutoff tests */
double vdw_low_level(vec3 CA_1, vec3 CA_2, vec3 A_1, vec3 A_2, double radii_1, double radii_2);
double vdw_backbone_constants(Chain *chain, model_params *mod_params, FILE *outfile, int verbose);
double vdw_gamma_gamma(AA *a, AA *b, model_params *mod_params);
double vdw_gamma_nongamma(AA *a, AA *b, model_params *mod_params);
void vdw_maxgamma_calc(Chain *chain, model_params *mod_params, FILE *outfile, int verbose);
void vdw_cutoff_distances_calculate(simulation_params *sim_params, FILE *outfile, int verbose);
void update_sim_params_from_chain(Chain *chain, simulation_params *sim_params);
#ifdef LJ_HBONDED_HARD
double exclude_hard(AA *a, AA *b, double d2, model_params *mod_params, int hbond_proximity);
#endif
