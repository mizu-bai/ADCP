/*
** Module with all the simulation parameters **
** and its default values
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <math.h>
#include <float.h>
#include "error.h"
#include "params.h"

/***********************************************************/
/****       INITIALISING AND FINALISING  ROUTINES       ****/
/***********************************************************/

/* initialising simulation parameters (including model parameters) */
/* default values should be set here */
void param_initialise(simulation_params *obj)
{
	/* general simulation */
	obj->infile			= stdin;
	obj->outfile			= stdout;
	obj->infile_name		= NULL;
	obj->outfile_name		= NULL;
	obj->pace			= 0;
	obj->stretch			= 16;
	obj->tmask			= 0x0;
	obj->seed			= 0;
	obj->prm			= NULL;
	obj->acceptance_rate		= 0.5;
	obj->amplitude			= -0.1;
	obj->keep_amplitude_fixed	= 0;
	obj->acceptance		= 1.0;
	obj->accept_counter		= 0;
	obj->reject_counter		= 0;
	obj->acceptance_rate_tolerance = 0.03;
	obj->amplitude_changing_factor = 0.9;
	obj->number_initial_MC		= 0;
	obj->MC_lookup_table		= NULL; //lookup table for random moves
	obj->MC_lookup_table_n		= NULL; //number of valid elements in the lookup table for random moves
	/* peptide */
	obj->seq      = NULL;
	obj->sequence = NULL;
	obj->NAA      = 0;
	obj->Nchains  = 0;
	/* thermodynamic beta */
	obj->thermobeta	  = 0;
	obj->lowtemp		  = 0;
	obj->beta1		  = 1;
	obj->beta2		  = 0;
	obj->bstp		  = 1;
	obj->intrvl		  = 16384;
	obj->nswap_per_try	  = 16384;
	obj->energy_gradient	  = (double *)malloc(36 * sizeof(double));
	obj->energy_probe_1_this = (double *)malloc(36 * sizeof(double));
	obj->energy_probe_1_last = (double *)malloc(36 * sizeof(double));
	obj->energy_probe_1_calc = (int *)malloc(36 * sizeof(int));
	int i;
	for (i = 0; i < 36; i++) {
		obj->energy_gradient[i]     = 0;
		obj->energy_probe_1_this[i] = 0;
		obj->energy_probe_1_last[i] = 0;
		obj->energy_probe_1_calc[i] = 1;
	}
	/* nested sampling */
	obj->NS	 = 0;
	obj->iter	 = 0;
	obj->iter_start = 0;
	obj->iter_max	 = 1000;
	obj->logLstar	 = DBL_MAX;
	obj->logZ	 = -DBL_MAX;
	obj->logfactor	 = 1;
	obj->alpha	 = 1;
	obj->logX	 = 0;
	obj->logX_start = 0;
	obj->Delta_logX = 0;
	obj->log_DeltaX = 0;
	obj->H		 = 0;
	obj->N		 = 0;

	/* checkpointing */
	obj->num_NS_per_checkpoint   = 0;
	obj->checkpoint_filename     = NULL;
	obj->checkpoint_file	      = NULL;
	obj->checkpoint_counter      = 0;
	obj->restart_from_checkpoint = 0;
	obj->checkpoint	      = 0;

	model_param_initialise(&(obj->protein_model));
	flex_params_initialise(&(obj->flex_params));
}

/* finalising simulation parameters (including model parameters) */
/* default values should be set here */
void param_finalise(simulation_params *obj)
{
	/* general simulation */

	if (obj->infile && obj->infile != stdin) {
		fclose(obj->infile);
		obj->infile = NULL;
	}

	if (obj->outfile && obj->outfile != stdout) {
		fclose(obj->outfile);
		obj->outfile = NULL;
	}

	if (obj->infile_name)
		free(obj->infile_name);
	if (obj->outfile_name)
		free(obj->outfile_name);

	obj->pace    = 0;
	obj->stretch = 0;
	obj->tmask   = 0x0;
	obj->seed    = 0;

	if (obj->prm)
		free(obj->prm);

	obj->acceptance_rate		= 0.;
	obj->amplitude			= 0.;
	obj->keep_amplitude_fixed	= 0;
	obj->acceptance		= 0.;
	obj->accept_counter		= 0;
	obj->reject_counter		= 0;
	obj->acceptance_rate_tolerance = 0;
	obj->amplitude_changing_factor = 0;
	obj->number_initial_MC		= 0;
	if (obj->MC_lookup_table)
		free(obj->MC_lookup_table);
	if (obj->MC_lookup_table_n)
		free(obj->MC_lookup_table_n);

	/* peptide */

	if (obj->seq)
		free(obj->seq);
	if (obj->sequence)
		free(obj->sequence);
	obj->NAA     = 0;
	obj->Nchains = 0;
	/* thermodynamic beta */
	obj->thermobeta    = 0;
	obj->lowtemp	    = 0;
	obj->beta1	    = 0;
	obj->beta2	    = 0;
	obj->bstp	    = 0;
	obj->intrvl	    = 0;
	obj->nswap_per_try = 0;
	if (obj->energy_gradient)
		free(obj->energy_gradient);
	if (obj->energy_probe_1_calc)
		free(obj->energy_probe_1_calc);
	if (obj->energy_probe_1_this)
		free(obj->energy_probe_1_this);
	if (obj->energy_probe_1_last)
		free(obj->energy_probe_1_last);
	/* nested sampling */
	obj->NS	 = 0;
	obj->iter	 = 0;
	obj->iter_start = 0;
	obj->iter_max	 = 0;
	obj->logLstar	 = 0;
	obj->logZ	 = 0;
	obj->logfactor	 = 0;
	obj->alpha	 = 0;
	obj->logX	 = 0;
	obj->logX_start = 0;
	obj->Delta_logX = 0;
	obj->log_DeltaX = 0;
	obj->H		 = 0;
	obj->N		 = 0;

	/* checkpointing */
	obj->num_NS_per_checkpoint = 0;
	if (obj->checkpoint_filename)
		free(obj->checkpoint_filename);
	if (obj->checkpoint_file) {
		fclose(obj->checkpoint_file);
		obj->checkpoint_file = NULL;
	}
	obj->checkpoint_counter      = 0;
	obj->restart_from_checkpoint = 0;
	obj->checkpoint	      = 0;

	model_param_finalise(&(obj->protein_model));
	flex_params_finalise(&(obj->flex_params));
}

/* initialise model parameters */
void model_param_initialise(model_params *obj)
{
	/* gamma atoms */
	obj->fixit		       = 1;
	obj->use_gamma_atoms	       = LINUS_GAMMA;
	obj->use_original_gamma_atoms = 1;
	obj->use_3_states	       = 1;
	obj->fix_chi_angles	       = 0;
	obj->fix_CA_atoms	       = 0;
	/* atomic radii */
	/* radii from Ward et al, 1999 */
	// rca = 1.75, rcb = 1.75, rc = 1.65, rn = 1.55, ro = 1.40;
	/* radii from Hopfinger, 1973 */
	// rca = 1.57, rcb = 1.57, rc = 1.42, rn = 1.29, ro = 1.29
	// rs = 1.8 from wikipedia I'm sorry ,NB
	/* LINUS */
	// rca = 1.85, rcb = 2.0, rc = 1.85, rn = 1.75, ro = 1.6, rs = 2.0;
	obj->rca	     = 2.43;
	obj->rcb	     = 1.97;
	obj->rc	     = 1.82;
	obj->rn	     = 1.74;
	obj->ro	     = 1.98;
	obj->rs	     = 3.10;
	obj->rring	     = 2.00;
	obj->vdw_depth_ca   = 0.018;
	obj->vdw_depth_cb   = 0.018;
	obj->vdw_depth_c    = 0.018;
	obj->vdw_depth_n    = 0.018;
	obj->vdw_depth_o    = 0.018;
	obj->vdw_depth_s    = 0.018;
	obj->vdw_depth_ring = 0.2;

	/* The vdW cutoff distances have to be calculated later, because
     the cutoff calculating routine depends on vdw.c */
	obj->vdw_gamma_gamma_cutoff	      = NULL;
	obj->vdw_gamma_nongamma_cutoff	      = NULL;
	obj->vdw_backbone_cutoff	      = 500;
	obj->vdw_use_extended_cutoff	      = 0;
	obj->vdw_extended_cutoff	      = DEFAULT_EXTENDED_VDW_CUTOFF_GAMMA;
	obj->vdw_potential		      = LJ_VDW_POTENTIAL;
	obj->vdw_function		      = NULL;
	obj->vdw_clash_energy_at_hard_cutoff = 30; //default value for LJ
	obj->vdw_lj_neighbour_hard	      = 0;
	obj->vdw_lj_hbonded_hard	      = 0;

	obj->rel_vdw_cutoff	= 2.0;
	obj->vdw_uniform_depth = 0;
	vdw_param_zero(obj);
	vdw_param_calculate(obj);

	/* stress */
	obj->stress_k	   = 98.;
	obj->stress_angle = 1.20427718387608740808;

	/* hydrogen bond */
	obj->hboh2 = 4.04;
	obj->hbohn = 0.928;
	obj->hbcoh = 0.772;
	//this->hboh_decay_width = 1.0;
	//this->hbohn_decay_width = 0.1;
	//this->hbcoh_decay_width = 0.1;
	obj->hbs = 4.98;
	/* contact parameters */
	obj->touch2 = 38.44;
	obj->part   = 1.0;
	obj->split  = -1.0;
	obj->sts    = 0.0;
	/* biasing force constants */
	obj->contact_map_file	 = NULL;
	obj->bias_eta_beta	 = 3.7;
	obj->bias_eta_alpha	 = 15.3;
	obj->bias_kappa_alpha_3 = 0.0;
	obj->bias_kappa_alpha_4 = 0.0;
	obj->bias_kappa_beta	 = 0.85;
	obj->prt		 = 1.;
	obj->bias_r_alpha	 = 5.39;
	obj->bias_r_beta	 = 5.39;
	/* hydrophobicity */
	obj->kauzmann_param		 = 0.122;
	obj->hydrophobic_cutoff_range	 = 2.8;
	obj->hydrophobic_min_separation = 2;
	// 1/dist potential form
	//this->hydrophobic_min_cutoff = 2.0;
	//this->hydrophobic_max_cutoff = 8.0;
	//this->hydrophobic_max_Eshift = 0.125;
	// Spline potential form
	//this->hydrophobic_r = 6.0;
	//this->hydrophobic_half_delta = 2.0;
	/* electrostatics */
	obj->recip_dielectric_param	   = 0.;
	obj->debye_length_param	   = 0.;
	obj->electrostatic_min_separation = 2;
	/* side chain hydrogen bond parameters */
	obj->sidechain_hbond_strength_s2b   = 0.;
	obj->sidechain_hbond_strength_b2s   = 0.;
	obj->sidechain_hbond_strength_s2s   = 0.;
	obj->sidechain_hbond_cutoff	     = 0.;
	obj->sidechain_hbond_decay_width    = 0.;
	obj->sidechain_hbond_min_separation = 2;
	obj->sidechain_hbond_angle_cutoff   = -1.;
	/* secondary radius of gyration */
	obj->srgy_param	  = 0.0;
	obj->srgy_offset	  = 0.0;
	obj->hphobic_srgy_param  = 0.0;
	obj->hphobic_srgy_offset = 0.0;
	/*sbond */
	obj->Sbond_strength	    = 0;
	obj->Sbond_distance	    = 2.2;
	obj->Sbond_cutoff	    = 0.2;
	obj->Sbond_dihedral_cutoff = 0.35;

	/* fixed amino acids */
	obj->fixed_aalist_file = NULL;

	/* external potential */
	obj->external_potential_type = 0;
	for (int i = 0; i < 3; i++) {
		obj->external_direction[i] = EXTERNAL_NONE;
		obj->external_k[i]	    = 0.0;
		obj->external_r0[i]	    = 0.0;
	}
	obj->external_ztip		       = 0.0;
	obj->external_constrained_aalist_file = NULL;
	obj->external_potential_type2	       = 0;
	for (int i = 0; i < 3; i++) {
		obj->external_direction2[i] = EXTERNAL_NONE;
		obj->external_k2[i]	     = 0.0;
		obj->external_r02[i]	     = 0.0;
	}
	obj->external_ztip2			= 0.0;
	obj->external_constrained_aalist_file2 = NULL;

	//CAUTION!: aadict.c depends on params.c's model_params.  This means that
	//    initialize_sidechain_properties will have to be called after all updates
	//    of the vdW parameters; it can't be called from here, due to circular dependencies.
	obj->sidechain_properties = (sidechain_properties_ *)calloc(31, sizeof(sidechain_properties_));
	/* vdw parameters might have changed */
	//initialize_sidechain_properties(this);
}

/* finalise model parameters */
void model_param_finalise(model_params *obj)
{
	/* gamma atoms */
	obj->use_gamma_atoms	       = 0;
	obj->use_original_gamma_atoms = 0;
	obj->use_3_states	       = 0;
	obj->fix_chi_angles	       = 0;
	obj->fix_CA_atoms	       = 0;
	/* atomic radii */
	obj->rca	     = 0.;
	obj->rcb	     = 0.;
	obj->rc	     = 0.;
	obj->rn	     = 0.;
	obj->ro	     = 0.;
	obj->rs	     = 0.;
	obj->rring	     = 0.;
	obj->vdw_depth_ca   = 0.;
	obj->vdw_depth_cb   = 0.;
	obj->vdw_depth_c    = 0.;
	obj->vdw_depth_n    = 0.;
	obj->vdw_depth_o    = 0.;
	obj->vdw_depth_s    = 0.;
	obj->vdw_depth_ring = 0.;
	vdw_param_zero(obj);
	if (obj->vdw_gamma_gamma_cutoff)
		free(obj->vdw_gamma_gamma_cutoff);
	if (obj->vdw_gamma_nongamma_cutoff)
		free(obj->vdw_gamma_nongamma_cutoff);
	obj->vdw_backbone_cutoff	      = 0;
	obj->vdw_use_extended_cutoff	      = 0;
	obj->vdw_extended_cutoff	      = 0;
	obj->vdw_potential		      = 0;
	obj->vdw_function		      = NULL;
	obj->vdw_clash_energy_at_hard_cutoff = 0;
	obj->vdw_lj_neighbour_hard	      = 0;
	obj->vdw_lj_hbonded_hard	      = 0;

	/* stress */
	obj->stress_k	   = 0.;
	obj->stress_angle = 0.;

	/* hydrogen bond */
	obj->hboh2 = 0.;
	obj->hbohn = 0.;
	obj->hbcoh = 0.;
	//this->hboh_decay_width = 0.;
	//this->hbohn_decay_width = 0.;
	//this->hbcoh_decay_width = 0.;
	obj->hbs = 0.;
	/* contact parameters */
	obj->touch2 = 0.;
	obj->part   = 0.;
	obj->split  = 0.;
	obj->sts    = 0.;
	/* biasing force constants */
	if (obj->contact_map_file)
		free(obj->contact_map_file);
	obj->bias_eta_beta	 = 0.;
	obj->bias_eta_alpha	 = 0.;
	obj->bias_kappa_alpha_3 = 0.;
	obj->bias_kappa_alpha_4 = 0.;
	obj->bias_kappa_beta	 = 0.;
	obj->prt		 = 0.;
	obj->bias_r_alpha	 = 0.;
	obj->bias_r_beta	 = 0.;
	/* hydrophobicity */
	obj->kauzmann_param		 = 0.;
	obj->hydrophobic_cutoff_range	 = 0.;
	obj->hydrophobic_min_separation = 0;
	//this->hydrophobic_min_cutoff = 0.;
	//this->hydrophobic_max_cutoff = 0.;
	//this->hydrophobic_max_Eshift = 0.;
	//this->hydrophobic_r = 0.;
	//this->hydrophobic_half_delta = 0.;
	/* electrostatics */
	obj->recip_dielectric_param	   = 0.;
	obj->debye_length_param	   = 0.;
	obj->electrostatic_min_separation = 0;
	/* side chain hydrogen bond parameters */
	obj->sidechain_hbond_strength_s2b   = 0.;
	obj->sidechain_hbond_strength_b2s   = 0.;
	obj->sidechain_hbond_strength_s2s   = 0.;
	obj->sidechain_hbond_cutoff	     = 0.;
	obj->sidechain_hbond_decay_width    = 0.;
	obj->sidechain_hbond_min_separation = 0;
	obj->sidechain_hbond_angle_cutoff   = -0.;
	/* secondary radius of gyration */
	obj->srgy_param	  = 0.;
	obj->srgy_offset	  = 0.;
	obj->hphobic_srgy_param  = 0.;
	obj->hphobic_srgy_offset = 0.;

	/* fixed amino acids */
	if (obj->fixed_aalist_file)
		free(obj->fixed_aalist_file);

	/*optimizing strategy*/
	obj->opt		    = 0;
	obj->opt_totE_weight	    = 1.0;
	obj->opt_firstlastE_weight = 0.0;
	obj->opt_extE_weight	    = 0.0;

	/* external potential */
	obj->external_potential_type = 0;
	for (int i = 0; i < 3; i++) {
		obj->external_direction[i] = EXTERNAL_NONE;
		obj->external_k[i]	    = 0.0;
		obj->external_r0[i]	    = 0.0;
	}
	obj->external_ztip = 0.0;
	if (obj->external_constrained_aalist_file)
		free(obj->external_constrained_aalist_file);
	/* external potential #2 */
	obj->external_potential_type2 = 0;
	for (int i = 0; i < 3; i++) {
		obj->external_direction2[i] = EXTERNAL_NONE;
		obj->external_k2[i]	     = 0.0;
		obj->external_r02[i]	     = 0.0;
	}
	obj->external_ztip2 = 0.0;
	if (obj->external_constrained_aalist_file2)
		free(obj->external_constrained_aalist_file2);

	if (obj->sidechain_properties)
		free(obj->sidechain_properties);
}

void flex_params_initialise(FLEX_params *obj)
{
	obj->number_of_processors = 0;
	obj->flex_cmd		   = NULL;
	obj->output_path	   = NULL;
	obj->outputpdb_filename   = NULL;
	obj->output_path	   = (char *)realloc(obj->output_path, DEFAULT_SHORT_STRING_LENGTH);
	strcpy(obj->output_path, "/tmp/");
	obj->outputpdb_filename = (char *)realloc(obj->outputpdb_filename, DEFAULT_SHORT_STRING_LENGTH);
	strcpy(obj->outputpdb_filename, "out.pdb");
	obj->fromnode			  = 7;
	obj->tonode			  = 7;
	obj->step			  = 0.01;
	obj->freq			  = 100;
	obj->totalconf			  = 100;
	obj->flex_dir			  = NULL;
	obj->filenames_to_read_in	  = NULL;
	obj->size_of_filename_to_read_in = 0;
	obj->hstrength_cutoff		  = 1.0;
	obj->only_bias_hbonds		  = 0;

	obj->acceptance_rate_aim	= 0.5;
	obj->acceptance_rate_tolerance = 0.03;
	obj->flex_changing_factor	= 0.8;

	obj->MCiter = 5000;
}

void flex_params_finalise(FLEX_params *obj)
{
	obj->number_of_processors = 0;
	obj->fromnode		   = 7;
	obj->tonode		   = 7;
	if (obj->output_path) {
		free(obj->output_path);
		obj->output_path = NULL;
	}
	if (obj->outputpdb_filename) {
		free(obj->outputpdb_filename);
		obj->outputpdb_filename = NULL;
	}
	if (obj->flex_cmd) {
		free(obj->flex_cmd);
		obj->flex_cmd = NULL;
	}
	if (obj->flex_dir) {
		free(obj->flex_dir);
		obj->flex_dir = NULL;
	}
	obj->step	= 0.01;
	obj->freq	= 100;
	obj->totalconf = 100;

	if (obj->size_of_filename_to_read_in != 0) {
		int i;
		for (i = 0; i < obj->size_of_filename_to_read_in; i++) {
			if (obj->filenames_to_read_in[i]) {
				free(obj->filenames_to_read_in[i]);
				obj->filenames_to_read_in[i] = NULL;
			}
		}
		free(obj->filenames_to_read_in);
		obj->filenames_to_read_in	  = NULL;
		obj->size_of_filename_to_read_in = 0;
	}

	obj->hstrength_cutoff = 1.0;
	obj->only_bias_hbonds = 0;

	obj->acceptance_rate_aim	= 0.1;
	obj->acceptance_rate_tolerance = 0.03;
	obj->flex_changing_factor	= 0.8;
}

/* vdW depths and shifts at the cutoffs for the atomic pairs */
void vdw_param_zero(model_params *obj)
{
	/* depths */

	obj->vdw_depth_ca_ca = 0;
	obj->vdw_depth_cb_cb = 0;
	obj->vdw_depth_c_c   = 0;
	obj->vdw_depth_n_n   = 0;
	obj->vdw_depth_o_o   = 0;

	obj->vdw_depth_ca_cb = 0;
	obj->vdw_depth_ca_c  = 0;
	obj->vdw_depth_ca_n  = 0;
	obj->vdw_depth_ca_o  = 0;

	obj->vdw_depth_cb_c = 0;
	obj->vdw_depth_cb_n = 0;
	obj->vdw_depth_cb_o = 0;

	obj->vdw_depth_c_n = 0;
	obj->vdw_depth_c_o = 0;

	obj->vdw_depth_n_o = 0;

	/* shifts */
	obj->vdw_shift = 0;

	obj->vdw_Eshift_ca_ca = 0;
	obj->vdw_Eshift_cb_cb = 0;
	obj->vdw_Eshift_c_c   = 0;
	obj->vdw_Eshift_n_n   = 0;
	obj->vdw_Eshift_o_o   = 0;

	obj->vdw_Eshift_ca_cb = 0;
	obj->vdw_Eshift_ca_c  = 0;
	obj->vdw_Eshift_ca_n  = 0;
	obj->vdw_Eshift_ca_o  = 0;

	obj->vdw_Eshift_cb_c = 0;
	obj->vdw_Eshift_cb_n = 0;
	obj->vdw_Eshift_cb_o = 0;

	obj->vdw_Eshift_c_n = 0;
	obj->vdw_Eshift_c_o = 0;

	obj->vdw_Eshift_n_o = 0;
}

/***********************************************************/
/****                DEFAULT  PARAMETERS                ****/
/***********************************************************/

/* Set CD learnt values as default for all parameters learnt
   when using the LJ vdW interaction potential */
/* TODO: update parameters */
void set_lj_default_params(model_params *obj)
{
	/* The vdW cutoff distances have to be calculated later, because
     the cutoff calculating routine depends on vdw.c */
	obj->vdw_potential = LJ_VDW_POTENTIAL;

	/* vdW  */
	/* atomic radii */
	/* radii from Ward et al, 1999 */
	// rca = 1.75, rcb = 1.75, rc = 1.65, rn = 1.55, ro = 1.40;
	/* radii from Hopfinger, 1973 */
	// rca = 1.57, rcb = 1.57, rc = 1.42, rn = 1.29, ro = 1.29
	// rs = 1.8 from wikipedia I'm sorry ,NB
	/* LINUS */
	// rca = 1.85, rcb = 2.0, rc = 1.85, rn = 1.75, ro = 1.6, rs = 2.0;
	obj->rca	   = 2.43;
	obj->rcb	   = 1.97;
	obj->rc	   = 1.82;
	obj->rn	   = 1.74;
	obj->ro	   = 1.98;
	obj->rs	   = 3.10;
	obj->vdw_depth_ca = 0.018;
	obj->vdw_depth_cb = 0.018;
	obj->vdw_depth_c  = 0.018;
	obj->vdw_depth_n  = 0.018;
	obj->vdw_depth_o  = 0.018;
	obj->vdw_depth_s  = 0.018;

	vdw_param_zero(obj);
	vdw_param_calculate(obj);

	obj->vdw_clash_energy_at_hard_cutoff = 30; //default value for LJ

	/* stress */
	obj->stress_k = 98.;

	/* hydrogen bond */
	obj->hboh2 = 4.04;
	obj->hbohn = 0.928;
	obj->hbcoh = 0.772;
	obj->hbs   = 4.98;

	/* biasing force constants */
	obj->bias_eta_beta   = 3.7;
	obj->bias_eta_alpha  = 15.3;
	obj->bias_kappa_beta = 0.85;
	obj->bias_r_beta     = 5.39;

	/* hydrophobicity */
	obj->kauzmann_param = 0.122;
	//this->hydrophobic_cutoff_range = 2.8;
	//this->hydrophobic_min_separation = 2;

	/* electrostatics */
	/* side chain hydrogen bond parameters */
	/* secondary radius of gyration */
}

/* Set CD learnt values as default for all parameters learnt
   when using the hard cutoff vdW interaction potential */
/* TODO: update parameters */
void set_hard_cutoff_default_params(model_params *obj)
{
	/* The vdW cutoff distances have to be calculated later, because
     the cutoff calculating routine depends on vdw.c */
	obj->vdw_potential = HARD_CUTOFF_VDW_POTENTIAL;

	/* vdW  */
	/* atomic radii */
	/* radii from Ward et al, 1999 */
	// rca = 1.75, rcb = 1.75, rc = 1.65, rn = 1.55, ro = 1.40;
	/* radii from Hopfinger, 1973 */
	// rca = 1.57, rcb = 1.57, rc = 1.42, rn = 1.29, ro = 1.29
	// rs = 1.8 from wikipedia I'm sorry ,NB
	/* LINUS */
	// rca = 1.85, rcb = 2.0, rc = 1.85, rn = 1.75, ro = 1.6, rs = 2.0;
	obj->rca	   = 1.57;
	obj->rcb	   = 1.57;
	obj->rc	   = 1.42;
	obj->rn	   = 1.29;
	obj->ro	   = 1.29;
	obj->rs	   = 2.00;
	obj->vdw_depth_ca = 0;
	obj->vdw_depth_cb = 0;
	obj->vdw_depth_c  = 0;
	obj->vdw_depth_n  = 0;
	obj->vdw_depth_o  = 0;
	obj->vdw_depth_s  = 0;

	vdw_param_zero(obj);
	vdw_param_calculate(obj);

	obj->vdw_clash_energy_at_hard_cutoff = 10.4; //default value for LJ

	/* stress */
	obj->stress_k = 90.;

	/* hydrogen bond */
	obj->hboh2 = 4.05;
	obj->hbohn = 0.930;
	obj->hbcoh = 0.770;
	obj->hbs   = 4.95;

	/* biasing force constants */
	obj->bias_eta_beta   = 4.5;
	obj->bias_eta_alpha  = 18;
	obj->bias_kappa_beta = 0.8;
	obj->prt	      = 1.;
	obj->bias_r_beta     = 5.65;

	/* hydrophobicity */
	obj->kauzmann_param = 0.13;
	//this->hydrophobic_cutoff_range = 2.8;
	//this->hydrophobic_min_separation = 2;

	/* electrostatics */
	/* side chain hydrogen bond parameters */
	/* secondary radius of gyration */
}

/***********************************************************/
/****                 COPYING  ROUTINES                 ****/
/***********************************************************/

/* Copy a string, making sure the null character is copied, too */
/* This will allocate new memory for the new string, so it has to have been freed before if it was used. */
void copy_string(char **const to, const char *const from)
{
	if (from == NULL) {
		*to = NULL;
	} else {
		//if (*to) free(*to); //this would crash things in model_params_copy
		//fprintf(stderr,"string from: %s, of length %d.\n",from,(int)strlen(from));
		*to = (char *)malloc((strlen(from) + 1) * sizeof(char));
		if (*to == NULL)
			stop("Unable to allocate memory in copy_string.");
		strcpy(*to, from);
		//fprintf(stderr,"string from: %s, to: %s.\n",from,*to);
	}
}

/* Copy model parameters */
void model_params_copy(model_params *to, model_params *from)
{
	*to = *from;
	/* strings */
	copy_string(&(to->contact_map_file), from->contact_map_file);
	copy_string(&(to->fixed_aalist_file), from->fixed_aalist_file);
	copy_string(&(to->external_constrained_aalist_file), from->external_constrained_aalist_file);
	copy_string(&(to->external_constrained_aalist_file2), from->external_constrained_aalist_file2);
	/* sidechain_properties */
	sidechain_properties_ *temp;
	temp = (sidechain_properties_ *)malloc(sizeof(sidechain_properties_) * 31);
	if (!temp)
		stop("Unable to allocate temp memory in model_params_copy.");
	to->sidechain_properties = temp;
	memcpy(to->sidechain_properties, from->sidechain_properties,
	       31 * sizeof(sidechain_properties_));
	/* vdw cutoff matrices */
	if (from->vdw_gamma_gamma_cutoff) {
		double *temp1;
		temp1 = (double *)malloc(sizeof(double) * 702);
		if (!temp1)
			stop("Unable to allocate temp1 memory in model_params_copy.");
		to->vdw_gamma_gamma_cutoff = temp1;
		memcpy(to->vdw_gamma_gamma_cutoff, from->vdw_gamma_gamma_cutoff,
		       702 * sizeof(double));
	}
	if (from->vdw_gamma_nongamma_cutoff) {
		double *temp2;
		temp2 = (double *)malloc(sizeof(double) * 702);
		if (!temp2)
			stop("Unable to allocate temp1 memory in model_params_copy.");
		to->vdw_gamma_nongamma_cutoff = temp2;
		memcpy(to->vdw_gamma_nongamma_cutoff, from->vdw_gamma_nongamma_cutoff,
		       702 * sizeof(double));
	}
}

/* Copying simulation parameters (including model parameters) */
void sim_params_copy(simulation_params *to, simulation_params *from)
{
	*to = *from;

	//TODO file pointers are copied, and files will be closed if the copy is finalised
	//to->infile = from->infile;
	//to->outfile = from->outfile;
	//to->checkpoint_file = from->checkpoint_file;

	//strings
	copy_string(&(to->prm), from->prm);
	copy_string(&(to->seq), from->seq);
	copy_string(&(to->sequence), from->sequence);
	copy_string(&(to->infile_name), from->infile_name);
	copy_string(&(to->outfile_name), from->outfile_name);
	copy_string(&(to->checkpoint_filename), from->checkpoint_filename);

	//double arrays
	double *temp = 0;
	temp	     = (double *)malloc(sizeof(double) * 36);
	if (!temp)
		stop("Unable to allocate temp memory in sim_params_copy.");
	to->energy_gradient = temp;
	memcpy(to->energy_gradient, from->energy_gradient, sizeof(double) * 36);

	temp = (double *)malloc(sizeof(double) * 36);
	if (!temp)
		stop("Unable to allocate temp memory in sim_params_copy.");
	to->energy_probe_1_this = temp;
	memcpy(to->energy_probe_1_this, from->energy_probe_1_this, sizeof(double) * 36);

	temp = (double *)malloc(sizeof(double) * 36);
	if (!temp)
		stop("Unable to allocate temp memory in sim_params_copy.");
	to->energy_probe_1_last = temp;
	memcpy(to->energy_probe_1_last, from->energy_probe_1_last, sizeof(double) * 36);

	//integer arrays
	int *temp2 = (int *)malloc(sizeof(int) * 36);
	if (!temp2)
		stop("Unable to allocate temp memory2 in sim_params_copy.");
	to->energy_probe_1_calc = temp2;
	memcpy(to->energy_probe_1_calc, from->energy_probe_1_calc, sizeof(int) * 36);

	if (from->seq != NULL && from->sequence != NULL && from->MC_lookup_table != NULL && from->MC_lookup_table_n != NULL) {
		int N = 4 * (from->NAA + strlen(from->sequence) - strlen(from->seq));
		temp2 = (int *)malloc(sizeof(int) * N);
		if (!temp2)
			stop("Unable to allocate temp memory2 in sim_params_copy.");
		to->MC_lookup_table = temp2;
		memcpy(to->MC_lookup_table, from->MC_lookup_table, sizeof(int) * N);
		//MC lookup table length
		temp2 = (int *)malloc(sizeof(int) * 4);
		if (!temp2)
			stop("Unable to allocate temp memory2 in sim_params_copy.");
		to->MC_lookup_table_n = temp2;
		memcpy(to->MC_lookup_table_n, from->MC_lookup_table_n, sizeof(int) * 4);
	} else {
		to->MC_lookup_table   = NULL;
		to->MC_lookup_table_n = NULL;
	}

	//to->protein_model = malloc(sizeof(model_params));
	//if (!to->protein_model) stop("Unable to allocate protein_model memory in sim_params_copy.");

	model_params_copy(&(to->protein_model), &(from->protein_model));
	flex_params_copy(&(to->flex_params), &(from->flex_params));
}

void flex_params_copy(FLEX_params *to, FLEX_params *from)
{
	*to = *from;
	copy_string(&(to->output_path), from->output_path);
	copy_string(&(to->outputpdb_filename), from->outputpdb_filename);
	copy_string(&(to->flex_cmd), from->flex_cmd);
	copy_string(&(to->flex_dir), from->flex_dir);

	if (to->size_of_filename_to_read_in != 0) {
		to->filenames_to_read_in = NULL;
		to->filenames_to_read_in = (char **)malloc(sizeof(char *) * to->size_of_filename_to_read_in);
		int i;
		for (i = 0; i < to->size_of_filename_to_read_in; i++) {
			copy_string(&(to->filenames_to_read_in[i]), from->filenames_to_read_in[i]);
		}
	}
}

/***********************************************************/
/****                 READING  ROUTINES                 ****/
/***********************************************************/

void flex_setup_command(FLEX_params *obj)
{
	if (obj->size_of_filename_to_read_in > 0) {
		int f;
		for (f = 0; f < obj->size_of_filename_to_read_in; f++) {
			free(obj->filenames_to_read_in[f]);
		}
		free(obj->filenames_to_read_in);
		obj->filenames_to_read_in = NULL;
	}

	obj->size_of_filename_to_read_in = 0;
	obj->mode			  = obj->fromnode + (int)(rand() / (double)RAND_MAX * (obj->tonode - obj->fromnode + 1)) % (obj->tonode - obj->fromnode + 1);
	//for(mode = this->fromnode; mode <= this->tonode; mode++){
	obj->freq = obj->totalconf / 2 + (int)(rand() / (double)RAND_MAX * (obj->totalconf / 2)) % (obj->totalconf / 2);
	//for(freq = this->freq; freq <= this->totalconf; freq+=this->freq){
	//this->freq

	obj->size_of_filename_to_read_in += 2;
	obj->filenames_to_read_in					  = (char **)realloc(obj->filenames_to_read_in, sizeof(char *) * obj->size_of_filename_to_read_in);
	obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 1] = NULL;
	obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 2] = NULL;
	obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 1] = (char *)malloc(sizeof(char) * DEFAULT_LONG_STRING_LENGTH);
	obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 2] = (char *)malloc(sizeof(char) * DEFAULT_LONG_STRING_LENGTH);
	sprintf(obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 2], "%sRuns/Mode%02d-pos/out_froda_%08d.pdb", obj->output_path, obj->mode, obj->freq);
	sprintf(obj->filenames_to_read_in[obj->size_of_filename_to_read_in - 1], "%sRuns/Mode%02d-neg/out_froda_%08d.pdb", obj->output_path, obj->mode, obj->freq);

	//}

	//}

	//fprintf(stdout,"Mode: %d Freq %d\n",mode,freq); fflush(stdout);

	if (obj->flex_cmd) {
		free(obj->flex_cmd);
		obj->flex_cmd = NULL;
	}
	obj->flex_cmd = (char *)malloc(sizeof(char) * 1000);
	sprintf(obj->flex_cmd, "%s%s %s %s %d %d %lf %d %d %s", obj->flex_dir, "flex_script.sh ", obj->output_path, obj->outputpdb_filename, obj->mode, obj->mode, obj->step, obj->freq, obj->freq, obj->flex_dir);
}

/* read in model parameters */
int flex_param_read(char *prm, FLEX_params *obj)
{
	char outdir_string[256] = "";
	char flex_dir[256]	= "";
	int k			= sscanf(prm, "FLEX=%d,%d,%d,%d,%255[^,],%255[^,],%lf,%lf,%lf", &(obj->number_of_processors), &(obj->totalconf), &(obj->fromnode), &(obj->tonode), outdir_string, flex_dir, &(obj->acceptance_rate_aim), &(obj->hstrength_cutoff), &(obj->step));

	int returnval = 5;

	//if(this->number_of_processors == 0) return 4;
	if (obj->hstrength_cutoff > 1.0 || obj->hstrength_cutoff <= 0.0) {
		stop("FLEX hbond strength cutoff must be in (0,1]\n");
	}
	if (obj->fromnode < 7 || obj->tonode < 7) {
		stop("Error: node numbers for FLEX must be at least 7\n");
	}
	obj->flex_dir = (char *)malloc(sizeof(char) * DEFAULT_SHORT_STRING_LENGTH);

	if (obj->totalconf == 0)
		stop("Error totalconf = 0\n");

	if (k >= 5) {
		sprintf(obj->output_path, "%s", outdir_string);
		returnval += strlen(outdir_string);

		for (int digit = 1; digit <= obj->totalconf; digit *= 10) {
			returnval++;
		}
		for (int digit = 1; digit <= obj->fromnode; digit *= 10) {
			returnval++;
		}
		for (int digit = 1; digit <= obj->tonode; digit *= 10) {
			returnval++;
		}
		for (int digit = 1; digit <= obj->number_of_processors; digit *= 10) {
			returnval++;
		}

		returnval += 4;
	}
	if (k >= 6) {
		strcpy(obj->flex_dir, flex_dir);
		returnval += strlen(flex_dir) + 1;
	}

	flex_setup_command(obj);

	return returnval;
}

void model_param_read(char *prm, /* input line */
		      model_params *obj, FLEX_params *nma_params)
{
	int k;
	int start;
	int explicit_contact_map_file = 0;
	int found_param;
	char error_string[DEFAULT_LONG_STRING_LENGTH] = "";

	if (prm == NULL) {
		fprintf(stderr, "WARNING! No command line parameter line was given.\n");
		return;
	}
	//fprintf(stderr,"%s\n",prm);

	/* Read parameters one by one */
	while (strlen(prm) > 0) {
		//fprintf(stderr,"%s\n",prm);

		start	    = 1;
		found_param = 0;

		/* backbone H-bond */
		k = sscanf(prm, "Hbond=%lf,%lf,%lf,%lf",
			   //k=sscanf(prm, "Hbond=%lf,%lf,%lf,%lf,%lf,%lf,%lf",
			   &(obj->hboh2),
			   &(obj->hbohn),
			   &(obj->hbcoh),
			   &(obj->hbs) /*,
		&(this->hboh_decay_width),
		&(this->hbohn_decay_width),
		&(this->hbcoh_decay_width) */
		);
		//fprintf(stderr,"Read in %d h-bond params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 6;
		}

		/* optimizing strategy*/
		k = sscanf(prm, "Opt=%d,%lf,%lf,%lf",
			   &(obj->opt),
			   &(obj->opt_totE_weight),
			   &(obj->opt_extE_weight),
			   &(obj->opt_firstlastE_weight));
		//fprintf(stderr,"Read in %d optimizing strategy totE %g.\n", this->opt, this->opt_totE_weight);

		if (k > 0) {
			found_param += 1;
			start = 4;
		}

		/* contact parameters */
		k = sscanf(prm, "Contact=%lf,%lf,%lf,%lf",
			   &(obj->touch2),
			   &(obj->part),
			   &(obj->split),
			   &(obj->sts));
		//fprintf(stderr,"Read in %d contact params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 8;
		}

		char gamma_string[256];
		/* gamma atoms of the model */
		k = sscanf(prm, "Gamma=%255[^,],%d,%d,%d,%d",
			   gamma_string,
			   &(obj->use_original_gamma_atoms),
			   &(obj->use_3_states),
			   &(obj->fix_chi_angles),
			   &(obj->fix_CA_atoms));
		//fprintf(stderr,"Read in %d gamma params.\n",k);
		if (k > 0) {
			//		fprintf(stderr,"The gamma string is %s.\n",gamma_string);
			if (strcmp(gamma_string, "NONE") == 0) {
				obj->use_gamma_atoms = NO_GAMMA;
			} else if (strcmp(gamma_string, "LINUS_GAMMA") == 0) {
				obj->use_gamma_atoms = LINUS_GAMMA;
			} else if (strcmp(gamma_string, "CORRECT_GAMMA") == 0) {
				obj->use_gamma_atoms = CORRECT_GAMMA;
			} else if (strcmp(gamma_string, "CORRECT_KMQR_GAMMA") == 0) {
				obj->use_gamma_atoms = CORRECT_KMQR_GAMMA;
			} else {
				sprintf(error_string, "Unknown value for gamma model (%s).  It must be one of NONE, LINUS_GAMMA, CORRECT_GAMMA and CORRECT_KMQR_GAMMA.", gamma_string);
				stop(error_string);
			}
			if (obj->use_gamma_atoms == NO_GAMMA) {
				fprintf(stderr, "WARNING! Not using gamma atoms.\n");
				fprintf(stderr, "WARNING! If you want to set an extended cutoff value for this model to make it faster, do not forget to specify if in the VDW=... parameters, otherwise the default value for the gamma atom including model will be used.\n");
			}

			found_param += 1;
			start = strlen(gamma_string) + 6; //B=gamma_string...
		}

		/* vdW radii */
		char potential_string[256];
		k = sscanf(prm, "VDW=%255[^,],%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf,%d,%d,%lf,%lf",
			   potential_string,
			   &(obj->rca),
			   &(obj->rcb),
			   &(obj->rc),
			   &(obj->rn),
			   &(obj->ro),
			   &(obj->rs),
			   &(obj->rel_vdw_cutoff),
			   &(obj->vdw_depth_ca),
			   &(obj->vdw_depth_cb),
			   &(obj->vdw_depth_c),
			   &(obj->vdw_depth_n),
			   &(obj->vdw_depth_o),
			   &(obj->vdw_depth_s),
			   &(obj->vdw_uniform_depth),
			   &(obj->vdw_use_extended_cutoff),
			   &(obj->vdw_extended_cutoff),
			   &(obj->vdw_clash_energy_at_hard_cutoff));
		if (k > 0) {
			//fprintf(stderr,"%s\n",potential_string);
			if (strcmp(potential_string, "hard_cutoff") == 0) {
				obj->vdw_potential = HARD_CUTOFF_VDW_POTENTIAL;
				//set defaults for the hard cutoff model
				if (k < 18)
					obj->vdw_clash_energy_at_hard_cutoff = 10.4;
				if (k < 14) {
					obj->vdw_depth_ca = 0;
					obj->vdw_depth_cb = 0;
					obj->vdw_depth_c  = 0;
					obj->vdw_depth_n  = 0;
					obj->vdw_depth_o  = 0;
					obj->vdw_depth_s  = 0;
				}
			} else if (strcmp(potential_string, "lj") == 0) {
				obj->vdw_potential = LJ_VDW_POTENTIAL;
			} else {
				sprintf(error_string, "Unknown value for vdW potential model (%s).  It must be one of hard_cutoff and lj.", potential_string);
				stop(error_string);
			}
			found_param += 1;
			start = strlen(potential_string) + 4;
		}

		vdw_param_calculate(obj);
		//CAUTION!: aadict.c depends on params.c's model_params.  This means that
		//    initialize_sidechain_properties will have to be called after all updates
		//    of the vdW parameters; it can't be called from here, due to circular dependencies.
		//initialize_sidechain_properties(this);

		/* LJ parameters */
		//k=sscanf(prm, "LJ=%d,%d",
		//	   potenti,
		//	   &(this->vdw_lj_neighbour_hard),
		//	   &(this->vdw_lj_hbonded_hard));
		//if (k>0) {
		//	found_param += 1;
		//	start = 3;
		//}

		/* stress */
		k = sscanf(prm, "Stress=%lf,%lf",
			   &(obj->stress_k),
			   &(obj->stress_angle));
		if (k > 0) {
			found_param += 1;
			start = 7;
		}

		/* bias potential */
		char contact_map_file[256];
		if ((k = sscanf(prm, "Bias=%255[^,],%lf,%lf,%lf,%lf,%lf,%lf,%lf,%lf",
				contact_map_file,
				&(obj->bias_eta_beta),
				&(obj->bias_eta_alpha),
				&(obj->bias_kappa_alpha_3),
				&(obj->bias_kappa_alpha_4),
				&(obj->bias_kappa_beta),
				&(obj->prt),
				&(obj->bias_r_alpha),
				&(obj->bias_r_beta))) > 0) {
			obj->contact_map_file = (char *)realloc(obj->contact_map_file, DEFAULT_SHORT_STRING_LENGTH);
			strcpy(obj->contact_map_file, contact_map_file);
			//		this->contact_map_file = contact_map_file;
			explicit_contact_map_file = 1;

			found_param += 1;
			start = strlen(contact_map_file) + 5; //B=contact_map_file...
		}
		//fprintf(stderr,"Read in %d bias params.\n",k);

		/* hydrophobic parameters */
		// 1/dist potential form
		//k=sscanf(prm, "Hydrophobic=%lf,%d,%lf",
		//	&(this->kauzmann_param),
		//	&(this->hydrophobic_min_separation),
		//	&(this->hydrophobic_max_cutoff));
		//if (k==3) this->hydrophobic_max_Eshift = 1.0 / this->hydrophobic_max_cutoff;
		// Spline potential form
		//k=sscanf(prm, "Hydrophobic=%lf,%d,%lf,%lf",
		//	&(this->kauzmann_param),
		//	&(this->hydrophobic_min_separation),
		//	&(this->hydrophobic_r),
		//	&(this->hydrophobic_half_delta));
		// Linear decay potential form (default)
		k = sscanf(prm, "Hydrophobic=%lf,%d,%lf",
			   &(obj->kauzmann_param),
			   &(obj->hydrophobic_min_separation),
			   &(obj->hydrophobic_cutoff_range));
		//fprintf(stderr,"Read in %d hydrophobic params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 12;
		}

		k = sscanf(prm, "Fixit=%d",
			   &(obj->fixit));
		if (k > 0) {
			found_param += 1;
			start = 6;
		}

		/* electrostatic parameters */
		k = sscanf(prm, "Elec=%lf,%lf,%d",
			   &(obj->recip_dielectric_param),
			   &(obj->debye_length_param),
			   &(obj->electrostatic_min_separation));
		//fprintf(stderr,"Read in %d electrostatic params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 5;
		}

		/* side chain hydrogen bond parameters */
		k = sscanf(prm, "SchHbond=%lf,%lf,%lf,%lf,%lf,%d",
			   &(obj->sidechain_hbond_strength_s2b),
			   &(obj->sidechain_hbond_strength_b2s),
			   &(obj->sidechain_hbond_strength_s2s),
			   &(obj->sidechain_hbond_angle_cutoff),
			   &(obj->sidechain_hbond_decay_width),
			   &(obj->sidechain_hbond_min_separation));
		//fprintf(stderr,"Read in %d sidechain h-bond params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 9;
		}

		/* secondary radius of gyration parameters */
		k = sscanf(prm, "Rgyr=%lf,%lf,%lf,%lf",
			   &(obj->srgy_param),
			   &(obj->srgy_offset),
			   &(obj->hphobic_srgy_param),
			   &(obj->hphobic_srgy_offset));
		//fprintf(stderr,"Read in %d secondary radius of gyration params.\n",k);
		if (k > 0) {
			found_param += 1;
			start = 5;
		}

		/* S-S bond */
		k = sscanf(prm, "SSbond=%lf,%lf,%lf,%lf",
			   &(obj->Sbond_strength),
			   &(obj->Sbond_distance),
			   &(obj->Sbond_cutoff),
			   &(obj->Sbond_dihedral_cutoff));
		if (k > 0) {
			found_param += 1;
			start = 7;
		}

		/* fixed amino acids */
		char fixed_file[256];
		if ((k = sscanf(prm, "fixed=%255[^,]", fixed_file)) == 1) {
			fprintf(stderr, "setting fixed amino acid list file %s\n", fixed_file);
			obj->fixed_aalist_file = (char *)realloc(obj->fixed_aalist_file, DEFAULT_SHORT_STRING_LENGTH);
			strcpy(obj->fixed_aalist_file, fixed_file);
			found_param += 1;
			start = strlen(fixed_file) + strlen("fixed=");
		}

		/* external potential */
		int xdir = 0;
		int ydir = 0;
		int zdir = 0;
		char constraint_file[256];
		k = sscanf(prm, "external=%d", &(obj->external_potential_type));
		if (k > 0) {
			fprintf(stderr, "found external potential parameters %d \n", k);
			int l;
			if (obj->external_potential_type == 1) {
				l = sscanf(prm + 9, "%d,%255[^,],%lf,%lf",
					   &(obj->external_potential_type), constraint_file, &(obj->external_k[0]), &(obj->external_r0[0])); //save r0, k into 1st vector element
				fprintf(stderr, "found external potential parameters %d \n", l);
				//stop("unimplemented");
				if (l > 1) {
					fprintf(stderr, "setting constrained list file %s\n", constraint_file);
					obj->external_constrained_aalist_file = (char *)realloc(obj->external_constrained_aalist_file, DEFAULT_SHORT_STRING_LENGTH);
					strcpy(obj->external_constrained_aalist_file, constraint_file);
				}

			} else if (obj->external_potential_type == 2) { /* unimplemented */
				stop("unimplemented");
				l = sscanf(prm + 9, "%d,%d,%lf,%lf,%d,%lf,%lf,%d,%lf,%lf",
					   &(obj->external_potential_type), &xdir, &(obj->external_k[0]), &(obj->external_r0[0]),
					   &ydir, &(obj->external_k[1]), &(obj->external_r0[1]),
					   &zdir, &(obj->external_k[2]), &(obj->external_r0[2]));
				if (l > 0) {
					/* check x direction */
					if (xdir == -1)
						obj->external_direction[0] = EXTERNAL_NEGATIVE;
					else if (xdir == 1)
						obj->external_direction[0] = EXTERNAL_POSITIVE;
					else if (xdir == 2)
						obj->external_direction[0] = EXTERNAL_POSNEG;
					else if (xdir == 0)
						obj->external_direction[0] = EXTERNAL_NONE;
					else
						stop("external direction has to be one of -1(negative), 0(none), 1(positive) or 2 (positive and negative)");
					/* check y direction */
					if (ydir == -1)
						obj->external_direction[1] = EXTERNAL_NEGATIVE;
					else if (ydir == 1)
						obj->external_direction[1] = EXTERNAL_POSITIVE;
					else if (ydir == 2)
						obj->external_direction[1] = EXTERNAL_POSNEG;
					else if (ydir == 0)
						obj->external_direction[1] = EXTERNAL_NONE;
					else
						stop("external direction has to be one of -1(negative), 0(none), 1(positive) or 2 (positive and negative)");
					/* check z direction */
					if (zdir == -1)
						obj->external_direction[2] = EXTERNAL_NEGATIVE;
					else if (zdir == 1)
						obj->external_direction[2] = EXTERNAL_POSITIVE;
					else if (zdir == 2)
						obj->external_direction[2] = EXTERNAL_POSNEG;
					else if (zdir == 0)
						obj->external_direction[2] = EXTERNAL_NONE;
					else
						stop("external direction has to be one of -1(negative), 0(none), 1(positive) or 2 (positive and negative)");
				}
			} else if (obj->external_potential_type == 3) { /* conical potential */
				l = sscanf(prm + 9, "%d,%255[^,],%lf,%lf,%lf",
					   &(obj->external_potential_type), constraint_file, &(obj->external_k[0]), &(obj->external_r0[0]), &(obj->external_ztip)); //save r0, k into 1st vector element
				if (l == 5) {
					fprintf(stderr, "setting constrained list file %s\n", constraint_file);
					obj->external_constrained_aalist_file = (char *)realloc(obj->external_constrained_aalist_file, DEFAULT_SHORT_STRING_LENGTH);
					strcpy(obj->external_constrained_aalist_file, constraint_file);
				} else {
					stop("conical potential needs 4 parameters (constraint list file,k,r0,ztip)");
				}
			} else if (obj->external_potential_type == 5) {
				l = sscanf(prm + 9, "%d,%255[^,],%lf,%lf",
					   &(obj->external_potential_type), constraint_file, &(obj->external_k[0]), &(obj->external_r0[0])); //save r0, k into 1st vector element
				fprintf(stderr, "found external potential parameters %d \n", l);
				//stop("unimplemented");
				if (l > 1) {
					fprintf(stderr, "setting constrained list file %s\n", constraint_file);
					obj->external_constrained_aalist_file = (char *)realloc(obj->external_constrained_aalist_file, DEFAULT_SHORT_STRING_LENGTH);
					strcpy(obj->external_constrained_aalist_file, constraint_file);
				}
			} else {
				stop("unknown external potential type, has to be 1 (cylindrical around z) or 3 (conical around z).");
			}
			found_param += 1;
			start = strlen(constraint_file) + 9 + 2; //2 comes from the type and the comma after
								 //fprintf(stderr,"setting found_param to %d and start to %d\n",found_param,start);
		}
		/* external potential 2 */
		char constraint_file2[256];
		k = sscanf(prm, "external2=%d", &(obj->external_potential_type2));
		if (k > 0) {
			fprintf(stderr, "found external2 potential parameters %d\n", obj->external_potential_type2);
			int l;
			if (obj->external_potential_type2 == 1) {
				l = sscanf(prm + 10, "%d,%255[^,],%lf,%lf",
					   &(obj->external_potential_type2), constraint_file2, &(obj->external_k2[0]), &(obj->external_r02[0])); //save r0, k into 1st vector element
				if (l > 1) {
					fprintf(stderr, "setting constrained list file %s\n", constraint_file2);
					obj->external_constrained_aalist_file2 = (char *)realloc(obj->external_constrained_aalist_file2, DEFAULT_SHORT_STRING_LENGTH);
					strcpy(obj->external_constrained_aalist_file2, constraint_file2);
				}
			} else if (obj->external_potential_type2 == 3) { /* conical potential */
				l = sscanf(prm + 9, "%d,%255[^,],%lf,%lf,%lf",
					   &(obj->external_potential_type2), constraint_file2, &(obj->external_k2[0]), &(obj->external_r02[0]), &(obj->external_ztip2)); //save r0, k into 1st vector element
				if (l == 5) {
					fprintf(stderr, "setting constrained list file %s\n", constraint_file2);
					obj->external_constrained_aalist_file2 = (char *)realloc(obj->external_constrained_aalist_file2, DEFAULT_SHORT_STRING_LENGTH);
					strcpy(obj->external_constrained_aalist_file2, constraint_file2);
				} else {
					stop("conical potential needs 4 parameters (constraint list file,k,r0,ztip)");
				}
			} else if (obj->external_potential_type2 == 4) {
				l = sscanf(prm + 10, "%d,%255[^,],%lf,%lf", &(obj->external_potential_type2), constraint_file2, &(obj->external_k2[0]), &(obj->external_r02[0]));
				fprintf(stderr, "setting cyclic peptide %s \n", constraint_file2);
			} else {
				stop("unknown external2 potential type, has to be 1.");
			}
			found_param += 1;
			start = strlen(constraint_file2) + 10 + 2; //2 comes from the type and the comma after
								   //fprintf(stderr,"setting found_param to %d and start to %d\n",found_param,start);
		}

		/*dummy position for FLEX */
		char temp[DEFAULT_LONG_STRING_LENGTH];
		k = sscanf(prm, "FLEX=%s", temp);
		if (k > 0) {
			start = flex_param_read(prm, nma_params);
			found_param += 1;
		}

		/* Check for more than one parameters found */
		if (found_param > 1) {
			sprintf(error_string, "The same section of the parameter line was used to read in more than one parameters.  Prm: %s", prm);
			stop(error_string);
		}

		/* Check for unknown parameters */
		if (found_param == 0) {
			sprintf(error_string, "Unknown parameter in prm string: %s", prm);
			stop(error_string);
		}

		/* Shift the prm to the next parameter entry */
		int next = 0;
		for (int i = start; (next == 0 && i <= strlen(prm)); i++) {
			if (isalpha(prm[i]))
				next = i;
		}
		if (next > 0 && next < strlen(prm)) {
			/* the new prm is >=1 long */
			prm = prm + next;
		} else {
			//model_param_print(*this);
			if (!explicit_contact_map_file)
				fprintf(stderr, "WARNING: No contact map specified.");
			return;
		}
	}
}

/* calculating vdW depths and shifts at the cutoffs for the atomic pairs,
   not to have to recalculate on the fly */
void vdw_param_calculate(model_params *obj)
{
	/* depths */

	// quick check that nothing is negative
	if (obj->vdw_depth_ca < 0)
		obj->vdw_depth_ca = 0;
	if (obj->vdw_depth_cb < 0)
		obj->vdw_depth_cb = 0;
	if (obj->vdw_depth_c < 0)
		obj->vdw_depth_c = 0;
	if (obj->vdw_depth_n < 0)
		obj->vdw_depth_n = 0;
	if (obj->vdw_depth_o < 0)
		obj->vdw_depth_o = 0;
	if (obj->vdw_depth_s < 0)
		obj->vdw_depth_s = 0;

	if (obj->vdw_uniform_depth) {
		obj->vdw_depth_ca_sqrt = obj->vdw_depth_cb_sqrt =
			obj->vdw_depth_c_sqrt =
				obj->vdw_depth_n_sqrt =
					obj->vdw_depth_o_sqrt =
						obj->vdw_depth_s_sqrt = sqrt(obj->vdw_depth_ca);
		obj->vdw_depth_ca_ca				       = obj->vdw_depth_cb_cb =
			obj->vdw_depth_c_c =
				obj->vdw_depth_n_n =
					obj->vdw_depth_o_o =
						obj->vdw_depth_ca_cb =
							obj->vdw_depth_ca_c =
								obj->vdw_depth_ca_n =
									obj->vdw_depth_ca_o =

										obj->vdw_depth_cb_c =
											obj->vdw_depth_cb_n =
												obj->vdw_depth_cb_o =

													obj->vdw_depth_c_n =
														obj->vdw_depth_c_o =

															obj->vdw_depth_n_o = obj->vdw_depth_ca;
		/* shifts */

		double shift	= pow(1 / obj->rel_vdw_cutoff, 12) - 2 * pow(1 / obj->rel_vdw_cutoff, 6);
		obj->vdw_shift = shift;

		obj->vdw_Eshift_ca_ca = obj->vdw_Eshift_cb_cb =
			obj->vdw_Eshift_c_c =
				obj->vdw_Eshift_n_n =
					obj->vdw_Eshift_o_o =
						obj->vdw_Eshift_ca_cb =
							obj->vdw_Eshift_ca_c =
								obj->vdw_Eshift_ca_n =
									obj->vdw_Eshift_ca_o =
										obj->vdw_Eshift_cb_c =
											obj->vdw_Eshift_cb_n =
												obj->vdw_Eshift_cb_o =
													obj->vdw_Eshift_c_n =
														obj->vdw_Eshift_c_o =
															obj->vdw_Eshift_n_o = obj->vdw_depth_ca_ca * shift;
	} else {
		obj->vdw_depth_ca_sqrt = sqrt(obj->vdw_depth_ca);
		obj->vdw_depth_cb_sqrt = sqrt(obj->vdw_depth_cb);
		obj->vdw_depth_c_sqrt	= sqrt(obj->vdw_depth_c);
		obj->vdw_depth_n_sqrt	= sqrt(obj->vdw_depth_n);
		obj->vdw_depth_o_sqrt	= sqrt(obj->vdw_depth_o);
		obj->vdw_depth_s_sqrt	= sqrt(obj->vdw_depth_s);

		obj->vdw_depth_ca_ca = obj->vdw_depth_ca;
		obj->vdw_depth_cb_cb = obj->vdw_depth_cb;
		obj->vdw_depth_c_c   = obj->vdw_depth_c;
		obj->vdw_depth_n_n   = obj->vdw_depth_n;
		obj->vdw_depth_o_o   = obj->vdw_depth_o;

		obj->vdw_depth_ca_cb = sqrt(obj->vdw_depth_ca * obj->vdw_depth_cb);
		obj->vdw_depth_ca_c  = sqrt(obj->vdw_depth_ca * obj->vdw_depth_c);
		obj->vdw_depth_ca_n  = sqrt(obj->vdw_depth_ca * obj->vdw_depth_n);
		obj->vdw_depth_ca_o  = sqrt(obj->vdw_depth_ca * obj->vdw_depth_o);

		obj->vdw_depth_cb_c = sqrt(obj->vdw_depth_cb * obj->vdw_depth_c);
		obj->vdw_depth_cb_n = sqrt(obj->vdw_depth_cb * obj->vdw_depth_n);
		obj->vdw_depth_cb_o = sqrt(obj->vdw_depth_cb * obj->vdw_depth_o);

		obj->vdw_depth_c_n = sqrt(obj->vdw_depth_c * obj->vdw_depth_n);
		obj->vdw_depth_c_o = sqrt(obj->vdw_depth_c * obj->vdw_depth_o);

		obj->vdw_depth_n_o = sqrt(obj->vdw_depth_n * obj->vdw_depth_o);

		/* shifts */

		double shift	= pow(1 / obj->rel_vdw_cutoff, 12) - 2 * pow(1 / obj->rel_vdw_cutoff, 6);
		obj->vdw_shift = shift;

		obj->vdw_Eshift_ca_ca = obj->vdw_depth_ca_ca * shift;
		obj->vdw_Eshift_cb_cb = obj->vdw_depth_cb_cb * shift;
		obj->vdw_Eshift_c_c   = obj->vdw_depth_c_c * shift;
		obj->vdw_Eshift_n_n   = obj->vdw_depth_n_n * shift;
		obj->vdw_Eshift_o_o   = obj->vdw_depth_o_o * shift;

		obj->vdw_Eshift_ca_cb = obj->vdw_depth_ca_cb * shift;
		obj->vdw_Eshift_ca_c  = obj->vdw_depth_ca_c * shift;
		obj->vdw_Eshift_ca_n  = obj->vdw_depth_ca_n * shift;
		obj->vdw_Eshift_ca_o  = obj->vdw_depth_ca_o * shift;

		obj->vdw_Eshift_cb_c = obj->vdw_depth_cb_c * shift;
		obj->vdw_Eshift_cb_n = obj->vdw_depth_cb_n * shift;
		obj->vdw_Eshift_cb_o = obj->vdw_depth_cb_o * shift;

		obj->vdw_Eshift_c_n = obj->vdw_depth_c_n * shift;
		obj->vdw_Eshift_c_o = obj->vdw_depth_c_o * shift;

		obj->vdw_Eshift_n_o = obj->vdw_depth_n_o * shift;
	}
}

/***********************************************************/
/****                 PRINTING ROUTINES                 ****/
/***********************************************************/

/* Printing the vdW backbone cutoff and the gamma - gamma and gamma - nongamma cutoff matrices */
void print_vdw_cutoff_distances(model_params *mod_params, FILE *outfile)
{
	int l, m;

	fprintf(outfile, "vdW backbone cutoff: %g\n", mod_params->vdw_backbone_cutoff);

	if (mod_params->use_gamma_atoms == NO_GAMMA) {
		fprintf(outfile, "vdW cutoff matrices are not used (no gamma atoms in the model).\n");
		return;
	}

	if (mod_params->vdw_gamma_gamma_cutoff == NULL) {
		fprintf(outfile, "vdW gamma - gamma cutoff was not allocated.\n");
		return;
	}
	if (mod_params->vdw_gamma_nongamma_cutoff == NULL) {
		fprintf(outfile, "vdW gamma - gamma cutoff was not allocated.\n");
		return;
	}

	/* Print the cutoff matrices */
	/* The 26x26 array of gamma - gamma contact cutoffs */
	fprintf(outfile, "const double maxvdw_gamma_gamma[702] ={ ");
	for (l = 0; l < 27; l++) {
		for (m = 0; m < 26; m++) {
			fprintf(outfile, "%f, ", mod_params->vdw_gamma_gamma_cutoff[l * 26 + m]);
		}
		fprintf(outfile, "\n");
	}
	fprintf(outfile, " };\n");

	/* The 26x26 array of gamma - nongamma contact cutoffs */
	fprintf(outfile, "const double maxvdw_gamma_nongamma[702] ={ ");
	for (l = 0; l < 27; l++) {
		for (m = 0; m < 26; m++) {
			fprintf(outfile, "%f, ", mod_params->vdw_gamma_nongamma_cutoff[l * 26 + m]);
		}
		fprintf(outfile, "\n");
	}
	fprintf(outfile, " };\n");
}

/* print model parameters */
void model_param_print(model_params obj, FILE *outfile)
{
	fprintf(outfile, "================MODEL=PARAMETERS===================\n");
	/* gamma atoms */
	fprintf(outfile, "use gamma atoms?(no:%d,LINUS:%d,correct:%d,LINUS+correct_KMQR:%d) %d\n", NO_GAMMA, LINUS_GAMMA, CORRECT_GAMMA, CORRECT_KMQR_GAMMA, obj.use_gamma_atoms);
	fprintf(outfile, "use original sidechain dihedrals when reading (1), or pick a random one(0)? %d\n", obj.use_original_gamma_atoms);
	fprintf(outfile, "adjust to 3 states when reading in? %d\n", obj.use_3_states);
	fprintf(outfile, "fix the side chain dihedral angles in the mc? %d\n", obj.fix_chi_angles);
	fprintf(outfile, "fix CA atoms in the mc (only pivot peptide bonds)? %d\n", obj.fix_CA_atoms);
	/* atomic radii */
	fprintf(outfile, "VDW RADII\n");
	fprintf(outfile, "r(CA_) %g\n", obj.rca);
	fprintf(outfile, "r(CB_) %g\n", obj.rcb);
	fprintf(outfile, "r(C__) %g\n", obj.rc);
	fprintf(outfile, "r(O__) %g\n", obj.ro);
	fprintf(outfile, "r(N__) %g\n", obj.rn);
	fprintf(outfile, "r(S__) %g\n", obj.rs);
	fprintf(outfile, "rel. cutoff %g\n", obj.rel_vdw_cutoff);
	fprintf(outfile, "uniform depth? %d\n", obj.vdw_uniform_depth);
	fprintf(outfile, "eps(CA_) %g\n", obj.vdw_depth_ca);
	fprintf(outfile, "eps(CB_) %g\n", obj.vdw_depth_cb);
	fprintf(outfile, "eps(C__) %g\n", obj.vdw_depth_c);
	fprintf(outfile, "eps(N__) %g\n", obj.vdw_depth_n);
	fprintf(outfile, "eps(O__) %g\n", obj.vdw_depth_o);
	fprintf(outfile, "eps(S__) %g\n", obj.vdw_depth_s);
	fprintf(outfile, "vdW potential model (%d: hard cutoff, %d: LJ) %d\n", HARD_CUTOFF_VDW_POTENTIAL, LJ_VDW_POTENTIAL, obj.vdw_potential);
	fprintf(outfile, "Use hard cutoff part of LJ for neighbouring amino acid pairs? (0:no, 1:yes) %d\n", obj.vdw_lj_neighbour_hard);
	fprintf(outfile, "Use hard cutoff part of LJ for H-bonded amino acid pairs (and their neighbours)? (0:no, 1:yes) %d\n", obj.vdw_lj_hbonded_hard);
	fprintf(outfile, "Use and extended vdW cutoff? (0:no,1:yes): %d\n", obj.vdw_use_extended_cutoff);
	fprintf(outfile, "vdW function pointer allocated? (0:no,1:yes) %d", (obj.vdw_function != NULL));
	fprintf(outfile, "vdW clash energy at hard cutoff %g", obj.vdw_clash_energy_at_hard_cutoff);
	fprintf(outfile, "extended vdW cutoff value %g\n", obj.vdw_extended_cutoff);
	print_vdw_cutoff_distances(&obj, outfile);
	/* stress */
	fprintf(outfile, "STRESS\n");
	fprintf(outfile, "stress_k %g\n", obj.stress_k);
	fprintf(outfile, "stress_angle %g\n", obj.stress_angle);

	/* hydrogen bond */
	fprintf(outfile, "H-BOND\n");
	fprintf(outfile, "OH cutoff square %g\n", obj.hboh2);
	fprintf(outfile, "OHN angle cutoff %g\n", obj.hbohn);
	fprintf(outfile, "COH angle cutoff %g\n", obj.hbcoh);
	//fprintf(outfile,"OH cutoff decay width %g\n",this.hboh_decay_width);
	//fprintf(outfile,"OHN angle decay width %g\n",this.hbohn_decay_width);
	//fprintf(outfile,"COH angle decay width %g\n",this.hbcoh_decay_width);
	fprintf(outfile, "strength %g\n", obj.hbs);
	/* contact parameters */
	fprintf(outfile, "CONTACT\n");
	fprintf(outfile, "cutoff square %g\n", obj.touch2);
	fprintf(outfile, "part %g\n", obj.part);
	fprintf(outfile, "split %g\n", obj.split);
	fprintf(outfile, "sts %g\n", obj.sts);
	/* biasing force constants */
	fprintf(outfile, "BIAS\n");
	fprintf(outfile, "contact map file %s\n", obj.contact_map_file);
	fprintf(outfile, "eta_beta %g\n", obj.bias_eta_beta);
	fprintf(outfile, "eta_alpha %g\n", obj.bias_eta_alpha);
	fprintf(outfile, "kappa_alpha_3 %g\n", obj.bias_kappa_alpha_3);
	fprintf(outfile, "kappa_alpha_4 %g\n", obj.bias_kappa_alpha_4);
	fprintf(outfile, "kappa_beta %g\n", obj.bias_kappa_beta);
	fprintf(outfile, "CA(0) or CB(1) %g\n", obj.prt);
	fprintf(outfile, "r0_a %g\n", obj.bias_r_alpha);
	fprintf(outfile, "r0_b %g\n", obj.bias_r_beta);
	/* hydrophobicity */
	fprintf(outfile, "HYDROPHOBICITY\n");
	fprintf(outfile, "k_h %g\n", obj.kauzmann_param);
	fprintf(outfile, "delta_decay %g\n", obj.hydrophobic_cutoff_range);
	fprintf(outfile, "from i,i+%d\n", obj.hydrophobic_min_separation);
	//fprintf(outfile,"hydrophobic_min_cutoff (if 1/dist) %g\n",this.hydrophobic_min_cutoff);
	//fprintf(outfile,"hydrophobic_max_cutoff (if 1/dist) %g\n",this.hydrophobic_max_cutoff);
	//fprintf(outfile,"hydrophobic_max_Eshift (if 1/dist) %g\n",this.hydrophobic_max_Eshift);
	//fprintf(outfile,"hydrophobic_r (if spline) %g\n",this.hydrophobic_r);
	//fprintf(outfile,"hydrophobic_half_delta (if spline) %g\n",this.hydrophobic_half_delta);
	/* electrostatics */
	fprintf(outfile, "ELECTROSTATICS\n");
	fprintf(outfile, "permittivity %g\n", obj.recip_dielectric_param);
	fprintf(outfile, "Debye length %g\n", obj.debye_length_param);
	fprintf(outfile, "from i,i+%d\n", obj.electrostatic_min_separation);
	/* side chain hydrogen bond parameters */
	fprintf(outfile, "SIDE CHAIN H-BOND\n");
	fprintf(outfile, "H_s2b %g\n", obj.sidechain_hbond_strength_s2b);
	fprintf(outfile, "H_b2s %g\n", obj.sidechain_hbond_strength_b2s);
	fprintf(outfile, "H_s2s %g\n", obj.sidechain_hbond_strength_s2s);
	fprintf(outfile, "cutoff %g\n", obj.sidechain_hbond_cutoff);
	fprintf(outfile, "cos(angle cutoff) %g\n", obj.sidechain_hbond_angle_cutoff);
	fprintf(outfile, "delta_decay %g\n", obj.sidechain_hbond_decay_width);
	fprintf(outfile, "from i,i+%d\n", obj.sidechain_hbond_min_separation);
	/* secondary radius of gyration */
	fprintf(outfile, "srgy_param %g\n", obj.srgy_param);
	fprintf(outfile, "srgy_offset %g\n", obj.srgy_offset);
	fprintf(outfile, "hphobic_srgy_param %g\n", obj.hphobic_srgy_param);
	fprintf(outfile, "hphobic_srgy_offset %g\n", obj.hphobic_srgy_offset);
	/* SS bond */
	fprintf(outfile, "S-bond strength %g\n", obj.Sbond_strength);
	fprintf(outfile, "S-bond distance %g\n", obj.Sbond_distance);
	fprintf(outfile, "S-bond cutoff %g\n", obj.Sbond_cutoff);
	fprintf(outfile, "S-bond dihedral cutoff %g\n", obj.Sbond_dihedral_cutoff);
	fprintf(outfile, "C-S-S angle hard coded\n");
	fprintf(outfile, "FIXED AMINO ACIDS\n");
	fprintf(outfile, "fixed amino acid list file: %s\n", obj.fixed_aalist_file);
	fprintf(outfile, "EXTERNAL CONSTRAINTS\n");
	fprintf(outfile, "constrained amino acid list file: %s\n", obj.external_constrained_aalist_file);
	fprintf(outfile, "external type: %d\n", obj.external_potential_type);
	fprintf(outfile, "external_k[0]: %g\n", obj.external_k[0]);
	fprintf(outfile, "external_r0[0]: %g\n", obj.external_r0[0]);
	if (obj.external_potential_type == 3)
		fprintf(outfile, "external_ztip: %g\n", obj.external_ztip);
	fprintf(outfile, "constrained amino acid list file(2): %s\n", obj.external_constrained_aalist_file2);
	fprintf(outfile, "external type(2): %d\n", obj.external_potential_type2);
	fprintf(outfile, "external_k[0](2): %g\n", obj.external_k2[0]);
	fprintf(outfile, "external_r0[0](2): %g\n", obj.external_r02[0]);
	if (obj.external_potential_type2 == 3)
		fprintf(outfile, "external_ztip(2): %g\n", obj.external_ztip2);
	fprintf(outfile, "============END=MODEL=PARAMETERS===================\n");
}

void flex_param_print(FLEX_params obj, FILE *outfile)
{
	fprintf(outfile, "================FLEX=PARAMETERS===================\n");
	fprintf(outfile, "Number of processors: %d\n", obj.number_of_processors);
	if (obj.number_of_processors == 0)
		return;
	fprintf(outfile, "Modes: %d to %d\n", obj.fromnode, obj.tonode);
	fprintf(outfile, "Hbond strength for FLEX: %lf\n", obj.hstrength_cutoff);
	if (obj.only_bias_hbonds == 1.0) {
		fprintf(outfile, "Using Only Bias H-bonds\n");
	} else {
		fprintf(outfile, "Using All H-bonds\n");
	}
	fprintf(outfile, "Max Totconf: %d Step: %lf\n", obj.totalconf, obj.step);
	fprintf(outfile, "Output path: %s FLEX dir: %s\n", obj.output_path, obj.flex_dir);
	fprintf(outfile, "Acceptance Rate Aim %lf\n", obj.acceptance_rate_aim);
	fprintf(outfile, "FLEX command: %s\n", obj.flex_cmd);
	fprintf(outfile, "============END=FLEX=PARAMETERS===================\n");
}

/* print simulation parameters (including model_parameters) */
void param_print(simulation_params obj, FILE *outfile)
{
	fprintf(outfile, "==============SIMULATION=PARAMETERS================\n");
	/* general simulation */
	fprintf(outfile, "--GENERAL--\n");
	fprintf(outfile, "infile_name %s\n", obj.infile_name);
	fprintf(outfile, "outfile_name %s\n", obj.outfile_name);
	fprintf(outfile, "pace %d\n", obj.pace);
	fprintf(outfile, "stretch %d\n", obj.stretch);
	fprintf(outfile, "test mask %x\n", obj.tmask);
	fprintf(outfile, "random seed %d\n", obj.seed);
	fprintf(outfile, "parameters %s\n", obj.prm);
	fprintf(outfile, "acceptance ratio %g\n", obj.acceptance_rate);
	fprintf(outfile, "amplitude %g\n", obj.amplitude);
	fprintf(outfile, "keep_amplitude_fixed %d\n", obj.keep_amplitude_fixed);
	fprintf(outfile, "acceptance %g\n", obj.acceptance);
	fprintf(outfile, "accept_counter %d\n", obj.accept_counter);
	fprintf(outfile, "reject_counter %d\n", obj.reject_counter);
	fprintf(outfile, "acceptance_rate_tolerance %g\n", obj.acceptance_rate_tolerance);
	fprintf(outfile, "amplitude_changing_factor %g\n", obj.amplitude_changing_factor);
	if (obj.MC_lookup_table != NULL && obj.MC_lookup_table_n != NULL && obj.Nchains > 0) {
		for (int i = 0; i < 4; i++) {
			for (int j = 0; j < (obj.NAA - 1 + obj.Nchains); j++) {
				fprintf(outfile, "%d ", obj.MC_lookup_table[i * (obj.NAA + obj.Nchains) + j]);
			}
			fprintf(outfile, " (%d valid elements)\n", obj.MC_lookup_table_n[i]);
		}
	}
	/* peptide or multi-chain protein */
	fprintf(outfile, "--PEPTIDE--\n");
	fprintf(outfile, "number of chains: %d\n", obj.Nchains);
	if (obj.seq == NULL || obj.sequence == NULL) {
		fprintf(outfile, "amino acid sequence %s\n", obj.seq);
		fprintf(outfile, "amino acid sequence %s\n", obj.sequence);
	} else {
		if (strlen(obj.seq) == strlen(obj.sequence)) { // 1 chain
			fprintf(outfile, "amino acid sequence %s\n", obj.seq);
		} else {
			fprintf(outfile, "amino acid sequence %s\n", obj.sequence);
			fprintf(outfile, "number of chains: %d\n", (int)strlen(obj.sequence) - (int)strlen(obj.seq));
		}
	}
	fprintf(outfile, "number of amino acids %d\n", obj.NAA);
	/* thermodynamic beta */
	fprintf(outfile, "--TEMPERATURE--\n");
	fprintf(outfile, "thermobeta %g\n", obj.thermobeta);
	fprintf(outfile, "lowtemp %d\n", obj.lowtemp);
	fprintf(outfile, "beta1 %g\n", obj.beta1);
	fprintf(outfile, "beta2 %g\n", obj.beta2);
	fprintf(outfile, "bstp %g\n", obj.bstp);
	fprintf(outfile, "intrvl %d\n", obj.intrvl);
	fprintf(outfile, "nswap_per_try %d\n", obj.nswap_per_try);
	/* nested sampling */
	fprintf(outfile, "--NESTED SAMPLING--\n");
	fprintf(outfile, "do nested sampling? %d\n", obj.NS);
	fprintf(outfile, "NS iter %d\n", obj.iter);
	fprintf(outfile, "NS iter_start %d\n", obj.iter_start);
	fprintf(outfile, "NS iter_max %d\n", obj.iter_max);
	fprintf(outfile, "NS logLstar %g\n", obj.logLstar);
	fprintf(outfile, "NS logZ %g\n", obj.logZ);
	fprintf(outfile, "NS logfactor %g\n", obj.logfactor);
	fprintf(outfile, "NS alpha %g\n", obj.alpha);
	fprintf(outfile, "NS logX %g\n", obj.logX);
	fprintf(outfile, "NS logX_start %g\n", obj.logX_start);
	fprintf(outfile, "NS Delta_logX %g\n", obj.Delta_logX);
	fprintf(outfile, "NS log_DeltaX %g\n", obj.log_DeltaX);
	fprintf(outfile, "NS H %g\n", obj.H);
	fprintf(outfile, "NS N %d\n", obj.N);
	/* checkpointing */
	fprintf(outfile, "--CHECKPOINTING--\n");
	fprintf(outfile, "num_NS_per_checkpoint %d\n", obj.num_NS_per_checkpoint);
	fprintf(outfile, "checkpoint filename %s\n", obj.checkpoint_filename);
	fprintf(outfile, "checkpoint_counter %d\n", obj.checkpoint_counter);
	fprintf(outfile, "restart_from_checkpoint %d\n", obj.restart_from_checkpoint);
	fprintf(outfile, "checkpoint %d\n", obj.checkpoint);

	model_param_print(obj.protein_model, outfile);
	flex_param_print(obj.flex_params, outfile);
	fprintf(outfile, "==========END=SIMULATION=PARAMETERS================\n");
}
