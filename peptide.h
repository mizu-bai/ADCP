/*
** This contains the description of polypeptide structure
** and IO routines.
**
** Copyright (c) 2004 - 2010 Alexei Podtelezhnikov
** Copyright (c) 2007 - 2013 Nikolas Burkoff, Csilla Varnai and David Wild
*/

/* constants to store properties of the amino acid */
#define COD 0x1F /* amino acid code */
#define PSI 0x20 /* if the amino acid is in not helix conformation (psi dihedral angle is not in [-120deg,60deg]) */
#define LEV 0x40 /* L amino acid */
#define CIS 0x80 /* cis peptide bond */

#define HYDROPHOBIC   0x10000  /* hydrophobic side chain */
#define AMPHIPATHIC   0x20000  /* amphipathic side chain */
#define ELECTROSTATIC 0x40000  /* charged side chain     */
#define CONSTRAINED   0x80000  /* constrained amino acid (see external potential)   */
#define CONSTRAINED2  0x100000 /* constrained amino acid (see external potential)   */
#define FIXED	      0x200000 /* fixed amino acid */

/* fixed Ca-Cb bond length and Ca-Ca distance */
/* A1: no longer const -- the device translation unit must be able to write
   the kernel-uploaded values into these (a const global lands in read-only
   device storage and the write faults the kernel).  The engine never assigns
   them, so host numerics are unchanged. */
extern double cacb, caca, caca_;
/* fixed trans peptide bond atom coordinates in local frames */
extern vec3 ca, h, n, c, o;
/* fixed cis (proline) peptide bond atom coordinates */
extern vec3 ca_, h_, n_;
/* normalized bond vectors */
extern vec3 n1, c1, n1_, cn1, cn1_;
/* approximate reciprocal Ca-N and Ca-C bond lengths and skew between them */
extern double ican, icac, ican_, skew, skew_;

/* amino acid type */
typedef struct _AA {
	vec3 h;    /* hydrogen */
	vec3 n;    /* nitrogen */
	vec3 ca;   /* alpha carbon */
	vec3 c;    /* carbonyl carbon */
	vec3 o;    /* carbonyl oxygen */
	vec3 cb;   /* beta carbon */
	vec3 g;    /* gamma carbon, oxygen, or sulfur */
	vec3 g2;   /* second gamma atom
				   In case there are 2 (for ILE, THR and VAL)
				   ILE: g: ethyl group (CG1), g2: methyl group (CG2)
				   THR: g: oxygen (OG1), g2: carbon (CG2)
				   VAL: symmetric (CG1 and CG2) */
	double chi1; /* n-ca-cb-g side chain dihedral angle */
	double chi2; /* n-ca-cb-g2 side chain dihedral angle */
	int etc;     /* cis-trans, levo-dextro, etc flags */
	int num;     /* sequence position */
	char id;     /* 1-letter type abbreviation */
	int chainid; /* chain id (1, 2, ...) */
	int SCRot;   /*best scoring side chain coords*/
		     //vec3 *SCAtoms;
} AA;

typedef struct _FLEX_data {
	int *oxy_index;
	int *Hbond_aaH, *Hbond_aaO;
	int number_hbond;
	int total_flex;
	int accepted_flex;
	int read_in_flex;
} FLEX_data;

/* amino acid chain type */
typedef struct _Chain {
	AA *aa;
	triplet *xaa;
	triplet *xaa_prev; //previous xaa for chain start only
	double *erg;
	double ll; /*logL only used for Nested sampling */
	int NAA;
	int Nchains;
	FLEX_data *flex_data; //only used in nma.c otherwise ignored
	unsigned rng;	/* device RNG stream; unused on the host */
	void *adcp_env;	/* A2-M1: per-replica scratch+RNG env (struct adcp_rep_env
			   in vec3.h).  NULL everywhere except the A2 kernel, where
			   each work-item points it at its own slice.  NULL means the
			   classic launch-wide globals -- bit-identical behaviour. */

} Chain;

/* --- per-chain randomness --------------------------------------------------
 *
 * rand() is process-global, which is fine on the host and useless on a device:
 * every work group would draw the same sequence.  Each chain carries its own
 * state instead.  The host deliberately still calls rand() so that this change
 * cannot move the golden hash -- that is the test.
 *
 * Phase A1 reads a host-filled buffer instead of the per-chain xorshift.  On
 * the host adcp_rand() *is* rand(), the same stream ADCP_RAND() (vec3.h) draws
 * from, so a device that used xorshift for this macro and the buffer for that
 * one would diverge at the first draw -- while every gate stayed green, because
 * each macro is right in isolation.  A1's contract is one ordered stream, so
 * both macros read it; the xorshift stays below for phase B, which needs the
 * 30-pool licence in docs/precision-protocol.md.
 */
#ifdef ADCP_DEVICE

/* The draw itself is adcp_rand_draw() in vec3.h -- one cursor, one exhaustion
   rule, so this macro and ADCP_RAND() cannot drift apart again.  That header
   has to come first in a device translation unit; the guard makes the ordering
   a compile error rather than a link error about a missing symbol. */
#ifndef ADCP_DEVICE_RAND_READY
#error "device translation units must include vec3.h before peptide.h"
#endif
struct adcp_rep_env;
/* A2-M1: every caller passes a Chain* (audited: 46x chain, 7x chain_rng), so
   the draw resolves its per-replica env from the chain.  env==NULL degenerates
   to adcp_rand_draw() -- the A1 behaviour, bit for bit. */
#define ADCP_ENV_OF(c)  ((const struct adcp_rep_env *)((const Chain *)(c))->adcp_env)
#define adcp_rand(c)	   adcp_rand_draw_env(ADCP_ENV_OF(c))
#define ADCP_RAND_MAX	   ((double)(RAND_MAX))

static inline unsigned adcp_rng_next(unsigned *s)
{
	unsigned x = *s;
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	return (*s = x);
}


#else

#define adcp_rand(c)	   rand()
#define ADCP_RAND_MAX	   ((double)(RAND_MAX))

#endif


/* temporary amino acid chain type */
typedef struct _Chaint {
	triplet *xaat;
	triplet *xaat_prev; //previous xaa for chain start only
	AA *aat;
	double *ergt;
} Chaint;

/* bias map type */
typedef struct _Biasmap {
	double *distb;
	int NAA;
} Biasmap;

/* initialisation of constants */
void peptide_init();

/* geometry tests */
void chkssbond(AA *a, int count);
void chkpeptide(AA *, int, model_params *mod_params);

/* amino acid and peptide building and modification */
#ifndef ADCP_DEVICE
void carbonate_f(AA *, AA *, triplet);
#endif
#ifndef ADCP_DEVICE
void carbonate_b(AA *, AA *, triplet);
#endif
#ifndef ADCP_DEVICE
void acidate(AA *, triplet, triplet, simulation_params *sim_params);
#endif

#ifndef ADCP_DEVICE
void gammalate(AA *a, double chi, int which_gamma, model_params *mod_params);
#endif

void fixpeptide(AA *, int, model_params *mod_params);
void adjust_to_closest_state(double *chi, char aa_type);
void initialise_sidechain_dihedral_angles(AA *a, model_params *mod_params);
void ramaset(triplet, double, double, double, int);
void omegaset(triplet, double, int);
void amidorient(triplet, AA *, AA *);
void aat_init(Chain *chain, Chaint *chaint);
void fulfill(Chain *chain, Chaint *chaint, simulation_params *sim_params);
void build_peptide_from_sequence(Chain *chain, Chaint *chaint, char *str, simulation_params *sim_params);

/* setup and i/o */
void initialize(Chain *chain, Chaint *chaint, simulation_params *sim_params);
int pdbin(Chain *chain, simulation_params *sim_params, FILE *infile);
void allocmem_chain(Chain *chain, int NAA, int Nchains);
void freemem_chain(Chain *chain);
void freemem_chaint(Chaint *chaint);
void mark_fixed_aa_from_file(Chain *chain, simulation_params *sim_params);
void mark_constrained_aa_from_file(Chain *chain, simulation_params *sim_params);
/* shared with the device; its diagnostics compile out there */
static inline void copybetween(Chain *to, Chain *from)
{
	int i, j;
	if (to->NAA != from->NAA) {
		#ifndef ADCP_DEVICE
		fprintf(stderr, "to->NAA=%d, from->NAA=%d\n", to->NAA, from->NAA);
		#endif
		#ifndef ADCP_DEVICE
		stop("Error in copybetween in metropolis.c\n");
		#endif
	}
	if (to->Nchains != from->Nchains) {
		#ifndef ADCP_DEVICE
		fprintf(stderr, "to->Nchains=%d, from->Nchains=%d\n", to->NAA, from->NAA);
		#endif
		#ifndef ADCP_DEVICE
		stop("Error in copybetween in metropolis.c\n");
		#endif
	}
	for (j = 0; j < to->NAA; j++) {
		to->aa[j].id	  = from->aa[j].id;
		to->aa[j].num	  = from->aa[j].num;
		to->aa[j].chainid = from->aa[j].chainid;
		to->aa[j].etc	  = from->aa[j].etc;
		to->aa[j].chi1	  = from->aa[j].chi1;
		to->aa[j].chi2	  = from->aa[j].chi2;
		to->aa[j].SCRot	  = from->aa[j].SCRot;
		for (i = 0; i < 3; i++) {
			to->aa[j].h[i]	 = from->aa[j].h[i];
			to->aa[j].n[i]	 = from->aa[j].n[i];
			to->aa[j].ca[i]	 = from->aa[j].ca[i];
			to->aa[j].c[i]	 = from->aa[j].c[i];
			to->aa[j].o[i]	 = from->aa[j].o[i];
			to->aa[j].cb[i]	 = from->aa[j].cb[i];
			to->aa[j].g[i]	 = from->aa[j].g[i];
			to->aa[j].g2[i]	 = from->aa[j].g2[i];
			to->xaa[j][i][0] = from->xaa[j][i][0];
			to->xaa[j][i][1] = from->xaa[j][i][1];
			to->xaa[j][i][2] = from->xaa[j][i][2];
		}
	}
	for (j = 0; j <= to->Nchains; j++) {
		for (i = 0; i < 3; i++) {
			to->xaa_prev[j][i][0] = from->xaa_prev[j][i][0];
			to->xaa_prev[j][i][1] = from->xaa_prev[j][i][1];
			to->xaa_prev[j][i][2] = from->xaa_prev[j][i][2];
		}
	}
	for (i = 0; i < to->NAA * to->NAA; i++) {
		to->erg[i] = from->erg[i];
	}
	to->ll = from->ll;
}

/* more geometry tests */
#ifndef ADCP_DEVICE
int hdonor(AA *, AA *, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
double hstrength(vec3, vec3, vec3, vec3, model_params *mod_params);
#endif
#ifndef ADCP_DEVICE
int contact(AA *, AA *, model_params *mod_params);
/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double calculateRMSD(Chain *chain, Chain *chain2);
#endif

/* Device-shared: its body is in energy_device.h, where it is static inline
   under ADCP_DEVICE, so that unit must not see the declaration. */
#ifndef ADCP_DEVICE
double *branch(vec3 zz, vec3 can, vec3 cac, int levo);
#endif

#endif
int aligned(AA *, AA *);

/* peptide chain i/o */
int pdbrecord(AA *, int, model_params *mod_params, FILE *outfile);
void pdbprint(AA *, int, model_params *mod_params, FILE *outfile, double *totenergy);
int getaa(AA *, FILE *infile);
int getpdb(AA **, int *NAA, int *Nchains, FILE *infile);
