/*
** This is a collection of functions to manipulate matrices and triplets,
** and to calculate rotation matrices and Euler angles.
**
** Copyright (c) 2004-2010 Alexei Podtelezhnikov
*/

/*
********** Data types
*/

typedef double matrix[3][3];
typedef vec3 triplet[3];

/*
** Triplet and matrix manipulations
*/

/* shared with the device: one definition, static inline */
static inline void casttriplet(triplet x, triplet x0)
{
	x[0][0] = x0[0][0];
	x[0][1] = x0[0][1];
	x[0][2] = x0[0][2];
	x[1][0] = x0[1][0];
	x[1][1] = x0[1][1];
	x[1][2] = x0[1][2];
	x[2][0] = x0[2][0];
	x[2][1] = x0[2][1];
	x[2][2] = x0[2][2];
}
void transset(matrix, triplet);
#ifndef ADCP_DEVICE
void matrixvector(vec3, matrix, vec3);
#endif

#ifndef ADCP_DEVICE
void vectortriplet(vec3, vec3, triplet);
#endif
#ifndef ADCP_DEVICE
void rotation(triplet, matrix, triplet);
#endif

void fixtriplet(triplet);
void printout(triplet);
#ifndef ADCP_DEVICE
void randvector(vec3, void *rng_owner);
#endif


/*
** Rotation matrix and Euler angles
*/

#ifndef ADCP_DEVICE
double *sphereframe(vec3, triplet, double, double, double);
#endif

#ifndef ADCP_DEVICE
void rotmatrix(matrix, vec3, double);
#endif

void eulerset(triplet, double, double, double);
double euler_bend(triplet, triplet);
double euler_twist(triplet, triplet);
double euler_alpha(triplet, triplet);
double euler_beta(triplet, triplet);
double euler_gamma(triplet, triplet);
void tripletcmp(double *, double *, triplet, triplet);

/*
** Complex number multiplication with phase accumulation (2D-rotation)
*/

struct phasor {
	double y, x;
	int k;
};

struct phasor phasiply(struct phasor, struct phasor);
int rephase(struct phasor *);
double phase(struct phasor);
