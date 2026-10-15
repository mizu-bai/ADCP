/*
** This is a collection of procedures to determine vec3 sums and products,
** as well as common angles between vectors and their trigonometric functions.
**
** Copyright (c) 2003-2010 Alexei Podtelezhnikov
*/

#ifndef M_PI
#define M_PI 3.14159265358979323846 /* pi */
#endif

#ifndef M_1_PI
#define M_1_PI 0.31830988618379067154 /* 1/pi */
#endif

#ifndef M_180_PI
#define M_180_PI 57.2957795130823208768 /* 180/pi */
#endif

#ifndef M_PI_180
#define M_PI_180 .0174532925199432957692 /* pi/180 */
#endif

#ifndef M_PI_3
#define M_PI_3 1.04719755119659774615 /* pi/3 */
#endif

#ifndef M_PI_6
#define M_PI_6 0.523598775598298873075 /* pi/3 */
#endif

#ifndef M_SQRT2
#define M_SQRT2 1.41421356237309504880 /* sqrt(2) */
#endif

#ifndef M_SQRT3
#define M_SQRT3 1.73205080756887729353 /* sqrt(3) */
#endif

/*
********** Data types
*/

typedef double scalar;
typedef double vec3[3];
typedef struct {
	double x, y;
} Comp;

/*
********** Trivial vec3 functions
*/

#ifndef ADCP_DEVICE
double *castvec(vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double *add(vec3, vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double *subtract(vec3, vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double *scale(vec3, scalar, vec3);
#endif
#ifndef ADCP_DEVICE
double *fling(vec3, vec3, scalar, vec3);
#endif
#ifndef ADCP_DEVICE
double *lincomb(vec3, scalar, vec3, scalar, vec3);
#endif
#ifndef ADCP_DEVICE
double dotprod(vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double square(vec3);
#endif
double invsquare(vec3);
#ifndef ADCP_DEVICE
double *crossprod(vec3, vec3, vec3);
#endif
double *schurprod(vec3, vec3, vec3);
double triprod(vec3, vec3, vec3);
double *triarea(vec3, vec3, vec3, vec3);
/* distance()'s body is in energy_device.h, where it is `static inline` under
   ADCP_DEVICE.  A static definition after a non-static declaration is
   ill-formed, so the device translation unit does not get the declaration: it
   gets the definition, and calls it from the same unit (energy.h guards its
   own device-shared prototypes the same way). */
#ifndef ADCP_DEVICE
double distance(vec3, vec3);
#endif
double pointline(vec3, vec3, vec3);
double lineline(vec3, vec3, vec3, vec3);
double *triprjct(vec3, vec3, vec3, vec3, vec3);
double *twocomps(vec3, vec3, vec3, vec3);
double *tricomps(vec3, vec3, vec3, vec3, vec3);
#ifndef ADCP_DEVICE
double normalize(vec3);
#endif
double normalize_1(vec3);

/*
********** Angles between vectors (Arcfunctions)
*/

Comp xy_add(Comp, Comp);
Comp xy_angle(vec3, vec3);
Comp xy_dihedral(vec3, vec3, vec3);

#ifndef ADCP_DEVICE
double angle(vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double dihedral(vec3, vec3, vec3);
#endif
double dihedral_1(vec3, vec3, vec3);
#ifndef ADCP_DEVICE
double dihedral_4(vec3, vec3, vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double dihedral_rama(vec3, vec3, vec3, vec3, double);
#endif
double excess(vec3, vec3, vec3);

/*
********** Trigonometric functions directly from vectors
*/

double sqcosine(vec3, vec3);
#ifndef ADCP_DEVICE
double cosine(vec3, vec3);
#endif
#ifndef ADCP_DEVICE
double cosangle(vec3 a, vec3 b, vec3 c);
#endif
double sine(vec3, vec3);
double phasine(vec3, vec3, double, double);
double tangent(vec3, vec3);
double costri(vec3, vec3);

double sqcosdihedral(vec3, vec3, vec3);
#ifndef ADCP_DEVICE
double cosdihedral(vec3, vec3, vec3);
#endif
double sindihedral(vec3, vec3, vec3);
#ifndef ADCP_DEVICE
double phasindihedral(vec3, vec3, vec3, double, double);
#endif
double tandihedral(vec3, vec3, vec3);
double costridihedral(vec3, vec3, vec3);

/* Phase A1's RNG for the graph and machinery code that draws numbers.  The host
   definition is rand(), identical to what it replaces; the device one reads the
   buffer the host fills (docs/device-resident-loop.md).  It lives here because
   rotation.c and aadict.c need it and this is the header they all include. */
#ifdef ADCP_DEVICE
extern unsigned *g_randbuf;
/* A pointer to the cursor rather than the cursor itself: it has to live in
   shared memory, so that the kernel advances it and the host can read back how
   many draws were taken.  A plain global would be a device global (the way
   g_map_dev is), invisible to the host -- and the launcher needs the count to
   put the host rand() stream back exactly where the loop left it. */
extern unsigned *g_randidx;
#define ADCP_RAND()	   ((int)(g_randbuf[(*g_randidx)++]))
#else
#define ADCP_RAND()	   rand()
#endif
