/* Device-shareable core of the grid energy.
 *
 * These are the functions energy.c uses.  They live here so that the host build
 * and a SYCL kernel include one definition rather than keeping two copies in
 * step by hand -- the transcription in sycl_score.cpp had already drifted from
 * the original once.  Include after energy.h: they read gmp->
 *
 * Define ADCP_DEVICE to compile out the diagnostics, which a device call
 * cannot service (`stop()` becomes a return of the same value).  The control
 * flow around them is unchanged.
 */
#ifndef ADCP_ENERGY_DEVICE_H
#define ADCP_ENERGY_DEVICE_H

/* self-contained: map_state comes from energy.h */
#include "energy.h"


#ifdef ADCP_DEVICE
#define ADCP_DEV_INLINE static inline
#else
#define ADCP_DEV_INLINE
#endif

#ifndef CLASH_R2
#define CLASH_R2 4.84
#endif

/* --- clash test ------------------------------------------------------------
 *
 * Two shapes, both needed.  The host builds an SoA copy of setCoords once per
 * scoring call and scans it branchlessly, which the compiler vectorises to
 * AVX2; the device reads setCoords where it lies, interleaved, and cannot
 * afford the transpose for twenty-odd atoms.  Both are defined here so there is
 * one copy of each -- they drifted apart once already, when the host scan
 * gained vectorisation and the device copy kept an early return.
 */
struct clash_state {
	const double *sx;
	const double *sy;
	const double *sz;
	int n4;		/* padded to a multiple of four for the vector loop */
	int valid;
};

/* SoA, branchless.  Caller guarantees cs->valid. */
ADCP_DEV_INLINE int clash_query(const struct clash_state *cs,
				double x, double y, double z)
{
	int i, hit = 0;

	for (i = 0; i < cs->n4; i++) {
		double dx = x - cs->sx[i];
		double dy = y - cs->sy[i];
		double dz = z - cs->sz[i];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}

/* Interleaved setCoords, branchless, no transpose needed. */
ADCP_DEV_INLINE int clash_scan(double x, double y, double z,
			       const double *setCoords, int ind)
{
	int i, hit = 0;

	for (i = 0; i < ind; i += 3) {
		double dx = x - setCoords[i];
		double dy = y - setCoords[i + 1];
		double dz = z - setCoords[i + 2];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}


ADCP_DEV_INLINE int getindex_core(const struct map_state *gmp, int x, int y, int z)
{
	return (z * gmp->NX * gmp->NY + y * gmp->NX + x);
}

ADCP_DEV_INLINE double gridenergy_core(const struct map_state *gmp,
				      double X, double Y, double Z, int i, double charge)
{
	//fprintf(stderr, "X %g Y %g Z %g charge \n", X, Y, Z, i);
	double erg = 0.0;

	double exactGridX  = (X - gmp->centerX) / gmp->spacing + gmp->gridHalfX;
	double exactGridY  = (Y - gmp->centerY) / gmp->spacing + gmp->gridHalfY;
	double exactGridZ  = (Z - gmp->centerZ) / gmp->spacing + gmp->gridHalfZ;
	double perAtomtype = 0.0, deSolv = 0.0, eStatic = 0.0;
	//fprintf(stderr, "type %i charge %g \n", i, charge);
	double *mapvalue = gmp->gridmapvalues[i];
	;
	double *emapvalue = gmp->gridmapvalues[7];
	double *dmapvalue = gmp->gridmapvalues[8];
	//fprintf(stderr, "type %i charge %g \n", i, charge);
	/* elements are 0:C, 1:N, 2:O, 3:H, 4:S, 5:CA, 6:NA ,7:elec 8:desolv      */

	double abscharge = (charge >= 0. ? charge : -charge);
	//charge = 0.;
	int lowGridX		= (int)exactGridX,
	    lowGridY		= (int)exactGridY,
	    lowGridZ		= (int)exactGridZ;
	double highFracX	= exactGridX - lowGridX,
	       highFracY	= exactGridY - lowGridY,
	       highFracZ	= exactGridZ - lowGridZ;
	double lowFracX		= 1. - highFracX,
	       lowFracY		= 1. - highFracY,
	       lowFracZ		= 1. - highFracZ;
	double lowLowLowFrac	= lowFracX * lowFracY * lowFracZ,
	       lowLowHighFrac	= lowFracX * lowFracY * highFracZ,
	       lowHighLowFrac	= lowFracX * highFracY * lowFracZ,
	       lowHighHighFrac	= lowFracX * highFracY * highFracZ,
	       highLowLowFrac	= highFracX * lowFracY * lowFracZ,
	       highLowHighFrac	= highFracX * lowFracY * highFracZ,
	       highHighLowFrac	= highFracX * highFracY * lowFracZ,
	       highHighHighFrac = highFracX * highFracY * highFracZ;

	int lowLowLowIndex = getindex_core(gmp, exactGridX, exactGridY, exactGridZ);
	if (lowLowLowIndex < 0 || lowLowLowIndex > gmp->gridTotal)
		return 0;
	int lowLowHighIndex   = lowLowLowIndex + gmp->planeXY,
	    lowHighLowIndex   = lowLowLowIndex + gmp->NX,
	    lowHighHighIndex  = lowLowHighIndex + gmp->NX,
	    highLowLowIndex   = lowLowLowIndex + 1,
	    highLowHighIndex  = lowLowHighIndex + 1,
	    highHighLowIndex  = lowHighLowIndex + 1,
	    highHighHighIndex = lowHighHighIndex + 1;

	int outofBox	   = 0;
	double outofBoxPen = 0.0;
	if (exactGridX < 0 || exactGridX > gmp->gridMaxX) {
		outofBoxPen = ((exactGridX - gmp->NX / 2) * (exactGridX - gmp->NX / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "xX %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridY < 0 || exactGridY > gmp->gridMaxY) {
		outofBoxPen = ((exactGridY - gmp->NY / 2) * (exactGridY - gmp->NY / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g yY %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridZ < 0 || exactGridZ > gmp->gridMaxZ) {
		outofBoxPen = ((exactGridZ - gmp->NZ / 2) * (exactGridZ - gmp->NZ / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g zZ %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	//if (outofBox)
	//fprintf(stderr, "X %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
	if (!outofBox) {
		perAtomtype = lowLowLowFrac * mapvalue[lowLowLowIndex] +
			      lowLowHighFrac * mapvalue[lowLowHighIndex] +
			      lowHighLowFrac * mapvalue[lowHighLowIndex] +
			      lowHighHighFrac * mapvalue[lowHighHighIndex] +
			      highLowLowFrac * mapvalue[highLowLowIndex] +
			      highLowHighFrac * mapvalue[highLowHighIndex] +
			      highHighLowFrac * mapvalue[highHighLowIndex] +
			      highHighHighFrac * mapvalue[highHighHighIndex];
		eStatic	    = charge * (lowLowLowFrac * emapvalue[lowLowLowIndex] +
					lowLowHighFrac * emapvalue[lowLowHighIndex] +
					lowHighLowFrac * emapvalue[lowHighLowIndex] +
					lowHighHighFrac * emapvalue[lowHighHighIndex] +
					highLowLowFrac * emapvalue[highLowLowIndex] +
					highLowHighFrac * emapvalue[highLowHighIndex] +
					highHighLowFrac * emapvalue[highHighLowIndex] +
					highHighHighFrac * emapvalue[highHighHighIndex]);
		deSolv	    = abscharge * (lowLowLowFrac * dmapvalue[lowLowLowIndex] +
					   lowLowHighFrac * dmapvalue[lowLowHighIndex] +
					   lowHighLowFrac * dmapvalue[lowHighLowIndex] +
					   lowHighHighFrac * dmapvalue[lowHighHighIndex] +
					   highLowLowFrac * dmapvalue[highLowLowIndex] +
					   highLowHighFrac * dmapvalue[highLowHighIndex] +
					   highHighLowFrac * dmapvalue[highHighLowIndex] +
					   highHighHighFrac * dmapvalue[highHighHighIndex]);

		erg = perAtomtype + deSolv + eStatic;
#ifdef SCORE_TERMS
		g_terms_pt += perAtomtype;
		g_terms_es += eStatic;
		g_terms_ds += deSolv;
#endif
	}

	//fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", highHighHighIndex, erg, perAtomtype, deSolv, eStatic);
	if (erg > 1000000 || erg < -1000000) {
		//0 / 0;
		#ifndef ADCP_DEVICE
fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", i, erg, perAtomtype, deSolv, eStatic);
#endif
		if (perAtomtype != 0) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "exenergy %g atom %g estatic %g des %g %g %g %g %g \n",
				mapvalue[lowLowLowIndex], mapvalue[lowLowHighIndex],
				mapvalue[lowHighLowIndex], mapvalue[lowHighHighIndex],
				mapvalue[highLowLowIndex], mapvalue[highLowHighIndex],
				mapvalue[highHighLowIndex], mapvalue[highHighHighIndex]);
#endif
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
#endif
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
#endif
#ifndef ADCP_DEVICE
			stop("baddd");
#else
			return erg;	/* a device call cannot abort */
#endif
		}

		#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
#endif
		#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
#endif
		//return erg;
		//0/0;
	}
	//fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", highHighHighIndex, erg, perAtomtype, deSolv, eStatic);
	return erg;
}

#endif /* ADCP_ENERGY_DEVICE_H */
