/* Device-shareable core of the grid energy.
 *
 * These are the functions energy.c uses.  They live here so that the host build
 * and a SYCL kernel include one definition rather than keeping two copies in
 * step by hand -- the transcription in sycl_score.cpp had already drifted from
 * the original once.  Include after energy.h: they read g_map.
 *
 * Define ADCP_DEVICE to compile out the diagnostics, which a device call
 * cannot service (`stop()` becomes a return of the same value).  The control
 * flow around them is unchanged.
 */
#ifndef ADCP_ENERGY_DEVICE_H
#define ADCP_ENERGY_DEVICE_H

#ifdef ADCP_DEVICE
#define ADCP_DEV_INLINE static inline
#else
#define ADCP_DEV_INLINE
#endif

ADCP_DEV_INLINE int getindex(int x, int y, int z)
{
	return (z * g_map.NX * g_map.NY + y * g_map.NX + x);
}

ADCP_DEV_INLINE double gridenergy(double X, double Y, double Z, int i, double charge)
{
	//fprintf(stderr, "X %g Y %g Z %g charge \n", X, Y, Z, i);
	double erg = 0.0;

	double exactGridX  = (X - g_map.centerX) / g_map.spacing + g_map.gridHalfX;
	double exactGridY  = (Y - g_map.centerY) / g_map.spacing + g_map.gridHalfY;
	double exactGridZ  = (Z - g_map.centerZ) / g_map.spacing + g_map.gridHalfZ;
	double perAtomtype = 0.0, deSolv = 0.0, eStatic = 0.0;
	//fprintf(stderr, "type %i charge %g \n", i, charge);
	double *mapvalue = g_map.gridmapvalues[i];
	;
	double *emapvalue = g_map.gridmapvalues[7];
	double *dmapvalue = g_map.gridmapvalues[8];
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

	int lowLowLowIndex = getindex(exactGridX, exactGridY, exactGridZ);
	if (lowLowLowIndex < 0 || lowLowLowIndex > g_map.gridTotal)
		return 0;
	int lowLowHighIndex   = lowLowLowIndex + g_map.planeXY,
	    lowHighLowIndex   = lowLowLowIndex + g_map.NX,
	    lowHighHighIndex  = lowLowHighIndex + g_map.NX,
	    highLowLowIndex   = lowLowLowIndex + 1,
	    highLowHighIndex  = lowLowHighIndex + 1,
	    highHighLowIndex  = lowHighLowIndex + 1,
	    highHighHighIndex = lowHighHighIndex + 1;

	int outofBox	   = 0;
	double outofBoxPen = 0.0;
	if (exactGridX < 0 || exactGridX > g_map.gridMaxX) {
		outofBoxPen = ((exactGridX - g_map.NX / 2) * (exactGridX - g_map.NX / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "xX %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridY < 0 || exactGridY > g_map.gridMaxY) {
		outofBoxPen = ((exactGridY - g_map.NY / 2) * (exactGridY - g_map.NY / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g yY %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridZ < 0 || exactGridZ > g_map.gridMaxZ) {
		outofBoxPen = ((exactGridZ - g_map.NZ / 2) * (exactGridZ - g_map.NZ / 2)) / 20.;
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
			return erg;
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
