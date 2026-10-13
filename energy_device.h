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

/* --- small helpers, shared with the device ------------------------- */

ADCP_DEV_INLINE void vectorProduct(float *a, float *b, float *c)
{
	c[0] = a[1] * b[2] - a[2] * b[1];
	c[1] = a[2] * b[0] - a[0] * b[2];
	c[2] = a[0] * b[1] - a[1] * b[0];
}

ADCP_DEV_INLINE void normalizedVector(float *a, float *b, float *v)
{
	int i;
	float n;

	for (i = 0; i < 3; i++) {
		v[i] = b[i] - a[i];
	}
	n = 1. / sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	for (i = 0; i < 3; i++)
		v[i] = v[i] * n;
}

ADCP_DEV_INLINE double gridenergy_lower_bound(int atype, double charge)
{
	double ab = (charge >= 0. ? charge : -charge);
	double eterm = (charge >= 0. ? charge * g_map.mapMin[7]
				     : charge * g_map.mapMax[7]);
	double dterm = ab * g_map.mapMin[8];	/* d map is >= 0 */
	double lo = g_map.mapMin[atype] + eterm + dterm;

	return lo < 0.0 ? lo : 0.0;
}

/* --- the per-atom energy, the hot path ---------------------------- */

static int indMoved(int ind, int start, int end)
{
	if (start >= end) {
		if (ind > end && ind < start)
			return 0;
		else
			return 1;
	} else {
		if (ind >= start && ind <= end)
			return 1;
		else
			return 0;
	}
}

ADCP_DEV_INLINE void ADenergyNoClash(double *ADEnergies, int start, int end, Chain *chain, Chaint *chaint, model_params *mod_params, int mod)
{
	//MS what does mod do in ADenergyNoClash
	/* only calculate for constrained amino acids */
	/* TODO: add constraint type other than 1 */
	//if ((mod_params->external_potential_type != 1 && mod_params->external_potential_type != 3) || !(a->etc & CONSTRAINED)) return 0.0;
	/* C-O-M or n, ca, c */
	//gridmap_initialise();

	// MS that limits the size of peptide to 30*NAA atoms
	double coordsSet[30 * chain->NAA];
	//double *currgridmapvalues = malloc(g_map.NX*g_map.NY*g_map.NZ * sizeof(double));

	//double *coordsSet = malloc(21 * chain->NAA * sizeof(double));

	int ind	    = 0;
	int numRand = 1;
	int numDir  = 1;
	if (mod == 1) {
		numRand = 3;
		numDir	= 2;
	}

	AA *a;
	int i = 0;
	int j = 0;
	int m = 0;
	for (i = 0; i <= 30 * chain->NAA - 1; i++) {
		coordsSet[i] = 9999.;
	}

	int linked = 0;
	if (end > chain->NAA - 1)
		linked = 1;

	for (i = 1; i <= chain->NAA - 1; i++) {
		if (chaint != NULL && indMoved(i, start, (end - 1) % (chain->NAA - 1) + 1)) {
			a = chaint->aat + i;
		} else {
			a = chain->aa + i;
		}
		if (!indMoved(i, start, (end - 1) % (chain->NAA - 1) + 1)) {
			if (a->id != 'G') {
				coordsSet[ind] = a->cb[0];
				ind++;
				coordsSet[ind] = a->cb[1];
				ind++;
				coordsSet[ind] = a->cb[2];
				ind++;
			}
			if (a->etc & G__) {
				coordsSet[ind] = a->g[0];
				ind++;
				coordsSet[ind] = a->g[1];
				ind++;
				coordsSet[ind] = a->g[2];
				ind++;
			}
			if (a->etc & G2_) {
				coordsSet[ind] = a->g2[0];
				ind++;
				coordsSet[ind] = a->g2[1];
				ind++;
				coordsSet[ind] = a->g2[2];
				ind++;
			}
		}
		coordsSet[ind] = a->ca[0];
		ind++;
		coordsSet[ind] = a->ca[1];
		ind++;
		coordsSet[ind] = a->ca[2];
		ind++;
		coordsSet[ind] = a->c[0];
		ind++;
		coordsSet[ind] = a->c[1];
		ind++;
		coordsSet[ind] = a->c[2];
		ind++;
		coordsSet[ind] = a->n[0];
		ind++;
		coordsSet[ind] = a->n[1];
		ind++;
		coordsSet[ind] = a->n[2];
		ind++;
		coordsSet[ind] = a->o[0];
		ind++;
		coordsSet[ind] = a->o[1];
		ind++;
		coordsSet[ind] = a->o[2];
		ind++;
	}
	//fprintf(stderr, "count %d %d %d\n", ind,start,end);
	int notmovedind	       = ind;
	double sideChainEnergy = 0.0;
	double erg	       = 0.0;
	double exC = 0.0, exCa = 0.0, exN = 0.0, exO = 0.0, exCb = 0.0, exH = 0.0;
	double CCharge = 0.241, CaCharge = 0.186, NCharge = -0.346, OCharge = -0.271, CbCharge = 0.050, HCharge = 0.163;
	//for (int i =0; i< ind; i++) fprintf(stderr, "count C %g \n", coordsSet[i]);
	//double *energiesforward = malloc((end-start+1) * sizeof(double));
	//double *energiesbackward = malloc((end-start+1) * sizeof(double));
	double energiesforward[end - start + 1];
	double energiesbackward[end - start + 1];
	for (m = start; m <= end; m++) {
		energiesforward[m - start]  = 99999.0;
		energiesbackward[m - start] = 99999.0;
		//fprintf(stderr, "bb Energy %g %g\n", energiesforward[m-start],energiesbackward[m-start]);
	}
	int direction = 1;
	if (mod == 0)
		direction = adcp_rand(chain) % 100 < 50 ? 1 : 0;

	for (m = 0; m < numDir; m++) {
		for (int ii = notmovedind; ii <= 30 * chain->NAA - 1; ii++) {
			coordsSet[ii] = 9999.;
		}

		ind = notmovedind;
		for (j = start; j <= end; j++) {
			CCharge = 0.241, CaCharge = 0.186, NCharge = -0.346, OCharge = -0.271, CbCharge = 0.050, HCharge = 0.163;
			if ((mod == 1 && m == 0) || direction == 0)
				i = j;
			else
				i = end - j + start;

			if (chaint != NULL)
				a = chaint->aat + (1 + (i - 1) % (chain->NAA - 1));
			else
				a = chain->aa + (1 + (i - 1) % (chain->NAA - 1));
			//if (chaint!=NULL)
			//	a = chaint->aat + i;
			//else
			//	a = chain->aa + i;

			/* element types are 0:C, 1:N, 2:O, 3:H, 4:S, 5:CA, 6:NA           */

			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", a->c[0], a->c[1], a->c[2], exO);

			if (a->id == 'G') {
				CaCharge = 0.218;
			} else if (a->id == 'S') {
				CaCharge = 0.219;
				CbCharge = 0.199;
			} else if (a->id == 'P') {
				CaCharge = 0.165;
				CbCharge = 0.034;
				NCharge	 = -0.29;
			} else if (a->id == 'C') {
				CbCharge = 0.120;
			} else if (a->id == 'T' || a->id == 'D' || a->id == 'N') {
				CbCharge = 0.146;
			}

			if (a->num == 1) {
				NCharge = -0.06;
				HCharge = 0.275;
				CCharge = 0.21;
				//CaCharge = 0.28;
			}

			if (a->num == chain->NAA - 1) {
				//NCharge = -0.06;
				OCharge = -0.65;
				//CCharge = 0.484;
				CCharge = 0.21;
			}

			sideChainEnergy = 0.0;
			erg		= 0.0;
			//exC = 0.0, exCa = 0.0, exN = 0.0, exO = 0.0, exCb = 0.0, exH = 0.0;
			if (a->id != 'P') {
				exH = gridenergy(a->h[0], a->h[1], a->h[2], 3, HCharge);
			}
			exC = gridenergy(a->c[0], a->c[1], a->c[2], 0, CCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exCa = gridenergy(a->ca[0], a->ca[1], a->ca[2], 0, CaCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			//exH = gridenergy(a->h[0], a->h[1], a->h[2], 3, HCharge);
			if (a->id != 'G') {
				exCb = gridenergy(a->cb[0], a->cb[1], a->cb[2], 0, CbCharge);
			}
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exN = gridenergy(a->n[0], a->n[1], a->n[2], 1, NCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exO = gridenergy(a->o[0], a->o[1], a->o[2], 2, OCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			erg = (exC + exCa + exH + exN + exO + exCb);

			if (erg > 10000000 || erg < -10000000) {
				#ifndef ADCP_DEVICE
				fprintf(stderr, "energies C %g CA %g N %g O %g Cb %g H %g", exC, exCa, exN, exO, exCb, exH);
				#endif
				#ifndef ADCP_DEVICE
				stop("Grid energy exceeds limits, something wrong!");
				#endif
			}

			/*Here is a hack, external_r0[0] term 1.x indicate to reconstruct full-atom sidechain score grid energy */
			if ((int)mod_params->external_r0[0] == 1) {
				switch (a->id) {
				case 'I':
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 0, 0.012) + gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.012);
					sideChainEnergy = scoreSideChainNoClash(ILE.nbRot, ILE.nbAtoms, ILE.charges, ILE.atypes, ILE.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'L':
					sideChainEnergy = scoreSideChainNoClash(LEU.nbRot, LEU.nbAtoms, LEU.charges, LEU.atypes, LEU.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'P':
					sideChainEnergy = scoreSideChain(PRO.nbRot, PRO.nbAtoms, PRO.charges, PRO.atypes, PRO.coords, a, 1, chain);
					break;
				case 'V':
					sideChainEnergy = scoreSideChainNoClash(VAL.nbRot, VAL.nbAtoms, VAL.charges, VAL.atypes, VAL.coords, a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 0, 0.012) + gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.012);
					break;
				case 'F':
					sideChainEnergy = scoreSideChainNoClash(PHE.nbRot, PHE.nbAtoms, PHE.charges, PHE.atypes, PHE.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'W':
					sideChainEnergy = scoreSideChainNoClash(TRP.nbRot, TRP.nbAtoms, TRP.charges, TRP.atypes, TRP.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'Y':
					sideChainEnergy = scoreSideChainNoClash(TYR.nbRot, TYR.nbAtoms, TYR.charges, TYR.atypes, TYR.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'D':
					sideChainEnergy = scoreSideChainNoClash(ASP.nbRot, ASP.nbAtoms, ASP.charges, ASP.atypes, ASP.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'E':
					sideChainEnergy = scoreSideChainNoClash(GLU.nbRot, GLU.nbAtoms, GLU.charges, GLU.atypes, GLU.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'R':
					sideChainEnergy = scoreSideChainNoClash(ARG.nbRot, ARG.nbAtoms, ARG.charges, ARG.atypes, ARG.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'H':
					sideChainEnergy = scoreSideChainNoClash(HIS.nbRot, HIS.nbAtoms, HIS.charges, HIS.atypes, HIS.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'K':
					sideChainEnergy = scoreSideChainNoClash(LYS.nbRot, LYS.nbAtoms, LYS.charges, LYS.atypes, LYS.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'S':
					sideChainEnergy = scoreSideChainNoClash(SER.nbRot, SER.nbAtoms, SER.charges, SER.atypes, SER.coords, a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g[0], a->g[1], a->g[2], 2, -0.398);
					break;
				case 'T':
					sideChainEnergy = scoreSideChainNoClash(THR.nbRot, THR.nbAtoms, THR.charges, THR.atypes, THR.coords, a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 2, -0.393) +  gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.042);
					break;
				case 'C':
					//sideChainEnergy = scoreSideChainNoClash(CYS.nbRot, CYS.nbAtoms, CYS.charges, CYS.atypes, CYS.coords, a, coordsSet, ind, numRand, chain);
					sideChainEnergy = gridenergy(a->g[0], a->g[1], a->g[2], 4, -0.095);
					break;
				case 'M':
					sideChainEnergy = scoreSideChainNoClash(MET.nbRot, MET.nbAtoms, MET.charges, MET.atypes, MET.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'N':
					sideChainEnergy = scoreSideChainNoClash(ASN.nbRot, ASN.nbAtoms, ASN.charges, ASN.atypes, ASN.coords, a, coordsSet, ind, numRand, chain);
					break;
				case 'Q':
					sideChainEnergy = scoreSideChainNoClash(GLN.nbRot, GLN.nbAtoms, GLN.charges, GLN.atypes, GLN.coords, a, coordsSet, ind, numRand, chain);
					break;
				default:
					break;
				}
			}
			erg += sideChainEnergy;
			// AD energy is in kcal/mol, scale down kcal/mol to RT!
			erg = erg / 0.59219;
			//if (chaint!=NULL)
			//	chaint->Ergt(0, i) = erg;
			//else
			//	chain->Erg(0, i) = erg;
			if ((mod == 1 && m == 0) || direction == 0)
				energiesforward[i - start] = erg;
			else
				energiesbackward[i - start] = erg;

			if (a->id != 'G') {
				coordsSet[ind] = a->cb[0];
				ind++;
				coordsSet[ind] = a->cb[1];
				ind++;
				coordsSet[ind] = a->cb[2];
				ind++;
			}

			if (a->etc & G__) {
				coordsSet[ind] = a->g[0];
				ind++;
				coordsSet[ind] = a->g[1];
				ind++;
				coordsSet[ind] = a->g[2];
				ind++;
			}
			if (a->etc & G2_) {
				coordsSet[ind] = a->g2[0];
				ind++;
				coordsSet[ind] = a->g2[1];
				ind++;
				coordsSet[ind] = a->g2[2];
				ind++;
			}

			//if (mod == 1){
			//	fprintf(stderr, "Energy  i %d j %d type %c %g start %d end %d mod %d ind %d\n", i, j, a->id, erg,start,end,mod,ind);
			//}
		}
	}
	double totE1 = 0.;
	double totE2 = 0.;
	for (m = start; m <= end; m++) {
		totE1 += energiesforward[m - start];
		totE2 += energiesbackward[m - start];
		//if (mod == 1)
		//	fprintf(stderr, "bb Energy %g %g\n", energiesforward[m-start],energiesbackward[m-start]);
	}
	//if (mod == 1)
	//	fprintf(stderr, "bb Energy %g %g\n", totE1,totE2);
	//free(coordsSet);
	//double* ADenergies;
	if (totE1 < totE2) {
		//ADenergies = energiesforward;
		for (m = start; m <= end; m++) {
			ADEnergies[m - start] = energiesforward[m - start];
			//if (mod == 1){
			//	fprintf(stderr, "Forward Energy  i %d %g \n", m, ADEnergies[m-start]);
			//}
		}
		//free(energiesbackward);
	} else {
		for (m = start; m <= end; m++) {
			ADEnergies[m - start] = energiesbackward[m - start];
			//if (mod == 1){
			//	fprintf(stderr, "Backward Energy  i %d %g \n", m, ADEnergies[m-start]);
			//}
		}
		//ADenergies = energiesbackward;
		//free(energiesforward);
	}

	//free(coordsSet);
	//ADenergies = energiesforward;
	//for(int m=start; m<=end; m++){
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesforward[m-start],start,end);
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesbackward[m-start],start,end);
	//}
	//return ADenergies;
	//for(int m=start; m<=end; m++){
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesforward[m-start],start,end);
	//
	//}

	//return energiesforward;
	//free(coordsSet);
}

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
