/* sycl_score.cpp -- SYCL offload of the rotamer-scoring inner loop.
 *
 * The device code below is a line-for-line transcription of gridenergy()
 * (energy.c:1760) and checkClash() (energy.c:1577).  Every accumulation
 * keeps the scalar build's order and types -- in particular `score` stays
 * a float accumulated as (float)((double)score + gridenergy(...)) -- so a
 * SYCL run reproduces the scalar run bit for bit.
 *
 * Device choice: ADCP_SYCL_DEVICE = cpu (default) | gpu | default.
 */
#include "sycl_score.h"

#ifdef USE_SYCL

#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>

namespace {

struct Grid {
	double *values[9];
	int NX, NY, NZ;
	double centerX, centerY, centerZ, spacing;
};

typedef struct { float v[12]; } Mat;

/* --- device-side copies of the scalar helpers ------------------------- */

inline int dev_getindex(const Grid &g, int x, int y, int z)
{
	return (z * g.NX * g.NY + y * g.NX + x);
}

/* gridenergy() (energy.c:1760).  The two diagnostic blocks that fprintf and
   eventually stop("baddd") are dropped: they fire only on a corrupted map,
   not on a normal trajectory.  All other branches, and the order in which
   the eight corners are summed, are preserved exactly. */
inline double dev_gridenergy(double X, double Y, double Z, int i, double charge, const Grid &g)
{
	double erg = 0.0;

	double exactGridX = (X - g.centerX) / g.spacing + (g.NX - 1) / 2;
	double exactGridY = (Y - g.centerY) / g.spacing + (g.NY - 1) / 2;
	double exactGridZ = (Z - g.centerZ) / g.spacing + (g.NZ - 1) / 2;
	double perAtomtype = 0.0, deSolv = 0.0, eStatic = 0.0;
	double *mapvalue  = g.values[i];
	double *emapvalue = g.values[7];
	double *dmapvalue = g.values[8];

	double abscharge = (charge >= 0. ? charge : -charge);
	int lowGridX = (int)exactGridX, lowGridY = (int)exactGridY, lowGridZ = (int)exactGridZ;
	double highFracX = exactGridX - lowGridX,
	       highFracY = exactGridY - lowGridY,
	       highFracZ = exactGridZ - lowGridZ;
	double lowFracX = 1. - highFracX, lowFracY = 1. - highFracY, lowFracZ = 1. - highFracZ;
	double lowLowLowFrac   = lowFracX * lowFracY * lowFracZ,
	       lowLowHighFrac  = lowFracX * lowFracY * highFracZ,
	       lowHighLowFrac  = lowFracX * highFracY * lowFracZ,
	       lowHighHighFrac = lowFracX * highFracY * highFracZ,
	       highLowLowFrac  = highFracX * lowFracY * lowFracZ,
	       highLowHighFrac = highFracX * lowFracY * highFracZ,
	       highHighLowFrac = highFracX * highFracY * lowFracZ,
	       highHighHighFrac = highFracX * highFracY * highFracZ;

	int lowLowLowIndex = dev_getindex(g, exactGridX, exactGridY, exactGridZ);
	if (lowLowLowIndex < 0 || lowLowLowIndex > g.NX * g.NY * g.NZ)
		return 0;
	int lowLowHighIndex  = lowLowLowIndex + g.NX * g.NY,
	    lowHighLowIndex  = lowLowLowIndex + g.NX,
	    lowHighHighIndex = lowLowHighIndex + g.NX,
	    highLowLowIndex  = lowLowLowIndex + 1,
	    highLowHighIndex = lowLowHighIndex + 1,
	    highHighLowIndex = lowHighLowIndex + 1,
	    highHighHighIndex = lowHighHighIndex + 1;

	int outofBox	   = 0;
	double outofBoxPen = 0.0;
	if (exactGridX < 0 || exactGridX > g.NX - 1) {
		outofBoxPen = ((exactGridX - g.NX / 2) * (exactGridX - g.NX / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10;
		erg += outofBoxPen;
	}
	if (exactGridY < 0 || exactGridY > g.NY - 1) {
		outofBoxPen = ((exactGridY - g.NY / 2) * (exactGridY - g.NY / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10;
		erg += outofBoxPen;
	}
	if (exactGridZ < 0 || exactGridZ > g.NZ - 1) {
		outofBoxPen = ((exactGridZ - g.NZ / 2) * (exactGridZ - g.NZ / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10;
		erg += outofBoxPen;
	}
	if (!outofBox) {
		perAtomtype = lowLowLowFrac * mapvalue[lowLowLowIndex] +
			      lowLowHighFrac * mapvalue[lowLowHighIndex] +
			      lowHighLowFrac * mapvalue[lowHighLowIndex] +
			      lowHighHighFrac * mapvalue[lowHighHighIndex] +
			      highLowLowFrac * mapvalue[highLowLowIndex] +
			      highLowHighFrac * mapvalue[highLowHighIndex] +
			      highHighLowFrac * mapvalue[highHighLowIndex] +
			      highHighHighFrac * mapvalue[highHighHighIndex];
		eStatic = charge * (lowLowLowFrac * emapvalue[lowLowLowIndex] +
				    lowLowHighFrac * emapvalue[lowLowHighIndex] +
				    lowHighLowFrac * emapvalue[lowHighLowIndex] +
				    lowHighHighFrac * emapvalue[lowHighHighIndex] +
				    highLowLowFrac * emapvalue[highLowLowIndex] +
				    highLowHighFrac * emapvalue[highLowHighIndex] +
				    highHighLowFrac * emapvalue[highHighLowIndex] +
				    highHighHighFrac * emapvalue[highHighHighIndex]);
		deSolv = abscharge * (lowLowLowFrac * dmapvalue[lowLowLowIndex] +
				      lowLowHighFrac * dmapvalue[lowLowHighIndex] +
				      lowHighLowFrac * dmapvalue[lowHighLowIndex] +
				      lowHighHighFrac * dmapvalue[lowHighHighIndex] +
				      highLowLowFrac * dmapvalue[highLowLowIndex] +
				      highLowHighFrac * dmapvalue[highLowHighIndex] +
				      highHighLowFrac * dmapvalue[highHighLowIndex] +
				      highHighHighFrac * dmapvalue[highHighHighIndex]);

		erg = perAtomtype + deSolv + eStatic;
	}

	return erg;
}

/* checkClash() (energy.c:1577) */
inline int dev_checkClash(double x, double y, double z, const double *setCoords, int ind)
{
	double dist = 100;

	for (int i = 0; i < ind; i = i + 3) {
		dist = (x - setCoords[i]) * (x - setCoords[i]) +
		       (y - setCoords[i + 1]) * (y - setCoords[i + 1]) +
		       (z - setCoords[i + 2]) * (z - setCoords[i + 2]);
		if (dist < 4.84)
			return 1;
	}
	return 0;
}

} /* namespace */

/* --- device state ----------------------------------------------------- */

namespace {

struct DevState {
	sycl::queue *q = nullptr;
	Grid grid{};
	bool maps_ready = false;

	double *coords = nullptr; size_t cap_coords = 0;
	int *atypes = nullptr; size_t cap_atypes = 0;
	double *charges = nullptr; size_t cap_charges = 0;
	double *setcoords = nullptr; size_t cap_setcoords = 0;
	float *tc = nullptr; size_t cap_tc = 0;
	float *score = nullptr; size_t cap_score = 0;
	float *center = nullptr; size_t cap_center = 0;

	double ms_kernel = 0.0, ms_copy = 0.0;
	long calls = 0;
};

DevState g_dev;

sycl::device pick_device()
{
	const char *e = getenv("ADCP_SYCL_DEVICE");
	if (e && strcmp(e, "gpu") == 0)
		return sycl::device{sycl::gpu_selector_v};
	if (e && strcmp(e, "default") == 0)
		return sycl::device{sycl::default_selector_v};
	return sycl::device{sycl::cpu_selector_v};
}

sycl::queue &dev_queue()
{
	if (!g_dev.q) {
		sycl::device d = pick_device();
		g_dev.q = new sycl::queue{d, sycl::property::queue::in_order{}};
		fprintf(stderr, "SYCL device: %s (%s)\n",
			d.get_info<sycl::info::device::name>().c_str(),
			d.get_info<sycl::info::device::driver_version>().c_str());
		atexit(sycl_report);
		if (!d.has(sycl::aspect::fp64))
			fprintf(stderr, "SYCL device: WARNING -- no fp64, results will differ\n");
	}
	return *g_dev.q;
}

template <typename T>
void ensure(T *&p, size_t &cap, size_t need, const char *what)
{
	if (cap >= need)
		return;
	if (p)
		sycl::free(p, dev_queue());
	p = sycl::malloc_device<T>(need, dev_queue());
	if (!p) {
		fprintf(stderr, "SYCL: out of device memory for %s (%zu bytes)\n", what, need * sizeof(T));
		exit(1);
	}
	cap = need;
}

} /* namespace */

void sycl_maps_upload(double **maps, int NX, int NY, int NZ,
		      double centerX, double centerY, double centerZ, double spacing)
{
	sycl::queue &q = dev_queue();
	size_t n = (size_t)NX * NY * NZ;

	g_dev.grid.NX = NX; g_dev.grid.NY = NY; g_dev.grid.NZ = NZ;
	g_dev.grid.centerX = centerX; g_dev.grid.centerY = centerY;
	g_dev.grid.centerZ = centerZ; g_dev.grid.spacing = spacing;
	for (int t = 0; t < 9; t++) {
		double *d = sycl::malloc_device<double>(n, q);
		if (!d) { fprintf(stderr, "SYCL: cannot allocate grid map %d\n", t); exit(1); }
		q.memcpy(d, maps[t], n * sizeof(double));
		g_dev.grid.values[t] = d;
	}
	q.wait();
	g_dev.maps_ready = true;
	fprintf(stderr, "SYCL: %d grid maps resident on device (%.1f MB)\n",
		9, 9.0 * n * sizeof(double) / (1024 * 1024));
}

void sycl_score_rotamers(int nbRot, int nbAtoms,
			 const double *coords, const int *atypes, const double *charges,
			 const float mat[3][4], const double *setCoords, int ind,
			 float *tc_out, float *score_out, float *center_out)
{
	if (!g_dev.maps_ready)
		return;

	sycl::queue &q = dev_queue();
	using clk = std::chrono::steady_clock;
	auto t0 = clk::now();

	Mat m;
	for (int k = 0; k < 3; k++)
		for (int c = 0; c < 4; c++)
			m.v[k * 4 + c] = mat[k][c];

	ensure(g_dev.coords, g_dev.cap_coords, (size_t)nbRot * nbAtoms * 3, "coords");
	ensure(g_dev.atypes, g_dev.cap_atypes, (size_t)nbAtoms, "atypes");
	ensure(g_dev.charges, g_dev.cap_charges, (size_t)nbAtoms, "charges");
	ensure(g_dev.setcoords, g_dev.cap_setcoords, (size_t)(ind > 0 ? ind : 1), "setCoords");
	ensure(g_dev.tc, g_dev.cap_tc, (size_t)nbRot * nbAtoms * 3, "tc");
	ensure(g_dev.score, g_dev.cap_score, (size_t)nbRot, "score");
	ensure(g_dev.center, g_dev.cap_center, (size_t)nbRot * 3, "center");

	q.memcpy(g_dev.coords, coords, (size_t)nbRot * nbAtoms * 3 * sizeof(double));
	q.memcpy(g_dev.atypes, atypes, (size_t)nbAtoms * sizeof(int));
	q.memcpy(g_dev.charges, charges, (size_t)nbAtoms * sizeof(double));
	if (ind > 0)
		q.memcpy(g_dev.setcoords, setCoords, (size_t)ind * sizeof(double));

	Grid grid = g_dev.grid;
	double *d_coords = g_dev.coords;
	int *d_atypes = g_dev.atypes;
	double *d_charges = g_dev.charges;
	double *d_set = g_dev.setcoords;
	float *d_tc = g_dev.tc;
	float *d_score = g_dev.score;
	float *d_center = g_dev.center;

	auto t1 = clk::now();

	q.parallel_for(sycl::range<1>((size_t)nbRot), [=](sycl::id<1> idx) {
		const int i = (int)idx[0];
		float score = 0.0f;
		float sideChainCenter[3] = {0.0f, 0.0f, 0.0f};

		for (int j = 0; j < nbAtoms; j++) {
			const double *c = d_coords + ((size_t)i * nbAtoms + j) * 3;
			float *t = d_tc + ((size_t)i * nbAtoms + j) * 3;
			/* tc is float; the products are double because coords is
			   double, and narrow on assignment.  Same as energy.c. */
			t[0] = m.v[0] * c[0] + m.v[1] * c[1] + m.v[2] * c[2] + m.v[3];
			t[1] = m.v[4] * c[0] + m.v[5] * c[1] + m.v[6] * c[2] + m.v[7];
			t[2] = m.v[8] * c[0] + m.v[9] * c[1] + m.v[10] * c[2] + m.v[11];

			if (d_atypes[j] != 3) { /* ignore H for the side-chain centre */
				sideChainCenter[0] += t[0];
				sideChainCenter[1] += t[1];
				sideChainCenter[2] += t[2];
				if (dev_checkClash(t[0], t[1], t[2], d_set, ind))
					score += 6.5;
			}

			score += dev_gridenergy(t[0], t[1], t[2], d_atypes[j], d_charges[j], grid);
		}

		d_score[i] = score;
		d_center[i * 3 + 0] = sideChainCenter[0];
		d_center[i * 3 + 1] = sideChainCenter[1];
		d_center[i * 3 + 2] = sideChainCenter[2];
	}).wait();

	auto t2 = clk::now();

	q.memcpy(tc_out, d_tc, (size_t)nbRot * nbAtoms * 3 * sizeof(float));
	q.memcpy(score_out, d_score, (size_t)nbRot * sizeof(float));
	q.memcpy(center_out, d_center, (size_t)nbRot * 3 * sizeof(float));
	q.wait();

	auto t3 = clk::now();

	g_dev.ms_copy += std::chrono::duration<double, std::milli>(t1 - t0).count();
	g_dev.ms_copy += std::chrono::duration<double, std::milli>(t3 - t2).count();
	g_dev.ms_kernel += std::chrono::duration<double, std::milli>(t2 - t1).count();
	g_dev.calls++;
}

void sycl_report(void)
{
	if (!g_dev.q)
		return;
	fprintf(stderr, "SYCL report: %ld calls, kernel %.1f s, data movement %.1f s\n",
		g_dev.calls, g_dev.ms_kernel / 1000.0, g_dev.ms_copy / 1000.0);
}

#endif /* USE_SYCL */
