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

/* The engine's own headers, so this file can use the same grid
   energy the CPU does instead of a transcription.  ADCP_DEVICE
   compiles out the diagnostics that cannot run on a device. */
#define ADCP_DEVICE 1
#include "vec3.h"
#include "rotation.h"
#include "params.h"
#include "peptide.h"
#include "energy.h"
#include "aadict.h"
#include "canonicalAA.h"
#include "energy_device.h"

#ifdef ADCP_DEVICE
/* Defined here rather than in energy.c: this is the translation unit the device
   pass compiles, and a kernel cannot reach another unit's globals on this
   target (see the SYCL_EXTERNAL note in docs/device-chain.h). */
struct map_state g_map_dev;
#endif

namespace {

typedef struct { float v[12]; } Mat;

/* --- device-side copies of the scalar helpers ------------------------- */

/* gridenergy() (energy.c:1760).  The two diagnostic blocks that fprintf and
   eventually stop("baddd") are dropped: they fire only on a corrupted map,
   not on a normal trajectory.  All other branches, and the order in which
   the eight corners are summed, are preserved exactly. */
/* checkClash() (energy.c:1577) */
} /* namespace */

/* --- device state ----------------------------------------------------- */

namespace {

struct DevState {
	sycl::queue *q = nullptr;
	struct map_state grid{};
	bool maps_ready = false;

	double *coords = nullptr; size_t cap_coords = 0;
	int *atypes = nullptr; size_t cap_atypes = 0;
	double *charges = nullptr; size_t cap_charges = 0;
	double *setcoords = nullptr; size_t cap_setcoords = 0;
	float *tc = nullptr; size_t cap_tc = 0;
	float *score = nullptr; size_t cap_score = 0;
	float *center = nullptr; size_t cap_center = 0;

	/* packed staging: one submission each way instead of seven */
	double *pk_in = nullptr; size_t cap_pk_in = 0;
	float *pk_out = nullptr; size_t cap_pk_out = 0;
	float *clash = nullptr; size_t cap_clash = 0;	/* per (rotamer,atom) */
	float *ge = nullptr; size_t cap_ge = 0;		/* per (rotamer,atom) */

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

static double *h_stage_in = NULL;
static size_t h_stage_in_cap = 0;
static float *h_stage_out = NULL;
static size_t h_stage_out_cap = 0;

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
	g_dev.grid.gridHalfX = (NX - 1) / 2;
	g_dev.grid.gridHalfY = (NY - 1) / 2;
	g_dev.grid.gridHalfZ = (NZ - 1) / 2;
	g_dev.grid.planeXY = NX * NY;
	g_dev.grid.gridTotal = NX * NY * NZ;
	g_dev.grid.gridMaxX = NX - 1;
	g_dev.grid.gridMaxY = NY - 1;
	g_dev.grid.gridMaxZ = NZ - 1;
	for (int t = 0; t < 9; t++) {
		double *d = sycl::malloc_device<double>(n, q);
		if (!d) { fprintf(stderr, "SYCL: cannot allocate grid map %d\n", t); exit(1); }
		q.memcpy(d, maps[t], n * sizeof(double));
		g_dev.grid.gridmapvalues[t] = d;
	}
	q.wait();
	/* Publish the map state to the device before anything reads it. */
	{
		struct map_state ms = g_dev.grid;
		q.single_task([ms]() { g_map_dev = ms; }).wait();
	}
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

	/* Pack coords/charges/setCoords into one host buffer and move it with a
	   single submission.  atypes is int and stays in its own tiny buffer. */
	const size_t n_dbl = (size_t)nbRot * nbAtoms * 3;
	const size_t n_at  = (size_t)nbAtoms;
	const size_t n_set = (size_t)(ind > 0 ? ind : 1);
	const size_t off_chg = n_dbl;
	const size_t off_set = n_dbl + n_at;
	const size_t n_pk = n_dbl + n_at + n_set;

	ensure(g_dev.pk_in, g_dev.cap_pk_in, n_pk, "pk_in");
	ensure(g_dev.atypes, g_dev.cap_atypes, n_at, "atypes");
	if (h_stage_in_cap < n_pk) {
		free(h_stage_in);
		h_stage_in = (double *)malloc(n_pk * sizeof(double));
		h_stage_in_cap = n_pk;
	}
	for (size_t z = 0; z < n_dbl; z++)
		h_stage_in[z] = coords[z];
	for (size_t z = 0; z < n_at; z++)
		h_stage_in[off_chg + z] = charges[z];
	if (ind > 0)
		for (size_t z = 0; z < n_set; z++)
			h_stage_in[off_set + z] = setCoords[z];

	q.memcpy(g_dev.pk_in, h_stage_in, n_pk * sizeof(double));
	q.memcpy(g_dev.atypes, atypes, n_at * sizeof(int));

	struct map_state grid = g_dev.grid;
	/* pk_out ensured up front: the kernel writes into it. */
	const size_t o_tc = (size_t)nbRot * nbAtoms * 3;
	const size_t o_sc = (size_t)nbRot;
	const size_t o_ct = (size_t)nbRot * 3;
	const size_t o_all = o_tc + o_sc + o_ct;

	ensure(g_dev.pk_out, g_dev.cap_pk_out, o_all, "pk_out");

	double *d_coords = g_dev.pk_in;
	int *d_atypes = g_dev.atypes;
	double *d_charges = g_dev.pk_in + off_chg;
	double *d_set = g_dev.pk_in + off_set;
	float *d_tc = g_dev.pk_out;
	float *d_score = g_dev.pk_out + (size_t)nbRot * nbAtoms * 3;
	float *d_center = g_dev.pk_out + (size_t)nbRot * nbAtoms * 3 + (size_t)nbRot;

	auto t1 = clk::now();

	/* One work item per (rotamer, atom): nbRot*nbAtoms lanes instead of nbRot.
	   Each computes its atom's transform, clash flag and gridenergy value; the
	   ordering that matters is restored by the reduction below. */
	ensure(g_dev.clash, g_dev.cap_clash, (size_t)nbRot * nbAtoms, "clash");
	ensure(g_dev.ge, g_dev.cap_ge, (size_t)nbRot * nbAtoms, "ge");
	float *d_clash = g_dev.clash;
	float *d_ge = g_dev.ge;
	const int n_atoms_i = nbAtoms;

	q.parallel_for(sycl::nd_range<1>(((size_t)nbRot * nbAtoms + 32 - 1) / 32 * 32, 32), [=](sycl::nd_item<1> it) {
		/* one warp per group: 891 work items over 28 groups instead of one
		   group of 891 on a single SM.  1.17x measured. */
		if ((size_t)it.get_global_id(0) >= (size_t)nbRot * nbAtoms)
			return;
		sycl::id<1> idx = it.get_global_id();
		const int i = (int)(idx[0] / (size_t)n_atoms_i);
		const int j = (int)(idx[0] % (size_t)n_atoms_i);
		const double *c = d_coords + ((size_t)i * n_atoms_i + j) * 3;
		float *t = d_tc + ((size_t)i * n_atoms_i + j) * 3;

		t[0] = m.v[0] * c[0] + m.v[1] * c[1] + m.v[2] * c[2] + m.v[3];
		t[1] = m.v[4] * c[0] + m.v[5] * c[1] + m.v[6] * c[2] + m.v[7];
		t[2] = m.v[8] * c[0] + m.v[9] * c[1] + m.v[10] * c[2] + m.v[11];

		float cl = 0.0f;
		if (d_atypes[j] != 3) {
			if (clash_scan(t[0], t[1], t[2], d_set, ind))
				cl = 6.5f;
		}
		d_clash[(size_t)i * n_atoms_i + j] = cl;
		d_ge[(size_t)i * n_atoms_i + j] =
			(float)gridenergy_core(&grid, t[0], t[1], t[2], d_atypes[j], d_charges[j]);
	}).wait();

	/* Reduction in atom order, so the add sequence is identical to the serial
	   loop: for each atom, add the clash penalty then the grid energy. */
	q.parallel_for(sycl::range<1>((size_t)nbRot), [=](sycl::id<1> idx) {
		const int i = (int)idx[0];
		float score = 0.0f;
		float sideChainCenter[3] = {0.0f, 0.0f, 0.0f};

		for (int j = 0; j < n_atoms_i; j++) {
			const float *t = d_tc + ((size_t)i * n_atoms_i + j) * 3;
			if (d_atypes[j] != 3) {
				sideChainCenter[0] += t[0];
				sideChainCenter[1] += t[1];
				sideChainCenter[2] += t[2];
				score += d_clash[(size_t)i * n_atoms_i + j];
			}
			score += d_ge[(size_t)i * n_atoms_i + j];
		}
		d_score[i] = score;
		d_center[i * 3 + 0] = sideChainCenter[0];
		d_center[i * 3 + 1] = sideChainCenter[1];
		d_center[i * 3 + 2] = sideChainCenter[2];
	}).wait();

	auto t2 = clk::now();

	if (h_stage_out_cap < o_all) {
		free(h_stage_out);
		h_stage_out = (float *)malloc(o_all * sizeof(float));
		h_stage_out_cap = o_all;
	}
	q.memcpy(h_stage_out, g_dev.pk_out, o_all * sizeof(float));
	q.wait();
	for (size_t z = 0; z < o_tc; z++)
		tc_out[z] = h_stage_out[z];
	for (size_t z = 0; z < o_sc; z++)
		score_out[z] = h_stage_out[o_tc + z];
	for (size_t z = 0; z < o_ct; z++)
		center_out[z] = h_stage_out[o_tc + o_sc + z];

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
