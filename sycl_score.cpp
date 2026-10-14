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

/* --- device-side rotamer libraries ------------------------------------
 *
 * The flat kernel is handed one library's arrays by its caller.  A kernel
 * that walks a whole chain cannot be: which library applies is decided by the
 * residue, and the whole point is to launch once.  So the seventeen libraries
 * in canonicalAA.h are uploaded once, into a table indexed by the one-letter
 * code, and the kernel looks its residue's library up itself.
 */
struct AdcpLib {
	int nbRot;
	int nbAtoms;
	const double *coords;	/* [nbRot][nbAtoms][3], flattened */
	const int *atypes;	/* [nbAtoms] */
	const double *charges;	/* [nbAtoms] */
};

#define ADCP_LIB_N 26
#define ADCP_LIB_IDX(c) ((c) - 'A')

/* Largest library in canonicalAA.h: ARG, 81 rotamers x 11 atoms.  Only used
   to size the compile-time fallbacks; the kernels size their local memory
   from the library they are actually given. */
#define ADCP_MAX_PAIRS 891
#define ADCP_MAX_ROT   81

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
	long coop_calls = 0;	/* cooperative launches, for the A/B report */
	long coop_pairs = 0;	/* (rotamer, atom) pairs staged, whole run */

	/* --- cooperative path ------------------------------------------- */
	AdcpLib *lib_tbl = nullptr;	/* device copy of the library table */
	bool lib_ready = false;
	int coop_wg = 0;		/* work-group size, 0 = unset */
	AA *aa_in = nullptr; size_t cap_aa_in = 0;
	double *d_coords1 = nullptr; size_t cap_d_coords1 = 0;
	int *d_atypes1 = nullptr; size_t cap_d_atypes1 = 0;
	double *d_charges1 = nullptr; size_t cap_d_charges1 = 0;
	double *d_set1 = nullptr; size_t cap_d_set1 = 0;
	double *d_rnd1 = nullptr; size_t cap_d_rnd1 = 0;
	double *d_out1 = nullptr; size_t cap_d_out1 = 0;
	float *d_tcall = nullptr; size_t cap_d_tcall = 0;
	float *d_scall = nullptr; size_t cap_d_scall = 0;
	float *d_ctall = nullptr; size_t cap_d_ctall = 0;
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

/* ===================== cooperative rotamer search ========================
 *
 * The flat path launches twice per perturbation: one work item per (rotamer,
 * atom) stages tc/clash/ge, a second reduction kernel sums each rotamer in
 * atom order.  That is two round trips per perturbation and 2*numRand per
 * residue, and 93% of each is fixed overhead (docs/device-chain.md).
 *
 * Here the same arithmetic runs in ONE work group of WI items, with the
 * staging in local memory and the summation and the argmin inside the group,
 * separated by group_barrier.  Every accumulation keeps the flat kernel's
 * order and types, so the two are bit-for-bit comparable; that comparison is
 * what scripts/sycl/test_coop.cpp runs before anything is built on top.
 */

struct CoopBuf {
	float *tc;	/* [3 * nbRot * nbAtoms] */
	float *clash;	/* [nbRot * nbAtoms] */
	float *ge;	/* [nbRot * nbAtoms] */
	float *score;	/* [nbRot] */
	float *ctr;	/* [3 * nbRot] */
};

/* The engine's normalizedVector() passes a *float* sum to C's sqrt(double),
   because C has no float overload.  A C++ device pass does, and sqrtf on that
   float would round differently, so the conversion and the double sqrt are
   both spelled out.  Same for the two matrix builders: scoreSideChain uses a
   float n and float randx, scoreSideChainNoClash a double of each, and those
   types are load-bearing. */
static inline void adcp_norm3(float *a, float *b, float *v)
{
	int i;
	float n;

	for (i = 0; i < 3; i++)
		v[i] = b[i] - a[i];
	n = 1. / sqrt((double)(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]));
	for (i = 0; i < 3; i++)
		v[i] = v[i] * n;
}

static inline void coop_mat_noclash(const AA *a, const double *rnd, float *mat)
{
	float N[3]  = {(float)a->n[0], (float)a->n[1], (float)a->n[2]};
	float CA[3] = {(float)a->ca[0], (float)a->ca[1], (float)a->ca[2]};
	float CB[3] = {(float)a->cb[0], (float)a->cb[1], (float)a->cb[2]};
	float v1[3], v2[3], v3[3];
	double n;
	int i;

	if (rnd != NULL) {
		double randx = rnd[0], randy = rnd[1], randz = rnd[2];
		N[0] = a->n[0] + randx - 0.25;
		N[1] = a->n[1] + randy - 0.25;
		N[2] = a->n[2] + randz - 0.25;
	}
	adcp_norm3(N, CA, v1);
	adcp_norm3(CA, CB, v3);
	vectorProduct(v3, v1, v2);
	n = 1. / sqrt((double)(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]));
	for (i = 0; i < 3; i++)
		v2[i] = v2[i] * n;
	vectorProduct(v1, v2, v3);
	n = 1. / sqrt((double)(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]));
	for (i = 0; i < 3; i++)
		v3[i] = v3[i] * n;
	for (i = 0; i < 3; i++) {
		mat[i * 4 + 0] = v1[i];
		mat[i * 4 + 1] = v2[i];
		mat[i * 4 + 2] = v3[i];
		mat[i * 4 + 3] = CA[i];
	}
}

/* scoreSideChain()'s variant: float randx, float n (energy.c:547). */
static inline void coop_mat_plain(const AA *a, const double *rnd, float *mat)
{
	float N[3]  = {(float)a->n[0], (float)a->n[1], (float)a->n[2]};
	float CA[3] = {(float)a->ca[0], (float)a->ca[1], (float)a->ca[2]};
	float CB[3] = {(float)a->cb[0], (float)a->cb[1], (float)a->cb[2]};
	float v1[3], v2[3], v3[3];
	float n;
	int i;

	if (rnd != NULL) {
		float randx = (float)rnd[0], randy = (float)rnd[1], randz = (float)rnd[2];
		N[0] = a->n[0] + randx - 0.25;
		N[1] = a->n[1] + randy - 0.25;
		N[2] = a->n[2] + randz - 0.25;
	}
	adcp_norm3(N, CA, v1);
	adcp_norm3(CA, CB, v3);
	vectorProduct(v3, v1, v2);
	n = 1. / sqrt((double)(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]));
	for (i = 0; i < 3; i++)
		v2[i] = v2[i] * n;
	vectorProduct(v1, v2, v3);
	n = 1. / sqrt((double)(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]));
	for (i = 0; i < 3; i++)
		v3[i] = v3[i] * n;
	for (i = 0; i < 3; i++) {
		mat[i * 4 + 0] = v1[i];
		mat[i * 4 + 1] = v2[i];
		mat[i * 4 + 2] = v3[i];
		mat[i * 4 + 3] = CA[i];
	}
}

/* One (residue, perturbation) pass, in one work group.
   1. one work item per (rotamer, atom), grid-stride: transform, clash, grid
      energy -- the flat kernel's first launch, with tc in local memory;
   2. one work item per rotamer, grid-stride: the ordered sum the flat
      kernel's second launch performs.

   `lmat` is the transform in LOCAL memory, written once by work item 0 before
   the first barrier.  Every item computing it privately was worth 1.9x: the
   matrix is built in double (float n, float randx in scoreSideChain, double in
   scoreSideChainNoClash), a 4090 runs fp64 at 1/64 rate, and the recomputation
   is O(work-group), so it grew with the group it was supposed to help. */
template <typename Grp>
static inline void coop_pass(sycl::nd_item<1> it, const Grp &grp, const CoopBuf &B,
			     int nbRot, int nbAtoms,
			     const double *coords, const int *atypes, const double *charges,
			     const float *lmat, const double *setCoords, int ind, int useClash,
			     const int clash_f32, const struct map_state *gmp)
{
	const int WG  = (int)it.get_local_range(0);
	const int lid = (int)it.get_local_linear_id();
	const int np  = nbRot * nbAtoms;
	const float *mat = lmat;

	for (int p = lid; p < np; p += WG) {
		const int j = p % nbAtoms;
		const double *c = coords + (size_t)p * 3;
		float *t = B.tc + (size_t)p * 3;

		t[0] = mat[0] * c[0] + mat[1] * c[1] + mat[2] * c[2] + mat[3];
		t[1] = mat[4] * c[0] + mat[5] * c[1] + mat[6] * c[2] + mat[7];
		t[2] = mat[8] * c[0] + mat[9] * c[1] + mat[10] * c[2] + mat[11];

		float cl = 0.0f;
		if (useClash && atypes[j] != 3) {
			/* Which scan is worth it here is a property of the card, not of
			   the kernel: fp32 is 32% faster on the 4090's 1/64-rate fp64 and
			   44% slower on the Titan V's 1/2-rate one (docs/stage3a.md 9).
			   The branch is on a kernel argument, so it is uniform. */
			if ((clash_f32 ? clash_scan_f32(t[0], t[1], t[2], setCoords, ind)
				       : clash_scan(t[0], t[1], t[2], setCoords, ind)))
				cl = 6.5f;
		}
		B.clash[p] = cl;
		B.ge[p] = (float)gridenergy_core(gmp, t[0], t[1], t[2], atypes[j], charges[j]);
	}
	sycl::group_barrier(grp);

	for (int i = lid; i < nbRot; i += WG) {
		float score = 0.0f;
		float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;

		for (int j = 0; j < nbAtoms; j++) {
			const float *t = B.tc + ((size_t)i * nbAtoms + j) * 3;
			if (atypes[j] != 3) {
				c0 += t[0];
				c1 += t[1];
				c2 += t[2];
				score += B.clash[(size_t)i * nbAtoms + j];
			}
			score += B.ge[(size_t)i * nbAtoms + j];
		}
		B.score[i] = score;
		B.ctr[i * 3 + 0] = c0;
		B.ctr[i * 3 + 1] = c1;
		B.ctr[i * 3 + 2] = c2;
	}
	sycl::group_barrier(grp);
}

/* The a->g / a->g2 switch, from the transform of the winning rotamer. */
static inline void coop_set_gamma(AA *a, const CoopBuf &B, int nbAtoms, int rot, int plain)
{
	const float *t0 = B.tc + ((size_t)rot * nbAtoms + 0) * 3;
	const float *t1 = B.tc + ((size_t)rot * nbAtoms + 1) * 3;
	const float *t2 = B.tc + ((size_t)rot * nbAtoms + 2) * 3;

	if (plain) {
		/* scoreSideChain()'s switch: I, S, P, default -- no T/V cases */
		switch (a->id) {
		case 'I':
			a->g[0] = (t0[0] + t1[0]) / 2;
			a->g[1] = (t0[1] + t1[1]) / 2;
			a->g[2] = (t0[2] + t1[2]) / 2;
			a->g2[0] = t2[0];
			a->g2[1] = t2[1];
			a->g2[2] = t2[2];
			break;
		case 'S':
		case 'P':
		default:
			a->g[0] = t0[0];
			a->g[1] = t0[1];
			a->g[2] = t0[2];
			break;
		}
		return;
	}
	switch (a->id) {
	case 'I':
		a->g[0]	 = (t0[0] + t1[0]) / 2;
		a->g[1]	 = (t0[1] + t1[1]) / 2;
		a->g[2]	 = (t0[2] + t1[2]) / 2;
		a->g2[0] = t2[0];
		a->g2[1] = t2[1];
		a->g2[2] = t2[2];
		break;
	case 'S':
	case 'P':
		a->g[0] = t0[0];
		a->g[1] = t0[1];
		a->g[2] = t0[2];
		break;
	case 'T':
	case 'V':
		a->g[0]	 = t1[0];
		a->g[1]	 = t1[1];
		a->g[2]	 = t1[2];
		a->g2[0] = t0[0];
		a->g2[1] = t0[1];
		a->g2[2] = t0[2];
		break;
	default:
		a->g[0] = t0[0];
		a->g[1] = t0[1];
		a->g[2] = t0[2];
		break;
	}
}

/* --- library upload ---------------------------------------------------- */

static void libs_init(sycl::queue &q)
{
	struct Src {
		char aa;
		int nbRot, nbAtoms;
		const double *coords;
		const int *atypes;
		const double *charges;
	};
	const struct Src src[] = {
		{'R', 81, 11, &ARG.coords[0][0][0], ARG.atypes, ARG.charges},
		{'K', 81,  7, &LYS.coords[0][0][0], LYS.atypes, LYS.charges},
		{'Q', 36,  6, &GLN.coords[0][0][0], GLN.atypes, GLN.charges},
		{'E', 27,  4, &GLU.coords[0][0][0], GLU.atypes, GLU.charges},
		{'M', 27,  3, &MET.coords[0][0][0], MET.atypes, MET.charges},
		{'N', 18,  5, &ASN.coords[0][0][0], ASN.atypes, ASN.charges},
		{'D',  9,  3, &ASP.coords[0][0][0], ASP.atypes, ASP.charges},
		{'H',  9,  5, &HIS.coords[0][0][0], HIS.atypes, HIS.charges},
		{'I',  9,  3, &ILE.coords[0][0][0], ILE.atypes, ILE.charges},
		{'L',  9,  3, &LEU.coords[0][0][0], LEU.atypes, LEU.charges},
		{'W',  9, 10, &TRP.coords[0][0][0], TRP.atypes, TRP.charges},
		{'F',  6,  6, &PHE.coords[0][0][0], PHE.atypes, PHE.charges},
		{'Y',  6,  8, &TYR.coords[0][0][0], TYR.atypes, TYR.charges},
		{'C',  3,  2, &CYS.coords[0][0][0], CYS.atypes, CYS.charges},
		{'S',  3,  2, &SER.coords[0][0][0], SER.atypes, SER.charges},
		{'T',  3,  3, &THR.coords[0][0][0], THR.atypes, THR.charges},
		{'V',  3,  2, &VAL.coords[0][0][0], VAL.atypes, VAL.charges},
		{'P',  2,  2, &PRO.coords[0][0][0], PRO.atypes, PRO.charges},
	};
	AdcpLib tbl[ADCP_LIB_N];
	const int n = (int)(sizeof(src) / sizeof(src[0]));

	memset(tbl, 0, sizeof(tbl));
	for (int i = 0; i < n; i++) {
		const size_t nc = (size_t)src[i].nbRot * src[i].nbAtoms * 3;
		double *dc = sycl::malloc_device<double>(nc, q);
		int *da = sycl::malloc_device<int>((size_t)src[i].nbAtoms, q);
		double *dq = sycl::malloc_device<double>((size_t)src[i].nbAtoms, q);
		int k = ADCP_LIB_IDX(src[i].aa);

		if (!dc || !da || !dq) {
			fprintf(stderr, "SYCL: cannot allocate rotamer library %c\n", src[i].aa);
			exit(1);
		}
		q.memcpy(dc, src[i].coords, nc * sizeof(double));
		q.memcpy(da, src[i].atypes, (size_t)src[i].nbAtoms * sizeof(int));
		q.memcpy(dq, src[i].charges, (size_t)src[i].nbAtoms * sizeof(double));
		tbl[k].nbRot = src[i].nbRot;
		tbl[k].nbAtoms = src[i].nbAtoms;
		tbl[k].coords = dc;
		tbl[k].atypes = da;
		tbl[k].charges = dq;
	}
	g_dev.lib_tbl = sycl::malloc_device<AdcpLib>(ADCP_LIB_N, q);
	q.memcpy(g_dev.lib_tbl, tbl, sizeof(tbl)).wait();
	g_dev.lib_ready = true;
}

/* Work-group size for the cooperative kernels.

   It cannot be the flat kernel's 891.  The cooperative kernel uses 80
   registers per thread (cuobjdump -res-usage), and 891 * 80 = 71,280 exceeds
   an SM's 65,536-register file, so the launch fails -- silently, with the
   output buffers left as the driver zeroed them.  Measured on the 4090:
   64, 128, 256 and 512 are all bit-correct, 891 and 1024 produce nothing.
   With the matrix in local memory the kernel uses 58 registers, so all of
   64..1024 fit and all are correct (measured after that change: every size
   produces the same PDB).  Before it, 80 registers made 891 and 1024 fail
   silently, and 800 produced wrong results.  The default below is the sweep's
   winner in docs/stage3a.md, not the flat kernel's number. */
static int coop_wg(void)
{
	if (g_dev.coop_wg == 0) {
		const char *e = getenv("ADCP_COOP_WG");
		int v = e ? atoi(e) : 0;
		if (v < 32)
			v = 256;
		if (v > 1024)
			v = 1024;
		g_dev.coop_wg = v;
	}
	return g_dev.coop_wg;
}

/* The cooperative path is OFF by default, because it is measurably slower:
   1044 steps/s against the flat two-kernel path's 1441 on 3NJG over 20,000
   steps, bit-identical output (docs/stage3a.md).  ADCP_COOP=1 turns it on, so
   one binary can be compared run for run, and so the piece that a chain
   resident on the device needs (a work group that can hold coordsSet across
   residues) is in the tree and tested rather than sketched.  It is the only
   shape that can carry a chain, and its cost is what stage 3b has to beat. */
static int coop_enabled(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ADCP_COOP");
		on = (e != NULL && atoi(e) != 0) ? 1 : 0;
	}
	return on;
}

/* ADCP_CLASH_F32=1 tests for a clash in fp32 where fp32 can decide it, with
   the fp64 fallback that keeps the decision identical (clash_scan_f32()).
   Off by default: it is worth 32% on a card whose fp64 runs at 1/64 rate
   (RTX 4090) and costs 44% on one where fp64 is half rate (Titan V), and the
   default must not assume which card it is on. */
static int clash_f32_on(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ADCP_CLASH_F32");
		on = (e != NULL && atoi(e) != 0) ? 1 : 0;
	}
	return on;
}

/* Whether sycl_score_rotamers_coop() will run.  The caller has to know before
   it draws the perturbations, because a draw followed by a fallback would move
   the engine's random stream and change the trajectory -- the exact failure the
   whole host-side-draws design exists to prevent.  Must stay in step with the
   guards at the top of sycl_score_rotamers_coop(). */
int sycl_score_rotamers_coop_ready(int nbRot, int nbAtoms)
{
	if (!coop_enabled() || !g_dev.maps_ready)
		return 0;
	if (nbRot <= 0 || nbAtoms <= 0)
		return 0;
	if (nbRot > ADCP_MAX_ROT || nbRot * nbAtoms > ADCP_MAX_PAIRS)
		return 0;
	return 1;
}

/* One cooperative launch for a whole residue: every perturbation, the
   transform, the search and the winner, in one work group.  The draws are made
   on the host in the order the flat path makes them, so the engine's rand()
   stream is untouched.  Returns 1 if the residue was scored. */
int sycl_score_rotamers_coop(int nbRot, int nbAtoms, const double *coords,
			     const int *atypes, const double *charges,
			     AA *a, int numRand, const double *setCoords, int ind,
			     const double *rnd, int useClash, double *best_out,
			     float *tc_all, float *score_all, float *ctr_all)
{
	if (!coop_enabled())
		return 0;
	if (!g_dev.maps_ready || nbRot <= 0 || nbAtoms <= 0)
		return 0;
	if (nbRot > ADCP_MAX_ROT || nbRot * nbAtoms > ADCP_MAX_PAIRS)
		return 0;

	sycl::queue &q = dev_queue();
	using clk = std::chrono::steady_clock;
	auto t0 = clk::now();

	if (!g_dev.lib_ready)
		libs_init(q);

	const int np = nbRot * nbAtoms;
	const size_t n_dbl = (size_t)np * 3;
	const size_t n_at = (size_t)nbAtoms;
	const size_t n_set = (size_t)(ind > 0 ? ind : 1);
	const int ndraw = 3 * (numRand - 1);
	const int WI = coop_wg();
	const int clash_f32 = clash_f32_on();

	ensure(g_dev.aa_in, g_dev.cap_aa_in, 1, "aa");
	ensure(g_dev.d_coords1, g_dev.cap_d_coords1, n_dbl, "coords1");
	ensure(g_dev.d_atypes1, g_dev.cap_d_atypes1, n_at, "atypes1");
	ensure(g_dev.d_charges1, g_dev.cap_d_charges1, n_at, "charges1");
	ensure(g_dev.d_set1, g_dev.cap_d_set1, n_set, "set1");
	ensure(g_dev.d_rnd1, g_dev.cap_d_rnd1, (size_t)(ndraw > 0 ? ndraw : 1), "rnd1");
	ensure(g_dev.d_out1, g_dev.cap_d_out1, 2, "out1");

	if (tc_all != NULL && score_all != NULL && ctr_all != NULL) {
		ensure(g_dev.d_tcall, g_dev.cap_d_tcall, n_dbl * (size_t)numRand, "tcall");
		ensure(g_dev.d_scall, g_dev.cap_d_scall, (size_t)nbRot * (size_t)numRand, "scall");
		ensure(g_dev.d_ctall, g_dev.cap_d_ctall, (size_t)nbRot * 3, "ctall");
	}
	q.memcpy(g_dev.aa_in, a, sizeof(AA));
	q.memcpy(g_dev.d_coords1, coords, n_dbl * sizeof(double));
	q.memcpy(g_dev.d_atypes1, atypes, n_at * sizeof(int));
	q.memcpy(g_dev.d_charges1, charges, n_at * sizeof(double));
	if (ind > 0)
		q.memcpy(g_dev.d_set1, setCoords, n_set * sizeof(double));
	if (ndraw > 0)
		q.memcpy(g_dev.d_rnd1, rnd, (size_t)ndraw * sizeof(double));

	auto t1 = clk::now();

	struct map_state grid = g_dev.grid;
	AA *d_aa = g_dev.aa_in;
	double *d_coords = g_dev.d_coords1;
	int *d_atypes = g_dev.d_atypes1;
	double *d_charges = g_dev.d_charges1;
	double *d_set = g_dev.d_set1;
	double *d_rnd = g_dev.d_rnd1;
	double *d_out = g_dev.d_out1;
	float *d_tcall = tc_all ? g_dev.d_tcall : NULL;
	float *d_scall = score_all ? g_dev.d_scall : NULL;
	float *d_ctall = ctr_all ? g_dev.d_ctall : NULL;
	const int dump = (tc_all != NULL && score_all != NULL && ctr_all != NULL);

	q.submit([&](sycl::handler &cgh) {
		sycl::local_accessor<float, 1> L_tc(sycl::range<1>((size_t)np * 3), cgh);
		sycl::local_accessor<float, 1> L_clash(sycl::range<1>((size_t)np), cgh);
		sycl::local_accessor<float, 1> L_ge(sycl::range<1>((size_t)np), cgh);
		sycl::local_accessor<float, 1> L_score(sycl::range<1>((size_t)nbRot), cgh);
		sycl::local_accessor<float, 1> L_ctr(sycl::range<1>((size_t)nbRot * 3), cgh);
		sycl::local_accessor<float, 1> L_mat(sycl::range<1>(12), cgh);

		cgh.parallel_for(sycl::nd_range<1>((size_t)WI, (size_t)WI), [=](sycl::nd_item<1> it) {
			const sycl::group<1> grp = it.get_group();
			const int lid = (int)it.get_local_linear_id();
			const int WG = (int)it.get_local_range(0);
			CoopBuf B = {&L_tc[0], &L_clash[0], &L_ge[0], &L_score[0], &L_ctr[0]};
			double bestScore = 99999.0;
			int bestRot = -1;

			for (int pertInd = 0; pertInd < numRand; pertInd++) {
				const double *r = (pertInd == 0) ? NULL : (d_rnd + 3 * (pertInd - 1));

				if (lid == 0) {
					float m[12];

					if (useClash)
						coop_mat_noclash(d_aa, r, m);
					else
						coop_mat_plain(d_aa, r, m);
					for (int k = 0; k < 12; k++)
						L_mat[k] = m[k];
				}
				sycl::group_barrier(grp);
				coop_pass(it, grp, B, nbRot, nbAtoms, d_coords, d_atypes, d_charges,
					  &L_mat[0], d_set, ind, useClash, clash_f32, &grid);
				if (lid == 0) {
					for (int i = 0; i < nbRot; i++) {
						float sc = B.score[i];
						if ((double)sc < bestScore) {
							bestScore = (double)sc;
							bestRot = i;
						}
					}
					d_out[0] = bestScore;
				}
				if (dump) {
					for (int p = lid; p < np; p += WG) {
						d_tcall[(size_t)pertInd * n_dbl + p * 3 + 0] = B.tc[p * 3 + 0];
						d_tcall[(size_t)pertInd * n_dbl + p * 3 + 1] = B.tc[p * 3 + 1];
						d_tcall[(size_t)pertInd * n_dbl + p * 3 + 2] = B.tc[p * 3 + 2];
						d_scall[(size_t)pertInd * nbRot + p / nbAtoms] = B.score[p / nbAtoms];
					}
					for (int i = lid; i < nbRot; i += WG) {
						d_ctall[i * 3 + 0] = B.ctr[i * 3 + 0];
						d_ctall[i * 3 + 1] = B.ctr[i * 3 + 1];
						d_ctall[i * 3 + 2] = B.ctr[i * 3 + 2];
					}
					sycl::group_barrier(grp);
				}
			}
			/* the winner's transform is the last perturbation's, exactly as
			   the host's tc[] array is left by the flat path */
			if (lid == 0) {
				if (bestRot >= 0)
					d_aa->SCRot = bestRot;
				if (bestScore <= 90000.0 && bestRot >= 0)
					coop_set_gamma(d_aa, B, nbAtoms, bestRot, !useClash);
				d_out[1] = (double)bestRot;
			}
		});
	}).wait();

	auto t2 = clk::now();

	{
		AA got;
		double out[2];
		q.memcpy(&got, g_dev.aa_in, sizeof(AA));
		q.memcpy(out, g_dev.d_out1, sizeof(out));
		q.wait();
		/* the host path writes these three fields; everything else in the
		   struct is untouched by either */
		a->SCRot = got.SCRot;
		a->g[0] = got.g[0]; a->g[1] = got.g[1]; a->g[2] = got.g[2];
		a->g2[0] = got.g2[0]; a->g2[1] = got.g2[1]; a->g2[2] = got.g2[2];
		*best_out = out[0];
		g_dev.coop_calls++;
		g_dev.coop_pairs += (long)np * numRand;
		if (tc_all) {
			q.memcpy(tc_all, g_dev.d_tcall, n_dbl * (size_t)numRand * sizeof(float));
			q.memcpy(score_all, g_dev.d_scall, (size_t)nbRot * (size_t)numRand * sizeof(float));
			q.memcpy(ctr_all, g_dev.d_ctall, (size_t)nbRot * 3 * sizeof(float));
			q.wait();
		}
	}

	auto t3 = clk::now();
	g_dev.ms_copy += std::chrono::duration<double, std::milli>(t1 - t0).count();
	g_dev.ms_copy += std::chrono::duration<double, std::milli>(t3 - t2).count();
	g_dev.ms_kernel += std::chrono::duration<double, std::milli>(t2 - t1).count();
	return 1;
}

void sycl_report(void)
{
	if (!g_dev.q)
		return;
	fprintf(stderr, "SYCL report: %ld calls, kernel %.1f s, data movement %.1f s, %ld cooperative launches (%ld pairs)\n",
		g_dev.calls, g_dev.ms_kernel / 1000.0, g_dev.ms_copy / 1000.0,
		g_dev.coop_calls, g_dev.coop_pairs);
}

#endif /* USE_SYCL */
