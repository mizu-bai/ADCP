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

/* energy_device.h aliases the eighteen library names to the device-resident
   table under ADCP_DEVICE; sycl_libs_init() below names the host arrays to
   upload them, so the aliases have to come off here. */
#undef ARG
#undef ASN
#undef ASP
#undef CYS
#undef GLN
#undef GLU
#undef HIS
#undef ILE
#undef LEU
#undef LYS
#undef MET
#undef PHE
#undef PRO
#undef SER
#undef THR
#undef TRP
#undef TYR
#undef VAL

/* Phase A1's RNG buffer.  energy_device.h declares these two under ADCP_DEVICE
   and ADCP_RAND's device branch reads them; the host fills the buffer with the
   rand() sequence the host engine would take, in order, and the kernel consumes
   it (docs/device-resident-loop.md, "The RNG buffer, concretely").  The kernel
   and the host-side fill do not exist yet -- this is where their storage lives,
   and until then the definitions only make the device translation unit link. */
unsigned *g_randbuf = nullptr;
/* Zero-stack scratchpad (see energy_device.h): handed to the kernel, which
   publishes it through these device globals; the per-call temporaries take
   fixed offsets.  malloc_device, not shared -- the host never touches it. */
double *adcp_scratch_f64 = nullptr;
float *adcp_scratch_f32 = nullptr;
/* The cursor is a pointer for the same reason the buffer is: it has to be in
   shared memory, where the kernel can advance it and the host can read how far
   it got.  A plain global would be a device global, as g_map_dev is, and the
   launcher would never see the count -- which it needs to restore the host
   rand() stream to the position the loop left it at. */
unsigned *g_randidx = nullptr;
/* The buffer's length, in shared memory too: the draw checks it, and the
   launcher reads the final cursor to tell a complete run from a truncated one. */
unsigned *g_randcap = nullptr;

/* The same three pointers, on the *host* side.  The three globals above are
   device globals: a namespace-scope variable in device code lives on the
   device, and the host writing it does nothing the kernel can see.  (g_map_dev
   works only because a *kernel* fills it.)  So the launcher keeps the host
   values here and the kernel is handed them as arguments and assigns them to
   the globals at its start.  Without this the first adcp_rand() dereferenced a
   null cursor and the kernel died before its first draw -- rng taken 0, every
   post-loop diagnostic still at its sentinel. */
static unsigned *g_rng_buf_h = nullptr;
static unsigned *g_rng_cursor_h = nullptr;
static unsigned *g_rng_cap_h = nullptr;


#ifdef ADCP_DEVICE
/* Defined here rather than in energy.c: this is the translation unit the device
   pass compiles, and a kernel cannot reach another unit's globals on this
   target (see the SYCL_EXTERNAL note in docs/device-chain.h). */
struct map_state g_map_dev;
/* The rotamer libraries, as energy_device.h's ADCP_LIB() reads them on the
   device: device pointers, published once by adcp_libs_publish().  The 26 is
   ADCP_LIB_N, spelled out because that define lives further down this file. */
struct adcp_lib_view adcp_lib_dev[26];
/* A1's checkpoint cell: device global, set by the kernel from a shared int the
   launcher can read even when the kernel never returns. */
volatile int *adcp_ckpt = nullptr;
volatile int *adcp_nan = nullptr;
volatile double *adcp_val = nullptr;
volatile double *adcp_snap = nullptr;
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
#ifdef ADCP_F32_LIBS
	const float *coords_f;	/* A2-M3 lever 1: fp32 mirror for the device
				   scorers' transform loop */
#endif
};

#define ADCP_LIB_N 26
#define ADCP_LIB_IDX(c) ((c) - 'A')

/* Host mirror of g_shared.lib_tbl.  It holds the *device* pointers, which is what
   lets the flat path use the resident library without reading device memory. */
static AdcpLib g_lib_host[ADCP_LIB_N];
static int g_lib_host_n = 0;
/* How often the flat path used a resident library, and how many bytes the
   per-call transfers actually moved: the measured answer to "did it help". */
static long g_lib_hits = 0, g_lib_misses = 0, g_bytes_in = 0, g_bytes_out = 0;

/* The *host* addresses the table was built from, for recognising a call.
   g_lib_host holds the device pointers and must not be compared against them:
   doing exactly that is why the first attempt at this never took the branch. */
static const double *g_lib_key_coords[ADCP_LIB_N];
static const int *g_lib_key_atypes[ADCP_LIB_N];
static const double *g_lib_key_charges[ADCP_LIB_N];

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

/* The once-only device setup is built lazily, and K replicas would race to
   build it: two threads would each allocate a library table and both write
   the shared pointer, leaving a torn table for everyone.  A mutex rather
   than a forward-declared helper, because AdaptiveCpp compiles this file
   twice and rejects a repeated static declaration as ambiguous. */
#include <mutex>
static std::mutex g_dev_init_mutex;

struct DevState {
	sycl::queue *q = nullptr;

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
	long chain_calls = 0;	/* ADenergyNoClash calls answered by one launch */

	/* --- cooperative path ------------------------------------------- */
	int coop_wg = 0;		/* work-group size, 0 = unset */
	AA *aa_in = nullptr; size_t cap_aa_in = 0;
	double *d_coords1 = nullptr; size_t cap_d_coords1 = 0;
	int *d_atypes1 = nullptr; size_t cap_d_atypes1 = 0;
	double *d_charges1 = nullptr; size_t cap_d_charges1 = 0;
	double *d_set1 = nullptr; size_t cap_d_set1 = 0;
	double *d_rnd1 = nullptr; size_t cap_d_rnd1 = 0;

	/* chain kernel (stage 3): the whole ADenergyNoClash in one launch */
	AA *d_aa_base = nullptr; size_t cap_aa_base = 0;
	AA *d_aa_temp = nullptr; size_t cap_aa_temp = 0;
	double *d_ade = nullptr; size_t cap_ade = 0;
	double *d_rnd_c = nullptr; size_t cap_rnd_c = 0;
	double *d_out1 = nullptr; size_t cap_d_out1 = 0;
	float *d_tcall = nullptr; size_t cap_d_tcall = 0;
	float *d_scall = nullptr; size_t cap_d_scall = 0;
	float *d_ctall = nullptr; size_t cap_d_ctall = 0;
};

/* Written once, at upload time, and read by every call: the nine grid maps
   live in file-scope statics, and this is the metadata that goes with them.
   With K replicas in one process these must be shared -- a second copy would
   mean a second 17 MB of device memory for no reason -- while everything else
   in DevState is per-call scratch and becomes thread-local below. */
struct DevShared {
	struct map_state grid{};
	bool maps_ready = false;
	AdcpLib *lib_tbl = nullptr;
	bool lib_ready = false;
	int clash_f32 = -1;		/* measured once, see probe_clash_f32() */
};

static DevShared g_shared;

/* Per-thread: the queue (SYCL forbids concurrent use of one queue), every
   staging buffer a call writes, and the accounting counters. */
static __thread DevState g_dev;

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
		/* g_dev is thread-local, so there is no race on the pointer itself;
		   the lock is for AdaptiveCpp's runtime, which is not ready to have
		   K threads create queues at the same moment -- that segfaulted. */
		std::lock_guard<std::mutex> lk(g_dev_init_mutex);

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

void sycl_maps_upload(adcp_map_t **maps, int NX, int NY, int NZ,
		      double centerX, double centerY, double centerZ, double spacing)
{
	sycl::queue &q = dev_queue();
	size_t n = (size_t)NX * NY * NZ;

	g_shared.grid.NX = NX; g_shared.grid.NY = NY; g_shared.grid.NZ = NZ;
	g_shared.grid.centerX = centerX; g_shared.grid.centerY = centerY;
	g_shared.grid.centerZ = centerZ; g_shared.grid.spacing = spacing;
	g_shared.grid.gridHalfX = (NX - 1) / 2;
	g_shared.grid.gridHalfY = (NY - 1) / 2;
	g_shared.grid.gridHalfZ = (NZ - 1) / 2;
	g_shared.grid.planeXY = NX * NY;
	g_shared.grid.gridTotal = NX * NY * NZ;
	g_shared.grid.gridMaxX = NX - 1;
	g_shared.grid.gridMaxY = NY - 1;
	g_shared.grid.gridMaxZ = NZ - 1;
	for (int t = 0; t < 9; t++) {
		adcp_map_t *d = sycl::malloc_device<adcp_map_t>(n, q);
		if (!d) { fprintf(stderr, "SYCL: cannot allocate grid map %d\n", t); exit(1); }
		q.memcpy(d, maps[t], n * sizeof(adcp_map_t));
		g_shared.grid.gridmapvalues[t] = d;
	}
	q.wait();
	/* Publish the map state to the device before anything reads it. */
	{
		struct map_state ms = g_shared.grid;
		q.single_task([ms]() { g_map_dev = ms; }).wait();
	}
	g_shared.maps_ready = true;
	fprintf(stderr, "SYCL: %d grid maps resident on device (%.1f MB)\n",
		9, 9.0 * n * sizeof(double) / (1024 * 1024));
}

/* See sycl_score.h.  32400 doubles per table is ramaprob_initialise()'s size. */
void sycl_rama_upload(const double *ramaprob, const double *alaprob, const double *glyprob,
		      int transPtsCount, const double *Xpts, const double *Ypts, const double *Zpts)
{
	sycl::queue &q = dev_queue();
	double *dr, *da, *dg, *dx = nullptr, *dy = nullptr, *dz = nullptr;

	/* No maps_ready requirement: main() calls ramaprob_initialise() before
	   AD_init(), and AD_init() is what calls sycl_maps_upload() -- so the
	   usual order is rama first.  The fields are set in g_shared.grid either
	   way, and the map upload's publish carries them when it runs; if the maps
	   are already up, this publishes them itself. */
	dr = sycl::malloc_device<double>(32400, q);
	da = sycl::malloc_device<double>(32400, q);
	dg = sycl::malloc_device<double>(32400, q);
	if (!dr || !da || !dg) {
		fprintf(stderr, "SYCL: cannot allocate the rama tables\n");
		return;
	}
	q.memcpy(dr, ramaprob, 32400 * sizeof(double));
	q.memcpy(da, alaprob, 32400 * sizeof(double));
	q.memcpy(dg, glyprob, 32400 * sizeof(double));
	g_shared.grid.ramaprob = dr;
	g_shared.grid.alaprob = da;
	g_shared.grid.glyprob = dg;

	if (transPtsCount > 0 && Xpts != nullptr && Ypts != nullptr && Zpts != nullptr) {
		dx = sycl::malloc_device<double>((size_t)transPtsCount, q);
		dy = sycl::malloc_device<double>((size_t)transPtsCount, q);
		dz = sycl::malloc_device<double>((size_t)transPtsCount, q);
		if (dx && dy && dz) {
			q.memcpy(dx, Xpts, (size_t)transPtsCount * sizeof(double));
			q.memcpy(dy, Ypts, (size_t)transPtsCount * sizeof(double));
			q.memcpy(dz, Zpts, (size_t)transPtsCount * sizeof(double));
			g_shared.grid.Xpts = dx;
			g_shared.grid.Ypts = dy;
			g_shared.grid.Zpts = dz;
			g_shared.grid.transPtsCount = transPtsCount;
		} else {
			fprintf(stderr, "SYCL: cannot allocate the transpoint list\n");
		}
	}
	q.wait();
	if (g_shared.maps_ready) {
		struct map_state ms = g_shared.grid;
		q.single_task([ms]() { g_map_dev = ms; }).wait();
	}
	fprintf(stderr, "SYCL: rama tables resident (32400 x 3 doubles) and %d transpoints%s\n",
		g_shared.grid.transPtsCount, g_shared.maps_ready ? "" : " (published with the maps)");
}

void sycl_score_rotamers(int nbRot, int nbAtoms,
			 const double *coords, const int *atypes, const double *charges,
			 const float mat[3][4], const double *setCoords, int ind,
			 float *tc_out, float *score_out, float *center_out,
			 int lib_idx)
{
	if (!g_shared.maps_ready)
		return;

	sycl::queue &q = dev_queue();

	/* The library table is built lazily by whoever needs it first; the flat
	   path needs it too now.  Without this the branch below never fires --
	   which is exactly what the instrumentation reported the first time. */
	{
		std::lock_guard<std::mutex> lk(g_dev_init_mutex);

		{
			std::lock_guard<std::mutex> lk(g_dev_init_mutex);

			if (!g_shared.lib_ready)
				sycl_libs_init();
		}
	}

	/* If the caller hands us a library the device already has, use the
	   resident copy and send only what really changes per call: setCoords.
	   Anything unrecognised falls back to the old upload path. */
	if (lib_idx >= 0 && lib_idx < ADCP_LIB_N && g_shared.lib_ready &&
	    g_lib_host[lib_idx].nbRot == nbRot && g_lib_host[lib_idx].nbAtoms == nbAtoms) {
		coords	= g_lib_host[lib_idx].coords;
		atypes	= g_lib_host[lib_idx].atypes;
		charges = g_lib_host[lib_idx].charges;
	} else {
		lib_idx = -1;
	}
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

	if (lib_idx >= 0) {
		g_lib_hits++;
		g_bytes_in += (long)(n_set * sizeof(double));
		/* one submission, setCoords only.  pk_in still has to be allocated
		   (and sized): a process whose very first call uses a resident
		   library would otherwise memcpy into a null pointer. */
		ensure(g_dev.pk_in, g_dev.cap_pk_in, n_set ? n_set : 1, "pk_in");
		if (h_stage_in_cap < n_set) {
			free(h_stage_in);
			h_stage_in	 = (double *)malloc((n_set ? n_set : 1) * sizeof(double));
			h_stage_in_cap	 = n_set;
		}
		if (ind > 0)	/* as the old path: nothing to send when ind == 0 */
			for (size_t z = 0; z < n_set; z++)
				h_stage_in[z] = setCoords[z];
		if (ind > 0)
			q.memcpy(g_dev.pk_in, h_stage_in, n_set * sizeof(double));
	} else {
		g_lib_misses++;
		g_bytes_in += (long)((n_pk + n_at) * sizeof(double));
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
	}

	struct map_state grid = g_shared.grid;
	/* pk_out ensured up front: the kernel writes into it. */
	const size_t o_tc = (size_t)nbRot * nbAtoms * 3;
	const size_t o_sc = (size_t)nbRot;
	const size_t o_ct = (size_t)nbRot * 3;
	const size_t o_all = o_tc + o_sc + o_ct;

	ensure(g_dev.pk_out, g_dev.cap_pk_out, o_all, "pk_out");

	/* const: with a resident library these are its arrays, which the kernel
	   only reads (the results go to pk_out) */
	const double *d_coords = g_dev.pk_in;
	const int *d_atypes = g_dev.atypes;
	const double *d_charges = g_dev.pk_in + off_chg;
	double *d_set = g_dev.pk_in + off_set;
	if (lib_idx >= 0) {
		/* the resident library, and setCoords now starts at the buffer head */
		d_coords  = g_lib_host[lib_idx].coords;
		d_atypes  = g_lib_host[lib_idx].atypes;
		d_charges = g_lib_host[lib_idx].charges;
		d_set	  = g_dev.pk_in;
	}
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

	/* setCoords is read by *every* work item of the clash scan, so the same
	   ind doubles are pulled from L2 once per work item: 891 of them here.
	   Load the block's copy into shared memory instead.  (The idea is
	   GROMACS' StaticLocalStorage shim; only the local_accessor half is
	   needed because every kernel in this file now uses a handler.)

	   The cooperative load and its barrier must precede the guard below: a
	   barrier after a divergent return is undefined. */
	q.submit([&](sycl::handler &cgh) {
		sycl::local_accessor<double, 1> l_set(sycl::range<1>(n_set ? n_set : 1), cgh);
		cgh.parallel_for(sycl::nd_range<1>(((size_t)nbRot * nbAtoms + 32 - 1) / 32 * 32, 32),
				 [=](sycl::nd_item<1> it) {
			const int lsize = (int)it.get_local_range(0);
			const int lid   = (int)it.get_local_id(0);
			double *L	    = &l_set[0];
			for (int z = lid; z < ind; z += lsize)
				L[z] = d_set[z];
			sycl::group_barrier(it.get_group());

			/* one warp per group: 891 work items over 28 groups instead of
			   one group of 891 on a single SM.  1.17x measured. */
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
				if (clash_scan(t[0], t[1], t[2], L, ind))
					cl = 6.5f;
			}
			d_clash[(size_t)i * n_atoms_i + j] = cl;
			d_ge[(size_t)i * n_atoms_i + j] =
				(float)gridenergy_core(&grid, t[0], t[1], t[2], d_atypes[j], d_charges[j]);
		});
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
	g_bytes_out += (long)(o_all * sizeof(float));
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

/* PRO does not go through scoreSideChainNoClash: the engine scores it with
   scoreSideChain(), which runs on the HOST even in the SYCL build, and whose
   arithmetic is not the flat kernel's.  There, score is a float and each atom
   contributes a full double from gridenergy():
       score = (float)((double)score + gridenergy(...))
   while the flat kernel stages gridenergy as a float first.  The two round
   differently, which is why residue 7 of 3NJG (a proline) differed in the last
   digit while every other residue matched.  This pass reproduces the host's
   order and types; the library is 2x2, so doing it per rotamer rather than per
   pair costs nothing. */
template <typename Grp>
static inline void coop_pass_plain(sycl::nd_item<1> it, const Grp &grp, const CoopBuf &B,
				   int nbRot, int nbAtoms,
				   const double *coords, const int *atypes, const double *charges,
				   const float *lmat, const struct map_state *gmp)
{
	const int WG  = (int)it.get_local_range(0);
	const int lid = (int)it.get_local_linear_id();
	const float *mat = lmat;

	for (int i = lid; i < nbRot; i += WG) {
		float score = 0.0f;
		float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;

		for (int j = 0; j < nbAtoms; j++) {
			const double *c = coords + ((size_t)i * nbAtoms + j) * 3;
			float *t = B.tc + ((size_t)i * nbAtoms + j) * 3;

			t[0] = mat[0] * c[0] + mat[1] * c[1] + mat[2] * c[2] + mat[3];
			t[1] = mat[4] * c[0] + mat[5] * c[1] + mat[6] * c[2] + mat[7];
			t[2] = mat[8] * c[0] + mat[9] * c[1] + mat[10] * c[2] + mat[11];
			if (atypes[j] != 3) {
				c0 += t[0];
				c1 += t[1];
				c2 += t[2];
			}
			score = (float)((double)score +
					gridenergy_core(gmp, t[0], t[1], t[2], atypes[j], charges[j]));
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
	/* A1: the gamma writer -- float tc entries promoted into the double atom.
	   A single non-finite float here lands in the chain mirror and poisons the
	   energy matrix on the next evaluation.  First non-finite is printed. */
#ifndef ADCP_DEVICE
	for (int z = 0; z < nbAtoms * 3; z++) {
		const float *t = B.tc + z;
		unsigned u;
		__builtin_memcpy(&u, t, sizeof u);
		if ((u & 0x7f800000u) == 0x7f800000u) {
			fprintf(stderr,
				"COOPGAMMA non-finite float: rot=%d atom=%d comp=%d bits=0x%08x id=%c num=%d nbAtoms=%d\n",
				rot, z / 3, z % 3, u,
				a->id >= 32 && a->id < 127 ? a->id : '?', a->num, nbAtoms);
			break;
		}
	}
#endif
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

static int g_lib_sz[ADCP_LIB_N][2];	/* nbRot, nbAtoms per letter, for sizing */

void sycl_libs_init(void)
{
	sycl::queue &q = dev_queue();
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
#ifdef ADCP_F32_LIBS
		float *fc = sycl::malloc_device<float>(nc, q);
		static float fbuf[ADCP_MAX_LIB_ROT * ADCP_MAX_LIB_ATOMS * 3];
#endif
		int k = ADCP_LIB_IDX(src[i].aa);

#ifdef ADCP_F32_LIBS
		if (!dc || !da || !dq || !fc) {
#else
		if (!dc || !da || !dq) {
#endif
			fprintf(stderr, "SYCL: cannot allocate rotamer library %c\n", src[i].aa);
			exit(1);
		}
		q.memcpy(dc, src[i].coords, nc * sizeof(double));
		q.memcpy(da, src[i].atypes, (size_t)src[i].nbAtoms * sizeof(int));
		q.memcpy(dq, src[i].charges, (size_t)src[i].nbAtoms * sizeof(double));
#ifdef ADCP_F32_LIBS
		{
			double mx = 0.0;
			for (size_t z = 0; z < nc; z++) {
				fbuf[z] = (float)src[i].coords[z];
				double aq = src[i].coords[z] >= 0 ? src[i].coords[z] : -src[i].coords[z];
				if (aq > mx)
					mx = aq;
			}
			q.memcpy(fc, fbuf, nc * sizeof(float));
			fprintf(stderr, "SYCL: fp32 library %c: %zu values, max |coord| %.6f (fp32 err ~%.2e)\n",
				src[i].aa, nc, mx, mx * 6e-8);
		}
#endif
		tbl[k].nbRot = src[i].nbRot;
		tbl[k].nbAtoms = src[i].nbAtoms;
		g_lib_sz[k][0] = src[i].nbRot;
		g_lib_sz[k][1] = src[i].nbAtoms;
		tbl[k].coords = dc;
		tbl[k].atypes = da;
		tbl[k].charges = dq;
#ifdef ADCP_F32_LIBS
		tbl[k].coords_f = fc;
#endif
		g_lib_key_coords[k]  = src[i].coords;
		g_lib_key_atypes[k]  = src[i].atypes;
		g_lib_key_charges[k] = src[i].charges;
	}
	memcpy(g_lib_host, tbl, sizeof(tbl));
	g_lib_host_n = n;
	g_shared.lib_tbl = sycl::malloc_device<AdcpLib>(ADCP_LIB_N, q);
	q.memcpy(g_shared.lib_tbl, tbl, sizeof(tbl)).wait();
	g_shared.lib_ready = true;
}

/* Publish the rotamer libraries as the table energy_device.h's ADCP_LIB()
   reads.  g_lib_host already holds the *device* pointers sycl_libs_init()
   uploaded, so this is a 1 KB copy into a device global -- the same shape as
   g_map_dev, and for the same reason: a kernel cannot reach the host's
   canonicalAA.h arrays, and the machinery needs the libraries by name. */
void adcp_libs_publish(void)
{
	struct adcp_lib_view h[ADCP_LIB_N];
	struct adcp_lib_view *stage;
	sycl::queue &q = dev_queue();
	int i;

	if (!g_shared.lib_ready)
		sycl_libs_init();

	memset(h, 0, sizeof(h));
	for (i = 0; i < ADCP_LIB_N; i++) {
		h[i].nbRot = g_lib_host[i].nbRot;
		h[i].nbAtoms = g_lib_host[i].nbAtoms;
		h[i].atypes = const_cast<int *>(g_lib_host[i].atypes);
		h[i].charges = const_cast<double *>(g_lib_host[i].charges);
		h[i].coords = const_cast<double *>(g_lib_host[i].coords);
#ifdef ADCP_F32_LIBS
		h[i].coords_f = g_lib_host[i].coords_f;
#endif
	}
	stage = sycl::malloc_shared<struct adcp_lib_view>(ADCP_LIB_N, q);
	if (stage == nullptr) {
		fprintf(stderr, "SYCL: cannot stage the rotamer library table\n");
		return;
	}
	memcpy(stage, h, sizeof(h));
	q.single_task([=]() {
		for (int k = 0; k < ADCP_LIB_N; k++)
			adcp_lib_dev[k] = stage[k];
	}).wait();
	sycl::free(stage, q);
	fprintf(stderr, "SYCL: rotamer table published -- ILE nbRot %d nbAtoms %d coords %p\n",
		g_lib_host['I' - 'A'].nbRot, g_lib_host['I' - 'A'].nbAtoms,
		(void *)g_lib_host['I' - 'A'].coords);
}

int sycl_lib_index(const void *coords, const int *atypes, const double *charges)
{
	for (int k = 0; k < ADCP_LIB_N; k++) {
		if (g_lib_key_coords[k] == (const double *)coords &&
		    g_lib_key_atypes[k] == atypes &&
		    g_lib_key_charges[k] == charges)
			return k;
	}
	return -1;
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

/* Which clash scan to use is a property of the card -- fp32 is 32% faster on
   the 4090's 1/64-rate fp64 and 52% slower on the Titan V's 1/2-rate one -- so
   the device is asked rather than assumed.  Both scans are run once on a
   synthetic set of points and the faster one wins; that is a few milliseconds
   at startup and it is the actual work, not a proxy for it.  ADCP_CLASH_F32
   overrides the measurement (which is how the A/B in docs/stage3a.md was run).
   The margin is 10%: the measured difference is 32% one way and 52% the other,
   so noise cannot put it on the wrong side. */
#define CHAIN_PROBE_POINTS 64
#define CHAIN_PROBE_ITERS  4000
#define CHAIN_PROBE_WI     256

static int probe_clash_f32(sycl::queue &q)
{
	const char *e = getenv("ADCP_CLASH_F32");
	double *d_set;
	int *d_out;
	double h_set[3 * CHAIN_PROBE_POINTS];
	double t[2];
	int w, i;

	if (e != NULL)
		return atoi(e) != 0;

	for (i = 0; i < 3 * CHAIN_PROBE_POINTS; i++)
		h_set[i] = ((i * 37) % 23) * 0.1 - 1.1;	/* deterministic, spread */

	d_set = sycl::malloc_device<double>(3 * CHAIN_PROBE_POINTS, q);
	d_out = sycl::malloc_device<int>(CHAIN_PROBE_WI, q);
	if (!d_set || !d_out) {
		fprintf(stderr, "SYCL: cannot probe the clash path; using fp64\n");
		return 0;
	}
	q.memcpy(d_set, h_set, sizeof(h_set)).wait();

	for (w = 0; w < 2; w++) {
		double best = 0.0;

		for (int rep = 0; rep < 2; rep++) {	/* twice: first run pays setup */
			auto t0 = std::chrono::steady_clock::now();

			q.submit([&](sycl::handler &cgh) {
				cgh.parallel_for(sycl::nd_range<1>(CHAIN_PROBE_WI, CHAIN_PROBE_WI),
						 [=](sycl::nd_item<1> it) {
					const int lid = (int)it.get_local_linear_id();
					int hit = 0;
					double x = 0.11 * lid, y = 0.07 * lid, z = 0.13 * lid;

					for (int k = 0; k < CHAIN_PROBE_ITERS; k++) {
						x += 1e-3;
						y -= 1e-3;
						z += 5e-4;
						if (w == 0)
							hit += clash_scan_f32(x, y, z, d_set, 3 * CHAIN_PROBE_POINTS);
						else
							hit += clash_scan(x, y, z, d_set, 3 * CHAIN_PROBE_POINTS);
					}
					d_out[lid] = hit;
				});
			}).wait();

			auto t1 = std::chrono::steady_clock::now();
			double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

			if (rep == 0 || ms < best)
				best = ms;
		}
		t[w] = best;
	}
	sycl::free(d_set, q);
	sycl::free(d_out, q);

	fprintf(stderr, "SYCL: clash probe fp32 %.2f ms vs fp64 %.2f ms -> %s\n",
		t[0], t[1], (t[0] * 1.1 < t[1]) ? "fp32" : "fp64");
	return (t[0] * 1.1 < t[1]) ? 1 : 0;
}

static int clash_f32_on(void)
{
	std::lock_guard<std::mutex> lk(g_dev_init_mutex);

	if (g_shared.clash_f32 < 0)
		g_shared.clash_f32 = probe_clash_f32(dev_queue());
	return g_shared.clash_f32;
}

/* Whether sycl_score_rotamers_coop() will run.  The caller has to know before
   it draws the perturbations, because a draw followed by a fallback would move
   the engine's random stream and change the trajectory -- the exact failure the
   whole host-side-draws design exists to prevent.  Must stay in step with the
   guards at the top of sycl_score_rotamers_coop(). */
int sycl_score_rotamers_coop_ready(int nbRot, int nbAtoms)
{
	if (!coop_enabled() || !g_shared.maps_ready)
		return 0;
	(void)clash_f32_on();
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
	if (!g_shared.maps_ready || nbRot <= 0 || nbAtoms <= 0)
		return 0;
	if (nbRot > ADCP_MAX_ROT || nbRot * nbAtoms > ADCP_MAX_PAIRS)
		return 0;

	sycl::queue &q = dev_queue();
	using clk = std::chrono::steady_clock;
	auto t0 = clk::now();

	{
		std::lock_guard<std::mutex> lk(g_dev_init_mutex);

		if (!g_shared.lib_ready)
			sycl_libs_init();
	}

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

	struct map_state grid = g_shared.grid;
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

/* ==================== one launch per ADenergyNoClash ====================
 *
 * This is stage 3a's goal: the whole of ADenergyNoClash -- the coordsSet built
 * from the fixed residues, both directions, the six backbone grid energies per
 * residue, the side-chain search and the winner, and the forward/backward
 * choice at the end -- inside one work group and one launch.
 *
 * The residues are sequential by construction (residue j is scored against
 * coordsSet as residues 1..j-1 left it) and coordsSet is shared, which is what
 * pins the whole thing to one work group.  That is the cost this design pays
 * and docs/stage3a.md measures it: the stages themselves cost what they cost,
 * and only the launches and transfers are saved.
 *
 * The perturbations are drawn on the host, from rand(), in the same order the
 * host loop draws them, and passed in, so the engine's random stream cannot
 * move.  ADCP_CHAIN=1 turns it on.
 */
struct ChainArgs {
	AA *abase;		/* chain->aa -- written when atemp is NULL */
	AA *atemp;		/* chaint->aat, or NULL */
	const AdcpLib *lib;
	const double *rnd;
	double *ade;
	int NAA, start, end, mod, numRand, numDir, direction, use_side, clash_f32;
};

static int chain_on(void)
{
	static int on = -1;

	if (on < 0) {
		const char *e = getenv("ADCP_CHAIN");
		/* On by default on the device, and the reason is measured: the
		   flat path needs 11 submissions per step, the device dispatches
		   about 55,000 tiny launches a second however many processes share
		   it (mps_throughput.sh: the aggregate saturates at ~5,000 steps/s
		   from eight processes up), and the chain kernel needs 1.67.
		   ADCP_CHAIN=0 restores the old default. */
		on = (e != NULL && atoi(e) == 0) ? 0 : 1;
	}
	return on;
}

/* A and grid are taken BY VALUE.  Passed as references into the command group
   lambda the kernel saw zeroed arguments -- a NULL abase, so the first a->id
   faulted at address 0xd8 -- which is not a mistake the other kernels here can
   make, since they capture locals. */
static void chain_kernel(sycl::queue &q, ChainArgs A, struct map_state grid,
			 int WI, int np_max, int nr_max, int nm, int ncoord)
{
	q.submit([&](sycl::handler &cgh) {
		sycl::local_accessor<float, 1> L_tc(sycl::range<1>((size_t)np_max * 3), cgh);
		sycl::local_accessor<float, 1> L_clash(sycl::range<1>((size_t)np_max), cgh);
		sycl::local_accessor<float, 1> L_ge(sycl::range<1>((size_t)np_max), cgh);
		sycl::local_accessor<float, 1> L_score(sycl::range<1>((size_t)nr_max), cgh);
		sycl::local_accessor<float, 1> L_ctr(sycl::range<1>((size_t)nr_max * 3), cgh);
		sycl::local_accessor<float, 1> L_mat(sycl::range<1>(12), cgh);
		sycl::local_accessor<double, 1> L_coords(sycl::range<1>((size_t)ncoord), cgh);
		sycl::local_accessor<double, 1> L_en(sycl::range<1>((size_t)nm * 2), cgh);
		sycl::local_accessor<double, 1> L_ex(sycl::range<1>(6), cgh);
		sycl::local_accessor<int, 1> L_istate(sycl::range<1>(4), cgh);

		cgh.parallel_for(sycl::nd_range<1>((size_t)WI, (size_t)WI), [=](sycl::nd_item<1> it) {
			const sycl::group<1> grp = it.get_group();
			const int lid = (int)it.get_local_linear_id();
			const int endm = (A.end - 1) % (A.NAA - 1) + 1;
			CoopBuf B = {&L_tc[0], &L_clash[0], &L_ge[0], &L_score[0], &L_ctr[0]};
			double *L_enf = &L_en[0];
			double *L_enb = &L_en[nm];
			int drawi = 0;
			int m, j;

			/* ---- coordsSet for the residues that are not being moved ---- */
			if (lid == 0) {
				int i, k, ind = 0;

				for (k = 0; k < ncoord; k++)
					L_coords[k] = 9999.;
				for (i = 1; i <= A.NAA - 1; i++) {
					const AA *a = (A.atemp != NULL && indMoved(i, A.start, endm))
							      ? &A.atemp[i] : &A.abase[i];

					if (!indMoved(i, A.start, endm)) {
						if (a->id != 'G') {
							L_coords[ind++] = a->cb[0];
							L_coords[ind++] = a->cb[1];
							L_coords[ind++] = a->cb[2];
						}
						if (a->etc & G__) {
							L_coords[ind++] = a->g[0];
							L_coords[ind++] = a->g[1];
							L_coords[ind++] = a->g[2];
						}
						if (a->etc & G2_) {
							L_coords[ind++] = a->g2[0];
							L_coords[ind++] = a->g2[1];
							L_coords[ind++] = a->g2[2];
						}
					}
					L_coords[ind++] = a->ca[0];
					L_coords[ind++] = a->ca[1];
					L_coords[ind++] = a->ca[2];
					L_coords[ind++] = a->c[0];
					L_coords[ind++] = a->c[1];
					L_coords[ind++] = a->c[2];
					L_coords[ind++] = a->n[0];
					L_coords[ind++] = a->n[1];
					L_coords[ind++] = a->n[2];
					L_coords[ind++] = a->o[0];
					L_coords[ind++] = a->o[1];
					L_coords[ind++] = a->o[2];
				}
				L_istate[0] = ind;	/* notmovedind */
				L_istate[1] = ind;	/* ind, reset per direction */
				for (m = A.start; m <= A.end; m++) {
					L_enf[m - A.start] = 99999.0;
					L_enb[m - A.start] = 99999.0;
				}
				for (m = 0; m < 6; m++)
					L_ex[m] = 0.0;	/* exC..exH persist across residues */
			}
			sycl::group_barrier(grp);

			for (m = 0; m < A.numDir; m++) {
				if (lid == 0) {
					int ii;

					for (ii = L_istate[0]; ii < ncoord; ii++)
						L_coords[ii] = 9999.;
					L_istate[1] = L_istate[0];
				}
				sycl::group_barrier(grp);

				for (j = A.start; j <= A.end; j++) {
					const int i = ((A.mod == 1 && m == 0) || A.direction == 0)
							      ? j : A.end - j + A.start;
					const int ai = 1 + (i - 1) % (A.NAA - 1);
					/* The host scores chaint->aat when there is one and
					   chain->aa otherwise, and writes SCRot/g/g2 through the
					   same pointer -- which is what made passing the chaint
					   pointer (NULL here) to coop_set_gamma a fault at
					   offset 0xd8, the id field. */
					AA *ac = (A.atemp != NULL) ? &A.atemp[ai] : &A.abase[ai];
					double CCharge = 0.241, CaCharge = 0.186, NCharge = -0.346;
					double OCharge = -0.271, CbCharge = 0.050, HCharge = 0.163;
					double sideChainEnergy = 0.0;
					const AdcpLib *lib = NULL;
					int this_nr = 1;

					if (ac->id == 'G') {
						CaCharge = 0.218;
					} else if (ac->id == 'S') {
						CaCharge = 0.219;
						CbCharge = 0.199;
					} else if (ac->id == 'P') {
						CaCharge = 0.165;
						CbCharge = 0.034;
						NCharge = -0.29;
					} else if (ac->id == 'C') {
						CbCharge = 0.120;
					} else if (ac->id == 'T' || ac->id == 'D' || ac->id == 'N') {
						CbCharge = 0.146;
					}
					if (ac->num == 1) {
						NCharge = -0.06;
						HCharge = 0.275;
						CCharge = 0.21;
					}
					if (ac->num == A.NAA - 1) {
						OCharge = -0.65;
						CCharge = 0.21;
					}

					/* six backbone energies, one per work item, into the
					   state that persists across residues exactly as the
					   host's exC..exH do */
					if (lid == 0)
						L_ex[0] = gridenergy_core(&grid, ac->c[0], ac->c[1], ac->c[2], 0, CCharge);
					else if (lid == 1)
						L_ex[1] = gridenergy_core(&grid, ac->ca[0], ac->ca[1], ac->ca[2], 0, CaCharge);
					else if (lid == 2) {
						if (ac->id != 'P')
							L_ex[2] = gridenergy_core(&grid, ac->h[0], ac->h[1], ac->h[2], 3, HCharge);
					} else if (lid == 3)
						L_ex[3] = gridenergy_core(&grid, ac->n[0], ac->n[1], ac->n[2], 1, NCharge);
					else if (lid == 4)
						L_ex[4] = gridenergy_core(&grid, ac->o[0], ac->o[1], ac->o[2], 2, OCharge);
					else if (lid == 5) {
						if (ac->id != 'G')
							L_ex[5] = gridenergy_core(&grid, ac->cb[0], ac->cb[1], ac->cb[2], 0, CbCharge);
					}

					/* the residue's side chain */
					if (A.use_side) {
						const int li = ADCP_LIB_IDX(ac->id);

						if (ac->id != 'C' && li >= 0 && li < ADCP_LIB_N &&
						    A.lib[li].nbRot > 0) {
							lib = &A.lib[li];
							this_nr = (ac->id == 'P') ? 1 : A.numRand;
						}
					}
					if (lib != NULL) {
						const int nbRot = lib->nbRot, nbAtoms = lib->nbAtoms;
						const int plain = (ac->id == 'P');
						double bestScore = 99999.0;
						int bestRot = -1;

						for (int pertInd = 0; pertInd < this_nr; pertInd++) {
							/* drawi counts individual draws, three per
							   perturbation: the index is drawi + 3*(pertInd-1),
							   NOT three times that.  Multiplying again read
							   the wrong perturbation and past the buffer,
							   which is why mod=0 matched and mod=1 did not. */
							const double *r = (pertInd == 0)
								? NULL : (A.rnd + (drawi + 3 * (pertInd - 1)));

							if (lid == 0) {
								float mm[12];

								if (plain)
									coop_mat_plain(ac, r, mm);
								else
									coop_mat_noclash(ac, r, mm);
								for (int k = 0; k < 12; k++)
									L_mat[k] = mm[k];
							}
							sycl::group_barrier(grp);
							if (plain)
								coop_pass_plain(it, grp, B, nbRot, nbAtoms,
										lib->coords, lib->atypes,
										lib->charges, &L_mat[0], &grid);
							else
								coop_pass(it, grp, B, nbRot, nbAtoms, lib->coords,
									  lib->atypes, lib->charges, &L_mat[0],
									  &L_coords[0], L_istate[1], 1,
									  A.clash_f32, &grid);
							if (lid == 0) {
								for (int k = 0; k < nbRot; k++) {
									const float sc = B.score[k];

									if ((double)sc < bestScore) {
										bestScore = (double)sc;
										bestRot = k;
									}
								}
							}
						}
						drawi += 3 * (this_nr - 1);
						if (plain) {
							/* scoreSideChain(): no 10.0 substitution
							   and no > 90000 test at all */
							sideChainEnergy = bestScore;
							if (lid == 0 && bestRot >= 0) {
								ac->SCRot = bestRot;
								coop_set_gamma(ac, B, nbAtoms, bestRot, 1);
							}
						} else if (bestScore > 90000.0) {
							sideChainEnergy = 10.0;
						} else {
							sideChainEnergy = bestScore;
							if (lid == 0 && bestRot >= 0) {
								ac->SCRot = bestRot;
								coop_set_gamma(ac, B, nbAtoms, bestRot, 0);
							}
						}
					} else if (ac->id == 'C' && A.use_side) {
						if (lid == 0)
							sideChainEnergy = gridenergy_core(&grid, ac->g[0], ac->g[1],
											  ac->g[2], 4, -0.095);
					}

					/* item 0 assembles the residue and appends to coordsSet */
					sycl::group_barrier(grp);
					if (lid == 0) {
						double erg = L_ex[0] + L_ex[1] + L_ex[2] + L_ex[3] + L_ex[4] + L_ex[5];
						int ind = L_istate[1];

						erg += sideChainEnergy;
						erg = erg / 0.59219;
						if ((A.mod == 1 && m == 0) || A.direction == 0)
							L_enf[i - A.start] = erg;
						else
							L_enb[i - A.start] = erg;

						if (ac->id != 'G') {
							L_coords[ind++] = ac->cb[0];
							L_coords[ind++] = ac->cb[1];
							L_coords[ind++] = ac->cb[2];
						}
						if (ac->etc & G__) {
							L_coords[ind++] = ac->g[0];
							L_coords[ind++] = ac->g[1];
							L_coords[ind++] = ac->g[2];
						}
						if (ac->etc & G2_) {
							L_coords[ind++] = ac->g2[0];
							L_coords[ind++] = ac->g2[1];
							L_coords[ind++] = ac->g2[2];
						}
						L_istate[1] = ind;
					}
					sycl::group_barrier(grp);
				}
			}

			if (lid == 0) {
				double totE1 = 0.0, totE2 = 0.0;

				for (m = A.start; m <= A.end; m++) {
					totE1 += L_enf[m - A.start];
					totE2 += L_enb[m - A.start];
				}
				for (m = A.start; m <= A.end; m++)
					A.ade[m - A.start] = (totE1 < totE2) ? L_enf[m - A.start]
									     : L_enb[m - A.start];
			}
		});
	});
}

/* 1 when the whole call ran on the device.  Guards come before any draw: a
   draw followed by a fallback would move the engine's random stream. */
int sycl_adenergy_noClash(double *ADEnergies, int start, int end,
			  Chain *chain, Chaint *chaint, void *mpv, int mod)
{
	model_params *mod_params = (model_params *)mpv;
	const int NAA = chain->NAA;
	const int nm = end - start + 1;
	const int numRand = (mod == 1) ? 3 : 1;
	const int numDir = (mod == 1) ? 2 : 1;
	const int use_side = ((int)mod_params->external_r0[0] == 1);
	int direction = 1, ndraw = 0, np_max = 1, nr_max = 1;
	int i, m, j, k;

	if (!chain_on() || !g_shared.maps_ready || NAA < 2)
		return 0;
	if (start < 1 || end > NAA - 1 || nm <= 0)
		return 0;
	if (numDir * nm * 6 > 65536)		/* draw buffer, absurd chains */
		return 0;

	{
		sycl::queue &q = dev_queue();

		if (!g_shared.lib_ready)
			sycl_libs_init();

		/* local memory is sized for the largest library this chain can meet */
		for (i = 1; i <= NAA - 1; i++) {
			const AA *cand[2];
			int n = 0;

			cand[n++] = &chain->aa[i];
			if (chaint != NULL)
				cand[n++] = &chaint->aat[i];
			for (k = 0; k < n; k++) {
				const int li = ADCP_LIB_IDX(cand[k]->id);

				if (cand[k]->id != 'C' && li >= 0 && li < ADCP_LIB_N &&
				    g_lib_sz[li][0] > 0) {
					if (g_lib_sz[li][0] * g_lib_sz[li][1] > np_max)
						np_max = g_lib_sz[li][0] * g_lib_sz[li][1];
					if (g_lib_sz[li][0] > nr_max)
						nr_max = g_lib_sz[li][0];
				}
			}
		}

		/* the draws, in the order the host loop would make them */
		{
			static double *rnd = NULL;
			static size_t rnd_cap = 0;
			const size_t need = (size_t)numDir * nm * 6 + 8;

			if (rnd_cap < need) {
				free(rnd);
				rnd = (double *)malloc(need * sizeof(double));
				rnd_cap = need;
			}
			if (mod == 0)
				direction = rand() % 100 < 50 ? 1 : 0;
			if (use_side && numRand > 1) {
				for (m = 0; m < numDir; m++) {
					for (j = start; j <= end; j++) {
						const int ii = ((mod == 1 && m == 0) || direction == 0)
								       ? j : end - j + start;
						const int ai = 1 + (ii - 1) % (NAA - 1);
						const AA *a = (chaint != NULL) ? &chaint->aat[ai]
									       : &chain->aa[ai];
						const int li = ADCP_LIB_IDX(a->id);

						if (li < 0 || li >= ADCP_LIB_N || a->id == 'C' ||
						    a->id == 'P' || g_lib_sz[li][0] <= 0)
							continue;
						for (k = 0; k < 3 * (numRand - 1); k++)
							rnd[ndraw++] = 0.5 * rand() / (double)RAND_MAX;
					}
				}
			}

			ensure(g_dev.d_aa_base, g_dev.cap_aa_base, (size_t)NAA, "aa_base");
			if (chaint != NULL)
				ensure(g_dev.d_aa_temp, g_dev.cap_aa_temp, (size_t)NAA, "aa_temp");
			ensure(g_dev.d_ade, g_dev.cap_ade, (size_t)nm, "ade");
			ensure(g_dev.d_rnd_c, g_dev.cap_rnd_c, (size_t)(ndraw > 0 ? ndraw : 1), "rnd_c");

			q.memcpy(g_dev.d_aa_base, chain->aa, (size_t)NAA * sizeof(AA));
			if (chaint != NULL)
				q.memcpy(g_dev.d_aa_temp, chaint->aat, (size_t)NAA * sizeof(AA));
			if (ndraw > 0)
				q.memcpy(g_dev.d_rnd_c, rnd, (size_t)ndraw * sizeof(double));

			ChainArgs A;
			A.abase = g_dev.d_aa_base;
			A.atemp = (chaint != NULL) ? g_dev.d_aa_temp : NULL;
			A.lib = g_shared.lib_tbl;
			A.rnd = g_dev.d_rnd_c;
			A.ade = g_dev.d_ade;
			A.NAA = NAA;
			A.start = start;
			A.end = end;
			A.mod = mod;
			A.numRand = numRand;
			A.numDir = numDir;
			A.direction = direction;
			A.use_side = use_side;
			A.clash_f32 = clash_f32_on();

			struct map_state grid = g_shared.grid;

			if (getenv("ADCP_CHAIN_TRACE"))
				fprintf(stderr, "SYCL chain: abase=%p atemp=%p lib=%p ade=%p rnd=%p NAA=%d nm=%d np_max=%d nr_max=%d WI=%d\n",
					(void *)A.abase, (void *)A.atemp, (const void *)A.lib,
					(void *)A.ade, (const void *)A.rnd,
					NAA, nm, np_max, nr_max, coop_wg());

			chain_kernel(q, A, grid, coop_wg(), np_max, nr_max, nm, 30 * NAA);
			q.wait();

			q.memcpy(ADEnergies, g_dev.d_ade, (size_t)nm * sizeof(double));
			if (chaint != NULL)
				q.memcpy(chaint->aat, g_dev.d_aa_temp, (size_t)NAA * sizeof(AA));
			else
				q.memcpy(chain->aa, g_dev.d_aa_base, (size_t)NAA * sizeof(AA));
			q.wait();

			if (getenv("ADCP_CHAIN_FP")) {
				AA *act = (chaint != NULL) ? chaint->aat : chain->aa;
				int q2;

				fprintf(stderr, "FP mod=%d start=%d end=%d ad=", mod, start, end);
				for (q2 = 0; q2 < nm; q2++)
					fprintf(stderr, "%.17g,", ADEnergies[q2]);
				fprintf(stderr, " scr=");
				for (q2 = 0; q2 < NAA; q2++)
					fprintf(stderr, "%d:%g:%g,", act[q2].SCRot, act[q2].g[0], act[q2].g2[0]);
				fprintf(stderr, "\n");
			}
		}
		g_dev.chain_calls++;
	}
	return 1;
}

void sycl_report(void)
{
	if (!g_dev.q)
		return;
	fprintf(stderr, "SYCL report: %ld calls, kernel %.1f s, data movement %.1f s, %ld cooperative launches (%ld pairs)\n",
		g_dev.calls, g_dev.ms_kernel / 1000.0, g_dev.ms_copy / 1000.0,
		g_dev.coop_calls, g_dev.coop_pairs);
	fprintf(stderr, "SYCL report: %ld flat calls used a resident library, %ld uploaded; "
			"moved in %.1f MB out %.1f MB\n",
		g_lib_hits, g_lib_misses,
		(double)g_bytes_in / (1024.0 * 1024.0), (double)g_bytes_out / (1024.0 * 1024.0));
	if (g_dev.chain_calls)
		fprintf(stderr, "SYCL report: %ld chain launches\n", g_dev.chain_calls);
}

/* Fill the buffer ADCP_RAND's device branch reads.  The host draws rand() into
   it in the order the host engine would take it -- the kernel runs the same
   code, so the same values land on the same draws -- and the kernel consumes
   them in order (docs/device-resident-loop.md, "The RNG buffer, concretely").
   Shared memory because the host writes it and the device reads it; the caller
   sizes n from the measured 21.3 draws per step times the batch length, times
   whatever margin the tail needs.  Nothing calls this yet: the kernel that
   consumes the buffer does not exist. */
void adcp_rng_fill(size_t n)
{
	static unsigned *buf = nullptr;
	static unsigned *cursor = nullptr;
	static unsigned *cap_p = nullptr;
	static size_t cap = 0;

	if (n > cap) {
		if (buf)
			sycl::free(buf, dev_queue());
		buf = sycl::malloc_shared<unsigned>(n, dev_queue());
		cap = n;
	}
	if (!cursor)
		cursor = sycl::malloc_shared<unsigned>(1, dev_queue());
	if (!cap_p)
		cap_p = sycl::malloc_shared<unsigned>(1, dev_queue());
	for (size_t i = 0; i < n; ++i)
		buf[i] = (unsigned)rand();

	*cursor = 0;
	*cap_p = (unsigned)n;
	g_rng_buf_h = buf;
	g_rng_cursor_h = cursor;
	g_rng_cap_h = cap_p;
}

/* How many draws the kernel has taken since adcp_rng_fill().  The cursor is
   shared memory, so this is a plain read after the launch has completed. */
size_t adcp_rng_taken(void)
{
	return g_rng_cursor_h ? (size_t)*g_rng_cursor_h : 0;
}
/* ======================================================================
   A1: the whole MC loop in one launch

   adcp_mc_loop() and everything it calls live in energy_device.h, so there is
   no transcription here: the kernel calls the engine's own code and the diff
   against the host run is the test (docs/device-resident-loop.md, "The memory
   plan, measured").

   Memory is USM *shared* throughout.  The structs are pointer-heavy -- Chain
   has four array pointers, Chaint four, Biasmap one, model_params three -- so
   "copy the struct" was never available; what travels is a *view*: the host
   struct with its scalars and its pointers rewritten to shared arrays.  Shared
   rather than device memory so the host builds the mirror in place and reads the
   result back with no copy at all.  Slower per byte, irrelevant for one
   work-item, and it removes a whole class of bug: forgetting to copy one array
   back does not fail, it drifts.

   Deliberately not mirrored: Chain.flex_data (four fields are read from a Chain
   and flex_data is not one of them) and model_params.vdw_function (a NULL
   function pointer nothing calls -- step 46's dispatch rewrite removed the call
   sites).  Everything else the kernel can reach is here.

   simulation_params is ~20 KB -- MC_lookup_table alone is 4096 ints -- past the
   4 KB kernel-argument limit, so it goes as a pointer into shared memory rather
   than by value.  The rest are small and go by value.
   ====================================================================== */

/* How many draws to allow per MC step.  The measured average is 21.3 (10 639 487
   draws over 500 000 steps, docs/device-resident-loop.md), so this is a ~3x
   margin.  It is not a guess that has to hold: adcp_rand_draw() stops at the cap
   and keeps counting, and adcp_mc_run_device() fails the launch when the cursor
   ends above it, so a case that needs more is reported, not silently truncated. */
#define ADCP_MC_DRAWS_PER_STEP 64

namespace {

/* Shared-memory mirror of one Chain.  AA is flat (eight vec3, two doubles,
   three ints, a char) and triplet is double[3][3], so the four arrays are
   byte-copyable; the struct is not, because its pointers would still be host
   addresses.  The triplet arrays are allocated as doubles and cast, rather than
   asking malloc_shared for an array type. */
struct McChain {
	AA *aa = nullptr;
	AA *aa_base = nullptr;	/* the allocation; aa is aa_base + 1 */
	double *xaa = nullptr, *xaa_prev = nullptr;
	double *erg = nullptr;
	int naa = 0, nchains = 0;

	bool alloc(sycl::queue &q, int NAA, int Nchains)
	{
		naa = NAA;
		nchains = Nchains;
		/* One AA *before* the array, with aa pointing at index 1: the
		   machinery reads chain->aa[j - i] with j - i == -1 (crankshaft's
		   lookup-table fill, the "chainID differs from previous" branch) and
		   the host reads whatever precedes its allocation.  A mirror that
		   started at aa[0] would either fault there or read different bytes,
		   and a different byte there is a different move table, which is a
		   different trajectory. */
		aa_base = sycl::malloc_shared<AA>((size_t)naa + 1, q);
		aa = aa_base + 1;
		xaa = sycl::malloc_shared<double>((size_t)naa * 9, q);
		xaa_prev = sycl::malloc_shared<double>((size_t)(nchains + 1) * 9, q);
		erg = sycl::malloc_shared<double>((size_t)naa * (size_t)naa, q);
		return aa != nullptr && xaa != nullptr && xaa_prev != nullptr && erg != nullptr;
	}
	void load(const Chain *c) const
	{
		/* naa + 1 entries: the machinery's one read before the array included,
		   so the device sees the same bytes the host does. */
		memcpy(aa_base, ((const AA *)c->aa) - 1, (size_t)(naa + 1) * sizeof(AA));
		memcpy(xaa, c->xaa, (size_t)naa * 9 * sizeof(double));
		memcpy(xaa_prev, c->xaa_prev, (size_t)(nchains + 1) * 9 * sizeof(double));
		memcpy(erg, c->erg, (size_t)naa * (size_t)naa * sizeof(double));
	}
	void store(Chain *c) const
	{
		memcpy(c->aa, aa, (size_t)naa * sizeof(AA));
		memcpy(c->xaa, xaa, (size_t)naa * 9 * sizeof(double));
		memcpy(c->xaa_prev, xaa_prev, (size_t)(nchains + 1) * 9 * sizeof(double));
		memcpy(c->erg, erg, (size_t)naa * (size_t)naa * sizeof(double));
	}
	Chain view(const Chain *c) const
	{
		Chain d = *c;
		d.aa = aa;
		d.xaa = (triplet *)xaa;
		d.xaa_prev = (triplet *)xaa_prev;
		d.erg = erg;
		d.flex_data = nullptr;	/* the machinery never reads it */
		return d;
	}
	void release(sycl::queue &q)
	{
		if (aa_base) sycl::free(aa_base, q);
		aa_base = nullptr;
		aa = nullptr;
		if (xaa) sycl::free(xaa, q);
		if (xaa_prev) sycl::free(xaa_prev, q);
		if (erg) sycl::free(erg, q);
		aa = nullptr; xaa = nullptr; xaa_prev = nullptr; erg = nullptr;
	}
};

/* Chaint's four arrays.  Sizes are aat_init()'s and adcp_run_replicas()'s:
   ergt is 5 * NAA * NAA, xaat_prev is Nchains + 1. */
struct McChaint {
	double *xaat = nullptr, *xaat_prev = nullptr;
	AA *aat = nullptr;
	AA *aat_base = nullptr;	/* the allocation; aat is aat_base + 1 */
	double *ergt = nullptr;
	int naa = 0, nchains = 0;

	bool alloc(sycl::queue &q, int NAA, int Nchains)
	{
		naa = NAA;
		nchains = Nchains;
		xaat = sycl::malloc_shared<double>((size_t)naa * 9, q);
		xaat_prev = sycl::malloc_shared<double>((size_t)(nchains + 1) * 9, q);
		/* One AA *before* the array, with aat pointing at index 1 -- the same
		   head padding McChain carries.  The machinery reads chaint->aat[j - i]
		   with j - i == -1 (crankshaft's lookup-table fill); without the pad
		   that read lands in the allocator's own bytes, and the pool hands back
		   metadata patterns -- the 0x7fffffffe0000000 "gamma" NaNs this arm
		   hunted for a week.  The host reads whatever precedes its allocation;
		   the mirror must show the device the same bytes. */
		aat_base = sycl::malloc_shared<AA>((size_t)naa + 1, q);
		aat = aat_base + 1;
		ergt = sycl::malloc_shared<double>((size_t)5 * naa * naa, q);
		return xaat != nullptr && xaat_prev != nullptr && aat != nullptr && ergt != nullptr;
	}
	void load(const Chaint *c) const
	{
		memcpy(xaat, c->xaat, (size_t)naa * 9 * sizeof(double));
		memcpy(xaat_prev, c->xaat_prev, (size_t)(nchains + 1) * 9 * sizeof(double));
		memcpy(aat_base, ((const AA *)c->aat) - 1, (size_t)(naa + 1) * sizeof(AA));
		memcpy(ergt, c->ergt, (size_t)5 * naa * naa * sizeof(double));
	}
	void store(Chaint *c) const
	{
		memcpy(c->xaat, xaat, (size_t)naa * 9 * sizeof(double));
		memcpy(c->xaat_prev, xaat_prev, (size_t)(nchains + 1) * 9 * sizeof(double));
		memcpy(c->aat, aat, (size_t)naa * sizeof(AA));
		memcpy(c->ergt, ergt, (size_t)5 * naa * naa * sizeof(double));
	}
	Chaint view(const Chaint *c) const
	{
		Chaint d = *c;
		d.xaat = (triplet *)xaat;
		d.xaat_prev = (triplet *)xaat_prev;
		d.aat = aat;
		d.ergt = ergt;
		return d;
	}
	void release(sycl::queue &q)
	{
		if (xaat) sycl::free(xaat, q);
		if (xaat_prev) sycl::free(xaat_prev, q);
		if (aat_base) sycl::free(aat_base, q);
		if (ergt) sycl::free(ergt, q);
		xaat = nullptr; xaat_prev = nullptr; aat = nullptr; ergt = nullptr;
	}
};

/* Biasmap: read-only during sampling (energy_matrix_calculate fills it before
   the loop), so nothing is copied back. */
struct McBiasmap {
	double *distb = nullptr;
	int naa = 0;

	bool alloc(sycl::queue &q, const Biasmap *b)
	{
		naa = b->NAA;
		distb = sycl::malloc_shared<double>((size_t)naa * (size_t)naa, q);
		return distb != nullptr;
	}
	void load(const Biasmap *b) const
	{
		memcpy(distb, b->distb, (size_t)naa * (size_t)naa * sizeof(double));
	}
	Biasmap view(const Biasmap *b) const
	{
		Biasmap d = *b;
		d.distb = distb;
		return d;
	}
	void release(sycl::queue &q)
	{
		if (distb) sycl::free(distb, q);
		distb = nullptr;
	}
};

/* simulation_params and the three model_params pointers the machinery
   dereferences.  The struct is copied whole -- FILE * members and all, since the
   device never touches them -- and only those three are repointed. */
struct McParams {
	simulation_params *sp = nullptr;
	char *seq = nullptr, *sequence = nullptr;
	sidechain_properties_ *scp = nullptr;
	double *gg = nullptr, *gng = nullptr;

	bool alloc(sycl::queue &q, const simulation_params *src)
	{
		sp = sycl::malloc_shared<simulation_params>(1, q);
		if (sp == nullptr)
			return false;
		*sp = *src;

		if (src->seq != nullptr) {
			seq = sycl::malloc_shared<char>(strlen(src->seq) + 1, q);
			if (seq == nullptr)
				return false;
			strcpy(seq, src->seq);
			sp->seq = seq;
		}
		if (src->sequence != nullptr) {
			sequence = sycl::malloc_shared<char>(strlen(src->sequence) + 1, q);
			if (sequence == nullptr)
				return false;
			strcpy(sequence, src->sequence);
			sp->sequence = sequence;
		}
		if (src->protein_model.sidechain_properties != nullptr) {
			scp = sycl::malloc_shared<sidechain_properties_>(31, q);
			if (scp == nullptr)
				return false;
			memcpy(scp, src->protein_model.sidechain_properties, 31 * sizeof(sidechain_properties_));
			sp->protein_model.sidechain_properties = scp;
		}
		if (src->protein_model.vdw_gamma_gamma_cutoff != nullptr) {
			gg = sycl::malloc_shared<double>(702, q);
			if (gg == nullptr)
				return false;
			memcpy(gg, src->protein_model.vdw_gamma_gamma_cutoff, 702 * sizeof(double));
			sp->protein_model.vdw_gamma_gamma_cutoff = gg;
		}
		if (src->protein_model.vdw_gamma_nongamma_cutoff != nullptr) {
			gng = sycl::malloc_shared<double>(702, q);
			if (gng == nullptr)
				return false;
			memcpy(gng, src->protein_model.vdw_gamma_nongamma_cutoff, 702 * sizeof(double));
			sp->protein_model.vdw_gamma_nongamma_cutoff = gng;
		}
		return true;
	}
	/* What comes back is what the machinery writes, and that list was measured
	   rather than guessed: strip the comments from energy_device.h and collect
	   every assignment to a sim_params-> or protein_model. field.  Today it is
	   the amplitude and acceptance bookkeeping, the move table it may fill, and
	   model_params (external_k, which the annealing changes, and Sbond_strength,
	   which sbond_energy() zeroes as a cache).  A device run that left any of
	   them behind would diverge the moment the host read one again -- the final
	   model's extE reads external_k.
	   model_params goes back whole, with the host's three pointers restored, so
	   that the next field the machinery writes cannot be missed by name. */
	void store(simulation_params *dst) const
	{
		sidechain_properties_ *hscp = dst->protein_model.sidechain_properties;
		double *hgg = dst->protein_model.vdw_gamma_gamma_cutoff;
		double *hgng = dst->protein_model.vdw_gamma_nongamma_cutoff;

		dst->amplitude = sp->amplitude;
		dst->acceptance = sp->acceptance;
		dst->accept_counter = sp->accept_counter;
		dst->reject_counter = sp->reject_counter;
		dst->MC_lookup_table_filled = sp->MC_lookup_table_filled;
		memcpy(dst->MC_lookup_table, sp->MC_lookup_table, sizeof(dst->MC_lookup_table));
		memcpy(dst->MC_lookup_table_n, sp->MC_lookup_table_n, sizeof(dst->MC_lookup_table_n));
		dst->protein_model = sp->protein_model;
		dst->protein_model.sidechain_properties = hscp;
		dst->protein_model.vdw_gamma_gamma_cutoff = hgg;
		dst->protein_model.vdw_gamma_nongamma_cutoff = hgng;
	}
	void release(sycl::queue &q)
	{
		if (sp) sycl::free(sp, q);
		if (seq) sycl::free(seq, q);
		if (sequence) sycl::free(sequence, q);
		if (scp) sycl::free(scp, q);
		if (gg) sycl::free(gg, q);
		if (gng) sycl::free(gng, q);
		sp = nullptr; seq = nullptr; sequence = nullptr; scp = nullptr; gg = nullptr; gng = nullptr;
	}
};

/* The replica: eleven swap Chains (each a full Chain), its own chain and chaint,
   and the scalars.  swapChains becomes a shared array of *views*, because the
   kernel walks it as Chain pointers. */
struct McReplica {
	adcp_replica *rep = nullptr;
	Chain *swap_view = nullptr;
	McChain own;
	McChaint ownc;
	McChain swap[ADCP_REPLICA_SWAP_LENGTH + 1];

	bool alloc(sycl::queue &q, const adcp_replica *src, int NAA, int Nchains)
	{
		int i;
		rep = sycl::malloc_shared<adcp_replica>(1, q);
		swap_view = sycl::malloc_shared<Chain>(ADCP_REPLICA_SWAP_LENGTH + 1, q);
		if (rep == nullptr || swap_view == nullptr)
			return false;
		if (!own.alloc(q, NAA, Nchains))
			return false;
		if (!ownc.alloc(q, NAA, Nchains))
			return false;
		for (i = 0; i <= ADCP_REPLICA_SWAP_LENGTH; i++)
			if (!swap[i].alloc(q, src->swapChains[i]->NAA, src->swapChains[i]->Nchains))
				return false;
		return true;
	}
	void load(const adcp_replica *src, const Chain *chain, const Chaint *chaint)
	{
		int i;
		*rep = *src;
		rep->trial = nullptr;	/* unused by the loop */
		own.load(chain);
		rep->chain = own.view(chain);
		ownc.load(chaint);
		rep->chaint = ownc.view(chaint);
		/* aat_init() copies only id/etc/num/chainid/SCRot, so the trial chain's
		   coordinate fields are host-heap garbage until a move rebuilds them --
		   the engine itself never reads an unmoved trial residue, but the
		   device arm's diagnostics and any move that translates the whole chain
		   do, and on the cluster the recycled heap carries pointer/NaN patterns
		   that then poison the energy matrix (snapshot evidence: every atom of
		   an unmoved residue holding one identical triple, g = 0x7fffffffe0000000,
		   g2 = 0).  The first move assumes the trial starts as a copy of the
		   current state anyway, so make that literal: seed the trial chain's
		   coordinates from the current chain.  Launcher-side only; the control
		   arm is untouched. */
		/* the whole struct: coordinates AND chi1/chi2/phi/psi and the rest --
		   aat_init() leaves ALL of them as host-heap garbage, and the chi fields
		   are read by gammalate before any move has rewritten them. */
		for (int si = 1; si < chain->NAA; si++)
			ownc.aat[si] = chain->aa[si];

		/* and the frames: aat_init() leaves chaint->xaat/xaat_prev as realloc
		   heap as well, and the engine reads them before any move rebuilds them.
		   Seed from the current chain's frames. */
		memcpy(ownc.xaat, chain->xaa, (size_t)chain->NAA * 9 * sizeof(double));
		memcpy(ownc.xaat_prev, chain->xaa_prev, (size_t)(chain->Nchains + 1) * 9 * sizeof(double));

		for (i = 0; i <= ADCP_REPLICA_SWAP_LENGTH; i++) {
			swap[i].load(src->swapChains[i]);
			swap_view[i] = swap[i].view(src->swapChains[i]);
			rep->swapChains[i] = &swap_view[i];
		}
	}
	/* Copy the scalars back and leave the host's own pointers alone.  Copying
	   the whole struct and restoring them is what keeps this from rotting as
	   fields are added: the loop writes fifteen of them today. */
	void store(adcp_replica *dst) const
	{
		Chain *hswap[ADCP_REPLICA_SWAP_LENGTH + 1];
		Chain *htrial = dst->trial;
		Chain hchain = dst->chain;
		Chaint hchaint = dst->chaint;
		int i;

		for (i = 0; i <= ADCP_REPLICA_SWAP_LENGTH; i++)
			hswap[i] = dst->swapChains[i];
		*dst = *rep;
		dst->trial = htrial;
		dst->chain = hchain;
		dst->chaint = hchaint;
		for (i = 0; i <= ADCP_REPLICA_SWAP_LENGTH; i++) {
			dst->swapChains[i] = hswap[i];
			swap[i].store(hswap[i]);
		}
	}
	void release(sycl::queue &q)
	{
		int i;
		if (rep) sycl::free(rep, q);
		if (swap_view) sycl::free(swap_view, q);
		own.release(q);
		ownc.release(q);
		for (i = 0; i <= ADCP_REPLICA_SWAP_LENGTH; i++)
			swap[i].release(q);
		rep = nullptr;
		swap_view = nullptr;
	}
};

}	/* namespace */

/* Run adcp_mc_loop() on the device exactly as the host would run it, and leave
   the host objects as the host run would have left them -- including the rand()
   stream, which is put back where the loop left it rather than where the fill
   left it.  Returns 0 on success, -1 when the device path cannot be set up and
   -2 when the RNG buffer ran out: a truncated run must never be mistaken for a
   result.  Driven by ADCP_MC_DEVICE in main.c; the A1 gate is the diff between
   the two runs. */
int adcp_mc_run_device(struct adcp_replica *rep, Chain *chain, Chaint *chaint,
		       Biasmap *biasmap, simulation_params *sim_params)
{
	sycl::queue &q = dev_queue();
	McReplica mrep;
	McParams mpar;
	/* A2-M1: ADCP_MC_REPLICAS=R runs R independent trajectories in one
	   parallel_for launch.  R==1 (default) keeps the A1 kernel bit for bit. */
	int nrep = 1;
	{
		const char *re = getenv("ADCP_MC_REPLICAS");
		if (re != nullptr)
			nrep = atoi(re);
		if (nrep < 1)
			nrep = 1;
	}
	McReplica *mreps = nullptr;
	double *scratch_f64_all = nullptr, *scratch_f32_all = nullptr;
	unsigned **rbufs = nullptr, **ridxs = nullptr, **rcaps = nullptr;
	struct adcp_rep_env *env_all = nullptr;
	AA **d_own_aa_all = nullptr, **d_ownc_aat_all = nullptr;
	double **d_own_xaa_all = nullptr, **d_own_xaa_prev_all = nullptr, **d_own_erg_all = nullptr;
	double **d_ownc_xaat_all = nullptr, **d_ownc_xaat_prev_all = nullptr, **d_ownc_ergt_all = nullptr;
	adcp_replica **mreps_dev = nullptr;
	Chain *env_probe = nullptr;
	McBiasmap mbias;
	Chain *cview = nullptr;
	Chaint *tview = nullptr;
	Biasmap *bview = nullptr;
	/* Declared here, not next to the launch: a goto may not jump over an
	   initialisation, and the failure path is a goto. */
	adcp_replica *rdev = nullptr;
	simulation_params *spdev = nullptr;
	/* A1's diagnostics; declared here because the failure path is a goto and a
	   jump may not cross an initialisation. */
	double *diag = nullptr;
	/* The zero-stack scratchpad; declared here for the same goto reason, and a
	   local so the kernel captures it by value. */
	double *scratch_f64 = nullptr;
	float *scratch_f32 = nullptr;
	/* Flat base pointers for the kernel-side view rebuild: declared here
	   (uninitialised) because of the gotos, assigned after the mirrors load. */
	AA *d_own_aa;
	double *d_own_xaa;
	double *d_own_xaa_prev;
	double *d_own_erg;
	AA *d_ownc_aat;
	double *d_ownc_xaat;
	double *d_ownc_xaat_prev;
	double *d_ownc_ergt;
	double *d_distb;
	sidechain_properties_ *d_scp;
	double *d_frames;
	/* Snapshot buffer for the allowed()-entry sweep: shared, the host prints
	   the bits after the run. */
	double *snap = nullptr;
	/* Locals, not the statics: a lambda cannot capture a variable with static
	   storage duration, so a kernel body naming g_rng_*_h reads the device's
	   own zeroed copy and hands itself a null cursor -- which is exactly how
	   the first two attempts failed.  Locals are captured by value. */
	unsigned *rbuf = nullptr;
	unsigned *ridx = nullptr;
	unsigned *rcap = nullptr;
	const bool staged = getenv("ADCP_MC_DIAG") != nullptr;
	int *ckpt = nullptr;
	int *nan = nullptr;
	double *val = nullptr;
	const size_t steps = (size_t)sim_params->stretch * (size_t)sim_params->pace;
	const size_t cap = steps * ADCP_MC_DRAWS_PER_STEP + 4096;
	size_t taken, i;
	int rc = 0;

	/* The machinery's scratch arrays are fixed-size on the device (energy.h);
	   refusing here is what keeps that bound from being exceeded silently. */
	if (chain->NAA > ADCP_MAX_NAA) {
		fprintf(stderr, "SYCL: A1 device run refuses a %d-residue chain; the device"
			" scratch is bounded at ADCP_MAX_NAA=%d (energy.h)\n",
			chain->NAA, ADCP_MAX_NAA);
		return -1;
	}
	/* The machinery reads the rotamer libraries by name (energy_device.h's
	   ADCP_LIB), so the device table has to be published before the launch. */
	adcp_libs_publish();

	if (!mpar.alloc(q, sim_params))
		goto fail;
	if (!mbias.alloc(q, biasmap))
		goto fail;
	if (!mrep.alloc(q, rep, chain->NAA, chain->Nchains))
		goto fail;

	cview = sycl::malloc_shared<Chain>(1, q);
	tview = sycl::malloc_shared<Chaint>(1, q);
	bview = sycl::malloc_shared<Biasmap>(1, q);
	if (cview == nullptr || tview == nullptr || bview == nullptr)
		goto fail;

	mrep.load(rep, chain, chaint);
	/* A1: what does the host actually hold for residue 1, and what landed in
	   the mirror after the seed?  %.17g + hex, so a stomped double is obvious. */
	{
		const AA *hc = &chain->aa[1];
		const AA *ht = &chaint->aat[1];
		const AA *mc = &mrep.ownc.view(chaint).aat[1];
		unsigned long long u;
		__builtin_memcpy(&u, &hc->g[0], sizeof u);
		fprintf(stderr, "SYCL A1: host chain.aa[1].ca = %.17g %.17g %.17g | .g[0] = %.17g 0x%016llx\n",
			hc->ca[0], hc->ca[1], hc->ca[2], hc->g[0], u);
		__builtin_memcpy(&u, &ht->g[0], sizeof u);
		fprintf(stderr, "SYCL A1: host chaint.aat[1].g[0] = %.17g 0x%016llx\n", ht->g[0], u);
		__builtin_memcpy(&u, &mc->g[0], sizeof u);
		fprintf(stderr, "SYCL A1: mirror aat[1].ca = %.17g %.17g %.17g | .g[0] = %.17g 0x%016llx\n",
			mc->ca[0], mc->ca[1], mc->ca[2], mc->g[0], u);
	}
	mbias.load(biasmap);
	*cview = mrep.own.view(chain);
	*tview = mrep.ownc.view(chaint);
	*bview = mbias.view(biasmap);

	/* How many entries of the energy matrix are already non-finite, before and
	   after the launch: tells a bad upload from a bad write (A1 diagnosis). */
	{
		long bad = 0;
		size_t k, n = (size_t)chain->NAA * (size_t)chain->NAA;
		for (k = 0; k < n; k++)
			if (chain->erg[k] != chain->erg[k])
				bad++;
		fprintf(stderr, "SYCL A1: erg NaN before launch: %ld of %zu\n", bad, n);
	}
	adcp_rng_fill(cap);
	rbuf = g_rng_buf_h;
	ridx = g_rng_cursor_h;
	rcap = g_rng_cap_h;

	/* Hoisted so the closure carries five pointers rather than the whole
	   mirror struct (which would be copied into the kernel's argument block). */
	rdev = mrep.rep;
	spdev = mpar.sp;

	/* A1's own diagnostics.  A device loop that does nothing looks exactly like
	   a device loop that works: the pool keeps the states simulate() put there
	   and the run finishes quietly.  So the launcher records the loop's entry
	   state, the energies of the state it ended with, and its counters, and
	   prints them next to the host's own numbers for the same final chain. */
	ckpt = sycl::malloc_shared<int>(1, q);
	if (ckpt != nullptr)
		*ckpt = -1;
	nan = sycl::malloc_shared<int>(1, q);
	if (nan != nullptr)
		*nan = -1;
	val = sycl::malloc_shared<double>(1, q);
	if (val != nullptr)
		*val = 0.0;	/* the machinery overwrites this with what it measured */
	diag = sycl::malloc_shared<double>(10, q);
	if (diag != nullptr) {
		for (int d = 0; d < 10; d++)
			diag[d] = -12345.0;
	}

	snap = sycl::malloc_shared<double>(ADCP_SNAP_TOTAL, q);
	if (snap != nullptr) {
		for (int z = 0; z < ADCP_SNAP_TOTAL; z++)
			snap[z] = -12345.0;	/* sentinel: unwritten slots identify themselves */
		snap[90] = ((const double *)&mrep.ownc.aat[1].g)[0];	/* timeline: after seed */
		snap[195] = ((const double *)&chain->aa[1].chi1)[0];	/* chi1 seed source */
		snap[196] = ((const double *)&mrep.ownc.aat[1].chi1)[0];	/* chi1 in the mirror */
	}
	/* The zero-stack scratchpad: device memory, one region, fixed offsets.  If
	   this allocation fails the kernel would read through null -- abort the run
	   with a message instead of failing silently. */
	scratch_f64 = sycl::malloc_device<double>(ADCP_SCRATCH_TOTAL, q);
	scratch_f32 = sycl::malloc_device<float>(ADCP_SCRATCH_TOTAL_F32, q);
	if (scratch_f64 == nullptr || scratch_f32 == nullptr) {
		fprintf(stderr, "SYCL A1: scratchpad allocation failed -- no run.\n");
		return -1;
	}
	/* malloc_device does not zero: the pool hands back whatever the previous
	   kernel left.  Paint it all-ones so any read-before-write comes back as
	   0xffffffffffffffff -- unmistakable next to a computed NaN. */
	q.memset(scratch_f64, 0xFF, ADCP_SCRATCH_TOTAL * sizeof(double));
	q.memset(scratch_f32, 0xFF, ADCP_SCRATCH_TOTAL_F32 * sizeof(float));
	q.wait();

	if (nrep > 1) {
		/* A2-M1: per-replica scratch arenas, RNG streams and env cells.
		   Replica r's stream is srand(seed+r) filled with the A1 cap, so
		   replica r must match a native run started with -s (seed+r). */
		scratch_f64_all = sycl::malloc_device<double>((size_t)nrep * ADCP_SCRATCH_TOTAL, q);
		scratch_f32_all = sycl::malloc_device<float>((size_t)nrep * ADCP_SCRATCH_TOTAL_F32, q);
		rbufs = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		ridxs = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		rcaps = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		env_all = sycl::malloc_shared<struct adcp_rep_env>((size_t)nrep, q);
		if (scratch_f64_all == nullptr || scratch_f32_all == nullptr || rbufs == nullptr ||
		    ridxs == nullptr || rcaps == nullptr || env_all == nullptr) {
			fprintf(stderr, "SYCL A2: per-replica allocation failed -- no run.\n");
			return -1;
		}
		q.memset(scratch_f64_all, 0xFF, (size_t)nrep * ADCP_SCRATCH_TOTAL * sizeof(double));
		q.memset(scratch_f32_all, 0xFF, (size_t)nrep * ADCP_SCRATCH_TOTAL_F32 * sizeof(float));
		for (int r = 0; r < nrep; r++) {
			rbufs[r] = sycl::malloc_shared<unsigned>(cap, q);
			ridxs[r] = sycl::malloc_shared<unsigned>(1, q);
			rcaps[r] = sycl::malloc_shared<unsigned>(1, q);
			if (rbufs[r] == nullptr || ridxs[r] == nullptr || rcaps[r] == nullptr) {
				fprintf(stderr, "SYCL A2: rng buffer %d allocation failed -- no run.\n", r);
				return -1;
			}
			srand((unsigned)sim_params->seed + (unsigned)r);
			for (size_t z = 0; z < cap; z++)
				rbufs[r][z] = (unsigned)rand();
			*ridxs[r] = 0;
			*rcaps[r] = (unsigned)cap;
			env_all[r].scratch_f64 = scratch_f64_all + (size_t)r * ADCP_SCRATCH_TOTAL;
			env_all[r].scratch_f32 = scratch_f32_all + (size_t)r * ADCP_SCRATCH_TOTAL_F32;
			env_all[r].randbuf = rbufs[r];
			env_all[r].randidx = ridxs[r];
			env_all[r].randcap = rcaps[r];
		}
		mreps = new McReplica[nrep];
		for (int r = 0; r < nrep; r++) {
			if (!mreps[r].alloc(q, rep, chain->NAA, chain->Nchains)) {
				fprintf(stderr, "SYCL A2: mirror %d allocation failed -- no run.\n", r);
				return -1;
			}
			mreps[r].load(rep, chain, chaint);
		}
		d_own_aa_all = (AA **)sycl::malloc_shared((size_t)nrep * sizeof(AA *), q);
		d_own_xaa_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		d_own_xaa_prev_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		d_own_erg_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		d_ownc_aat_all = (AA **)sycl::malloc_shared((size_t)nrep * sizeof(AA *), q);
		d_ownc_xaat_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		d_ownc_xaat_prev_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		d_ownc_ergt_all = (double **)sycl::malloc_shared((size_t)nrep * sizeof(double *), q);
		mreps_dev = (adcp_replica **)sycl::malloc_shared((size_t)nrep * sizeof(adcp_replica *), q);
		if (d_own_aa_all == nullptr || d_ownc_ergt_all == nullptr || mreps_dev == nullptr) {
			fprintf(stderr, "SYCL A2: base array allocation failed -- no run.\n");
			return -1;
		}
		for (int r = 0; r < nrep; r++) {
			d_own_aa_all[r] = mreps[r].own.aa;
			d_own_xaa_all[r] = mreps[r].own.xaa;
			d_own_xaa_prev_all[r] = mreps[r].own.xaa_prev;
			d_own_erg_all[r] = mreps[r].own.erg;
			d_ownc_aat_all[r] = mreps[r].ownc.aat;
			d_ownc_xaat_all[r] = mreps[r].ownc.xaat;
			d_ownc_xaat_prev_all[r] = mreps[r].ownc.xaat_prev;
			d_ownc_ergt_all[r] = mreps[r].ownc.ergt;
			mreps_dev[r] = mreps[r].rep;
		}
		fprintf(stderr, "SYCL A2: %d replicas, seed base %u, cap/rep %zu\n", nrep,
			(unsigned)sim_params->seed, cap);
	}

	if (nrep > 1) {
		/* A2-M1: per-replica scratch arenas, RNG streams and env cells.
		   Each replica's stream is srand(seed+rep) filled with the same
		   cap the A1 path uses, so replica i's trajectory must match a
		   native run started with -s (seed+i) -- the A1 parity property,
		   per replica, for free. */
		scratch_f64_all = sycl::malloc_device<double>((size_t)nrep * ADCP_SCRATCH_TOTAL, q);
		scratch_f32_all = sycl::malloc_device<float>((size_t)nrep * ADCP_SCRATCH_TOTAL_F32, q);
		rbufs = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		ridxs = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		rcaps = sycl::malloc_shared<unsigned *>((size_t)nrep, q);
		env_all = sycl::malloc_shared<struct adcp_rep_env>((size_t)nrep, q);
		if (scratch_f64_all == nullptr || scratch_f32_all == nullptr || rbufs == nullptr ||
		    ridxs == nullptr || rcaps == nullptr || env_all == nullptr) {
			fprintf(stderr, "SYCL A2: per-replica allocation failed -- no run.\n");
			return -1;
		}
		q.memset(scratch_f64_all, 0xFF, (size_t)nrep * ADCP_SCRATCH_TOTAL * sizeof(double));
		q.memset(scratch_f32_all, 0xFF, (size_t)nrep * ADCP_SCRATCH_TOTAL_F32 * sizeof(float));
		for (int r = 0; r < nrep; r++) {
			rbufs[r] = sycl::malloc_shared<unsigned>(cap, q);
			ridxs[r] = sycl::malloc_shared<unsigned>(1, q);
			rcaps[r] = sycl::malloc_shared<unsigned>(1, q);
			if (rbufs[r] == nullptr || ridxs[r] == nullptr || rcaps[r] == nullptr) {
				fprintf(stderr, "SYCL A2: rng buffer %d allocation failed -- no run.\n", r);
				return -1;
			}
			srand((unsigned)sim_params->seed + (unsigned)r);
			for (size_t z = 0; z < cap; z++)
				rbufs[r][z] = (unsigned)rand();
			*ridxs[r] = 0;
			*rcaps[r] = (unsigned)cap;
			env_all[r].scratch_f64 = scratch_f64_all + (size_t)r * ADCP_SCRATCH_TOTAL;
			env_all[r].scratch_f32 = scratch_f32_all + (size_t)r * ADCP_SCRATCH_TOTAL_F32;
			env_all[r].randbuf = rbufs[r];
			env_all[r].randidx = ridxs[r];
			env_all[r].randcap = rcaps[r];
		}
		mreps = new McReplica[nrep];
		for (int r = 0; r < nrep; r++) {
			if (!mreps[r].alloc(q, rep, chain->NAA, chain->Nchains)) {
				fprintf(stderr, "SYCL A2: mirror %d allocation failed -- no run.\n", r);
				return -1;
			}
			mreps[r].load(rep, chain, chaint);
		}
		fprintf(stderr, "SYCL A2: %d replicas, seed base %u, cap/rep %zu\n", nrep,
			(unsigned)sim_params->seed, cap);
	}

	/* Flat base pointers, captured at the TOP LEVEL of the lambda.  The runtime
	   translates top-level captured pointers correctly -- the checkpoint cells
	   and the RNG buffer both work through them -- but pointers embedded inside
	   the by-value view structs are rewritten to device-pool allocations whose
	   contents are zeros: the pointer census caught the kernel dereferencing
	   chaint.aat at 0x42df... while the host had seeded 0x7fa7..., and the
	   mirrored residue data read back as all zeros.  The kernel rebuilds its
	   views from these bases instead. */
	d_own_aa = mrep.own.aa;
	d_own_xaa = mrep.own.xaa;
	d_own_xaa_prev = mrep.own.xaa_prev;
	d_own_erg = mrep.own.erg;
	d_ownc_aat = mrep.ownc.aat;
	d_ownc_xaat = mrep.ownc.xaat;
	d_ownc_xaat_prev = mrep.ownc.xaat_prev;
	d_ownc_ergt = mrep.ownc.ergt;
	d_distb = mbias.distb;
	d_scp = mpar.scp;

	/* The peptide frame tables (peptide.c): the device translation unit has its
	   own namespace-scope copies of these globals, and this backend does not
	   carry their initialised data across -- the device read them as BSS zeros.
	   acidate() multiplies its park/build offsets by these directions, so zero
	   tables collapse every rebuilt atom onto the CA (the h = -0.0 signature),
	   and the degenerate geometry mints sqrt(-x) float NaNs downstream.  Upload
	   the host's values (peptide_init has run by now) and repoint kernel-side. */
	/* 48 = 13 vec3 (39) + ican/icac/ican_/skew/skew_ (5) + cacb/caca/caca_
	   (branch()'s CA-CB bond length and the CA-CA fling lengths) +
	   hbond_cutoff (energy.c: 49).  Without the last four the device reads
	   BSS zeros: branch() then returns (0,0,0) and cb collapses bitwise onto
	   ca, the scorer's normalize() divides by that zero vector and the 0*inf
	   sNaN (0x7FFFFFFF on this stack) poisons aat[1].g; hbond_cutoff 0 drops
	   the hbond term entirely. */
	d_frames = sycl::malloc_shared<double>(48, q);
	if (d_frames != nullptr) {
		const vec3 *fr[13] = {&ca, &h, &n, &c, &o, &ca_, &h_, &n_, &n1, &c1, &n1_, &cn1, &cn1_};
		for (int fvi = 0; fvi < 13; fvi++)
			for (int fci = 0; fci < 3; fci++)
				d_frames[fvi * 3 + fci] = (*fr[fvi])[fci];
		d_frames[39] = ican;
		d_frames[40] = icac;
		d_frames[41] = ican_;
		d_frames[42] = skew;
		d_frames[43] = skew_;
		d_frames[44] = cacb;
		d_frames[45] = caca;
		d_frames[46] = caca_;
		d_frames[47] = hbond_cutoff;
	}

	if (nrep > 1) {
		/* A2-M1: R replicas, one work-item each, in one launch.  The env
		   pointer rides on the chain view; diagnostics stay off (globals
		   NULL) so R work-items cannot race on them. */
		q.parallel_for(sycl::range<1>((size_t)nrep), [=](sycl::id<1> rid) {
			const size_t repi = rid.get(0);
			Chain cview_local = *cview;
			cview_local.adcp_env = &env_all[repi];
			cview_local.aa = d_own_aa_all[repi];
			cview_local.xaa = (triplet *)d_own_xaa_all[repi];
			cview_local.xaa_prev = (triplet *)d_own_xaa_prev_all[repi];
			cview_local.erg = d_own_erg_all[repi];
			Chaint tview_local = *tview;
			tview_local.aat = d_ownc_aat_all[repi];
			tview_local.xaat = (triplet *)d_ownc_xaat_all[repi];
			tview_local.xaat_prev = (triplet *)d_ownc_xaat_prev_all[repi];
			tview_local.ergt = d_ownc_ergt_all[repi];
			Biasmap bview_local = *bview;
			bview_local.distb = d_distb;
			simulation_params spdev_local = *spdev;
			spdev_local.protein_model.sidechain_properties = d_scp;
			adcp_mc_loop(mreps_dev[repi], &cview_local, &tview_local, &bview_local, &spdev_local);
		}).wait_and_throw();
		for (int r = 0; r < nrep; r++) {
			unsigned taken = *ridxs[r];
			fprintf(stderr, "SYCL A2: replica %d draws=%u targetBest=%.17g currIndex=%d\n",
				r, taken, mreps[r].rep->sim.targetBest, mreps[r].rep->currIndex);
		}
	} else
	if (nrep > 1) {
		/* A2-M1: R replicas, one work-item each, one launch.  The env pointer
		   rides the chain view; the diagnostic globals stay untouched (NULL)
		   so R work-items cannot race on them. */
		q.parallel_for(sycl::range<1>((size_t)nrep), [=](sycl::id<1> rid) {
			const size_t repi = rid.get(0);
			Chain cview_local = *cview;
			cview_local.adcp_env = &env_all[repi];
			cview_local.aa = d_own_aa_all[repi];
			cview_local.xaa = (triplet *)d_own_xaa_all[repi];
			cview_local.xaa_prev = (triplet *)d_own_xaa_prev_all[repi];
			cview_local.erg = d_own_erg_all[repi];
			Chaint tview_local = *tview;
			tview_local.aat = d_ownc_aat_all[repi];
			tview_local.xaat = (triplet *)d_ownc_xaat_all[repi];
			tview_local.xaat_prev = (triplet *)d_ownc_xaat_prev_all[repi];
			tview_local.ergt = d_ownc_ergt_all[repi];
			Biasmap bview_local = *bview;
			bview_local.distb = d_distb;
			simulation_params spdev_local = *spdev;
			spdev_local.protein_model.sidechain_properties = d_scp;
			adcp_mc_loop(mreps_dev[repi], &cview_local, &tview_local, &bview_local, &spdev_local);
		}).wait_and_throw();
		for (int r = 0; r < nrep; r++)
			fprintf(stderr, "SYCL A2: replica %d draws=%u targetBest=%.17g currIndex=%d\n",
				r, *ridxs[r], mreps[r].rep->sim.targetBest, mreps[r].rep->currIndex);
	} else
	q.single_task([=]() {
		/* Hand the kernel the RNG pointers.  These are device globals and the
		   host cannot set them (see the note on g_rng_buf_h above). */
		g_randbuf = rbuf;
		g_randidx = ridx;
		g_randcap = rcap;
		adcp_scratch_f64 = scratch_f64;
		adcp_scratch_f32 = scratch_f32;
		adcp_snap = snap;
		if (adcp_snap != NULL) {
			adcp_snap[ADCP_SNAP_TOTAL - 1] = 777;	/* wiring canary */
			adcp_snap[91] = tview->aat[1].g[0];	/* timeline: kernel entry */
			if (d_frames != NULL) {
				vec3 *dg[13] = {&::ca, &::h, &::n, &::c, &::o, &::ca_, &::h_, &::n_, &::n1, &::c1, &::n1_, &::cn1, &::cn1_};
				for (int fvi = 0; fvi < 13; fvi++)
					for (int fci = 0; fci < 3; fci++)
						(*dg[fvi])[fci] = d_frames[fvi * 3 + fci];
				const_cast<double &>(ican) = d_frames[39];
				const_cast<double &>(icac) = d_frames[40];
				const_cast<double &>(ican_) = d_frames[41];
				const_cast<double &>(skew) = d_frames[42];
				const_cast<double &>(skew_) = d_frames[43];
				const_cast<double &>(::cacb) = d_frames[44];
				const_cast<double &>(::caca) = d_frames[45];
				/* caca_ has no reader in the device TU: the device image has no
				   storage for it (cuobjdump), so repointing it faults the
				   kernel (CUDA 700).  Its value still travels in d_frames[46]
				   for the census; no device code reads it. */
				const_cast<double &>(::hbond_cutoff) = d_frames[47];
			}
			/* pointer census: the addresses the kernel actually dereferences,
			   vs the ones the host seeded -- a stale view shows up as a
			   mismatch instead of as mystery bytes. */
			adcp_snap[182] = (double)(unsigned long long)(uintptr_t)tview->aat;
			adcp_snap[183] = (double)(unsigned long long)(uintptr_t)tview->ergt;
			adcp_snap[184] = (double)(unsigned long long)(uintptr_t)cview->erg;
			adcp_snap[185] = (double)(unsigned long long)(uintptr_t)&tview->aat[1].g[0];
			adcp_snap[186] = (double)(unsigned long long)(uintptr_t)tview->aat + (size_t)mrep.ownc.naa * sizeof(AA);
			adcp_snap[187] = (double)(unsigned long long)(uintptr_t)tview->aat - sizeof(AA);
			/* NaN provenance experiment: which device op mints which payload */
			{
				float a = 0.0f, b = 0.0f;
				float div0 = a / b;
				float c = -1.0f;
				float sq = sycl::sqrt(c);
				float big = 3.4028234663852886e38f;
				float ovf = big * big;
				int im = 2147483647;
				float asint;
				__builtin_memcpy(&asint, &im, sizeof asint);
				unsigned long long ud = 0x7fffffffe0000000ULL;
				double dpoison;
				__builtin_memcpy(&dpoison, &ud, sizeof dpoison);
				float fpoison = (float)dpoison;
				unsigned u0, u1, u2, u3, u4;
				__builtin_memcpy(&u0, &div0, sizeof u0);
				__builtin_memcpy(&u1, &sq, sizeof u1);
				__builtin_memcpy(&u2, &ovf, sizeof u2);
				__builtin_memcpy(&u3, &asint, sizeof u3);
				__builtin_memcpy(&u4, &fpoison, sizeof u4);
				adcp_snap[176] = (double)u0;
				adcp_snap[177] = (double)u1;
				adcp_snap[178] = (double)u2;
				adcp_snap[179] = (double)u3;
				adcp_snap[180] = (double)u4;
			}
		}
		adcp_ckpt = ckpt;
		adcp_nan = nan;
		adcp_val = val;
		if (diag) {
			/* A marker per step, so a fault says where it happened rather
			   than only that nothing came back. */
			diag[0] = 10.0;			/* in the kernel */
			diag[1] = (double)spdev->stretch * (double)spdev->pace;
			diag[2] = (double)rdev->stopSignal;
			diag[0] = 11.0;			/* the chain is readable */
			diag[3] = (double)cview->NAA;
			diag[0] = 12.0;			/* the energy graph */
			diag[4] = totenergy(cview);
			diag[0] = 13.0;			/* the grid maps */
			diag[5] = extenergy(cview);
			if (staged) {
				/* Read the RNG state without taking a draw: a diagnostic that
				   consumes one would shift the stream and make the very
				   comparison the run exists for impossible. */
				diag[0] = 14.0;
				diag[6] = (double)ridx[0];
				/* The byte before the array, which the fill block reads. */
				diag[0] = 15.0;
				diag[6] = (double)cview->aa[-1].etc;
				diag[0] = 16.0;
				{
					double e0 = 0.0;
					diag[6] = (double)crankshaft(cview, tview, bview,
								     spdev->amplitude, 0.0, &e0, spdev);
				}
				diag[0] = 17.0;		/* a whole crankshaft returned */
				diag[0] = 18.0;		/* the library table the kernel sees */
				diag[6] = (double)adcp_lib_dev['I' - 'A'].nbRot;
				diag[7] = (double)(adcp_lib_dev['I' - 'A'].coords != NULL);
			}
		}
		/* Rebuild the views from the top-level bases: scalars ride along in the
		   by-value copies, the pointers are re-hung on the translated bases. */
		Chain cview_local = *cview;
		cview_local.adcp_env = NULL;	/* A1 stays on the launch-wide globals */
		cview_local.aa = d_own_aa;
		cview_local.xaa = (triplet *)d_own_xaa;
		cview_local.xaa_prev = (triplet *)d_own_xaa_prev;
		cview_local.erg = d_own_erg;
		Chaint tview_local = *tview;
		tview_local.aat = d_ownc_aat;
		tview_local.xaat = (triplet *)d_ownc_xaat;
		tview_local.xaat_prev = (triplet *)d_ownc_xaat_prev;
		tview_local.ergt = d_ownc_ergt;
		Biasmap bview_local = *bview;
		bview_local.distb = d_distb;
		simulation_params spdev_local = *spdev;
		spdev_local.protein_model.sidechain_properties = d_scp;
		adcp_mc_loop(rdev, &cview_local, &tview_local, &bview_local, &spdev_local);
		if (diag) {
			diag[0] = 20.0;			/* the loop returned */
			diag[7] = (double)rdev->currIndex;
			diag[8] = rdev->sim.targetBest;
			diag[9] = totenergy(cview);
		}
	}).wait_and_throw();

	if (nrep == 1) {
	taken = adcp_rng_taken();
	fprintf(stderr, "SYCL A1: rng draws taken=%zu cap=%zu (steps=%zu, per-step cap %d)\n",
		taken, cap, steps, ADCP_MC_DRAWS_PER_STEP);
	if (taken > cap) {
		fprintf(stderr,
			"SYCL: A1 RNG buffer exhausted -- %zu draws for %zu steps, cap %zu."
			"  Raise ADCP_MC_DRAWS_PER_STEP; this run is not a result.\n",
			taken, steps, cap);
		rc = -2;
	} else {
		/* The fill took cap values out of the host stream and the loop used
		   taken of them; discarding the rest leaves the stream exactly where
		   the host loop would have left it. */
		for (i = taken; i < cap; i++)
			(void)rand();
	}

	}
	if (nrep == 1) {
	mrep.store(rep);
	mpar.store(sim_params);
	mrep.own.store(chain);
	mrep.ownc.store(chaint);
	}

	if (ckpt != nullptr)
		fprintf(stderr, "SYCL A1: checkpoint %d, first NaN at %d (-1 = none)\n", *ckpt,
			nan != nullptr ? *nan : -1);
	if (val != nullptr) {
		unsigned long long uv;
		__builtin_memcpy(&uv, val, sizeof uv);
		fprintf(stderr, "SYCL A1: value at that point: %.17g 0x%016llx (host RAND_MAX %d, 2/RAND_MAX %.17g)\n",
			*val, uv, RAND_MAX, 2.0 / (double)RAND_MAX);
	}
	{
		fprintf(stderr, "SYCL A1: snap canary=%.17g snap[0..2]=%.17g %.17g %.17g\n",
			snap[ADCP_SNAP_TOTAL - 1], snap[0], snap[1], snap[2]);
		fprintf(stderr, "SYCL A1: g[0] timeline: after-seed=%.17g kernel-entry=%.17g crankshaft-pre-allowed=%.17g at-4014=%.17g post-move=%.17g allowed-top-volatile=%.17g\n",
			snap[90], snap[91], snap[160], snap[162], snap[161], snap[163]);
		fprintf(stderr, "SYCL A1: chi1 timeline: host-src=%.17g crank-after-chiblock=%.17g acidate-pre-gammalate=%.17g\n",
			snap[195], snap[192], snap[193]);
		{
			static const char *fn[9] = {"00", "01", "02", "10", "11", "12", "20", "21", "22"};
			for (int z = 0; z < 9; z++) {
				double vb = snap[218 + z], va = snap[227 + z], vp = snap[236 + z], vr = snap[254 + z];
				unsigned long long ub, ua, up, ur;
				__builtin_memcpy(&ub, &vb, sizeof ub);
				__builtin_memcpy(&ua, &va, sizeof ua);
				__builtin_memcpy(&up, &vp, sizeof up);
				__builtin_memcpy(&ur, &vr, sizeof ur);
				fprintf(stderr, "SYCL A1: frame[%s] pre-rot=%.17g/%llx post-rot=%.17g/%llx | chain.xaa_prev[src]=%.17g/%llx chain.xaa[1]=%.17g/%llx\n",
					fn[z], vb, ub, va, ua, vp, up, vr, ur);
			}
		}
		{
			/* which slots did the kernel actually write? */
			int shown = 0;
			for (int z = 0; z < ADCP_SNAP_TOTAL && shown < 96; z++) {
				if (z == 164 || z == 195 || z == 196)
					continue;	/* legitimately written host-side */
				if (snap[z] != -12345.0) {
					unsigned long long ub;
					__builtin_memcpy(&ub, &snap[z], sizeof ub);
					fprintf(stderr, "SYCL A1: snap[%d] = %.17g 0x%016llx\n", z, snap[z], ub);
					shown++;
				}
			}
			if (shown == 0)
				fprintf(stderr, "SYCL A1: no snap slots were written by the kernel\n");
		}
		fprintf(stderr, "SYCL A1: SCRot diag: SCRot=%d nbRot=%d nbAtoms=%d clamp-fired=%d id='%c' num=%d\n",
			(int)snap[170], (int)snap[171], (int)snap[172], (int)snap[173],
			(int)snap[174] >= 32 && (int)snap[174] < 127 ? (int)snap[174] : '?', (int)snap[175]);
		{
			unsigned long long a1, a2, a3, a4;
			__builtin_memcpy(&a1, &snap[182], sizeof a1);
			__builtin_memcpy(&a2, &snap[183], sizeof a2);
			__builtin_memcpy(&a3, &snap[184], sizeof a3);
			__builtin_memcpy(&a4, &snap[185], sizeof a4);
			fprintf(stderr, "SYCL A1: kernel ptrs: chaint.aat=%llx chaint.ergt=%llx chain.erg=%llx &aat[1].g=%llx\n",
				a1, a2, a3, a4);
			fprintf(stderr, "SYCL A1: host   ptrs: ownc.aat=%llx (range %llx..%llx) ownc.ergt=%llx own.erg=%llx\n",
				(unsigned long long)(uintptr_t)mrep.ownc.aat,
				(unsigned long long)(uintptr_t)mrep.ownc.aat,
				(unsigned long long)(uintptr_t)(mrep.ownc.aat + chain->NAA),
				(unsigned long long)(uintptr_t)mrep.ownc.ergt,
				(unsigned long long)(uintptr_t)mrep.own.erg);
		fprintf(stderr, "SYCL A1: nanbits: 0/0=%08x sqrt(-1)=%08x overflow=%08x (float)INT_MAX=%08x poison->float=%08x\n",
			(unsigned)snap[176], (unsigned)snap[177], (unsigned)snap[178],
			(unsigned)snap[179], (unsigned)snap[180]);
		if ((int)snap[130] != 0 || (int)snap[131] != 0) {
			/* the transform-write probe fired: mat (12), coords row (3), minted tc (1) */
			for (int z = 0; z < 12; z++) {
				double v = snap[132 + z];
				unsigned long long ub;
				__builtin_memcpy(&ub, &v, sizeof ub);
				fprintf(stderr, "SYCL A1: tcmat[%d] = %.17g 0x%016llx\n", z, v, ub);
			}
			for (int z = 0; z < 3; z++) {
				double v = snap[144 + z];
				unsigned long long ub;
				__builtin_memcpy(&ub, &v, sizeof ub);
				fprintf(stderr, "SYCL A1: tccoords[%d] = %.17g 0x%016llx\n", z, v, ub);
			}
			{
				double v = snap[150];
				unsigned long long ub;
				__builtin_memcpy(&ub, &v, sizeof ub);
				fprintf(stderr, "SYCL A1: minted tc = %.17g 0x%016llx (i=%d j=%d)\n", v, ub, (int)snap[130], (int)snap[131]);
			}
		}
		}
	}
	/* A1 5.1: the scoreSideChain (PRO path) probe results. */
	if (snap != nullptr) {
	if (snap[92] != -12345.0) {
		fprintf(stderr, "SYCL A1: SC entry (last call before freeze): id='%c' num=%d nbRot=%d nbAtoms=%d entry-atoms-bad=%d\n",
			(int)snap[92] >= 32 && (int)snap[92] < 127 ? (int)snap[92] : '?',
			(int)snap[93], (int)snap[94], (int)snap[95], (int)snap[96]);
		{
			static const char *san[8] = {"h", "n", "ca", "c", "o", "cb", "g", "g2"};
			for (int at = 0; at < 8; at++) {
				double x = snap[97 + at * 3], y = snap[98 + at * 3], z = snap[99 + at * 3];
				if (x == -12345.0)
					continue;
				fprintf(stderr, "SYCL A1: SC entry %s = %.17g %.17g %.17g\n", san[at], x, y, z);
			}
		}
		fprintf(stderr, "SYCL A1: SC lib: charges[0]=%.17g atypes[0]=%d row0=%.17g %.17g %.17g ptr=%llx\n",
			snap[209], (int)snap[210], snap[248], snap[249], snap[250],
			(unsigned long long)snap[251]);
	}
	if (snap[148] != -12345.0 && snap[148] != 0.0) {
		static const char *stname[7] = {"", "mat-bad", "coords-bad", "tc-bad(inputs-fine)", "v1-bad", "v2-bad", "v3-bad"};
		int st = (int)snap[148];
		fprintf(stderr, "SYCL A1: SC stage %d (%s) idx=%.3f\n", st,
			st >= 1 && st <= 6 ? stname[st] : "?", snap[149]);
		for (int z = 0; z < 12; z++) {
			double v = snap[z < 9 ? 121 + z : 164 + (z - 9)];
			unsigned long long ub;
			__builtin_memcpy(&ub, &v, sizeof ub);
			fprintf(stderr, "SYCL A1: SC mat[%d] = %.17g 0x%016llx\n", z, v, ub);
		}
		for (int z = 0; z < 3; z++) {
			double v = snap[167 + z];
			unsigned long long ub;
			__builtin_memcpy(&ub, &v, sizeof ub);
			fprintf(stderr, "SYCL A1: SC coordsrow[%d] = %.17g 0x%016llx\n", z, v, ub);
		}
		for (int z = 0; z < 3; z++) {
			double v = snap[263 + z];
			unsigned long long ub;
			__builtin_memcpy(&ub, &v, sizeof ub);
			fprintf(stderr, "SYCL A1: SC minted tc[%d] = %.17g 0x%016llx (f32 bits %08x)\n", z, v, ub, (unsigned)snap[266 + z]);
		}
		for (int z = 0; z < 9; z++)
			fprintf(stderr, "SYCL A1: SC frame vec[%d] = %.17g\n", z, snap[269 + z]);
	}
	if (snap[153] != -12345.0)
		fprintf(stderr, "SYCL A1: SC PRO g-write: raw SCRot=%d nbRot=%d source-f32-bits=%08x promoted=%.17g bestScore=%.17g score=%.17g\n",
			(int)snap[153], (int)snap[154], (unsigned)snap[155], snap[156], snap[157], snap[158]);
	if (snap[188] != -12345.0)
		fprintf(stderr, "SYCL A1: SC sqrt-arg: site=%.0f arg=%.17g arg-f32-bits=%08x\n",
			snap[188], snap[189], (unsigned)snap[190]);
	}
	if (snap != nullptr && snap[0] == 4014) {
		/* The sweep fired: print the firing residue and both neighbours, value
		   and bits.  0x7ff8000000000000 = computed quiet NaN; anything with a
		   payload or an address-like pattern = stomped memory. */
		static const char *atom_names[8] = {"h", "n", "ca", "c", "o", "cb", "g", "g2"};
		for (int b = 0; b < 3; b++) {
			double *B = snap + 4 + b * 26;
			int rres = (int)snap[1] - 1 + b;
			if ((double)(int)B[0] == -12345) {
				fprintf(stderr, "SYCL A1: snap res %d: (out of range)\n", rres);
				continue;
			}
			fprintf(stderr, "SYCL A1: snap res %d id '%c' etc %d\n", rres,
				(int)B[0] >= 32 && (int)B[0] < 127 ? (int)B[0] : '?', (int)B[1]);
			for (int at2 = 0; at2 < 8; at2++)
				for (int c = 0; c < 3; c++) {
					double v = B[2 + at2 * 3 + c];
					unsigned long long u;
					__builtin_memcpy(&u, &v, sizeof u);
					fprintf(stderr, "SYCL A1: snap res %d %s[%d] = %.17g  0x%016llx\n",
						rres, atom_names[at2], c, v, u);
				}
		}
	}
	{
		long bad = 0;
		size_t k, n = (size_t)chain->NAA * (size_t)chain->NAA;
		for (k = 0; k < n; k++)
			if (chain->erg[k] != chain->erg[k])
				bad++;
		fprintf(stderr, "SYCL A1: erg NaN after launch: %ld of %zu\n", bad, n);
	}
	if (diag != nullptr) {
		fprintf(stderr,
			"SYCL A1: marker %g rng taken %zu of cap %zu | stretch*pace %g entry stopSignal %g\n"
			"SYCL A1: dev  chain NAA %g totE %g extE %g one_draw %g currIndex %g targetBest %g post_totE %g\n"
			"SYCL A1: host totE %g extE %g locE %g | host g_sim.targetBest %g currTargetEnergy %g\n",
			diag[0], taken, cap, diag[1], diag[2],
			diag[3], diag[4], diag[5], diag[6], diag[7], diag[8], diag[9],
			totenergy(chain), extenergy(chain), locenergy(chain),
			rep->sim.targetBest, rep->sim.currTargetEnergy);
		sycl::free(diag, q);
	}
	if (ckpt != nullptr)
		sycl::free(ckpt, q);
	if (nan != nullptr)
		sycl::free(nan, q);
	if (val != nullptr)
		sycl::free(val, q);

	if (cview) sycl::free(cview, q);
	if (tview) sycl::free(tview, q);
	if (bview) sycl::free(bview, q);
	mrep.release(q);
	mpar.release(q);
	mbias.release(q);
	return rc;

fail:
	if (cview) sycl::free(cview, q);
	if (tview) sycl::free(tview, q);
	if (bview) sycl::free(bview, q);
	mrep.release(q);
	mpar.release(q);
	mbias.release(q);
	fprintf(stderr, "SYCL: A1 device run could not be set up (out of shared memory?)\n");
	return -1;
}

#endif /* USE_SYCL */
