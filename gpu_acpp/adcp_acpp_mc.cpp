/* M4a-1 resident multi-replica SYCL MC docking CLI (adcp_acpp_mc).
 *
 * Loads the receptor + peptide through the C99 host bridge, uploads every
 * pointer-free POD table once, and runs the resident chunked MC engine with
 * zero host<->device state copies between chunks.  Defaults to RepsPerWg=1
 * (WG=32, one warp = one replica = one work-group with tight loop bounds and 4x
 * less shared memory) on every device; --wg 128 selects RepsPerWg=4 (WG=128) on
 * a GPU with 32-lane sub-groups for A/B comparison.  Supports exact FP64 and
 * pure-FP32 (mode 3) scoring.
 */
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acpp_mc_engine.hpp"
#include "acpp_host_bridge.h"

using namespace adcp_acpp;

namespace {

struct Options {
	std::string dir = "/home/jh-li/adcp-test/3NJG";
	std::string seq = "pqiinrp";
	int replicas = 16;
	int steps = 10000;
	unsigned seed = 424242;
	std::string mode = "fast";
	std::string precision = "fp32";
	int chunk = 1000;
	int wg = 0;
	std::string out;
	bool bench = false;
	bool same_init = false;
};

Options parse(int argc, char **argv)
{
	Options o;
	for (int i = 1; i < argc; ++i) {
		std::string a = argv[i];
		auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
		if (a == "--dir") o.dir = next();
		else if (a == "--seq") o.seq = next();
		else if (a == "--replicas") o.replicas = std::atoi(next().c_str());
		else if (a == "--steps") o.steps = std::atoi(next().c_str());
		else if (a == "--seed") o.seed = (unsigned)std::strtoul(next().c_str(), nullptr, 10);
		else if (a == "--mode") o.mode = next();
		else if (a == "--precision") o.precision = next();
		else if (a == "--chunk") o.chunk = std::atoi(next().c_str());
		else if (a == "--wg") o.wg = std::atoi(next().c_str());
		else if (a == "--out") o.out = next();
		else if (a == "--bench") o.bench = true;
		else if (a == "--same-init") o.same_init = true;
		else { std::fprintf(stderr, "unknown option: %s\n", a.c_str()); std::exit(2); }
	}
	return o;
}

struct RunResult {
	double wall_sec = 0.0;
	int reps_per_wg = 1;
	int sg_size = 0;
};

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg>
RunResult run_engine(sycl::queue &q, const AcHostDocking &init,
                     const std::vector<AcReplicaInit> &rep_inits, int R, AcMcConfig cfg,
                     unsigned seed, std::vector<AcReplicaState> &reps_out)
{
	RunResult rr;
	rr.reps_per_wg = RepsPerWg;
	using T = AcTypes<Real>;

	/* Host-side resident state (aggregate init: AcPhiloxRng has no default ctor).
	   Built in FP64 then packed once to the device precision (identity for FP64). */
	std::vector<typename T::ReplicaState> reps;
	reps.reserve(R);
	std::vector<typename T::Frames> frames;
	frames.reserve(R);
	std::vector<AcReplicaWorkT<Real>> work(R);
	for (int r = 0; r < R; ++r) {
		const AcReplicaInit &ri = rep_inits[rep_inits.size() == (size_t)R ? (size_t)r : 0];
		const double T0 = ri.tot_internal + ri.ext_energy;
		const double S0 = 0.25 * T0 + 0.75 * ri.ext_energy;
		AcReplicaState s{ri.start, ri.start, AcPhiloxRng(seed, (uint32_t)r),
		                 ri.tot_internal, ri.ext_energy, {0},
		                 0, 0, 0, 0, {0}, ACPP_POOL_EMPTY,
		                 cfg.ext_k_start, cfg.ext_k_end, ACPP_POOL_EMPTY, S0,
		                 0, 0, 0, 0, 0, 0, 0, 0, 0};
		for (int j = 0; j < ACPP_MAX_NAA; ++j) s.cur_ade[j] = ri.start.erg[0][j];
		/* All 11 slots start empty (rank_s = 9999) holding the init pose+frames,
		   exactly like adcp_mc_loop's swapChains/swapEnergy initialization. */
		for (int k = 0; k < ACPP_POOL_SLOTS; ++k) {
			s.pool[k].state = ri.start;
			s.pool[k].frames = ri.frames;
			s.pool[k].rank_s = ACPP_POOL_EMPTY;
			s.pool[k].tot_e = 0.0;
			s.pool[k].ext_e = 0.0;
			s.pool[k].valid = 0;
		}
		reps.push_back(acpp_pack_replica<Real>(s));
		frames.push_back(acpp_pack_frames<Real>(ri.frames));
	}

	/* Device uploads (one time). */
	const size_t npts = init.npts;
	std::vector<MapT> maps(9 * npts);
	for (size_t i = 0; i < maps.size(); ++i) maps[i] = static_cast<MapT>(init.maps[i]);
	MapT *dm = sycl::malloc_device<MapT>(maps.size(), q);
	q.memcpy(dm, maps.data(), maps.size() * sizeof(MapT)).wait();
	using Ed = sycl::vec<MapT, 2>;
	std::vector<Ed> ed(npts);
	for (size_t i = 0; i < npts; ++i)
		ed[i] = Ed(static_cast<MapT>(init.maps[7 * npts + i]),
		           static_cast<MapT>(init.maps[8 * npts + i]));
	Ed *de = sycl::malloc_device<Ed>(npts, q);
	q.memcpy(de, ed.data(), npts * sizeof(Ed)).wait();

	DeviceGridView<MapT> grid{};
	grid.NX = init.grid.NX; grid.NY = init.grid.NY; grid.NZ = init.grid.NZ;
	grid.planeXY = init.grid.planeXY; grid.gridTotal = init.grid.gridTotal;
	grid.centerX = init.grid.centerX; grid.centerY = init.grid.centerY; grid.centerZ = init.grid.centerZ;
	grid.invSpacing = init.grid.invSpacing;
	grid.gridHalfX = init.grid.gridHalfX; grid.gridHalfY = init.grid.gridHalfY; grid.gridHalfZ = init.grid.gridHalfZ;
	grid.gridMaxX = init.grid.gridMaxX; grid.gridMaxY = init.grid.gridMaxY; grid.gridMaxZ = init.grid.gridMaxZ;
	grid.centerX_f = static_cast<float>(init.grid.centerX);
	grid.centerY_f = static_cast<float>(init.grid.centerY);
	grid.centerZ_f = static_cast<float>(init.grid.centerZ);
	grid.invSpacing_f = static_cast<float>(init.grid.invSpacing);
	grid.gridHalfX_f = static_cast<float>(init.grid.gridHalfX);
	grid.gridHalfY_f = static_cast<float>(init.grid.gridHalfY);
	grid.gridHalfZ_f = static_cast<float>(init.grid.gridHalfZ);
	grid.gridMaxX_f = static_cast<float>(init.grid.gridMaxX);
	grid.gridMaxY_f = static_cast<float>(init.grid.gridMaxY);
	grid.gridMaxZ_f = static_cast<float>(init.grid.gridMaxZ);
	for (int t = 0; t < ACPP_NUM_ATOM_MAPS; ++t) grid.atom_maps[t] = dm + (size_t)t * npts;
	grid.ed_map = de;

	const typename T::Params h_params = acpp_pack_params<Real>(init.params);
	const typename T::Rama h_rama = acpp_pack_rama<Real>(init.rama);
	const typename T::Geom h_geom = acpp_pack_geom<Real>(init.geom);
	const typename T::TransPts h_transpts = acpp_pack_transpts<Real>(init.transpts);

	AcRotamerTable *dt = sycl::malloc_device<AcRotamerTable>(1, q);
	typename T::Params *dp = sycl::malloc_device<typename T::Params>(1, q);
	typename T::Rama *dr = sycl::malloc_device<typename T::Rama>(1, q);
	typename T::Geom *dg = sycl::malloc_device<typename T::Geom>(1, q);
	AcMcMoveParams *dmove = sycl::malloc_device<AcMcMoveParams>(1, q);
	typename T::TransPts *dtranspts = sycl::malloc_device<typename T::TransPts>(1, q);
	typename T::ReplicaState *dreps = sycl::malloc_device<typename T::ReplicaState>(R, q);
	typename T::Frames *dframes = sycl::malloc_device<typename T::Frames>(R, q);
	AcReplicaWorkT<Real> *dwork = sycl::malloc_device<AcReplicaWorkT<Real>>(R, q);
	q.memcpy(dt, &init.rot, sizeof(init.rot));
	q.memcpy(dp, &h_params, sizeof(h_params));
	q.memcpy(dr, &h_rama, sizeof(h_rama));
	q.memcpy(dg, &h_geom, sizeof(h_geom));
	q.memcpy(dmove, &init.move, sizeof(init.move));
	q.memcpy(dtranspts, &h_transpts, sizeof(h_transpts));
	q.memcpy(dreps, reps.data(), (size_t)R * sizeof(typename T::ReplicaState));
	q.memcpy(dframes, frames.data(), (size_t)R * sizeof(typename T::Frames));
	q.memcpy(dwork, work.data(), (size_t)R * sizeof(AcReplicaWorkT<Real>));
	q.wait();

	/* Resident chunked run: state never leaves the device between chunks. */
	const auto t0 = std::chrono::steady_clock::now();
	for (int start = 0; start < cfg.total_steps; start += cfg.chunk_steps) {
		cfg.start_step = start;
		cfg.num_steps_this_chunk = std::min(cfg.chunk_steps, cfg.total_steps - start);
		launch_mc_chunk<MapT, Real, F32Mode, RepsPerWg>(
			q, grid, dt, dp, dr, dg, dmove, dtranspts, dreps, dframes, dwork, cfg, R);
	}
	q.wait();
	const auto t1 = std::chrono::steady_clock::now();
	rr.wall_sec = std::chrono::duration<double>(t1 - t0).count();

	q.memcpy(reps.data(), dreps, (size_t)R * sizeof(typename T::ReplicaState)).wait();
	std::vector<AcReplicaState> out;
	out.reserve(R);
	for (int r = 0; r < R; ++r) out.push_back(acpp_unpack_replica<Real>(reps[r]));
	reps_out = std::move(out);

	sycl::free(dm, q); sycl::free(de, q); sycl::free(dt, q); sycl::free(dp, q);
	sycl::free(dr, q); sycl::free(dg, q); sycl::free(dmove, q); sycl::free(dtranspts, q);
	sycl::free(dreps, q); sycl::free(dframes, q); sycl::free(dwork, q);
	return rr;
}

bool is_finite_val(double x) { return std::isfinite(x); }

} // namespace

int main(int argc, char **argv)
{
	Options o = parse(argc, argv);
	const bool fp32 = (o.precision == "fp32");
	const bool fast = (o.mode == "fast");
	if (o.replicas < 1 || o.steps < 1 || o.chunk < 1) {
		std::fprintf(stderr, "replicas/steps/chunk must be >= 1\n");
		return 2;
	}

	AcHostDocking init;
	const int n_init = o.same_init ? 1 : o.replicas;
	std::vector<AcReplicaInit> rep_inits((size_t)n_init);
	if (acpp_host_init_docking_multi(o.dir.c_str(), o.seq.c_str(), o.seed,
	                                 n_init, &init, rep_inits.data()) != 0) {
		std::fprintf(stderr, "host init failed\n");
		return 1;
	}

	sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
	const auto dev = q.get_device();
	const bool gpu = dev.is_gpu();
	const auto sg_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
	int sg_size = sg_sizes.empty() ? 0 : (int)sg_sizes.back();
	for (int s : sg_sizes) if (s == 32) sg_size = 32;

	int reps_per_wg = 1; /* default: 1 warp = 1 replica = 1 work-group (tight loops, 4x less SMEM) */
	if (gpu && sg_size == 32 && o.wg == 128) reps_per_wg = 4; /* A/B comparison: --wg 128 */
	if (o.wg == 32) reps_per_wg = 1;
	if (!gpu) reps_per_wg = 1; /* CPU host path: one replica per work-group */
	const int wg = ACPP_MC_LANES * reps_per_wg;

	AcMcConfig cfg{};
	cfg.total_steps = o.steps;
	cfg.chunk_steps = o.chunk;
	cfg.transopt_fast = fast ? 1 : 0;
	cfg.beta = 1.0;
	cfg.ext_k_start = 0.5;
	cfg.ext_k_end = 1.0;

	std::printf("Device: %s | gpu=%d sg_size=%d RepsPerWg=%d WG=%d\n",
	            dev.get_info<sycl::info::device::name>().c_str(), (int)gpu, sg_size,
	            reps_per_wg, wg);
	std::printf("R=%d steps=%d mode=%s precision=%s chunk=%d seq=%s grid=%dx%dx%d\n",
	            o.replicas, o.steps, o.mode.c_str(), o.precision.c_str(), o.chunk,
	            o.seq.c_str(), init.grid.NX, init.grid.NY, init.grid.NZ);

	std::vector<AcReplicaState> reps;
	RunResult rr;
	if (fp32) {
		if (reps_per_wg == 4) rr = run_engine<float, float, true, 4>(q, init, rep_inits, o.replicas, cfg, o.seed, reps);
		else rr = run_engine<float, float, true, 1>(q, init, rep_inits, o.replicas, cfg, o.seed, reps);
	} else {
		if (reps_per_wg == 4) rr = run_engine<double, double, false, 4>(q, init, rep_inits, o.replicas, cfg, o.seed, reps);
		else rr = run_engine<double, double, false, 1>(q, init, rep_inits, o.replicas, cfg, o.seed, reps);
	}

	/* Aggregate statistics. */
	uint64_t accept = 0, reject = 0;
	int nan_inf = 0;
	double best_s = 1e300, best_ext = 0.0;
	std::vector<double> per_rep_best;
	for (int r = 0; r < o.replicas; ++r) {
		accept += reps[r].accept_crank + reps[r].accept_trans;
		reject += reps[r].reject_crank + reps[r].reject_trans;
		if (!is_finite_val(reps[r].cur_tot_internal) || !is_finite_val(reps[r].cur_ext_e)
		    || !is_finite_val(reps[r].best_rank_s)) ++nan_inf;
		per_rep_best.push_back(reps[r].best_rank_s);
		for (int k = 0; k < ACPP_POOL_SLOTS; ++k) {
			const AcPoolSlot &s = reps[r].pool[k];
			if (!s.valid) continue;
			if (!is_finite_val(s.rank_s) || !is_finite_val(s.ext_e) || !is_finite_val(s.tot_e)) ++nan_inf;
			if (s.rank_s < best_s) { best_s = s.rank_s; best_ext = s.ext_e; }
		}
	}
	std::sort(per_rep_best.begin(), per_rep_best.end());
	const double median_s = per_rep_best.empty() ? 0.0
		: per_rep_best[per_rep_best.size() / 2];
	const double accept_rate = (double)accept / (double)((uint64_t)o.replicas * o.steps);
	const double steps_per_s = rr.wall_sec > 0 ? (double)o.replicas * o.steps / rr.wall_sec : 0.0;

	std::printf("wall=%.3f s | total_steps/s=%.1f | accept_rate=%.4f (accept=%llu reject=%llu)\n",
	            rr.wall_sec, steps_per_s, accept_rate,
	            (unsigned long long)accept, (unsigned long long)reject);
	std::printf("best_S=%.4f median_S=%.4f best_extE=%.4f | NaN/Inf=%d\n",
	            best_s, median_s, best_ext, nan_inf);

	int pdb_models = 0;
	if (!o.out.empty() && !o.bench) {
		for (int r = 0; r < o.replicas; ++r) {
			char path[1024];
			std::snprintf(path, sizeof(path), "%s_%d.pdb", o.out.c_str(), r + 1);
			int n = acpp_host_write_replica_pdb(path, o.seq.c_str(), reps[r].pool, ACPP_POOL_SLOTS);
			if (n > 0) pdb_models += n;
		}
		std::printf("wrote %d PDB models across %d replicas (prefix %s)\n",
		            pdb_models, o.replicas, o.out.c_str());
	}

	acpp_host_free_docking(&init);
	if (nan_inf > 0) { std::fprintf(stderr, "FAIL: NaN/Inf detected\n"); return 1; }
	return 0;
}