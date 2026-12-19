/* M4a-2 exact 50-step consecutive MC trajectory parity replay.
 *
 * Loads the orig2019 and fast reference dumps produced by m4_parity_ref.c and
 * replays each through acpp_mc_step_device<double, double, false, 1,
 * AcMoveTapeRng> -- the SAME single-call-site flat phase loop the M4a-1 CLI
 * uses, with zero duplicated MC logic.  The recorded rand() tape is consumed
 * verbatim, so every proposal, Metropolis draw, and pool toss matches the CPU
 * bit for bit.  Per-step checkpoints are recorded after each of the 50 steps
 * and compared against the reference at EVERY step, plus the final state.
 *
 * Usage: m4_parity_{omp,generic,asan} ORIG.bin FAST.bin
 */
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acpp_mc_engine.hpp"
#include "m4_parity_types.h"

using namespace adcp_acpp;

namespace {

struct RefDump {
	AcM4Header hdr;
	std::vector<int32_t> draws;
	std::vector<double> maps;
};

bool load_dump(const char *path, RefDump &out)
{
	FILE *f = std::fopen(path, "rb");
	if (!f) { std::fprintf(stderr, "cannot open %s\n", path); return false; }
	if (std::fread(&out.hdr, sizeof(out.hdr), 1, f) != 1) { std::fclose(f); return false; }
	if (out.hdr.magic != ACPP_M4_MAGIC) { std::fprintf(stderr, "bad magic in %s\n", path); std::fclose(f); return false; }
	out.draws.resize(out.hdr.num_draws);
	if (out.hdr.num_draws > 0
	    && std::fread(out.draws.data(), sizeof(int32_t), out.hdr.num_draws, f) != (size_t)out.hdr.num_draws) {
		std::fclose(f); return false;
	}
	out.maps.resize(9 * out.hdr.npts);
	if (std::fread(out.maps.data(), sizeof(double), out.maps.size(), f) != out.maps.size()) {
		std::fclose(f); return false;
	}
	std::fclose(f);
	return true;
}

/* Per-step checkpoint recorder kernel.  RepsPerWg=1 (WG=32): one cooperative
   team drives one replica through 50 consecutive steps, exactly the resident
   chunk loop, but with a shared CPU rand() tape and a checkpoint write after
   every step.  The MC step itself is acpp_mc_step_device -- no logic here. */
template <typename MapT>
class M4ParityKernel;

template <typename MapT>
void run_parity(sycl::queue &q, const RefDump &ref, AcMcConfig cfg,
                std::vector<AcM4StepCheck> &checks_out, AcReplicaState &rep_out,
                AcReplicaFrames &frames_out)
{
	constexpr int RepsPerWg = 1;
	constexpr int wg = ACPP_MC_LANES * RepsPerWg;
	const AcM4Header &h = ref.hdr;

	/* Host resident state, initialized to the authentic adcp_mc_loop start:
	   targetBest=99999, lastTargetEnergy=9999, mutateIndex=-999999, swapInd=0,
	   external_k[0]=0.5, base external_k=1.0, pool from the PRE-transmutate pose. */
	AcReplicaState r{{}, {}, AcPhiloxRng(0, 0), 0.0, 0.0, {}, 0, 0, 0, 0, {}, 0.0,
	                 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
	r.cur = h.start;
	r.trial = h.start;
	r.cur_tot_internal = h.init_tot_internal;
	r.cur_ext_e = h.init_ext_e;
	for (int j = 0; j < ACPP_MAX_NAA; ++j) r.cur_ade[j] = h.start.erg[0][j];
	r.accept_crank = r.reject_crank = r.accept_trans = r.reject_trans = 0;
	for (int k = 0; k < ACPP_POOL_SLOTS; ++k) {
		r.pool[k].state = h.pool_start;
		r.pool[k].frames = h.pool_frames;
		r.pool[k].rank_s = ACPP_POOL_EMPTY;
		r.pool[k].tot_e = 0.0;
		r.pool[k].ext_e = 0.0;
		r.pool[k].valid = 0;
	}
	r.best_rank_s = 99999.0;
	r.cur_ext_k = cfg.ext_k_start;
	r.base_ext_k = cfg.ext_k_end;
	r.target_best = 99999.0;
	r.last_target_e = 9999.0;
	r.stuckcount = 0;
	r.swap_ind = 0;
	r.reset_index = r.best_index = r.last_index = r.last_good_index = 0;
	r.mutate_index = -999999;
	r.moved = 0;
	r.stopped = 0;

	AcReplicaFrames fr = h.frames;
	AcReplicaWork w{};
	/* BugCompat parity scratch: seed persistent ergt from the reference's
	   chaint->ergt at step 1, and chaint_aa from the post-transmutate pose. */
	std::memcpy(w.ergt, h.init_ergt, sizeof(w.ergt));
	for (int i = 0; i < ACPP_MAX_NAA; ++i) w.chaint_aa[i] = h.start.aa[i];

	/* Device uploads. */
	const size_t npts = h.npts;
	std::vector<MapT> maps(9 * npts);
	for (size_t i = 0; i < maps.size(); ++i) maps[i] = static_cast<MapT>(ref.maps[i]);
	MapT *dm = sycl::malloc_device<MapT>(maps.size(), q);
	q.memcpy(dm, maps.data(), maps.size() * sizeof(MapT)).wait();
	using Ed = sycl::vec<MapT, 2>;
	std::vector<Ed> ed(npts);
	for (size_t i = 0; i < npts; ++i)
		ed[i] = Ed(static_cast<MapT>(ref.maps[7 * npts + i]), static_cast<MapT>(ref.maps[8 * npts + i]));
	Ed *de = sycl::malloc_device<Ed>(npts, q);
	q.memcpy(de, ed.data(), npts * sizeof(Ed)).wait();

	DeviceGridView<MapT> grid{};
	grid.NX = h.grid.NX; grid.NY = h.grid.NY; grid.NZ = h.grid.NZ;
	grid.planeXY = h.grid.planeXY; grid.gridTotal = h.grid.gridTotal;
	grid.centerX = h.grid.centerX; grid.centerY = h.grid.centerY; grid.centerZ = h.grid.centerZ;
	grid.invSpacing = h.grid.invSpacing;
	grid.gridHalfX = h.grid.gridHalfX; grid.gridHalfY = h.grid.gridHalfY; grid.gridHalfZ = h.grid.gridHalfZ;
	grid.gridMaxX = h.grid.gridMaxX; grid.gridMaxY = h.grid.gridMaxY; grid.gridMaxZ = h.grid.gridMaxZ;
	for (int t = 0; t < ACPP_NUM_ATOM_MAPS; ++t) grid.atom_maps[t] = dm + (size_t)t * npts;
	grid.ed_map = de;

	AcRotamerTable *dt = sycl::malloc_device<AcRotamerTable>(1, q);
	AcInternalParams *dp = sycl::malloc_device<AcInternalParams>(1, q);
	AcRamaTables *dr = sycl::malloc_device<AcRamaTables>(1, q);
	AcGeomConsts *dg = sycl::malloc_device<AcGeomConsts>(1, q);
	AcMcMoveParams *dmove = sycl::malloc_device<AcMcMoveParams>(1, q);
	AcTransPts *dtranspts = sycl::malloc_device<AcTransPts>(1, q);
	AcReplicaState *dreps = sycl::malloc_device<AcReplicaState>(1, q);
	AcReplicaFrames *dframes = sycl::malloc_device<AcReplicaFrames>(1, q);
	AcReplicaWork *dwork = sycl::malloc_device<AcReplicaWork>(1, q);
	int32_t *ddraws = sycl::malloc_device<int32_t>(ref.draws.size() ? ref.draws.size() : 1, q);
	AcM4StepCheck *dchecks = sycl::malloc_device<AcM4StepCheck>(ACPP_M4_N_STEPS, q);
	q.memcpy(dt, &h.rot, sizeof(h.rot));
	q.memcpy(dp, &h.params, sizeof(h.params));
	q.memcpy(dr, &h.rama, sizeof(h.rama));
	q.memcpy(dg, &h.geom, sizeof(h.geom));
	q.memcpy(dmove, &h.move, sizeof(h.move));
	q.memcpy(dtranspts, &h.transpts, sizeof(h.transpts));
	q.memcpy(dreps, &r, sizeof(r));
	q.memcpy(dframes, &fr, sizeof(fr));
	q.memcpy(dwork, &w, sizeof(w));
	if (!ref.draws.empty()) q.memcpy(ddraws, ref.draws.data(), ref.draws.size() * sizeof(int32_t));
	q.wait();

	const int n_steps = h.n_steps;
	const int num_draws = h.num_draws;
	q.submit([&](sycl::handler &cgh) {
		sycl::local_accessor<double, 1> coords(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS * 3), cgh);
		sycl::local_accessor<double, 1> ef(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), cgh);
		sycl::local_accessor<double, 1> eb(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), cgh);
		sycl::local_accessor<int, 1> indices(sycl::range<1>(RepsPerWg * 3 * ACPP_MAX_ROTAMERS), cgh);
		sycl::local_accessor<int, 1> ords(sycl::range<1>(wg), cgh);
		sycl::local_accessor<int, 1> rot(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<int, 1> cursor(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<int, 1> gflag(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<double, 1> aux(sycl::range<1>(RepsPerWg * 10), cgh);
		sycl::local_accessor<double, 1> scores(sycl::range<1>(wg), cgh);
		sycl::local_accessor<double, 1> best(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<double, 1> prev_h(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<double, 1> prev_cb(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<float, 1> win(sycl::range<1>(RepsPerWg * 12), cgh);
		sycl::local_accessor<float, 1> last(sycl::range<1>(RepsPerWg * 12), cgh);
		sycl::local_accessor<double, 1> center(sycl::range<1>(RepsPerWg * 3), cgh);
		sycl::local_accessor<int, 1> sm_fixed(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<int, 1> sm_ind(sycl::range<1>(RepsPerWg), cgh);
		sycl::local_accessor<int, 1> sm_len(sycl::range<1>(1), cgh);
		sycl::local_accessor<double, 1> sm_loc(sycl::range<1>(wg), cgh);
		sycl::local_accessor<int, 1> sm_bcast(sycl::range<1>(RepsPerWg), cgh);

		cgh.parallel_for<M4ParityKernel<MapT>>(
			sycl::nd_range<1>(sycl::range<1>(wg), sycl::range<1>(wg)),
			[=](sycl::nd_item<1> it) {
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep = lid / ACPP_MC_LANES;
				const int lane = lid % ACPP_MC_LANES;

				McScratchPtrs<double> L;
				L.coords = &coords[0]; L.ef = &ef[0]; L.eb = &eb[0];
				L.indices = &indices[0]; L.aux = &aux[0]; L.scores = &scores[0];
				L.ords = &ords[0]; L.best = &best[0]; L.rot = &rot[0];
				L.win = &win[0]; L.last = &last[0]; L.center = &center[0];
				L.cursor = &cursor[0]; L.sm_fixed = &sm_fixed[0]; L.sm_ind = &sm_ind[0];
				L.sm_len = &sm_len[0]; L.prev_h = &prev_h[0]; L.prev_cb = &prev_cb[0];
				L.gflag = &gflag[0]; L.sm_loc = &sm_loc[0]; L.sm_bcast = &sm_bcast[0];

				AcReplicaState &rr = dreps[0];
				AcReplicaFrames &ff = dframes[0];
				AcReplicaWork &ww = dwork[0];
				AcMoveTapeRng rng{ddraws, 0, num_draws, nullptr, 0};

				for (int s = 0; s < n_steps; ++s) {
				acpp_mc_step_device<MapT, double, false, RepsPerWg, AcMoveTapeRng, true>(
					rr, ff, ww, grid, dt, *dp, *dr, *dg, *dmove, cfg, dtranspts,
					s, rng, it, rep, lane, L);
					if (lane == 0) {
						AcM4StepCheck &ck = dchecks[s];
						ck.accept_crank = (int64_t)rr.accept_crank;
						ck.reject_crank = (int64_t)rr.reject_crank;
						ck.accept_trans = (int64_t)rr.accept_trans;
						ck.draw_cursor = (int64_t)rng.cursor;
						ck.tot_internal = rr.cur_tot_internal;
						ck.ext_e = rr.cur_ext_e;
						ck.rank_s = 0.25 * (rr.cur_tot_internal + rr.cur_ext_e) + 0.75 * rr.cur_ext_e;
						ck.target_best = rr.target_best;
						ck.cur_ext_k = rr.cur_ext_k;
					}
				}
			});
	}).wait();

	checks_out.resize(ACPP_M4_N_STEPS);
	q.memcpy(checks_out.data(), dchecks, ACPP_M4_N_STEPS * sizeof(AcM4StepCheck)).wait();
	q.memcpy(&rep_out, dreps, sizeof(AcReplicaState)).wait();
	q.memcpy(&frames_out, dframes, sizeof(AcReplicaFrames)).wait();

	sycl::free(dm, q); sycl::free(de, q); sycl::free(dt, q); sycl::free(dp, q);
	sycl::free(dr, q); sycl::free(dg, q); sycl::free(dmove, q); sycl::free(dtranspts, q);
	sycl::free(dreps, q); sycl::free(dframes, q); sycl::free(dwork, q);
	sycl::free(ddraws, q); sycl::free(dchecks, q);
}

struct Metrics {
	double max_totE_err = 0, max_extE_err = 0, max_S_err = 0, max_target_err = 0, max_extk_err = 0;
	int cursor_mismatch = 0, accept_mismatch = 0;
	int first_bad_step = -1;
	double final_coord_max = 0, final_frame_max = 0, final_erg_max = 0;
	int scrot_mismatch = 0;
	double pool_rank_err = 0;
	bool pass = true;
};

double absd(double x) { return x < 0 ? -x : x; }

Metrics verify(const RefDump &ref, const std::vector<AcM4StepCheck> &dev,
               const AcReplicaState &rep, const AcReplicaFrames &fr)
{
	Metrics m;
	const AcM4Header &h = ref.hdr;
	const int naa = h.naa;
	for (int s = 0; s < ACPP_M4_N_STEPS; ++s) {
		const AcM4StepCheck &e = h.checks[s];
		const AcM4StepCheck &d = dev[s];
		bool bad = false;
		if (d.accept_crank != e.accept_crank || d.reject_crank != e.reject_crank
		    || d.accept_trans != e.accept_trans) { m.accept_mismatch++; bad = true; }
		if (d.draw_cursor != e.draw_cursor) { m.cursor_mismatch++; bad = true; }
		const double te = absd(d.tot_internal - e.tot_internal);
		const double ee = absd(d.ext_e - e.ext_e);
		const double se = absd(d.rank_s - e.rank_s);
		const double be = absd(d.target_best - e.target_best);
		const double ke = absd(d.cur_ext_k - e.cur_ext_k);
		if (te > m.max_totE_err) m.max_totE_err = te;
		if (ee > m.max_extE_err) m.max_extE_err = ee;
		if (se > m.max_S_err) m.max_S_err = se;
		if (be > m.max_target_err) m.max_target_err = be;
		if (ke > m.max_extk_err) m.max_extk_err = ke;
		if (te > 1e-10 || ee > 1e-10 || se > 1e-10 || be > 1e-10 || ke > 1e-12) bad = true;
		if (bad && m.first_bad_step < 0) m.first_bad_step = s + 1;
		if (bad) m.pass = false;
	}

	/* Final state: coordinates, frames, energy matrix, SCRot. */
	const AcPeptideState &fc = rep.cur;
	const AcPeptideState &rc = h.final_state;
	for (int i = 1; i < naa; ++i) {
		const AcAA &a = fc.aa[i];
		const AcAA &b = rc.aa[i];
		const double *pa[8] = {a.h, a.n, a.ca, a.c, a.o, a.cb, a.g, a.g2};
		const double *pb[8] = {b.h, b.n, b.ca, b.c, b.o, b.cb, b.g, b.g2};
		for (int k = 0; k < 8; ++k)
			for (int d = 0; d < 3; ++d) {
				const double err = absd(pa[k][d] - pb[k][d]);
				if (err > m.final_coord_max) m.final_coord_max = err;
			}
		if (a.SCRot != b.SCRot) m.scrot_mismatch++;
	}
	for (int i = 0; i < naa; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				const double err = absd(fr.xaa[i][a][b] - h.final_frames.xaa[i][a][b]);
				if (err > m.final_frame_max) m.final_frame_max = err;
			}
	for (int c = 0; c <= h.nchains && c < ACPP_MAX_NAA; ++c)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				const double err = absd(fr.xaa_prev[c][a][b] - h.final_frames.xaa_prev[c][a][b]);
				if (err > m.final_frame_max) m.final_frame_max = err;
			}
	for (int i = 0; i < naa; ++i)
		for (int j = 0; j < naa; ++j) {
			const double err = absd(fc.erg[i][j] - rc.erg[i][j]);
			if (err > m.final_erg_max) m.final_erg_max = err;
		}
	for (int k = 0; k < ACPP_POOL_SLOTS; ++k) {
		const double err = absd(rep.pool[k].rank_s - h.pool_rank_s[k]);
		if (err > m.pool_rank_err) m.pool_rank_err = err;
	}
	if (m.final_coord_max > 1e-10 || m.final_frame_max > 1e-10 || m.final_erg_max > 1e-10
	    || m.scrot_mismatch != 0 || m.pool_rank_err > 1e-10)
		m.pass = false;
	return m;
}

void print_table(const char *mode, const Metrics &m)
{
	std::printf("  %-9s steps=%d max_totE_err=%.3e max_extE_err=%.3e max_S_err=%.3e "
	            "final_coord_max=%.3e final_frame_max=%.3e final_erg_max=%.3e "
	            "cursor_mismatch=%d accept_mismatch=%d scrot_mismatch=%d pool_rank_err=%.3e "
	            "max_target_err=%.3e max_extk_err=%.3e %s\n",
	            mode, ACPP_M4_N_STEPS, m.max_totE_err, m.max_extE_err, m.max_S_err,
	            m.final_coord_max, m.final_frame_max, m.final_erg_max,
	            m.cursor_mismatch, m.accept_mismatch, m.scrot_mismatch, m.pool_rank_err,
	            m.max_target_err, m.max_extk_err, m.pass ? "M4 PARITY: PASS" : "M4 PARITY: FAIL");
	if (!m.pass && m.first_bad_step > 0)
		std::printf("    first divergent step: %d\n", m.first_bad_step);
}

} // namespace

int main(int argc, char **argv)
{
	if (argc < 3) {
		std::fprintf(stderr, "usage: %s ORIG.bin FAST.bin\n", argv[0]);
		return 2;
	}
	RefDump orig, fast;
	if (!load_dump(argv[1], orig) || !load_dump(argv[2], fast)) return 1;

	sycl::queue q{sycl::default_selector_v, sycl::property::queue::in_order{}};
	const auto dev = q.get_device();
	std::printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

	bool all_pass = true;
	struct ModeRun { const char *name; RefDump *ref; int fast; };
	ModeRun runs[2] = {{"orig2019", &orig, 0}, {"fast", &fast, 1}};
	for (int mi = 0; mi < 2; ++mi) {
		RefDump &ref = *runs[mi].ref;
		AcMcConfig cfg{};
		cfg.total_steps = ACPP_M4_N_STEPS;
		cfg.chunk_steps = ACPP_M4_N_STEPS;
		cfg.transopt_fast = runs[mi].fast;
		cfg.start_step = 0;
		cfg.num_steps_this_chunk = ACPP_M4_N_STEPS;
		cfg.beta = 1.0;
		cfg.ext_k_start = 0.5;
		cfg.ext_k_end = 1.0;

		std::vector<AcM4StepCheck> checks;
		AcReplicaState rep{{}, {}, AcPhiloxRng(0, 0), 0.0, 0.0, {}, 0, 0, 0, 0, {}, 0.0,
		                   0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
		AcReplicaFrames fr;
		run_parity<double>(q, ref, cfg, checks, rep, fr);
		Metrics m = verify(ref, checks, rep, fr);
		print_table(runs[mi].name, m);
		if (!m.pass) all_pass = false;
	}
	return all_pass ? 0 : 1;
}