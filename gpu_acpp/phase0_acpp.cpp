#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acpp_score_kernel.hpp"
#include "acpp_types.h"

namespace {

static uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t n)
{
	const auto *p = static_cast<const uint8_t *>(ptr);
	for (size_t i = 0; i < n; ++i) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ULL;
	}
	return h;
}

static double lower_gridenergy_e10(double E, int lower_e10)
{
	if (lower_e10) {
		if (E > 10.0) return std::log(E - 9.0) + 10.0;
		return E;
	}
	if (E > 2.718) return std::log(E) + 1.718;
	return E;
}

static bool load_map_file(const std::string &path, size_t npts, int lower_e10,
                          std::vector<double> &dst)
{
	FILE *fp = std::fopen(path.c_str(), "r");
	if (!fp) {
		std::fprintf(stderr, "ERROR: cannot open %s\n", path.c_str());
		return false;
	}
	dst.resize(npts);
	char line[256];
	size_t idx = 0;
	int line_no = 0;
	while (std::fgets(line, sizeof(line), fp)) {
		if (line_no >= 6) {
			if (idx >= npts) break;
			dst[idx++] = lower_gridenergy_e10(std::atof(line), lower_e10);
		}
		++line_no;
	}
	std::fclose(fp);
	if (idx != npts) {
		std::fprintf(stderr, "ERROR: %s had %zu points, expected %zu\n", path.c_str(), idx, npts);
		return false;
	}
	return true;
}

struct ParityStats {
	int total = 0;
	int rot_mismatch = 0;
	int score_fail = 0;
	int coord_fail = 0;
	double max_score_err = 0.0;
	double sum_sq_score_err = 0.0;
	double max_coord_err = 0.0;
	int worst_idx = -1;
	double worst_ref = 0.0;
	double worst_got = 0.0;
	char worst_aa = '?';
	int worst_tag = -1;
};

static ParityStats evaluate_parity(const std::vector<AcSideChainTask> &tasks,
                                   const std::vector<AcSideChainResult> &ref,
                                   const AcSideChainResult *got,
                                   double score_tol, double coord_tol,
                                   int filter_tag = -1)
{
	ParityStats st;
	for (size_t i = 0; i < tasks.size(); ++i) {
		if (filter_tag >= 0 && tasks[i].task_tag != filter_tag) continue;
		st.total++;

		const double serr = std::fabs(got[i].best_score - ref[i].best_score);
		st.sum_sq_score_err += serr * serr;
		if (serr > st.max_score_err) {
			st.max_score_err = serr;
			st.worst_idx = static_cast<int>(i);
			st.worst_ref = ref[i].best_score;
			st.worst_got = got[i].best_score;
			st.worst_aa = tasks[i].aa_id;
			st.worst_tag = tasks[i].task_tag;
		}
		if (serr > score_tol || std::isnan(got[i].best_score)) st.score_fail++;

		const bool same_rot = (got[i].best_rot == ref[i].best_rot);
		if (!same_rot) st.rot_mismatch++;

		if (same_rot && ref[i].best_rot >= 0) {
			double cerr = 0.0;
			for (int d = 0; d < 3; ++d) {
				cerr = std::fmax(cerr, std::fabs(got[i].g[d] - ref[i].g[d]));
				if (ref[i].has_g2) {
					cerr = std::fmax(cerr, std::fabs(got[i].g2[d] - ref[i].g2[d]));
				}
			}
			if (cerr > st.max_coord_err) st.max_coord_err = cerr;
			if (cerr > coord_tol) st.coord_fail++;
		}
	}
	return st;
}

static void print_stats(const char *label, const ParityStats &st)
{
	const double rms = (st.total > 0) ? std::sqrt(st.sum_sq_score_err / st.total) : 0.0;
	const double rot_agree = (st.total > 0) ? (100.0 * (st.total - st.rot_mismatch) / st.total) : 100.0;
	std::printf("  %-26s n=%4d | rot_agree=%6.2f%% (%d mis) | score_max=%.3e rms=%.3e | coord_max=%.3e",
	            label, st.total, rot_agree, st.rot_mismatch, st.max_score_err, rms, st.max_coord_err);
	if (st.worst_idx >= 0 && st.max_score_err > 1e-12) {
		std::printf(" [worst #%d AA=%c tag=%d ref=%.6f got=%.6f]",
		            st.worst_idx, st.worst_aa, st.worst_tag, st.worst_ref, st.worst_got);
	}
	std::printf("\n");
}

template <typename MapT>
struct UploadedGrid {
	adcp_acpp::DeviceGridView<MapT> view{};
	MapT *atom_buf[ACPP_NUM_ATOM_MAPS] = {nullptr};
	sycl::vec<MapT, 2> *ed_buf = nullptr;

	void upload(sycl::queue &q, const AcGridMeta &meta,
	            const std::vector<std::vector<double>> &maps)
	{
		const size_t npts = static_cast<size_t>(meta.NX) * meta.NY * meta.NZ;
		view.NX = meta.NX; view.NY = meta.NY; view.NZ = meta.NZ;
		view.planeXY = meta.planeXY;
		view.gridTotal = meta.gridTotal;
		view.centerX = meta.centerX; view.centerY = meta.centerY; view.centerZ = meta.centerZ;
		view.invSpacing = meta.invSpacing;
		view.gridHalfX = meta.gridHalfX; view.gridHalfY = meta.gridHalfY; view.gridHalfZ = meta.gridHalfZ;
		view.gridMaxX = meta.gridMaxX; view.gridMaxY = meta.gridMaxY; view.gridMaxZ = meta.gridMaxZ;

		std::vector<MapT> tmp(npts);
		for (int t = 0; t < ACPP_NUM_ATOM_MAPS; ++t) {
			atom_buf[t] = sycl::malloc_device<MapT>(npts, q);
			for (size_t k = 0; k < npts; ++k) tmp[k] = static_cast<MapT>(maps[t][k]);
			q.memcpy(atom_buf[t], tmp.data(), npts * sizeof(MapT)).wait();
			view.atom_maps[t] = atom_buf[t];
		}
		std::vector<sycl::vec<MapT, 2>> ed_host(npts);
		for (size_t k = 0; k < npts; ++k) {
			ed_host[k] = sycl::vec<MapT, 2>(static_cast<MapT>(maps[7][k]),
			                                static_cast<MapT>(maps[8][k]));
		}
		ed_buf = sycl::malloc_device<sycl::vec<MapT, 2>>(npts, q);
		q.memcpy(ed_buf, ed_host.data(), npts * sizeof(sycl::vec<MapT, 2>)).wait();
		view.ed_map = ed_buf;
	}

	void free_all(sycl::queue &q)
	{
		for (int t = 0; t < ACPP_NUM_ATOM_MAPS; ++t) {
			if (atom_buf[t]) sycl::free(atom_buf[t], q);
			atom_buf[t] = nullptr;
		}
		if (ed_buf) sycl::free(ed_buf, q);
		ed_buf = nullptr;
	}
};

} // namespace

int main(int argc, char **argv)
{
	const std::string testdir = (argc > 1) ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	const std::string binpath = (argc > 2) ? argv[2] : "/tmp/acpp_phase0_build/cases_cap20.bin";
	const int bench_iters = (argc > 3) ? std::atoi(argv[3]) : 40;

	FILE *fp = std::fopen(binpath.c_str(), "rb");
	if (!fp) {
		std::perror(binpath.c_str());
		return 1;
	}
	AcPhase0Header hdr{};
	AcGridMeta meta{};
	AcRotamerTable tbl{};
	if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != ACPP_PHASE0_MAGIC ||
	    std::fread(&meta, sizeof(meta), 1, fp) != 1 ||
	    std::fread(&tbl, sizeof(tbl), 1, fp) != 1) {
		std::fprintf(stderr, "ERROR: invalid header in %s\n", binpath.c_str());
		std::fclose(fp);
		return 1;
	}
	std::vector<AcSideChainTask> tasks(static_cast<size_t>(hdr.num_tasks));
	std::vector<AcSideChainResult> ref_results(static_cast<size_t>(hdr.num_tasks));
	if (std::fread(tasks.data(), sizeof(AcSideChainTask), tasks.size(), fp) != tasks.size() ||
	    std::fread(ref_results.data(), sizeof(AcSideChainResult), ref_results.size(), fp) != ref_results.size()) {
		std::fprintf(stderr, "ERROR: truncated task payload in %s\n", binpath.c_str());
		std::fclose(fp);
		return 1;
	}
	std::fclose(fp);

	/* Load the 9 real affinity maps and verify exact bit-level checksum match with CPU engine. */
	const char *map_names[9] = {
		"rigidReceptor.C.map",  "rigidReceptor.N.map",  "rigidReceptor.OA.map",
		"rigidReceptor.HD.map", "rigidReceptor.SA.map", "rigidReceptor.A.map",
		"rigidReceptor.NA.map", "rigidReceptor.e.map",  "rigidReceptor.d.map"
	};
	const size_t npts = static_cast<size_t>(meta.NX) * meta.NY * meta.NZ;
	std::vector<std::vector<double>> maps(9);
	uint64_t h = 14695981039346656037ULL;
	for (int t = 0; t < 9; ++t) {
		if (!load_map_file(testdir + "/" + map_names[t], npts, meta.lower_e10, maps[t]))
			return 1;
		h = fnv1a_bytes(h, maps[t].data(), npts * sizeof(double));
	}
	if (h != meta.map_checksum) {
		std::fprintf(stderr, "FATAL: map checksum mismatch (0x%016llx != 0x%016llx)\n",
		             (unsigned long long)h, (unsigned long long)meta.map_checksum);
		return 2;
	}

	sycl::queue q;
	const auto dev = q.get_device();
	std::printf("=== ADCP ACPP Phase 0 Parity & Micro-Benchmark ===\n");
	std::printf("Device: %s | Grid: %dx%dx%d (f32=%.2f MB, f64=%.2f MB) | Tasks: %d (rotamer_cap=%d)\n",
	            dev.get_info<sycl::info::device::name>().c_str(),
	            meta.NX, meta.NY, meta.NZ,
	            9.0 * npts * sizeof(float) / (1024.0 * 1024.0),
	            9.0 * npts * sizeof(double) / (1024.0 * 1024.0),
	            hdr.num_tasks, hdr.rotamer_cap);
	std::printf("Grid checksum verified: 0x%016llx\n", (unsigned long long)h);

	UploadedGrid<double> grid_f64;
	UploadedGrid<float>  grid_f32;
	grid_f64.upload(q, meta, maps);
	grid_f32.upload(q, meta, maps);

	/* Mode 3 all-float grid view: same f32 map buffers, float geometry. */
	adcp_acpp::DeviceGridViewF32 view_f32{};
	view_f32.NX = meta.NX; view_f32.NY = meta.NY; view_f32.NZ = meta.NZ;
	view_f32.planeXY = meta.planeXY;
	view_f32.gridTotal = meta.gridTotal;
	view_f32.centerX = static_cast<float>(meta.centerX);
	view_f32.centerY = static_cast<float>(meta.centerY);
	view_f32.centerZ = static_cast<float>(meta.centerZ);
	view_f32.invSpacing = static_cast<float>(meta.invSpacing);
	view_f32.gridHalfX = static_cast<float>(meta.gridHalfX);
	view_f32.gridHalfY = static_cast<float>(meta.gridHalfY);
	view_f32.gridHalfZ = static_cast<float>(meta.gridHalfZ);
	view_f32.gridMaxX = static_cast<float>(meta.gridMaxX);
	view_f32.gridMaxY = static_cast<float>(meta.gridMaxY);
	view_f32.gridMaxZ = static_cast<float>(meta.gridMaxZ);
	for (int t = 0; t < ACPP_NUM_ATOM_MAPS; ++t) view_f32.atom_maps[t] = grid_f32.atom_buf[t];
	view_f32.ed_map = grid_f32.ed_buf;

	AcRotamerTable *d_tbl = sycl::malloc_device<AcRotamerTable>(1, q);
	AcSideChainTask *d_tasks = sycl::malloc_device<AcSideChainTask>(tasks.size(), q);
	AcSideChainResult *d_res = sycl::malloc_device<AcSideChainResult>(tasks.size(), q);
	q.memcpy(d_tbl, &tbl, sizeof(AcRotamerTable));
	q.memcpy(d_tasks, tasks.data(), tasks.size() * sizeof(AcSideChainTask));
	q.wait();

	std::vector<AcSideChainResult> got(tasks.size());
	int overall_exit = 0;

	/* --- Mode 1a: Exact FP64 parity (RepsPerWg = 1) --- */
	adcp_acpp::launch_score_sidechain_phase0<double, double, false, false, 1>(
		q, grid_f64.view, d_tbl, d_tasks, d_res, hdr.num_tasks).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcSideChainResult)).wait();

	std::printf("\n[Mode 1a] Exact FP64 (RepsPerWg=1, WG=32) vs CPU tb_orig2019_exact:\n");
	auto st1a = evaluate_parity(tasks, ref_results, got.data(), 1e-12, 1e-12);
	print_stats("ALL TASKS", st1a);
	const char *tag_names[4] = {"Suite 0: real 3NJG", "Suite 1: all 18 AAs", "Suite 2: tight clash", "Suite 3: out-of-box"};
	for (int t = 0; t < 4; ++t) {
		print_stats(tag_names[t], evaluate_parity(tasks, ref_results, got.data(), 1e-12, 1e-12, t));
	}
	if (st1a.rot_mismatch != 0 || st1a.score_fail != 0 || st1a.coord_fail != 0) {
		std::printf("  >>> FAIL: Exact FP64 parity failed (rot=%d, score=%d, coord=%d)\n",
		            st1a.rot_mismatch, st1a.score_fail, st1a.coord_fail);
		overall_exit = 1;
	} else {
		std::printf("  >>> PASS: 100%% exact parity (0 rotamer mismatches, max_err=%.3e)\n", st1a.max_score_err);
	}

	/* --- Mode 1b: Exact FP64 parity (RepsPerWg = 4, WG=128 — GPU occupancy layout!) --- */
	std::memset(got.data(), 0, got.size() * sizeof(AcSideChainResult));
	adcp_acpp::launch_score_sidechain_phase0<double, double, false, false, 4>(
		q, grid_f64.view, d_tbl, d_tasks, d_res, hdr.num_tasks).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcSideChainResult)).wait();

	std::printf("\n[Mode 1b] Exact FP64 (RepsPerWg=4, WG=128) vs CPU tb_orig2019_exact:\n");
	auto st1b = evaluate_parity(tasks, ref_results, got.data(), 1e-12, 1e-12);
	print_stats("ALL TASKS (WG=128)", st1b);
	if (st1b.rot_mismatch != 0 || st1b.score_fail != 0 || st1b.coord_fail != 0) {
		std::printf("  >>> FAIL: WG=128 exact parity failed!\n");
		overall_exit = 1;
	} else {
		std::printf("  >>> PASS: WG=128 multi-replica work-group 100%% exact parity!\n");
	}

	/* --- Mode 2: GPU Production FP32 (f32 maps + f32 GE + f32 lib + f32-guarded clash, f64 sum) --- */
	std::memset(got.data(), 0, got.size() * sizeof(AcSideChainResult));
	adcp_acpp::launch_score_sidechain_phase0<float, float, true, true, 4>(
		q, grid_f32.view, d_tbl, d_tasks, d_res, hdr.num_tasks).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcSideChainResult)).wait();

	std::printf("\n[Mode 2] GPU-Prod FP32 (f32 maps/GE/lib + guarded clash, WG=128) vs CPU fp64:\n");
	auto st2 = evaluate_parity(tasks, ref_results, got.data(), 5e-3, 1e-4);
	print_stats("ALL TASKS", st2);
	for (int t = 0; t < 4; ++t) {
		print_stats(tag_names[t], evaluate_parity(tasks, ref_results, got.data(), 5e-3, 1e-4, t));
	}

	/* --- Mode 3: Pure FP32 (zero double ops in the inner rotamer loop, WG=128) --- */
	std::memset(got.data(), 0, got.size() * sizeof(AcSideChainResult));
	adcp_acpp::launch_score_sidechain_f32_phase0<4>(
		q, view_f32, d_tbl, d_tasks, d_res, hdr.num_tasks).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcSideChainResult)).wait();

	std::printf("\n[Mode 3] Pure-FP32 (f32 grid coords/trilinear/clash/score, WG=128) vs CPU fp64:\n");
	auto st3 = evaluate_parity(tasks, ref_results, got.data(), 5e-3, 1e-4);
	print_stats("ALL TASKS", st3);
	for (int t = 0; t < 4; ++t) {
		print_stats(tag_names[t], evaluate_parity(tasks, ref_results, got.data(), 5e-3, 1e-4, t));
	}
	if (st3.rot_mismatch != 0 || st3.score_fail != 0 || st3.coord_fail != 0) {
		std::printf("  >>> FAIL: Pure-FP32 parity failed (rot=%d, score=%d, coord=%d)\n",
		            st3.rot_mismatch, st3.score_fail, st3.coord_fail);
		overall_exit = 1;
	} else {
		std::printf("  >>> PASS: 100.00%% rotamer agreement, score_max=%.3e < 5e-3, coord_max=%.3e < 1e-4\n",
		            st3.max_score_err, st3.max_coord_err);
	}

	/* --- Throughput Micro-Benchmark (tiled to R=256 and R=512 replicas) --- */
	if (bench_iters > 0) {
		std::printf("\n[Benchmark] Throughput (%d iterations per batch size, Mode 2 FP32 WG=128):\n", bench_iters);
		const int batch_sizes[3] = {64, 256, 512};
		for (int bs : batch_sizes) {
			std::vector<AcSideChainTask> tiled(static_cast<size_t>(bs));
			for (int k = 0; k < bs; ++k) tiled[k] = tasks[static_cast<size_t>(k) % tasks.size()];
			AcSideChainTask *d_bt = sycl::malloc_device<AcSideChainTask>(bs, q);
			AcSideChainResult *d_br = sycl::malloc_device<AcSideChainResult>(bs, q);
			q.memcpy(d_bt, tiled.data(), static_cast<size_t>(bs) * sizeof(AcSideChainTask)).wait();

			/* Warmup */
			adcp_acpp::launch_score_sidechain_phase0<float, float, true, true, 4>(
				q, grid_f32.view, d_tbl, d_bt, d_br, bs).wait();

			auto t0 = std::chrono::steady_clock::now();
			for (int it = 0; it < bench_iters; ++it) {
				adcp_acpp::launch_score_sidechain_phase0<float, float, true, true, 4>(
					q, grid_f32.view, d_tbl, d_bt, d_br, bs);
			}
			q.wait();
			auto t1 = std::chrono::steady_clock::now();
			const double sec = std::chrono::duration<double>(t1 - t0).count();
			const double evals_per_sec = (static_cast<double>(bs) * bench_iters) / sec;
			const double us_per_batch = (sec * 1e6) / bench_iters;
			std::printf("  R=%4d : %8.1f us/batch | %10.1f residue-evals/s (total %.3f s)\n",
			            bs, us_per_batch, evals_per_sec, sec);

			sycl::free(d_bt, q);
			sycl::free(d_br, q);
		}
	}

	/* --- Mode 3 Pure-FP32 Throughput Micro-Benchmark (tiled R=64/256/512) --- */
	if (bench_iters > 0) {
		std::printf("\n[Benchmark] Throughput (%d iterations per batch size, Mode 3 Pure-FP32 WG=128):\n", bench_iters);
		const int batch_sizes[3] = {64, 256, 512};
		for (int bs : batch_sizes) {
			std::vector<AcSideChainTask> tiled(static_cast<size_t>(bs));
			for (int k = 0; k < bs; ++k) tiled[k] = tasks[static_cast<size_t>(k) % tasks.size()];
			AcSideChainTask *d_bt = sycl::malloc_device<AcSideChainTask>(bs, q);
			AcSideChainResult *d_br = sycl::malloc_device<AcSideChainResult>(bs, q);
			q.memcpy(d_bt, tiled.data(), static_cast<size_t>(bs) * sizeof(AcSideChainTask)).wait();

			/* Warmup */
			adcp_acpp::launch_score_sidechain_f32_phase0<4>(
				q, view_f32, d_tbl, d_bt, d_br, bs).wait();

			auto t0 = std::chrono::steady_clock::now();
			for (int it = 0; it < bench_iters; ++it) {
				adcp_acpp::launch_score_sidechain_f32_phase0<4>(
					q, view_f32, d_tbl, d_bt, d_br, bs);
			}
			q.wait();
			auto t1 = std::chrono::steady_clock::now();
			const double sec = std::chrono::duration<double>(t1 - t0).count();
			const double evals_per_sec = (static_cast<double>(bs) * bench_iters) / sec;
			const double us_per_batch = (sec * 1e6) / bench_iters;
			std::printf("  R=%4d : %8.1f us/batch | %10.1f residue-evals/s (total %.3f s)\n",
			            bs, us_per_batch, evals_per_sec, sec);

			sycl::free(d_bt, q);
			sycl::free(d_br, q);
		}
	}

	sycl::free(d_tbl, q);
	sycl::free(d_tasks, q);
	sycl::free(d_res, q);
	grid_f64.free_all(q);
	grid_f32.free_all(q);

	return overall_exit;
}
