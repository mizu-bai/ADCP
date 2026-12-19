/* M1 ACPP parity harness: loads build/m1_cases.bin (CPU reference dump) and
 * checks every internal energy matrix entry, tot_internal, and loc_energy
 * against the real CPU engine.
 *
 *   Mode 1a: exact FP64, RepsPerWg=1 (WG=32)
 *   Mode 1b: exact FP64, RepsPerWg=4 (WG=128)
 *   Mode 2:  FP32 GPU-production, RepsPerWg=4 (WG=128), report-only
 *
 * FP64 gates: max|erg-ref| <= 1e-11, max|loc_energy-ref| <= 1e-11, and
 * max|tot_internal-ref| <= 1e-11 + 1e-12*|ref| (parallel reduction order vs
 * the CPU's sequential row sum differs by a few ULPs).  Throughput is
 * benchmarked tiled to R = 64 / 256 / 512 replicas.
 */
#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acpp_energy_internal.hpp"
#include "acpp_peptide_types.h"

namespace {

uint64_t fnv1a_bytes(uint64_t h, const void *ptr, size_t n)
{
	const auto *p = static_cast<const uint8_t *>(ptr);
	for (size_t i = 0; i < n; ++i) {
		h ^= static_cast<uint64_t>(p[i]);
		h *= 1099511628211ULL;
	}
	return h;
}

struct M1Stats {
	int n = 0;
	int erg_fail = 0, tot_fail = 0, loc_fail = 0;
	double max_erg = 0.0, max_tot = 0.0, max_loc = 0.0, max_tot_rel = 0.0;
	double sum_sq_erg = 0.0;
	int worst_case = -1, worst_i = -1, worst_j = -1;
	double worst_ref = 0.0, worst_got = 0.0;
};

M1Stats evaluate(const std::vector<AcM1Case> &cases, const AcM1Result *got,
                 double tol_erg, double tol_tot, double tol_loc, int suite_filter = -1)
{
	M1Stats st;
	for (size_t c = 0; c < cases.size(); ++c) {
		const AcM1Case &cs = cases[c];
		if (suite_filter >= 0 && cs.suite_tag != suite_filter) continue;
		st.n++;
		const int NAA = cs.state.NAA;
		for (int i = 0; i < NAA; ++i) {
			for (int j = 0; j < NAA; ++j) {
				const double ref = cs.state.erg[i][j];
				const double val = got[c].erg[i][j];
				const double err = std::fabs(val - ref);
				st.sum_sq_erg += err * err;
				if (err > st.max_erg) {
					st.max_erg = err;
					st.worst_case = cs.case_id;
					st.worst_i = i;
					st.worst_j = j;
					st.worst_ref = ref;
					st.worst_got = val;
				}
				if (err > tol_erg || std::isnan(val)) st.erg_fail++;
			}
		}
		const double tref = cs.state.tot_internal;
		const double terr = std::fabs(got[c].tot_internal - tref);
		const double lerr = std::fabs(got[c].loc_energy - cs.state.loc_energy);
		/* Parallel reduction order vs the CPU's sequential row sum differs by
		   a few ULPs; gate the total with an absolute + relative tolerance. */
		const double trel = (tref != 0.0) ? terr / std::fabs(tref) : terr;
		const double tot_tol = tol_tot + 1e-12 * std::fabs(tref);
		if (terr > st.max_tot) st.max_tot = terr;
		if (trel > st.max_tot_rel) st.max_tot_rel = trel;
		if (lerr > st.max_loc) st.max_loc = lerr;
		if (terr > tot_tol || std::isnan(got[c].tot_internal)) st.tot_fail++;
		if (lerr > tol_loc || std::isnan(got[c].loc_energy)) st.loc_fail++;
	}
	return st;
}

void print_stats(const char *label, const M1Stats &st)
{
	const double rms = (st.n > 0) ? std::sqrt(st.sum_sq_erg / (st.n * 1.0)) : 0.0;
	std::printf("  %-24s n=%3d | erg_max=%.3e rms=%.3e | tot_max=%.3e tot_rel_max=%.3e | loc_max=%.3e",
	            label, st.n, st.max_erg, rms, st.max_tot, st.max_tot_rel, st.max_loc);
	if (st.worst_case >= 0 && st.max_erg > 1e-12) {
		std::printf(" [worst case %d erg[%d][%d] ref=%.9f got=%.9f]",
		            st.worst_case, st.worst_i, st.worst_j, st.worst_ref, st.worst_got);
	}
	std::printf("\n");
}

const char *kSuiteNames[3] = {"Suite 0: real 3NJG", "Suite 1: all-20 synth", "Suite 2: adversarial"};

} // namespace

int main(int argc, char **argv)
{
	const std::string binpath = (argc > 1) ? argv[1] : "build/m1_cases.bin";
	const int bench_iters = (argc > 2) ? std::atoi(argv[2]) : 50;

	FILE *fp = std::fopen(binpath.c_str(), "rb");
	if (!fp) {
		std::perror(binpath.c_str());
		return 1;
	}
	AcM1Header hdr{};
	AcInternalParams params{};
	AcRamaTables rama{};
	if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1 || hdr.magic != ACPP_M1_MAGIC ||
	    std::fread(&params, sizeof(params), 1, fp) != 1 ||
	    std::fread(&rama, sizeof(rama), 1, fp) != 1) {
		std::fprintf(stderr, "ERROR: invalid header in %s\n", binpath.c_str());
		std::fclose(fp);
		return 1;
	}
	std::vector<AcM1Case> cases(static_cast<size_t>(hdr.num_cases));
	if (std::fread(cases.data(), sizeof(AcM1Case), cases.size(), fp) != cases.size()) {
		std::fprintf(stderr, "ERROR: truncated case payload in %s\n", binpath.c_str());
		std::fclose(fp);
		return 1;
	}
	std::fclose(fp);

	/* Verify the authentic-parameter checksums recorded by m1_ref. */
	uint64_t hp = fnv1a_bytes(14695981039346656037ULL, &params, sizeof(params));
	uint64_t hr = 14695981039346656037ULL;
	hr = fnv1a_bytes(hr, rama.ramaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	hr = fnv1a_bytes(hr, rama.alaprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	hr = fnv1a_bytes(hr, rama.glyprob, ACPP_RAMA_TABLE_LEN * sizeof(double));
	if (hp != hdr.params_checksum || hr != hdr.rama_checksum) {
		std::fprintf(stderr, "FATAL: params/rama checksum mismatch\n");
		return 2;
	}

	sycl::queue q;
	const auto dev = q.get_device();
	int n0 = 0, n1 = 0, n2 = 0;
	for (const auto &cs : cases) {
		if (cs.suite_tag == 0) n0++;
		else if (cs.suite_tag == 1) n1++;
		else n2++;
	}
	std::printf("=== ADCP ACPP M1 Internal Energy Parity & Micro-Benchmark ===\n");
	std::printf("Device: %s | Cases: %d (suite0=%d suite1=%d suite2=%d) | params=%zu B rama=%zu B\n",
	            dev.get_info<sycl::info::device::name>().c_str(),
	            hdr.num_cases, n0, n1, n2, sizeof(params), sizeof(rama));
	std::printf("Params checksum 0x%016llx | rama checksum 0x%016llx verified\n",
	            (unsigned long long)hp, (unsigned long long)hr);

	AcInternalParams *d_params = sycl::malloc_device<AcInternalParams>(1, q);
	AcRamaTables *d_rama = sycl::malloc_device<AcRamaTables>(1, q);
	AcM1Case *d_cases = sycl::malloc_device<AcM1Case>(cases.size(), q);
	AcM1Result *d_res = sycl::malloc_device<AcM1Result>(cases.size(), q);
	q.memcpy(d_params, &params, sizeof(params));
	q.memcpy(d_rama, &rama, sizeof(rama));
	q.memcpy(d_cases, cases.data(), cases.size() * sizeof(AcM1Case));
	q.wait();

	std::vector<AcM1Result> got(cases.size());
	int overall_exit = 0;

	/* --- Mode 1a: exact FP64, WG=32 --- */
	adcp_acpp::launch_internal_energy_m1<double, 1>(
		q, d_params, d_rama, d_cases, d_res, hdr.num_cases).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcM1Result)).wait();
	std::printf("\n[Mode 1a] Exact FP64 (RepsPerWg=1, WG=32) vs CPU engine:\n");
	auto st1a = evaluate(cases, got.data(), 1e-11, 1e-11, 1e-11);
	print_stats("ALL CASES", st1a);
	for (int t = 0; t < 3; ++t)
		print_stats(kSuiteNames[t], evaluate(cases, got.data(), 1e-11, 1e-11, 1e-11, t));
	if (st1a.erg_fail || st1a.tot_fail || st1a.loc_fail) {
		std::printf("  >>> FAIL: FP64 WG=32 parity (erg=%d tot=%d loc=%d)\n",
		            st1a.erg_fail, st1a.tot_fail, st1a.loc_fail);
		overall_exit = 1;
	} else {
		std::printf("  >>> PASS: erg_max=%.3e <= 1e-11, loc_max=%.3e <= 1e-11, tot_max=%.3e (rel %.3e) <= 1e-11 + 1e-12*|ref|\n",
		            st1a.max_erg, st1a.max_loc, st1a.max_tot, st1a.max_tot_rel);
	}

	/* --- Mode 1b: exact FP64, WG=128 --- */
	std::memset(got.data(), 0, got.size() * sizeof(AcM1Result));
	adcp_acpp::launch_internal_energy_m1<double, 4>(
		q, d_params, d_rama, d_cases, d_res, hdr.num_cases).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcM1Result)).wait();
	std::printf("\n[Mode 1b] Exact FP64 (RepsPerWg=4, WG=128) vs CPU engine:\n");
	auto st1b = evaluate(cases, got.data(), 1e-11, 1e-11, 1e-11);
	print_stats("ALL CASES (WG=128)", st1b);
	for (int t = 0; t < 3; ++t)
		print_stats(kSuiteNames[t], evaluate(cases, got.data(), 1e-11, 1e-11, 1e-11, t));
	if (st1b.erg_fail || st1b.tot_fail || st1b.loc_fail) {
		std::printf("  >>> FAIL: FP64 WG=128 parity (erg=%d tot=%d loc=%d)\n",
		            st1b.erg_fail, st1b.tot_fail, st1b.loc_fail);
		overall_exit = 1;
	} else {
		std::printf("  >>> PASS: erg_max=%.3e <= 1e-11, loc_max=%.3e <= 1e-11, tot_max=%.3e (rel %.3e) <= 1e-11 + 1e-12*|ref|\n",
		            st1b.max_erg, st1b.max_loc, st1b.max_tot, st1b.max_tot_rel);
	}

	/* --- Mode 2: FP32 GPU-production, WG=128 (report-only) --- */
	std::memset(got.data(), 0, got.size() * sizeof(AcM1Result));
	adcp_acpp::launch_internal_energy_m1<float, 4>(
		q, d_params, d_rama, d_cases, d_res, hdr.num_cases).wait();
	q.memcpy(got.data(), d_res, got.size() * sizeof(AcM1Result)).wait();
	std::printf("\n[Mode 2] FP32 GPU-Prod (RepsPerWg=4, WG=128) vs CPU fp64 (report-only):\n");
	auto st2 = evaluate(cases, got.data(), 1e30, 1e30, 1e30);
	print_stats("ALL CASES", st2);
	for (int t = 0; t < 3; ++t) {
		auto s = evaluate(cases, got.data(), 1e30, 1e30, 1e30, t);
		print_stats(kSuiteNames[t], s);
		if (t < 2 && s.max_erg > 1e-3)
			std::printf("  >>> NOTE: non-clash suite %d max_erg %.3e exceeds 1e-3 guideline\n", t, s.max_erg);
	}

	/* --- Throughput micro-benchmark, tiled R = 64 / 256 / 512 --- */
	if (bench_iters > 0) {
		const int batch_sizes[3] = {64, 256, 512};
		std::printf("\n[Benchmark] Throughput (%d iterations per batch size):\n", bench_iters);
		for (int bs : batch_sizes) {
			std::vector<AcM1Case> tiled(static_cast<size_t>(bs));
			for (int k = 0; k < bs; ++k) tiled[static_cast<size_t>(k)] = cases[static_cast<size_t>(k) % cases.size()];
			AcM1Case *d_bt = sycl::malloc_device<AcM1Case>(bs, q);
			AcM1Result *d_br = sycl::malloc_device<AcM1Result>(bs, q);
			q.memcpy(d_bt, tiled.data(), static_cast<size_t>(bs) * sizeof(AcM1Case)).wait();

			/* FP64 WG=128 */
			adcp_acpp::launch_internal_energy_m1<double, 4>(q, d_params, d_rama, d_bt, d_br, bs).wait();
			auto t0 = std::chrono::steady_clock::now();
			for (int it = 0; it < bench_iters; ++it)
				adcp_acpp::launch_internal_energy_m1<double, 4>(q, d_params, d_rama, d_bt, d_br, bs);
			q.wait();
			auto t1 = std::chrono::steady_clock::now();
			double sec = std::chrono::duration<double>(t1 - t0).count();
			std::printf("  R=%4d FP64 WG=128: %9.1f us/batch | %10.1f peptide-evals/s\n",
			            bs, sec * 1e6 / bench_iters, bs * bench_iters / sec);

			/* FP32 WG=128 */
			adcp_acpp::launch_internal_energy_m1<float, 4>(q, d_params, d_rama, d_bt, d_br, bs).wait();
			t0 = std::chrono::steady_clock::now();
			for (int it = 0; it < bench_iters; ++it)
				adcp_acpp::launch_internal_energy_m1<float, 4>(q, d_params, d_rama, d_bt, d_br, bs);
			q.wait();
			t1 = std::chrono::steady_clock::now();
			sec = std::chrono::duration<double>(t1 - t0).count();
			std::printf("  R=%4d FP32 WG=128: %9.1f us/batch | %10.1f peptide-evals/s\n",
			            bs, sec * 1e6 / bench_iters, bs * bench_iters / sec);

			sycl::free(d_bt, q);
			sycl::free(d_br, q);
		}
	}

	sycl::free(d_params, q);
	sycl::free(d_rama, q);
	sycl::free(d_cases, q);
	sycl::free(d_res, q);
	return overall_exit;
}