/* M3 ACPP parity harness: exact FP64 geometry-move parity at WG=32 and
   WG=128 on both AdaptiveCpp backends, plus a standalone Philox-4x32-10
   device sanity check (4096 replicas x 1000 draws). */
#include <sycl/sycl.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "acpp_mc_moves.hpp"

using namespace adcp_acpp;

namespace {

uint64_t hash_bytes(uint64_t h, const void *p, size_t n)
{
	const auto *b = static_cast<const uint8_t *>(p);
	for (size_t i = 0; i < n; ++i) {
		h ^= b[i];
		h *= 1099511628211ULL;
	}
	return h;
}

struct Stats {
	int n = 0;
	int coord_bad = 0, flag_bad = 0, chi_bad = 0, index_bad = 0;
	int erg_bad = 0, frame_bad = 0, draw_bad = 0;
	double coord_max = 0, erg_max = 0, frame_max = 0;
};

/* accept_mode=true compares the committed/proposal state against the CPU
   reference output; accept_mode=false (crankshaft only) checks that a
   rejected move leaves the chain untouched and still reports [start, end]. */
Stats evaluate(const std::vector<AcM3Case> &cs, const AcM3Result *r, bool accept_mode,
	       int suite = -1, int move = -1)
{
	Stats s;
	for (size_t k = 0; k < cs.size(); ++k) {
		const auto &c = cs[k];
		if ((suite >= 0 && c.suite_tag != suite) || (move >= 0 && c.move_type != move)) {
			continue;
		}
		if (!accept_mode && c.move_type != ACPP_M3_CRANKSHAFT) {
			continue;
		}
		++s.n;
		const AcM3State &ref = accept_mode ? c.output : c.input;
		const int want_moved = accept_mode ? c.ref_moved : 0;
		if (r[k].start != c.ref_start || r[k].end != c.ref_end || r[k].moved != want_moved) {
			++s.index_bad;
		}
		if (r[k].draws_used != c.num_draws) {
			++s.draw_bad;
		}
		if (accept_mode && r[k].script_calls_used != c.ref_calls) {
			++s.draw_bad;
		}
		for (int i = 1; i < c.input.NAA; ++i) {
			const AcAA &a = r[k].state.aa[i];
			const AcAA &b = ref.aa[i];
			const double *pa[8] = {a.h, a.n, a.ca, a.c, a.o, a.cb, a.g, a.g2};
			const double *pb[8] = {b.h, b.n, b.ca, b.c, b.o, b.cb, b.g, b.g2};
			for (int at = 0; at < 8; ++at) {
				for (int d = 0; d < 3; ++d) {
					const double e = std::fabs(pa[at][d] - pb[at][d]);
					if (e > s.coord_max) {
						s.coord_max = e;
					}
					if (e > 1e-11 || std::isnan(e)) {
						++s.coord_bad;
					}
				}
			}
			if (a.etc != b.etc || a.num != b.num || a.id != b.id
			    || a.chainid != b.chainid || a.SCRot != b.SCRot) {
				++s.flag_bad;
			}
			if (a.chi1 != b.chi1 || a.chi2 != b.chi2) {
				++s.chi_bad;
			}
		}
		for (int j = 0; j < c.input.NAA; ++j) {
			const double e = std::fabs(r[k].state.erg0[j] - ref.erg0[j]);
			if (e > s.erg_max) {
				s.erg_max = e;
			}
			if (e > 1e-11 || std::isnan(e)) {
				++s.erg_bad;
			}
		}
		for (int i = 0; i < c.input.NAA; ++i) {
			for (int a = 0; a < 3; ++a) {
				for (int b = 0; b < 3; ++b) {
					double e = std::fabs(r[k].state.xaa[i][a][b] - ref.xaa[i][a][b]);
					if (e > s.frame_max) {
						s.frame_max = e;
					}
					if (e > 1e-11 || std::isnan(e)) {
						++s.frame_bad;
					}
					e = std::fabs(r[k].state.xaa_prev[i][a][b] - ref.xaa_prev[i][a][b]);
					if (e > s.frame_max) {
						s.frame_max = e;
					}
					if (e > 1e-11 || std::isnan(e)) {
						++s.frame_bad;
					}
				}
			}
		}
	}
	return s;
}

void report(const char *label, const Stats &s)
{
	std::printf("  %-24s n=%3d coord_max=%.3e erg_max=%.3e frame_max=%.3e "
		    "fail(coord/flag/chi/idx/erg/frame/draw)=%d/%d/%d/%d/%d/%d/%d\n",
		    label, s.n, s.coord_max, s.erg_max, s.frame_max, s.coord_bad, s.flag_bad,
		    s.chi_bad, s.index_bad, s.erg_bad, s.frame_bad, s.draw_bad);
}

bool any_bad(const Stats &s)
{
	return s.coord_bad || s.flag_bad || s.chi_bad || s.index_bad || s.erg_bad
	       || s.frame_bad || s.draw_bad;
}

void report_all(const char *tag, const std::vector<AcM3Case> &cs, const AcM3Result *r,
		bool accept_mode, int &exit_code)
{
	const Stats all = evaluate(cs, r, accept_mode);
	std::printf("\n[%s]\n", tag);
	report("ALL", all);
	for (int su = 0; su < 3; ++su) {
		char b[32];
		std::snprintf(b, sizeof(b), "suite%d", su);
		report(b, evaluate(cs, r, accept_mode, su));
	}
	const char *mn[4] = {"crankshaft", "transmutate", "transopt", "transmove"};
	for (int mo = 0; mo < 4; ++mo) {
		report(mn[mo], evaluate(cs, r, accept_mode, -1, mo));
	}
	if (any_bad(all)) {
		exit_code = 1;
	}
}

/* ---------------------------------------------------- Philox sanity --- */

struct PhiloxOut {
	double sum;
	double sumsq;
	uint32_t first;
	uint32_t _pad;
};

class PhiloxSanityKernel;

constexpr int kPhiloxReps = 4096;
constexpr int kPhiloxDraws = 1000;
constexpr uint32_t kPhiloxSeed = 0x5EEDu;

void philox_sanity(sycl::queue &q, int &exit_code)
{
	std::printf("\n[Philox-4x32-10 sanity] R=%d x %d draws\n", kPhiloxReps, kPhiloxDraws);

	/* Known-answer test: key (0,0), counter (0,0,0,0), 10 rounds. */
	AcPhiloxRng kat(0, 0, 0);
	const uint32_t expect[4] = {0x6627e8d5u, 0xe169c58du, 0xbc57ac4cu, 0x9b00dbd8u};
	int kat_ok = 1;
	for (int i = 0; i < 4; ++i) {
		if (kat.next_u32() != expect[i]) {
			kat_ok = 0;
		}
	}
	std::printf("  KAT(key=0,ctr=0): %s\n", kat_ok ? "PASS" : "FAIL");
	if (!kat_ok) {
		exit_code = 1;
	}

	/* Range checks on the host side of the same generator. */
	AcPhiloxRng rr(7, 123, 0);
	int range_ok = 1;
	for (int i = 0; i < 10000; ++i) {
		const int32_t r31 = rr.next_rand31();
		const double u = rr.next_uniform();
		const float uf = rr.next_uniform_f32();
		const double pm1 = rr.next_pm1();
		if (r31 < 0 || r31 > 2147483647 || u < 0.0 || u >= 1.0 || uf < 0.0f
		    || uf >= 1.0f || pm1 < -1.0 || pm1 >= 1.0) {
			range_ok = 0;
		}
	}
	std::printf("  range(rand31/uniform/f32/pm1): %s\n", range_ok ? "PASS" : "FAIL");
	if (!range_ok) {
		exit_code = 1;
	}

	auto *dout = sycl::malloc_device<PhiloxOut>(kPhiloxReps, q);
	std::vector<PhiloxOut> a(kPhiloxReps), b(kPhiloxReps);
	auto launch = [&]() {
		q.submit([&](sycl::handler &h) {
			h.parallel_for<PhiloxSanityKernel>(sycl::range<1>(kPhiloxReps),
							   [=](sycl::item<1> it) {
								   const int r = static_cast<int>(it.get_id(0));
								   AcPhiloxRng rng(kPhiloxSeed, static_cast<uint32_t>(r), 0);
								   PhiloxOut o;
								   o.first = rng.next_u32();
								   o.sum = 0;
								   o.sumsq = 0;
								   for (int k = 0; k < kPhiloxDraws; ++k) {
									   const double u = rng.next_uniform();
									   o.sum += u;
									   o.sumsq += u * u;
								   }
								   o._pad = 0;
								   dout[r] = o;
							   });
		}).wait();
	};
	launch();
	q.memcpy(a.data(), dout, a.size() * sizeof(PhiloxOut)).wait();
	launch();
	q.memcpy(b.data(), dout, b.size() * sizeof(PhiloxOut)).wait();
	const int deterministic = (std::memcmp(a.data(), b.data(), a.size() * sizeof(PhiloxOut)) == 0);

	double sum = 0, sumsq = 0;
	std::vector<uint32_t> firsts(kPhiloxReps);
	int host_match = 1;
	for (int r = 0; r < kPhiloxReps; ++r) {
		sum += a[r].sum;
		sumsq += a[r].sumsq;
		firsts[r] = a[r].first;
		AcPhiloxRng hr(kPhiloxSeed, static_cast<uint32_t>(r), 0);
		if (hr.next_u32() != a[r].first) {
			host_match = 0;
		}
	}
	const double total = static_cast<double>(kPhiloxReps) * kPhiloxDraws;
	const double mean = sum / total;
	const double var = sumsq / total - mean * mean;
	std::sort(firsts.begin(), firsts.end());
	int dups = 0;
	for (int r = 1; r < kPhiloxReps; ++r) {
		if (firsts[r] == firsts[r - 1]) {
			++dups;
		}
	}
	const uint64_t fw_hash = hash_bytes(14695981039346656037ULL, firsts.data(),
					    firsts.size() * sizeof(uint32_t));
	const int mean_ok = std::fabs(mean - 0.5) < 0.01;
	const int var_ok = std::fabs(var - 1.0 / 12.0) < 0.005;
	std::printf("  mean=%.6f (|d|<0.01: %s)  var=%.6f (|d-1/12|<0.005: %s)\n", mean,
		    mean_ok ? "PASS" : "FAIL", var, var_ok ? "PASS" : "FAIL");
	std::printf("  duplicate first-words: %d (%s)  device==host: %s  rerun deterministic: %s\n",
		    dups, dups == 0 ? "PASS" : "FAIL", host_match ? "PASS" : "FAIL",
		    deterministic ? "PASS" : "FAIL");
	std::printf("  philox_firstword_hash=0x%016llx (identical across omp/generic)\n",
		    static_cast<unsigned long long>(fw_hash));
	if (!mean_ok || !var_ok || dups != 0 || !host_match || !deterministic) {
		exit_code = 1;
	}
	sycl::free(dout, q);
}

} // namespace

int main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : "build/m3_cases.bin";
	const int iters = argc > 2 ? std::atoi(argv[2]) : 0;

	FILE *f = std::fopen(path, "rb");
	if (!f) {
		std::perror(path);
		return 1;
	}
	AcM3Header h{};
	if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != ACPP_M3_MAGIC) {
		std::fprintf(stderr, "invalid M3 header\n");
		return 1;
	}
	std::vector<AcM3Case> cases(h.num_cases);
	if (std::fread(cases.data(), sizeof(AcM3Case), cases.size(), f) != cases.size()) {
		std::fprintf(stderr, "truncated cases\n");
		return 1;
	}
	std::fclose(f);
	const uint64_t hg = hash_bytes(14695981039346656037ULL, &h.geom, sizeof(h.geom));
	const uint64_t hc = hash_bytes(14695981039346656037ULL, cases.data(),
				       cases.size() * sizeof(AcM3Case));
	if (hg != h.geom_checksum || hc != h.case_checksum) {
		std::fprintf(stderr, "checksum mismatch\n");
		return 2;
	}

	sycl::queue q;
	const auto dev = q.get_device();
	std::printf("=== M3 MC Geometry Moves Parity ===\n"
		    "Device: %s | cases=%d | transpoints=%d | checksums verified\n",
		    dev.get_info<sycl::info::device::name>().c_str(), h.num_cases,
		    h.transpts.count);

	int exit_code = 0;
	philox_sanity(q, exit_code);

	auto *dh = sycl::malloc_device<AcM3Header>(1, q);
	auto *dc = sycl::malloc_device<AcM3Case>(cases.size(), q);
	auto *dr = sycl::malloc_device<AcM3Result>(cases.size(), q);
	q.memcpy(dh, &h, sizeof(h));
	q.memcpy(dc, cases.data(), cases.size() * sizeof(AcM3Case));
	q.wait();

	std::vector<AcM3Result> got(cases.size());
	auto run = [&](auto reps_tag, auto accept_tag) {
		constexpr int reps = decltype(reps_tag)::value;
		constexpr bool accept = decltype(accept_tag)::value;
		launch_mc_moves_m3<reps, accept>(q, dh, dc, dr, h.num_cases).wait();
		q.memcpy(got.data(), dr, got.size() * sizeof(AcM3Result)).wait();
	};

	run(std::integral_constant<int, 1>{}, std::integral_constant<bool, true>{});
	report_all("Mode A: Exact FP64 WG=32, accept", cases, got.data(), true, exit_code);

	run(std::integral_constant<int, 4>{}, std::integral_constant<bool, true>{});
	report_all("Mode B: Exact FP64 WG=128, accept", cases, got.data(), true, exit_code);

	run(std::integral_constant<int, 1>{}, std::integral_constant<bool, false>{});
	report_all("Mode C: Reject path WG=32, crankshaft", cases, got.data(), false, exit_code);

	if (iters > 0) {
		const auto t0 = std::chrono::steady_clock::now();
		for (int i = 0; i < iters; ++i) {
			launch_mc_moves_m3<4, true>(q, dh, dc, dr, h.num_cases);
		}
		q.wait();
		const double sec =
			std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
		std::printf("\n[Benchmark] WG=128 accept: %.1f us/batch (%d cases, %d iters)\n",
			    sec * 1e6 / iters, h.num_cases, iters);
	}

	sycl::free(dh, q);
	sycl::free(dc, q);
	sycl::free(dr, q);
	if (exit_code == 0) {
		std::printf("\nM3 PARITY: PASS\n");
	} else {
		std::printf("\nM3 PARITY: FAIL\n");
	}
	return exit_code;
}