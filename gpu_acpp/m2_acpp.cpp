/* M2 ACPP parity harness: exact FP64 at WG=32 and WG=128, plus pure FP32. */
#include <sycl/sycl.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "acpp_energy_external.hpp"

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
	int n = 0, rot_bad = 0, ade_bad = 0, sum_bad = 0, coord_bad = 0;
	double ade_max = 0, sum_max = 0, sum_sq = 0, coord_max = 0;
	int worst = -1;
};

Stats evaluate(const std::vector<AcM2Case> &cs, const AcM2Result *r, bool strict,
	       int suite = -1, int mod = -1)
{
	Stats s;
	for (size_t k = 0; k < cs.size(); ++k) {
		const auto &c = cs[k];
		if ((suite >= 0 && c.suite_tag != suite) || (mod >= 0 && c.mod != mod)) {
			continue;
		}
		++s.n;
		int bad = 0;
		for (int i = 1; i < c.input.NAA; ++i) {
			if (r[k].state.aa[i].SCRot != c.output.aa[i].SCRot) {
				++bad;
			}
			for (int d = 0; d < 3; ++d) {
				double e = std::fabs(r[k].state.aa[i].g[d] - c.output.aa[i].g[d]);
				if (e > s.coord_max) {
					s.coord_max = e;
				}
				if (e > 1e-11) {
					++s.coord_bad;
				}
				e = std::fabs(r[k].state.aa[i].g2[d] - c.output.aa[i].g2[d]);
				if (e > s.coord_max) {
					s.coord_max = e;
				}
				if (e > 1e-11) {
					++s.coord_bad;
				}
			}
		}
		s.rot_bad += bad;
		for (int i = 1; i < c.input.NAA; ++i) {
			double e = std::fabs(r[k].ade[i] - c.ade[i]);
			if (e > s.ade_max) {
				s.ade_max = e;
				s.worst = c.case_id;
			}
			if (strict && (e > 1e-11 || std::isnan(e))) {
				++s.ade_bad;
			}
		}
		double e = std::fabs(r[k].ext_sum - c.ext_sum);
		if (e > s.sum_max) {
			s.sum_max = e;
		}
		s.sum_sq += e * e;
		if (strict && (e > 1e-11 + 1e-12 * std::fabs(c.ext_sum) || std::isnan(e))) {
			++s.sum_bad;
		}
	}
	return s;
}

void report(const char *label, const Stats &s, bool strict)
{
	const double rms = s.n ? std::sqrt(s.sum_sq / s.n) : 0;
	std::printf("  %-22s n=%3d rot=%3d ade_max=%.3e sum_max=%.3e rms=%.3e coord_max=%.3e",
		    label, s.n, s.rot_bad, s.ade_max, s.sum_max, rms, s.coord_max);
	if (strict) {
		std::printf(" fail(rot/ade/sum/coord)=%d/%d/%d/%d", s.rot_bad, s.ade_bad,
			    s.sum_bad, s.coord_bad);
	}
	std::printf("\n");
}

void report_suites(const std::vector<AcM2Case> &cases, const AcM2Result *got, bool strict)
{
	for (int s = 0; s < 3; ++s) {
		for (int m = 0; m < 3; ++m) {
			char b[32];
			std::snprintf(b, sizeof(b), "suite%d mod%d", s, m);
			report(b, evaluate(cases, got, strict, s, m), strict);
		}
	}
}

} // namespace

int main(int argc, char **argv)
{
	const char *path = argc > 1 ? argv[1] : "build/m2_cases.bin";
	const int iters = argc > 2 ? std::atoi(argv[2]) : 50;

	FILE *f = std::fopen(path, "rb");
	if (!f) {
		std::perror(path);
		return 1;
	}
	AcM2Header h{};
	AcRotamerTable tbl{};
	if (std::fread(&h, sizeof(h), 1, f) != 1 || h.magic != ACPP_M2_MAGIC
	    || std::fread(&tbl, sizeof(tbl), 1, f) != 1) {
		std::fprintf(stderr, "invalid M2 header\n");
		return 1;
	}
	const size_t npts = static_cast<size_t>(h.grid.NX) * h.grid.NY * h.grid.NZ;
	std::vector<double> maps(9 * npts);
	if (std::fread(maps.data(), sizeof(double), maps.size(), f) != maps.size()) {
		std::fprintf(stderr, "truncated maps\n");
		return 1;
	}
	std::vector<AcM2Case> cases(h.num_cases);
	if (std::fread(cases.data(), sizeof(AcM2Case), cases.size(), f) != cases.size()) {
		std::fprintf(stderr, "truncated cases\n");
		return 1;
	}
	std::fclose(f);

	const uint64_t ht = hash_bytes(14695981039346656037ULL, &tbl, sizeof(tbl));
	uint64_t hm = 14695981039346656037ULL;
	for (size_t i = 0; i < maps.size(); ++i) {
		hm = hash_bytes(hm, &maps[i], sizeof(double));
	}
	const uint64_t hc = hash_bytes(14695981039346656037ULL, cases.data(),
				       cases.size() * sizeof(AcM2Case));
	if (ht != h.rotamer_checksum || hm != h.grid.map_checksum || hc != h.case_checksum) {
		std::fprintf(stderr, "checksum mismatch\n");
		return 2;
	}
	if (argc > 3) {
		h.num_cases = std::atoi(argv[3]);
		cases.resize(h.num_cases);
	}

	sycl::queue q;
	const auto dev = q.get_device();
	std::printf("=== M2 External Energy Parity ===\n"
		    "Device: %s | cases=%d | grid=%dx%dx%d | checksums verified\n",
		    dev.get_info<sycl::info::device::name>().c_str(), h.num_cases,
		    h.grid.NX, h.grid.NY, h.grid.NZ);

	DeviceGridView<double> grid{};
	grid.NX = h.grid.NX;
	grid.NY = h.grid.NY;
	grid.NZ = h.grid.NZ;
	grid.planeXY = h.grid.planeXY;
	grid.gridTotal = h.grid.gridTotal;
	grid.centerX = h.grid.centerX;
	grid.centerY = h.grid.centerY;
	grid.centerZ = h.grid.centerZ;
	grid.invSpacing = h.grid.invSpacing;
	grid.gridHalfX = h.grid.gridHalfX;
	grid.gridHalfY = h.grid.gridHalfY;
	grid.gridHalfZ = h.grid.gridHalfZ;
	grid.gridMaxX = h.grid.gridMaxX;
	grid.gridMaxY = h.grid.gridMaxY;
	grid.gridMaxZ = h.grid.gridMaxZ;
	grid.centerX_f = static_cast<float>(h.grid.centerX);
	grid.centerY_f = static_cast<float>(h.grid.centerY);
	grid.centerZ_f = static_cast<float>(h.grid.centerZ);
	grid.invSpacing_f = static_cast<float>(h.grid.invSpacing);
	grid.gridHalfX_f = static_cast<float>(h.grid.gridHalfX);
	grid.gridHalfY_f = static_cast<float>(h.grid.gridHalfY);
	grid.gridHalfZ_f = static_cast<float>(h.grid.gridHalfZ);
	grid.gridMaxX_f = static_cast<float>(h.grid.gridMaxX);
	grid.gridMaxY_f = static_cast<float>(h.grid.gridMaxY);
	grid.gridMaxZ_f = static_cast<float>(h.grid.gridMaxZ);

	double *dm = sycl::malloc_device<double>(maps.size(), q);
	q.memcpy(dm, maps.data(), maps.size() * sizeof(double));
	using Ed = sycl::vec<double, 2>;
	Ed *de = sycl::malloc_device<Ed>(npts, q);
	std::vector<Ed> ed(npts);
	for (size_t i = 0; i < npts; ++i) {
		ed[i] = Ed(maps[7 * npts + i], maps[8 * npts + i]);
	}
	q.memcpy(de, ed.data(), npts * sizeof(Ed));
	for (int t = 0; t < 7; ++t) {
		grid.atom_maps[t] = dm + t * npts;
	}
	grid.ed_map = de;

	auto *dt = sycl::malloc_device<AcRotamerTable>(1, q);
	auto *dc = sycl::malloc_device<AcM2Case>(cases.size(), q);
	auto *dr = sycl::malloc_device<AcM2Result>(cases.size(), q);
	q.memcpy(dt, &tbl, sizeof(tbl));
	q.memcpy(dc, cases.data(), cases.size() * sizeof(AcM2Case));
	q.wait();

	std::vector<AcM2Result> got(cases.size());
	int exit_code = 0;

	auto run = [&](auto mode_tag, auto reps_tag) {
		constexpr int reps = decltype(reps_tag)::value;
		using M = decltype(mode_tag);
		constexpr bool f32 = std::is_same_v<M, std::integral_constant<int, 3>>;
		if constexpr (reps == 1) {
			launch_external_energy_m2<double, double, false, 1>(q, grid, dt, dc, dr,
									   h.num_cases).wait();
		} else if constexpr (f32) {
			launch_external_energy_m2<double, float, true, 4>(q, grid, dt, dc, dr,
									 h.num_cases).wait();
		} else {
			launch_external_energy_m2<double, double, false, 4>(q, grid, dt, dc, dr,
									   h.num_cases).wait();
		}
		q.memcpy(got.data(), dr, got.size() * sizeof(AcM2Result)).wait();
	};

	std::printf("\n[Mode 1a] Exact FP64 WG=32\n");
	run(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
	auto all = evaluate(cases, got.data(), true);
	if (argc > 3 && cases.size() == 1) {
		for (int i = 1; i < cases[0].input.NAA; ++i) {
			std::printf("  res%d id=%c rot %d/%d ade %.17g/%.17g g %.17g/%.17g\n", i,
				    cases[0].input.aa[i].id, got[0].state.aa[i].SCRot,
				    cases[0].output.aa[i].SCRot, got[0].ade[i], cases[0].ade[i],
				    got[0].state.aa[i].g[0], cases[0].output.aa[i].g[0]);
		}
	}
	if (argc > 4) {
		int tk = std::atoi(argv[4]);
		for (int i = 1; i < cases[tk].input.NAA; ++i) {
			std::printf("  DBG res%d id=%c rot %d/%d ade %.17g/%.17g g0 %.17g/%.17g\n", i,
			    cases[tk].input.aa[i].id, got[tk].state.aa[i].SCRot, cases[tk].output.aa[i].SCRot,
			    got[tk].ade[i], cases[tk].ade[i], got[tk].state.aa[i].g[0], cases[tk].output.aa[i].g[0]);
		}
	}
	report("ALL", all, true);
	report_suites(cases, got.data(), true);
	if (all.rot_bad || all.ade_bad || all.sum_bad || all.coord_bad) {
		exit_code = 1;
	}

	std::printf("\n[Mode 1b] Exact FP64 WG=128\n");
	run(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
	all = evaluate(cases, got.data(), true);
	report("ALL", all, true);
	report_suites(cases, got.data(), true);
	if (all.rot_bad || all.ade_bad || all.sum_bad || all.coord_bad) {
		exit_code = 1;
	}

	std::printf("\n[Mode 3] Pure-FP32 WG=128 (report-only)\n");
	run(std::integral_constant<int, 3>{}, std::integral_constant<int, 4>{});
	all = evaluate(cases, got.data(), false);
	report("ALL", all, false);
	report_suites(cases, got.data(), false);
	int agree = 0, total = 0;
	for (size_t k = 0; k < cases.size(); ++k) {
		for (int i = 1; i < cases[k].input.NAA; ++i) {
			++total;
			agree += got[k].state.aa[i].SCRot == cases[k].output.aa[i].SCRot;
		}
	}
	std::printf("  SCRot agreement: %d/%d = %.2f%%\n", agree, total,
		    100.0 * agree / total);

	if (iters > 0) {
		std::printf("\n[Benchmark] tiled throughput\n");
		for (int bs : {64, 256, 512}) {
			std::vector<AcM2Case> tile(bs);
			for (int k = 0; k < bs; ++k) {
				tile[k] = cases[k % cases.size()];
			}
			auto *bt = sycl::malloc_device<AcM2Case>(bs, q);
			auto *br = sycl::malloc_device<AcM2Result>(bs, q);
			q.memcpy(bt, tile.data(), bs * sizeof(AcM2Case)).wait();
			auto bench = [&](auto tag) {
				using M = decltype(tag);
				auto submit = [&]() {
					if constexpr (std::is_same_v<M, std::integral_constant<int, 3>>) {
						launch_external_energy_m2<double, float, true, 4>(
							q, grid, dt, bt, br, bs);
					} else {
						launch_external_energy_m2<double, double, false, 4>(
							q, grid, dt, bt, br, bs);
					}
				};
				submit();
				q.wait();
				const auto t0 = std::chrono::steady_clock::now();
				for (int i = 0; i < iters; ++i) {
					submit();
				}
				q.wait();
				const double sec =
					std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
						.count();
				std::printf("  R=%3d %s: %9.1f us/batch %10.1f evals/s\n", bs,
					    std::is_same_v<M, std::integral_constant<int, 3>> ? "FP32"
											      : "FP64",
					    sec * 1e6 / iters, bs * iters / sec);
			};
			bench(std::integral_constant<int, 1>{});
			bench(std::integral_constant<int, 3>{});
			sycl::free(bt, q);
			sycl::free(br, q);
		}
	}

	sycl::free(dm, q);
	sycl::free(de, q);
	sycl::free(dt, q);
	sycl::free(dc, q);
	sycl::free(dr, q);
	return exit_code;
}
