/* v3 native-FP32 geometry drift gate (standalone, host-only).
 *
 * Initializes the real 3NJG peptide (pqiinrp) through the authentic C99 host
 * bridge, converts the pose + bond frames + geometry constants to the FP32
 * mirrors, and runs 1,000,000 consecutive acpp_move_crankshaft<float> moves,
 * accepting every move so frame rotations accumulate maximally.  With
 * Gram-Schmidt re-orthonormalization enabled after every rotation, the CA-CA
 * bond lengths, frame orthonormality, and handedness must stay within tight
 * bounds and no atom may become NaN/Inf.
 *
 * Side-chain integrity: ADCP's branch() places CB from the N-CA / C-CA bond
 * directions with a FLEXIBLE N-CA-C "scissors" angle (energy_device.h:2733),
 * so |CA-CB| is conformation-dependent and is NOT identically cacb even in
 * FP64.  The meaningful FP32 drift measure is therefore a matched-input
 * comparison: from the identical accumulated state and identical RNG draws,
 * one crankshaft move is evaluated in float and in double, and the CB
 * coordinates / CA-CB distance must agree to float rounding (< 1e-4 A).
 *
 * A brief Gram-Schmidt-disabled run and a FP64 run are printed for comparison
 * (info only).  Builds with plain g++/clang++ (-DACPP_HOST_ONLY) and links the
 * C99 engine archive; no SYCL runtime is needed.  Usage: test_fp32_drift [dir].
 */
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "acpp_fp32_types.hpp"
#include "acpp_mc_moves.hpp"
#include "acpp_types.h"
#include "acpp_host_bridge.h"

using namespace adcp_acpp;

namespace {

struct DriftRng {
	AcPhiloxRng p;
	explicit DriftRng(uint32_t seed) : p(seed, 0) {}
	inline int next_int() { return p.next_rand31(); }
};

struct Metrics {
	double caca_err = 0;   /* max |d(CA_i,CA_{i+1}) - caca| */
	double ortho_err = 0;  /* max |X X^T - I| over live frames */
	double det_err = 0;    /* max |det(X) - 1| over live frames */
	double cacb_dev = 0;   /* max |d(CA_i,CB_i) - cacb| (conformation, info) */
	int nan_inf = 0;
};

template <typename Real>
double dist3(const Real a[3], const Real b[3])
{
	const double dx = (double)a[0] - b[0];
	const double dy = (double)a[1] - b[1];
	const double dz = (double)a[2] - b[2];
	return std::sqrt(dx * dx + dy * dy + dz * dz);
}

double row_norm(const float v[3])
{
	return std::sqrt((double)v[0] * v[0] + (double)v[1] * v[1] + (double)v[2] * v[2]);
}

/* A frame carries live geometry only if its basis rows are unit-length.
   The dummy xaa[0] and unused xaa_prev slots can be zero-filled, so skip any
   frame whose row0 norm is far from 1 (degenerate / uninitialized). */
bool frame_live(const float x[3][3])
{
	return row_norm(x[0]) > 0.5;
}

void frame_metrics(const float x[3][3], Metrics &m)
{
	if (!frame_live(x)) return;
	for (int a = 0; a < 3; ++a) {
		for (int b = 0; b < 3; ++b) {
			double g = 0;
			for (int k = 0; k < 3; ++k) g += (double)x[a][k] * x[b][k];
			const double e = std::fabs(g - (a == b ? 1.0 : 0.0));
			if (e > m.ortho_err) m.ortho_err = e;
		}
	}
	const double c0 = (double)x[1][1] * x[2][2] - (double)x[1][2] * x[2][1];
	const double c1 = (double)x[1][2] * x[2][0] - (double)x[1][0] * x[2][2];
	const double c2 = (double)x[1][0] * x[2][1] - (double)x[1][1] * x[2][0];
	const double det = (double)x[0][0] * c0 + (double)x[0][1] * c1 + (double)x[0][2] * c2;
	const double de = std::fabs(det - 1.0);
	if (de > m.det_err) m.det_err = de;
}

Metrics measure(const AcM3StateF32 &s, const AcGeomConstsF32 &g)
{
	Metrics m;
	const int naa = s.NAA;
	for (int i = 1; i < naa - 1; ++i) {
		const double e = std::fabs(dist3(s.aa[i].ca, s.aa[i + 1].ca) - (double)g.caca);
		if (e > m.caca_err) m.caca_err = e;
	}
	for (int i = 1; i < naa; ++i) {
		if (s.aa[i].id != 'G' && dist3(s.aa[i].ca, s.aa[i].cb) < 5.0) {
			const double e = std::fabs(dist3(s.aa[i].ca, s.aa[i].cb) - (double)g.cacb);
			if (e > m.cacb_dev) m.cacb_dev = e;
		}
		const float *atoms[8] = {s.aa[i].h, s.aa[i].n, s.aa[i].ca, s.aa[i].c,
		                         s.aa[i].o, s.aa[i].cb, s.aa[i].g, s.aa[i].g2};
		for (int k = 0; k < 8; ++k)
			for (int d = 0; d < 3; ++d)
				if (!std::isfinite(atoms[k][d])) ++m.nan_inf;
	}
	for (int i = 0; i < naa; ++i) frame_metrics(s.xaa[i], m);
	for (int c = 0; c <= s.Nchains && c < ACPP_MAX_NAA; ++c) frame_metrics(s.xaa_prev[c], m);
	return m;
}

void copy_bounded(AcM3StateF32 &dst, const AcM3StateF32 &src)
{
	const int naa = src.NAA;
	dst.NAA = src.NAA; dst.Nchains = src.Nchains;
	for (int k = 0; k < naa; ++k) dst.aa[k] = src.aa[k];
	for (int k = 0; k < naa; ++k)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa[k][a][b] = src.xaa[k][a][b];
	for (int c = 0; c <= src.Nchains && c < ACPP_MAX_NAA; ++c)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa_prev[c][a][b] = src.xaa_prev[c][a][b];
	for (int j = 0; j < naa; ++j) dst.erg0[j] = src.erg0[j];
}

void copy_bounded_d(AcM3State &dst, const AcM3State &src)
{
	const int naa = src.NAA;
	dst.NAA = src.NAA; dst.Nchains = src.Nchains;
	for (int k = 0; k < naa; ++k) dst.aa[k] = src.aa[k];
	for (int k = 0; k < naa; ++k)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa[k][a][b] = src.xaa[k][a][b];
	for (int c = 0; c <= src.Nchains && c < ACPP_MAX_NAA; ++c)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) dst.xaa_prev[c][a][b] = src.xaa_prev[c][a][b];
	for (int j = 0; j < naa; ++j) dst.erg0[j] = src.erg0[j];
}

AcM3State to_double_state(const AcM3StateF32 &s)
{
	AcM3State d{};
	d.NAA = s.NAA; d.Nchains = s.Nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) d.aa[i] = acpp_unpack_aa_f32(s.aa[i]);
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				d.xaa[i][a][b] = s.xaa[i][a][b];
				d.xaa_prev[i][a][b] = s.xaa_prev[i][a][b];
			}
	for (int j = 0; j < ACPP_MAX_NAA; ++j) d.erg0[j] = s.erg0[j];
	return d;
}

/* Matched-input float-vs-double single-move comparison.  From the identical
   accumulated FP32 state (widened to double) and identical RNG draws, evaluate
   one crankshaft move in both precisions and return the max CB coordinate
   difference and max CA-CB distance difference.  This isolates the float
   rounding error (the actual drift) from the conformation-dependent |CA-CB|. */
double matched_cb_error(const AcM3StateF32 &F, const AcGeomConstsF32 &gF,
                        const AcGeomConsts &gD, const AcMcMoveParams &mv, uint32_t seed)
{
	const AcM3State D = to_double_state(F);
	AcM3StateF32 Ft; copy_bounded(Ft, F);
	AcM3State Dt; copy_bounded_d(Dt, D);
	DriftRng rngF(seed), rngD(seed);
	int sf = 0, ef = 0, sd = 0, ed = 0;
	acpp_move_crankshaft<float, AcM3StateF32, AcGeomConstsF32, true>(
		Ft, F, gF, mv.mc_table, mv.mc_table_n, static_cast<float>(mv.ampl),
		mv.use_gamma_atoms, mv.fix_chi_angles, mv.fix_CA_atoms, rngF, sf, ef, true);
	acpp_move_crankshaft<double, AcM3State, AcGeomConsts, true>(
		Dt, D, gD, mv.mc_table, mv.mc_table_n, mv.ampl,
		mv.use_gamma_atoms, mv.fix_chi_angles, mv.fix_CA_atoms, rngD, sd, ed, true);
	double err = 0;
	for (int i = 1; i < F.NAA; ++i) {
		for (int d = 0; d < 3; ++d) {
			const double e = std::fabs((double)Ft.aa[i].cb[d] - Dt.aa[i].cb[d]);
			if (e > err) err = e;
		}
		const double e = std::fabs(dist3(Ft.aa[i].ca, Ft.aa[i].cb)
		                           - dist3(Dt.aa[i].ca, Dt.aa[i].cb));
		if (e > err) err = e;
	}
	return err;
}

template <bool GramSchmidt>
Metrics run_moves(const AcM3StateF32 &init_state, const AcGeomConstsF32 &geom,
                  const AcGeomConsts &geom_d, const AcMcMoveParams &mv,
                  long nsteps, uint32_t seed, const long *checkpoints, int ncp,
                  const char *label, double &cb_float_err)
{
	AcM3StateF32 cur = init_state;
	AcM3StateF32 trial{};
	DriftRng rng(seed);
	Metrics last{};
	int cpi = 0;
	const float ampl = static_cast<float>(mv.ampl);
	cb_float_err = 0;
	for (long step = 1; step <= nsteps; ++step) {
		copy_bounded(trial, cur); /* chaint pre-copy convention */
		int start = 0, end = 0;
		acpp_move_crankshaft<float, AcM3StateF32, AcGeomConstsF32, GramSchmidt>(
			trial, cur, geom, mv.mc_table, mv.mc_table_n, ampl,
			mv.use_gamma_atoms, mv.fix_chi_angles, mv.fix_CA_atoms,
			rng, start, end, true);
		copy_bounded(cur, trial); /* accept every move */
		if (cpi < ncp && step == checkpoints[cpi]) {
			last = measure(cur, geom);
			const double merr = matched_cb_error(cur, geom, geom_d, mv,
			                                     seed + static_cast<uint32_t>(step));
			if (merr > cb_float_err) cb_float_err = merr;
			std::printf("  [%s] step=%7ld caca_err=%.3e ortho_err=%.3e det_err=%.3e "
			            "cacb_dev=%.3e cb_float_err=%.3e NaN/Inf=%d\n",
			            label, step, last.caca_err, last.ortho_err, last.det_err,
			            last.cacb_dev, merr, last.nan_inf);
			++cpi;
		}
	}
	return last;
}

/* FP64 reference run (info only): shows the |CA-CB| deviation from cacb is a
   conformation effect present in double precision too, not float drift. */
double run_fp64_info(const AcM3State &init_d, const AcGeomConsts &geom_d,
                     const AcMcMoveParams &mv, long nsteps, uint32_t seed)
{
	AcM3State cur = init_d;
	AcM3State trial{};
	DriftRng rng(seed);
	double worst = 0;
	for (long step = 1; step <= nsteps; ++step) {
		copy_bounded_d(trial, cur);
		int start = 0, end = 0;
		acpp_move_crankshaft<double, AcM3State, AcGeomConsts, true>(
			trial, cur, geom_d, mv.mc_table, mv.mc_table_n, mv.ampl,
			mv.use_gamma_atoms, mv.fix_chi_angles, mv.fix_CA_atoms,
			rng, start, end, true);
		copy_bounded_d(cur, trial);
	}
	for (int i = 1; i < cur.NAA; ++i)
		if (cur.aa[i].id != 'G') {
			const double e = std::fabs(dist3(cur.aa[i].ca, cur.aa[i].cb) - geom_d.cacb);
			if (e > worst) worst = e;
		}
	return worst;
}

} // namespace

int main(int argc, char **argv)
{
	const char *dir = (argc > 1) ? argv[1] : "/home/jh-li/adcp-test/3NJG";
	AcHostDocking init;
	if (acpp_host_init_docking(dir, "pqiinrp", 424242u, &init) != 0) {
		std::fprintf(stderr, "host init failed\n");
		return 1;
	}

	AcM3StateF32 st{};
	st.NAA = init.naa;
	st.Nchains = init.nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) st.aa[i] = acpp_pack_aa_f32(init.start.aa[i]);
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				st.xaa[i][a][b] = static_cast<float>(init.frames.xaa[i][a][b]);
				st.xaa_prev[i][a][b] = static_cast<float>(init.frames.xaa_prev[i][a][b]);
			}
	for (int j = 0; j < ACPP_MAX_NAA; ++j) st.erg0[j] = static_cast<float>(init.start.erg[0][j]);
	const AcGeomConstsF32 geom = acpp_pack_geom_f32(init.geom);

	/* Double-precision mirrors of the same initial state for matched checks. */
	AcM3State st_d{};
	st_d.NAA = init.naa; st_d.Nchains = init.nchains;
	for (int i = 0; i < ACPP_MAX_NAA; ++i) st_d.aa[i] = init.start.aa[i];
	for (int i = 0; i < ACPP_MAX_NAA; ++i)
		for (int a = 0; a < 3; ++a)
			for (int b = 0; b < 3; ++b) {
				st_d.xaa[i][a][b] = init.frames.xaa[i][a][b];
				st_d.xaa_prev[i][a][b] = init.frames.xaa_prev[i][a][b];
			}
	for (int j = 0; j < ACPP_MAX_NAA; ++j) st_d.erg0[j] = init.start.erg[0][j];

	const Metrics init_m = measure(st, geom);
	std::printf("=== FP32 geometry drift gate (3NJG pqiinrp, NAA=%d) ===\n", st.NAA);
	std::printf("initial: caca=%.6f cacb=%.6f ortho_err=%.3e det_err=%.3e NaN/Inf=%d\n",
	            (double)geom.caca, (double)geom.cacb, init_m.ortho_err, init_m.det_err, init_m.nan_inf);
	std::printf("note: |CA-CB| is conformation-dependent (branch flexible scissors), "
	            "so cacb_dev is info; the drift gate is cb_float_err (matched float-vs-double).\n");

	const long checkpoints[] = {1000, 10000, 100000, 1000000};
	const int ncp = 4;

	std::printf("\n[Gram-Schmidt ON] 1,000,000 consecutive accepted crankshaft moves:\n");
	double cb_on = 0;
	const Metrics on = run_moves<true>(st, geom, init.geom, init.move, 1000000L,
	                                   424242u, checkpoints, ncp, "GS-on", cb_on);

	std::printf("\n[Gram-Schmidt OFF] 100,000 moves (info only, drift comparison):\n");
	const long cp_off[] = {1000, 10000, 100000};
	double cb_off = 0;
	const Metrics off = run_moves<false>(st, geom, init.geom, init.move, 100000L,
	                                     424242u, cp_off, 3, "GS-off", cb_off);

	const double fp64_cacb_dev = run_fp64_info(st_d, init.geom, init.move, 100000L, 424242u);
	std::printf("\n[FP64 info] 100,000 moves: max |CA-CB - cacb| = %.3e (conformation, not drift)\n",
	            fp64_cacb_dev);

	const bool pass = (on.caca_err < 1e-4) && (on.ortho_err < 1e-5) && (on.det_err < 1e-5)
	                  && (cb_on < 1e-4) && (on.nan_inf == 0);
	std::printf("\nGS-on  final: caca_err=%.3e ortho_err=%.3e det_err=%.3e cb_float_err=%.3e NaN/Inf=%d\n",
	            on.caca_err, on.ortho_err, on.det_err, cb_on, on.nan_inf);
	std::printf("GS-off final: caca_err=%.3e ortho_err=%.3e det_err=%.3e cb_float_err=%.3e NaN/Inf=%d\n",
	            off.caca_err, off.ortho_err, off.det_err, cb_off, off.nan_inf);
	std::printf("FP32 DRIFT GATE: %s\n", pass ? "PASS" : "FAIL");

	acpp_host_free_docking(&init);
	return pass ? 0 : 1;
}