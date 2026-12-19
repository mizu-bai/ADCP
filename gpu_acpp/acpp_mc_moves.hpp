#ifndef ADCP_ACPP_MC_MOVES_HPP
#define ADCP_ACPP_MC_MOVES_HPP

/* M3 on-device MC geometry moves: a device port of the active move set for
 * standard linear-peptide docking (Bias=NULL, external=5, constrains, 1.0,
 * 1.0, Opt=1, 0.25, 0.75, 0.0).
 *
 * Every primitive is an exact transcription of the live CPU body in
 * energy_device.h / peptide.c / vec3.c / rotation.c (the metropolis.c
 * wrappers delegate there): rotmatrix, rotation, matrixvector,
 * vectortriplet, sphereframe, branch, carbonate_f/b, acidate, gammalate,
 * beta_gamma_dist, sidechain_dihedral/2, randvector, and the vec3 leaves.
 * The four moves mirror crankshaft() (internal crankshaft + N/C-terminal
 * pivots + chi mutation sub-event), transmutate() (rigid jump placing the
 * middle residue C on a transpoint), transopt() (Solis-Wets local rigid
 * perturbation, 10/3 limits), and transmove() (rigid translation proposal
 * with its linear acceptance test).
 *
 * Scope seam: the external grid scoring (ADenergyNoClash, M2) and the
 * generic allowed() internal-energy/Metropolis glue are replaced by the
 * identical scripted feedback recorded in each case, on BOTH the CPU
 * reference and the device, so M3 isolates the move geometry and the RNG
 * stream.  The rand() tape is replayed verbatim (AcMoveTapeRng).
 *
 * Team model: one 32-lane team per replica; lane 0 runs the (sequential)
 * move, then every lane reaches one work-group-uniform barrier (sub-group
 * barrier when the sub-group is a full wavefront, work-group barrier
 * otherwise), so RepsPerWg=1 (WG=32) and RepsPerWg=4 (WG=128) never
 * deadlock on generic SSCP.
 *
 * Self-contained SYCL 2020: no energy_device.h, no pointers inside state
 * structs, no vendor ifdefs.
 */

#include <sycl/sycl.hpp>
#include <cfloat>
#include <cstdint>

#include "acpp_mc_moves_types.h"
#include "acpp_rng.hpp"

namespace adcp_acpp {

constexpr int kM3Lanes = 32;
/* Exact literals from vec3.h (the host build uses these, not <cmath>'s). */
constexpr double kM3Pi = 3.14159265358979323846;
constexpr double kM3Pi180 = .0174532925199432957692;
constexpr double kM3Sqrt2 = 1.41421356237309504880;

template <typename Sg, typename Gr>
inline void m3_barrier(bool shuffle, const Sg &sg, const Gr &group)
{
	if (shuffle) {
		sycl::group_barrier(sg);
	} else {
		sycl::group_barrier(group);
	}
}

/* ------------------------------------------------------------ vec3 leaves --- */

inline void m3_castvec(double *b, const double *a)
{
	b[0] = a[0];
	b[1] = a[1];
	b[2] = a[2];
}

inline void m3_add(double *r, const double *a, const double *b)
{
	r[0] = a[0] + b[0];
	r[1] = a[1] + b[1];
	r[2] = a[2] + b[2];
}

inline void m3_subtract(double *r, const double *a, const double *b)
{
	r[0] = a[0] - b[0];
	r[1] = a[1] - b[1];
	r[2] = a[2] - b[2];
}

inline void m3_scale(double *r, double q, const double *a)
{
	r[0] = q * a[0];
	r[1] = q * a[1];
	r[2] = q * a[2];
}

inline void m3_fling(double *r, const double *a, double q, const double *b)
{
	r[0] = a[0] + q * b[0];
	r[1] = a[1] + q * b[1];
	r[2] = a[2] + q * b[2];
}

inline void m3_lincomb(double *r, double aa, const double *a, double bb, const double *b)
{
	r[0] = aa * a[0] + bb * b[0];
	r[1] = aa * a[1] + bb * b[1];
	r[2] = aa * a[2] + bb * b[2];
}

inline double m3_dotprod(const double *a, const double *b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double m3_square(const double *a)
{
	return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

inline void m3_crossprod(double *r, const double *a, const double *b)
{
	r[0] = a[1] * b[2] - a[2] * b[1];
	r[1] = a[2] * b[0] - a[0] * b[2];
	r[2] = a[0] * b[1] - a[1] * b[0];
}

inline double m3_normalize(double *a)
{
	const double len2 = m3_square(a);
	const double inva = 1.0 / sycl::sqrt(len2);
	m3_scale(a, inva, a);
	return inva;
}

inline void m3_casttriplet(double x[3][3], const double x0[3][3])
{
	for (int i = 0; i < 3; ++i) {
		for (int j = 0; j < 3; ++j) {
			x[i][j] = x0[i][j];
		}
	}
}

/* ------------------------------------------------------------ rotation --- */

inline void m3_matrixvector(double *x, const double t[3][3], const double *y)
{
	x[0] = m3_dotprod(t[0], y);
	x[1] = m3_dotprod(t[1], y);
	x[2] = m3_dotprod(t[2], y);
}

inline void m3_vectortriplet(double *x, const double *y, const double t[3][3])
{
	x[0] = y[0] * t[0][0] + y[1] * t[1][0] + y[2] * t[2][0];
	x[1] = y[0] * t[0][1] + y[1] * t[1][1] + y[2] * t[2][1];
	x[2] = y[0] * t[0][2] + y[1] * t[1][2] + y[2] * t[2][2];
}

/* rotation(): rotate rows 2 and 1, rebuild row 0 as their cross product. */
inline void m3_rotation(double x[3][3], const double t[3][3], const double x0[3][3])
{
	m3_matrixvector(x[2], t, x0[2]);
	m3_matrixvector(x[1], t, x0[1]);
	m3_crossprod(x[0], x[1], x[2]);
}

/* rotmatrix(): the quaternion-style rotation matrix, verbatim. */
inline void m3_rotmatrix(double t[3][3], const double *x, double alpha)
{
	double si, co, q0, q1, q2, q3, p;

	alpha *= 0.5;
	si = sycl::sin(alpha);
	co = sycl::cos(alpha);

	si *= kM3Sqrt2;
	co *= kM3Sqrt2;

	q0 = co;
	q1 = x[0] * si;
	q2 = x[1] * si;
	q3 = x[2] * si;

	p = q0 * q0 - 1.0;
	t[0][0] = p + q1 * q1;
	t[1][1] = p + q2 * q2;
	t[2][2] = p + q3 * q3;

	t[0][1] = t[1][0] = q1 * q2;
	t[1][2] = t[2][1] = q2 * q3;
	t[2][0] = t[0][2] = q3 * q1;

	p = q0 * q1;
	t[2][1] += p;
	t[1][2] -= p;

	p = q0 * q2;
	t[0][2] += p;
	t[2][0] -= p;

	p = q0 * q3;
	t[1][0] += p;
	t[0][1] -= p;
}

/* sphereframe(): spherical placement in a local frame. */
inline void m3_sphereframe(double *a, const double x[3][3], double r, double theta, double chi)
{
	double b[3];
	const double st = sycl::sin(theta), ct = sycl::cos(theta);
	const double sc = sycl::sin(chi), cc = sycl::cos(chi);

	b[0] = r * st * cc;
	b[1] = r * st * sc;
	b[2] = r * ct;

	m3_vectortriplet(a, b, x);
}

/* randvector(): Marsaglia spherical sampling, two uniforms per attempt. */
template <typename Rng>
inline void m3_randvector(double *z, Rng &rng)
{
	double x1, x2, ll, l;
	do {
		x1 = kAcDiscrete * rng.next_int() - 1.0;
		x2 = kAcDiscrete * rng.next_int() - 1.0;
		ll = x1 * x1 + x2 * x2;
	} while (ll > 1.0);

	z[0] = 1.0 - 2.0 * ll;
	l = 2.0 * sycl::sqrt(1.0 - ll);
	z[1] = x1 * l;
	z[2] = x2 * l;
}

/* ------------------------------------------------------- side chains --- */

inline int m3_convert_to_index(char id)
{
	const int ans = id - 'A' + 1;
	if (ans < 1 || ans > 26) {
		return -1;
	}
	return ans;
}

/* sidechain_dihedral(): three-state chi1 draw (PRO halved to +-30/90). */
template <typename Rng>
inline double m3_sidechain_dihedral(char id, const AcGeomConsts &g, Rng &rng)
{
	double p_plus60 = 1 / 3.;
	double p_minus60 = 1 / 3.;
	double ans;
	const int i = m3_convert_to_index(id);
	if (i != -1) {
		p_plus60 = g.sc[i].sidechain_dihedral_gauche_plus_prob;
		p_minus60 = g.sc[i].sidechain_dihedral_gauche_minus_prob;
		const double u = static_cast<double>(rng.next_int()) / kAcRandMax;
		if (u < p_plus60) {
			ans = 60 * kM3Pi180;
		} else if (u < p_plus60 + p_minus60) {
			ans = -60 * kM3Pi180;
		} else {
			ans = 180 * kM3Pi180;
		}
		if (id == 'P') {
			ans /= 2;
		}
		return ans;
	}
	return 1;
}

/* sidechain_dihedral2(): deterministic chi2 map for I/T/V. */
inline double m3_sidechain_dihedral2(char id, double chi)
{
	double chi2 = DBL_MAX;
	if (id == 'T' || id == 'I') {
		if (sycl::fabs(chi - kM3Pi180 * 180) < 1e-5) {
			chi2 = 60 * kM3Pi180;
		}
		if (sycl::fabs(chi - kM3Pi180 * 60) < 1e-5) {
			chi2 = -60 * kM3Pi180;
		}
		if (sycl::fabs(chi - kM3Pi180 * -60) < 1e-5) {
			chi2 = 180 * kM3Pi180;
		}
	} else if (id == 'V') {
		if (sycl::fabs(chi - kM3Pi180 * 180) < 1e-5) {
			chi2 = -60 * kM3Pi180;
		}
		if (sycl::fabs(chi - kM3Pi180 * 60) < 1e-5) {
			chi2 = 180 * kM3Pi180;
		}
		if (sycl::fabs(chi - kM3Pi180 * -60) < 1e-5) {
			chi2 = 60 * kM3Pi180;
		}
	}
	return chi2;
}

inline void m3_beta_gamma_dist(char id, int which_gamma, double &r, double &theta,
			       const AcGeomConsts &g)
{
	const int i = m3_convert_to_index(id);
	if (i != -1) {
		if (which_gamma == 1) {
			r = g.sc[i].beta_gamma1_distance;
			theta = g.sc[i].alpha_beta_gamma1_angle;
		} else if (which_gamma == 2) {
			r = g.sc[i].beta_gamma2_distance;
			theta = g.sc[i].alpha_beta_gamma2_angle;
		}
	}
}

/* gammalate(): place G1/G2 in the local CB frame from the chi angle. */
inline void m3_gammalate(AcAA &a, double chi, int which_gamma, const AcGeomConsts &g)
{
	if (chi == DBL_MAX) {
		return;
	}
	double r, theta;
	m3_beta_gamma_dist(a.id, which_gamma, r, theta, g);

	double x[3][3];
	m3_subtract(x[2], a.cb, a.ca);
	m3_normalize(x[2]);
	m3_subtract(x[0], a.n, a.ca);
	const double c1 = m3_dotprod(x[0], x[2]);
	m3_fling(x[0], x[0], -c1, x[2]);
	m3_normalize(x[0]);
	m3_crossprod(x[1], x[2], x[0]);

	double b[3];
	m3_sphereframe(b, x, r, kM3Pi - theta, chi);
	if (which_gamma == 1) {
		m3_add(a.g, a.cb, b);
	} else if (which_gamma == 2) {
		m3_add(a.g2, a.cb, b);
	}
}

/* branch(): CB placement from the N-Ca and Ca-C bond directions.  The host
   scales can/cac in place; they are dead after the call, so local copies are
   arithmetically identical. */
inline void m3_branch(double *zz, const double *can, const double *cac, int levo,
		      const AcGeomConsts &g)
{
	double canl[3], cacl[3], xy[3];
	m3_scale(canl, g.ican, can);
	m3_scale(cacl, g.icac, cac);

	m3_add(zz, canl, cacl);
	m3_crossprod(xy, canl, cacl);
	double q = m3_dotprod(canl, cacl);

	const double p = -.54835422911833237471;
	q = .56844147803928796138 - .75614562856111715263 * q;

	if (!levo) {
		q = -q;
	}

	m3_lincomb(zz, p * g.cacb, zz, q * g.cacb, xy);
}

/* carbonate_f/b(): forward/backward CA reconstruction from a frame. */
inline void m3_carbonate_f(AcAA &a, const AcAA &b, const double x[3][3], const AcGeomConsts &g)
{
	if (a.etc & ACPP_CIS) {
		m3_fling(a.ca, b.ca, g.ca_[1], x[1]);
		m3_fling(a.ca, a.ca, g.ca_[2], x[2]);
	} else {
		m3_fling(a.ca, b.ca, g.caca, x[2]);
	}
}

inline void m3_carbonate_b(AcAA &a, const AcAA &b, const double x[3][3], const AcGeomConsts &g)
{
	if (b.etc & ACPP_CIS) {
		m3_fling(a.ca, b.ca, -g.ca_[1], x[1]);
		m3_fling(a.ca, a.ca, -g.ca_[2], x[2]);
	} else {
		m3_fling(a.ca, b.ca, -g.caca, x[2]);
	}
}

/* acidate(): rebuild H (non-Pro), N, O, C, CB (non-Gly), and G1/G2 from the
   two frames and the chi angles.  The release build is not LINUS_1995, so
   PRO also gets G1 from chi1 (id != 'A' branch); GLY keeps parked CB/G,
   ALA keeps parked G.  No ADCP_SIDECHAIN_GUARD in the reference build. */
inline void m3_acidate(AcAA &a, const double xnt[3][3], const double xct[3][3],
		       const AcGeomConsts &g, int use_gamma_atoms)
{
	const double *hh = (a.etc & ACPP_CIS) ? g.h_ : g.h;
	const double *nn = (a.etc & ACPP_CIS) ? g.n_ : g.n;
	double zz[3], can[3], cac[3];

	if (a.id != 'P') {
		m3_vectortriplet(zz, hh, xnt);
		m3_add(a.h, a.ca, zz);
	} else {
		m3_scale(a.h, -g.FAR * a.num, g.h);
	}

	m3_vectortriplet(can, nn, xnt);
	m3_add(a.n, a.ca, can);

	m3_vectortriplet(zz, g.o, xct);
	m3_add(a.o, a.ca, zz);

	m3_vectortriplet(cac, g.c, xct);
	m3_add(a.c, a.ca, cac);

	m3_scale(a.cb, g.FAR * a.num, g.h);
	if (use_gamma_atoms != 0) {
		m3_scale(a.g, g.FAR * a.num, g.h);
		m3_scale(a.g2, g.FAR * a.num, g.h);
	}
	if (a.id != 'G') {
		m3_branch(zz, can, cac, a.etc & ACPP_LEV, g);
		m3_add(a.cb, a.ca, zz);
		if (use_gamma_atoms != 0) {
			if (a.id != 'A') {
				m3_gammalate(a, a.chi1, 1, g);
				if (a.id == 'I' || a.id == 'T' || a.id == 'V') {
					m3_gammalate(a, a.chi2, 2, g);
				}
			}
		}
	}
}

/* --------------------------------------------------- rigid translation --- */

/* One axis of the shared rigid atom update (transmove/transmutate/transopt):
   G1/G2 by presence flags, H for non-Pro, N/CA/C/O always, CB for non-Gly. */
inline void m3_translate_atom(AcAA &a, int axis, double mv)
{
	if (a.etc & ACPP_G__) {
		a.g[axis] += mv;
	}
	if (a.etc & ACPP_G2_) {
		a.g2[axis] += mv;
	}
	if (a.id != 'P') {
		a.h[axis] += mv;
	}
	a.n[axis] += mv;
	a.ca[axis] += mv;
	a.c[axis] += mv;
	a.o[axis] += mv;
	if (a.id != 'G') {
		a.cb[axis] += mv;
	}
}

inline void m3_translate_atom_undo(AcAA &a, int axis, double mv)
{
	if (a.etc & ACPP_G__) {
		a.g[axis] -= mv;
	}
	if (a.etc & ACPP_G2_) {
		a.g2[axis] -= mv;
	}
	if (a.id != 'P') {
		a.h[axis] -= mv;
	}
	a.n[axis] -= mv;
	a.ca[axis] -= mv;
	a.c[axis] -= mv;
	a.o[axis] -= mv;
	if (a.id != 'G') {
		a.cb[axis] -= mv;
	}
}

/* Scripted external feedback: the dumper's ADenergyNoClash seam fills
   ADE[i-start] = script[call][i-1] for the full chain (start=1, end=NAA-1). */
inline void m3_script_eval(const double script[][ACPP_MAX_NAA], int call, int naa, double *ade)
{
	for (int i = 1; i < naa; ++i) {
		ade[i - 1] = script[call][i - 1];
	}
}

/* transmutate(): pick a transpoint, place the middle residue C exactly on
   it, translate every real atom, always accept.  Frames are unchanged (a
   rigid translation leaves relative geometry intact). */
template <typename Rng>
inline int acpp_move_transmutate(AcM3State &t, const AcM3State &in, const AcTransPoints &tp,
				 const double script[][ACPP_MAX_NAA], Rng &rng,
				 int &start, int &end, int &calls_used)
{
	start = 1;
	end = in.NAA - 1;
	calls_used = 0;
	for (int i = 1; i < in.NAA; ++i) {
		if (in.aa[i].etc & ACPP_FIXED) {
			return 0;
		}
	}
	if (tp.count == 1) {
		return 0;
	}
	const int naa = in.NAA;
	const int transPtsID = rng.next_int() % tp.count;
	const int centerAAID = (naa + 1) / 2;
	double transvec[3];
	transvec[0] = -in.aa[centerAAID].c[0] + tp.Xpts[transPtsID];
	transvec[1] = -in.aa[centerAAID].c[1] + tp.Ypts[transPtsID];
	transvec[2] = -in.aa[centerAAID].c[2] + tp.Zpts[transPtsID];

	for (int i = 0; i < 3; ++i) {
		for (int j = 1; j < naa; ++j) {
			m3_translate_atom(t.aa[j], i, transvec[i]);
		}
	}

	double ade[ACPP_MAX_NAA];
	m3_script_eval(script, calls_used++, naa, ade);
	t.erg0[0] = 0.0;
	for (int j = 1; j < naa; ++j) {
		t.erg0[j] = ade[j - 1];
		t.erg0[0] += t.erg0[j];
	}
	return 1;
}

/* transmove(): rigid translation proposal.  Two distinct residue indices
   define transvec; length > 0.4 draws a random +-1 movement per axis,
   otherwise the movement is along transvec.  Acceptance is the linear
   external test (no exp): reject iff externalloss < 0 and
   externalloss*RAND_MAX*external_k < -rand(). */
template <typename Rng>
inline int acpp_move_transmove(AcM3State &t, const AcM3State &in,
			       const double script[][ACPP_MAX_NAA], double external_k0,
			       Rng &rng, int &start, int &end, int &calls_used)
{
	start = 1;
	end = in.NAA - 1;
	calls_used = 0;
	for (int i = 1; i < in.NAA; ++i) {
		if (in.aa[i].etc & ACPP_FIXED) {
			return 0;
		}
	}
	const int naa = in.NAA;
	const int vecind1 = rng.next_int() % (naa - 1) + 1;
	int vecind2 = vecind1;
	while (vecind2 == vecind1) {
		vecind2 = rng.next_int() % (naa - 1) + 1;
	}
	double transvec[3];
	m3_subtract(transvec, in.aa[vecind1].c, in.aa[vecind2].c);
	const double length = static_cast<double>(rng.next_int()) / kAcRandMax;
	int di = vecind2 - vecind1;
	if (di < 0) {
		di = -di;
	}
	for (int i = 0; i < 3; ++i) {
		double movement;
		if (length > 0.4) {
			movement = 2. * rng.next_int() / kAcRandMax - 1;
		} else {
			movement = transvec[i] * length / di;
		}
		for (int j = 1; j < naa; ++j) {
			m3_translate_atom(t.aa[j], i, movement);
		}
	}

	double ade[ACPP_MAX_NAA];
	m3_script_eval(script, calls_used++, naa, ade);
	double externalloss = 0.0;
	for (int i = 1; i <= naa - 1; ++i) {
		externalloss += in.erg0[i] - ade[i - 1];
	}
	double external_k = external_k0;
	if (externalloss < -10) {
		external_k = 0.05 * external_k;
	}
	if (externalloss < 0.0 && externalloss * kAcRandMax * external_k < -static_cast<double>(rng.next_int())) {
		return 0;
	}
	t.erg0[0] = 0.0;
	for (int j = 1; j < naa; ++j) {
		t.erg0[j] = ade[j - 1];
		t.erg0[0] += t.erg0[j];
	}
	return 1;
}

/* transopt(): Solis-Wets external translation optimizer, exact 10/3 limits
   (the historical 30/5 mod-1 branch is deliberately inactive in the
   source).  Step 0 probes with zero movement; step 1 draws a fresh
   +-0.1 movement; improvement draws a new movement, rejection undoes and
   halves (with 80% probability per axis).  Commit only on improvement
   strictly greater than 0.00001.  Returns the step count (0 = no commit). */
template <typename Rng>
inline int acpp_move_rigid_step(AcM3State &t, const AcM3State &in,
				const double script[][ACPP_MAX_NAA], int script_calls,
				Rng &rng, int &start, int &end, int &calls_used)
{
	start = 1;
	end = in.NAA - 1;
	calls_used = 0;
	for (int i = 1; i < in.NAA; ++i) {
		if (in.aa[i].etc & ACPP_FIXED) {
			return 0;
		}
	}
	const int naa = in.NAA;
	double movement[3] = {0.0, 0.0, 0.0};
	int noImprovStep = 0;
	double extE = in.erg0[0];
	double best[ACPP_MAX_NAA];
	int step = 0;
	const int maxStep = 10;
	const int maxNoImprovStep = 3;
	(void)script_calls; /* the dumper guarantees enough scripted calls */

	for (step = 0; step < maxStep; ++step) {
		if (noImprovStep >= maxNoImprovStep) {
			break;
		}
		for (int i = 0; i < 3; ++i) {
			if (step == 0) {
				movement[i] = 0.0;
			}
			if (step == 1) {
				movement[i] = 0.2 * rng.next_int() / kAcRandMax - 0.1;
			}
			for (int j = 1; j < naa; ++j) {
				m3_translate_atom(t.aa[j], i, movement[i]);
			}
		}
		double curr[ACPP_MAX_NAA];
		m3_script_eval(script, calls_used++, naa, curr);
		double currExtE = 0.0;
		for (int i = 1; i <= naa - 1; ++i) {
			currExtE += curr[i - 1];
		}
		if (currExtE < extE) {
			extE = currExtE;
			for (int i = 1; i <= naa - 1; ++i) {
				best[i - 1] = curr[i - 1];
			}
			noImprovStep = 0;
			for (int i = 0; i < 3; ++i) {
				movement[i] = 0.2 * rng.next_int() / kAcRandMax - 0.1;
			}
		} else {
			for (int i = 0; i < 3; ++i) {
				for (int j = 1; j < naa; ++j) {
					m3_translate_atom_undo(t.aa[j], i, movement[i]);
				}
				if (rng.next_int() % 100 > 20) {
					movement[i] = -movement[i] / 2;
				}
			}
			noImprovStep += 1;
		}
	}
	if (extE - in.erg0[0] > -0.00001) {
		return 0;
	}
	t.erg0[0] = 0.0;
	for (int j = 1; j < naa; ++j) {
		t.erg0[j] = best[j - 1];
		t.erg0[0] += t.erg0[j];
	}
	return step;
}

/* ------------------------------------------------------- crankshaft --- */

/* crankshaft(): segment selection from one toss (len = toss&3, start from
   the MC lookup table), chi mutation sub-event (25% gate), amplitude gates
   (erg[0,0] > 1000 doubles; terminal pivot x1.5), alpha uniform on
   [-ampl, +ampl), internal axis CA_start->CA_end or Marsaglia randvector
   for pivots, frame rotation, forward/backward CA rebuild, and acidate
   reconstruction of the adjusted [start..end].  The trial state t arrives
   pre-copied from in (the dumper's chaint pre-copy convention), so on
   acceptance the commit is already in place; on rejection the caller
   restores the input.  accept=false models allowed() returning 0. */
template <typename Rng>
inline int acpp_move_crankshaft(AcM3State &t, const AcM3State &in, const AcGeomConsts &g,
				const int32_t *mc_table, const int32_t *mc_table_n,
				double ampl, int use_gamma_atoms, int fix_chi_angles,
				int fix_CA_atoms, Rng &rng, int &start, int &end, bool accept)
{
	const int naa = in.NAA;

	for (int i = 1; i < naa; ++i) {
		t.aa[i].etc = in.aa[i].etc;
		t.aa[i].num = in.aa[i].num;
		t.aa[i].id = in.aa[i].id;
		t.aa[i].chainid = in.aa[i].chainid;
		t.aa[i].SCRot = in.aa[i].SCRot;
	}

	/* chi mutation sub-event: P = 1/4, all eligible residues together. */
	if (use_gamma_atoms != 0) {
		if (!fix_chi_angles && static_cast<double>(rng.next_int()) / kAcRandMax < 0.25) {
			for (int i = 1; i < naa; ++i) {
				if (in.aa[i].id != 'G' && in.aa[i].id != 'A' && in.aa[i].chi1 != DBL_MAX) {
					t.aa[i].chi1 = m3_sidechain_dihedral(in.aa[i].id, g, rng);
				}
				if ((in.aa[i].id == 'V' || in.aa[i].id == 'I' || in.aa[i].id == 'T')
				    && in.aa[i].chi2 != DBL_MAX) {
					t.aa[i].chi2 = m3_sidechain_dihedral2(in.aa[i].id, t.aa[i].chi1);
				}
			}
		} else {
			for (int i = 1; i < naa; ++i) {
				t.aa[i].chi1 = in.aa[i].chi1;
				t.aa[i].chi2 = in.aa[i].chi2;
			}
		}
	}

	const int toss = rng.next_int();
	int len = toss & 0x3;
	if (len > naa - 2) {
		len = naa - 2;
	}
	const int N = (naa - 1) + in.Nchains;
	const int N_len = mc_table_n[len];
	start = mc_table[len * N + (toss >> 2) % N_len];
	end = fix_CA_atoms ? start + 1 : start + len + 1;
	/* The cyclic resample loop (external_potential_type2 == 4) is inactive
	   in the standard linear scope. */

	int pivot_around_end = 0;
	int pivot_around_start = 0;

	if (in.erg0[0] > 1000) {
		ampl = 2 * ampl;
	}
	if (start == 0) {
		pivot_around_end = 1;
		ampl = 1.5 * ampl;
	} else if (end == naa) {
		pivot_around_start = 1;
		ampl = 1.5 * ampl;
	} else if (in.aa[start].chainid != in.aa[end].chainid) {
		if (len == 0) {
			if (rng.next_int() & 0x2) {
				pivot_around_start = 1;
			} else {
				pivot_around_end = 1;
			}
		} else {
			if (in.aa[start].chainid == in.aa[start + 1].chainid) {
				pivot_around_start = 1;
			} else if (in.aa[end].chainid == in.aa[end - 1].chainid) {
				pivot_around_end = 1;
			}
		}
	}

	/* fixed ends */
	if (pivot_around_end != 1) {
		m3_casttriplet(t.xaa[start], in.xaa[start]);
		m3_castvec(t.aa[start].ca, in.aa[start].ca);
		if (start == 1) {
			m3_casttriplet(t.xaa_prev[in.aa[end].chainid], in.xaa_prev[in.aa[end].chainid]);
		} else if (in.aa[start].chainid != in.aa[start - 1].chainid) {
			m3_casttriplet(t.xaa_prev[in.aa[end].chainid], in.xaa_prev[in.aa[end].chainid]);
		} else {
			m3_casttriplet(t.xaa[start - 1], in.xaa[start - 1]);
		}
	} else {
		m3_casttriplet(t.xaa_prev[in.aa[end].chainid], in.xaa_prev[in.aa[end].chainid]);
	}
	if (pivot_around_start != 1) {
		m3_casttriplet(t.xaa[end], in.xaa[end]);
		m3_castvec(t.aa[end].ca, in.aa[end].ca);
	}

	const double alpha = ampl * (kAcDiscrete * rng.next_int() - 1.0);

	double a[3];
	if (pivot_around_start != 1 && pivot_around_end != 1) {
		m3_subtract(a, in.aa[end].ca, in.aa[start].ca);
		m3_normalize(a);
	} else {
		m3_randvector(a, rng);
	}

	double tm[3][3];
	m3_rotmatrix(tm, a, alpha);

	for (int i = start; i < end; ++i) {
		if (pivot_around_end == 1 && i == start) {
			m3_rotation(t.xaa_prev[in.aa[end].chainid], tm, in.xaa_prev[in.aa[end].chainid]);
		} else {
			m3_rotation(t.xaa[i], tm, in.xaa[i]);
		}
	}

	if (pivot_around_end != 1) {
		for (int i = start; i < end - 1; ++i) {
			m3_carbonate_f(t.aa[i + 1], t.aa[i], t.xaa[i], g);
		}
		if (pivot_around_start == 1) {
			end--;
		}
	} else {
		for (int i = end - 1; i > start; --i) {
			m3_carbonate_b(t.aa[i], t.aa[i + 1], t.xaa[i], g);
		}
		start++;
	}

	for (int i = start; i <= end; ++i) {
		if ((pivot_around_end == 1 && i == start)
		    || (in.aa[i].chainid != in.aa[i - 1].chainid)) {
			m3_acidate(t.aa[i], t.xaa_prev[in.aa[i].chainid], t.xaa[i], g, use_gamma_atoms);
		} else {
			m3_acidate(t.aa[i], t.xaa[i - 1], t.xaa[i], g, use_gamma_atoms);
		}
	}

	if (!accept) {
		return 0;
	}
	/* Commit copies only [start..end] back into the chain (crankshaft's
	   aa/xaa commit loops).  The chi sub-event mutates the whole trial, but
	   residues outside the moved segment keep their input chi and atoms, so
	   restore them here; the moved segment and the updated xaa[start-1] /
	   xaa_prev frame are already in place in the trial. */
	for (int i = 1; i < naa; ++i) {
		if (i < start || i > end) {
			t.aa[i] = in.aa[i];
		}
	}
	return 1;
}

/* ---------------------------------------------------------- launcher --- */

template <int RepsPerWg, bool AcceptMode>
class McMovesKernel;

template <int RepsPerWg = 1, bool AcceptMode = true>
sycl::event launch_mc_moves_m3(sycl::queue &q, const AcM3Header *hdr,
			       const AcM3Case *tasks, AcM3Result *results, int n)
{
	constexpr int wg = kM3Lanes * RepsPerWg;
	const int nw = (n + RepsPerWg - 1) / RepsPerWg;

	return q.submit([&](sycl::handler &h) {
		h.parallel_for<McMovesKernel<RepsPerWg, AcceptMode>>(
			sycl::nd_range<1>(sycl::range<1>(nw * wg), sycl::range<1>(wg)),
			[=](sycl::nd_item<1> it) {
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep = lid / kM3Lanes;
				const int lane = lid % kM3Lanes;
				const int idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep;
				const bool active = (idx < n);
				const AcM3Case &task = tasks[active ? idx : 0];
				const auto sg = it.get_sub_group();
				const auto group = it.get_group();
				const bool shuffle = static_cast<int>(sg.get_local_range()[0]) >= kM3Lanes;

				if (lane == 0 && active) {
					AcM3Result &res = results[idx];
					AcMoveTapeRng rng{task.draws, 0, task.num_draws, nullptr, 0};
					res.state = task.input; /* trial = pre-copied scratch */
					int start = 0, end = 0, moved = 0, calls = 0;
					switch (task.move_type) {
					case ACPP_M3_CRANKSHAFT:
						moved = acpp_move_crankshaft(
							res.state, task.input, hdr->geom,
							task.mc_table, task.mc_table_n, task.ampl,
							hdr->use_gamma_atoms, hdr->fix_chi_angles,
							hdr->fix_CA_atoms, rng, start, end, AcceptMode);
						break;
					case ACPP_M3_TRANSMUTATE:
						moved = acpp_move_transmutate(
							res.state, task.input, hdr->transpts,
							task.script_ade, rng, start, end, calls);
						break;
					case ACPP_M3_TRANSOPT:
						moved = acpp_move_rigid_step(
							res.state, task.input, task.script_ade,
							task.script_calls, rng, start, end, calls);
						break;
					default: /* ACPP_M3_TRANSLATION */
						moved = acpp_move_transmove(
							res.state, task.input, task.script_ade,
							task.external_k0, rng, start, end, calls);
						break;
					}
					if (!moved) {
						res.state = task.input; /* rejected: chain untouched */
					}
					res.start = start;
					res.end = end;
					res.moved = moved;
					res.draws_used = rng.used();
					res.script_calls_used = calls;
				}

				/* Work-group-uniform: every lane reaches this barrier
				   regardless of move type, segment length, or acceptance,
				   so WG=32 and WG=128 never deadlock on generic SSCP. */
				m3_barrier(shuffle, sg, group);
			});
	});
}

} // namespace adcp_acpp

#endif /* ADCP_ACPP_MC_MOVES_HPP */