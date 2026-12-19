#ifndef ADCP_ACPP_ENERGY_INTERNAL_HPP
#define ADCP_ACPP_ENERGY_INTERNAL_HPP

/* M1 cooperative 32-lane SYCL internal energy kernel.
 *
 * Self-contained SYCL 2020 header: no engine includes, no pointers inside
 * AcPeptideState / AcInternalParams, no vendor ifdefs.  Every device function
 * mirrors the exact arithmetic order of the CPU engine (energy_device.h /
 * energy.c / vdw.c / aadict.c) under the standard configuration
 *   -p Bias=NULL,external=5,constrains,1.0,1.0,Opt=1,0.25,0.75,0.0
 * with LJ vdW, LINUS gamma atoms, and the release build flags.  Upstream
 * quirks (zero-depth clash-only pairs, the CB-C / N-CB depth/shift swaps,
 * Cys-Cys gamma skips, Pro H-bond rules, terminal rama exclusion) are
 * preserved verbatim.
 *
 * Real = double gives bit-exact FP64 parity (Modes 1a/1b); Real = float is
 * the FP32 GPU-production mode (Mode 2).  The ~0.76 MB rama tables are read
 * through a separate device pointer (AcRamaTables).
 *
 * SSCP CBS safety (AdaptiveCpp 25.10): the proven Phase 0 pattern -- hardware
 * sycl::permute_group_by_xor when sg_size >= 32, and a flat two-barrier
 * protocol with a lane-0 local-memory scan when sg_size < 32.  No nested
 * barrier loops and no loop-carried private scalars crossing barriers.
 */

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>

#include "acpp_peptide_types.h"

namespace adcp_acpp {

constexpr int kM1LanesPerRep = 32;

/* Exact source constants (vec3.h / params.c literals). */
constexpr double kM1Pi    = 3.14159265358979323846;
constexpr double kM1Pi180 = .0174532925199432957692; /* pi/180 */
constexpr double kM1Pi3   = 1.04719755119659774615;  /* pi/3 */

template <typename Real>
struct Vec3 {
	Real x, y, z;
};

template <typename Real, typename T>
inline Vec3<Real> v3load(const T v[3])
{
	return Vec3<Real>{static_cast<Real>(v[0]), static_cast<Real>(v[1]), static_cast<Real>(v[2])};
}

template <typename Real>
inline Vec3<Real> v3sub(const Vec3<Real> &a, const Vec3<Real> &b)
{
	return Vec3<Real>{a.x - b.x, a.y - b.y, a.z - b.z};
}

template <typename Real>
inline Real v3dot(const Vec3<Real> &a, const Vec3<Real> &b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

template <typename Real>
inline Real v3square(const Vec3<Real> &a)
{
	return a.x * a.x + a.y * a.y + a.z * a.z;
}

/* distance() in the source returns the SQUARED separation. */
template <typename Real>
inline Real v3distance(const Vec3<Real> &a, const Vec3<Real> &b)
{
	const Vec3<Real> d = v3sub(a, b);
	return v3square(d);
}

template <typename Real>
inline Vec3<Real> v3cross(const Vec3<Real> &a, const Vec3<Real> &b)
{
	return Vec3<Real>{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}

/* cosine() = dot / sqrt(a2 * b2) -- keep the single sqrt of the product. */
template <typename Real>
inline Real v3cosine(const Vec3<Real> &a, const Vec3<Real> &b)
{
	const Real ab = v3dot(a, b);
	const Real a2 = v3square(a);
	const Real b2 = v3square(b);
	return ab / sycl::sqrt(a2 * b2);
}

/* angle() = atan2(|a x b|, a . b). */
template <typename Real>
inline Real v3angle(const Vec3<Real> &a, const Vec3<Real> &b)
{
	const Vec3<Real> ab = v3cross(a, b);
	return sycl::atan2(sycl::sqrt(v3square(ab)), v3dot(a, b));
}

/* dihedral() over three bond vectors. */
template <typename Real>
inline Real v3dihedral(const Vec3<Real> &a, const Vec3<Real> &b, const Vec3<Real> &c)
{
	const Vec3<Real> ab = v3cross(a, b);
	const Vec3<Real> bc = v3cross(b, c);
	const Real b1 = sycl::sqrt(v3square(b));
	return sycl::atan2(v3dot(ab, c) * b1, v3dot(ab, bc));
}

template <typename Real>
inline Real dihedral_4_eval(const Vec3<Real> &a0, const Vec3<Real> &a1,
                            const Vec3<Real> &a2, const Vec3<Real> &a3)
{
	return v3dihedral(v3sub(a1, a0), v3sub(a2, a1), v3sub(a3, a2));
}

/* dihedral_rama(): |b| supplied by the caller (1.46 / 1.53). */
template <typename Real>
inline Real dihedral_rama_eval(const Vec3<Real> &a0, const Vec3<Real> &a1,
                               const Vec3<Real> &a2, const Vec3<Real> &a3, Real b1)
{
	const Vec3<Real> a = v3sub(a1, a0);
	const Vec3<Real> b = v3sub(a2, a1);
	const Vec3<Real> c = v3sub(a3, a2);
	const Vec3<Real> ab = v3cross(a, b);
	const Vec3<Real> bc = v3cross(b, c);
	return sycl::atan2(v3dot(ab, c) * b1, v3dot(ab, bc));
}

/* cosangle(a,b,c): cosine of the a-b-c angle. */
template <typename Real>
inline Real cosangle_eval(const Vec3<Real> &a, const Vec3<Real> &b, const Vec3<Real> &c)
{
	return v3cosine(v3sub(a, b), v3sub(c, b));
}

/* convert_to_index(): 1..26 for 'A'..'Z', -1 otherwise. */
inline int m1_aa_index(char id)
{
	const int ans = id - 'A' + 1;
	return (ans < 1 || ans > 26) ? -1 : ans;
}

/* ---------------------------------------------------------------------
   vdW potentials (energy_device.h vdw_lj / vdw_hard_cutoff / dispatch).
   --------------------------------------------------------------------- */

template <typename Real>
inline Real vdw_hard_cutoff_eval(const Vec3<Real> &r1, const Vec3<Real> &r2,
                                 Real Rmin, Real clash_energy)
{
	const Real dis2 = v3distance(r1, r2);
	const Real sqp = static_cast<Real>(0.95) * Rmin * Rmin;
	return (dis2 < sqp) ? clash_energy * sqp / dis2 : static_cast<Real>(0);
}

template <typename Real>
inline Real vdw_lj_eval(const Vec3<Real> &r1, const Vec3<Real> &r2,
                        Real Rmin, Real depth, Real rel_cutoff,
                        Real energy_shift, Real clash_energy)
{
	Real dis2 = v3distance(r1, r2);
	const Real Rmin2 = Rmin * Rmin;
	int clashing = 0;
	if (dis2 > (rel_cutoff * rel_cutoff * Rmin2))
		return static_cast<Real>(0);
	if (dis2 < static_cast<Real>(0.4) * Rmin2) {
		clashing = 1;
		dis2 = static_cast<Real>(0.4) * Rmin2;
	}
	Real p6 = Rmin2 / dis2;
	p6 *= (p6 * p6);
	const Real ans = depth * p6 * (p6 - static_cast<Real>(2)) - energy_shift;
	if (clashing)
		return (ans > clash_energy) ? ans : clash_energy;
	return ans;
}

template <typename Real>
inline Real vdw_dispatch_eval(int potential, const Vec3<Real> &r1, const Vec3<Real> &r2,
                              Real Rmin, Real depth, Real rel_cutoff,
                              Real energy_shift, Real clash_energy)
{
	if (potential == 1 /* HARD_CUTOFF_VDW_POTENTIAL */)
		return vdw_hard_cutoff_eval(r1, r2, Rmin, clash_energy);
	return vdw_lj_eval(r1, r2, Rmin, depth, rel_cutoff, energy_shift, clash_energy);
}

/* Per-lane Real-typed copy of the vdW constants (cast once, not per pair). */
template <typename Real>
struct VdwConsts {
	Real rca, rcb, rc, rn, ro;
	Real rel, shift, clashE;
	Real ca_sqrt, cb_sqrt, c_sqrt, n_sqrt, o_sqrt;
	Real depth_ca_ca, depth_ca_cb, depth_ca_c, depth_ca_n, depth_ca_o;
	Real depth_cb_cb, depth_cb_c, depth_cb_n, depth_cb_o;
	Real depth_c_c, depth_c_n, depth_c_o, depth_n_n, depth_n_o, depth_o_o;
	Real Eshift_ca_ca, Eshift_ca_cb, Eshift_ca_c, Eshift_ca_n, Eshift_ca_o;
	Real Eshift_cb_cb, Eshift_cb_c, Eshift_cb_n, Eshift_cb_o;
	Real Eshift_c_c, Eshift_c_n, Eshift_c_o, Eshift_n_n, Eshift_n_o, Eshift_o_o;
	Real backbone_cutoff, extended_cutoff, hbond_cutoff;
	int potential;
};

template <typename Real, typename ParamT = AcInternalParams>
inline VdwConsts<Real> make_vdw_consts(const ParamT &p)
{
	VdwConsts<Real> c;
	c.rca = static_cast<Real>(p.rca); c.rcb = static_cast<Real>(p.rcb);
	c.rc = static_cast<Real>(p.rc); c.rn = static_cast<Real>(p.rn); c.ro = static_cast<Real>(p.ro);
	c.rel = static_cast<Real>(p.rel_vdw_cutoff);
	c.shift = static_cast<Real>(p.vdw_shift);
	c.clashE = static_cast<Real>(p.vdw_clash_energy_at_hard_cutoff);
	c.ca_sqrt = static_cast<Real>(p.vdw_depth_ca_sqrt);
	c.cb_sqrt = static_cast<Real>(p.vdw_depth_cb_sqrt);
	c.c_sqrt = static_cast<Real>(p.vdw_depth_c_sqrt);
	c.n_sqrt = static_cast<Real>(p.vdw_depth_n_sqrt);
	c.o_sqrt = static_cast<Real>(p.vdw_depth_o_sqrt);
	c.depth_ca_ca = static_cast<Real>(p.vdw_depth_ca_ca);
	c.depth_ca_cb = static_cast<Real>(p.vdw_depth_ca_cb);
	c.depth_ca_c = static_cast<Real>(p.vdw_depth_ca_c);
	c.depth_ca_n = static_cast<Real>(p.vdw_depth_ca_n);
	c.depth_ca_o = static_cast<Real>(p.vdw_depth_ca_o);
	c.depth_cb_cb = static_cast<Real>(p.vdw_depth_cb_cb);
	c.depth_cb_c = static_cast<Real>(p.vdw_depth_cb_c);
	c.depth_cb_n = static_cast<Real>(p.vdw_depth_cb_n);
	c.depth_cb_o = static_cast<Real>(p.vdw_depth_cb_o);
	c.depth_c_c = static_cast<Real>(p.vdw_depth_c_c);
	c.depth_c_n = static_cast<Real>(p.vdw_depth_c_n);
	c.depth_c_o = static_cast<Real>(p.vdw_depth_c_o);
	c.depth_n_n = static_cast<Real>(p.vdw_depth_n_n);
	c.depth_n_o = static_cast<Real>(p.vdw_depth_n_o);
	c.depth_o_o = static_cast<Real>(p.vdw_depth_o_o);
	c.Eshift_ca_ca = static_cast<Real>(p.vdw_Eshift_ca_ca);
	c.Eshift_ca_cb = static_cast<Real>(p.vdw_Eshift_ca_cb);
	c.Eshift_ca_c = static_cast<Real>(p.vdw_Eshift_ca_c);
	c.Eshift_ca_n = static_cast<Real>(p.vdw_Eshift_ca_n);
	c.Eshift_ca_o = static_cast<Real>(p.vdw_Eshift_ca_o);
	c.Eshift_cb_cb = static_cast<Real>(p.vdw_Eshift_cb_cb);
	c.Eshift_cb_c = static_cast<Real>(p.vdw_Eshift_cb_c);
	c.Eshift_cb_n = static_cast<Real>(p.vdw_Eshift_cb_n);
	c.Eshift_cb_o = static_cast<Real>(p.vdw_Eshift_cb_o);
	c.Eshift_c_c = static_cast<Real>(p.vdw_Eshift_c_c);
	c.Eshift_c_n = static_cast<Real>(p.vdw_Eshift_c_n);
	c.Eshift_c_o = static_cast<Real>(p.vdw_Eshift_c_o);
	c.Eshift_n_n = static_cast<Real>(p.vdw_Eshift_n_n);
	c.Eshift_n_o = static_cast<Real>(p.vdw_Eshift_n_o);
	c.Eshift_o_o = static_cast<Real>(p.vdw_Eshift_o_o);
	c.backbone_cutoff = static_cast<Real>(p.vdw_backbone_cutoff);
	c.extended_cutoff = static_cast<Real>(p.vdw_extended_cutoff);
	c.hbond_cutoff = static_cast<Real>(p.hbond_cutoff);
	c.potential = p.vdw_potential;
	return c;
}

/* Side-chain gamma vdW radius / depth-sqrt lookups (aadict keyed). */
template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_vdw_radius(const ParamT &p, char id, int which)
{
	const int i = m1_aa_index(id);
	if (i < 0) return static_cast<Real>(0);
	return static_cast<Real>(which == 1 ? p.sc[i].sidechain_vdw_radius1
	                                    : p.sc[i].sidechain_vdw_radius2);
}

template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_vdw_depth_sqrt(const ParamT &p, char id, int which)
{
	const int i = m1_aa_index(id);
	if (i < 0) return static_cast<Real>(0);
	return static_cast<Real>(which == 1 ? p.sc[i].sidechain_vdw_depth1_sqrt
	                                    : p.sc[i].sidechain_vdw_depth2_sqrt);
}

/* HHvDW (energy_device.h): Pro skip, d2 >= 9 cutoff, no lower guard. */
template <typename Real, typename AAT = AcAA>
inline Real HHvDW_eval(const AAT &a, const AAT &b)
{
	if (a.id == 'P' || b.id == 'P')
		return static_cast<Real>(0);
	const Real distHH = v3distance(v3load<Real>(a.h), v3load<Real>(b.h));
	if (distHH >= static_cast<Real>(9))
		return static_cast<Real>(0);
	const Real hh2 = static_cast<Real>(2.6) * static_cast<Real>(2.6);
	const Real q = hh2 / distHH;
	const Real p6 = q * q * q;
	return static_cast<Real>(1) / sycl::sqrt(distHH) +
	       static_cast<Real>(0.1) * (p6 * p6 - static_cast<Real>(2) * p6) -
	       static_cast<Real>(0.2665);
}

/* Gamma radius/eps collection shared by exclude / exclude_neighbor. */
template <typename Real>
struct GammaSet {
	Real rg_a, rg2_a, rg_b, rg2_b;
	Real eps_a, eps2_a, eps_b, eps2_b;
};

template <typename Real, typename ParamT = AcInternalParams, typename AAT = AcAA>
inline GammaSet<Real> collect_gamma(const ParamT &p, const AAT &a, const AAT &b)
{
	GammaSet<Real> g;
	g.rg_a = g.rg2_a = g.rg_b = g.rg2_b = static_cast<Real>(0);
	g.eps_a = g.eps2_a = g.eps_b = g.eps2_b = static_cast<Real>(0);
	if (a.etc & ACPP_G__) {
		g.rg_a = sc_vdw_radius<Real>(p, a.id, 1);
		if (g.rg_a > static_cast<Real>(0)) g.eps_a = sc_vdw_depth_sqrt<Real>(p, a.id, 1);
	}
	if (a.etc & ACPP_G2_) {
		g.rg2_a = sc_vdw_radius<Real>(p, a.id, 2);
		if (g.rg2_a > static_cast<Real>(0)) g.eps2_a = sc_vdw_depth_sqrt<Real>(p, a.id, 2);
	}
	if (b.etc & ACPP_G__) {
		g.rg_b = sc_vdw_radius<Real>(p, b.id, 1);
		if (g.rg_b > static_cast<Real>(0)) g.eps_b = sc_vdw_depth_sqrt<Real>(p, b.id, 1);
	}
	if (b.etc & ACPP_G2_) {
		g.rg2_b = sc_vdw_radius<Real>(p, b.id, 2);
		if (g.rg2_b > static_cast<Real>(0)) g.eps2_b = sc_vdw_depth_sqrt<Real>(p, b.id, 2);
	}
	return g;
}

/* ---------------------------------------------------------------------
   exclude(): non-neighbor vdW, exact stage order and source quirks.
   --------------------------------------------------------------------- */
template <typename Real, typename ParamT = AcInternalParams, typename AAT = AcAA>
inline Real exclude_eval(const ParamT &p, const VdwConsts<Real> &c,
                         const AAT &a, const AAT &b, Real d2)
{
	Real erg = static_cast<Real>(0);
	erg += HHvDW_eval<Real>(a, b);

	const Vec3<Real> ah = v3load<Real>(a.h), an = v3load<Real>(a.n), aca = v3load<Real>(a.ca);
	const Vec3<Real> ac = v3load<Real>(a.c), ao = v3load<Real>(a.o), acb = v3load<Real>(a.cb);
	const Vec3<Real> ag = v3load<Real>(a.g), ag2 = v3load<Real>(a.g2);
	const Vec3<Real> bh = v3load<Real>(b.h), bn = v3load<Real>(b.n), bca = v3load<Real>(b.ca);
	const Vec3<Real> bc = v3load<Real>(b.c), bo = v3load<Real>(b.o), bcb = v3load<Real>(b.cb);
	const Vec3<Real> bg = v3load<Real>(b.g), bg2 = v3load<Real>(b.g2);
	(void)ah; (void)bh;

	const int index = (a.id - '@') * 26 + (b.id - '@') - 1;
	const bool gamma_on = (p.use_gamma_atoms != 0);
	const bool both_cys = (a.id == 'C' && b.id == 'C');
	const Real zero = static_cast<Real>(0);

	if (gamma_on) {
		/* 1. gamma-gamma maximum distance gate */
		if (d2 > static_cast<Real>(p.vdw_gamma_gamma_cutoff[index]))
			return erg;

		const GammaSet<Real> g = collect_gamma<Real>(p, a, b);
		Real depth;

		if (g.rg_a != zero) {
			/* Cys-Cys G1-G1 skip (upstream quirk) */
			if (g.rg_b != zero && !both_cys) {
				depth = g.eps_a * g.eps_b;
				erg += vdw_dispatch_eval(c.potential, ag, bg, g.rg_a + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg2_b != zero) {
				depth = g.eps_a * g.eps2_b;
				erg += vdw_dispatch_eval(c.potential, ag, bg2, g.rg_a + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}
		if (g.rg2_a != zero) {
			if (g.rg_b != zero) {
				depth = g.eps2_a * g.eps_b;
				erg += vdw_dispatch_eval(c.potential, ag2, bg, g.rg2_a + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg2_b != zero) {
				depth = g.eps2_a * g.eps2_b;
				erg += vdw_dispatch_eval(c.potential, ag2, bg2, g.rg2_a + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}

		/* 2. gamma-nongamma gate */
		if (d2 > static_cast<Real>(p.vdw_gamma_nongamma_cutoff[index]))
			return erg;

		/* gamma-O, both directions */
		if (g.rg_a != zero && c.ro > zero) {
			depth = g.eps_a * c.o_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag, bo, g.rg_a + c.ro, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_a != zero && c.ro > zero) {
			depth = g.eps2_a * c.o_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag2, bo, g.rg2_a + c.ro, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg_b != zero && c.ro > zero) {
			depth = g.eps_b * c.o_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg, ao, g.rg_b + c.ro, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_b != zero && c.ro > zero) {
			depth = g.eps2_b * c.o_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg2, ao, g.rg2_b + c.ro, depth, c.rel, c.shift * depth, c.clashE);
		}

		/* gamma-CB: Cys-Cys skip applies to G1 pairs only (source quirk);
		   Gly side has no CB. */
		if (g.rg_a != zero && c.rcb > zero && !both_cys && b.id != 'G') {
			depth = g.eps_a * c.cb_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag, bcb, g.rg_a + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_a != zero && c.rcb > zero && b.id != 'G') {
			depth = g.eps2_a * c.cb_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag2, bcb, g.rg2_a + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg_b != zero && c.rcb > zero && !both_cys && a.id != 'G') {
			depth = g.eps_b * c.cb_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg, acb, g.rg_b + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_b != zero && c.rcb > zero && a.id != 'G') {
			depth = g.eps2_b * c.cb_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg2, acb, g.rg2_b + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
		}

		/* gamma-C, both directions */
		if (g.rg_a != zero && c.rc > zero) {
			depth = g.eps_a * c.c_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag, bc, g.rg_a + c.rc, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_a != zero && c.rc > zero) {
			depth = g.eps2_a * c.c_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag2, bc, g.rg2_a + c.rc, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg_b != zero && c.rc > zero) {
			depth = g.eps_b * c.c_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg, ac, g.rg_b + c.rc, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_b != zero && c.rc > zero) {
			depth = g.eps2_b * c.c_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg2, ac, g.rg2_b + c.rc, depth, c.rel, c.shift * depth, c.clashE);
		}

		/* gamma-N, both directions */
		if (g.rg_a != zero && c.rn > zero) {
			depth = g.eps_a * c.n_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag, bn, g.rg_a + c.rn, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_a != zero && c.rn > zero) {
			depth = g.eps2_a * c.n_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag2, bn, g.rg2_a + c.rn, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg_b != zero && c.rn > zero) {
			depth = g.eps_b * c.n_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg, an, g.rg_b + c.rn, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_b != zero && c.rn > zero) {
			depth = g.eps2_b * c.n_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg2, an, g.rg2_b + c.rn, depth, c.rel, c.shift * depth, c.clashE);
		}

		/* gamma-CA, both directions */
		if (g.rg_a != zero && c.rca > zero) {
			depth = g.eps_a * c.ca_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag, bca, g.rg_a + c.rca, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_a != zero && c.rca > zero) {
			depth = g.eps2_a * c.ca_sqrt;
			erg += vdw_dispatch_eval(c.potential, ag2, bca, g.rg2_a + c.rca, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg_b != zero && c.rca > zero) {
			depth = g.eps_b * c.ca_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg, aca, g.rg_b + c.rca, depth, c.rel, c.shift * depth, c.clashE);
		}
		if (g.rg2_b != zero && c.rca > zero) {
			depth = g.eps2_b * c.ca_sqrt;
			erg += vdw_dispatch_eval(c.potential, bg2, aca, g.rg2_b + c.rca, depth, c.rel, c.shift * depth, c.clashE);
		}
	}

	/* 3. backbone stages; all three gates compare vdw_backbone_cutoff. */
	if (d2 > c.backbone_cutoff)
		return erg;

	/* Stage A: O-O, O-N, N-O, O-C, C-O (O-N / N-O clash-only). */
	if (c.ro > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bo, c.ro + c.ro, c.depth_o_o, c.rel, c.Eshift_o_o, c.clashE);
	if (c.ro > zero && c.rn > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bn, c.ro + c.rn, zero, c.rel, zero, c.clashE);
	if (c.rn > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, an, bo, c.rn + c.ro, zero, c.rel, zero, c.clashE);
	if (c.ro > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bc, c.ro + c.rc, c.depth_c_o, c.rel, c.Eshift_c_o, c.clashE);
	if (c.rc > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, ac, bo, c.rc + c.ro, c.depth_c_o, c.rel, c.Eshift_c_o, c.clashE);

	if (d2 > c.backbone_cutoff)
		return erg;

	/* Stage B: N-N, N-C, C-N, C-C, O-CB, CB-O, O-CA, CA-O, N-CB, CB-N,
	   C-CB, CB-C.  Source quirks: N-CB uses cb_cb depth/shift; CB-C uses
	   ca_n depth / ca_ca shift. */
	if (c.rn > zero && c.rn > zero)
		erg += vdw_dispatch_eval(c.potential, an, bn, c.rn + c.rn, c.depth_n_n, c.rel, c.Eshift_n_n, c.clashE);
	if (c.rn > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, an, bc, c.rn + c.rc, zero, c.rel, zero, c.clashE);
	if (c.rc > zero && c.rn > zero)
		erg += vdw_dispatch_eval(c.potential, ac, bn, c.rc + c.rn, zero, c.rel, zero, c.clashE);
	if (c.rc > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, ac, bc, c.rc + c.rc, c.depth_c_c, c.rel, c.Eshift_c_c, c.clashE);
	if (c.ro > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, ao, bcb, c.ro + c.rcb, c.depth_cb_o, c.rel, c.Eshift_cb_o, c.clashE);
	if (c.rcb > zero && c.ro > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bo, c.rcb + c.ro, c.depth_cb_o, c.rel, c.Eshift_cb_o, c.clashE);
	if (c.ro > zero && c.rca > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bca, c.ro + c.rca, c.depth_ca_o, c.rel, c.Eshift_ca_o, c.clashE);
	if (c.rca > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bo, c.rca + c.ro, c.depth_ca_o, c.rel, c.Eshift_ca_o, c.clashE);
	if (c.rn > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, an, bcb, c.rn + c.rcb, c.depth_cb_cb, c.rel, c.Eshift_cb_cb, c.clashE);
	if (c.rcb > zero && c.rn > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bn, c.rcb + c.rn, c.depth_cb_n, c.rel, c.Eshift_cb_n, c.clashE);
	if (c.rc > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, ac, bcb, c.rc + c.rcb, c.depth_cb_c, c.rel, c.Eshift_cb_c, c.clashE);
	if (c.rcb > zero && c.rc > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bc, c.rcb + c.rc, c.depth_ca_n, c.rel, c.Eshift_ca_ca, c.clashE);

	if (d2 > c.backbone_cutoff)
		return erg;

	/* Stage C: CA-N, N-CA, C-CA, CA-C, CB-CB, CA-CB, CB-CA, CA-CA. */
	if (c.rca > zero && c.rn > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bn, c.rca + c.rn, c.depth_ca_n, c.rel, c.Eshift_ca_n, c.clashE);
	if (c.rn > zero && c.rca > zero)
		erg += vdw_dispatch_eval(c.potential, an, bca, c.rn + c.rca, c.depth_ca_n, c.rel, c.Eshift_ca_n, c.clashE);
	if (c.rc > zero && c.rca > zero)
		erg += vdw_dispatch_eval(c.potential, ac, bca, c.rc + c.rca, c.depth_ca_c, c.rel, c.Eshift_ca_c, c.clashE);
	if (c.rca > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bc, c.rca + c.rc, c.depth_ca_c, c.rel, c.Eshift_ca_c, c.clashE);
	if (c.rcb > zero && c.rcb > zero && a.id != 'G' && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bcb, c.rcb + c.rcb, c.depth_cb_cb, c.rel, c.Eshift_cb_cb, c.clashE);
	if (c.rca > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, aca, bcb, c.rca + c.rcb, c.depth_ca_cb, c.rel, c.Eshift_ca_cb, c.clashE);
	if (c.rcb > zero && c.rca > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bca, c.rcb + c.rca, c.depth_ca_cb, c.rel, c.Eshift_ca_cb, c.clashE);
	if (c.rca > zero && c.rca > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bca, c.rca + c.rca, c.depth_ca_ca, c.rel, c.Eshift_ca_ca, c.clashE);

	return erg;
}

/* ---------------------------------------------------------------------
   exclude_neighbor(): seqdist +-1 vdW, exact source pair order.
   --------------------------------------------------------------------- */
template <typename Real, typename ParamT = AcInternalParams, typename AAT = AcAA>
inline Real exclude_neighbor_eval(const ParamT &p, const VdwConsts<Real> &c,
                                  const AAT &a, const AAT &b)
{
	Real erg = static_cast<Real>(0);
	erg += HHvDW_eval<Real>(a, b);

	const bool gamma_on = (p.use_gamma_atoms != 0);
	GammaSet<Real> g;
	g.rg_a = g.rg2_a = g.rg_b = g.rg2_b = static_cast<Real>(0);
	g.eps_a = g.eps2_a = g.eps_b = g.eps2_b = static_cast<Real>(0);
	if (gamma_on)
		g = collect_gamma<Real>(p, a, b);

	const Vec3<Real> an = v3load<Real>(a.n), aca = v3load<Real>(a.ca);
	const Vec3<Real> ac = v3load<Real>(a.c), ao = v3load<Real>(a.o), acb = v3load<Real>(a.cb);
	const Vec3<Real> ag = v3load<Real>(a.g), ag2 = v3load<Real>(a.g2);
	const Vec3<Real> bn = v3load<Real>(b.n), bca = v3load<Real>(b.ca);
	const Vec3<Real> bc = v3load<Real>(b.c), bo = v3load<Real>(b.o), bcb = v3load<Real>(b.cb);
	const Vec3<Real> bg = v3load<Real>(b.g), bg2 = v3load<Real>(b.g2);
	const Real zero = static_cast<Real>(0);
	Real depth;

	/* Backbone pairs, exact source order. */
	if (c.rc > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, ac, bo, c.rc + c.ro, c.depth_c_o, c.rel, c.Eshift_c_o, c.clashE);
	if (c.ro > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, ao, bcb, c.ro + c.rcb, c.depth_cb_o, c.rel, c.Eshift_cb_o, c.clashE);
	if (c.ro > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bc, c.ro + c.rc, c.depth_c_o, c.rel, c.Eshift_c_o, c.clashE);
	if (c.ro > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, ao, bo, c.ro + c.ro, c.depth_o_o, c.rel, c.Eshift_o_o, c.clashE);
	if (c.rca > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, aca, bcb, c.rca + c.rcb, c.depth_ca_cb, c.rel, c.Eshift_ca_cb, c.clashE);
	if (c.rca > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bc, c.rca + c.rc, c.depth_ca_c, c.rel, c.Eshift_ca_c, c.clashE);
	if (c.rca > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, aca, bo, c.rca + c.ro, c.depth_ca_o, c.rel, c.Eshift_ca_o, c.clashE);
	if (c.rcb > zero && c.rca > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bca, c.rcb + c.rca, c.depth_ca_cb, c.rel, c.Eshift_ca_cb, c.clashE);
	if (c.rcb > zero && c.rcb > zero && a.id != 'G' && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bcb, c.rcb + c.rcb, c.depth_cb_cb, c.rel, c.Eshift_cb_cb, c.clashE);
	if (c.rcb > zero && c.rc > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bc, c.rcb + c.rc, c.depth_cb_c, c.rel, c.Eshift_cb_c, c.clashE);
	if (c.rcb > zero && c.ro > zero && a.id != 'G')
		erg += vdw_dispatch_eval(c.potential, acb, bo, c.rcb + c.ro, c.depth_cb_o, c.rel, c.Eshift_cb_o, c.clashE);
	if (c.rn > zero && c.rca > zero)
		erg += vdw_dispatch_eval(c.potential, an, bca, c.rn + c.rca, c.depth_ca_n, c.rel, c.Eshift_ca_n, c.clashE);
	if (c.rn > zero && c.rcb > zero && b.id != 'G')
		erg += vdw_dispatch_eval(c.potential, an, bcb, c.rn + c.rcb, c.depth_cb_n, c.rel, c.Eshift_cb_n, c.clashE);
	/* N-C and N-O: clash-only (zero depth/shift). */
	if (c.rn > zero && c.rc > zero)
		erg += vdw_dispatch_eval(c.potential, an, bc, c.rn + c.rc, zero, c.rel, zero, c.clashE);
	if (c.rn > zero && c.ro > zero)
		erg += vdw_dispatch_eval(c.potential, an, bo, c.rn + c.ro, zero, c.rel, zero, c.clashE);

	if (gamma_on) {
		if (g.rg_b > zero) {
			if (c.rc > zero) {
				depth = g.eps_b * c.c_sqrt;
				erg += vdw_dispatch_eval(c.potential, ac, bg, c.rc + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.ro > zero) {
				depth = g.eps_b * c.o_sqrt;
				erg += vdw_dispatch_eval(c.potential, ao, bg, c.ro + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rca > zero) {
				depth = g.eps_b * c.ca_sqrt;
				erg += vdw_dispatch_eval(c.potential, aca, bg, c.rca + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rcb > zero && a.id != 'G') {
				depth = g.eps_b * c.cb_sqrt;
				erg += vdw_dispatch_eval(c.potential, acb, bg, c.rcb + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rn > zero) {
				depth = g.eps_b * c.n_sqrt;
				erg += vdw_dispatch_eval(c.potential, an, bg, c.rn + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}
		if (g.rg2_b > zero) {
			if (c.rc > zero) {
				depth = g.eps2_b * c.c_sqrt;
				erg += vdw_dispatch_eval(c.potential, ac, bg2, c.rc + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.ro > zero) {
				depth = g.eps2_b * c.o_sqrt;
				erg += vdw_dispatch_eval(c.potential, ao, bg2, c.ro + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rca > zero) {
				depth = g.eps2_b * c.ca_sqrt;
				erg += vdw_dispatch_eval(c.potential, aca, bg2, c.rca + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rcb > zero && a.id != 'G') {
				depth = g.eps2_b * c.cb_sqrt;
				erg += vdw_dispatch_eval(c.potential, acb, bg2, c.rcb + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rn > zero) {
				depth = g.eps2_b * c.n_sqrt;
				erg += vdw_dispatch_eval(c.potential, an, bg2, c.rn + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}
		if (g.rg_a != zero) {
			if (c.rca > zero) {
				depth = g.eps_a * c.ca_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag, bca, g.rg_a + c.rca, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rc > zero) {
				depth = g.eps_a * c.c_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag, bc, g.rg_a + c.rc, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.ro > zero) {
				depth = g.eps_a * c.o_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag, bo, g.rg_a + c.ro, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rcb > zero && b.id != 'G') {
				depth = g.eps_a * c.cb_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag, bcb, g.rg_a + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rn > zero) {
				depth = g.eps_a * c.n_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag, bn, g.rg_a + c.rn, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg_b != zero) {
				depth = g.eps_a * g.eps_b;
				erg += vdw_dispatch_eval(c.potential, ag, bg, g.rg_a + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg2_b != zero) {
				depth = g.eps_a * g.eps2_b;
				erg += vdw_dispatch_eval(c.potential, ag, bg2, g.rg_a + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}
		if (g.rg2_a != zero) {
			if (c.rca > zero) {
				depth = g.eps2_a * c.ca_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag2, bca, g.rg2_a + c.rca, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rc > zero) {
				depth = g.eps2_a * c.c_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag2, bc, g.rg2_a + c.rc, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.ro > zero) {
				depth = g.eps2_a * c.o_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag2, bo, g.rg2_a + c.ro, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rcb > zero && b.id != 'G') {
				depth = g.eps2_a * c.cb_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag2, bcb, g.rg2_a + c.rcb, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (c.rn > zero) {
				depth = g.eps2_a * c.n_sqrt;
				erg += vdw_dispatch_eval(c.potential, ag2, bn, g.rg2_a + c.rn, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg_b != zero) {
				depth = g.eps2_a * g.eps_b;
				erg += vdw_dispatch_eval(c.potential, ag2, bg, g.rg2_a + g.rg_b, depth, c.rel, c.shift * depth, c.clashE);
			}
			if (g.rg2_b != zero) {
				depth = g.eps2_a * g.eps2_b;
				erg += vdw_dispatch_eval(c.potential, ag2, bg2, g.rg2_a + g.rg2_b, depth, c.rel, c.shift * depth, c.clashE);
			}
		}
	}

	return erg;
}

/* ---------------------------------------------------------------------
   Backbone hydrogen bond (hstrength / hbond, fact = 1 in this config).
   --------------------------------------------------------------------- */
template <typename Real, typename ParamT = AcInternalParams>
inline Real hstrength_eval(const Vec3<Real> &N, const Vec3<Real> &H,
                           const Vec3<Real> &O, const Vec3<Real> &C,
                           const ParamT &p)
{
	Real ans = static_cast<Real>(1);
	const Vec3<Real> oh = v3sub(H, O);
	const Vec3<Real> hn = v3sub(N, H);
	const Vec3<Real> co = v3sub(O, C);
	const Real cos_oh_hn = v3cosine(oh, hn);
	if (cos_oh_hn < static_cast<Real>(0))
		return static_cast<Real>(0);
	const Real cos_co_oh = v3cosine(co, oh);
	if (cos_co_oh < static_cast<Real>(0))
		return static_cast<Real>(0);
	const Real hboh2 = static_cast<Real>(p.hboh2);
	const Real hbohn = static_cast<Real>(p.hbohn);
	const Real hbcoh = static_cast<Real>(p.hbcoh);
	const Real oh2 = v3square(oh);
	if (oh2 > hboh2)
		ans *= (hboh2 / oh2) * (hboh2 / oh2);
	if (cos_oh_hn < hbohn) {
		const Real r = cos_oh_hn / hbohn;
		ans *= r * r * r * r;
	}
	if (cos_co_oh < hbcoh) {
		const Real r = cos_co_oh / hbcoh;
		ans *= r * r * r * r;
	}
	return ans;
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real hbond_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	const Real fact = static_cast<Real>(1);
	const Real hbs = static_cast<Real>(p.hbs);
	const Vec3<Real> an = v3load<Real>(a.n), ah = v3load<Real>(a.h);
	const Vec3<Real> ao = v3load<Real>(a.o), ac = v3load<Real>(a.c);
	const Vec3<Real> bn = v3load<Real>(b.n), bh = v3load<Real>(b.h);
	const Vec3<Real> bo = v3load<Real>(b.o), bc = v3load<Real>(b.c);
	if (a.id == 'P') {
		if (b.id == 'P')
			return static_cast<Real>(0);
		return fact * -hbs * hstrength_eval(bn, bh, ao, ac, p);
	}
	if (b.id == 'P')
		return fact * -hbs * hstrength_eval(an, ah, bo, bc, p);
	return fact * -hbs * (hstrength_eval(an, ah, bo, bc, p) + hstrength_eval(bn, bh, ao, ac, p));
}

/* ---------------------------------------------------------------------
   Hydrophobic contact (gamma-atom branch active; NO_GAMMA contact kept).
   --------------------------------------------------------------------- */
template <typename Real>
inline Real hydrophobic_low_eval(Real distance, Real contact_cutoff, Real range)
{
	if (distance > contact_cutoff + range)
		return static_cast<Real>(0);
	if (distance < contact_cutoff)
		return static_cast<Real>(1);
	return (distance - contact_cutoff) / range;
}

template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_hydrophobic_radius(const ParamT &p, char id, int atom)
{
	const int i = m1_aa_index(id);
	if (i < 0) return static_cast<Real>(0);
	if (atom == ACPP_CB_) return static_cast<Real>(p.sc[i].hydrophobic_contact_radius_CB);
	if (atom == ACPP_G__) return static_cast<Real>(p.sc[i].hydrophobic_contact_radius_G1);
	if (atom == ACPP_G2_) return static_cast<Real>(p.sc[i].hydrophobic_contact_radius_G2);
	return static_cast<Real>(0);
}

template <typename AAT = AcAA, typename ParamT = AcInternalParams>
inline int hydrophobic_intensity_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	const int d = a.num - b.num;
	const int ad = (d < 0) ? -d : d;
	if (ad < p.hydrophobic_min_separation && a.chainid == b.chainid)
		return 0;
	if ((a.etc & ACPP_HYDROPHOBIC) && (b.etc & ACPP_HYDROPHOBIC)) return 2;
	if ((a.etc & ACPP_HYDROPHOBIC) && (b.etc & ACPP_AMPHIPATHIC)) return 1;
	if ((a.etc & ACPP_AMPHIPATHIC) && (b.etc & ACPP_HYDROPHOBIC)) return 1;
	if (a.etc & ACPP_HYDROPHOBIC) return -2;
	if (b.etc & ACPP_HYDROPHOBIC) return -2;
	return 0;
}

/* contact(): inactive NO_GAMMA branch leaf, kept for completeness. */
template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline int contact_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	const Real part = static_cast<Real>(p.part);
	const Vec3<Real> aca = v3load<Real>(a.ca), acb = v3load<Real>(a.cb);
	const Vec3<Real> bca = v3load<Real>(b.ca), bcb = v3load<Real>(b.cb);
	const Vec3<Real> px{(static_cast<Real>(1) - part) * aca.x + part * acb.x,
	                    (static_cast<Real>(1) - part) * aca.y + part * acb.y,
	                    (static_cast<Real>(1) - part) * aca.z + part * acb.z};
	const Vec3<Real> py{(static_cast<Real>(1) - part) * bca.x + part * bcb.x,
	                    (static_cast<Real>(1) - part) * bca.y + part * bcb.y,
	                    (static_cast<Real>(1) - part) * bca.z + part * bcb.z};
	if (v3distance(px, py) > static_cast<Real>(p.touch2))
		return 0;
	const Real split = static_cast<Real>(p.split);
	if (static_cast<Real>(-1) < split && split < static_cast<Real>(1)) {
		if (v3cosine(v3sub(acb, aca), v3sub(bcb, bca)) < split)
			return 0;
	}
	return 1;
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real hydrophobic_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	const Real kauzmann = static_cast<Real>(p.kauzmann_param);
	if (kauzmann == static_cast<Real>(0))
		return static_cast<Real>(0);
	const int intensity = hydrophobic_intensity_eval(a, b, p);
	if (intensity == 0)
		return static_cast<Real>(0);

	Real r_cb_a = static_cast<Real>(0), r_g_a = static_cast<Real>(0), r_g2_a = static_cast<Real>(0);
	Real r_cb_b = static_cast<Real>(0), r_g_b = static_cast<Real>(0), r_g2_b = static_cast<Real>(0);
	if (a.etc & ACPP_CB_) r_cb_a = sc_hydrophobic_radius<Real>(p, a.id, ACPP_CB_);
	if (a.etc & ACPP_G__) r_g_a = sc_hydrophobic_radius<Real>(p, a.id, ACPP_G__);
	if (a.etc & ACPP_G2_) r_g2_a = sc_hydrophobic_radius<Real>(p, a.id, ACPP_G2_);
	if (b.etc & ACPP_CB_) r_cb_b = sc_hydrophobic_radius<Real>(p, b.id, ACPP_CB_);
	if (b.etc & ACPP_G__) r_g_b = sc_hydrophobic_radius<Real>(p, b.id, ACPP_G__);
	if (b.etc & ACPP_G2_) r_g2_b = sc_hydrophobic_radius<Real>(p, b.id, ACPP_G2_);

	const Real range = static_cast<Real>(p.hydrophobic_cutoff_range);
	const Real zero = static_cast<Real>(0);
	Real energy = static_cast<Real>(0);

	if (p.use_gamma_atoms != 0) {
		const Vec3<Real> acb = v3load<Real>(a.cb), ag = v3load<Real>(a.g), ag2 = v3load<Real>(a.g2);
		const Vec3<Real> bcb = v3load<Real>(b.cb), bg = v3load<Real>(b.g), bg2 = v3load<Real>(b.g2);
		/* Nine combinations, exact source order. */
		if ((a.etc & ACPP_CB_) && (b.etc & ACPP_CB_) && r_cb_a > zero && r_cb_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(acb, bcb)), r_cb_a + r_cb_b, range);
		if ((a.etc & ACPP_CB_) && (b.etc & ACPP_G__) && r_cb_a > zero && r_g_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(acb, bg)), r_cb_a + r_g_b, range);
		if ((a.etc & ACPP_CB_) && (b.etc & ACPP_G2_) && r_cb_a > zero && r_g2_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(acb, bg2)), r_cb_a + r_g2_b, range);
		if ((a.etc & ACPP_G__) && (b.etc & ACPP_CB_) && r_g_a > zero && r_cb_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag, bcb)), r_g_a + r_cb_b, range);
		if ((a.etc & ACPP_G__) && (b.etc & ACPP_G__) && r_g_a > zero && r_g_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag, bg)), r_g_a + r_g_b, range);
		if ((a.etc & ACPP_G__) && (b.etc & ACPP_G2_) && r_g_a > zero && r_g2_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag, bg2)), r_g_a + r_g2_b, range);
		if ((a.etc & ACPP_G2_) && (b.etc & ACPP_CB_) && r_g2_a > zero && r_cb_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag2, bcb)), r_g2_a + r_cb_b, range);
		if ((a.etc & ACPP_G2_) && (b.etc & ACPP_G__) && r_g2_a > zero && r_g_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag2, bg)), r_g2_a + r_g_b, range);
		if ((a.etc & ACPP_G2_) && (b.etc & ACPP_G2_) && r_g2_a > zero && r_g2_b > zero)
			energy += hydrophobic_low_eval(sycl::sqrt(v3distance(ag2, bg2)), r_g2_a + r_g2_b, range);
		return -kauzmann * energy * static_cast<Real>(intensity);
	}
	/* OLD VERSION (NO_GAMMA): contact-gated constant. */
	if (contact_eval<Real>(a, b, p))
		return -kauzmann * static_cast<Real>(intensity);
	return static_cast<Real>(0);
}

/* ---------------------------------------------------------------------
   Electrostatics (zero here: recip_dielectric_param = 0) and side-chain
   H-bond (zero here: all strengths / decay width zero, angle cutoff -1).
   Both implemented faithfully so the evaluation order is preserved.
   --------------------------------------------------------------------- */
template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_charge(const ParamT &p, char id)
{
	const int i = m1_aa_index(id);
	return (i < 0) ? static_cast<Real>(0) : static_cast<Real>(p.sc[i].charged_atom_charge);
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real electrostatic_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	if (p.use_gamma_atoms != 0) {
		const Real recip = static_cast<Real>(p.recip_dielectric_param);
		if (recip <= static_cast<Real>(0))
			return static_cast<Real>(0);
		const int d = a.num - b.num;
		const int ad = (d < 0) ? -d : d;
		if (ad < p.electrostatic_min_separation && a.chainid == b.chainid)
			return static_cast<Real>(0);
		if (!(a.etc & ACPP_ELECTROSTATIC) || !(b.etc & ACPP_ELECTROSTATIC))
			return static_cast<Real>(0);
		const Real q1 = sc_charge<Real>(p, a.id);
		const Real q2 = sc_charge<Real>(p, b.id);
		if (q1 * q2 != static_cast<Real>(0)) {
			Real dist = sycl::sqrt(v3distance(v3load<Real>(a.g), v3load<Real>(b.g)));
			if (dist < static_cast<Real>(1))
				dist = static_cast<Real>(1);
			const Real debye = static_cast<Real>(p.debye_length_param);
			if (debye > static_cast<Real>(0))
				return (q1 * q2) / dist * recip * sycl::exp(-dist / debye);
			return (q1 * q2) / dist * recip;
		}
	}
	return static_cast<Real>(0);
}

template <typename Real>
inline Real linear_decay_eval(Real distance, Real contact_cutoff, Real decay_width)
{
	if (distance > contact_cutoff + decay_width)
		return static_cast<Real>(0);
	if (distance < contact_cutoff)
		return static_cast<Real>(1);
	return static_cast<Real>(1) - (distance - contact_cutoff) / decay_width;
}

template <typename ParamT = AcInternalParams>
inline int sc_hbond_donor(const ParamT &p, char id, int atom)
{
	const int i = m1_aa_index(id);
	return (i >= 0 && (p.sc[i].hydrogen_bond_donor_atoms & atom)) ? 1 : 0;
}

template <typename ParamT = AcInternalParams>
inline int sc_hbond_acceptor(const ParamT &p, char id, int atom)
{
	const int i = m1_aa_index(id);
	return (i >= 0 && (p.sc[i].hydrogen_bond_acceptor_atoms & atom)) ? 1 : 0;
}

template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_hbond_donor_radius(const ParamT &p, char id)
{
	const int i = m1_aa_index(id);
	return (i < 0) ? static_cast<Real>(0) : static_cast<Real>(p.sc[i].hydrogen_bond_donor_radius);
}

template <typename Real, typename ParamT = AcInternalParams>
inline Real sc_hbond_acceptor_radius(const ParamT &p, char id)
{
	const int i = m1_aa_index(id);
	return (i < 0) ? static_cast<Real>(0) : static_cast<Real>(p.sc[i].hydrogen_bond_acceptor_radius);
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real sidechain_hbond_eval(const AAT &a, const AAT &b, const ParamT &p)
{
	Real erg = static_cast<Real>(0);
	const int d = a.num - b.num;
	const int ad = (d < 0) ? -d : d;
	if (ad < p.sidechain_hbond_min_separation && a.chainid == b.chainid)
		return static_cast<Real>(0);

	const Real s2b = static_cast<Real>(p.sidechain_hbond_strength_s2b);
	const Real b2s = static_cast<Real>(p.sidechain_hbond_strength_b2s);
	const Real s2s = static_cast<Real>(p.sidechain_hbond_strength_s2s);
	const Real decay = static_cast<Real>(p.sidechain_hbond_decay_width);
	const Real angle_cutoff = static_cast<Real>(p.sidechain_hbond_angle_cutoff);
	const Real bb_acc = static_cast<Real>(2.25); /* BACKBONE_ACCEPTOR_RADIUS */
	const Real bb_don = static_cast<Real>(2.25); /* BACKBONE_DONOR_RADIUS */

	const Vec3<Real> ag = v3load<Real>(a.g), bg = v3load<Real>(b.g);
	const Vec3<Real> ac = v3load<Real>(a.c), bc = v3load<Real>(b.c);
	const Vec3<Real> ao = v3load<Real>(a.o), bo = v3load<Real>(b.o);
	const Vec3<Real> an = v3load<Real>(a.n), bn = v3load<Real>(b.n);
	const Vec3<Real> ah = v3load<Real>(a.h), bh = v3load<Real>(b.h);

	/* side chain donor - backbone acceptor */
	if ((a.etc & ACPP_G__) && (b.etc & ACPP_C__) && sc_hbond_donor(p, a.id, ACPP_G__)) {
		const Real hd = sycl::sqrt(v3distance(ag, bc));
		const Real dr = sc_hbond_donor_radius<Real>(p, a.id);
		if (hd < dr + bb_acc + decay) {
			if (cosangle_eval(ag, bo, bc) < angle_cutoff) {
				const Real intensity = linear_decay_eval(hd, dr + bb_acc, decay);
				if (intensity > static_cast<Real>(0))
					erg += -s2b * intensity;
			}
		}
	}
	if ((b.etc & ACPP_G__) && (a.etc & ACPP_C__) && sc_hbond_donor(p, b.id, ACPP_G__)) {
		const Real hd = sycl::sqrt(v3distance(bg, ac));
		const Real dr = sc_hbond_donor_radius<Real>(p, b.id);
		if (hd < dr + bb_acc + decay) {
			if (cosangle_eval(bg, ao, ac) < angle_cutoff) {
				const Real intensity = linear_decay_eval(hd, dr + bb_acc, decay);
				if (intensity > static_cast<Real>(0))
					erg += -s2b * intensity;
			}
		}
	}

	/* side chain acceptor - backbone donor */
	if ((a.etc & ACPP_G__) && (b.etc & ACPP_N__) && (b.etc & ACPP_H__) && sc_hbond_acceptor(p, a.id, ACPP_G__)) {
		const Real hd = sycl::sqrt(v3distance(ag, bn));
		const Real ar = sc_hbond_acceptor_radius<Real>(p, a.id);
		if (hd < ar + bb_don + decay) {
			if (cosangle_eval(ag, bh, bn) < angle_cutoff) {
				const Real intensity = linear_decay_eval(hd, ar + bb_don, decay);
				if (intensity > static_cast<Real>(0))
					erg += -b2s * intensity;
			}
		}
	}
	if ((b.etc & ACPP_G__) && (a.etc & ACPP_N__) && (a.etc & ACPP_H__) && sc_hbond_acceptor(p, b.id, ACPP_G__)) {
		const Real hd = sycl::sqrt(v3distance(bg, an));
		const Real ar = sc_hbond_acceptor_radius<Real>(p, b.id);
		if (hd < ar + bb_don + decay) {
			if (cosangle_eval(bg, ah, an) < angle_cutoff) {
				const Real intensity = linear_decay_eval(hd, ar + bb_don, decay);
				if (intensity > static_cast<Real>(0))
					erg += -b2s * intensity;
			}
		}
	}

	/* side chain donor - side chain acceptor */
	if ((a.etc & ACPP_G__) && (b.etc & ACPP_G__)) {
		if (sc_hbond_donor(p, a.id, ACPP_G__) && sc_hbond_acceptor(p, b.id, ACPP_G__)) {
			const Real hd = sycl::sqrt(v3distance(ag, bg));
			const Real cut = sc_hbond_donor_radius<Real>(p, a.id) + sc_hbond_acceptor_radius<Real>(p, b.id);
			if (hd < cut + decay) {
				const Real intensity = linear_decay_eval(hd, cut, decay);
				if (intensity > static_cast<Real>(0))
					erg += -s2s * intensity;
			}
		}
		if (sc_hbond_donor(p, b.id, ACPP_G__) && sc_hbond_acceptor(p, a.id, ACPP_G__)) {
			const Real hd = sycl::sqrt(v3distance(ag, bg));
			const Real cut = sc_hbond_donor_radius<Real>(p, b.id) + sc_hbond_acceptor_radius<Real>(p, a.id);
			if (hd < cut + decay) {
				const Real intensity = linear_decay_eval(hd, cut, decay);
				if (intensity > static_cast<Real>(0))
					erg += -s2s * intensity;
			}
		}
	}
	return erg;
}

/* Proline phi restraint: only for directly sequential pairs, b = Pro. */
template <typename Real, typename AAT = AcAA>
inline Real proline_eval(const AAT &a, const AAT &b)
{
	if (b.id != 'P')
		return static_cast<Real>(0);
	const Real phi = dihedral_4_eval(v3load<Real>(a.c), v3load<Real>(b.n),
	                                 v3load<Real>(b.ca), v3load<Real>(b.c)) +
	                 static_cast<Real>(kM1Pi3);
	return static_cast<Real>(30) * phi * phi;
}

/* ---------------------------------------------------------------------
   Single-residue terms: stress, intramolecular clash, energy1, ramabias.
   --------------------------------------------------------------------- */
template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real stress_eval(const AAT &a, const ParamT &p)
{
	const Vec3<Real> nca = v3sub(v3load<Real>(a.ca), v3load<Real>(a.n));
	const Vec3<Real> cac = v3sub(v3load<Real>(a.c), v3load<Real>(a.ca));
	const Real beta = v3angle(nca, cac) - static_cast<Real>(p.stress_angle);
	return static_cast<Real>(p.stress_k) * beta * beta;
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real clash_eval(const AAT &a, const ParamT &p, const VdwConsts<Real> &c)
{
	Real erg = static_cast<Real>(0);
	if (p.use_gamma_atoms != 0) {
		if (a.etc & ACPP_G__) {
			const Real rg = sc_vdw_radius<Real>(p, a.id, 1);
			if (rg >= static_cast<Real>(0)) {
				if ((a.etc & ACPP_O__) && c.ro > static_cast<Real>(0)) {
					const Real depth = sc_vdw_depth_sqrt<Real>(p, a.id, 1) * c.o_sqrt;
					erg += vdw_dispatch_eval(c.potential, v3load<Real>(a.g), v3load<Real>(a.o),
					                         rg + c.ro, depth, c.rel, c.shift * depth, c.clashE);
				}
			}
		}
		if (a.etc & ACPP_G2_) {
			const Real rg = sc_vdw_radius<Real>(p, a.id, 2);
			if (rg >= static_cast<Real>(0)) {
				if ((a.etc & ACPP_O__) && c.ro > static_cast<Real>(0)) {
					const Real depth = sc_vdw_depth_sqrt<Real>(p, a.id, 2) * c.o_sqrt;
					erg += vdw_dispatch_eval(c.potential, v3load<Real>(a.g2), v3load<Real>(a.o),
					                         rg + c.ro, depth, c.rel, c.shift * depth, c.clashE);
				}
			}
		}
	}
	return erg;
}

template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams>
inline Real energy1_eval(const AAT &a, const ParamT &p, const VdwConsts<Real> &c)
{
	const Real s1 = stress_eval<Real>(a, p);
	const Real c1 = clash_eval(a, p, c);
	return s1 + c1;
}

/* ramabias(): exact 2-degree bins, truncating cast, no clamp (release).
   The reference dumper guarantees in-range indices; the device guard only
   protects against malformed input and never fires on the verified suite. */
template <typename Real, typename AAT = AcAA, typename RamaT = AcRamaTables>
inline Real ramabias_eval(const AAT &prev, const AAT &a, const AAT &next,
                          const RamaT &rama)
{
	const Real phi = dihedral_rama_eval(v3load<Real>(prev.c), v3load<Real>(a.n),
	                                    v3load<Real>(a.ca), v3load<Real>(a.c),
	                                    static_cast<Real>(1.46));
	const Real psi = dihedral_rama_eval(v3load<Real>(a.n), v3load<Real>(a.ca),
	                                    v3load<Real>(a.c), v3load<Real>(next.n),
	                                    static_cast<Real>(1.53));
	const Real binw = static_cast<Real>(2 * kM1Pi180);
	const int segphi = static_cast<int>((phi + static_cast<Real>(kM1Pi)) / binw);
	const int segpsi = static_cast<int>((psi + static_cast<Real>(kM1Pi)) / binw);
	const int ind = segphi * 180 + segpsi;
	if (ind < 0 || ind >= ACPP_RAMA_TABLE_LEN)
		return static_cast<Real>(0);
	auto tab = rama.alaprob[ind];
	switch (a.id) {
	case 'A': tab = rama.alaprob[ind]; break;
	case 'G': tab = rama.glyprob[ind]; break;
	default:  tab = rama.ramaprob[ind]; break;
	}
	return -static_cast<Real>(tab);
}

/* ---------------------------------------------------------------------
   energy2(): exact pairwise assembly.  a is the higher-numbered residue,
   b the lower (matching energy_matrix_calculate's energy2(aa+i, aa+j)).
   Bias=NULL -> the Go-bias term is identically zero and omitted.
   --------------------------------------------------------------------- */
template <typename Real, typename AAT = AcAA, typename ParamT = AcInternalParams, typename RamaT = AcRamaTables>
inline Real energy2_pair_eval(const AAT &a, const AAT &b,
                              const ParamT &p, const VdwConsts<Real> &c,
                              const RamaT &rama)
{
	(void)rama;
	Real retval = static_cast<Real>(0);
	retval += hydrophobic_eval<Real>(a, b, p);
	if (p.use_gamma_atoms != 0) {
		retval += electrostatic_eval<Real>(a, b, p);
		retval += sidechain_hbond_eval<Real>(a, b, p);
	}

	int seqdist;
	if (a.chainid == b.chainid) {
		seqdist = b.num - a.num;
	} else {
		const int dc = b.chainid - a.chainid;
		seqdist = 1000 * ((dc < 0) ? -dc : dc);
	}

	switch (seqdist) {
	case 1:
		retval += exclude_neighbor_eval(p, c, a, b) + hbond_eval<Real>(a, b, p) + proline_eval<Real>(a, b);
		break;
	case -1:
		retval += exclude_neighbor_eval(p, c, b, a) + hbond_eval<Real>(b, a, p) + proline_eval<Real>(b, a);
		break;
	default: {
		const Real d2 = v3distance(v3load<Real>(a.ca), v3load<Real>(b.ca));
		if (d2 < c.extended_cutoff) {
			retval += exclude_eval(p, c, a, b, d2);
			if (d2 < c.hbond_cutoff)
				retval += hbond_eval<Real>(a, b, p);
		}
		break;
	}
	}
	return retval;
}

/* ---------------------------------------------------------------------
   Cooperative 32-lane kernel: 1 team of 32 lanes = 1 peptide/replica.
   Singles and pairs are striped across the lanes; every erg entry is
   computed by exactly one lane with the CPU's exact arithmetic order.
   Totals reduce via XOR butterfly (sg_size >= 32) or the flat two-barrier
   lane-0 local-memory scan (sg_size < 32, SSCP CBS safe).
   --------------------------------------------------------------------- */
template <typename Real, int RepsPerWg>
class InternalEnergyM1Kernel;

template <typename Real, int RepsPerWg = 1>
sycl::event launch_internal_energy_m1(sycl::queue &q,
                                      const AcInternalParams *d_params,
                                      const AcRamaTables *d_rama,
                                      const AcM1Case *d_cases,
                                      AcM1Result *d_results,
                                      const int num_cases)
{
	constexpr int kWgSize = RepsPerWg * kM1LanesPerRep;
	const int num_wgs = (num_cases + RepsPerWg - 1) / RepsPerWg;
	const size_t global_size = static_cast<size_t>(num_wgs) * static_cast<size_t>(kWgSize);

	return q.submit([&](sycl::handler &h) {
		/* Fallback-path per-lane diagonal partial sums (flat scan by lane 0). */
		sycl::local_accessor<Real, 1> sm_loc(sycl::range<1>(kWgSize), h);

		h.parallel_for<InternalEnergyM1Kernel<Real, RepsPerWg>>(
			sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kWgSize)),
			[=](sycl::nd_item<1> it) {
				const auto g = it.get_group();
				const auto sg = it.get_sub_group();
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep_in_wg = lid / kM1LanesPerRep;
				const int lane = lid % kM1LanesPerRep;
				const int case_idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep_in_wg;
				const bool active = (case_idx < num_cases);
				const int sg_size = static_cast<int>(sg.get_local_range()[0]);
				const bool use_sg_shuffle = (sg_size >= kM1LanesPerRep);

				Real loc_part = static_cast<Real>(0);

				if (active) {
					const AcPeptideState &st = d_cases[case_idx].state;
					const int NAA = st.NAA;
					const int nreal = NAA - 1;
					const VdwConsts<Real> c = make_vdw_consts<Real>(*d_params);

					/* Row/column 0 carry external energy in ADCP; M1 zeroes them. */
					for (int k = lane; k < NAA; k += kM1LanesPerRep) {
						d_results[case_idx].erg[0][k] = 0.0;
						d_results[case_idx].erg[k][0] = 0.0;
					}

					/* Diagonal: energy1(i) + interior ramabias(i-1,i,i+1). */
					for (int k = lane; k < nreal; k += kM1LanesPerRep) {
						const int i = k + 1;
						Real e1 = energy1_eval<Real>(st.aa[i], *d_params, c);
						if (i >= 2 && i <= NAA - 2)
							e1 += ramabias_eval<Real>(st.aa[i - 1], st.aa[i], st.aa[i + 1], *d_rama);
						d_results[case_idx].erg[i][i] = static_cast<double>(e1);
						loc_part += e1;
					}

					/* Lower-triangle pairs (i > j), striped across 32 lanes.
					   Index decode is integer math (double sqrt only locates
					   the row; the while loops make it exact). */
					const int npairs = nreal * (nreal - 1) / 2;
					for (int pidx = lane; pidx < npairs; pidx += kM1LanesPerRep) {
						int t = static_cast<int>((1.0 + sycl::sqrt(1.0 + 8.0 * static_cast<double>(pidx))) * 0.5);
						while (t * (t + 1) / 2 <= pidx) ++t;
						while (t * (t - 1) / 2 > pidx) --t;
						const int i = t + 1;
						const int j = pidx - t * (t - 1) / 2 + 1;
						const Real e2 = energy2_pair_eval<Real>(st.aa[i], st.aa[j], *d_params, c, *d_rama);
						d_results[case_idx].erg[i][j] = static_cast<double>(e2);
						d_results[case_idx].erg[j][i] = static_cast<double>(e2);
					}
				}

				/* loc_energy: deterministic reduction of the diagonal partial
				   sums (each lane owns at most one diagonal entry for
				   NAA <= 33, so the lane-ordered scan is ascending-i exact).
				   tot_internal: lane 0 reproduces totenergy()'s exact
				   row-major accumulation seeded with the recorded external
				   total, then subtracts it -- bit-exact with the CPU's
				   totenergy() - extenergy() including the external
				   round-trip.  Both paths use flat barriers at group-uniform
				   control flow; no loop-carried private scalar crosses a
				   barrier (the scan accumulators are created after it). */
				if (use_sg_shuffle) {
					/* GPU fast path: 5-step XOR butterfly; masks 16..1 never
					   cross bit 5, safe for Wave32 and Wave64 sub-groups and
					   for RepsPerWg > 1 (each replica owns whole 32-lane
					   chunks). */
					Real rl = loc_part;
					for (int mask = kM1LanesPerRep / 2; mask > 0; mask >>= 1)
						rl += sycl::permute_group_by_xor(sg, rl, mask);
					if (active && lane == 0)
						d_results[case_idx].loc_energy = static_cast<double>(rl);
					sycl::group_barrier(g);
					if (active && lane == 0) {
						const int NAA = d_cases[case_idx].state.NAA;
						const Real extE = static_cast<Real>(d_cases[case_idx].ext_energy_ref);
						Real acc = extE;
						for (int i = 0; i < NAA; ++i)
							for (int j = 0; j <= i; ++j)
								acc += static_cast<Real>(d_results[case_idx].erg[i][j]);
						d_results[case_idx].tot_internal = static_cast<double>(acc - extE);
					}
				} else {
					/* SSCP-safe fallback (CPU OpenMP / SSCP, sg_size < 32):
					   publish partials, one flat barrier, lane-0 serial scans,
					   second barrier before any reuse. */
					sm_loc[lid] = loc_part;
					sycl::group_barrier(g);
					if (active && lane == 0) {
						const int base_l = rep_in_wg * kM1LanesPerRep;
						Real rl = static_cast<Real>(0);
						for (int k = 0; k < kM1LanesPerRep; ++k)
							rl += sm_loc[base_l + k];
						d_results[case_idx].loc_energy = static_cast<double>(rl);
						const int NAA = d_cases[case_idx].state.NAA;
						const Real extE = static_cast<Real>(d_cases[case_idx].ext_energy_ref);
						Real acc = extE;
						for (int i = 0; i < NAA; ++i)
							for (int j = 0; j <= i; ++j)
								acc += static_cast<Real>(d_results[case_idx].erg[i][j]);
						d_results[case_idx].tot_internal = static_cast<double>(acc - extE);
					}
					sycl::group_barrier(g);
				}
			});
	});
}

} // namespace adcp_acpp

#endif /* ADCP_ACPP_ENERGY_INTERNAL_HPP */