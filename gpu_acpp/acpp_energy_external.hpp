#ifndef ADCP_ACPP_ENERGY_EXTERNAL_HPP
#define ADCP_ACPP_ENERGY_EXTERNAL_HPP

/* M2 external (receptor grid) energy: a device port of ADenergyNoClash().
 *
 * One 32-lane team per peptide replica.  Lane 0 replays the reference rand()
 * tape (recorded by m2_ref.c) into local memory and keeps the running peptide
 * state; the 32 lanes evaluate one rotamer each with hardware sub-group
 * shuffles when the sub-group is a full wavefront and with a flat two-barrier
 * local-memory reduction otherwise.
 *
 * Every sycl::group_barrier() below sits at work-group-uniform control flow.
 * For RepsPerWg > 1 the perturbation loop always runs kM2MaxPerts iterations,
 * the direction loop always runs 2, and the residue step loop always runs the
 * work-group's longest range, so replicas with a different mod, num_rand,
 * amino-acid identity or residue count cannot deadlock against each other.
 * For RepsPerWg == 1 all 32 lanes drive the SAME replica, so the loops use tight
 * exact bounds (dir < ndir, pert < num_rand, step < len): do_score / num_rand /
 * ndir are uniform across the team, keeping every barrier uniform while skipping
 * the provably inactive iterations.
 */

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "acpp_types.h"
#include "acpp_peptide_types.h"
#include "acpp_score_kernel.hpp"

namespace adcp_acpp {

#include "acpp_energy_external_types.h"

/* The reference build (gpu_acpp/Makefile) compiles with ADCP_ROTAMER_CAP=20. */
constexpr int kM2RotamerCap = 20;
constexpr int kM2Lanes = 32;
constexpr int kM2MaxPerts = ACPP_MAX_NUM_RAND;
constexpr double kM2RandMax = 2147483647.0; /* glibc RAND_MAX */

/* Deterministic replay of the reference rand() tape. */
struct AcTapeRng {
	const int32_t *draws;
	int cursor;

	int next_int() { return draws[cursor++]; }
};

template <typename Sg, typename Gr>
inline void m2_barrier(bool shuffle, const Sg &sg, const Gr &group)
{
	if (shuffle) {
		sycl::group_barrier(sg);
	} else {
		sycl::group_barrier(group);
	}
}

/* ---------------------------------------------------------------- grid --- */

/* Exact FP64 trilinear grid energy (modes 1a/1b). */
template <typename MapT>
inline double m2_grid(const DeviceGridView<MapT> &g, double x, double y, double z,
		      int atype, double charge)
{
	return gridenergy_eval<MapT, double>(g, x, y, z, atype, charge);
}

/* Pure-FP32 grid energy (mode 3, report-only). */
template <typename MapT>
inline float m2_grid(const DeviceGridView<MapT> &g, float x, float y, float z,
		     int atype, float charge)
{
	const float gx = (x - g.centerX_f) * g.invSpacing_f + g.gridHalfX_f;
	const float gy = (y - g.centerY_f) * g.invSpacing_f + g.gridHalfY_f;
	const float gz = (z - g.centerZ_f) * g.invSpacing_f + g.gridHalfZ_f;
	const float v[3] = {gx, gy, gz};
	const float mx[3] = {g.gridMaxX_f, g.gridMaxY_f, g.gridMaxZ_f};

	float pen = 0.f;
	bool out = false;
	for (int d = 0; d < 3; ++d) {
		if (v[d] <= 0.f || v[d] >= mx[d]) {
			const float od = (v[d] <= 0.f) ? -v[d] : v[d] - mx[d];
			pen += od * od;
			out = true;
			if (pen > 1.0e9f) {
				return 10.0f;
			}
		}
	}
	if (out) {
		return (pen > 10000.0f) ? 10000.0f : (pen * 0.01f);
	}

	const int ix = static_cast<int>(gx), iy = static_cast<int>(gy), iz = static_cast<int>(gz);
	const float fx = gx - ix, fy = gy - iy, fz = gz - iz;
	const float lx = 1.f - fx, ly = 1.f - fy, lz = 1.f - fz;
	const float w[8] = {lx * ly * lz, lx * ly * fz, lx * fy * lz, lx * fy * fz,
			    fx * ly * lz, fx * ly * fz, fx * fy * lz, fx * fy * fz};
	const int c[8] = {iz * g.planeXY + iy * g.NX + ix,
			  (iz + 1) * g.planeXY + iy * g.NX + ix,
			  iz * g.planeXY + (iy + 1) * g.NX + ix,
			  (iz + 1) * g.planeXY + (iy + 1) * g.NX + ix,
			  iz * g.planeXY + iy * g.NX + ix + 1,
			  (iz + 1) * g.planeXY + iy * g.NX + ix + 1,
			  iz * g.planeXY + (iy + 1) * g.NX + ix + 1,
			  (iz + 1) * g.planeXY + (iy + 1) * g.NX + ix + 1};

	float atom = 0.f, elec = 0.f, desolv = 0.f;
	for (int k = 0; k < 8; ++k) {
		const auto ed = g.ed_map[c[k]];
		atom   += w[k] * static_cast<float>(g.atom_maps[atype][c[k]]);
		elec   += w[k] * static_cast<float>(ed.x());
		desolv += w[k] * static_cast<float>(ed.y());
	}
	return atom + sycl::fabs(charge) * desolv + charge * elec;
}

/* checkClash(): plain scan.  Unlike the reference's double-counted `ind`,
   the team tracks `sm_ind` as an ATOM count, so n here is the number of
   atoms (triples) written in coords, not the number of scalars. */
template <typename Real>
inline bool m2_clash(Real x, Real y, Real z, const Real *c, int n)
{
	for (int k = 0; k < n; ++k) {
		const Real dx = x - c[3 * k];
		const Real dy = y - c[3 * k + 1];
		const Real dz = z - c[3 * k + 2];
		if (dx * dx + dy * dy + dz * dz < static_cast<Real>(ACPP_CLASH_R2)) {
			return true;
		}
	}
	return false;
}

template <typename Real>
inline bool m2_is_better(Real s_a, int o_a, Real s_b, int o_b)
{
	return (s_a < s_b) || (s_a == s_b && o_a < o_b);
}

inline void m2_build_align_matrix_pro(const float N[3], const float CA[3], const float CB[3],
                                      float mat[3][4])
{
	float v1[3], v2[3], v3[3];
	for (int i = 0; i < 3; ++i) v1[i] = CA[i] - N[i];
	float inv_n1 = static_cast<float>(
		1.0 / sycl::sqrt(static_cast<double>(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2])));
	for (int i = 0; i < 3; ++i) v1[i] *= inv_n1;

	for (int i = 0; i < 3; ++i) v3[i] = CB[i] - CA[i];
	float inv_n3 = static_cast<float>(
		1.0 / sycl::sqrt(static_cast<double>(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2])));
	for (int i = 0; i < 3; ++i) v3[i] *= inv_n3;

	v2[0] = v3[1] * v1[2] - v3[2] * v1[1];
	v2[1] = v3[2] * v1[0] - v3[0] * v1[2];
	v2[2] = v3[0] * v1[1] - v3[1] * v1[0];
	float inv_v2 = static_cast<float>(
		1.0 / sycl::sqrt(static_cast<double>(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2])));
	for (int i = 0; i < 3; ++i) v2[i] = v2[i] * inv_v2;

	v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
	v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
	v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
	float inv_v3 = static_cast<float>(
		1.0 / sycl::sqrt(static_cast<double>(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2])));
	for (int i = 0; i < 3; ++i) v3[i] = v3[i] * inv_v3;

	for (int i = 0; i < 3; ++i) {
		mat[i][0] = v1[i];
		mat[i][1] = v2[i];
		mat[i][2] = v3[i];
		mat[i][3] = CA[i];
	}
}

/* ------------------------------------------------------------- scoring --- */

/* One residue's side-chain search (scoreSideChainNoClash / scoreSideChain).
 *
 * Lane 0 owns the reference rand() tape and the running winner; the team
 * evaluates the rotamers.  Outputs, valid in local memory after the call:
 *   best[rep]  - value the reference returns (1000.0 on an out-of-box score)
 *   rot[rep]   - SCRot after the call, -1 when no rotamer beat the incumbent
 *   gflag[rep] - 1 when the reference switch ran and g/g2 were written
 *   aux[ab+0..2] - g, aux[ab+3..5] - g2                                   */
template <typename MapT, typename Real, bool F32Mode, bool ExactLoops, typename AAT, typename Rng>
inline void m2_score(const DeviceGridView<MapT> &grid, const AcRotamerTable *tbl,
		     const AAT &a, int num_rand, bool do_score, Real *coords, int n_coords,
		     Rng rng, sycl::nd_item<1> it, int rep, int lane,
		     int *indices, Real *aux, Real *scores, int *ords, Real *best,
		     int *rot, float *win, float *last, Real *center, int *cursor,
		     int *gflag)
{
	const auto sg = it.get_sub_group();
	const auto group = it.get_group();
	const bool shuffle = static_cast<int>(sg.get_local_range()[0]) >= kM2Lanes;

	const char id = a.id;
	const bool pro = do_score && id == 'P';
	const int lib = do_score ? acpp_aa_id_to_lib(id) : 0;
	const int nb_atoms = do_score ? tbl->nbAtoms[lib] : 0;
	const int nb_rot = do_score ? tbl->nbRot[lib] : 0;
	const int ao = tbl->atomOffset[lib];
	const int co = tbl->coordOffset[lib];
	const int ab = rep * 10;
	const int base = rep * 3 * ACPP_MAX_ROTAMERS;

	Real best_score = static_cast<Real>(ACPP_BEST_SCORE_INIT);
	int best_rot = -1;
	float win_mat[3][4] = {{0.f}};
	float last_mat[3][4] = {{0.f}};

	if (!shuffle && lane == 0) {
		best[rep] = static_cast<Real>(ACPP_BEST_SCORE_INIT);
		rot[rep] = -1;
		gflag[rep] = 0;
		for (int k = 0; k < 12; ++k) {
			win[rep * 12 + k] = 0.f;
			last[rep * 12 + k] = 0.f;
		}
	}
	m2_barrier(shuffle, sg, group);

	/* Opt 2: with one replica per work-group every lane shares do_score/num_rand,
	   so the exact perturbation count keeps all barriers uniform while skipping
	   the inactive (and, for G/A/C/PRO-with-do_score-false, all) iterations. */
	const int max_pert = ExactLoops ? (do_score ? num_rand : 0) : kM2MaxPerts;
	for (int pert = 0; pert < max_pert; ++pert) {
		const bool active = do_score && (pert < num_rand);

		/* Lane 0 lays out this perturbation: 3 jitter draws (not for the
		   unperturbed frame), then the rotamer order straight off the tape. */
		if (active && lane == 0) {
			AcTapeRng tape{rng.draws, cursor[rep]};
			for (int d = 0; d < 3; ++d) {
				if (pert == 0) {
					aux[ab + pert * 3 + d] = static_cast<Real>(0);
				} else if constexpr (F32Mode) {
					aux[ab + pert * 3 + d] =
						static_cast<Real>(0.5) * static_cast<Real>(tape.next_int())
						/ static_cast<Real>(kM2RandMax);
				} else {
					aux[ab + pert * 3 + d] =
						static_cast<Real>(0.5 * tape.next_int() / kM2RandMax);
				}
			}
			int n_eval_p = nb_rot;
			if (nb_rot > kM2RotamerCap) {
				/* Reference: for (i = 0; i < nbRot; i++) { i = rand() % nbRot;
				   if (++rotCount > cap) break; score i; }.  The trailing i++
				   exits the loop right after a drawn index hits nbRot - 1, so
				   a perturbation may score fewer than cap rotamers, and the
				   extra (cap + 1)-th draw happens only when all cap rotamers
				   were scored. */
				n_eval_p = 0;
				int last_r = -1;
				for (int ord = 0; ord < kM2RotamerCap; ++ord) {
					last_r = tape.next_int() % nb_rot;
					indices[base + pert * ACPP_MAX_ROTAMERS + ord] = last_r;
					++n_eval_p;
					if (last_r == nb_rot - 1) {
						break;
					}
				}
				if (n_eval_p == kM2RotamerCap && last_r != nb_rot - 1) {
					(void)tape.next_int();
				}
			} else {
				for (int ord = 0; ord < nb_rot; ++ord) {
					indices[base + pert * ACPP_MAX_ROTAMERS + ord] = ord;
				}
			}
			indices[base + pert * ACPP_MAX_ROTAMERS + ACPP_MAX_ROTAMERS - 1] = n_eval_p;
			cursor[rep] = tape.cursor;
		}
		m2_barrier(shuffle, sg, group);

		float mat[3][4] = {{0.f}};
		if (active) {
			float N[3], CA[3], CB[3];
			for (int d = 0; d < 3; ++d) {
				if constexpr (F32Mode) {
					N[d] = (pert == 0)
						? static_cast<float>(a.n[d])
						: static_cast<float>(a.n[d]) + aux[ab + pert * 3 + d] - 0.25f;
				} else {
					N[d] = static_cast<float>(pert == 0
						? a.n[d]
						: a.n[d] + static_cast<double>(aux[ab + pert * 3 + d]) - 0.25);
				}
				CA[d] = static_cast<float>(a.ca[d]);
				CB[d] = static_cast<float>(a.cb[d]);
			}
			if (pro) {
				if constexpr (F32Mode) { build_align_matrix_f32(N, CA, CB, mat); }
				else { m2_build_align_matrix_pro(N, CA, CB, mat); }
			} else {
				build_align_matrix(N, CA, CB, mat);
			}
			if (shuffle) {
				for (int k = 0; k < 12; ++k) {
					reinterpret_cast<float *>(last_mat)[k] =
						reinterpret_cast<float *>(mat)[k];
				}
			} else if (lane == 0) {
				for (int k = 0; k < 12; ++k) {
					last[rep * 12 + k] = reinterpret_cast<float *>(mat)[k];
				}
			}
		}

		Real lane_best = static_cast<Real>(ACPP_BEST_SCORE_INIT);
		/* -1, not a large ordinal: the reference keeps its 99999.0 incumbent
		   on a tie (strict <), so a rotamer scoring exactly 99999.0 must not
		   replace the untouched slot. */
		int lane_ord = -1;

		if (active) {
			const double m00 = mat[0][0], m01 = mat[0][1], m02 = mat[0][2], m03 = mat[0][3];
			const double m10 = mat[1][0], m11 = mat[1][1], m12 = mat[1][2], m13 = mat[1][3];
			const double m20 = mat[2][0], m21 = mat[2][1], m22 = mat[2][2], m23 = mat[2][3];

			const int n_eval_p =
				indices[base + pert * ACPP_MAX_ROTAMERS + ACPP_MAX_ROTAMERS - 1];
			for (int ord = lane; ord < n_eval_p; ord += kM2Lanes) {
				const int r = indices[base + pert * ACPP_MAX_ROTAMERS + ord];
				const int rb = co + r * nb_atoms;
				Real score = static_cast<Real>(0);

				if (!pro) {
					for (int j = 0; j < nb_atoms; ++j) {
						const int atype = tbl->atypes[ao + j];
						Real tx, ty, tz;
						Real charge;
						if constexpr (!F32Mode) {
							const double cx = tbl->coords_f64[rb + j][0];
							const double cy = tbl->coords_f64[rb + j][1];
							const double cz = tbl->coords_f64[rb + j][2];
							tx = static_cast<Real>(static_cast<float>(
								m00 * cx + m01 * cy + m02 * cz + m03));
							ty = static_cast<Real>(static_cast<float>(
								m10 * cx + m11 * cy + m12 * cz + m13));
							tz = static_cast<Real>(static_cast<float>(
								m20 * cx + m21 * cy + m22 * cz + m23));
							charge = static_cast<Real>(tbl->charges_f64[ao + j]);
						} else {
							const float cx = tbl->coords_f32[rb + j][0];
							const float cy = tbl->coords_f32[rb + j][1];
							const float cz = tbl->coords_f32[rb + j][2];
							tx = mat[0][0] * cx + mat[0][1] * cy
							   + mat[0][2] * cz + mat[0][3];
							ty = mat[1][0] * cx + mat[1][1] * cy
							   + mat[1][2] * cz + mat[1][3];
							tz = mat[2][0] * cx + mat[2][1] * cy
							   + mat[2][2] * cz + mat[2][3];
							charge = static_cast<Real>(tbl->charges_f32[ao + j]);
						}
						if (atype != 3 && n_coords > 0
						    && m2_clash(tx, ty, tz, coords, n_coords)) {
							score += static_cast<Real>(ACPP_CLASH_PENALTY);
						}
						score += m2_grid(grid, tx, ty, tz, atype, charge);
					}
				} else {
					/* scoreSideChain(): float score, no clash test, no cap. */
					float fscore = 0.f;
					for (int j = 0; j < nb_atoms; ++j) {
						const int atype = tbl->atypes[ao + j];
						float tx, ty, tz;
						if constexpr (!F32Mode) {
							const double cx = tbl->coords_f64[rb + j][0];
							const double cy = tbl->coords_f64[rb + j][1];
							const double cz = tbl->coords_f64[rb + j][2];
							tx = static_cast<float>(m00 * cx + m01 * cy + m02 * cz + m03);
							ty = static_cast<float>(m10 * cx + m11 * cy + m12 * cz + m13);
							tz = static_cast<float>(m20 * cx + m21 * cy + m22 * cz + m23);
							fscore = static_cast<float>(fscore + m2_grid(
								grid, static_cast<double>(tx), static_cast<double>(ty),
								static_cast<double>(tz), atype, tbl->charges_f64[ao + j]));
						} else {
							const float cx = tbl->coords_f32[rb + j][0];
							const float cy = tbl->coords_f32[rb + j][1];
							const float cz = tbl->coords_f32[rb + j][2];
							tx = mat[0][0] * cx + mat[0][1] * cy
							   + mat[0][2] * cz + mat[0][3];
							ty = mat[1][0] * cx + mat[1][1] * cy
							   + mat[1][2] * cz + mat[1][3];
							tz = mat[2][0] * cx + mat[2][1] * cy
							   + mat[2][2] * cz + mat[2][3];
							fscore += m2_grid(grid, tx, ty, tz, atype,
								tbl->charges_f32[ao + j]);
						}
					}
					score = static_cast<Real>(fscore);
				}

				if (m2_is_better(score, ord, lane_best, lane_ord)) {
					lane_best = score;
					lane_ord = ord;
				}
			}
		}

		if (shuffle) {
			/* Full wavefront: 5-step XOR argmin in registers, no barrier. */
			Real rs = lane_best;
			int ro = lane_ord;
			for (int mask = kM2Lanes / 2; mask > 0; mask >>= 1) {
				const Real os = sycl::permute_group_by_xor(sg, rs, mask);
				const int oo = sycl::permute_group_by_xor(sg, ro, mask);
				if (m2_is_better(os, oo, rs, ro)) {
					rs = os;
					ro = oo;
				}
			}
			if (active && rs < best_score) {
				best_score = rs;
				best_rot = indices[base + pert * ACPP_MAX_ROTAMERS + ro];
				for (int k = 0; k < 12; ++k) {
					reinterpret_cast<float *>(win_mat)[k] =
						reinterpret_cast<float *>(mat)[k];
				}
			}
		} else {
			/* SSCP-safe fallback: publish, one group barrier, lane 0
			   scans its replica's 32 slots, one more barrier. */
			scores[rep * kM2Lanes + lane] = lane_best;
			ords[rep * kM2Lanes + lane] = lane_ord;
			sycl::group_barrier(group);
			if (lane == 0 && active) {
				const int lb = rep * kM2Lanes;
				Real rs = scores[lb];
				int ro = ords[lb];
				for (int k = 1; k < kM2Lanes; ++k) {
					if (m2_is_better(scores[lb + k], ords[lb + k], rs, ro)) {
						rs = scores[lb + k];
						ro = ords[lb + k];
					}
				}
				if (rs < best[rep]) {
					best[rep] = rs;
					rot[rep] = indices[base + pert * ACPP_MAX_ROTAMERS + ro];
					for (int k = 0; k < 12; ++k) {
						win[rep * 12 + k] = last[rep * 12 + k];
					}
				}
			}
			sycl::group_barrier(group);
		}
	}

	if (!shuffle && lane == 0) {
		best_score = best[rep];
		best_rot = rot[rep];
		for (int k = 0; k < 12; ++k) {
			reinterpret_cast<float *>(win_mat)[k] = win[rep * 12 + k];
			reinterpret_cast<float *>(last_mat)[k] = last[rep * 12 + k];
		}
	}

	if (!(lane == 0 && do_score)) {
		return;
	}

	/* Reference semantics: scoreSideChainNoClash() returns 1000.0 for an
	   out-of-box winner and leaves g/g2 untouched, but still records the
	   winning rotamer.  scoreSideChain() (proline) has no such guard. */
	const bool wrote_g = pro || (best_score <= static_cast<Real>(ACPP_OOB_SCORE_CAP));
	best[rep] = wrote_g ? best_score : static_cast<Real>(ACPP_OOB_RETURN_VAL);
	rot[rep] = best_rot;
	/* scoreSideChain() keeps the incoming SCRot when nothing beat 99999.0
	   and still writes g from that rotamer's row of the final frame. */
	const int wr = (best_rot >= 0) ? best_rot : (pro ? static_cast<int>(a.SCRot) : -1);
	gflag[rep] = (wrote_g && wr >= 0 && wr < nb_rot) ? 1 : 0;
	if (!gflag[rep]) {
		return;
	}

	const int rb = co + wr * nb_atoms;
	float tcw[3][3] = {{0.f}};
	for (int j = 0; j < 3 && j < nb_atoms; ++j) {
		if constexpr (!F32Mode) {
			const double cx = tbl->coords_f64[rb + j][0];
			const double cy = tbl->coords_f64[rb + j][1];
			const double cz = tbl->coords_f64[rb + j][2];
			tcw[j][0] = static_cast<float>(last_mat[0][0] * cx + last_mat[0][1] * cy
						     + last_mat[0][2] * cz + last_mat[0][3]);
			tcw[j][1] = static_cast<float>(last_mat[1][0] * cx + last_mat[1][1] * cy
						     + last_mat[1][2] * cz + last_mat[1][3]);
			tcw[j][2] = static_cast<float>(last_mat[2][0] * cx + last_mat[2][1] * cy
						     + last_mat[2][2] * cz + last_mat[2][3]);
		} else {
			const float cx = tbl->coords_f32[rb + j][0];
			const float cy = tbl->coords_f32[rb + j][1];
			const float cz = tbl->coords_f32[rb + j][2];
			tcw[j][0] = last_mat[0][0] * cx + last_mat[0][1] * cy + last_mat[0][2] * cz
				  + last_mat[0][3];
			tcw[j][1] = last_mat[1][0] * cx + last_mat[1][1] * cy + last_mat[1][2] * cz
				  + last_mat[1][3];
			tcw[j][2] = last_mat[2][0] * cx + last_mat[2][1] * cy + last_mat[2][2] * cz
				  + last_mat[2][3];
		}
	}

	bool has_g2 = false;
	switch (id) {
	case 'I':
		for (int d = 0; d < 3; ++d) {
			aux[ab + d]     = static_cast<Real>((tcw[0][d] + tcw[1][d]) / 2);
			aux[ab + 3 + d] = static_cast<Real>(tcw[2][d]);
		}
		has_g2 = true;
		break;
	case 'S':
	case 'P':
		for (int d = 0; d < 3; ++d) {
			aux[ab + d] = static_cast<Real>(tcw[0][d]);
		}
		break;
	case 'T':
	case 'V':
		for (int d = 0; d < 3; ++d) {
			aux[ab + d]     = static_cast<Real>(tcw[1][d]);
			aux[ab + 3 + d] = static_cast<Real>(tcw[0][d]);
		}
		has_g2 = true;
		break;
	default: {
		/* ADCP_SC_CENTER: heavy-atom centroid, winning perturbation frame. */
		Real cx = static_cast<Real>(0), cy = static_cast<Real>(0), cz = static_cast<Real>(0);
		for (int j = 0; j < nb_atoms; ++j) {
			if (tbl->atypes[ao + j] == 3) {
				continue;
			}
			if constexpr (!F32Mode) {
				const double px = tbl->coords_f64[rb + j][0];
				const double py = tbl->coords_f64[rb + j][1];
				const double pz = tbl->coords_f64[rb + j][2];
				cx += static_cast<double>(static_cast<float>(
					win_mat[0][0] * px + win_mat[0][1] * py
					+ win_mat[0][2] * pz + win_mat[0][3]));
				cy += static_cast<double>(static_cast<float>(
					win_mat[1][0] * px + win_mat[1][1] * py
					+ win_mat[1][2] * pz + win_mat[1][3]));
				cz += static_cast<double>(static_cast<float>(
					win_mat[2][0] * px + win_mat[2][1] * py
					+ win_mat[2][2] * pz + win_mat[2][3]));
			} else {
				const float px = tbl->coords_f32[rb + j][0];
				const float py = tbl->coords_f32[rb + j][1];
				const float pz = tbl->coords_f32[rb + j][2];
				cx += win_mat[0][0] * px + win_mat[0][1] * py
					  + win_mat[0][2] * pz + win_mat[0][3];
				cy += win_mat[1][0] * px + win_mat[1][1] * py
					  + win_mat[1][2] * pz + win_mat[1][3];
				cz += win_mat[2][0] * px + win_mat[2][1] * py
					  + win_mat[2][2] * pz + win_mat[2][3];
			}
		}
		const int nb_heavy = tbl->nbHeavy[lib];
		const Real nh = static_cast<Real>(nb_heavy);
		center[rep * 3 + 0] = nb_heavy > 0 ? cx / nh : static_cast<Real>(0);
		center[rep * 3 + 1] = nb_heavy > 0 ? cy / nh : static_cast<Real>(0);
		center[rep * 3 + 2] = nb_heavy > 0 ? cz / nh : static_cast<Real>(0);
		for (int d = 0; d < 3; ++d) {
			aux[ab + d] = static_cast<Real>(center[rep * 3 + d]);
		}
		break;
	}
	}
	(void)has_g2;
}

/* ------------------------------------------------------- team entry --- */

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg, bool BugCompatIndMoved = true, typename TaskT, typename ResT, typename Rng>
inline void ad_energy_noclash_team(const DeviceGridView<MapT> &grid,
				   const AcRotamerTable *tbl, const TaskT &task,
				   bool case_active, ResT &result, Rng rng,
				   sycl::nd_item<1> it, int rep, int lane, Real *coords,
				   Real *ef, Real *eb, int *indices, Real *aux, Real *scores,
				   int *ords, Real *best, int *rot, float *win, float *last,
				   Real *center, int *cursor, int *sm_fixed, int *sm_ind,
				   int *sm_len, Real *prev_h, Real *prev_cb, int *gflag)
{
	const auto sg = it.get_sub_group();
	const auto group = it.get_group();
	const bool shuffle = static_cast<int>(sg.get_local_range()[0]) >= kM2Lanes;

	const int naa = task.input.NAA;
	const int start = task.start;
	const int end = task.end;
	const int mend = (end - 1) % (naa - 1) + 1;
	const int nrand = (task.mod == 1) ? 3 : 1;
	const int ndir = (task.mod == 0) ? 1 : 2;
	const int direction = (task.mod == 0) ? task.direction : 1;
	const int ab = rep * 10;

	Real *coord_set = coords + rep * ACPP_MAX_CLASH_ATOMS * 3;
	Real *fwd = ef + rep * ACPP_MAX_NAA;
	Real *bwd = eb + rep * ACPP_MAX_NAA;

	if (lane == 0) {
		cursor[rep] = (task.mod == 0) ? 1 : 0;
		prev_h[rep] = static_cast<Real>(0);
		prev_cb[rep] = static_cast<Real>(0);
		if (case_active) {
			/* Opt 3: copy only the live 0..naa-1 atoms (the erg/sum tail of the
			   33-slot block is never read by mc_fold_winner or the verifiers). */
			result.state.NAA = naa;
			result.state.Nchains = task.input.Nchains;
			for (int k = 0; k < naa; ++k) result.state.aa[k] = task.input.aa[k];
			for (int k = 0; k < naa; ++k) {
				result.ade[k] = 0.0;
			}
			result.ext_sum = 0.0;
			result.selected_direction = 1;
			/* The reference seeds both directional arrays with 99999.0; the
			   unused direction (mod 0) keeps them, so the totE1 < totE2
			   choice must see the same sentinel, not uninitialized memory. */
			for (int k = 0; k <= end - start; ++k) {
				fwd[k] = static_cast<Real>(99999.0);
				bwd[k] = static_cast<Real>(99999.0);
			}

			/* Fixed atoms: every backbone, plus the side-chain atoms of every
			   residue outside the mobile window, in reference order. */
			int ind = 0;
			for (int i = 1; i < naa; ++i) {
				const auto &a = task.input.aa[i];
				const bool is_moved = BugCompatIndMoved
					? ((start >= end) ? !(i > mend && i < start) : (i >= start && i <= end))
					: ((start == end) ? (i == start)
					   : ((start > end) ? !(i > mend && i < start) : (i >= start && i <= end)));
				if (!is_moved) {
					if (a.id != 'G') {
						for (int d = 0; d < 3; ++d) {
							coord_set[3 * ind + d] = static_cast<Real>(a.cb[d]);
						}
						++ind;
					}
					if (a.etc & ACPP_G__) {
						for (int d = 0; d < 3; ++d) {
							coord_set[3 * ind + d] = static_cast<Real>(a.g[d]);
						}
						++ind;
					}
					if (a.etc & ACPP_G2_) {
						for (int d = 0; d < 3; ++d) {
							coord_set[3 * ind + d] = static_cast<Real>(a.g2[d]);
						}
						++ind;
					}
				}
				using CoordT = std::remove_reference_t<decltype(a.ca[0])>;
				const CoordT *bb[4] = {a.ca, a.c, a.n, a.o};
				for (int k = 0; k < 4; ++k) {
					for (int d = 0; d < 3; ++d) {
						coord_set[3 * ind + d] = static_cast<Real>(bb[k][d]);
					}
					++ind;
				}
			}
			sm_fixed[rep] = ind;
		} else {
			sm_fixed[rep] = 0;
		}
	}
	m2_barrier(shuffle, sg, group);

	const int steps = sm_len[0];

	/* Opt 2: one replica per work-group -> exactly ndir directions; otherwise
	   keep the uniform 2 so divergent replicas share an identical barrier count. */
	const int max_dir = (RepsPerWg == 1) ? ndir : 2;
	for (int m = 0; m < max_dir; ++m) {
		const bool dir_active = case_active && (m < ndir);
		if (lane == 0) {
			sm_ind[rep] = sm_fixed[rep];
		}
		m2_barrier(shuffle, sg, group);

		for (int step = 0; step < steps; ++step) {
			const int j = start + step;
			const bool residue_active = dir_active && (step <= end - start);
			const bool forward_pass = (task.mod >= 1 && m == 0) || (direction == 0);
			const int i = forward_pass ? j : end - j + start;
			/* Inactive backward steps push i <= 0, where (i - 1) % (naa - 1)
			   is negative in C++; clamp those lanes to residue 1. */
			const int ri = residue_active ? (i - 1) % (naa - 1) + 1 : 1;
			const auto &a = task.input.aa[ri];
			const bool is_pro = (a.id == 'P');
			const bool do_sc = residue_active && acpp_aa_id_to_lib(a.id) >= 0
				&& a.id != 'A' && a.id != 'G' && a.id != 'C';
			const int n_coords = sm_ind[rep];

			m2_score<MapT, Real, F32Mode, (RepsPerWg == 1)>(
				grid, tbl, a, is_pro ? 1 : nrand, do_sc, coord_set, n_coords,
				rng, it, rep, lane, indices, aux, scores, ords, best, rot,
				win, last, center, cursor, gflag);

			if (lane == 0 && residue_active) {
				Real qc = static_cast<Real>(.241);
				Real qca = static_cast<Real>(.186);
				Real qn = static_cast<Real>(-.346);
				Real qo = static_cast<Real>(-.271);
				Real qcb = static_cast<Real>(.050);
				Real qh = static_cast<Real>(.163);
				if (a.id == 'G') {
					qca = static_cast<Real>(.218);
				} else if (a.id == 'S') {
					qca = static_cast<Real>(.219);
					qcb = static_cast<Real>(.199);
				} else if (a.id == 'P') {
					qca = static_cast<Real>(.165);
					qcb = static_cast<Real>(.034);
					qn = static_cast<Real>(-.29);
				} else if (a.id == 'C') {
					qcb = static_cast<Real>(.120);
				} else if (a.id == 'T' || a.id == 'D' || a.id == 'N') {
					qcb = static_cast<Real>(.146);
				}
				if (a.num == 1) {
					qn = static_cast<Real>(-.06);
					qh = static_cast<Real>(.275);
					qc = static_cast<Real>(.21);
				}
				if (a.num == naa - 1) {
					qo = static_cast<Real>(-.65);
					qc = static_cast<Real>(.21);
				}

				/* The reference keeps exH/exCb in function scope: a proline
				   reuses the previous residue's exH and a glycine its exCb,
				   across the direction boundary too. */
				Real ex_h = prev_h[rep];
				Real ex_cb = prev_cb[rep];
				if (a.id != 'P') {
					ex_h = m2_grid(grid, static_cast<Real>(a.h[0]),
						       static_cast<Real>(a.h[1]),
						       static_cast<Real>(a.h[2]), 3, qh);
					prev_h[rep] = ex_h;
				}
				if (a.id != 'G') {
					ex_cb = m2_grid(grid, static_cast<Real>(a.cb[0]),
							static_cast<Real>(a.cb[1]),
							static_cast<Real>(a.cb[2]), 0, qcb);
					prev_cb[rep] = ex_cb;
				}
				const Real ex_c = m2_grid(grid, static_cast<Real>(a.c[0]),
							  static_cast<Real>(a.c[1]),
							  static_cast<Real>(a.c[2]), 0, qc);
				const Real ex_ca = m2_grid(grid, static_cast<Real>(a.ca[0]),
							   static_cast<Real>(a.ca[1]),
							   static_cast<Real>(a.ca[2]), 0, qca);
				const Real ex_n = m2_grid(grid, static_cast<Real>(a.n[0]),
							  static_cast<Real>(a.n[1]),
							  static_cast<Real>(a.n[2]), 1, qn);
				const Real ex_o = m2_grid(grid, static_cast<Real>(a.o[0]),
							  static_cast<Real>(a.o[1]),
							  static_cast<Real>(a.o[2]), 2, qo);

				Real erg = ex_c + ex_ca + ex_h + ex_n + ex_o + ex_cb;
				if (a.id == 'C') {
					erg += m2_grid(grid, static_cast<Real>(a.g[0]),
						       static_cast<Real>(a.g[1]),
						       static_cast<Real>(a.g[2]), 4,
						       static_cast<Real>(-.095));
				} else if (do_sc) {
					erg += best[rep];
				}
				erg /= static_cast<Real>(.59219);

				if (forward_pass) {
					fwd[i - start] = erg;
				} else {
					bwd[i - start] = erg;
				}
#ifdef M2_DEBUG
				result.ade[i] = static_cast<double>(cursor[rep]) + 1000.0 * static_cast<double>(rot[rep]);
#endif

				auto &dst = result.state.aa[ri];
				if (do_sc && rot[rep] >= 0) {
					dst.SCRot = rot[rep];
					if (gflag[rep]) {
						for (int d = 0; d < 3; ++d) {
							dst.g[d] = aux[ab + d];
						}
						if (a.id == 'I' || a.id == 'T' || a.id == 'V') {
							for (int d = 0; d < 3; ++d) {
								dst.g2[d] = aux[ab + 3 + d];
							}
						}
					}
				}

				int ind = sm_ind[rep];
				if (dst.id != 'G') {
					for (int d = 0; d < 3; ++d) {
						coord_set[3 * ind + d] = static_cast<Real>(dst.cb[d]);
					}
					++ind;
				}
				if (dst.etc & ACPP_G__) {
					for (int d = 0; d < 3; ++d) {
						coord_set[3 * ind + d] = static_cast<Real>(dst.g[d]);
					}
					++ind;
				}
				if (dst.etc & ACPP_G2_) {
					for (int d = 0; d < 3; ++d) {
						coord_set[3 * ind + d] = static_cast<Real>(dst.g2[d]);
					}
					++ind;
				}
				sm_ind[rep] = ind;
			}
			m2_barrier(shuffle, sg, group);
		}
	}

	if (lane == 0 && case_active) {
		Real te1 = static_cast<Real>(0), te2 = static_cast<Real>(0);
		for (int j = start; j <= end; ++j) {
			te1 += fwd[j - start];
			te2 += bwd[j - start];
		}
		const bool forward = (te1 < te2);
#ifndef M2_DEBUG
		for (int j = start; j <= end; ++j) {
			result.ade[j] = forward ? fwd[j - start] : bwd[j - start];
		}
#endif
		result.ext_sum = forward ? te1 : te2;
		result.selected_direction = forward ? 1 : 0;
	}
}

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg>
class ExternalEnergyKernel;

template <typename MapT, typename Real, bool F32Mode, int RepsPerWg = 1,
          typename TaskT = AcM2Case, typename ResT = AcM2Result>
sycl::event launch_external_energy_m2(sycl::queue &q, const DeviceGridView<MapT> &grid,
				      const AcRotamerTable *tbl, const TaskT *tasks,
				      ResT *results, int n)
{
	constexpr int wg = kM2Lanes * RepsPerWg;
	const int nw = (n + RepsPerWg - 1) / RepsPerWg;

	return q.submit([&](sycl::handler &h) {
		sycl::local_accessor<Real, 1> coords(
			sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS * 3), h);
		sycl::local_accessor<Real, 1> ef(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), h);
		sycl::local_accessor<Real, 1> eb(sycl::range<1>(RepsPerWg * ACPP_MAX_NAA), h);
		sycl::local_accessor<int, 1> indices(
			sycl::range<1>(RepsPerWg * 3 * ACPP_MAX_ROTAMERS), h);
		sycl::local_accessor<int, 1> ords(sycl::range<1>(wg), h);
		sycl::local_accessor<int, 1> rot(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> cursor(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> gflag(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> aux(sycl::range<1>(RepsPerWg * 10), h);
		sycl::local_accessor<Real, 1> scores(sycl::range<1>(wg), h);
		sycl::local_accessor<Real, 1> best(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> prev_h(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<Real, 1> prev_cb(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<float, 1> win(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<float, 1> last(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<Real, 1> center(sycl::range<1>(RepsPerWg * 3), h);
		sycl::local_accessor<int, 1> sm_fixed(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> sm_ind(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1> sm_len(sycl::range<1>(1), h);

		h.parallel_for<ExternalEnergyKernel<MapT, Real, F32Mode, RepsPerWg>>(
			sycl::nd_range<1>(sycl::range<1>(nw * wg), sycl::range<1>(wg)),
			[=](sycl::nd_item<1> it) {
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep = lid / kM2Lanes;
				const int lane = lid % kM2Lanes;
				const int idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep;
				const bool active = (idx < n);
				const TaskT &task = tasks[active ? idx : 0];
				AcTapeRng rng{task.draws, 0};

				if (lane == 0) {
					int ml = 0;
					for (int rr = 0; rr < RepsPerWg; ++rr) {
						const int ti = static_cast<int>(it.get_group(0))
						             * RepsPerWg + rr;
						if (ti < n) {
							const int len = tasks[ti].end - tasks[ti].start + 1;
							if (len > ml) {
								ml = len;
							}
						}
					}
					sm_len[0] = ml;
				}
				sycl::group_barrier(it.get_group());

				ad_energy_noclash_team<MapT, Real, F32Mode, RepsPerWg>(
					grid, tbl, task, active, results[active ? idx : 0], rng, it,
					rep, lane, &coords[0], &ef[0], &eb[0], &indices[0],
					&aux[0], &scores[0], &ords[0], &best[0], &rot[0],
					&win[0], &last[0], &center[0], &cursor[0], &sm_fixed[0],
					&sm_ind[0], &sm_len[0], &prev_h[0], &prev_cb[0],
					&gflag[0]);
			});
	});
}

} /* namespace adcp_acpp */

#endif /* ADCP_ACPP_ENERGY_EXTERNAL_HPP */
