#ifndef ADCP_ACPP_SCORE_KERNEL_HPP
#define ADCP_ACPP_SCORE_KERNEL_HPP

#include <sycl/sycl.hpp>
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "acpp_types.h"

namespace adcp_acpp {

static_assert(std::is_trivially_copyable_v<AcGridMeta>, "AcGridMeta must be POD");
static_assert(std::is_trivially_copyable_v<AcRotamerTable>, "AcRotamerTable must be POD");
static_assert(std::is_trivially_copyable_v<AcSideChainTask>, "AcSideChainTask must be POD");
static_assert(std::is_trivially_copyable_v<AcSideChainResult>, "AcSideChainResult must be POD");

constexpr int kLanesPerRep = 32;

/* Device view of receptor grid maps: 7 per-atom-type maps + interleaved {e, d} map. */
template <typename MapT>
struct DeviceGridView {
	using EdPair = sycl::vec<MapT, 2>;

	int32_t NX, NY, NZ;
	int32_t planeXY;
	int32_t gridTotal;
	double centerX, centerY, centerZ;
	double invSpacing;
	double gridHalfX, gridHalfY, gridHalfZ;
	double gridMaxX, gridMaxY, gridMaxZ;

	/* Float mirrors of the grid geometry, cast once at host upload so the
	   pure-FP32 grid lookup (m2_grid float overload) performs zero
	   cvt.rn.f32.f64 conversions.  Unused by the FP64 path. */
	float centerX_f, centerY_f, centerZ_f;
	float invSpacing_f;
	float gridHalfX_f, gridHalfY_f, gridHalfZ_f;
	float gridMaxX_f, gridMaxY_f, gridMaxZ_f;

	const MapT   *atom_maps[ACPP_NUM_ATOM_MAPS];
	const EdPair *ed_map;
};

/* Out-of-box quadratic penalty matching ADCP_FIX_OUTOFBOX. */
inline double gridenergy_outofbox(const double exactGridX,
                                  const double exactGridY,
                                  const double exactGridZ,
                                  const double gridMaxX,
                                  const double gridMaxY,
                                  const double gridMaxZ)
{
	double erg = 0.0;
	int outofBox = 0;
	if (exactGridX <= 0.0 || exactGridX >= gridMaxX) {
		double outD = (exactGridX <= 0.0) ? (-exactGridX) : (exactGridX - gridMaxX);
		double pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0) return erg + 10.0;
		erg += pen;
	}
	if (exactGridY <= 0.0 || exactGridY >= gridMaxY) {
		double outD = (exactGridY <= 0.0) ? (-exactGridY) : (exactGridY - gridMaxY);
		double pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0) return erg + 10.0;
		erg += pen;
	}
	if (exactGridZ <= 0.0 || exactGridZ >= gridMaxZ) {
		double outD = (exactGridZ <= 0.0) ? (-exactGridZ) : (exactGridZ - gridMaxZ);
		double pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0) return erg + 10.0;
		erg += pen;
	}
	if (outofBox) {
		return erg > 10000.0 ? 10000.0 : (erg / 100.0);
	}
	return erg;
}

/* Trilinear grid energy evaluation with interleaved {e, d} lookup. */
template <typename MapT, typename GeT>
inline double gridenergy_eval(const DeviceGridView<MapT> &g,
                              const double X, const double Y, const double Z,
                              const int atype, const double charge)
{
	const double exactGridX = (X - g.centerX) * g.invSpacing + g.gridHalfX;
	const double exactGridY = (Y - g.centerY) * g.invSpacing + g.gridHalfY;
	const double exactGridZ = (Z - g.centerZ) * g.invSpacing + g.gridHalfZ;

	if (exactGridX <= 0.0 || exactGridX >= g.gridMaxX ||
	    exactGridY <= 0.0 || exactGridY >= g.gridMaxY ||
	    exactGridZ <= 0.0 || exactGridZ >= g.gridMaxZ) {
		return gridenergy_outofbox(exactGridX, exactGridY, exactGridZ,
		                           g.gridMaxX, g.gridMaxY, g.gridMaxZ);
	}

	const int lowGridX = static_cast<int>(exactGridX);
	const int lowGridY = static_cast<int>(exactGridY);
	const int lowGridZ = static_cast<int>(exactGridZ);

	const GeT highFracX = static_cast<GeT>(exactGridX - lowGridX);
	const GeT highFracY = static_cast<GeT>(exactGridY - lowGridY);
	const GeT highFracZ = static_cast<GeT>(exactGridZ - lowGridZ);
	const GeT lowFracX  = static_cast<GeT>(1.0) - highFracX;
	const GeT lowFracY  = static_cast<GeT>(1.0) - highFracY;
	const GeT lowFracZ  = static_cast<GeT>(1.0) - highFracZ;

	const GeT w000 = lowFracX  * lowFracY  * lowFracZ;
	const GeT w001 = lowFracX  * lowFracY  * highFracZ;
	const GeT w010 = lowFracX  * highFracY * lowFracZ;
	const GeT w011 = lowFracX  * highFracY * highFracZ;
	const GeT w100 = highFracX * lowFracY  * lowFracZ;
	const GeT w101 = highFracX * lowFracY  * highFracZ;
	const GeT w110 = highFracX * highFracY * lowFracZ;
	const GeT w111 = highFracX * highFracY * highFracZ;

	const int c000 = lowGridZ * g.planeXY + lowGridY * g.NX + lowGridX;
	const int c001 = c000 + g.planeXY;
	const int c010 = c000 + g.NX;
	const int c011 = c001 + g.NX;
	const int c100 = c000 + 1;
	const int c101 = c001 + 1;
	const int c110 = c010 + 1;
	const int c111 = c011 + 1;

	const MapT *mv = g.atom_maps[atype];
	const auto *ed = g.ed_map;

	const GeT s_pt =
		w000 * static_cast<GeT>(mv[c000]) + w001 * static_cast<GeT>(mv[c001]) +
		w010 * static_cast<GeT>(mv[c010]) + w011 * static_cast<GeT>(mv[c011]) +
		w100 * static_cast<GeT>(mv[c100]) + w101 * static_cast<GeT>(mv[c101]) +
		w110 * static_cast<GeT>(mv[c110]) + w111 * static_cast<GeT>(mv[c111]);

	const auto e000 = ed[c000]; const auto e001 = ed[c001];
	const auto e010 = ed[c010]; const auto e011 = ed[c011];
	const auto e100 = ed[c100]; const auto e101 = ed[c101];
	const auto e110 = ed[c110]; const auto e111 = ed[c111];

	const GeT s_es =
		w000 * static_cast<GeT>(e000.x()) + w001 * static_cast<GeT>(e001.x()) +
		w010 * static_cast<GeT>(e010.x()) + w011 * static_cast<GeT>(e011.x()) +
		w100 * static_cast<GeT>(e100.x()) + w101 * static_cast<GeT>(e101.x()) +
		w110 * static_cast<GeT>(e110.x()) + w111 * static_cast<GeT>(e111.x());

	const GeT s_ds =
		w000 * static_cast<GeT>(e000.y()) + w001 * static_cast<GeT>(e001.y()) +
		w010 * static_cast<GeT>(e010.y()) + w011 * static_cast<GeT>(e011.y()) +
		w100 * static_cast<GeT>(e100.y()) + w101 * static_cast<GeT>(e101.y()) +
		w110 * static_cast<GeT>(e110.y()) + w111 * static_cast<GeT>(e111.y());

	const double abscharge = (charge >= 0.0) ? charge : -charge;
	const double perAtomtype = static_cast<double>(s_pt);
	const double eStatic = static_cast<double>(static_cast<GeT>(charge) * s_es);
	const double deSolv  = static_cast<double>(static_cast<GeT>(abscharge) * s_ds);
	return perAtomtype + deSolv + eStatic;
}

/* Clash scan against shared-memory cached coordinates.
   When ClashF32Guarded == true, runs in fp32 with a rigorous fp64 fallback band
   near CLASH_R2 = 4.84 (matching energy_device.h clash_scan_f32). */
template <bool ClashF32Guarded>
inline int check_clash_local(const double x, const double y, const double z,
                             const double *s_cx, const double *s_cy, const double *s_cz,
                             const float *s_fx, const float *s_fy, const float *s_fz,
                             const int n_clash)
{
	int hit = 0;
	if constexpr (!ClashF32Guarded) {
		for (int k = 0; k < n_clash; ++k) {
			const double dx = x - s_cx[k];
			const double dy = y - s_cy[k];
			const double dz = z - s_cz[k];
			hit |= ((dx * dx + dy * dy + dz * dz) < ACPP_CLASH_R2);
		}
	} else {
		const float fx = static_cast<float>(x);
		const float fy = static_cast<float>(y);
		const float fz = static_cast<float>(z);
		constexpr float kCutoffF = static_cast<float>(ACPP_CLASH_R2);
		constexpr float kBand    = 0.015f; /* conservative band around 4.84 */
		constexpr float kLo      = kCutoffF - kBand;
		constexpr float kHi      = kCutoffF + kBand;
		for (int k = 0; k < n_clash; ++k) {
			const float dx = fx - s_fx[k];
			const float dy = fy - s_fy[k];
			const float dz = fz - s_fz[k];
			const float d2 = dx * dx + dy * dy + dz * dz;
			if (d2 < kLo) {
				hit = 1;
			} else if (d2 <= kHi) {
				const double ddx = x - s_cx[k];
				const double ddy = y - s_cy[k];
				const double ddz = z - s_cz[k];
				hit |= ((ddx * ddx + ddy * ddy + ddz * ddz) < ACPP_CLASH_R2);
			}
		}
	}
	return hit;
}

inline void build_align_matrix(const float N[3], const float CA[3], const float CB[3],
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

	/* v2 = v3 x v1 */
	v2[0] = v3[1] * v1[2] - v3[2] * v1[1];
	v2[1] = v3[2] * v1[0] - v3[0] * v1[2];
	v2[2] = v3[0] * v1[1] - v3[1] * v1[0];
	double inv_v2 = 1.0 / sycl::sqrt(static_cast<double>(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]));
	for (int i = 0; i < 3; ++i) v2[i] = static_cast<float>(v2[i] * inv_v2);

	/* v3 = v1 x v2 */
	v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
	v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
	v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
	double inv_v3 = 1.0 / sycl::sqrt(static_cast<double>(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]));
	for (int i = 0; i < 3; ++i) v3[i] = static_cast<float>(v3[i] * inv_v3);

	for (int i = 0; i < 3; ++i) {
		mat[i][0] = v1[i];
		mat[i][1] = v2[i];
		mat[i][2] = v3[i];
		mat[i][3] = CA[i];
	}
}

inline bool is_better_rot(const double s_a, const int ord_a,
                          const double s_b, const int ord_b)
{
	return (s_a < s_b) || (s_a == s_b && ord_a < ord_b);
}

/* Cooperative 32-lane team kernel for scoreSideChainNoClash.
   - Maps 1 replica/task to 32 lanes (1 NV warp / 1 AMD RDNA wavefront / half CDNA wavefront).
   - Uses sub-group register shuffles when hardware sub_group >= 32 (NVIDIA/AMD GPUs),
     and transparently falls back to shared-memory tree reduction on CPU OpenMP (sg_size == 1). */
template <typename MapT, typename GeT, bool UseF32Lib, bool ClashF32Guarded, int RepsPerWg>
class ScoreSideChainKernel;

template <typename MapT, typename GeT, bool UseF32Lib, bool ClashF32Guarded, int RepsPerWg = 1>
sycl::event launch_score_sidechain_phase0(sycl::queue &q,
                                          const DeviceGridView<MapT> &grid,
                                          const AcRotamerTable *d_rot_tbl,
                                          const AcSideChainTask *d_tasks,
                                          AcSideChainResult *d_results,
                                          const int num_tasks)
{
	constexpr int kWgSize = RepsPerWg * kLanesPerRep;
	const int num_wgs = (num_tasks + RepsPerWg - 1) / RepsPerWg;
	const size_t global_size = static_cast<size_t>(num_wgs) * static_cast<size_t>(kWgSize);

	return q.submit([&](sycl::handler &h) {
		/* Per-replica clash coordinates + reduction scratch in fast local memory (LDS / Shared Memory). */
		sycl::local_accessor<double, 1> sm_cx(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<double, 1> sm_cy(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<double, 1> sm_cz(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1>  sm_fx(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1>  sm_fy(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1>  sm_fz(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<double, 1> sm_score(sycl::range<1>(kWgSize), h);
		sycl::local_accessor<int, 1>    sm_ord(sycl::range<1>(kWgSize), h);
		/* Fallback-path running winner, owned by lane 0 of each replica and kept in
		   local memory so no loop-carried private scalar crosses the perturbation
		   loop (see the SSCP CBS note at the reduction below). */
		sycl::local_accessor<double, 1> sm_best_score(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1>    sm_best_rot(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<float, 1>  sm_win_mat(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<float, 1>  sm_last_mat(sycl::range<1>(RepsPerWg * 12), h);

		h.parallel_for<ScoreSideChainKernel<MapT, GeT, UseF32Lib, ClashF32Guarded, RepsPerWg>>(
			sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kWgSize)),
			[=](sycl::nd_item<1> it) {
				const auto g = it.get_group();
				const auto sg = it.get_sub_group();
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep_in_wg = lid / kLanesPerRep;
				const int lane = lid % kLanesPerRep;
				const int task_idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep_in_wg;
				const bool active = (task_idx < num_tasks);
				const int sg_size = static_cast<int>(sg.get_local_range()[0]);
				const bool use_sg_shuffle = (sg_size >= kLanesPerRep);

				const int sm_base = rep_in_wg * ACPP_MAX_CLASH_ATOMS;
				double *l_cx = &sm_cx[sm_base];
				double *l_cy = &sm_cy[sm_base];
				double *l_cz = &sm_cz[sm_base];
				float  *l_fx = &sm_fx[sm_base];
				float  *l_fy = &sm_fy[sm_base];
				float  *l_fz = &sm_fz[sm_base];

				int n_clash = 0;
				int lib = 0;
				int nbAtoms = 0;
				int nbHeavy = 0;
				int aoff = 0;
				int coff = 0;
				int num_rand = 0;
				char aa_id = '?';
				float N_base[3] = {0.f, 0.f, 0.f};
				float CA[3] = {0.f, 0.f, 0.f};
				float CB[3] = {0.f, 0.f, 0.f};

				if (active) {
					const AcSideChainTask &tk = d_tasks[task_idx];
					n_clash = tk.n_clash_atoms;
					lib = tk.aa_lib;
					aa_id = tk.aa_id;
					num_rand = tk.num_rand;
					nbAtoms = d_rot_tbl->nbAtoms[lib];
					nbHeavy = d_rot_tbl->nbHeavy[lib];
					aoff = d_rot_tbl->atomOffset[lib];
					coff = d_rot_tbl->coordOffset[lib];

					for (int d = 0; d < 3; ++d) {
						N_base[d] = static_cast<float>(tk.n[d]);
						CA[d] = static_cast<float>(tk.ca[d]);
						CB[d] = static_cast<float>(tk.cb[d]);
					}
					/* Cooperative load of clash atoms into local memory (32 lanes in parallel). */
					for (int k = lane; k < n_clash; k += kLanesPerRep) {
						const double cx = tk.clash_coords[k][0];
						const double cy = tk.clash_coords[k][1];
						const double cz = tk.clash_coords[k][2];
						l_cx[k] = cx;
						l_cy[k] = cy;
						l_cz[k] = cz;
						if constexpr (ClashF32Guarded) {
							l_fx[k] = static_cast<float>(cx);
							l_fy[k] = static_cast<float>(cy);
							l_fz[k] = static_cast<float>(cz);
						}
					}
				}

				if (!use_sg_shuffle && lane == 0) {
					sm_best_score[rep_in_wg] = ACPP_BEST_SCORE_INIT;
					sm_best_rot[rep_in_wg] = -1;
					for (int k = 0; k < 12; ++k) {
						sm_win_mat[rep_in_wg * 12 + k] = 0.f;
						sm_last_mat[rep_in_wg * 12 + k] = 0.f;
					}
				}

				if (!use_sg_shuffle) {
					sycl::group_barrier(g);
				} else {
					sycl::group_barrier(sg);
				}

				double best_score = ACPP_BEST_SCORE_INIT;
				int best_rot = -1;
				float win_mat[3][4] = {{0.f}};
				float last_mat[3][4] = {{0.f}};

				/* Uniform perturbation count ensures deadlock-free group barriers across RepsPerWg > 1. */
				const int max_pert = use_sg_shuffle ? num_rand : ACPP_MAX_NUM_RAND;
				for (int pert = 0; pert < max_pert; ++pert) {
					const bool do_pert = active && (pert < num_rand);
					float mat[3][4] = {{0.f}};
					double lane_best_score = ACPP_BEST_SCORE_INIT;
					int lane_best_ord = 1000000;

					if (do_pert) {
						const AcSideChainTask &tk = d_tasks[task_idx];
						float N[3] = {N_base[0], N_base[1], N_base[2]};
						if (pert != 0) {
							N[0] = static_cast<float>(tk.n[0] + tk.pert_rand[(pert - 1) * 3 + 0] - 0.25);
							N[1] = static_cast<float>(tk.n[1] + tk.pert_rand[(pert - 1) * 3 + 1] - 0.25);
							N[2] = static_cast<float>(tk.n[2] + tk.pert_rand[(pert - 1) * 3 + 2] - 0.25);
						}
						build_align_matrix(N, CA, CB, mat);
						if (use_sg_shuffle) {
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									last_mat[r][c] = mat[r][c];
						}

						const double m00 = mat[0][0], m01 = mat[0][1], m02 = mat[0][2], m03 = mat[0][3];
						const double m10 = mat[1][0], m11 = mat[1][1], m12 = mat[1][2], m13 = mat[1][3];
						const double m20 = mat[2][0], m21 = mat[2][1], m22 = mat[2][2], m23 = mat[2][3];

						const int n_eval = tk.n_eval_rots[pert];
						/* 32-lane rotamer wave: 1 wave for ROTAMER_CAP<=20, up to 3 waves for 81 rotamers. */
						for (int ord = lane; ord < n_eval; ord += kLanesPerRep) {
							const int rot = tk.rot_indices[pert][ord];
							double score = 0.0;
							const int rot_base = coff + rot * nbAtoms;
							for (int j = 0; j < nbAtoms; ++j) {
								const int atype = d_rot_tbl->atypes[aoff + j];
								float tx, ty, tz;
								if constexpr (!UseF32Lib) {
									const double cx = d_rot_tbl->coords_f64[rot_base + j][0];
									const double cy = d_rot_tbl->coords_f64[rot_base + j][1];
									const double cz = d_rot_tbl->coords_f64[rot_base + j][2];
									tx = static_cast<float>(m00 * cx + m01 * cy + m02 * cz + m03);
									ty = static_cast<float>(m10 * cx + m11 * cy + m12 * cz + m13);
									tz = static_cast<float>(m20 * cx + m21 * cy + m22 * cz + m23);
								} else {
									const float cx = d_rot_tbl->coords_f32[rot_base + j][0];
									const float cy = d_rot_tbl->coords_f32[rot_base + j][1];
									const float cz = d_rot_tbl->coords_f32[rot_base + j][2];
									tx = mat[0][0] * cx + mat[0][1] * cy + mat[0][2] * cz + mat[0][3];
									ty = mat[1][0] * cx + mat[1][1] * cy + mat[1][2] * cz + mat[1][3];
									tz = mat[2][0] * cx + mat[2][1] * cy + mat[2][2] * cz + mat[2][3];
								}
								if (atype != 3 && n_clash > 0) {
									if (check_clash_local<ClashF32Guarded>(
									        tx, ty, tz, l_cx, l_cy, l_cz, l_fx, l_fy, l_fz, n_clash)) {
										score += ACPP_CLASH_PENALTY;
									}
								}
								const double q_atom = UseF32Lib
									? static_cast<double>(d_rot_tbl->charges_f32[aoff + j])
									: d_rot_tbl->charges_f64[aoff + j];
								score += gridenergy_eval<MapT, GeT>(grid, tx, ty, tz, atype, q_atom);
							}
							if (is_better_rot(score, ord, lane_best_score, lane_best_ord)) {
								lane_best_score = score;
								lane_best_ord = ord;
							}
						}
					}

					/* Deterministic 32-lane argmin reduction. */
					if (use_sg_shuffle) {
						/* GPU fast path: 5-step XOR butterfly in sub-group registers.
						   No work-group barrier inside the perturbation loop; the XOR
						   masks 16,8,4,2,1 never cross bit 5, so this is safe for both
						   Wave32 and Wave64 sub-groups. */
						double red_score = lane_best_score;
						int red_ord = lane_best_ord;
						for (int mask = kLanesPerRep / 2; mask > 0; mask >>= 1) {
							const double o_score = sycl::permute_group_by_xor(sg, red_score, mask);
							const int o_ord = sycl::permute_group_by_xor(sg, red_ord, mask);
							if (is_better_rot(o_score, o_ord, red_score, red_ord)) {
								red_score = o_score;
								red_ord = o_ord;
							}
						}
						if (do_pert && red_score < best_score) {
							best_score = red_score;
							best_rot = d_tasks[task_idx].rot_indices[pert][red_ord];
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									win_mat[r][c] = mat[r][c];
						}
					} else {
						/* SSCP-safe fallback (CPU OpenMP / SSCP / Xe, sg_size < 32).
						   AdaptiveCpp 25.10's SSCP CBS loop-splitter miscompiles loop-carried
						   private scalars (best_score) across a perturbation loop that contains
						   a *nested* barrier loop (the old stride-halving tree reduction), which
						   broke RepsPerWg=1 / WG=32. We instead use a flat two-barrier protocol
						   and keep the running winner in lane-0-owned local memory, so no private
						   scalar is carried across the perturbation loop on this path:
						     1. every lane publishes its (score, ord) to sm_score / sm_ord;
						     2. barrier #1 makes all 32 entries of each replica visible;
						     3. lane 0 scans its replica's 32 entries serially under the same
						        total order (score, ord) as the tree, so the winner is identical;
						     4. barrier #2 ensures lane 0 finishes reading before the next
						        perturbation overwrites sm_score / sm_ord.
						   Both barriers sit at group-uniform control flow (the else arm of a
						   work-group-uniform condition), never inside a divergent branch. */
						sm_score[lid] = lane_best_score;
						sm_ord[lid] = lane_best_ord;
						if (do_pert && lane == 0) {
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									sm_last_mat[rep_in_wg * 12 + r * 4 + c] = mat[r][c];
						}
						sycl::group_barrier(g);
						if (active && lane == 0) {
							const int base_l = rep_in_wg * kLanesPerRep;
							double red_score = sm_score[base_l];
							int red_ord = sm_ord[base_l];
							for (int k = 1; k < kLanesPerRep; ++k) {
								if (is_better_rot(sm_score[base_l + k], sm_ord[base_l + k],
								                  red_score, red_ord)) {
									red_score = sm_score[base_l + k];
									red_ord = sm_ord[base_l + k];
								}
							}
							const AcSideChainTask &tk = d_tasks[task_idx];
							if (pert < tk.num_rand && red_score < sm_best_score[rep_in_wg]) {
								sm_best_score[rep_in_wg] = red_score;
								sm_best_rot[rep_in_wg] = tk.rot_indices[pert][red_ord];
								for (int k = 0; k < 12; ++k)
									sm_win_mat[rep_in_wg * 12 + k] = sm_last_mat[rep_in_wg * 12 + k];
							}
						}
						sycl::group_barrier(g);
					}
				}

				/* On the fallback path the running winner lives in local memory; lane 0
				   loads it back into the private finalize state. No barrier follows, so
				   these private values never cross a barrier region. */
				if (!use_sg_shuffle && active && lane == 0) {
					best_score = sm_best_score[rep_in_wg];
					best_rot = sm_best_rot[rep_in_wg];
					for (int r = 0; r < 3; ++r)
						for (int c = 0; c < 4; ++c) {
							win_mat[r][c] = sm_win_mat[rep_in_wg * 12 + r * 4 + c];
							last_mat[r][c] = sm_last_mat[rep_in_wg * 12 + r * 4 + c];
						}
				}

				/* Lane 0 finalizes g / g2 / best_score and writes flat POD result. */
				if (active && lane == 0) {
					AcSideChainResult out;
					out.g[0] = -12345.0; out.g[1] = -12345.0; out.g[2] = -12345.0;
					out.g2[0] = -12345.0; out.g2[1] = -12345.0; out.g2[2] = -12345.0;
					out.has_g2 = (aa_id == 'I' || aa_id == 'T' || aa_id == 'V') ? 1 : 0;

					if (best_score > ACPP_OOB_SCORE_CAP) {
						out.best_score = ACPP_OOB_RETURN_VAL;
						out.best_rot = -1;
					} else {
						out.best_score = best_score;
						out.best_rot = best_rot;
						const int rot_base = coff + best_rot * nbAtoms;

						float tcw[3][3] = {{0.f}};
						const double lm00 = last_mat[0][0], lm01 = last_mat[0][1], lm02 = last_mat[0][2], lm03 = last_mat[0][3];
						const double lm10 = last_mat[1][0], lm11 = last_mat[1][1], lm12 = last_mat[1][2], lm13 = last_mat[1][3];
						const double lm20 = last_mat[2][0], lm21 = last_mat[2][1], lm22 = last_mat[2][2], lm23 = last_mat[2][3];
						for (int jj = 0; jj < 3 && jj < nbAtoms; ++jj) {
							if constexpr (!UseF32Lib) {
								const double cx = d_rot_tbl->coords_f64[rot_base + jj][0];
								const double cy = d_rot_tbl->coords_f64[rot_base + jj][1];
								const double cz = d_rot_tbl->coords_f64[rot_base + jj][2];
								tcw[jj][0] = static_cast<float>(lm00 * cx + lm01 * cy + lm02 * cz + lm03);
								tcw[jj][1] = static_cast<float>(lm10 * cx + lm11 * cy + lm12 * cz + lm13);
								tcw[jj][2] = static_cast<float>(lm20 * cx + lm21 * cy + lm22 * cz + lm23);
							} else {
								const float cx = d_rot_tbl->coords_f32[rot_base + jj][0];
								const float cy = d_rot_tbl->coords_f32[rot_base + jj][1];
								const float cz = d_rot_tbl->coords_f32[rot_base + jj][2];
								tcw[jj][0] = last_mat[0][0] * cx + last_mat[0][1] * cy + last_mat[0][2] * cz + last_mat[0][3];
								tcw[jj][1] = last_mat[1][0] * cx + last_mat[1][1] * cy + last_mat[1][2] * cz + last_mat[1][3];
								tcw[jj][2] = last_mat[2][0] * cx + last_mat[2][1] * cy + last_mat[2][2] * cz + last_mat[2][3];
							}
						}

						switch (aa_id) {
						case 'I':
							out.g[0]  = (tcw[0][0] + tcw[1][0]) / 2;
							out.g[1]  = (tcw[0][1] + tcw[1][1]) / 2;
							out.g[2]  = (tcw[0][2] + tcw[1][2]) / 2;
							out.g2[0] = tcw[2][0];
							out.g2[1] = tcw[2][1];
							out.g2[2] = tcw[2][2];
							break;
						case 'S':
						case 'P':
							out.g[0] = tcw[0][0];
							out.g[1] = tcw[0][1];
							out.g[2] = tcw[0][2];
							break;
						case 'T':
						case 'V':
							out.g[0]  = tcw[1][0];
							out.g[1]  = tcw[1][1];
							out.g[2]  = tcw[1][2];
							out.g2[0] = tcw[0][0];
							out.g2[1] = tcw[0][1];
							out.g2[2] = tcw[0][2];
							break;
						default: {
							/* ADCP_SC_CENTER: heavy-atom centroid using winning perturbation matrix. */
							double scx = 0.0, scy = 0.0, scz = 0.0;
							const double wm00 = win_mat[0][0], wm01 = win_mat[0][1], wm02 = win_mat[0][2], wm03 = win_mat[0][3];
							const double wm10 = win_mat[1][0], wm11 = win_mat[1][1], wm12 = win_mat[1][2], wm13 = win_mat[1][3];
							const double wm20 = win_mat[2][0], wm21 = win_mat[2][1], wm22 = win_mat[2][2], wm23 = win_mat[2][3];
							for (int jj = 0; jj < nbAtoms; ++jj) {
								if (d_rot_tbl->atypes[aoff + jj] != 3) {
									float hx, hy, hz;
									if constexpr (!UseF32Lib) {
										const double cx = d_rot_tbl->coords_f64[rot_base + jj][0];
										const double cy = d_rot_tbl->coords_f64[rot_base + jj][1];
										const double cz = d_rot_tbl->coords_f64[rot_base + jj][2];
										hx = static_cast<float>(wm00 * cx + wm01 * cy + wm02 * cz + wm03);
										hy = static_cast<float>(wm10 * cx + wm11 * cy + wm12 * cz + wm13);
										hz = static_cast<float>(wm20 * cx + wm21 * cy + wm22 * cz + wm23);
									} else {
										const float cx = d_rot_tbl->coords_f32[rot_base + jj][0];
										const float cy = d_rot_tbl->coords_f32[rot_base + jj][1];
										const float cz = d_rot_tbl->coords_f32[rot_base + jj][2];
										hx = win_mat[0][0] * cx + win_mat[0][1] * cy + win_mat[0][2] * cz + win_mat[0][3];
										hy = win_mat[1][0] * cx + win_mat[1][1] * cy + win_mat[1][2] * cz + win_mat[1][3];
										hz = win_mat[2][0] * cx + win_mat[2][1] * cy + win_mat[2][2] * cz + win_mat[2][3];
									}
									scx += static_cast<double>(hx);
									scy += static_cast<double>(hy);
									scz += static_cast<double>(hz);
								}
							}
							if (nbHeavy > 0) {
								out.g[0] = scx / nbHeavy;
								out.g[1] = scy / nbHeavy;
								out.g[2] = scz / nbHeavy;
							}
							break;
						}
						}
					}
					d_results[task_idx] = out;
				}
			});
	});
}

/* =====================================================================
   Mode 3: Pure-FP32 scoreSideChainNoClash (WG = RepsPerWg * 32).

   Zero double arithmetic inside the inner rotamer loop: float grid
   coordinates, float trilinear interpolation, float clash (< 4.84f),
   float score accumulation, and float sub-group reductions.  Modes 1a,
   1b, and 2 above are untouched and remain bit-exact.
   ===================================================================== */

/* All-float device view of the receptor grids (geometry cast once at upload). */
struct DeviceGridViewF32 {
	using EdPair = sycl::vec<float, 2>;

	int32_t NX, NY, NZ;
	int32_t planeXY;
	int32_t gridTotal;
	float centerX, centerY, centerZ;
	float invSpacing;
	float gridHalfX, gridHalfY, gridHalfZ;
	float gridMaxX, gridMaxY, gridMaxZ;

	const float  *atom_maps[ACPP_NUM_ATOM_MAPS];
	const EdPair *ed_map;
};

/* Out-of-box quadratic penalty, pure float (ADCP_FIX_OUTOFBOX form). */
inline float gridenergy_outofbox_f32(const float exactGridX,
                                     const float exactGridY,
                                     const float exactGridZ,
                                     const float gridMaxX,
                                     const float gridMaxY,
                                     const float gridMaxZ)
{
	float erg = 0.0f;
	int outofBox = 0;
	if (exactGridX <= 0.0f || exactGridX >= gridMaxX) {
		const float outD = (exactGridX <= 0.0f) ? (-exactGridX) : (exactGridX - gridMaxX);
		const float pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0f) return erg + 10.0f;
		erg += pen;
	}
	if (exactGridY <= 0.0f || exactGridY >= gridMaxY) {
		const float outD = (exactGridY <= 0.0f) ? (-exactGridY) : (exactGridY - gridMaxY);
		const float pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0f) return erg + 10.0f;
		erg += pen;
	}
	if (exactGridZ <= 0.0f || exactGridZ >= gridMaxZ) {
		const float outD = (exactGridZ <= 0.0f) ? (-exactGridZ) : (exactGridZ - gridMaxZ);
		const float pen = outD * outD;
		outofBox = 1;
		if (pen > 1000000000.0f) return erg + 10.0f;
		erg += pen;
	}
	if (outofBox) {
		return erg > 10000.0f ? 10000.0f : (erg / 100.0f);
	}
	return erg;
}

/* Trilinear grid energy, pure float, exact corner order 000..111 and
   addition order perAtomtype + deSolv + eStatic. */
inline float gridenergy_eval_f32(const DeviceGridViewF32 &g,
                                 const float X, const float Y, const float Z,
                                 const int atype, const float charge)
{
	const float exactGridX = (X - g.centerX) * g.invSpacing + g.gridHalfX;
	const float exactGridY = (Y - g.centerY) * g.invSpacing + g.gridHalfY;
	const float exactGridZ = (Z - g.centerZ) * g.invSpacing + g.gridHalfZ;

	if (exactGridX <= 0.0f || exactGridX >= g.gridMaxX ||
	    exactGridY <= 0.0f || exactGridY >= g.gridMaxY ||
	    exactGridZ <= 0.0f || exactGridZ >= g.gridMaxZ) {
		return gridenergy_outofbox_f32(exactGridX, exactGridY, exactGridZ,
		                               g.gridMaxX, g.gridMaxY, g.gridMaxZ);
	}

	const int lowGridX = static_cast<int>(exactGridX);
	const int lowGridY = static_cast<int>(exactGridY);
	const int lowGridZ = static_cast<int>(exactGridZ);

	const float highFracX = exactGridX - static_cast<float>(lowGridX);
	const float highFracY = exactGridY - static_cast<float>(lowGridY);
	const float highFracZ = exactGridZ - static_cast<float>(lowGridZ);
	const float lowFracX  = 1.0f - highFracX;
	const float lowFracY  = 1.0f - highFracY;
	const float lowFracZ  = 1.0f - highFracZ;

	const float w000 = lowFracX  * lowFracY  * lowFracZ;
	const float w001 = lowFracX  * lowFracY  * highFracZ;
	const float w010 = lowFracX  * highFracY * lowFracZ;
	const float w011 = lowFracX  * highFracY * highFracZ;
	const float w100 = highFracX * lowFracY  * lowFracZ;
	const float w101 = highFracX * lowFracY  * highFracZ;
	const float w110 = highFracX * highFracY * lowFracZ;
	const float w111 = highFracX * highFracY * highFracZ;

	const int c000 = lowGridZ * g.planeXY + lowGridY * g.NX + lowGridX;
	const int c001 = c000 + g.planeXY;
	const int c010 = c000 + g.NX;
	const int c011 = c001 + g.NX;
	const int c100 = c000 + 1;
	const int c101 = c001 + 1;
	const int c110 = c010 + 1;
	const int c111 = c011 + 1;

	const float *mv = g.atom_maps[atype];
	const auto *ed = g.ed_map;

	const float s_pt =
		w000 * mv[c000] + w001 * mv[c001] +
		w010 * mv[c010] + w011 * mv[c011] +
		w100 * mv[c100] + w101 * mv[c101] +
		w110 * mv[c110] + w111 * mv[c111];

	const auto e000 = ed[c000]; const auto e001 = ed[c001];
	const auto e010 = ed[c010]; const auto e011 = ed[c011];
	const auto e100 = ed[c100]; const auto e101 = ed[c101];
	const auto e110 = ed[c110]; const auto e111 = ed[c111];

	const float s_es =
		w000 * e000.x() + w001 * e001.x() +
		w010 * e010.x() + w011 * e011.x() +
		w100 * e100.x() + w101 * e101.x() +
		w110 * e110.x() + w111 * e111.x();

	const float s_ds =
		w000 * e000.y() + w001 * e001.y() +
		w010 * e010.y() + w011 * e011.y() +
		w100 * e100.y() + w101 * e101.y() +
		w110 * e110.y() + w111 * e111.y();

	const float abscharge = (charge >= 0.0f) ? charge : -charge;
	const float perAtomtype = s_pt;
	const float eStatic = charge * s_es;
	const float deSolv  = abscharge * s_ds;
	return perAtomtype + deSolv + eStatic;
}

/* Pure-float clash scan against local-memory coordinates (strict < 4.84f). */
inline int check_clash_local_f32(const float x, const float y, const float z,
                                 const float *s_fx, const float *s_fy, const float *s_fz,
                                 const int n_clash)
{
	int hit = 0;
	constexpr float kCutoffF = static_cast<float>(ACPP_CLASH_R2);
	for (int k = 0; k < n_clash; ++k) {
		const float dx = x - s_fx[k];
		const float dy = y - s_fy[k];
		const float dz = z - s_fz[k];
		hit |= ((dx * dx + dy * dy + dz * dz) < kCutoffF);
	}
	return hit;
}

/* Pure-float N/CA/CB alignment frame (same column layout as build_align_matrix). */
inline void build_align_matrix_f32(const float N[3], const float CA[3], const float CB[3],
                                   float mat[3][4])
{
	float v1[3], v2[3], v3[3];
	for (int i = 0; i < 3; ++i) v1[i] = CA[i] - N[i];
	const float inv_n1 = 1.0f / sycl::sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
	for (int i = 0; i < 3; ++i) v1[i] *= inv_n1;

	for (int i = 0; i < 3; ++i) v3[i] = CB[i] - CA[i];
	const float inv_n3 = 1.0f / sycl::sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
	for (int i = 0; i < 3; ++i) v3[i] *= inv_n3;

	/* v2 = v3 x v1 */
	v2[0] = v3[1] * v1[2] - v3[2] * v1[1];
	v2[1] = v3[2] * v1[0] - v3[0] * v1[2];
	v2[2] = v3[0] * v1[1] - v3[1] * v1[0];
	const float inv_v2 = 1.0f / sycl::sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
	for (int i = 0; i < 3; ++i) v2[i] *= inv_v2;

	/* v3 = v1 x v2 */
	v3[0] = v1[1] * v2[2] - v1[2] * v2[1];
	v3[1] = v1[2] * v2[0] - v1[0] * v2[2];
	v3[2] = v1[0] * v2[1] - v1[1] * v2[0];
	const float inv_v3 = 1.0f / sycl::sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
	for (int i = 0; i < 3; ++i) v3[i] *= inv_v3;

	for (int i = 0; i < 3; ++i) {
		mat[i][0] = v1[i];
		mat[i][1] = v2[i];
		mat[i][2] = v3[i];
		mat[i][3] = CA[i];
	}
}

inline bool is_better_rot_f32(const float s_a, const int ord_a,
                              const float s_b, const int ord_b)
{
	return (s_a < s_b) || (s_a == s_b && ord_a < ord_b);
}

template <int RepsPerWg>
class ScoreSideChainF32Kernel;

/* Mode 3 launcher: pure-FP32 pipeline, 32 lanes per task, RepsPerWg tasks per WG. */
template <int RepsPerWg = 4>
sycl::event launch_score_sidechain_f32_phase0(sycl::queue &q,
                                              const DeviceGridViewF32 &grid,
                                              const AcRotamerTable *d_rot_tbl,
                                              const AcSideChainTask *d_tasks,
                                              AcSideChainResult *d_results,
                                              const int num_tasks)
{
	constexpr int kWgSize = RepsPerWg * kLanesPerRep;
	const int num_wgs = (num_tasks + RepsPerWg - 1) / RepsPerWg;
	const size_t global_size = static_cast<size_t>(num_wgs) * static_cast<size_t>(kWgSize);

	return q.submit([&](sycl::handler &h) {
		sycl::local_accessor<float, 1> sm_fx(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1> sm_fy(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1> sm_fz(sycl::range<1>(RepsPerWg * ACPP_MAX_CLASH_ATOMS), h);
		sycl::local_accessor<float, 1> sm_score(sycl::range<1>(kWgSize), h);
		sycl::local_accessor<int, 1>   sm_ord(sycl::range<1>(kWgSize), h);
		/* Fallback running winner lives in lane-0-owned local memory so no
		   loop-carried private scalar crosses the perturbation loop (SSCP CBS). */
		sycl::local_accessor<float, 1> sm_best_score(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<int, 1>   sm_best_rot(sycl::range<1>(RepsPerWg), h);
		sycl::local_accessor<float, 1> sm_win_mat(sycl::range<1>(RepsPerWg * 12), h);
		sycl::local_accessor<float, 1> sm_last_mat(sycl::range<1>(RepsPerWg * 12), h);

		h.parallel_for<ScoreSideChainF32Kernel<RepsPerWg>>(
			sycl::nd_range<1>(sycl::range<1>(global_size), sycl::range<1>(kWgSize)),
			[=](sycl::nd_item<1> it) {
				const auto g = it.get_group();
				const auto sg = it.get_sub_group();
				const int lid = static_cast<int>(it.get_local_id(0));
				const int rep_in_wg = lid / kLanesPerRep;
				const int lane = lid % kLanesPerRep;
				const int task_idx = static_cast<int>(it.get_group(0)) * RepsPerWg + rep_in_wg;
				const bool active = (task_idx < num_tasks);
				const int sg_size = static_cast<int>(sg.get_local_range()[0]);
				const bool use_sg_shuffle = (sg_size >= kLanesPerRep);

				const int sm_base = rep_in_wg * ACPP_MAX_CLASH_ATOMS;
				float *l_fx = &sm_fx[sm_base];
				float *l_fy = &sm_fy[sm_base];
				float *l_fz = &sm_fz[sm_base];

				int n_clash = 0;
				int lib = 0;
				int nbAtoms = 0;
				int nbHeavy = 0;
				int aoff = 0;
				int coff = 0;
				int num_rand = 0;
				char aa_id = '?';
				float N_base[3] = {0.f, 0.f, 0.f};
				float CA[3] = {0.f, 0.f, 0.f};
				float CB[3] = {0.f, 0.f, 0.f};

				if (active) {
					const AcSideChainTask &tk = d_tasks[task_idx];
					n_clash = tk.n_clash_atoms;
					lib = tk.aa_lib;
					aa_id = tk.aa_id;
					num_rand = tk.num_rand;
					nbAtoms = d_rot_tbl->nbAtoms[lib];
					nbHeavy = d_rot_tbl->nbHeavy[lib];
					aoff = d_rot_tbl->atomOffset[lib];
					coff = d_rot_tbl->coordOffset[lib];

					for (int d = 0; d < 3; ++d) {
						N_base[d] = static_cast<float>(tk.n[d]);
						CA[d] = static_cast<float>(tk.ca[d]);
						CB[d] = static_cast<float>(tk.cb[d]);
					}
					for (int k = lane; k < n_clash; k += kLanesPerRep) {
						l_fx[k] = static_cast<float>(tk.clash_coords[k][0]);
						l_fy[k] = static_cast<float>(tk.clash_coords[k][1]);
						l_fz[k] = static_cast<float>(tk.clash_coords[k][2]);
					}
				}

				if (!use_sg_shuffle && lane == 0) {
					sm_best_score[rep_in_wg] = static_cast<float>(ACPP_BEST_SCORE_INIT);
					sm_best_rot[rep_in_wg] = -1;
					for (int k = 0; k < 12; ++k) {
						sm_win_mat[rep_in_wg * 12 + k] = 0.f;
						sm_last_mat[rep_in_wg * 12 + k] = 0.f;
					}
				}

				if (!use_sg_shuffle) {
					sycl::group_barrier(g);
				} else {
					sycl::group_barrier(sg);
				}

				float best_score = static_cast<float>(ACPP_BEST_SCORE_INIT);
				int best_rot = -1;
				float win_mat[3][4] = {{0.f}};
				float last_mat[3][4] = {{0.f}};

				/* Uniform perturbation count keeps group barriers deadlock-free. */
				const int max_pert = use_sg_shuffle ? num_rand : ACPP_MAX_NUM_RAND;
				for (int pert = 0; pert < max_pert; ++pert) {
					const bool do_pert = active && (pert < num_rand);
					float mat[3][4] = {{0.f}};
					float lane_best_score = static_cast<float>(ACPP_BEST_SCORE_INIT);
					int lane_best_ord = 1000000;

					if (do_pert) {
						const AcSideChainTask &tk = d_tasks[task_idx];
						float N[3] = {N_base[0], N_base[1], N_base[2]};
						if (pert != 0) {
							N[0] = static_cast<float>(tk.n[0]) + static_cast<float>(tk.pert_rand[(pert - 1) * 3 + 0]) - 0.25f;
							N[1] = static_cast<float>(tk.n[1]) + static_cast<float>(tk.pert_rand[(pert - 1) * 3 + 1]) - 0.25f;
							N[2] = static_cast<float>(tk.n[2]) + static_cast<float>(tk.pert_rand[(pert - 1) * 3 + 2]) - 0.25f;
						}
						build_align_matrix_f32(N, CA, CB, mat);
						if (use_sg_shuffle) {
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									last_mat[r][c] = mat[r][c];
						}

						const int n_eval = tk.n_eval_rots[pert];
						/* Inner rotamer loop: pure float, zero double operations. */
						for (int ord = lane; ord < n_eval; ord += kLanesPerRep) {
							const int rot = tk.rot_indices[pert][ord];
							float score = 0.0f;
							const int rot_base = coff + rot * nbAtoms;
							for (int j = 0; j < nbAtoms; ++j) {
								const int atype = d_rot_tbl->atypes[aoff + j];
								const float cx = d_rot_tbl->coords_f32[rot_base + j][0];
								const float cy = d_rot_tbl->coords_f32[rot_base + j][1];
								const float cz = d_rot_tbl->coords_f32[rot_base + j][2];
								const float tx = mat[0][0] * cx + mat[0][1] * cy + mat[0][2] * cz + mat[0][3];
								const float ty = mat[1][0] * cx + mat[1][1] * cy + mat[1][2] * cz + mat[1][3];
								const float tz = mat[2][0] * cx + mat[2][1] * cy + mat[2][2] * cz + mat[2][3];
								if (atype != 3 && n_clash > 0) {
									if (check_clash_local_f32(tx, ty, tz, l_fx, l_fy, l_fz, n_clash)) {
										score += static_cast<float>(ACPP_CLASH_PENALTY);
									}
								}
								score += gridenergy_eval_f32(grid, tx, ty, tz, atype,
								                             d_rot_tbl->charges_f32[aoff + j]);
							}
							if (is_better_rot_f32(score, ord, lane_best_score, lane_best_ord)) {
								lane_best_score = score;
								lane_best_ord = ord;
							}
						}
					}

					/* Deterministic 32-lane argmin reduction (float). */
					if (use_sg_shuffle) {
						/* GPU fast path: 5-step XOR butterfly; masks 16..1 never
						   cross bit 5, safe for Wave32 and Wave64 sub-groups. */
						float red_score = lane_best_score;
						int red_ord = lane_best_ord;
						for (int mask = kLanesPerRep / 2; mask > 0; mask >>= 1) {
							const float o_score = sycl::permute_group_by_xor(sg, red_score, mask);
							const int o_ord = sycl::permute_group_by_xor(sg, red_ord, mask);
							if (is_better_rot_f32(o_score, o_ord, red_score, red_ord)) {
								red_score = o_score;
								red_ord = o_ord;
							}
						}
						if (do_pert && red_score < best_score) {
							best_score = red_score;
							best_rot = d_tasks[task_idx].rot_indices[pert][red_ord];
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									win_mat[r][c] = mat[r][c];
						}
					} else {
						/* SSCP-safe fallback (sg_size < 32): flat two-barrier
						   protocol, lane-0 serial scan, winner in local memory.
						   Same total order (score, ord) as the butterfly. */
						sm_score[lid] = lane_best_score;
						sm_ord[lid] = lane_best_ord;
						if (do_pert && lane == 0) {
							for (int r = 0; r < 3; ++r)
								for (int c = 0; c < 4; ++c)
									sm_last_mat[rep_in_wg * 12 + r * 4 + c] = mat[r][c];
						}
						sycl::group_barrier(g);
						if (active && lane == 0) {
							const int base_l = rep_in_wg * kLanesPerRep;
							float red_score = sm_score[base_l];
							int red_ord = sm_ord[base_l];
							for (int k = 1; k < kLanesPerRep; ++k) {
								if (is_better_rot_f32(sm_score[base_l + k], sm_ord[base_l + k],
								                      red_score, red_ord)) {
									red_score = sm_score[base_l + k];
									red_ord = sm_ord[base_l + k];
								}
							}
							const AcSideChainTask &tk = d_tasks[task_idx];
							if (pert < tk.num_rand && red_score < sm_best_score[rep_in_wg]) {
								sm_best_score[rep_in_wg] = red_score;
								sm_best_rot[rep_in_wg] = tk.rot_indices[pert][red_ord];
								for (int k = 0; k < 12; ++k)
									sm_win_mat[rep_in_wg * 12 + k] = sm_last_mat[rep_in_wg * 12 + k];
							}
						}
						sycl::group_barrier(g);
					}
				}

				if (!use_sg_shuffle && active && lane == 0) {
					best_score = sm_best_score[rep_in_wg];
					best_rot = sm_best_rot[rep_in_wg];
					for (int r = 0; r < 3; ++r)
						for (int c = 0; c < 4; ++c) {
							win_mat[r][c] = sm_win_mat[rep_in_wg * 12 + r * 4 + c];
							last_mat[r][c] = sm_last_mat[rep_in_wg * 12 + r * 4 + c];
						}
				}

				/* Lane 0 finalizes g / g2 / best_score in float, stores as double. */
				if (active && lane == 0) {
					AcSideChainResult out;
					out.g[0] = -12345.0; out.g[1] = -12345.0; out.g[2] = -12345.0;
					out.g2[0] = -12345.0; out.g2[1] = -12345.0; out.g2[2] = -12345.0;
					out.has_g2 = (aa_id == 'I' || aa_id == 'T' || aa_id == 'V') ? 1 : 0;

					if (best_score > static_cast<float>(ACPP_OOB_SCORE_CAP)) {
						out.best_score = ACPP_OOB_RETURN_VAL;
						out.best_rot = -1;
					} else {
						out.best_score = static_cast<double>(best_score);
						out.best_rot = best_rot;
						const int rot_base = coff + best_rot * nbAtoms;

						float tcw[3][3] = {{0.f}};
						for (int jj = 0; jj < 3 && jj < nbAtoms; ++jj) {
							const float cx = d_rot_tbl->coords_f32[rot_base + jj][0];
							const float cy = d_rot_tbl->coords_f32[rot_base + jj][1];
							const float cz = d_rot_tbl->coords_f32[rot_base + jj][2];
							tcw[jj][0] = last_mat[0][0] * cx + last_mat[0][1] * cy + last_mat[0][2] * cz + last_mat[0][3];
							tcw[jj][1] = last_mat[1][0] * cx + last_mat[1][1] * cy + last_mat[1][2] * cz + last_mat[1][3];
							tcw[jj][2] = last_mat[2][0] * cx + last_mat[2][1] * cy + last_mat[2][2] * cz + last_mat[2][3];
						}

						switch (aa_id) {
						case 'I':
							out.g[0]  = static_cast<double>((tcw[0][0] + tcw[1][0]) / 2.0f);
							out.g[1]  = static_cast<double>((tcw[0][1] + tcw[1][1]) / 2.0f);
							out.g[2]  = static_cast<double>((tcw[0][2] + tcw[1][2]) / 2.0f);
							out.g2[0] = static_cast<double>(tcw[2][0]);
							out.g2[1] = static_cast<double>(tcw[2][1]);
							out.g2[2] = static_cast<double>(tcw[2][2]);
							break;
						case 'S':
						case 'P':
							out.g[0] = static_cast<double>(tcw[0][0]);
							out.g[1] = static_cast<double>(tcw[0][1]);
							out.g[2] = static_cast<double>(tcw[0][2]);
							break;
						case 'T':
						case 'V':
							out.g[0]  = static_cast<double>(tcw[1][0]);
							out.g[1]  = static_cast<double>(tcw[1][1]);
							out.g[2]  = static_cast<double>(tcw[1][2]);
							out.g2[0] = static_cast<double>(tcw[0][0]);
							out.g2[1] = static_cast<double>(tcw[0][1]);
							out.g2[2] = static_cast<double>(tcw[0][2]);
							break;
						default: {
							/* ADCP_SC_CENTER: heavy-atom centroid, float sum. */
							float scx = 0.0f, scy = 0.0f, scz = 0.0f;
							for (int jj = 0; jj < nbAtoms; ++jj) {
								if (d_rot_tbl->atypes[aoff + jj] != 3) {
									const float cx = d_rot_tbl->coords_f32[rot_base + jj][0];
									const float cy = d_rot_tbl->coords_f32[rot_base + jj][1];
									const float cz = d_rot_tbl->coords_f32[rot_base + jj][2];
									const float hx = win_mat[0][0] * cx + win_mat[0][1] * cy + win_mat[0][2] * cz + win_mat[0][3];
									const float hy = win_mat[1][0] * cx + win_mat[1][1] * cy + win_mat[1][2] * cz + win_mat[1][3];
									const float hz = win_mat[2][0] * cx + win_mat[2][1] * cy + win_mat[2][2] * cz + win_mat[2][3];
									scx += hx;
									scy += hy;
									scz += hz;
								}
							}
							if (nbHeavy > 0) {
								out.g[0] = static_cast<double>(scx / static_cast<float>(nbHeavy));
								out.g[1] = static_cast<double>(scy / static_cast<float>(nbHeavy));
								out.g[2] = static_cast<double>(scz / static_cast<float>(nbHeavy));
							}
							break;
						}
						}
					}
					d_results[task_idx] = out;
				}
			});
	});
}

} // namespace adcp_acpp

#endif // ADCP_ACPP_SCORE_KERNEL_HPP
