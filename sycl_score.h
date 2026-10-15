#include <stddef.h>   /* size_t: energy.c and main.c include this header too */
#include "adcp_map.h"
/* sycl_score.h -- SYCL offload of the rotamer scoring inner loop.
 *
 * Enabled by building with -DUSE_SYCL and linking sycl_score.cpp.
 * The device code is a literal transcription of gridenergy() and
 * checkClash() from energy.c, so a run produces bit-identical results
 * to the scalar build.
 */
#ifndef SYCL_SCORE_H
#define SYCL_SCORE_H

#ifdef USE_SYCL

/* Upload the nine AD grid maps once; they stay resident on the device.
   maps[t] holds NX*NY*NZ doubles, t = 0..8:
   0:C 1:N 2:O 3:H 4:S 5:CA 6:NA 7:elec 8:desolv */
void sycl_maps_upload(adcp_map_t **maps, int NX, int NY, int NZ,
                      double centerX, double centerY, double centerZ, double spacing);

/* One work-item per rotamer.  tc_out / score_out / center_out are host
   pointers; the device buffers are cached between calls and only the
   live part is copied back. */
/* Which library of the resident table is this call using?  -1 if none: the
   caller then falls back to uploading the arrays. */
int sycl_lib_index(const void *coords, const int *atypes, const double *charges);

/* Build the device-resident rotamer library table.  Idempotent; every path
   that can use a library calls it once.  No SYCL type here on purpose: this
   header is included by the C sources too. */
void sycl_libs_init(void);

void sycl_score_rotamers(int nbRot, int nbAtoms,
                         const double *coords, const int *atypes, const double *charges,
                         const float mat[3][4], const double *setCoords, int ind,
                         float *tc_out, float *score_out, float *center_out,
			 int lib_idx);

/* The same search for one whole residue, in one cooperative launch: every
   perturbation, the transform, the ordered sums and the winner.  The draws
   are taken from the engine's rand() on the host, in the order the flat path
   takes them, so the stream is untouched.  Returns 1 when the residue was
   scored on the device (a->SCRot / a->g / a->g2 updated, *best_out set) and 0
   when the caller must use the host path.

   `rnd` holds 3*(numRand-1) values, drawn by the *caller* from the engine's
   rand(): this file is compiled with ADCP_DEVICE, where adcp_rand is the
   device generator, so the host stream has to be drawn outside it.  Passing
   them in also lets test_coop.cpp give the flat path and the cooperative path
   the same perturbations, which is what makes the comparison mean anything.

   tc_all / score_all / ctr_all are optional (NULL in the engine) and exist so
   that test can compare every perturbation bit for bit. */
/* 1 when the cooperative path will run for this library, 0 when the caller
   must use the flat/host path.  Checked before drawing, so that falling back
   cannot consume randomness. */
int sycl_score_rotamers_coop_ready(int nbRot, int nbAtoms);

/* The whole of ADenergyNoClash in one launch (stage 3a).  Returns 1 when it
   ran, 0 when the caller must run the host body -- and it makes no draws
   before it knows, so the engine's random stream cannot move either way.
   Enabled by ADCP_CHAIN=1.  `mod_params` is void * because model_params has
   no tag to forward-declare; sycl_score.cpp casts it back. */
int sycl_adenergy_noClash(double *ADEnergies, int start, int end,
                          struct _Chain *chain, struct _Chaint *chaint,
                          void *mod_params, int mod);

int sycl_score_rotamers_coop(int nbRot, int nbAtoms,
                             const double *coords, const int *atypes, const double *charges,
                             struct _AA *a, int numRand, const double *setCoords, int ind,
                             const double *rnd, int useClash, double *best_out,
                             float *tc_all, float *score_all, float *ctr_all);

/* The rama probability tables and the translation-point list live in
   map_state, and sycl_maps_upload does not carry them: without this the
   device's copy of map_state holds *host* pointers for ramaprob/alaprob/
   glyprob and Xpts/Ypts/Zpts, and ramabias() faults the first time a kernel
   reads one.  Call after ramaprob_initialise(). */
void sycl_rama_upload(const double *ramaprob, const double *alaprob, const double *glyprob,
		      int transPtsCount, const double *Xpts, const double *Ypts, const double *Zpts);

/* Print where the work ran and how much of the time was data movement. */
void sycl_report(void);

#endif /* USE_SYCL */
#endif /* SYCL_SCORE_H */

/* Phase A1's RNG buffer: fill it from the host's rand() stream before a kernel
   launch.  Declared with size_t, not std::size_t -- this header is included by
   C translation units (energy.c, main.c) as well as the device one. */
void adcp_rng_fill(size_t n);

/* How many draws the kernel took, read from the shared cursor after the launch.
   The launcher discards (n - taken) more values from the host stream, which is
   what leaves it exactly where the host loop would have left it. */
size_t adcp_rng_taken(void);
