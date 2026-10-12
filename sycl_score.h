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
void sycl_maps_upload(double **maps, int NX, int NY, int NZ,
                      double centerX, double centerY, double centerZ, double spacing);

/* One work-item per rotamer.  tc_out / score_out / center_out are host
   pointers; the device buffers are cached between calls and only the
   live part is copied back. */
void sycl_score_rotamers(int nbRot, int nbAtoms,
                         const double *coords, const int *atypes, const double *charges,
                         const float mat[3][4], const double *setCoords, int ind,
                         float *tc_out, float *score_out, float *center_out);

/* Print where the work ran and how much of the time was data movement. */
void sycl_report(void);

#endif /* USE_SYCL */
#endif /* SYCL_SCORE_H */
