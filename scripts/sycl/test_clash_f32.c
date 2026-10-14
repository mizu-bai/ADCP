/* test_clash_f32.c -- the fp32 clash fast path against the fp64-only one.
 *
 * clash_scan() decides in fp32 when fp32 can decide and in fp64 otherwise, and
 * claims the decision is always the one the fp64-only version would make.  That
 * claim is a bound, so it can be tested rather than believed: this compares the
 * two on random inputs and on inputs constructed to sit exactly on the cutoff,
 * where the fast path has to fall back.
 *
 * Compiled with -DADCP_DEVICE so the body is the one the device pass compiles;
 * the arithmetic in question is the same on both.
 *
 *   gcc -std=c99 -O2 -DADCP_DEVICE -I. scripts/sycl/test_clash_f32.c -lm -o /tmp/t && /tmp/t
 */
#define ADCP_DEVICE 1
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "vec3.h"
#include "rotation.h"
#include "params.h"
#include "peptide.h"
#include "energy.h"
#include "aadict.h"
#include "canonicalAA.h"

/* sycl_score.cpp defines this; energy.h points g_map at it under ADCP_DEVICE */
struct map_state g_map_dev;

#include "energy_device.h"

#define MAXP 64
static double sc[3 * MAXP];

/* the fp64-only SoA scan, verbatim as it was before the fast path */
static int clash_query_ref(const struct clash_state *cs, double x, double y, double z)
{
	int i, hit = 0;

	for (i = 0; i < cs->n4; i++) {
		double dx = x - cs->sx[i];
		double dy = y - cs->sy[i];
		double dz = z - cs->sz[i];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}

/* the padded SoA copy, built the way energy.c builds it */
static double soa_x[MAXP + 4], soa_y[MAXP + 4], soa_z[MAXP + 4];

static void soa_build(int n)
{
	int k;

	for (k = 0; k < n; k++) {
		soa_x[k] = sc[3 * k];
		soa_y[k] = sc[3 * k + 1];
		soa_z[k] = sc[3 * k + 2];
	}
	for (k = n; k < ((n + 3) & ~3); k++)
		soa_x[k] = soa_y[k] = soa_z[k] = CLASH_PAD;
}

/* the fp64-only scan, verbatim as it was before the fast path */
static int clash_scan_ref(double x, double y, double z, const double *setCoords, int ind)
{
	int i, hit = 0;

	for (i = 0; i < ind; i += 3) {
		double dx = x - setCoords[i];
		double dy = y - setCoords[i + 1];
		double dz = z - setCoords[i + 2];
		hit |= (dx * dx + dy * dy + dz * dz) < CLASH_R2;
	}
	return hit;
}

static double frand(double lo, double hi)
{
	return lo + (hi - lo) * (rand() / (double)RAND_MAX);
}

static unsigned long long cases, bad, band, soa_cases, soa_bad;

static void one(double x, double y, double z, int ind, const char *what, int verbose)
{
	int a = clash_scan_f32(x, y, z, sc, ind);
	int b = clash_scan_ref(x, y, z, sc, ind);
	int i;

	/* the SoA form, against its fp64 reference */
	{
		struct clash_state cs;
		int n = ind / 3, r, h;

		soa_build(n);
		cs.sx = soa_x; cs.sy = soa_y; cs.sz = soa_z;
		cs.n = n; cs.n4 = (n + 3) & ~3; cs.valid = 1;
		r = clash_query_ref(&cs, x, y, z);
		h = clash_query_f32(&cs, x, y, z);
		if (h < 0)
			h = clash_query_ref(&cs, x, y, z);	/* the caller's fallback */
		soa_cases++;
		if (h != r) {
			if (verbose && soa_bad < 20)
				printf("SOA MISMATCH %s: fp32 %d fp64 %d n=%d\n", what, h, r, n);
			soa_bad++;
		}
	}

	cases++;
	/* did this case force the fp64 path?  (ask the band, not the code) */
	for (i = 0; i < ind; i += 3) {
		double dx = x - sc[i], dy = y - sc[i + 1], dz = z - sc[i + 2];
		double d2 = dx * dx + dy * dy + dz * dz;

		if (fabs(d2 - CLASH_R2) < 1e-2) {
			band++;
			break;
		}
	}
	if (a != b) {
		bad++;
		if (verbose && bad < 20)
			printf("MISMATCH %s: fp32 %d fp64 %d  x=%.17g y=%.17g z=%.17g ind=%d\n",
			       what, a, b, x, y, z, ind);
	}
}

int main(int argc, char **argv)
{
	const int N = (argc > 1) ? atoi(argv[1]) : 2000000;
	int i, k, t;

	srand(4242);

	/* 1. random, with coordinate magnitudes spread over four decades, because
	      the bound depends on them */
	for (t = 0; t < N; t++) {
		double mag = pow(10.0, frand(-1.0, 3.0));	/* 0.1 .. 1000 A */
		double x = frand(-mag, mag), y = frand(-mag, mag), z = frand(-mag, mag);
		int ind = 3 * (rand() % (MAXP + 1));

		for (i = 0; i < ind; i++)
			sc[i] = frand(-mag, mag);
		one(x, y, z, ind, "random", 1);
	}

	/* 2. adversarial: put one point exactly on the sphere of radius
	      sqrt(CLASH_R2) around the query, at distances from the cutoff of
	      0, 1e-9, 1e-7, 1e-5, 1e-3 and 1e-1 in d2.  These are the cases the
	      fast path must hand to fp64, and the ones a wrong band flips. */
	for (t = 0; t < 200000; t++) {
		static const double off[6] = {0.0, 1e-9, 1e-7, 1e-5, 1e-3, 1e-1};
		double mag = pow(10.0, frand(-1.0, 3.0));
		double ux = frand(-1, 1), uy = frand(-1, 1), uz = frand(-1, 1);
		double n = sqrt(ux * ux + uy * uy + uz * uz);
		double target, r, px, py, pz;
		int ind = 3 * (1 + rand() % 8);

		if (n == 0.0) { ux = 1; n = 1; }
		ux /= n; uy /= n; uz /= n;
		target = CLASH_R2 + off[rand() % 6] * (rand() % 2 ? 1 : -1);
		if (target < 0) target = 0;
		r = sqrt(target);

		px = r * ux; py = r * uy; pz = r * uz;
		for (i = 0; i < ind; i++) {
			sc[i]     = frand(-mag, mag);
			sc[i + 1] = frand(-mag, mag);
			sc[i + 2] = frand(-mag, mag);
		}
		/* the constructed point, and the query at the origin */
		sc[0] = px; sc[1] = py; sc[2] = pz;
		one(0.0, 0.0, 0.0, ind, "on-cutoff", 1);

		/* and the same sphere around a query far from the origin */
		sc[0] = px + mag; sc[1] = py - mag; sc[2] = pz + mag;
		one(mag, -mag, mag, ind, "offset", 1);
	}

	/* 3. the same, with coordinates whose fp32 conversion is lossy by
	      construction: non-representable values at large magnitude */
	for (t = 0; t < 200000; t++) {
		double mag = 1e3 + frand(0.0, 1e3);
		double x = mag + frand(-3.0, 3.0);
		double y = mag + frand(-3.0, 3.0);
		double z = mag + frand(-3.0, 3.0);
		int ind = 3 * (1 + rand() % 8);

		for (i = 0; i < ind; i++) {
			sc[i]     = mag + frand(-3.0, 3.0);
			sc[i + 1] = mag + frand(-3.0, 3.0);
			sc[i + 2] = mag + frand(-3.0, 3.0);
		}
		one(x, y, z, ind, "far", 1);
	}

	printf("clash fp32 test: interleaved %llu cases, %llu mismatched, %llu inside the 1e-2 band\n",
	       cases, bad, band);
	printf("clash fp32 test: SoA         %llu cases, %llu mismatched\n", soa_cases, soa_bad);
	printf("clash fp32 test: %s\n", (bad == 0 && soa_bad == 0) ? "PASS" : "FAIL");
	(void)k;
	return (bad == 0 && soa_bad == 0) ? 0 : 1;
}
