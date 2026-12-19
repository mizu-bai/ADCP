/* Device-shareable core of the grid energy.
 *
 * These are the functions energy.c uses.  They live here so that the host build
 * and a SYCL kernel include one definition rather than keeping two copies in
 * step by hand -- the transcription in sycl_score.cpp had already drifted from
 * the original once.  Include after energy.h: they read gmp->
 *
 * Define ADCP_DEVICE to compile out the diagnostics, which a device call
 * cannot service (`stop()` becomes a return of the same value).  The control
 * flow around them is unchanged.
 */
#ifndef ADCP_ENERGY_DEVICE_H
#define ADCP_ENERGY_DEVICE_H

/* self-contained: map_state comes from energy.h */
#include <ctype.h>
#include <float.h>  /* DBL_MAX, used by gammalate() */ /* isalpha/isupper, in charge()'s diagnostic */
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL) && defined(__SSE2__)
#include <emmintrin.h>
#endif
#include "energy.h"
#include "replica.h"

/* The machinery's trial-chain lookup.  NOT named Ergt on purpose: energy.c and
   metropolis.c define Ergt differently -- energy.c by (I), metropolis.c by
   (I - start) -- so a moved body compiled into energy.c's translation unit
   would silently pick up the wrong indexing.  Unconditional: both the host
   translation units and the device one have to see it. */
#ifdef ADCP_DEVICE
#define ADCP_ERGT(I, J) ergt[(I - start) * chain->NAA + (J)]
#else
/* Temporary A1 diagnostic.  The machinery addresses this matrix by
   (I - start) * NAA + J, which is negative whenever I < start -- i.e. *before*
   the allocation.  The host gets away with it; a device will not, so count it
   here first rather than guess. */
static long adcp_rama_oob = 0;
static long adcp_ergt_neg = 0;
static int adcp_ergt_neg_reported = 0;
/* Returns the index unchanged: the macro must still expand to `ergt[...]` so
   that `chaint->ADCP_ERGT(...)` keeps working. */
static inline int adcp_ergt_count(int k)
{
	if (k < 0)
		adcp_ergt_neg++;
	return k;
}
#define ADCP_ERGT(I, J) ergt[adcp_ergt_count((I - start) * chain->NAA + (J))]
#endif

/* main.c defines the logging, probe and matrix-print names for whoever compiles
   it, but a body moved into this header is compiled in whichever unit includes
   it -- energy.c on the host, sycl_score.cpp on the device -- and neither is
   main.c.  The semantics have to match main.c exactly per pass, and in
   particular ADCP_PROBE must really call tests() on the host: the probe is not
   inert, and silencing it changes the trajectory (measured: golden hash moved).
   The #ifndef guards leave main.c's own copies in charge there. */
#ifndef ADCP_DEVICE
/* tests() lives in probe.c; the moved body calls it through ADCP_PROBE. */
void tests(Chain *chain, Biasmap *biasmap, unsigned int, simulation_params *sim_params, int init_mask, void *mpi_comm);
#endif
#ifndef ADCP_PROBE
#ifdef ADCP_DEVICE
#define ADCP_PROBE(...) ((void)0)
#else
#define ADCP_PROBE(...) tests(__VA_ARGS__)
#endif
#endif
#ifndef ADCP_LOG
#ifdef ADCP_DEVICE
#define ADCP_LOG(...) ((void)0)
#else
#define ADCP_LOG(...) fprintf(stderr, __VA_ARGS__)
#endif
#endif
#ifndef ADCP_LOGF
#ifdef ADCP_DEVICE
#define ADCP_LOGF(params, ...) ((void)0)
#else
#define ADCP_LOGF(params, ...) fprintf((params)->outfile, __VA_ARGS__)
#endif
#endif
#ifdef ADCP_DEVICE
#ifndef energy_matrix_print
#define energy_matrix_print(...) ((void)0)
#endif
#endif

/* FAR is peptide.c's "meaninglessly far" displacement, used by acidate() to park
   hydrogens and gamma atoms.  The device translation unit has no definition of
   its own, so the header carries it; the guard leaves peptide.c's copy alone. */
#ifndef FAR
#define FAR 14887843.138588
#endif

/* sin_cos(si, co, x) is rotation.c's internal macro, and rotation.c does not
   include this header, so carrying it here touches nothing there.  Copied
   verbatim from its #ifndef WITH_SINCOS branch (the asm fsincos variant is a
   WITH_SINCOS build, which this port does not make). */
#ifndef sin_cos
#define sin_cos(si, co, x) \
	si = sin(x);       \
	co = cos(x)
#endif
/* max(a, b) is defined as a macro by energy.c; bias() uses it.  The device TU
   has no definition of its own, so the header carries it, guarded so that
   energy.c's copy stays the one its own translation unit uses. */
#ifndef max
#define max(a, b) (((a) > (b)) ? (a) : (b))
#endif

#ifdef ADCP_DEVICE
/* A device call cannot service stop(): the callers sit behind parameter checks
   that are validated at startup, so on the device this is unreachable in
   production.  The host keeps the real stop() from error.h. */
static inline void stop(char *error_string) { (void)error_string; }
#endif

#ifdef ADCP_DEVICE
#define ADCP_NOINLINE __attribute__((noinline))
#else
#define ADCP_NOINLINE
#endif

#if !defined(ADCP_DEVICE) && !defined(USE_SYCL) && (defined(__GNUC__) || defined(__clang__))
#define ADCP_COLD_NOINLINE __attribute__((noinline, cold))
#else
#define ADCP_COLD_NOINLINE
#endif

#ifdef ADCP_DEVICE
/* Zero-stack scratchpad (A1).  The device pass inlines the whole MC engine into
   one kernel; with the per-call temporaries as locals, the single-thread local
   frame reached STACK:244648 bytes (cuobjdump -res-usage) and the CUDA launch
   reservation no longer fit 24 GB of VRAM -- cudaLaunchKernel failed and
   AdaptiveCpp surfaced nothing: rc=0, GPU idle, kernel never ran.  The scratch
   region lives in device memory, is handed over by the launcher, and every site
   takes a fixed offset, so the frames stay small.
   Offsets are per call-site and disjoint along the live nesting chain
   transopt -> allowed -> ADenergyNoClash -> scoreSideChainNoClash.  In A2 (K
   work-groups) the launcher sizes this per work-group and indexes it by group.
   A compile-time double-check: the total below is 3616 doubles. */
extern double *adcp_scratch_f64;
extern float *adcp_scratch_f32;
/* A2-M1: the per-replica env riding on Chain (vec3.h owns the struct). */
static inline struct adcp_rep_env *adcp_chain_env(const void *chain)
{
	return (struct adcp_rep_env *)((const Chain *)chain)->adcp_env;
}

/* Scratch layout, in doubles (see the block above).  ADCP_SCRATCH_RANGE-sized
   regions are 64; coordsSet is 30 * ADCP_MAX_NAA. */
#define ADCP_SCR_OFF_ALLOWED_ADE     0
#define ADCP_SCR_OFF_TRANSMOVE_ADE   64
#define ADCP_SCR_OFF_TRANSOPT_CURR   128
#define ADCP_SCR_OFF_TRANSOPT_ADE    192
#define ADCP_SCR_OFF_TRANSMUTATE_ADE 256
#define ADCP_SCR_OFF_FLIPCHAIN_ADE   320
#define ADCP_SCR_OFF_SBOND_CYSDIST   384
#define ADCP_SCR_OFF_SRGY_SCOM       1408
#define ADCP_SCR_OFF_ENERGIES_FWD    1504
#define ADCP_SCR_OFF_ENERGIES_BWD    1568
#define ADCP_SCR_OFF_COORDSSET       1632
#define ADCP_SCR_OFF_SUFFIX          3552
#define ADCP_SCR_F32_OFF_TC          0
#define ADCP_SCRATCH_TOTAL 4096
#define ADCP_SCRATCH_TOTAL_F32 4096
/* double total 3564; allocation is ADCP_SCRATCH_TOTAL (4096) for headroom.
   Float scratch: tc is 81*11*3 = 2673 floats (ARG is the largest library,
   canonicalAA.h); both scoreSideChain entry points are mutually exclusive and
   share it. */

/* RAND_MAX is the host's 2147483647; the device translation unit's <cstdlib>
   does not have to define it that way (AdaptiveCpp's device headers can leave it
   0), and `2.0 / RAND_MAX` is then inf -- so every `adcp_rand(chain) / RAND_MAX`
   in the machinery is inf and the first rotation matrix is NaN.  Measured
   before the fix: discrete came out inf, the rotation matrix NaN, 35 of 64
   energy-matrix entries NaN.  Pin it to the host's value. */
#ifdef RAND_MAX
#undef RAND_MAX
#endif
#define RAND_MAX 2147483647
#endif

#if defined(ADCP_DEVICE) && defined(USE_SYCL)
/* The device has no libm, and NVPTX has no f64 instruction for these: clang
   emits llvm.sin.f64 / llvm.cos.f64 / llvm.exp.f64 and the backend stops with
   "Cannot select: f64 = fsin".  Nothing caught this until a kernel actually
   reached the machinery -- the functions were compiled but never code-generated,
   so devcheck and devgate both passed on a header that could not run.

   SYCL's math functions are the ones that lower to the backend's libdevice
   (__nv_sin and friends).  Only the four names the machinery uses are mapped,
   and only for the device translation unit: the host keeps libm, which is what
   the golden hash is about.  sqrt/fabs/floor need no mapping (NVPTX has f64
   instructions for those) and are deliberately left alone. */
#define sin(x)	   sycl::sin(x)
#define cos(x)	   sycl::cos(x)
#define exp(x)	   sycl::exp(x)
#define atan2(y, x) sycl::atan2((y), (x))
#endif

/* A1 debug checkpoints.  A kernel that faults says nothing about where; the
   machinery records how far it got in a shared int the launcher can read after
   the launch.  adcp_ckpt is null unless a launcher hands one in, and on the host
   this is a no-op.  Delete once A1 is verified. */
#ifndef ADCP_CKPT
#ifdef ADCP_DEVICE
/* volatile: the first-wins writes from different inlined depths must reach the
   cell in program order, or the checkpoints contradict each other (observed:
   1250-1253 silent while the sweep outside the function fired). */
extern volatile int *adcp_ckpt;
#define ADCP_CKPT(n) do { if (adcp_ckpt != NULL) *adcp_ckpt = (n); } while (0)
/* Its own cell: phase markers are written later in the same call and would
   otherwise overwrite the specific answer. */
extern volatile int *adcp_nan;
/* And one double, so the machinery can hand back the value that was bad. */
extern volatile double *adcp_val;
/* And a snapshot buffer: when the allowed()-entry sweep fires it dumps the
   firing residue and its two neighbours (96 doubles, ADCP_SNAP_TOTAL), so the
   host can print the actual bits.  Hex on the host tells a computed NaN
   (0x7ff8...) from a stomped pointer/int field at a glance. */
extern volatile double *adcp_snap;
/* 288: the frame probe writes snap[218..271] (4 blocks of 9 + t column), and
   256 left snap[256..271] out of bounds -- both on the device side and on the
   host census side.  288 puts every probe slot in bounds. */
#define ADCP_SNAP_TOTAL 288
/* Fold-proof non-finite test: IEEE-754 double, exponent all-ones (NaN or Inf).
   Integer ops on the bit pattern -- no floating-point assumption for the
   compiler to reason away. */
static inline int adcp_bad_fp64(double x)
{
	unsigned long long u;
	__builtin_memcpy(&u, &x, sizeof u);
	return (u & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
}
/* And the value that accompanies a code: the launcher prints it, the sweep
   reads it back.  Only meaningful together with a code check. */
#define ADCP_CKPT_VAL(n, v) do { if (adcp_ckpt != NULL && adcp_val != NULL && *adcp_ckpt == (n)) *adcp_val = (v); } while (0)
/* First writer wins: the cell names the *earliest* check to see a NaN, which is
   the one worth knowing about. */
#define ADCP_CKPT_IF_NAN(n, x) do { if (adcp_nan != NULL && *adcp_nan < 0 && ((x) != (x))) *adcp_nan = (n); } while (0)
/* For the coarse checks: a specific one (11xx) that already fired is worth more
   than the outer "this whole call returned NaN", so do not overwrite it. */
#else
#define ADCP_CKPT(n) do { } while (0)
#define ADCP_CKPT_IF_NAN(n, x) do { } while (0)
#endif
#endif

#ifdef ADCP_DEVICE
/* The rotamer libraries are `static` arrays *defined in canonicalAA.h*, so the
   device translation unit's copy of ILE and friends is a host object:
   `ILE.nbRot` in device code loads from a host address.  The first A1 kernel
   died exactly there -- before its first random draw (rng taken 0, every
   post-loop diagnostic still at its sentinel).

   The device already has the libraries resident: sycl_score.cpp uploads them
   once for the flat and chain kernels, and this file's scoreSideChain() takes
   them as pointers anyway.  So under ADCP_DEVICE each library name maps onto
   that table, whose 26 entries are published by adcp_libs_publish().  The host
   keeps canonicalAA.h's globals untouched, and sycl_score.cpp #undefs these
   names after including this header, because its own sycl_libs_init() has to
   keep naming the host arrays in order to upload them. */
struct adcp_lib_view {
	int nbRot;
	int nbAtoms;
	int *atypes;
	double *charges;
	double *coords;
#ifdef ADCP_F32_LIBS
	const float *coords_f;	/* A2-M3 lever 1: fp32 mirror of coords, so the
				   tc transform compiles to pure float arithmetic
				   instead of promoting through the double rows */
#endif
};
extern struct adcp_lib_view adcp_lib_dev[26];
#define ADCP_LIB(code) (adcp_lib_dev[(code) - 'A'])
#define ARG ADCP_LIB('R')
#define ASN ADCP_LIB('N')
#define ASP ADCP_LIB('D')
#define CYS ADCP_LIB('C')
#define GLN ADCP_LIB('Q')
#define GLU ADCP_LIB('E')
#define HIS ADCP_LIB('H')
#define ILE ADCP_LIB('I')
#define LEU ADCP_LIB('L')
#define LYS ADCP_LIB('K')
#define MET ADCP_LIB('M')
#define PHE ADCP_LIB('F')
#define PRO ADCP_LIB('P')
#define SER ADCP_LIB('S')
#define THR ADCP_LIB('T')
#define TRP ADCP_LIB('W')
#define TYR ADCP_LIB('Y')

/* A2-M3 lever 1: under ADCP_F32_LIBS the device scorers read the float mirror,
   keeping the tc transform (mat x coords) in float arithmetic.  The host build
   keeps canonicalAA.h's double rows: there coords_f does not exist, and the
   scorers take void* anyway. */
#if defined(ADCP_DEVICE) && defined(ADCP_F32_LIBS)
#define ADCP_LIB_COORDS(lib) ((void *)(lib).coords_f)
#else
#define ADCP_LIB_COORDS(lib) ((void *)(lib).coords)
#endif
#define VAL ADCP_LIB('V')
#endif
#ifndef ADCP_DEVICE
/* host: canonicalAA.h's structs have no coords_f; the scorers take void* */
#define ADCP_LIB_COORDS(lib) ((void *)(lib).coords)
#endif



#ifdef USE_SYCL
/* the cooperative path's entry point; see scoreSideChainNoClash below */
#include "sycl_score.h"
#endif


#ifdef ADCP_DEVICE
#define ADCP_DEV_INLINE static inline
#else
#define ADCP_DEV_INLINE
#endif

/* The energy matrix is reached through Erg, which energy.c and metropolis.c
   each define for themselves.  The invocation `chain->Erg(i, j)` expands to
   `chain->erg[(i) * chain->NAA + (j)]`, so the body names the pointer
   expression *and* a local called `chain`: it is only correct where the
   receiver is named `chain`.  Nothing defines it for the device translation
   unit -- sycl_score.cpp includes this header and defines no Erg of its own --
   which is the second half of why A1 step 1 did not compile for sm_89.  The
   guard leaves the .c files' own copies alone.  Ergt is deliberately absent:
   energy.c and metropolis.c define it differently, (I) against (I - start),
   and nothing in this header uses it yet. */
#ifndef Erg
#define Erg(I, J) erg[(I) * chain->NAA + (J)]

#endif

/* --- small helpers, shared with the device ------------------------- */

/* The three erg accessors: pure reads of chain->Erg, needed by the stepping
   loop.  ADCP_DEV_INLINE is static inline under ADCP_DEVICE and empty on the
   host, so each binary still gets exactly one definition -- from energy.c's
   include of this header on the host, and from sycl_score.cpp's on the device. */
ADCP_DEV_INLINE double totenergy(Chain *chain)
{
	int i, j;
	double toten = 0.0;

	//fprintf(stderr, "tote... %g\n", chain->Erg(0,0));
	for (i = 0; i < chain->NAA; i++)
		for (j = 0; j <= i; j++) {
			toten += chain->Erg(i, j);
			//		fprintf(stderr, "%g ", chain->Erg(i,j));
		}
	//	fprintf(stderr,"\n");

	return toten;
}

ADCP_DEV_INLINE double extenergy(Chain *chain)
{
	return chain->Erg(0, 0) + chain->Erg(1, 0);
}

ADCP_DEV_INLINE double locenergy(Chain *chain)
{
	int i;
	double toten = 0.;

	for (i = 1; i < chain->NAA; i++)
		toten += chain->Erg(i, i);

	return toten;
}

/* The geometry the energy graph is written in terms of.  distance() returns the
   *square* of the separation -- cyclic_energy takes its sqrt -- and it is a
   leaf: no state, no diagnostics, so the device pass can use the host's own
   body instead of a second transcription.  The prototype stays in vec3.h and
   this is the only definition now, so vec3.c's copy is gone. */
ADCP_DEV_INLINE double distance(vec3 a, vec3 b)
{
	double x, y, z;

	x = a[0] - b[0];
	y = a[1] - b[1];
	z = a[2] - b[2];

	return x * x + y * y + z * z;
}

/* Leaf of distance(), moved after it. */
ADCP_DEV_INLINE double *castvec(vec3 b, vec3 a)
{
	b[0] = a[0];
	b[1] = a[1];
	b[2] = a[2];

	return b;
}


/* Leaf of distance(), moved after it. */
ADCP_DEV_INLINE double *lincomb(vec3 apb, double aa, vec3 a, double bb, vec3 b)
{
	apb[0] = aa * a[0] + bb * b[0];
	apb[1] = aa * a[1] + bb * b[1];
	apb[2] = aa * a[2] + bb * b[2];

	return apb;
}


/* vec3 subtraction: the graph's geometry is written in terms of it -- stress()
   differences two bond vectors, dihedral_4() and dihedral_rama() three -- so it
   moves with distance() instead of being transcribed.  The prototype stays in
   vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double *subtract(vec3 amb, vec3 a, vec3 b)
{
	amb[0] = a[0] - b[0];
	amb[1] = a[1] - b[1];
	amb[2] = a[2] - b[2];

	return amb;
}

/* Dot product: angle(), dihedral() and dihedral_rama() are written in terms of
   it, and those are what stress(), proline() and ramabias() call.  The
   prototype stays in vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double dotprod(vec3 a, vec3 b)
{
	return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/* Square length: with dotprod() it is what angle(), dihedral() and excess() are
   written in terms of.  Prototype stays in vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double square(vec3 a)
{
	return a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
}

/* Cosine of the angle between two vectors: sidechain_hbond() is written in
   terms of it, and parts of this header below already call it -- so it goes
   after square(), which it needs, and before those uses. */
ADCP_DEV_INLINE double cosine(vec3 a, vec3 b)
{
	double ab, a2, b2;

	ab = dotprod(a, b);
	a2 = square(a);
	b2 = square(b);

	return ab / sqrt(a2 * b2);
}


/* Cross product: angle(), dihedral(), dihedral_1() and dihedral_rama() all start
   with it.  The header already had a float version of this arithmetic
   (vectorProduct, for the clash code); this is the double one the graph uses.
   Prototype stays in vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double *crossprod(vec3 ab, vec3 a, vec3 b)
{
	ab[0] = a[1] * b[2] - a[2] * b[1];
	ab[1] = a[2] * b[0] - a[0] * b[2];
	ab[2] = a[0] * b[1] - a[1] * b[0];

	return ab;
}

/* Leaf of crossprod(), moved after it. */
ADCP_DEV_INLINE double phasindihedral(vec3 a, vec3 b, vec3 c, double y, double x)
{
	vec3 ab, bc;
	double pcos, psin;

	crossprod(ab, a, b);
	crossprod(bc, b, c);

	pcos = dotprod(ab, bc);
	psin = dotprod(ab, c) * sqrt(square(b));

	return (y * pcos + x * psin) / sqrt(pcos * pcos + psin * psin);
}


/* Leaf of crossprod(), moved after it. */
ADCP_DEV_INLINE double cosdihedral(vec3 a, vec3 b, vec3 c)
{
	vec3 ab, bc;

	crossprod(ab, a, b);
	crossprod(bc, b, c);

	return cosine(ab, bc);
}


/* The angle between two vectors -- stress() is written in terms of it.  It is
   the first of the derived geometry that could move, because crossprod(),
   square() and dotprod() are already here.  Prototype stays in vec3.h, guarded
   under ADCP_DEVICE. */
ADCP_DEV_INLINE double angle(vec3 a, vec3 b)
{
	vec3 ab;

	crossprod(ab, a, b);

	return atan2(sqrt(square(ab)), dotprod(a, b));
}

/* The dihedral angle given by three vectors:
	dihedral = atan { [abc]|b| / ([ab][bc]) }
   Using atan2 saves CPU cycles and defines the proper quadrant.
   dihedral_4() is written in terms of it, and proline() calls that.  Prototype
   stays in vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double dihedral(vec3 a, vec3 b, vec3 c)
{
	vec3 ab, bc;
	double b1;

	crossprod(ab, a, b);
	crossprod(bc, b, c);
	b1 = sqrt(square(b));

	return atan2(dotprod(ab, c) * b1, dotprod(ab, bc));
}

/* The dihedral over four points: proline() calls it, and proline() is one of the
   terms energy2() sums.  subtract() (step 6) and dihedral() (step 11) are in the
   header, so it moves as written.  Prototype stays in vec3.h, guarded. */
ADCP_DEV_INLINE double dihedral_4(vec3 a0, vec3 a1, vec3 a2, vec3 a3)
{
	vec3 a, b, c;

	subtract(a, a1, a0);
	subtract(b, a2, a1);
	subtract(c, a3, a2);

	return dihedral(a, b, c);
}

/* The dihedral that ramabias() reads its phi and psi from.  It differs from
   dihedral_4() only in taking |b| as an argument instead of computing it -- the
   caller already has it -- which is what keeps the rama angles identical.
   Prototype stays in vec3.h, guarded under ADCP_DEVICE. */
ADCP_DEV_INLINE double dihedral_rama(vec3 a0, vec3 a1, vec3 a2, vec3 a3, double b1)
{
	vec3 a, b, c;

	subtract(a, a1, a0);
	subtract(b, a2, a1);
	subtract(c, a3, a2);

	vec3 ab, bc;

	crossprod(ab, a, b);
	crossprod(bc, b, c);

	return atan2(dotprod(ab, c) * b1, dotprod(ab, bc));
}

/* vec3 addition: global_energy() sums the chain's centre of mass with it, and
   scale() takes it the rest of the way.  Prototype stays in vec3.h, guarded
   under ADCP_DEVICE. */
ADCP_DEV_INLINE double *add(vec3 apb, vec3 a, vec3 b)
{
	apb[0] = a[0] + b[0];
	apb[1] = a[1] + b[1];
	apb[2] = a[2] + b[2];

	return apb;
}

/* vec3 scaling: global_energy() finishes its centre-of-mass sum with it, 1/3 per
   residue and then 1/(NAA-1).  Prototype stays in vec3.h, guarded under
   ADCP_DEVICE. */
ADCP_DEV_INLINE double *scale(vec3 qa, scalar q, vec3 a)
{
	qa[0] = q * a[0];
	qa[1] = q * a[1];
	qa[2] = q * a[2];

	return qa;
}

/* Distb(I, J) is the Go-map lookup, defined as a macro by energy.c (the only
   user there).  The device TU has no definition of its own, so the header
   carries it; the guard leaves energy.c's copy alone. */
#ifndef Distb
#define Distb(I, J) biasmap->distb[(I) * biasmap->NAA + (J)]
#endif

/* --- the aadict lookups, shared with the device --------------------- */

/* 1..26 for 'A'..'Z', -1 otherwise.  It was an inline helper inside aadict.c,
   and the whole side-chain property family (charge, hbond_donor, hbond_acceptor,
   sidechain_vdw_radius, sidechain_vdw_depth_sqrt) is keyed through it -- so it is
   the leaf that unblocks those.  aadict.h declares it, guarded. */
ADCP_DEV_INLINE int convert_to_index(char id)
{
	int ans = id - 'A' + 1;
	if (ans < 1 || ans > 26)
		return -1;
	return ans;
}

/* The charge of a residue's charged atom, keyed through convert_to_index().  The
   diagnostic on the error path is compiled out under ADCP_DEVICE, which is this
   header's convention for anything a device call cannot service. */
ADCP_DEV_INLINE double charge(char id, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		return sidechain_properties[i].charged_atom_charge;
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

/* The screened Coulomb term between two charged side chains: energy2() sums it
   when use_gamma_atoms is on.  distance() (step 3) and charge() (step 20) are in
   the header, so it moves as written.  Prototype stays in energy.h, guarded. */
ADCP_DEV_INLINE double electrostatic(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params)
{
	double q1, q2;
	double d2, dist;

	/* only for gamma atoms */
	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		/* return 0 if 0 or negative */
		if (mod_params->recip_dielectric_param <= 0.0)
			return 0.0;

		/* ignore if they are too close in the sequence */
		/* works for multi-chain proteins */
		if ((ADCP_IABS(a->num - b->num) < mod_params->electrostatic_min_separation) && (a->chainid == b->chainid))
			return 0.0;

		/* ignore if either is not charged */
		if (a->etc & ELECTROSTATIC && b->etc & ELECTROSTATIC) {
			q1 = charge(a->id, mod_params->sidechain_properties);
			q2 = charge(b->id, mod_params->sidechain_properties);
		} else {
			return 0.0;
		}

		/*Nik's unphysical force */
		/*if(q1 * q2 != 0){
		 d2 = distance(a->g,b->g);
	     dist = sqrt(d2);   
	     if(dist < 4.5) return -mod_params->recip_dielectric_param;
	     //if(dist > 5.5) return 0;
	     return -mod_params->recip_dielectric_param * q1 * q2 * (5.5 - dist); 
	   }*/

		/* only count if both are charged */
		if (q1 * q2 != 0) {
			d2   = distance(a->g, b->g);
			dist = sqrt(d2);
			if (dist < 1.0)
				dist = 1.0;
			if (mod_params->debye_length_param > 0.0) /* screening */ {
				return (q1 * q2) / dist * mod_params->recip_dielectric_param * exp(-dist / mod_params->debye_length_param);
			} else /* no screening */ {
				return (q1 * q2) / dist * mod_params->recip_dielectric_param;
			}
		}
	}

	return 0.0;
}

/* Whether the side-chain atom is an H-bond donor, keyed through
   convert_to_index().  hbond() and sidechain_hbond() ask it.  Prototype stays
   in aadict.h, guarded. */
ADCP_DEV_INLINE int hbond_donor(char id, int atom, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		if (sidechain_properties[i].hydrogen_bond_donor_atoms & atom) {
			return 1;
		} else {
			return 0;
		}
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0;
}

/* Whether the side-chain atom is an H-bond acceptor, keyed through
   convert_to_index().  hbond() asks it.  Prototype guarded in aadict.h. */
ADCP_DEV_INLINE int hbond_acceptor(char id, int atom, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		if (sidechain_properties[i].hydrogen_bond_acceptor_atoms & atom) {
			return 1;
		} else {
			return 0;
		}
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0;
}

/* The donor and acceptor radii from the sidechain_properties library, keyed the
   same way.  These two were missed when the rest of aadict.c's helpers moved:
   nothing noticed, because a host build links aadict.o and a device build only
   *compiled* the calls -- ptxas found them the first time a kernel reached the
   machinery ("Unresolved extern function '_Z29sidechain_hbond_donor_radiuscP20sidechain_properties_'"). */
ADCP_DEV_INLINE double sidechain_hbond_donor_radius(char id, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		return sidechain_properties[i].hydrogen_bond_donor_radius;
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

ADCP_DEV_INLINE double sidechain_hbond_acceptor_radius(char id, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		return sidechain_properties[i].hydrogen_bond_acceptor_radius;
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

/* The side chain's vdW radius, keyed through convert_to_index(): clash(),
   exclude() and exclude_neighbor() all ask it.  Prototype guarded in aadict.h. */
ADCP_DEV_INLINE double sidechain_vdw_radius(char id, int which_gamma, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		if (which_gamma == 1) {
			return sidechain_properties[i].sidechain_vdw_radius1;
		} else if (which_gamma == 2) {
			return sidechain_properties[i].sidechain_vdw_radius2;
		} else {
#ifndef ADCP_DEVICE
			fprintf(stderr, "Unknown value %d of which_gamma, must be 1 or 2.\n", which_gamma);
#endif
		}
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

/* The square root of the side chain's vdW depth, keyed through
   convert_to_index(): clash(), exclude() and exclude_neighbor() ask it.
   Prototype guarded in aadict.h. */
ADCP_DEV_INLINE double sidechain_vdw_depth_sqrt(char id, int which_gamma, sidechain_properties_ *sidechain_properties)
{
	int i;

	if ((i = convert_to_index(id)) != -1) {
		if (which_gamma == 1) {
			return sidechain_properties[i].sidechain_vdw_depth1_sqrt;
		} else if (which_gamma == 2) {
			return sidechain_properties[i].sidechain_vdw_depth2_sqrt;
		} else {
#ifndef ADCP_DEVICE
			fprintf(stderr, "Unknown value %d of which_gamma, must be 1 or 2.\n", which_gamma);
#endif
		}
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

/* Cosine of the a-b-c angle: sidechain_hbond() is written in terms of it.
   Prototype guarded in vec3.h. */
ADCP_DEV_INLINE double cosangle(vec3 a, vec3 b, vec3 c)
{
	vec3 ba;
	subtract(ba, a, b);
	vec3 bc;
	subtract(bc, c, b);
#ifndef ADCP_DEVICE
	return cosine(ba, bc);
#endif
}

/* H-bond donor helper: hbond() asks it per pair.  Its declaration in peptide.h is
   guarded by name, since that one omits the parameter names. */
ADCP_DEV_INLINE int hdonor(AA *a, AA *b, model_params *mod_params)
{
	vec3 oh;

	if (!((a->etc & H__) && (b->etc & O__)))
		return 0;

	subtract(oh, a->h, b->o);
	if (square(oh) < mod_params->hboh2) {
		vec3 hn;
		subtract(hn, a->n, a->h);
		if (cosine(oh, hn) > mod_params->hbohn) {
			vec3 co;
			subtract(co, b->o, b->c);
			if (cosine(co, oh) > mod_params->hbcoh) {
				return 1;
			}
		}
	}
	return 0;
}

/* H-bond strength helper: hbond() asks it per pair, beside hdonor().
   Declaration guarded in peptide.h. */
ADCP_DEV_INLINE double hstrength(vec3 N, vec3 H, vec3 O, vec3 C, model_params *mod_params)
{
	double ans = 1.0;
	vec3 oh;
	subtract(oh, H, O);
	vec3 hn;
	subtract(hn, N, H);
	vec3 co;
	subtract(co, O, C);
	double cos_oh_hn = cosine(oh, hn);
	if (cos_oh_hn < 0)
		return 0;
	double cos_co_oh = cosine(co, oh);
	if (cos_co_oh < 0)
		return 0;
	if (square(oh) > mod_params->hboh2)
		ans *= (mod_params->hboh2 / square(oh)) * (mod_params->hboh2 / square(oh));
	if (cos_oh_hn < mod_params->hbohn)
		ans *= (cos_oh_hn / mod_params->hbohn) * (cos_oh_hn / mod_params->hbohn) * (cos_oh_hn / mod_params->hbohn) * (cos_oh_hn / mod_params->hbohn);
	if (cos_co_oh < mod_params->hbcoh)
		ans *= (cos_co_oh / mod_params->hbcoh) * (cos_co_oh / mod_params->hbcoh) * (cos_co_oh / mod_params->hbcoh) * (cos_co_oh / mod_params->hbcoh);

	return ans;
}

/* The H-bond term between two residues: energy2() and energy2cyclic() sum it,
   and hdonor()/hstrength() (steps 27, 28) are in the header.  Declaration
   guarded in energy.h. */
ADCP_DEV_INLINE double hbond(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params)
{
	//return -hbs * (hdonor(a, b) + hdonor(b, a));

	double fact = 1.0;
	int i	    = a->num;
	int j	    = b->num;
	if (ADCP_IABS(i - j) == 4)
		fact = 1.0;
	else if (ADCP_IABS(i - j) == 3)
		fact = 1.0;
	else
		fact = 1.0;
	// Gary hack to put more internal Hbond with cyclic CYS-CYS
	if (mod_params->Sbond_strength != 0)
		fact = 1.0;

	//	if( Distb( i, i ) * Distb( j, j ) == 0) fact /= 3.0;
#ifndef ADCP_DEVICE
	//fprintf(stderr,"hbond %d %c",a->num,a->id);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," N: %g",a->n[0]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",a->n[1]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",a->n[2]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," H: %g",a->h[0]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",a->h[1]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",a->h[2]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," , %d %c",b->num,b->id);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," O: %g",b->o[0]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",b->o[1]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",b->o[2]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," C: %g",b->c[0]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g",b->c[1]);
#endif
#ifndef ADCP_DEVICE
	//fprintf(stderr," %g\n",b->c[2]);
#endif

	if (a->id == 'P') {
		if (b->id == 'P') // no a->H, no b->H
			return 0.0;
		else // no a->H
			return fact * -mod_params->hbs * hstrength(b->n, b->h, a->o, a->c, mod_params);
	} else {
		if (b->id == 'P') // no b->H
			return fact * -mod_params->hbs * hstrength(a->n, a->h, b->o, b->c, mod_params);
		else
			return fact * -mod_params->hbs * (hstrength(a->n, a->h, b->o, b->c, mod_params) + hstrength(b->n, b->h, a->o, a->c, mod_params));
	}
}

/* The contact-strength ramp sidechain_hbond() and hydrophobic() are written in
   terms of.  Declarations guarded: energy.h(1). */
ADCP_DEV_INLINE double linear_decay(double distance,	  /* distance of the 2 atoms */
			   double contact_cutoff, /* upto which sum of their contact radii */
			   //double strength, /* the maximum value taken below the cutoff */
			   double decay_width /* the width of the linear decay */)
{
	if (distance > contact_cutoff + decay_width)
		return 0.0;
	if (distance < contact_cutoff)
		return 1.0;
	return 1.0 - (distance - contact_cutoff) / decay_width;
}

/* The side-chain H-bond term: energy2() sums it when use_gamma_atoms is on.
   All nine of its leaves are in the header.  Declarations guarded: energy.h(1). */
ADCP_DEV_INLINE double sidechain_hbond(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params)
{
	double intensity;
	double erg = 0.0;
	double hbond_distance;
	double cos_goc_angle;

	/* only from i, i+X */
	/* works for multi-chain proteins */
	if ((ADCP_IABS(a->num - b->num) < mod_params->sidechain_hbond_min_separation) && (a->chainid == b->chainid))
		return 0.0;

	/* side chain donor - backbone acceptor */
	if (a->etc & G__ && b->etc & C__ && hbond_donor(a->id, G__, mod_params->sidechain_properties)) {
		// check G--C distance
		hbond_distance = sqrt(distance(a->g, b->c));
		if (hbond_distance < sidechain_hbond_donor_radius(a->id, mod_params->sidechain_properties) + BACKBONE_ACCEPTOR_RADIUS + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
			//fprintf(stderr,"%c%d %c%d G-C distance %g ,",a->id,a->num,b->id,b->num,hbond_distance);
#endif
			// check C--O--G angle
			cos_goc_angle = cosangle(a->g, b->o, b->c);
#ifndef ADCP_DEVICE
			//fprintf(stderr,"cos_goc_angle %g\n",cos_goc_angle);
#endif
			if (cos_goc_angle < mod_params->sidechain_hbond_angle_cutoff) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_donor_radius(a->id, mod_params->sidechain_properties) + BACKBONE_ACCEPTOR_RADIUS, mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//		      fprintf(stderr,"found hbond %c %d G__ >> %c %d C__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->c));
#endif
					erg += -mod_params->sidechain_hbond_strength_s2b * intensity;
				}
			}
		}
	}
	if (b->etc & G__ && a->etc & C__ && hbond_donor(b->id, G__, mod_params->sidechain_properties)) {
		// check G--C distance
		hbond_distance = sqrt(distance(b->g, a->c));
		if (hbond_distance < sidechain_hbond_donor_radius(b->id, mod_params->sidechain_properties) + BACKBONE_ACCEPTOR_RADIUS + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
			//fprintf(stderr,"%c%d %c%d G-C distance %g ,",a->id,a->num,b->id,b->num,hbond_distance);
#endif
			// check C--O--G angle
			cos_goc_angle = cosangle(b->g, a->o, a->c);
#ifndef ADCP_DEVICE
			//fprintf(stderr,"cos_goc_angle %g\n",cos_goc_angle);
#endif
			if (cos_goc_angle < mod_params->sidechain_hbond_angle_cutoff) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_donor_radius(b->id, mod_params->sidechain_properties) + BACKBONE_ACCEPTOR_RADIUS, mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//		      fprintf(stderr,"found hbond %c %d G__ >> %c %d C__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->c));
#endif
					erg += -mod_params->sidechain_hbond_strength_s2b * intensity;
				}
			}
		}
	}

	/* side chain acceptor - backbone donor */
	if (a->etc & G__ && b->etc & N__ && b->etc & H__ && hbond_acceptor(a->id, G__, mod_params->sidechain_properties)) {
		// check G--N distance
		hbond_distance = sqrt(distance(a->g, b->n));
#ifndef ADCP_DEVICE
		//fprintf(stderr,"check %c %d %c %d G-N distance %g (%g) %g \n",a->id,a->num,b->id,b->num,hbond_distance,sidechain_hbond_acceptor_radius(a->id,mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + sidechain_hbond_decay_width,sqrt(distance(a->g,b->h)));
#endif
		if (hbond_distance < sidechain_hbond_acceptor_radius(a->id, mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
			//fprintf(stderr,"found %c %d %c %d G-N distance %g (%g) %g \n",a->id,a->num,b->id,b->num,hbond_distance,sidechain_hbond_acceptor_radius(a->id,mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + sidechain_hbond_decay_width,sqrt(distance(a->g,b->h)));
#endif
			// check C--H--N angle
			cos_goc_angle = cosangle(a->g, b->h, b->n);
#ifndef ADCP_DEVICE
			//fprintf(stderr,"cos_ghn_angle %g\n",cos_goc_angle);
#endif
			if (cos_goc_angle < mod_params->sidechain_hbond_angle_cutoff) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_acceptor_radius(a->id, mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS, mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//		      fprintf(stderr,"found hbond %c %d G__ >> %c %d N__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->n));
#endif
					erg += -mod_params->sidechain_hbond_strength_b2s * intensity;
				}
			}
		}
	}
	if (b->etc & G__ && a->etc & N__ && a->etc & H__ && hbond_acceptor(b->id, G__, mod_params->sidechain_properties)) {
		// check G--N distance
		hbond_distance = sqrt(distance(b->g, a->n));
#ifndef ADCP_DEVICE
		//fprintf(stderr,"check %c %d %c %d G-N distance %g (%g) %g\n",b->id,b->num,a->id,a->num,hbond_distance,sidechain_hbond_acceptor_radius(b->id,mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + sidechain_hbond_decay_width,sqrt(distance(b->g,a->h)));
#endif
		if (hbond_distance < sidechain_hbond_acceptor_radius(b->id, mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
			//fprintf(stderr,"found %c %d %c %d G-N distance %g (%g) %g\n",b->id,b->num,a->id,a->num,hbond_distance,sidechain_hbond_acceptor_radius(b->id,mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS + sidechain_hbond_decay_width,sqrt(distance(b->g,a->h)));
#endif
			// check C--H--N angle
			cos_goc_angle = cosangle(b->g, a->h, a->n);
#ifndef ADCP_DEVICE
			//fprintf(stderr,"cos_ghn_angle %g\n",cos_goc_angle);
#endif
			if (cos_goc_angle < mod_params->sidechain_hbond_angle_cutoff) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_acceptor_radius(b->id, mod_params->sidechain_properties) + BACKBONE_DONOR_RADIUS, mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//		      fprintf(stderr,"found hbond %c %d G__ >> %c %d N__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->n));
#endif
					erg += -mod_params->sidechain_hbond_strength_b2s * intensity;
				}
			}
		}
	}

	/* side chain donor - side chain acceptor */
	if (a->etc & G__ && b->etc & G__) {
		if (hbond_donor(a->id, G__, mod_params->sidechain_properties) && hbond_acceptor(b->id, G__, mod_params->sidechain_properties)) {
			// check G-G' distance
			hbond_distance = sqrt(distance(a->g, b->g));
			if (hbond_distance < sidechain_hbond_donor_radius(a->id, mod_params->sidechain_properties) + sidechain_hbond_acceptor_radius(b->id, mod_params->sidechain_properties) + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
				//fprintf(stderr,"%c%d %c%d G-G distance %g ,",a->id,a->num,b->id,b->num,hbond_distance);
#endif
				// check B-G,G'-B' angle
				vec3 x, z;
				subtract(x, a->g, a->cb);
				subtract(z, b->g, b->cb);
#ifndef ADCP_DEVICE
				//fprintf(stderr,"cos_gbbg = %g, gb.bg = %g\n",cosine(x,z),dotprod(x,z));
#endif
				//		 if (cosine(x,z)<mod_params->sidechain_hbond_angle_cutoff) { // && dotprod(x,z)<0) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_donor_radius(a->id, mod_params->sidechain_properties) + sidechain_hbond_acceptor_radius(b->id, mod_params->sidechain_properties), mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//	         fprintf(stderr,"found hbond %c %d G__ >> %c %d G__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->g));
#endif
					erg += -mod_params->sidechain_hbond_strength_s2s * intensity;
				}
				//		 }
			}
		}
		if (hbond_donor(b->id, G__, mod_params->sidechain_properties) && hbond_acceptor(a->id, G__, mod_params->sidechain_properties)) {
			// check G-G' distance
			hbond_distance = sqrt(distance(a->g, b->g));
			if (hbond_distance < sidechain_hbond_donor_radius(b->id, mod_params->sidechain_properties) + sidechain_hbond_acceptor_radius(a->id, mod_params->sidechain_properties) + mod_params->sidechain_hbond_decay_width) {
#ifndef ADCP_DEVICE
				//fprintf(stderr,"%c%d %c%d G-G distance %g ,",a->id,a->num,b->id,b->num,hbond_distance);
#endif
				// check B-G,G'-B' angle
				vec3 x, z;
				subtract(x, a->g, a->cb);
				subtract(z, b->g, b->cb);
#ifndef ADCP_DEVICE
				//fprintf(stderr,"cos_gbbg = %g, gb.bg = %g\n",cosine(x,z),dotprod(x,z));
#endif
				//		 if (cosine(x,z)<mod_params->sidechain_hbond_angle_cutoff) { // && dotprod(x,z)<0) {
				if ((intensity = linear_decay(hbond_distance, sidechain_hbond_donor_radius(b->id, mod_params->sidechain_properties) + sidechain_hbond_acceptor_radius(a->id, mod_params->sidechain_properties), mod_params->sidechain_hbond_decay_width)) > 0.0) {
#ifndef ADCP_DEVICE
					//	         fprintf(stderr,"found hbond %c %d G__ >> %c %d G__ %g\n",a->id,a->num,b->id,b->num,distance(a->g,b->g));
#endif
					erg += -mod_params->sidechain_hbond_strength_s2s * intensity;
				}
				//		 }
			}
		}
	}
	return erg;
}

/* Leaf for hydrophobic(): moved with its siblings.  Declarations guarded:
   peptide.h(1). */
ADCP_DEV_INLINE int contact(AA *a, AA *b, model_params *mod_params)
{
	vec3 x, y;

	lincomb(x, 1. - mod_params->part, a->ca, mod_params->part, a->cb);
	lincomb(y, 1. - mod_params->part, b->ca, mod_params->part, b->cb);

	if (distance(x, y) > mod_params->touch2)
		return 0;

	if (-1.0 < mod_params->split && mod_params->split < 1.0) {
		subtract(x, a->cb, a->ca);
		subtract(y, b->cb, b->ca);

		if (cosine(x, y) < mod_params->split)
			return 0;
	}

	return 1;
}

/* Leaf for hydrophobic(): moved with its siblings.  Declarations guarded:
   energy.h(1). */
ADCP_DEV_INLINE double hydrophobic_low(double distance /* distance of the 2 atoms */,
			      double contact_cutoff /* sum of their contact radii */,
			      model_params *mod_params)
{
	if (distance > contact_cutoff + mod_params->hydrophobic_cutoff_range)
		return 0.0;
	if (distance < contact_cutoff)
		return 1.0;
#ifdef ADCP_HYDRO_GUARD
	/* With a zero cutoff range, a pair sitting exactly at the contact radius is
	   0/0 = NaN -- and one NaN poisons the whole energy matrix.  The continuous
	   limit as distance -> contact_cutoff from above is 0.  Build switch: the
	   control arm stays byte-identical to the baseline. */
	if (!(mod_params->hydrophobic_cutoff_range > 0.0))
		return 0.0;
#endif
	return (distance - contact_cutoff) / mod_params->hydrophobic_cutoff_range;
}

/* Leaf for hydrophobic(): moved with its siblings.  Declarations guarded:
   aadict.h(1). */
ADCP_DEV_INLINE double hydrophobic_contact_radius(char id, int atom, sidechain_properties_ *sidechain_properties)
{
	int i;
	if ((i = convert_to_index(id)) != -1) {
		if (atom == CB_) {
			return sidechain_properties[i].hydrophobic_contact_radius_CB;
		} else if (atom == G__) {
			return sidechain_properties[i].hydrophobic_contact_radius_G1;
		} else if (atom == G2_) {
			return sidechain_properties[i].hydrophobic_contact_radius_G2;
		} else {
#ifndef ADCP_DEVICE
			fprintf(stderr, "Unknown value %x of binary atom code, must be %x, %x or %x.\n", atom, CB_, G__, G2_);
#endif
		}
	}
#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0.0;
}

/* Leaf for hydrophobic(): moved with its siblings.  Declarations guarded:
   energy.h(1). */
ADCP_DEV_INLINE int hydrophobic_interaction_intensity(AA *a, AA *b, model_params *mod_params)
{
	/* works for multi-chain proteins */
	if ((ADCP_IABS(a->num - b->num) < mod_params->hydrophobic_min_separation) && (a->chainid == b->chainid))
		return 0;

	/* hydrophobic -- hydrophobic */
	if ((a->etc & HYDROPHOBIC) && (b->etc & HYDROPHOBIC))
		return 2;
	if ((a->etc & HYDROPHOBIC) && (b->etc & AMPHIPATHIC))
		return 1;
	if ((a->etc & AMPHIPATHIC) && (b->etc & HYDROPHOBIC))
		return 1;

	/* hydrophobic -- polar */
	/* this accounts for the fewer polar -- polar interactions */
	if (a->etc & HYDROPHOBIC)
		return -2;
	if (b->etc & HYDROPHOBIC)
		return -2;

	return 0;
}

/* The hydrophobic contact term: energy2() and energy2cyclic() sum it.  All six
   of its leaves are in the header.  Declarations guarded: energy.h(1). */
ADCP_DEV_INLINE double hydrophobic(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params)
{
	/* return 0 if 0 */
	if (mod_params->kauzmann_param == 0.0)
		return 0.0;

	int intensity;
	if ((intensity = hydrophobic_interaction_intensity(a, b, mod_params)) == 0)
		return 0.0;

	/* calc hydrophobic contact radii */
	double r_cb_a = 0, r_g_a = 0, r_g2_a = 0;
	double r_cb_b = 0, r_g_b = 0, r_g2_b = 0;
	if (a->etc & CB_)
		r_cb_a = hydrophobic_contact_radius(a->id, CB_, mod_params->sidechain_properties);
	if (a->etc & G__)
		r_g_a = hydrophobic_contact_radius(a->id, G__, mod_params->sidechain_properties);
	if (a->etc & G2_)
		r_g2_a = hydrophobic_contact_radius(a->id, G2_, mod_params->sidechain_properties);
	if (b->etc & CB_)
		r_cb_b = hydrophobic_contact_radius(b->id, CB_, mod_params->sidechain_properties);
	if (b->etc & G__)
		r_g_b = hydrophobic_contact_radius(b->id, G__, mod_params->sidechain_properties);
	if (b->etc & G2_)
		r_g2_b = hydrophobic_contact_radius(b->id, G2_, mod_params->sidechain_properties);

#ifdef ADCP_DEVICE
	/* A1 diagnosis: hydrophobic() returned NaN with the range guard in place, and
	   every input it has is either these sixteen atoms or the radii above.  The
	   sidechain atoms are rebuilt by gammalate/carbonate_* during the move and
	   are not covered by any other checkpoint.  Codes: a 1210+k, b 1220+k
	   (k = h n ca c o cb g g2); 1230 = the accumulated energy. */
	if (adcp_nan != NULL && *adcp_nan < 0) {
		const vec3 *av[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
		const vec3 *bv[8] = {&b->h, &b->n, &b->ca, &b->c, &b->o, &b->cb, &b->g, &b->g2};
		for (int k = 0; k < 8; k++) {
			if (!((*av[k])[0] == (*av[k])[0]) || !((*av[k])[1] == (*av[k])[1]) || !((*av[k])[2] == (*av[k])[2]))
				*adcp_nan = 1210 + k;
			if (!((*bv[k])[0] == (*bv[k])[0]) || !((*bv[k])[1] == (*bv[k])[1]) || !((*bv[k])[2] == (*bv[k])[2]))
				*adcp_nan = 1220 + k;
		}
		if (!(r_cb_a == r_cb_a)) *adcp_nan = 1240;
		if (!(r_g_a == r_g_a)) *adcp_nan = 1241;
		if (!(r_g2_a == r_g2_a)) *adcp_nan = 1242;
		if (!(r_cb_b == r_cb_b)) *adcp_nan = 1243;
		if (!(r_g_b == r_g_b)) *adcp_nan = 1244;
		if (!(r_g2_b == r_g2_b)) *adcp_nan = 1245;
	}
#endif

	double energy = 0;
	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		/* all side chain contributions */
		/* peptide should have been fixed by now, so no missing coordinates */
		if ((a->etc & CB_) && (b->etc & CB_) && r_cb_a > 0. && r_cb_b > 0.) { /* CB -- CB */
			energy += hydrophobic_low(sqrt(distance(a->cb, b->cb)), r_cb_a + r_cb_b, mod_params);
		}
		if ((a->etc & CB_) && (b->etc & G__) && r_cb_a > 0. && r_g_b > 0.) { /* CB -- G1 */
			energy += hydrophobic_low(sqrt(distance(a->cb, b->g)), r_cb_a + r_g_b, mod_params);
		}
		if ((a->etc & CB_) && (b->etc & G2_) && r_cb_a > 0. && r_g2_b > 0.) { /* CB -- G2 */
			energy += hydrophobic_low(sqrt(distance(a->cb, b->g2)), r_cb_a + r_g2_b, mod_params);
		}
		if ((a->etc & G__) && (b->etc & CB_) && r_g_a > 0. && r_cb_b > 0.) { /* G1 -- CB */
			energy += hydrophobic_low(sqrt(distance(a->g, b->cb)), r_g_a + r_cb_b, mod_params);
		}
		if ((a->etc & G__) && (b->etc & G__) && r_g_a > 0. && r_g_b > 0.) { /* G1 -- G1 */
			energy += hydrophobic_low(sqrt(distance(a->g, b->g)), r_g_a + r_g_b, mod_params);
		}
		if ((a->etc & G__) && (b->etc & G2_) && r_g_a > 0. && r_g2_b > 0.) { /* G1 -- G2 */
			energy += hydrophobic_low(sqrt(distance(a->g, b->g2)), r_g_a + r_g2_b, mod_params);
		}
		if ((a->etc & G2_) && (b->etc & CB_) && r_g2_a > 0. && r_cb_b > 0.) { /* G2 -- CB */
			energy += hydrophobic_low(sqrt(distance(a->g2, b->cb)), r_g2_a + r_cb_b, mod_params);
		}
		if ((a->etc & G2_) && (b->etc & G__) && r_g2_a > 0. && r_g_b > 0.) { /* G2 -- G1 */
			energy += hydrophobic_low(sqrt(distance(a->g2, b->g)), r_g2_a + r_g_b, mod_params);
		}
		if ((a->etc & G2_) && (b->etc & G2_) && r_g2_a > 0. && r_g2_b > 0.) { /* G2 -- G2 */
			energy += hydrophobic_low(sqrt(distance(a->g2, b->g2)), r_g2_a + r_g2_b, mod_params);
		}
#ifndef ADCP_DEVICE
		//fprintf(stderr,"%d %d %f ",a->num,b->num, energy);
#endif
		ADCP_CKPT_IF_NAN(1230, energy);
		return -mod_params->kauzmann_param * energy * (double)intensity;

	} else {
		/* OLD VERSION */
		if (contact(a, b, mod_params)) {
			return (-mod_params->kauzmann_param * ((double)intensity));
		} else {
			return 0.0;
		}
	}
}

ADCP_DEV_INLINE double calculateRMSD(Chain *chain, Chain *chain2)
{
	//return 3.5;
	double RMSD = 0;
	double dist = 0;
	for (int i = 1; i < chain->NAA; i++) {
		dist = (chain->aa[i].ca[0] - chain2->aa[i].ca[0]) * (chain->aa[i].ca[0] - chain2->aa[i].ca[0]);
		dist += (chain->aa[i].ca[1] - chain2->aa[i].ca[1]) * (chain->aa[i].ca[1] - chain2->aa[i].ca[1]);
		dist += (chain->aa[i].ca[2] - chain2->aa[i].ca[2]) * (chain->aa[i].ca[2] - chain2->aa[i].ca[2]);
		RMSD += dist;
	}
	return (RMSD / (chain->NAA - 1));
}

ADCP_DEV_INLINE double lowlevel_sbond(AA *a, AA *b, model_params *mod_params)
{
	double dis = sqrt(distance(a->g, b->g));
	double specific_strength;
	specific_strength = linear_decay(dis, mod_params->Sbond_distance, mod_params->Sbond_cutoff);
	if (specific_strength == 0.0)
		return 0.0;
	vec3 x, y, z;
	subtract(x, a->g, a->cb);
	subtract(y, b->g, a->g);
	subtract(z, b->cb, b->g);

	double ang1 = cosine(x, y);
	if (ang1 > 0.5 || ang1 < 0)
		return 0.0001;
	ang1 = cosine(y, z);
	if (ang1 > 0.5 || ang1 < 0)
		return 0.0001;

	double chi3 = -cosdihedral(x, y, z);
	if (fabs(chi3) > mod_params->Sbond_dihedral_cutoff)
		return 0.0001;
	//specific_strength = specific_strength - 2 * (fabs(chi3) - mod_params->Sbond_dihedral_cutoff);
	// we have an S-S bond
	// compensate for CB(a)-CG(b) interactions
	//double energy_comp = vdw(a->g, b->cb, mod_params->rs + mod_params->rcb) +
	//		       vdw(a->cb, b->g, mod_params->rs + mod_params->rcb);
	//return - specific_strength * mod_params->Sbond_strength - energy_comp;
	return -specific_strength * mod_params->Sbond_strength;
}

ADCP_DEV_INLINE double sbond_energy(int start, int end, Chain *chain, Chaint *chaint, Biasmap *biasmap, model_params *mod_params)
{
	if (mod_params->Sbond_strength == 0)
		return 0;
	/* Fixed buffers instead of malloc/realloc: the counts are bounded by the
	   chain length (one Cys residue contributes one entry), so MAX_SSBOND_RES
	   is an upper bound, not an assumption about the target.  Required for the
	   device build, where there is no allocator. */
	int cyslist[MAX_SSBOND_RES];
	int number_of_cys = 0;
	double ans	  = 0;
	int i, j;
	AA *a, *b;
	if (1) {
		for (i = 1; i < chain->NAA; i++) {
			/* clamped, not stopped: the device build has no stop(), and the
			   bound is unreachable for real chains (production is 7-26) */
			if (chain->aa[i].id == 'C' && number_of_cys < MAX_SSBOND_RES) {
				number_of_cys++;
				cyslist[number_of_cys - 1] = i;
			}
		}
		if (number_of_cys < 2) {
			mod_params->Sbond_strength = 0.0;
			return 0.0;
		}
	}

	vec3 cyspos[MAX_SSBOND_RES];
	for (i = 0; i < number_of_cys; i++) {
		if (cyslist[i] <= end && cyslist[i] >= start) {
			a = chaint->aat + cyslist[i];
		} else {
			a = chain->aa + cyslist[i];
		}
		cyspos[i][0] = a->g[0];
		cyspos[i][1] = a->g[1];
		cyspos[i][2] = a->g[2];
	}

	double cysdist[MAX_SSBOND_RES * MAX_SSBOND_RES];
	for (i = 0; i < number_of_cys; i++) {
		for (j = i + 1; j < number_of_cys; j++) {
			double temp		       = distance(cyspos[i], cyspos[j]);
			cysdist[i * number_of_cys + j] = cysdist[j * number_of_cys + i] = temp;
		}
	}

	for (i = 0; i < number_of_cys - 1; i++) {
		if (cyslist[i] <= end && cyslist[i] >= start) {
			a = chaint->aat + cyslist[i];
		} else {
			a = chain->aa + cyslist[i];
		}
		int done = 0;
		while (done == 0) {
			int nearestj   = -1;
			double nearest = (mod_params->Sbond_distance + mod_params->Sbond_cutoff) * (mod_params->Sbond_distance + mod_params->Sbond_cutoff);
			for (j = i + 1; j < number_of_cys; j++) {
				if (cysdist[i * number_of_cys + j] < nearest) {
					nearest	 = cysdist[i * number_of_cys + j];
					nearestj = j;
				}
			}
			if (nearestj == -1)
				done = 1;
			else {
				if (cyslist[nearestj] <= end && cyslist[nearestj] >= start) {
					b = chaint->aat + cyslist[nearestj];
				} else {
					b = chain->aa + cyslist[nearestj];
				}

				double temp = lowlevel_sbond(a, b, mod_params);

				if (temp != 0) {
					done = 1;
					ans += temp;
					int k;
					for (k = i + 1; k < number_of_cys; k++) {
						cysdist[k * number_of_cys + nearestj] = cysdist[nearestj * number_of_cys + k] = 1000;
					}

				} else {
					cysdist[i * number_of_cys + nearestj] = cysdist[nearestj * number_of_cys + i] = 1000;
				}
			}
		} //end while
	}


	return ans;

	/*
  double ans = 0;
  int i, j;
  struct AA *a, *b;
  for(i = 1; i < NAA; i++){
	if(aa[i].id != 'C') continue;
	if( i <= end && i >= start){
		 a = aat+i;
    }
    else a = aa+i;
    
	int number_of_Sbond_this_cys = 0;
	for(j = 1; j < NAA; j++){
	  if(aa[j].id != 'C' || (j == i )) continue; 	
	    if( j <= end && j >= start){
		 b = aat+j;
        }
        else b = aa+j;
	    double temp = lowlevel_sbond(a,b,mod_params);
	    if(temp != 0.0){
			number_of_Sbond_this_cys++;
	        ans += temp;
	    }
	}
	if(number_of_Sbond_this_cys > 1) ans+= 1000.0;
  } 
  
  
  return ans/2;*/
}

/* vec3 update apb = a + bb*b: secondary_radius_of_gyration() weights its
   centres of mass with it.  Prototype guarded in vec3.h. */
ADCP_DEV_INLINE double *fling(vec3 apb, vec3 a, double bb, vec3 b)
{
	apb[0] = a[0] + bb * b[0];
	apb[1] = a[1] + bb * b[1];
	apb[2] = a[2] + bb * b[2];

	return apb;
}

ADCP_DEV_INLINE double secondary_radius_of_gyration(int start, int end, Chain *chain, Chaint *chaint, Biasmap *biasmap, model_params *mod_params, int which_atom, int only_hydrophobic)
{
	//if(mod_params->srgy_param == 0.0) return 0;

	if (which_atom != CA_ && which_atom != CB_) {
#ifndef ADCP_DEVICE
		fprintf(stderr, "WARNING! Unknown request for which_atom %x, must be one of %x or %x.  Usin CA_ as default.\n", which_atom, CA_, CB_);
#endif
		which_atom = CA_;
	}

	double w = 0;
	vec3 ri, rc = {0.0, 0.0, 0.0};
	vec3 d = {0.0, 0.0, 0.0};

	vec3 s_com[MAX_RGY_RES];
	int weights[MAX_RGY_RES];
	int totalweight = 0;
	int state	= 0;
	int count	= -1;
	int state_count = 0;
	int i;

	for (i = 1; i < chain->NAA; i++) {
		if (Distb(i, i) == state && state != 0) {

			if ((only_hydrophobic && chain->aa[i].etc & HYDROPHOBIC) || !only_hydrophobic) {
				state_count++;
				if (i <= end && i >= start) {
					if (which_atom == CA_) {
						add(s_com[count], s_com[count], chaint->aat[i].ca);
					} else if (which_atom == CB_) {
						add(s_com[count], s_com[count], chaint->aat[i].cb);
					}
				} else {
					if (which_atom == CA_) {
						add(s_com[count], s_com[count], chain->aa[i].ca);
					} else if (which_atom == CB_) {
						add(s_com[count], s_com[count], chain->aa[i].cb);
					}
				}
			}

		} else if (Distb(i, i) != state) {

			if (state != 0) {
				scale(s_com[count], 1.0 / state_count, s_com[count]);
				weights[count] = 1;
				totalweight += 1;
			}

			if (Distb(i, i) != 0) {
				state_count = 1;
				count++;
				if (i <= end && i >= start)
					castvec(s_com[count], chaint->aat[i].ca);
				else
					castvec(s_com[count], chain->aa[i].ca);
			}

			state = Distb(i, i);
		}
	}
	if (state != 0) {
		scale(s_com[count], 1.0 / state_count, s_com[count]);
		weights[count] = 1;
		totalweight += 1;
	}

	if (count < 1) {
		return 0;
	}

	for (i = 0; i <= count; i++) {
		fling(rc, rc, weights[i], s_com[i]);
	}
	scale(rc, 1.0 / totalweight, rc);

	for (i = 0; i <= count; i++) {
		subtract(ri, s_com[i], rc);
		d[0] += weights[i] * ri[0] * ri[0];
		d[1] += weights[i] * ri[1] * ri[1];
		d[2] += weights[i] * ri[2] * ri[2];
	}

	scale(d, 1.0 / totalweight, d);
	w = sqrt(d[0] + d[1] + d[2]);

	return w;
}

ADCP_DEV_INLINE double external(AA *a, model_params *mod_params, vec3 molcom)
{
	/* only calculate for constrained amino acids */
	/* TODO: add constraint type other than 1 */
	if ((mod_params->external_potential_type != 1 && mod_params->external_potential_type != 3) || !(a->etc & CONSTRAINED))
		return 0.0;
	/* C-O-M or n, ca, c */
	//gridmap_initialise();
	vec3 com; /* N-Ca and Ca-C bonds */
	double erg = 0.0;
	double dr;

	add(com, a->ca, a->n);
	add(com, com, a->c);
	scale(com, 1.0 / 3.0, com);

	//fprintf(stderr, "calculating constraint on amino acid %d", a->num);
	/* constraining to the z axis using a harmonic potential
		E =	k * ( sqrt(x^2+y^2) - r0 )^2	if x^2+y^2 > r0^2,
			0				otherwise.  */
	if (mod_params->external_potential_type == 1) {
		//fprintf(stderr,"calculating constraint on amino acid %d", a->num);
		//fprintf(stderr, "calculating constraint on amino acid %g %g", com[0], com[1]);
		//fprintf(stderr," (etc: %x), %x\n",a->etc,(a->etc & CONSTRAINED));
		//Original CRANKITE
		double dr2 = com[0] * com[0] + com[1] * com[1]; //distance^2 from (0,0) in the (x,y) plane
		if (dr2 > mod_params->external_r0[0] * mod_params->external_r0[0]) {
			dr = sqrt(dr2) - mod_params->external_r0[0];
			erg += mod_params->external_k[0] * dr * dr;
		}

	} else if (mod_params->external_potential_type == 2) {
		stop("unimplemented type 2");
		if (mod_params->external_direction[0] == EXTERNAL_POSITIVE || mod_params->external_direction[0] == EXTERNAL_POSNEG) {
			dr = com[0] - mod_params->external_r0[0];
			if (dr > 0.0)
				erg += mod_params->external_k[0] * dr * dr;
		}
		if (mod_params->external_direction[0] == EXTERNAL_NEGATIVE || mod_params->external_direction[0] == EXTERNAL_POSNEG) {
			dr = com[0] + mod_params->external_r0[0];
			if (dr < 0)
				erg += mod_params->external_k[0] * dr * dr;
		}
		if (mod_params->external_direction[1] == EXTERNAL_POSITIVE || mod_params->external_direction[1] == EXTERNAL_POSNEG) {
			dr = com[1] - mod_params->external_r0[1];
			if (dr < 0)
				erg += mod_params->external_k[1] * dr * dr;
		}
		if (mod_params->external_direction[1] == EXTERNAL_NEGATIVE || mod_params->external_direction[1] == EXTERNAL_POSNEG) {
			dr = com[1] + mod_params->external_r0[1];
			if (dr < 0)
				erg += mod_params->external_k[1] * dr * dr;
		}
		if (mod_params->external_direction[2] == EXTERNAL_POSITIVE || mod_params->external_direction[2] == EXTERNAL_POSNEG) {
			dr = com[2] - mod_params->external_r0[2];
			if (dr < 0)
				erg += mod_params->external_k[2] * dr * dr;
		}
		if (mod_params->external_direction[2] == EXTERNAL_NEGATIVE || mod_params->external_direction[2] == EXTERNAL_POSNEG) {
			dr = com[2] + mod_params->external_r0[2];
			if (dr < 0)
				erg += mod_params->external_k[2] * dr * dr;
		}
		/* conical potential around the z axis.
		E =	k * ( sqrt(x^2+y^2) - r0 * (1 - (z-COM)/z_tip) )^2	if z/z_tip in [0,1] and x^2+y^2 > r0^2,
			0						otherwise.
	COM is the system centre-of-mass.  */
	} else if (mod_params->external_potential_type == 3) {
		//stop("unimplemented type 3");
		double zratio = (com[2] - molcom[2]) / mod_params->external_ztip;
		if (zratio < 0)
			zratio = 0; /* we are on the other side, cylindrical potential */
		if (zratio > 1)
			zratio = 1;
		double dr2 = com[0] * com[0] + com[1] * com[1]; //distance^2 from (0,0) in the (x,y) plane
		if (dr2 > (1.0 - zratio) * (1.0 - zratio) * mod_params->external_r0[0] * mod_params->external_r0[0]) {
			dr = sqrt(dr2) - (1.0 - zratio) * mod_params->external_r0[0];
			erg += mod_params->external_k[0] * dr * dr;
			//fprintf(stderr,"%d com=(%g,%g,%g) molcom=(%g,%g,%g) zratio=%g Ee=%g*%g^2=%g\n",
			//	a->num, com[0], com[1], com[2], molcom[0], molcom[1], molcom[2],
			//	zratio, mod_params->external_k[0], dr, mod_params->external_k[0] * dr * dr);
		}
	}
	//fprintf(stderr, "external energy2 %g \n", erg);
	return erg;
}

ADCP_DEV_INLINE double external2(AA *a, model_params *mod_params, vec3 molcom)
{
	/* only calculate for constrained amino acids */
	/* TODO: add constraint type other than 1 */
	if ((mod_params->external_potential_type2 != 1 && mod_params->external_potential_type2 != 3) || !(a->etc & CONSTRAINED2))
		return 0.0;

	/* C-O-M or n, ca, c */
	vec3 com; /* N-Ca and Ca-C bonds */
	double erg = 0.0;
	double dr;

	add(com, a->ca, a->n);
	add(com, com, a->c);
	scale(com, 1.0 / 3.0, com);

	if (mod_params->external_potential_type2 == 1) {
		//fprintf(stderr,"calculating constraint on amino acid %d", a->num);
		//fprintf(stderr," (etc: %x), %x\n",a->etc,(a->etc & CONSTRAINED));

		double dr2 = com[0] * com[0] + com[1] * com[1]; //distance^2 from (0,0) in the (x,y) plane
		if (dr2 > mod_params->external_r0[0] * mod_params->external_r0[0]) {
			dr = sqrt(dr2) - mod_params->external_r0[0];
			erg += mod_params->external_k[0] * dr * dr;
		}
		//		//x+
		//		dr = com[0] - mod_params->external_r02[0];
		//		if (dr > 0.0) erg += mod_params->external_k2[0] * dr * dr;
		//		//x-
		//		dr = com[0] + mod_params->external_r02[0];
		//		if (dr < 0.0) erg += mod_params->external_k2[0] * dr * dr;
		//		//y+
		//		dr = com[1] - mod_params->external_r02[1];
		//		if (dr > 0.0) erg += mod_params->external_k2[1] * dr * dr;
		//		//y-
		//		dr = com[1] + mod_params->external_r02[1];
		//		if (dr < 0.0) erg += mod_params->external_k2[1] * dr * dr;

	} else if (mod_params->external_potential_type2 == 2) {
		stop("unimplemented type 2");
		if (mod_params->external_direction2[0] == EXTERNAL_POSITIVE || mod_params->external_direction2[0] == EXTERNAL_POSNEG) {
			dr = com[0] - mod_params->external_r02[0];
			if (dr > 0.0)
				erg += mod_params->external_k2[0] * dr * dr;
		}
		if (mod_params->external_direction2[0] == EXTERNAL_NEGATIVE || mod_params->external_direction2[0] == EXTERNAL_POSNEG) {
			dr = com[0] + mod_params->external_r02[0];
			if (dr < 0)
				erg += mod_params->external_k2[0] * dr * dr;
		}
		if (mod_params->external_direction2[1] == EXTERNAL_POSITIVE || mod_params->external_direction2[1] == EXTERNAL_POSNEG) {
			dr = com[1] - mod_params->external_r02[1];
			if (dr < 0)
				erg += mod_params->external_k2[1] * dr * dr;
		}
		if (mod_params->external_direction2[1] == EXTERNAL_NEGATIVE || mod_params->external_direction2[1] == EXTERNAL_POSNEG) {
			dr = com[1] + mod_params->external_r02[1];
			if (dr < 0)
				erg += mod_params->external_k2[1] * dr * dr;
		}
		if (mod_params->external_direction2[2] == EXTERNAL_POSITIVE || mod_params->external_direction2[2] == EXTERNAL_POSNEG) {
			dr = com[2] - mod_params->external_r02[2];
			if (dr < 0)
				erg += mod_params->external_k2[2] * dr * dr;
		}
		if (mod_params->external_direction2[2] == EXTERNAL_NEGATIVE || mod_params->external_direction2[2] == EXTERNAL_POSNEG) {
			dr = com[2] + mod_params->external_r02[2];
			if (dr < 0)
				erg += mod_params->external_k2[2] * dr * dr;
		}
		/* conical potential around the z axis.
		E =	k * ( sqrt(x^2+y^2) - r0 * (1 - (z-COM)/z_tip) )^2	if z/z_tip in [0,1] and x^2+y^2 > r0^2,
			0						otherwise.
	COM is the system centre-of-mass.  */
	} else if (mod_params->external_potential_type2 == 3) {
		//stop("unimplemented type 3");
		double zratio = (com[2] - molcom[2]) / mod_params->external_ztip2;
		if (zratio < 0)
			zratio = 0; /* we are on the other side, cylindrical potential */
		if (zratio > 1)
			zratio = 1;
		double dr2 = com[0] * com[0] + com[1] * com[1]; //distance^2 from (0,0) in the (x,y) plane
		if (dr2 > (1.0 - zratio) * (1.0 - zratio) * mod_params->external_r02[0] * mod_params->external_r02[0]) {
			dr = sqrt(dr2) - (1.0 - zratio) * mod_params->external_r02[0];
			erg += mod_params->external_k2[0] * dr * dr;
		}
	}
	return erg;
}

ADCP_DEV_INLINE double global_energy(int start, int end, Chain *chain, Chaint *chaint, Biasmap *biasmap, model_params *mod_params)
{
	/* S-S bonds */
	double ans = sbond_energy(start, end, chain, chaint, biasmap, mod_params);

	/* secondary radius of gyration */
	if (mod_params->srgy_param != 0.0) {
		double r_gyr = secondary_radius_of_gyration(start, end, chain, chaint, biasmap, mod_params, CA_, 0);
		if (r_gyr >= mod_params->srgy_offset) {
			ans += mod_params->srgy_param * (r_gyr - mod_params->srgy_offset) * (r_gyr - mod_params->srgy_offset);
		}
	}

	/* hydrophobic secondary radius of gyration */
	if (mod_params->hphobic_srgy_param != 0.0) {
		double r_gyr = secondary_radius_of_gyration(start, end, chain, chaint, biasmap, mod_params, CB_, 1);
		if (r_gyr >= mod_params->hphobic_srgy_offset) {
			ans += mod_params->hphobic_srgy_param * (r_gyr - mod_params->hphobic_srgy_offset) * (r_gyr - mod_params->hphobic_srgy_offset);
		}
	}

	//fprintf(stderr, "calcuaaalating constraint on amino acidhaha1");
	/* external potentials (may depend on the molecule centre-of-mass) */
	vec3 mol_com;
	mol_com[0] = mol_com[1] = mol_com[2] = 0.0;
	for (int i = 1; i < chain->NAA; i++) {
		vec3 com;
		if (i <= end && i >= start) { /* changed peptide section */
			add(com, ((chaint->aat) + i)->ca, ((chaint->aat) + i)->n);
			add(com, com, ((chaint->aat) + i)->c);
		} else {
			add(com, ((chain->aa) + i)->ca, ((chain->aa) + i)->n);
			add(com, com, ((chain->aa) + i)->c);
		}
		scale(com, 1.0 / 3.0, com);
		add(mol_com, mol_com, com);
	}
	scale(mol_com, 1.0 / (double)(chain->NAA - 1), mol_com);
	double test_external = 0.0;
	for (int i = 1; i < chain->NAA; i++) {
		double ee;
		if (!chaint) {
			ee = external((chain->aa) + i, mod_params, mol_com);
			//chain->Erg(0, i) = ee;
			//fprintf(stderr,"external energy3 %g\n", ee);
		} else if (i <= end && i >= start) { /* changed peptide section */
			ee = external((chaint->aat) + i, mod_params, mol_com);
			//chaint->Ergt(0, i) = ee;
			//fprintf(stderr,"external energy3 %g\n", ee);
		} else {
			//ee = chain->Erg(0, i);
			//chaint->Ergt(0, i) = ee;
			ee = external((chain->aa) + i, mod_params, mol_com);
			//fprintf(stderr, "external energy4 %g\n", ee);
		}

		//ee = 10.0;
		ans += ee;
		test_external += ee;
		ans += external2(((chain->aa) + i), mod_params, mol_com);
	}

	return ans;
}

/* The two vdW potentials, selected once per caller.  vdw.c used to assign a
   function pointer (vdw_fn) and call through it at ~150 call sites; device
   code cannot call through a pointer, so the selection is a direct branch
   here and vdw.c defines vdw_fn as a macro over this.

   ADCP_DEV_INLINE, which is empty on the host -- so energy.c's single
   definition is unchanged and vdw.c still links against it -- and static inline
   in the device translation unit.  Without it the device object carries an
   external copy of both, and the link fails with "multiple definition of
   vdw_hard_cutoff" against energy.o: the device pass compiles this file for the
   host as well, and a plain definition here is a second one there. */
ADCP_DEV_INLINE double vdw_hard_cutoff(vec3 r1, vec3 r2, double Rmin, double depth, double vdw_rel_cutoff, double energy_shift, double clash_energy_at_hard_cutoff)
{
	double p = Rmin;
	double dis2, sqp;

	dis2 = distance(r1, r2);
	sqp  = 0.95 * p * p; // arbitrary adjustment

	//return (dis2 < sqp) ? 10.4 * sqp / dis2 : 0.0;

	//clash_energy_at_hard_cutoff = 6.5;
	return (dis2 < sqp) ? clash_energy_at_hard_cutoff * sqp / dis2 : 0.0;
}

/* Lennard-Jones potential:
   Energy contribution of vdW interaction
     E = max{ clash_energy_at_hard_cutoff ; 4 * depth * ( (Rmin/|r1-r2|)^12 - (Rmin/|r1-r2|)^6 ) },    if    dist2 < (0.4 * Rmin^2)
     E = depth * ( (Rmin/|r1-r2|)^12 - (Rmin/|r1-r2|)^6 ),    if    dist2 > (Rmin * vdw_rel_cutoff)^2
     E =  0.0 (RT)    otherwise
   r1: position of atom1
   r2: position of atom2
   Rmin: the minimum energy separation of the two atoms
   depth: the energy at the minimum energy separation, that is the depth of the potential well
   vdw_rel_cutoff: the cutoff of the potential is (Rmin * vdw_rel_cutoff)
   energy_shift: the energy at the cutoff, to be subtracted to have continuous a function */
ADCP_DEV_INLINE double vdw_lj(vec3 r1, vec3 r2, double Rmin, double depth, double vdw_rel_cutoff, double energy_shift, double clash_energy_at_hard_cutoff)
{
	double dis2, p6; // p12;
	int clashing = 0;
	dis2	     = distance(r1, r2);
	double Rmin2 = Rmin * Rmin;
#ifdef ADCP_VDW_GUARD
	/* Two atoms can end up exactly coincident -- the engine parks atoms at FAR
	   with the same multiplier, and a degenerate move puts them together -- and
	   Rmin can be 0 when a library radius cancels mod_params->ro.  Then
	   p6 = Rmin2/dis2 is 0/0 = NaN and every energy after it is NaN.  Measured:
	   the device reached it and 49 of 64 energy-matrix entries went NaN; the
	   host's trajectory does not.  Give the denominator a floor.  A build
	   switch, so the control arm stays byte-identical to the baseline. */
	if (!(dis2 > 0.0))
		dis2 = 1e-12;
	if (!(Rmin2 > 0.0))
		Rmin2 = 1e-12;
#endif
	// apply cutoff
	//fprintf(stderr,"vdw_rel_cutoff: %g",vdw_rel_cutoff);
	//fprintf(stderr,"Rmin2: %g",Rmin2);
	//fprintf(stderr,"vec3 atom1: %g",r1[0]);
	//fprintf(stderr," %g",r1[1]);
	//fprintf(stderr," %g",r1[2]);
	//fprintf(stderr,"vec3 atom2: %g",r2[0]);
	//fprintf(stderr," %g",r2[1]);
	//fprintf(stderr," %g",r2[2]);
	//fprintf(stderr," dis2: %g\n",dis2);
	if (dis2 > (vdw_rel_cutoff * vdw_rel_cutoff * Rmin2)) {
		//		fprintf(stderr,"return 0 dis2 %g\n",dis2);
		return 0.0;
		//	} else {
		//		fprintf(stderr,"return non0 dis2 %g\n",dis2);
	}
	// set a max energy at an inner cutoff
	if (dis2 < 0.4 * Rmin2) {
		// return clash value
		clashing = 1; //return clash_energy_at_hard_cutoff;
		dis2	 = 0.4 * Rmin2;
	}

	// calculate energy, with energy shifted to 0 at the cutoff
	p6 = Rmin2 / dis2;
	p6 *= (p6 * p6);

	double ans = depth * p6 * (p6 - 2.0) - energy_shift;
	if (clashing) {
		if (ans > clash_energy_at_hard_cutoff)
			return ans;
		else
			return clash_energy_at_hard_cutoff;
	} else {
		return ans;
	}
}

ADCP_DEV_INLINE double vdw_dispatch(int vdw_potential, vec3 r1, vec3 r2, double Rmin,
				    double depth, double vdw_rel_cutoff, double energy_shift,
				    double clash_energy_at_hard_cutoff)
{
	if (vdw_potential == HARD_CUTOFF_VDW_POTENTIAL)
		return vdw_hard_cutoff(r1, r2, Rmin, depth, vdw_rel_cutoff, energy_shift, clash_energy_at_hard_cutoff);
	return vdw_lj(r1, r2, Rmin, depth, vdw_rel_cutoff, energy_shift, clash_energy_at_hard_cutoff);
}

/* The vdW clash term, shared with the device.  It reached its potential
   through vdw_fn; the two live calls are direct now, which is what makes this
   body movable. */
ADCP_DEV_INLINE double clash(AA *a, model_params *mod_params)
{
	double erg = 0.0;
	double rg;
	double depth   = 0;
	double erg_tmp = 0.0;

	// vdw_potential is fixed for the whole run; the call sites go through
	// vdw_dispatch() (declared in vdw.h, defined in energy_device.h), which
	// branches directly -- device code cannot call through a pointer.
	const int vdw_pot = mod_params->vdw_potential;

	//	/* CB_ -- O__*/
	//	if (a->etc & CB_ && a->etc & O__ && mod_params->ro > 0.0 && mod_params->rcb > 0.0) {
	//		erg_tmp = vdw_fn(a->cb, a->o, mod_params->rcb + mod_params->ro,mod_params->vdw_depth_cb_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_o, mod_params->vdw_clash_energy_at_hard_cutoff);
	//		if (erg_tmp > 5.) fprintf(stderr,"Clash within residue %d CB_-O__.\n",a->num);
	//		erg += erg_tmp;
	//	}

	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		if (a->etc & G__) {
			if ((rg = sidechain_vdw_radius(a->id, 1, mod_params->sidechain_properties)) < 0.0) {
#ifndef ADCP_DEVICE
				fprintf(stderr, "Negative vdw radius for amino acid %c\n", a->id);
#endif
				//exit(EXIT_FAILURE);
			} else {
				/* G__ -- O__ */
				if (a->etc & O__ && mod_params->ro > 0.0) {
					depth	= sidechain_vdw_depth_sqrt(a->id, 1, mod_params->sidechain_properties) * mod_params->vdw_depth_o_sqrt;
					erg_tmp = vdw_dispatch(vdw_pot, a->g, a->o, rg + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
					//			if (erg_tmp > 5.) fprintf(stderr,"Clash within residue %d G__-O__.\n",a->num);
					erg += erg_tmp;
				}
				//		      /* G__ -- C__ */
				//		      if (a->etc & C__ && mod_params->rc > 0.0) {
				//			depth = sidechain_vdw_depth_sqrt(a->id,1,mod_params->sidechain_properties)*mod_params->vdw_depth_c_sqrt;
				//			erg_tmp = vdw_fn(a->g, a->c, rg + mod_params->rc,depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift*depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				//			if (erg_tmp > 5.) fprintf(stderr,"Clash within residue %d G__-C__.\n",a->num);
				//			erg += erg_tmp;
				//		      }
			}
		}
		if (a->etc & G2_) { /* I, V, T */
			if ((rg = sidechain_vdw_radius(a->id, 2, mod_params->sidechain_properties)) < 0.0) {
#ifndef ADCP_DEVICE
				fprintf(stderr, "Negative vdw radius for amino acid %c\n", a->id);
#endif
				//exit(EXIT_FAILURE);
			} else {
				/* G2_ -- O__ */
				if (a->etc & O__ && mod_params->ro > 0.0) {
					depth	= sidechain_vdw_depth_sqrt(a->id, 2, mod_params->sidechain_properties) * mod_params->vdw_depth_o_sqrt;
					erg_tmp = vdw_dispatch(vdw_pot, a->g2, a->o, rg + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
					//			if (erg_tmp > 5.) fprintf(stderr,"Clash within residue %d G2_-O__.\n",a->num);
					erg += erg_tmp;
				}
				//		      /* G2_ -- C__ */
				//		      if (a->etc & C__ && mod_params->rc > 0.0) {
				//			depth = sidechain_vdw_depth_sqrt(a->id,2,mod_params->sidechain_properties)*mod_params->vdw_depth_c_sqrt;
				//			erg_tmp = vdw_fn(a->g2, a->c, rg + mod_params->rc,depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift*depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				//			if (erg_tmp > 5.) fprintf(stderr,"Clash within residue %d G2_-C__.\n",a->num);
				//			erg += erg_tmp;
				//		      }
			}
		}
	}

	return erg;
}

ADCP_DEV_INLINE double HHvDW(AA *a, AA *b)
{
	//return 0.0;
	double HHradii	  = 2.6;
	double HHstrength = 0.1;
	if (a->id == 'P' || b->id == 'P')
		return 0.;
	double distHH = distance(a->h, b->h);
	if (distHH >= 9)
		return 0.;
	double p6  = (HHradii * HHradii / distHH) * (HHradii * HHradii / distHH) * (HHradii * HHradii / distHH);
	double erg = 0.;
	if (a->id != 'P' && b->id != 'P' && distHH < 9) {
		erg = 1 / sqrt(distHH) + HHstrength * (p6 * p6 - 2 * p6) - 0.2665;
		//fprintf(stderr, "close exN HH %g\n", erg);
	}
	return erg;
}

/* exclude(), shared with the device: its vdw_fn calls are direct now. */
ADCP_DEV_INLINE double exclude(AA *a, AA *b, double d2, model_params *mod_params)
{
	double erg = 0.0;
	double rg_a, rg2_a, rg_b, rg2_b;
	rg_a = rg2_a = rg_b = rg2_b = 0.0;
	double eps_g_a_sqrt, eps_g2_a_sqrt, eps_g_b_sqrt, eps_g2_b_sqrt;
	eps_g_a_sqrt = eps_g2_a_sqrt = eps_g_b_sqrt = eps_g2_b_sqrt = 0.0;
	double depth						    = 0;
	double vdw_erg						    = 0;
	const double backbone_constants[3]			    = {mod_params->vdw_backbone_cutoff, mod_params->vdw_backbone_cutoff, mod_params->vdw_backbone_cutoff};

	erg += HHvDW(a, b);

	// vdw_potential is fixed for the whole run; the call sites go through
	// vdw_dispatch() (declared in vdw.h, defined in energy_device.h), which
	// branches directly -- device code cannot call through a pointer.
	const int vdw_pot = mod_params->vdw_potential;

	/* Calculates the correct index for maxvdw_gamma_gamma 
     * note the other d2 > should be changed for maximum efficiency*/
	int index = (a->id - '@') * 26 + (b->id - '@') - 1;

	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		/* 1. check maximum interaction distance: this is the G-G case */
		if (d2 > (mod_params->vdw_gamma_gamma_cutoff)[index]) /* cg - cg */
			return erg;

		if (a->etc & G__) {
			if ((rg_a = sidechain_vdw_radius(a->id, 1, mod_params->sidechain_properties)) > 0.0)
				eps_g_a_sqrt = sidechain_vdw_depth_sqrt(a->id, 1, mod_params->sidechain_properties);
		}
		if (a->etc & G2_) {
			if ((rg2_a = sidechain_vdw_radius(a->id, 2, mod_params->sidechain_properties)) > 0.0)
				eps_g2_a_sqrt = sidechain_vdw_depth_sqrt(a->id, 2, mod_params->sidechain_properties);
		}
		if (b->etc & G__) {
			if ((rg_b = sidechain_vdw_radius(b->id, 1, mod_params->sidechain_properties)) > 0.0)
				eps_g_b_sqrt = sidechain_vdw_depth_sqrt(b->id, 1, mod_params->sidechain_properties);
		}
		if (b->etc & G2_) {
			if ((rg2_b = sidechain_vdw_radius(b->id, 2, mod_params->sidechain_properties)) > 0.0)
				eps_g2_b_sqrt = sidechain_vdw_depth_sqrt(b->id, 2, mod_params->sidechain_properties);
		}

		if (rg_a != 0.0) {
			/* Skip CYS--CYS gamma-gamma interactions (should really only miss when they are S-S bonded!, but let's try this for now) */
			if (rg_b != 0.0 && (a->id != 'C' || b->id != 'C')) { //&& (mod_params->Sbond_strength == 0 || a->id != 'C' || b->id != 'C' ))
				depth	= eps_g_a_sqrt * eps_g_b_sqrt;
				vdw_erg = vdw_dispatch(vdw_pot, a->g, b->g, rg_a + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				erg += vdw_erg;
			}
			if (rg2_b != 0.0) {
				depth	= eps_g_a_sqrt * eps_g2_b_sqrt;
				vdw_erg = vdw_dispatch(vdw_pot, a->g, b->g2, rg_a + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				erg += vdw_erg;
			}
		}
		if (rg2_a != 0.0) {
			if (rg_b != 0.0) {
				depth	= eps_g2_a_sqrt * eps_g_b_sqrt;
				vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->g, rg2_a + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				erg += vdw_erg;
			}
			if (rg2_b != 0.0) {
				depth	= eps_g2_a_sqrt * eps_g2_b_sqrt;
				vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->g2, rg2_a + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
				erg += vdw_erg;
			}
		}

		/* 2. check slightly closer: this is the G-nonG case */
		if (d2 > (mod_params->vdw_gamma_nongamma_cutoff)[index]) /* cg - o */
			return erg;

		if (rg_a != 0.0 && mod_params->ro > 0.0) {
			depth	= eps_g_a_sqrt * mod_params->vdw_depth_o_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g, b->o, rg_a + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_a != 0.0 && mod_params->ro > 0.0) {
			depth	= eps_g2_a_sqrt * mod_params->vdw_depth_o_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->o, rg2_a + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg_b != 0.0 && mod_params->ro > 0.0) {
			depth	= eps_g_b_sqrt * mod_params->vdw_depth_o_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g, a->o, rg_b + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_b != 0.0 && mod_params->ro > 0.0) {
			depth	= eps_g2_b_sqrt * mod_params->vdw_depth_o_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g2, a->o, rg2_b + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}

		//if (d2 > 94.79) /* cg - cb */
		//	return erg;

		/* Skip CYS--CYS beta-gamma interactions (should really only miss when they are S-S bonded!, but let's try this for now) */
		if (rg_a != 0.0 && mod_params->rcb > 0.0 && (a->id != 'C' || b->id != 'C') && b->id != 'G') {
			depth	= eps_g_a_sqrt * mod_params->vdw_depth_cb_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g, b->cb, rg_a + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_a != 0.0 && mod_params->rcb > 0.0 && b->id != 'G') {
			depth	= eps_g2_a_sqrt * mod_params->vdw_depth_cb_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->cb, rg2_a + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg_b != 0.0 && mod_params->rcb > 0.0 && (a->id != 'C' || b->id != 'C') && a->id != 'G') {
			depth	= eps_g_b_sqrt * mod_params->vdw_depth_cb_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g, a->cb, rg_b + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_b != 0.0 && mod_params->rcb > 0.0 && a->id != 'G') {
			depth	= eps_g2_b_sqrt * mod_params->vdw_depth_cb_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g2, a->cb, rg2_b + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}

		//if (d2 > 91.80) /* cg -- c */
		//	return erg;

		if (rg_a != 0.0 && mod_params->rc > 0.0) {
			depth	= eps_g_a_sqrt * mod_params->vdw_depth_c_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g, b->c, rg_a + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_a != 0.0 && mod_params->rc > 0.0) {
			depth	= eps_g2_a_sqrt * mod_params->vdw_depth_c_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->c, rg2_a + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg_b != 0.0 && mod_params->rc > 0.0) {
			depth	= eps_g_b_sqrt * mod_params->vdw_depth_c_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g, a->c, rg_b + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_b != 0.0 && mod_params->rc > 0.0) {
			depth	= eps_g2_b_sqrt * mod_params->vdw_depth_c_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g2, a->c, rg2_b + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}

		//if (d2 > 88.06) /* cg -- n */
		//	return erg;

		if (rg_a != 0.0 && mod_params->rn > 0.0) {
			depth	= eps_g_a_sqrt * mod_params->vdw_depth_n_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g, b->n, rg_a + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_a != 0.0 && mod_params->rn > 0.0) {
			depth	= eps_g2_a_sqrt * mod_params->vdw_depth_n_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->n, rg2_a + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg_b != 0.0 && mod_params->rn > 0.0) {
			depth	= eps_g_b_sqrt * mod_params->vdw_depth_n_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g, a->n, rg_b + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_b != 0.0 && mod_params->rn > 0.0) {
			depth	= eps_g2_b_sqrt * mod_params->vdw_depth_n_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g2, a->n, rg2_b + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}

		//if (d2 > 67.33) /* cg - ca */
		//	return erg;

		if (rg_a != 0.0 && mod_params->rca > 0.0) {
			depth	= eps_g_a_sqrt * mod_params->vdw_depth_ca_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g, b->ca, rg_a + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_a != 0.0 && mod_params->rca > 0.0) {
			depth	= eps_g2_a_sqrt * mod_params->vdw_depth_ca_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, a->g2, b->ca, rg2_a + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg_b != 0.0 && mod_params->rca > 0.0) {
			depth	= eps_g_b_sqrt * mod_params->vdw_depth_ca_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g, a->ca, rg_b + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
		if (rg2_b != 0.0 && mod_params->rca > 0.0) {
			depth	= eps_g2_b_sqrt * mod_params->vdw_depth_ca_sqrt;
			vdw_erg = vdw_dispatch(vdw_pot, b->g2, a->ca, rg2_b + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			erg += vdw_erg;
		}
	}

	/* 3. check even closer: this is the nonG-nonG case (CB-extended backbone) */
	if (d2 > backbone_constants[0]) /* o-o, farthest */
					/* 3.A  O-else */
		return erg;
	/* o - o, o - n, o - c */

	if (mod_params->ro > 0.0 && mod_params->ro > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->o, b->o, mod_params->ro + mod_params->ro, mod_params->vdw_depth_o_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_o_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	// only hard cutoff for N-O, the H-bond interactions will pull them in
	if (mod_params->ro > 0.0 && mod_params->rn > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->o, b->n, mod_params->ro + mod_params->rn, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rn > 0.0 && mod_params->ro > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->n, b->o, mod_params->rn + mod_params->ro, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->ro > 0.0 && mod_params->rc > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->o, b->c, mod_params->ro + mod_params->rc, mod_params->vdw_depth_c_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rc > 0.0 && mod_params->ro > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->c, b->o, mod_params->rc + mod_params->ro, mod_params->vdw_depth_c_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}

	if (d2 > backbone_constants[1])
		return erg;

	/* 3.B  any-any, within N-N, mostly N with others */
	/* n - n, n - c, c - c, o - cb, o - ca, n - cb, c - cb */
	if (mod_params->rn > 0.0 && mod_params->rn > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->n, b->n, mod_params->rn + mod_params->rn, mod_params->vdw_depth_n_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_n_n, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	// only hard cutoff for N-C, the H-bond interactions will pull them in
	if (mod_params->rn > 0.0 && mod_params->rc > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->n, b->c, mod_params->rn + mod_params->rc, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rc > 0.0 && mod_params->rn > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->c, b->n, mod_params->rc + mod_params->rn, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rc > 0.0 && mod_params->rc > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->c, b->c, mod_params->rc + mod_params->rc, mod_params->vdw_depth_c_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_c, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->ro > 0.0 && mod_params->rcb > 0.0 && b->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->o, b->cb, mod_params->ro + mod_params->rcb, mod_params->vdw_depth_cb_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rcb > 0.0 && mod_params->ro > 0.0 && a->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->cb, b->o, mod_params->rcb + mod_params->ro, mod_params->vdw_depth_cb_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->ro > 0.0 && mod_params->rca > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->o, b->ca, mod_params->ro + mod_params->rca, mod_params->vdw_depth_ca_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rca > 0.0 && mod_params->ro > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->ca, b->o, mod_params->rca + mod_params->ro, mod_params->vdw_depth_ca_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_o, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rn > 0.0 && mod_params->rcb > 0.0 && b->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->n, b->cb, mod_params->rn + mod_params->rcb, mod_params->vdw_depth_cb_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rcb > 0.0 && mod_params->rn > 0.0 && a->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->cb, b->n, mod_params->rcb + mod_params->rn, mod_params->vdw_depth_cb_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_n, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rc > 0.0 && mod_params->rcb > 0.0 && b->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->c, b->cb, mod_params->rc + mod_params->rcb, mod_params->vdw_depth_cb_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_c, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rcb > 0.0 && mod_params->rc > 0.0 && a->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->cb, b->c, mod_params->rcb + mod_params->rc, mod_params->vdw_depth_ca_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_ca, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}

	if (d2 > backbone_constants[2])
		return erg;

	/* 3.B  rest, within N-CA, mostly ca with all others */
	/* n - ca, c - ca, cb - ca, cb - cb, ca - ca */
	if (mod_params->rca > 0.0 && mod_params->rn > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->ca, b->n, mod_params->rca + mod_params->rn, mod_params->vdw_depth_ca_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_n, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rn > 0.0 && mod_params->rca > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->n, b->ca, mod_params->rn + mod_params->rca, mod_params->vdw_depth_ca_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_n, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rc > 0.0 && mod_params->rca > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->c, b->ca, mod_params->rc + mod_params->rca, mod_params->vdw_depth_ca_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_c, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rca > 0.0 && mod_params->rc > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->ca, b->c, mod_params->rca + mod_params->rc, mod_params->vdw_depth_ca_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_c, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rcb > 0.0 && mod_params->rcb > 0.0 && a->id != 'G' && b->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->cb, b->cb, mod_params->rcb + mod_params->rcb, mod_params->vdw_depth_cb_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rca > 0.0 && mod_params->rcb > 0.0 && b->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->ca, b->cb, mod_params->rca + mod_params->rcb, mod_params->vdw_depth_ca_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rcb > 0.0 && mod_params->rca > 0.0 && a->id != 'G') {
		vdw_erg = vdw_dispatch(vdw_pot, a->cb, b->ca, mod_params->rcb + mod_params->rca, mod_params->vdw_depth_ca_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}
	if (mod_params->rca > 0.0 && mod_params->rca > 0.0) {
		vdw_erg = vdw_dispatch(vdw_pot, a->ca, b->ca, mod_params->rca + mod_params->rca, mod_params->vdw_depth_ca_ca, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_ca, mod_params->vdw_clash_energy_at_hard_cutoff);
		erg += vdw_erg;
	}

	return erg;
}

/* exclude_neighbor(), shared with the device.  It is defined twice in vdw.c
   (the other copy is behind #ifdef LJ_NEIGHBOUR_HARD, which the tree never
   defines); the live one moves here, and the guard travels with it so the
   conditional build keeps exactly the definition it had. */
#ifndef LJ_NEIGHBOUR_HARD
ADCP_DEV_INLINE double exclude_neighbor(AA *a, AA *b, model_params *mod_params)
{
	double erg = 0.0;
	double rg_a, rg2_a, rg_b, rg2_b;
	rg_a = rg2_a = rg_b = rg2_b = 0.0;
	double eps_g_a_sqrt, eps_g2_a_sqrt, eps_g_b_sqrt, eps_g2_b_sqrt;
	eps_g_a_sqrt = eps_g2_a_sqrt = eps_g_b_sqrt = eps_g2_b_sqrt = 0.0;
	double depth						    = 0;

	// vdw_potential is fixed for the whole run; the call sites go through
	// vdw_dispatch() (declared in vdw.h, defined in energy_device.h), which
	// branches directly -- device code cannot call through a pointer.
	const int vdw_pot = mod_params->vdw_potential;

	erg += HHvDW(a, b);

	/* collect G__ and G2_ vdW parameters */
	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		if (a->etc & G__) {
			if ((rg_a = sidechain_vdw_radius(a->id, 1, mod_params->sidechain_properties)) > 0.0)
				eps_g_a_sqrt = sidechain_vdw_depth_sqrt(a->id, 1, mod_params->sidechain_properties);
		}
		if (a->etc & G2_) {
			if ((rg2_a = sidechain_vdw_radius(a->id, 2, mod_params->sidechain_properties)) > 0.0)
				eps_g2_a_sqrt = sidechain_vdw_depth_sqrt(a->id, 2, mod_params->sidechain_properties);
		}
		if (b->etc & G__) {
			if ((rg_b = sidechain_vdw_radius(b->id, 1, mod_params->sidechain_properties)) > 0.0)
				eps_g_b_sqrt = sidechain_vdw_depth_sqrt(b->id, 1, mod_params->sidechain_properties);
		}
		if (b->etc & G2_) {
			if ((rg2_b = sidechain_vdw_radius(b->id, 2, mod_params->sidechain_properties)) > 0.0)
				eps_g2_b_sqrt = sidechain_vdw_depth_sqrt(b->id, 2, mod_params->sidechain_properties);
		}
	}

	/* these should not be counted in, since 1-4 interactions */
	//	if (mod_params->rn > 0.0 && mod_params->rn > 0.0 && skip_14_vdw==0) erg += vdw_fn(a->n, b->n, mod_params->rn + mod_params->rn,mod_params->vdw_depth_n_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_n_n, mod_params->vdw_clash_energy_at_hard_cutoff);
	//	if (mod_params->rc > 0.0 && mod_params->rc > 0.0 && skip_14_vdw==0) erg += vdw_fn(a->c, b->c, mod_params->rc + mod_params->rc,mod_params->vdw_depth_c_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_c, mod_params->vdw_clash_energy_at_hard_cutoff);
	//	if (mod_params->rc > 0.0 && mod_params->rcb > 0.0 && skip_14_vdw==0) erg += vdw_fn(a->c, b->cb, mod_params->rc + mod_params->rcb,mod_params->vdw_depth_cb_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_c, mod_params->vdw_clash_energy_at_hard_cutoff);
	//	if (mod_params->rcb > 0.0 && mod_params->rn > 0.0 && skip_14_vdw==0) erg += vdw_fn(a->cb, b->n, mod_params->rcb + mod_params->rn,mod_params->vdw_depth_cb_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_n, mod_params->vdw_clash_energy_at_hard_cutoff);

	/* All distances will be counted in, since the LJ vdW potential is long ranged */
	//
	/* (a) C__ -- (b) O__ */
	if (mod_params->rc > 0.0 && mod_params->ro > 0.0)
		erg += vdw_dispatch(vdw_pot, a->c, b->o, mod_params->rc + mod_params->ro, mod_params->vdw_depth_c_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_o, mod_params->vdw_clash_energy_at_hard_cutoff);
	//
	/* (a) O__ -- (b) CB_ */
	if (mod_params->ro > 0.0 && mod_params->rcb > 0.0 && b->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->o, b->cb, mod_params->ro + mod_params->rcb, mod_params->vdw_depth_cb_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_o, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) O__ -- (b) C__ */
	if (mod_params->ro > 0.0 && mod_params->rc > 0.0)
		erg += vdw_dispatch(vdw_pot, a->o, b->c, mod_params->ro + mod_params->rc, mod_params->vdw_depth_c_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_c_o, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) O__ -- (b) O__ */
	if (mod_params->ro > 0.0 && mod_params->ro > 0.0)
		erg += vdw_dispatch(vdw_pot, a->o, b->o, mod_params->ro + mod_params->ro, mod_params->vdw_depth_o_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_o_o, mod_params->vdw_clash_energy_at_hard_cutoff);

	/* (a) CA_ -- (b) CB_ */
	if (mod_params->rca > 0.0 && mod_params->rcb > 0.0 && b->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->ca, b->cb, mod_params->rca + mod_params->rcb, mod_params->vdw_depth_ca_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) CA_ -- (b) C__ */
	if (mod_params->rca > 0.0 && mod_params->rc > 0.0)
		erg += vdw_dispatch(vdw_pot, a->ca, b->c, mod_params->rca + mod_params->rc, mod_params->vdw_depth_ca_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_c, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) CA_ -- (b) O__ */
	if (mod_params->rca > 0.0 && mod_params->ro > 0.0)
		erg += vdw_dispatch(vdw_pot, a->ca, b->o, mod_params->rca + mod_params->ro, mod_params->vdw_depth_ca_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_o, mod_params->vdw_clash_energy_at_hard_cutoff);

	/* (a) CB_ -- (b) CA_ */
	if (mod_params->rcb > 0.0 && mod_params->rca > 0.0 && a->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->cb, b->ca, mod_params->rcb + mod_params->rca, mod_params->vdw_depth_ca_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) CB_ -- (b) CB_ */
	if (mod_params->rcb > 0.0 && mod_params->rcb > 0.0 && a->id != 'G' && b->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->cb, b->cb, mod_params->rcb + mod_params->rcb, mod_params->vdw_depth_cb_cb, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_cb, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) CB_ -- (b) C__ */
	if (mod_params->rcb > 0.0 && mod_params->rc > 0.0 && a->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->cb, b->c, mod_params->rcb + mod_params->rc, mod_params->vdw_depth_cb_c, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_c, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) CB_ -- (b) O__ */
	if (mod_params->rcb > 0.0 && mod_params->ro > 0.0 && a->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->cb, b->o, mod_params->rcb + mod_params->ro, mod_params->vdw_depth_cb_o, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_o, mod_params->vdw_clash_energy_at_hard_cutoff);

	/* (a) N__ -- (b) CA_ */
	if (mod_params->rn > 0.0 && mod_params->rca > 0.0)
		erg += vdw_dispatch(vdw_pot, a->n, b->ca, mod_params->rn + mod_params->rca, mod_params->vdw_depth_ca_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_ca_n, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) N__ -- (b) CB_ */
	if (mod_params->rn > 0.0 && mod_params->rcb > 0.0 && b->id != 'G')
		erg += vdw_dispatch(vdw_pot, a->n, b->cb, mod_params->rn + mod_params->rcb, mod_params->vdw_depth_cb_n, mod_params->rel_vdw_cutoff, mod_params->vdw_Eshift_cb_n, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) N__ -- (b) C__ */
	if (mod_params->rn > 0.0 && mod_params->rc > 0.0)
		erg += vdw_dispatch(vdw_pot, a->n, b->c, mod_params->rn + mod_params->rc, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);
	/* (a) N__ -- (b) O__ */
	if (mod_params->rn > 0.0 && mod_params->ro > 0.0)
		erg += vdw_dispatch(vdw_pot, a->n, b->o, mod_params->rn + mod_params->ro, 0, mod_params->rel_vdw_cutoff, 0, mod_params->vdw_clash_energy_at_hard_cutoff);

	/* vdW contribution of gamma atoms */

	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		if (rg_b > 0.0) {
			/* (a) C__ -- (b) G__ */
			if (mod_params->rc > 0.0) {
				depth = eps_g_b_sqrt * mod_params->vdw_depth_c_sqrt;
				erg += vdw_dispatch(vdw_pot, a->c, b->g, mod_params->rc + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) O__ -- (b) G__ */
			if (mod_params->ro > 0.0) {
				depth = eps_g_b_sqrt * mod_params->vdw_depth_o_sqrt;
				erg += vdw_dispatch(vdw_pot, a->o, b->g, mod_params->ro + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) CA_ -- (b) G__ */
			if (mod_params->rca > 0.0) {
				depth = eps_g_b_sqrt * mod_params->vdw_depth_ca_sqrt;
				erg += vdw_dispatch(vdw_pot, a->ca, b->g, mod_params->rca + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) CB_ -- (b) G__ */
			if (rg_b != 0.0 && mod_params->rcb > 0.0 && a->id != 'G') {
				depth = eps_g_b_sqrt * mod_params->vdw_depth_cb_sqrt;
				erg += vdw_dispatch(vdw_pot, a->cb, b->g, mod_params->rcb + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) N__ -- (b) G__ */
			if (rg_b != 0.0 && mod_params->rn > 0.0) {
				depth = eps_g_b_sqrt * mod_params->vdw_depth_n_sqrt;
				erg += vdw_dispatch(vdw_pot, a->n, b->g, mod_params->rn + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
		}

		if (rg2_b > 0.0) {
			/* (a) C__ -- (b) G__ */
			if (rg2_b != 0.0 && mod_params->rc > 0.0) {
				depth = eps_g2_b_sqrt * mod_params->vdw_depth_c_sqrt;
				erg += vdw_dispatch(vdw_pot, a->c, b->g2, mod_params->rc + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) O__ -- (b) G__ */
			if (rg2_b != 0.0 && mod_params->ro > 0.0) {
				depth = eps_g2_b_sqrt * mod_params->vdw_depth_o_sqrt;
				erg += vdw_dispatch(vdw_pot, a->o, b->g2, mod_params->ro + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) CA_ -- (b) G__ */
			if (mod_params->rca > 0.0) {
				depth = eps_g2_b_sqrt * mod_params->vdw_depth_ca_sqrt;
				erg += vdw_dispatch(vdw_pot, a->ca, b->g2, mod_params->rca + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) CB_ -- (b) G__ */
			if (rg2_b != 0.0 && mod_params->rcb > 0.0 && a->id != 'G') {
				depth = eps_g2_b_sqrt * mod_params->vdw_depth_cb_sqrt;
				erg += vdw_dispatch(vdw_pot, a->cb, b->g2, mod_params->rcb + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) N__ -- (b) G__ */
			if (rg2_b != 0.0 && mod_params->rn > 0.0) {
				depth = eps_g2_b_sqrt * mod_params->vdw_depth_n_sqrt;
				erg += vdw_dispatch(vdw_pot, a->n, b->g2, mod_params->rn + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
		}

		if (rg_a != 0.0) {
			/* (a) G__ -- (b) CA_ */
			if (mod_params->rca > 0.0) {
				depth = eps_g_a_sqrt * mod_params->vdw_depth_ca_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->ca, rg_a + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) C__ */
			if (mod_params->rc > 0.0) {
				depth = eps_g_a_sqrt * mod_params->vdw_depth_c_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->c, rg_a + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) O__ */
			if (mod_params->ro > 0.0) {
				depth = eps_g_a_sqrt * mod_params->vdw_depth_o_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->o, rg_a + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) CB_ */
			if (mod_params->rcb > 0.0 && b->id != 'G') {
				depth = eps_g_a_sqrt * mod_params->vdw_depth_cb_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->cb, rg_a + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) N__ */
			if (mod_params->rn > 0.0) {
				depth = eps_g_a_sqrt * mod_params->vdw_depth_n_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->n, rg_a + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) G__ */
			if (rg_b != 0.0) {
				depth = eps_g_a_sqrt * eps_g_b_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->g, rg_a + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			if (rg2_b != 0.0) {
				depth = eps_g_a_sqrt * eps_g2_b_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g, b->g2, rg_a + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
		}

		if (rg2_a != 0.0) {
			/* (a) G__ -- (b) CA_ */
			if (mod_params->rca > 0.0) {
				depth = eps_g2_a_sqrt * mod_params->vdw_depth_ca_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->ca, rg2_a + mod_params->rca, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) C__ */
			if (mod_params->rc > 0.0) {
				depth = eps_g2_a_sqrt * mod_params->vdw_depth_c_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->c, rg2_a + mod_params->rc, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) O__ */
			if (mod_params->ro > 0.0) {
				depth = eps_g2_a_sqrt * mod_params->vdw_depth_o_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->o, rg2_a + mod_params->ro, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) CB_ */
			if (mod_params->rcb > 0.0 && b->id != 'G') {
				depth = eps_g2_a_sqrt * mod_params->vdw_depth_cb_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->cb, rg2_a + mod_params->rcb, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) N__ */
			if (mod_params->rn > 0.0) {
				depth = eps_g2_a_sqrt * mod_params->vdw_depth_n_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->n, rg2_a + mod_params->rn, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			/* (a) G__ -- (b) G__ */
			if (rg_b != 0.0) {
				depth = eps_g2_a_sqrt * eps_g_b_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->g, rg2_a + rg_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
			if (rg2_b != 0.0) {
				depth = eps_g2_a_sqrt * eps_g2_b_sqrt;
				erg += vdw_dispatch(vdw_pot, a->g2, b->g2, rg2_a + rg2_b, depth, mod_params->rel_vdw_cutoff, mod_params->vdw_shift * depth, mod_params->vdw_clash_energy_at_hard_cutoff);
			}
		}
	}

	return erg;
}

#endif

ADCP_DEV_INLINE double bias(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params, void *rng_owner)
{
	int i = a->num, j = b->num;
	double bb, dst2;
	double r = 0;

	double rs = 2.15;  /* rs */
	double bs = -0.25; /*kappa s */

	if (biasmap->distb == NULL) {
		stop("Contact matrix is not initialised.  Perhaps missing contact map?");
	}

	/* works for multi-chain proteins */
	switch (max(ADCP_IABS(i - j), 1000 * ADCP_IABS(a->chainid - b->chainid))) {
	case 0:
		return 0.0;
	case 1:
		if (Distb(i, j) < 0.) {
			bb = mod_params->bias_eta_beta; /* beta-strand twist */ /* eta_beta */
		} else {
			bb = mod_params->bias_eta_alpha; /* alpha-helix twist */ /* eta_alpha */
		}
		break;
	case 3:
		if (Distb(i, j) < 0) {
			/*Cys bond */
			bb = bs;
			r  = rs;
		} else if (Distb(i, i) > 0. && Distb(j, j) > 0.) {
			bb = mod_params->bias_kappa_alpha_3; /* alpha-helix elasticity */ /* kappa_alpha */
			r  = mod_params->bias_r_alpha;
		} else {
			if (adcp_rand(rng_owner) < Distb(i, j) * RAND_MAX) {
				bb = mod_params->bias_kappa_beta; /* kappa_beta */
			} else {
				bb = 0;
			}
			r = mod_params->bias_r_beta;
		}
		break;
	case 4:
		if (Distb(i, j) < 0) {
			/*Cys bond */
			bb = bs;
			r  = rs;
		} else if (Distb(i, i) > 0. && Distb(j, j) > 0.) {
			bb = mod_params->bias_kappa_alpha_4; /* alpha-helix elasticity */ /* kappa_alpha */
			r  = mod_params->bias_r_alpha;
		} else {
			if (adcp_rand(rng_owner) < Distb(i, j) * RAND_MAX) {
				bb = mod_params->bias_kappa_beta; /* kappa_beta */
			} else {
				bb = 0;
			}
			r = mod_params->bias_r_beta;
		}
		break;
	default:
		if (Distb(i, j) < 0) {
			/*Cys bond */
			bb = bs;
			r  = rs;
		} else {
			bb = mod_params->bias_kappa_beta; /* beta-sheet elasticity */ /* kappa_beta */
			r  = mod_params->bias_r_beta;
		}
	}

	/* works for multi-chain proteins */
	if (max(ADCP_IABS(i - j), 1000 * ADCP_IABS(a->chainid - b->chainid)) > 1) {
		vec3 x, y;
		lincomb(x, 1. - mod_params->prt, a->ca, mod_params->prt, a->cb);
		lincomb(y, 1. - mod_params->prt, b->ca, mod_params->prt, b->cb);
		dst2 = distance(x, y);
		dst2 = dst2 - 2 * sqrt(dst2) * r + r * r;

	} else { /* neighbouring amino acids */
		vec3 x, y, z;
		if (i > j) { /* reorder */
			AA *temp;
			temp = a;
			a    = b;
			b    = temp;
		}

		/* either baab or naac pseudo-dihedral is suitable */
		subtract(x, a->ca, a->n);
		subtract(y, b->ca, a->ca);
		subtract(z, b->c, b->ca);
		//set helix eta alpha phase shift
		if (Distb(i, j) > 0.)
			dst2 = -phasindihedral(x, y, z, 0.13917, 0.99);
		else
			dst2 = -cosdihedral(x, y, z);
		//dst2 = -phasindihedral(x,y,z, 0.985,0.174); //strand
	}

	return Distb(i, j) * bb * dst2;
}

ADCP_DEV_INLINE void carbonate_f(AA *a, AA *b, triplet x)
{
	if (a->etc & CIS) {
		fling(a->ca, b->ca, ca_[1], x[1]);
		fling(a->ca, a->ca, ca_[2], x[2]);
	} else
		fling(a->ca, b->ca, caca, x[2]);
}

ADCP_DEV_INLINE void carbonate_b(AA *a, AA *b, triplet x)
{
	if (b->etc & CIS) {
		fling(a->ca, b->ca, -ca_[1], x[1]);
		fling(a->ca, a->ca, -ca_[2], x[2]);
	} else
		fling(a->ca, b->ca, -caca, x[2]);
}

ADCP_DEV_INLINE void vectortriplet(vec3 x, vec3 y, triplet t)
{
	x[0] = y[0] * t[0][0] + y[1] * t[1][0] + y[2] * t[2][0];
	x[1] = y[0] * t[0][1] + y[1] * t[1][1] + y[2] * t[2][1];
	x[2] = y[0] * t[0][2] + y[1] * t[1][2] + y[2] * t[2][2];
}

ADCP_DEV_INLINE double normalize(vec3 a)
{
	double inva, len2;

	len2 = square(a);
#ifdef ADCP_AXIS_GUARD
	/* A rotation axis of zero length -- two CA atoms that coincide, which a
	   crankshaft move can produce once the trajectory has moved -- makes
	   inva = 1/0 = inf and scale() writes inf*0 = NaN into the axis, so the
	   rotation matrix and every energy after it are NaN.  The engine has no
	   guard; the host happens not to reach it, the device does.  Pick an
	   arbitrary axis instead of a NaN one.  A build switch: the control arm of
	   the Track-B licence stays byte-identical to the baseline. */
	if (!(len2 > 0.0)) {
		a[0] = 1.0;
		a[1] = 0.0;
		a[2] = 0.0;
		return 1.0;
	}
#endif
	inva = 1.0 / sqrt(len2);
	scale(a, inva, a);

	return inva;
}

ADCP_DEV_INLINE double *branch(vec3 zz, vec3 can, vec3 cac, int levo)
{
	double p, q;
	vec3 xy;

	/* normalize bond vectors */
	scale(can, ican, can);
	scale(cac, icac, cac);

	add(zz, can, cac);
	crossprod(xy, can, cac);
	q = dotprod(can, cac);

	/* -CA- angles are flexible synchronous scissors */
	p = -.54835422911833237471;
	q = .56844147803928796138 - .75614562856111715263 * q;

	/* levo-dextro isomerism alters one sign */
	if (!levo)
		q = -q;

	lincomb(zz, p * cacb, zz, q * cacb, xy);

	return zz;
}

/* --- the energy graph, shared with the device ----------------------- */

/* Bending energy contribution (internal stress):
	E = 150 (RT) * ( angle(n,ca,c) - arccos(-1/3) )^2
#ifndef ADCP_DEVICE
   The first half of energy1();
#endif subtract() (step 6) and angle() (step 10) are in
   the header, so it moves as written.  Prototype stays in energy.h, guarded
   under ADCP_DEVICE. */
ADCP_DEV_INLINE double stress(AA *a, model_params *mod_params)
{
	vec3 nca, cac; /* N-Ca and Ca-C bonds */
	double beta, erg = 0.0;

	/* A1 diagnosis: stress() returned NaN on the device and it is four lines
	   long, so say which input was not finite.  Params first, so a coordinate
	   overwrites them. */
	ADCP_CKPT_IF_NAN(1163, mod_params->stress_angle);
	ADCP_CKPT_IF_NAN(1164, mod_params->stress_k);
	ADCP_CKPT_IF_NAN(1165, a->n[0]);
	ADCP_CKPT_IF_NAN(1166, a->ca[0]);
	ADCP_CKPT_IF_NAN(1167, a->c[0]);

	subtract(nca, a->ca, a->n);
	subtract(cac, a->c, a->ca);

	/* ground-state angle is 180 - 111 = 69 (EH2001) */
	beta = angle(nca, cac) - mod_params->stress_angle; //1.20427718387608740808;
	ADCP_CKPT_IF_NAN(1168, beta);
	erg += mod_params->stress_k * beta * beta;	   /* softer than Engh and Huber (2001) */
	ADCP_CKPT_IF_NAN(1169, erg);
	//if (a->id == 1) erg = erg * 200;
	return erg;
}

/* Leaf of stress(), moved after it. */
ADCP_DEV_INLINE double energy1(AA *a, model_params *mod_params)
{
	double retval = 0.0;

	/* internal potential */
	{
		/* Split, so a NaN says which half produced it (A1 diagnosis).  The sum
		   is the same expression, and both are pure. */
		double s1 = stress(a, mod_params);
		double c1;
		ADCP_CKPT_IF_NAN(1161, s1);
		c1 = clash(a, mod_params);
		ADCP_CKPT_IF_NAN(1162, c1);
		retval += s1 + c1;
	}

	//MOVED TO GLOBAL_ENERGY
	///* external potential */
	//retval += external(a, mod_params);
	//retval += external2(a, mod_params);

	return retval;
}


/* The rama probability as an energy.  It reads g_map.alaprob/glyprob/ramaprob,
   which energy.h already redirects to g_map_dev under ADCP_DEVICE, and the two
   dihedrals come from dihedral_rama() (step 13) -- so the body moves as written.
   Prototype stays in energy.h, guarded. */
ADCP_DEV_INLINE double ramabias(AA *prevaa, AA *a, AA *nextaa)
{
	//return 0.0;
	double phi = 0.0, psi = 0.0;
	double energy = 0.0;
	int segphi    = 0;
	int segpsi    = 0;

	phi = dihedral_rama(prevaa->c, a->n, a->ca, a->c, 1.46);
	psi = dihedral_rama(a->n, a->ca, a->c, nextaa->n, 1.53);

	//double anglephi = phi * M_180_PI;
	//double anglepsi = psi * M_180_PI;
	//int sig = (anglephi>0)? 1:-1;
	//int segphi = 2 * int(anglephi/2)+sig;
	//sig = (anglepsi>0)? 1:-1;
	//int segpsi = 2 * int(anglepsi/2)+sig;

	segphi = (int)((phi + M_PI) / (2 * M_PI_180));
	segpsi = (int)((psi + M_PI) / (2 * M_PI_180));

#ifdef ADCP_RAMA_CLAMP
	/* ramaprob_initialise() allocates 180 x 180 = 32400 doubles, but segphi and
	   segpsi are each computed in [0, 180], so ind reaches 32580 -- 181 doubles
	   past the end.  On the host that reads heap (measured: it does not happen in
	   300 steps of the check case, but the pools run 1e6); on the device it reads
	   past the device table, the energies go NaN and the kernel dies on its
	   first move.  Clamping the two bins to the table is the well-defined reading
	   of a dihedral at exactly +-pi.
	   A build switch on purpose: the control arm of the Track-B licence must stay
	   byte-identical to the stored baseline, and this changes the host too. */
	if (segphi < 0)
		segphi = 0;
	else if (segphi > 179)
		segphi = 179;
	if (segpsi < 0)
		segpsi = 0;
	else if (segpsi > 179)
		segpsi = 179;
#endif

	int ind = segphi * 180 + segpsi;

	/* A1 diagnosis.  The table is 32400 doubles (ramaprob_initialise); segphi
	   and segpsi are each in [0,180] when the dihedrals are in [-pi,pi], so
	   ind can reach 32580 -- 181 doubles past the end.  The host reads heap
	   there and gets a finite number; a device read gets whatever is mapped. */
	ADCP_CKPT_IF_NAN(1171, phi);
	ADCP_CKPT_IF_NAN(1172, psi);
	if (ind < 0 || ind >= 32400) {
		ADCP_CKPT(1173);
#ifndef ADCP_DEVICE
		/* Same count on the host: is the golden itself reading past the table? */
		adcp_rama_oob++;
		if (adcp_rama_oob == 1)
			fprintf(stderr, "A1 diag: rama index out of range, ind %d (segphi %d segpsi %d)\n",
				ind, segphi, segpsi);
#endif
	}

	switch (a->id) {
	case 'A':
		energy = g_map.alaprob[ind];
		break;
	case 'G':
		energy = g_map.glyprob[ind];
		break;
	default:
		energy = g_map.ramaprob[ind];
		break;
	}
	ADCP_CKPT_IF_NAN(1174, energy);

	//fprintf(stderr,"aaa num %d id %c ind %d energy %g segphi %d segpsi %d phi %g psi %g \n",a->num, a->id, ind, -energy, segphi, segpsi, anglephi, anglepsi);
	//energy = energy < -3.91 ? energy + 3.91 : 0.0;
	return -energy; // RT * 0.59219 = kcal/mol
}

/* Proline's phi restraint: energy2() adds it in the seqdist == 1 and == -1
   cases.  dihedral_4() (step 12) is in the header, so the body moves as written.
   Prototype stays in energy.h, guarded. */
ADCP_DEV_INLINE double proline(AA *a, AA *b)
{
	double phi;

	if (b->id != 'P')
		return 0.0;

	phi = dihedral_4(a->c, b->n, b->ca, b->c) + M_PI_3;

	return 30. * phi * phi; /* RMSD by Ho et al. (2004) */
}

/* Leaf of proline(), moved after it. */
ADCP_DEV_INLINE double energy2(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params, void *rng_owner)
{
	double d2, retval = 0.0;

	/* Go-type bias potential */

	if (biasmap->distb && Distb(a->num, b->num) != 0.0)
		retval += bias(biasmap, a, b, mod_params, rng_owner);
		ADCP_CKPT_IF_NAN(1201, retval);
	//fprintf(stderr,"e21 %g\n",retval);

	retval += hydrophobic(biasmap, a, b, mod_params);
		ADCP_CKPT_IF_NAN(1202, retval);
	//fprintf(stderr,"e22 %d %d %g\n",a->num,b->num,hydrophobic(biasmap,a,b, mod_params));
	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		retval += electrostatic(biasmap, a, b, mod_params);
		ADCP_CKPT_IF_NAN(1203, retval);
		//if (electrostatic(biasmap,a,b, mod_params)>0.02) {
		//	fprintf(stderr,"e23 %d %d %g\n",a->num,b->num,electrostatic(biasmap,a,b, mod_params));
		//}
		retval += sidechain_hbond(biasmap, a, b, mod_params);
		ADCP_CKPT_IF_NAN(1204, retval);
		//fprintf(stderr,"e24 %g\n",retval);
	}

	int seqdist;
	if (a->chainid == b->chainid)
		seqdist = b->num - a->num;
	else
		seqdist = 1000 * ADCP_IABS(b->chainid - a->chainid);

	switch (seqdist) {
	case 1:
		retval += exclude_neighbor(a, b, mod_params) + hbond(biasmap, a, b, mod_params) + proline(a, b);
		ADCP_CKPT_IF_NAN(1205, retval);
		//fprintf(stderr,"e25a %d %d %g\n",a->num,b->num,hbond(biasmap,a, b, mod_params));
		//fprintf(stderr,"e25a %g\n",retval);
		break;
	case -1:
		retval += exclude_neighbor(b, a, mod_params) + hbond(biasmap, b, a, mod_params) + proline(b, a);
		ADCP_CKPT_IF_NAN(1206, retval);
		//fprintf(stderr,"e25b %d %d %g\n",a->num,b->num,hbond(biasmap,a, b, mod_params));
		//fprintf(stderr,"e25b %g\n",retval);
		break;
	default:
		d2 = distance(a->ca, b->ca);
		if (d2 < mod_params->vdw_extended_cutoff) {
			retval += exclude(a, b, d2, mod_params);
		ADCP_CKPT_IF_NAN(1207, retval);
			if (d2 < hbond_cutoff) {
				retval += hbond(biasmap, a, b, mod_params);
		ADCP_CKPT_IF_NAN(1208, retval);
				//fprintf(stderr,"e25c %d %d %g\n",a->num,b->num,hbond(biasmap,a, b, mod_params));
			}
		}
		break;
	}

	return retval;
}

/* Leaf of energy2(), moved after it. */
ADCP_DEV_INLINE double energy2cyclic(Biasmap *biasmap, AA *a, AA *b, model_params *mod_params, void *rng_owner)
{
	double d2, retval = 0.0;

	/* Go-type bias potential */

	if (biasmap->distb && Distb(a->num, b->num) != 0.0)
		retval += bias(biasmap, a, b, mod_params, rng_owner);
	//fprintf(stderr,"e21 %g\n",retval);

	retval += hydrophobic(biasmap, a, b, mod_params);
	//fprintf(stderr,"e22 %d %d %g\n",a->num,b->num,hydrophobic(biasmap,a,b, mod_params));
	if (mod_params->use_gamma_atoms != NO_GAMMA) {
		retval += electrostatic(biasmap, a, b, mod_params);
		//if (electrostatic(biasmap,a,b, mod_params)>0.02) {
		//	fprintf(stderr,"e23 %d %d %g\n",a->num,b->num,electrostatic(biasmap,a,b, mod_params));
		//}
		retval += sidechain_hbond(biasmap, a, b, mod_params);
		//fprintf(stderr,"e24 %g\n",retval);
	}

	retval += exclude_neighbor(b, a, mod_params) + hbond(biasmap, b, a, mod_params) + proline(b, a);

	return retval;
}



/* cyclic_energy() is the first of the graph the move machinery walks.  It is a
   leaf of that graph: its only call is distance(), defined just above, and it
   needs nothing the device cannot do.  The prototype stays in energy.h, guarded
   there under ADCP_DEVICE for the reason the erg accessors' prototypes are. */
ADCP_DEV_INLINE double cyclic_energy(AA *a, AA *b, int type)
{
	double ans = 0.;
	if (type == 0) {
		double CaDistance = 0.0;
		double NCDistance = 0.0;
		double HODistance = 0.0;
		double NODistance = 0.0;
		double HCDistance = 0.0;

		NCDistance = distance(a->n, b->c);
		CaDistance = distance(a->ca, b->ca);
		HODistance = distance(a->h, b->o);
		NODistance = distance(a->n, b->o);
		HCDistance = distance(a->h, b->c);

		if (1 || CaDistance > 4.819) {
#ifdef ADCP_DEVICE
			/* A1: sqrt(negative) mints float sNaN 0x7FFFFFFF on this stack (the
			   nanbits experiment) -- record the first offender's input bits. */
			if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0
			    && adcp_bad_fp64(CaDistance)) {
				unsigned long long ub;
				__builtin_memcpy(&ub, &CaDistance, sizeof ub);
				adcp_snap[213] = 7777.0;
				__builtin_memcpy((void *)&adcp_snap[214], &CaDistance, sizeof CaDistance);
				adcp_snap[215] = (double)ub;
			}
#endif
			ans += 5 * (sqrt(CaDistance) - 3.819) * (sqrt(CaDistance) - 3.819);
		}
		//if (CaDistance < 5) ans += 50 * (sqrt(CaDistance) - 3.819)*(sqrt(CaDistance) - 3.819);
		//if (1 || NCDistance > 1.5 || NCDistance < 1.2) ans += 50 * (sqrt(NCDistance) - 1.345)*(sqrt(NCDistance) - 1.345) / 0.59219;
		//if (a->id != 'P') ans += 5 * (sqrt(HODistance) - 3.13)*(sqrt(HODistance) - 3.13);
		//if (1 || NODistance > 3.5 || NODistance < 1.2) ans += 5 * (sqrt(NODistance) - 2.25)*(sqrt(NODistance) - 2.25);
		//if (a->id != 'P') ans += 5 * (sqrt(HCDistance) - 2.02)*(sqrt(HCDistance) - 2.02);
	}
	return ans;
	//return 0.;
}

ADCP_DEV_INLINE void vectorProduct(float *a, float *b, float *c)
{
	c[0] = a[1] * b[2] - a[2] * b[1];
	c[1] = a[2] * b[0] - a[0] * b[2];
	c[2] = a[0] * b[1] - a[1] * b[0];
}

ADCP_DEV_INLINE void normalizedVector(float *a, float *b, float *v)
{
	int i;
	float n;

	for (i = 0; i < 3; i++) {
		v[i] = b[i] - a[i];
	}
	n = 1. / sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
	for (i = 0; i < 3; i++)
		v[i] = v[i] * n;
}

ADCP_DEV_INLINE double gridenergy_lower_bound(int atype, double charge)
{
	double ab = (charge >= 0. ? charge : -charge);
	double eterm = (charge >= 0. ? charge * g_map.mapMin[7]
				     : charge * g_map.mapMax[7]);
	double dterm = ab * g_map.mapMin[8];	/* d map is >= 0 */
	double lo = g_map.mapMin[atype] + eterm + dterm;

	lo = lo < 0.0 ? lo : 0.0;
#ifdef ADCP_F32_MAPS
	/* The tables are float now and the extrema are computed from the stored
	   values, but the interpolation and this expression are double, so the
	   result can sit a hair below the stored minimum.  Widen by a relative
	   hair so the bound stays a bound. */
	lo -= 1e-6 * (lo < 0.0 ? -lo : lo) + 1e-9;
#endif
	return lo;
}

/* --- the per-atom energy, the hot path ---------------------------- */

/* Modulo a number to range(1..mod): reModNum(6,6)=6, reModNum(1,6)=1,
   reModNum(7,6)=6, reModNum(0,6)=6.  It was static in metropolis.c and the move
   machinery calls it on nearly every line, so the body moves here and the
   declaration goes to energy.h -- which both translation units include --
   guarded, for the same reason as the erg accessors. */
ADCP_DEV_INLINE int reModNum(int a, int mod)
{
	return ((a - 1) % mod) + 1;
}

/* Leaf of reModNum(), moved after it. */
ADCP_DEV_INLINE int indMoved(int ind, int start, int end)
{
	if (start == end) {
		/* Single-residue move: a terminal pivot with len == 0 (the start++
		   or end-- pivot adjustment collapses the interval) or a len == 0
		   chain-break pivot.  Only the pivot residue itself moves.  The old
		   code folded this into the start >= end wraparound branch below,
		   whose complement test (ind > end && ind < start) is empty when
		   start == end -- so it reported EVERY residue as moved.  allowed()
		   then skipped the (start, j) pairs in loss and committed stale
		   chaint->ergt over chain->erg, and ADenergyNoClash() dropped the
		   unmoved residues' CB/G1/G2 atoms from coordsSet. */
		return ind == start ? 1 : 0;
	} else if (start > end) {
		/* Cyclic wraparound: moved set is [start..NAA-1] U [1..end]. */
		if (ind > end && ind < start)
			return 0;
		else
			return 1;
	} else {
		if (ind >= start && ind <= end)
			return 1;
		else
			return 0;
	}
}


/* indMoved() was swept into the header with reModNum()'s move by an
   over-reaching extraction; it is moved properly below. */

/* forward: ADenergyNoClash calls these and they are defined further down */
ADCP_DEV_INLINE int checkClash(double, double, double, double *, int);
/* The machinery calls gridenergy() by the name energy.c uses, but energy.c is
   not linked into a kernel and its version reads the global g_map.  On the
   device, gridenergy() is the two-line adapter onto gridenergy_core(), which
   takes the map explicitly.  Declared here because its definition is far below
   and ADenergyNoClash calls it in between. */
#if !defined(ADCP_DEVICE)
static inline double gridenergy_core(const struct map_state *gmp,
				     double X, double Y, double Z, int i, double charge);
#else
ADCP_DEV_INLINE double gridenergy_core(const struct map_state *gmp,
				       double X, double Y, double Z, int i, double charge);
#endif
#ifdef ADCP_DEVICE
ADCP_DEV_INLINE double gridenergy(double X, double Y, double Z, int i, double charge)
{
	return gridenergy_core(&g_map, X, Y, Z, i, charge);
}
#endif
ADCP_DEV_INLINE float scoreSideChain(int, int, double *, int *, void *, AA *, int, struct _Chain *);
ADCP_DEV_INLINE double scoreSideChainNoClash(int, int, const double *, const int *, void *, AA *, double *, int, int, struct _Chain *);

ADCP_DEV_INLINE ADCP_NOINLINE void ADenergyNoClash(double *ADEnergies, int start, int end, Chain *chain, Chaint *chaint, model_params *mod_params, int mod)
{
#ifndef ADCP_DEVICE
#ifdef USE_SYCL
	/* Stage 3a: the whole call in one launch.  Returns 0 -- without having
	   drawn anything -- when it is not enabled, and then the body below runs
	   exactly as it always did.  ADCP_CHAIN=1. */
	if (sycl_adenergy_noClash(ADEnergies, start, end, chain, chaint, mod_params, mod))
		return;
#endif
#endif

	//MS what does mod do in ADenergyNoClash
	/* only calculate for constrained amino acids */
	/* TODO: add constraint type other than 1 */
	//if ((mod_params->external_potential_type != 1 && mod_params->external_potential_type != 3) || !(a->etc & CONSTRAINED)) return 0.0;
	/* C-O-M or n, ca, c */
	//gridmap_initialise();

	// MS that limits the size of peptide to 30*NAA atoms
#ifdef ADCP_DEVICE
	double *coordsSet = (adcp_chain_env(chain) ? adcp_chain_env(chain)->scratch_f64 : adcp_scratch_f64) + ADCP_SCR_OFF_COORDSSET;
#else
	double coordsSet[30 * ADCP_SCRATCH_NAA];
#endif
	ADCP_CKPT(123);
	//double *currgridmapvalues = malloc(g_map.NX*g_map.NY*g_map.NZ * sizeof(double));

	//double *coordsSet = malloc(21 * chain->NAA * sizeof(double));

	int ind	    = 0;
	int numRand = 1;
	int numDir  = 1;
	if (mod == 1) {
		numRand = 3;
		numDir	= 2;
	} else if (mod == 2) {
		numRand = 1;
		numDir	= 2;
	}

	AA *a;
	int i = 0;
	int j = 0;
	int m = 0;
	for (i = 0; i <= 30 * chain->NAA - 1; i++) {
		coordsSet[i] = 9999.;
	}

	int linked = 0;
	if (end > chain->NAA - 1)
		linked = 1;

	for (i = 1; i <= chain->NAA - 1; i++) {
		if (chaint != NULL && indMoved(i, start, (end - 1) % (chain->NAA - 1) + 1)) {
			a = chaint->aat + i;
		} else {
			a = chain->aa + i;
		}
		if (!indMoved(i, start, (end - 1) % (chain->NAA - 1) + 1)) {
			if (a->id != 'G') {
				coordsSet[ind] = a->cb[0];
				ind++;
				coordsSet[ind] = a->cb[1];
				ind++;
				coordsSet[ind] = a->cb[2];
				ind++;
			}
			if (a->etc & G__) {
				coordsSet[ind] = a->g[0];
				ind++;
				coordsSet[ind] = a->g[1];
				ind++;
				coordsSet[ind] = a->g[2];
				ind++;
			}
			if (a->etc & G2_) {
				coordsSet[ind] = a->g2[0];
				ind++;
				coordsSet[ind] = a->g2[1];
				ind++;
				coordsSet[ind] = a->g2[2];
				ind++;
			}
		}
		coordsSet[ind] = a->ca[0];
		ind++;
		coordsSet[ind] = a->ca[1];
		ind++;
		coordsSet[ind] = a->ca[2];
		ind++;
		coordsSet[ind] = a->c[0];
		ind++;
		coordsSet[ind] = a->c[1];
		ind++;
		coordsSet[ind] = a->c[2];
		ind++;
		coordsSet[ind] = a->n[0];
		ind++;
		coordsSet[ind] = a->n[1];
		ind++;
		coordsSet[ind] = a->n[2];
		ind++;
		coordsSet[ind] = a->o[0];
		ind++;
		coordsSet[ind] = a->o[1];
		ind++;
		coordsSet[ind] = a->o[2];
		ind++;
	}
	//fprintf(stderr, "count %d %d %d\n", ind,start,end);
	int notmovedind	       = ind;
	double sideChainEnergy = 0.0;
	double erg	       = 0.0;
	double exC = 0.0, exCa = 0.0, exN = 0.0, exO = 0.0, exCb = 0.0, exH = 0.0;
	double CCharge = 0.241, CaCharge = 0.186, NCharge = -0.346, OCharge = -0.271, CbCharge = 0.050, HCharge = 0.163;
	//for (int i =0; i< ind; i++) fprintf(stderr, "count C %g \n", coordsSet[i]);
	//double *energiesforward = malloc((end-start+1) * sizeof(double));
	//double *energiesbackward = malloc((end-start+1) * sizeof(double));
#ifdef ADCP_DEVICE
	double *energiesforward = (adcp_chain_env(chain) ? adcp_chain_env(chain)->scratch_f64 : adcp_scratch_f64) + ADCP_SCR_OFF_ENERGIES_FWD;
#else
	double energiesforward[ADCP_SCRATCH_RANGE];
#endif
#ifdef ADCP_DEVICE
	double *energiesbackward = (adcp_chain_env(chain) ? adcp_chain_env(chain)->scratch_f64 : adcp_scratch_f64) + ADCP_SCR_OFF_ENERGIES_BWD;
#else
	double energiesbackward[ADCP_SCRATCH_RANGE];
#endif
	for (m = start; m <= end; m++) {
		energiesforward[m - start]  = 99999.0;
		energiesbackward[m - start] = 99999.0;
		//fprintf(stderr, "bb Energy %g %g\n", energiesforward[m-start],energiesbackward[m-start]);
	}
	int direction = 1;
	if (mod == 0)
		direction = adcp_rand(chain) % 100 < 50 ? 1 : 0;

	for (m = 0; m < numDir; m++) {
		for (int ii = notmovedind; ii <= 30 * chain->NAA - 1; ii++) {
			coordsSet[ii] = 9999.;
		}

		ind = notmovedind;
		for (j = start; j <= end; j++) {
			CCharge = 0.241, CaCharge = 0.186, NCharge = -0.346, OCharge = -0.271, CbCharge = 0.050, HCharge = 0.163;
			if ((mod >= 1 && m == 0) || direction == 0)
				i = j;
			else
				i = end - j + start;

			if (chaint != NULL)
				a = chaint->aat + (1 + (i - 1) % (chain->NAA - 1));
			else
				a = chain->aa + (1 + (i - 1) % (chain->NAA - 1));
			//if (chaint!=NULL)
			//	a = chaint->aat + i;
			//else
			//	a = chain->aa + i;

			/* element types are 0:C, 1:N, 2:O, 3:H, 4:S, 5:CA, 6:NA           */

			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", a->c[0], a->c[1], a->c[2], exO);

			if (a->id == 'G') {
				CaCharge = 0.218;
			} else if (a->id == 'S') {
				CaCharge = 0.219;
				CbCharge = 0.199;
			} else if (a->id == 'P') {
				CaCharge = 0.165;
				CbCharge = 0.034;
				NCharge	 = -0.29;
			} else if (a->id == 'C') {
				CbCharge = 0.120;
			} else if (a->id == 'T' || a->id == 'D' || a->id == 'N') {
				CbCharge = 0.146;
			}

			if (a->num == 1) {
				NCharge = -0.06;
				HCharge = 0.275;
				CCharge = 0.21;
				//CaCharge = 0.28;
			}

			if (a->num == chain->NAA - 1) {
				//NCharge = -0.06;
				OCharge = -0.65;
				//CCharge = 0.484;
				CCharge = 0.21;
			}

			sideChainEnergy = 0.0;
			erg		= 0.0;
			//exC = 0.0, exCa = 0.0, exN = 0.0, exO = 0.0, exCb = 0.0, exH = 0.0;
			if (a->id != 'P') {
				exH = gridenergy(a->h[0], a->h[1], a->h[2], 3, HCharge);
			}
			exC = gridenergy(a->c[0], a->c[1], a->c[2], 0, CCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exCa = gridenergy(a->ca[0], a->ca[1], a->ca[2], 0, CaCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			//exH = gridenergy(a->h[0], a->h[1], a->h[2], 3, HCharge);
			if (a->id != 'G') {
				exCb = gridenergy(a->cb[0], a->cb[1], a->cb[2], 0, CbCharge);
			}
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exN = gridenergy(a->n[0], a->n[1], a->n[2], 1, NCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			exO = gridenergy(a->o[0], a->o[1], a->o[2], 2, OCharge);
			//fprintf(stderr, "energies C %g CA %g N %g O %g \n", exC, exCa, exN, exO);
			erg = (exC + exCa + exH + exN + exO + exCb);

			if (erg > 10000000 || erg < -10000000) {
				#ifndef ADCP_DEVICE
				fprintf(stderr, "energies C %g CA %g N %g O %g Cb %g H %g", exC, exCa, exN, exO, exCb, exH);
				#endif
				#ifndef ADCP_DEVICE
				stop("Grid energy exceeds limits, something wrong!");
				#endif
			}

			/*Here is a hack, external_r0[0] term 1.x indicate to reconstruct full-atom sidechain score grid energy */
			if ((int)mod_params->external_r0[0] == 1) {
				switch (a->id) {
				case 'I':
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 0, 0.012) + gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.012);
	ADCP_CKPT(124);
					sideChainEnergy = scoreSideChainNoClash(ILE.nbRot, ILE.nbAtoms, ILE.charges, ILE.atypes, ADCP_LIB_COORDS(ILE), a, coordsSet, ind, numRand, chain);
	ADCP_CKPT(125);
					break;
				case 'L':
					sideChainEnergy = scoreSideChainNoClash(LEU.nbRot, LEU.nbAtoms, LEU.charges, LEU.atypes, ADCP_LIB_COORDS(LEU), a, coordsSet, ind, numRand, chain);
					break;
				case 'P':
					sideChainEnergy = scoreSideChain(PRO.nbRot, PRO.nbAtoms, PRO.charges, PRO.atypes, ADCP_LIB_COORDS(PRO), a, 1, chain);
					break;
				case 'V':
					sideChainEnergy = scoreSideChainNoClash(VAL.nbRot, VAL.nbAtoms, VAL.charges, VAL.atypes, ADCP_LIB_COORDS(VAL), a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 0, 0.012) + gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.012);
					break;
				case 'F':
					sideChainEnergy = scoreSideChainNoClash(PHE.nbRot, PHE.nbAtoms, PHE.charges, PHE.atypes, ADCP_LIB_COORDS(PHE), a, coordsSet, ind, numRand, chain);
					break;
				case 'W':
					sideChainEnergy = scoreSideChainNoClash(TRP.nbRot, TRP.nbAtoms, TRP.charges, TRP.atypes, ADCP_LIB_COORDS(TRP), a, coordsSet, ind, numRand, chain);
					break;
				case 'Y':
					sideChainEnergy = scoreSideChainNoClash(TYR.nbRot, TYR.nbAtoms, TYR.charges, TYR.atypes, ADCP_LIB_COORDS(TYR), a, coordsSet, ind, numRand, chain);
					break;
				case 'D':
					sideChainEnergy = scoreSideChainNoClash(ASP.nbRot, ASP.nbAtoms, ASP.charges, ASP.atypes, ADCP_LIB_COORDS(ASP), a, coordsSet, ind, numRand, chain);
					break;
				case 'E':
					sideChainEnergy = scoreSideChainNoClash(GLU.nbRot, GLU.nbAtoms, GLU.charges, GLU.atypes, ADCP_LIB_COORDS(GLU), a, coordsSet, ind, numRand, chain);
					break;
				case 'R':
					sideChainEnergy = scoreSideChainNoClash(ARG.nbRot, ARG.nbAtoms, ARG.charges, ARG.atypes, ADCP_LIB_COORDS(ARG), a, coordsSet, ind, numRand, chain);
					break;
				case 'H':
					sideChainEnergy = scoreSideChainNoClash(HIS.nbRot, HIS.nbAtoms, HIS.charges, HIS.atypes, ADCP_LIB_COORDS(HIS), a, coordsSet, ind, numRand, chain);
					break;
				case 'K':
					sideChainEnergy = scoreSideChainNoClash(LYS.nbRot, LYS.nbAtoms, LYS.charges, LYS.atypes, ADCP_LIB_COORDS(LYS), a, coordsSet, ind, numRand, chain);
					break;
				case 'S':
					sideChainEnergy = scoreSideChainNoClash(SER.nbRot, SER.nbAtoms, SER.charges, SER.atypes, ADCP_LIB_COORDS(SER), a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g[0], a->g[1], a->g[2], 2, -0.398);
					break;
				case 'T':
					sideChainEnergy = scoreSideChainNoClash(THR.nbRot, THR.nbAtoms, THR.charges, THR.atypes, ADCP_LIB_COORDS(THR), a, coordsSet, ind, numRand, chain);
					//sideChainEnergy = gridenergy(a->g2[0], a->g2[1], a->g2[2], 2, -0.393) +  gridenergy(a->g[0], a->g[1], a->g[2], 0, 0.042);
					break;
				case 'C':
					//sideChainEnergy = scoreSideChainNoClash(CYS.nbRot, CYS.nbAtoms, CYS.charges, CYS.atypes, ADCP_LIB_COORDS(CYS), a, coordsSet, ind, numRand, chain);
					sideChainEnergy = gridenergy(a->g[0], a->g[1], a->g[2], 4, -0.095);
					break;
				case 'M':
					sideChainEnergy = scoreSideChainNoClash(MET.nbRot, MET.nbAtoms, MET.charges, MET.atypes, ADCP_LIB_COORDS(MET), a, coordsSet, ind, numRand, chain);
					break;
				case 'N':
					sideChainEnergy = scoreSideChainNoClash(ASN.nbRot, ASN.nbAtoms, ASN.charges, ASN.atypes, ADCP_LIB_COORDS(ASN), a, coordsSet, ind, numRand, chain);
					break;
				case 'Q':
					sideChainEnergy = scoreSideChainNoClash(GLN.nbRot, GLN.nbAtoms, GLN.charges, GLN.atypes, ADCP_LIB_COORDS(GLN), a, coordsSet, ind, numRand, chain);
					break;
				default:
					break;
				}
			}
			erg += sideChainEnergy;
			// AD energy is in kcal/mol, scale down kcal/mol to RT!
			erg = erg / 0.59219;
			//if (chaint!=NULL)
			//	chaint->Ergt(0, i) = erg;
			//else
			//	chain->Erg(0, i) = erg;
			if ((mod >= 1 && m == 0) || direction == 0)
				energiesforward[i - start] = erg;
			else
				energiesbackward[i - start] = erg;

			if (a->id != 'G') {
				coordsSet[ind] = a->cb[0];
				ind++;
				coordsSet[ind] = a->cb[1];
				ind++;
				coordsSet[ind] = a->cb[2];
				ind++;
			}

			if (a->etc & G__) {
				coordsSet[ind] = a->g[0];
				ind++;
				coordsSet[ind] = a->g[1];
				ind++;
				coordsSet[ind] = a->g[2];
				ind++;
			}
			if (a->etc & G2_) {
				coordsSet[ind] = a->g2[0];
				ind++;
				coordsSet[ind] = a->g2[1];
				ind++;
				coordsSet[ind] = a->g2[2];
				ind++;
			}

			//if (mod == 1){
			//	fprintf(stderr, "Energy  i %d j %d type %c %g start %d end %d mod %d ind %d\n", i, j, a->id, erg,start,end,mod,ind);
			//}
		}
	}
	double totE1 = 0.;
	double totE2 = 0.;
	for (m = start; m <= end; m++) {
		totE1 += energiesforward[m - start];
		totE2 += energiesbackward[m - start];
		//if (mod == 1)
		//	fprintf(stderr, "bb Energy %g %g\n", energiesforward[m-start],energiesbackward[m-start]);
	}
	//if (mod == 1)
	//	fprintf(stderr, "bb Energy %g %g\n", totE1,totE2);
	//free(coordsSet);
	//double* ADenergies;
	if (totE1 < totE2) {
		//ADenergies = energiesforward;
		for (m = start; m <= end; m++) {
			ADEnergies[m - start] = energiesforward[m - start];
			//if (mod == 1){
			//	fprintf(stderr, "Forward Energy  i %d %g \n", m, ADEnergies[m-start]);
			//}
		}
		//free(energiesbackward);
	} else {
		for (m = start; m <= end; m++) {
			ADEnergies[m - start] = energiesbackward[m - start];
			//if (mod == 1){
			//	fprintf(stderr, "Backward Energy  i %d %g \n", m, ADEnergies[m-start]);
			//}
		}
		//ADenergies = energiesbackward;
		//free(energiesforward);
	}

	//free(coordsSet);
	//ADenergies = energiesforward;
	//for(int m=start; m<=end; m++){
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesforward[m-start],start,end);
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesbackward[m-start],start,end);
	//}
	//return ADenergies;
	//for(int m=start; m<=end; m++){
	//	fprintf(stderr, "bb Energy %g %d %d\n", energiesforward[m-start],start,end);
	//
	//}

	//return energiesforward;
	//free(coordsSet);

#ifndef ADCP_DEVICE
	if (getenv("ADCP_CHAIN_FP")) {
		/* what this call produced, so the host body and the chain kernel can
		   be compared call by call.  Values, not a hash of the struct: the
		   struct has padding and hashing it compares bytes nobody wrote. */
		int q;
		AA *act = (chaint != NULL) ? chaint->aat : chain->aa;

		fprintf(stderr, "FP mod=%d start=%d end=%d ad=", mod, start, end);
		for (q = 0; q <= end - start; q++)
			fprintf(stderr, "%.17g,", ADEnergies[q]);
		fprintf(stderr, " scr=");
		for (q = 0; q < chain->NAA; q++)
			fprintf(stderr, "%d:%g:%g,", act[q].SCRot, act[q].g[0], act[q].g2[0]);
		fprintf(stderr, "\n");
	}
#endif
}

/* Leaf of ADenergyNoClash(), moved after it. */
ADCP_DEV_INLINE ADCP_NOINLINE int transmove(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	/*translational move*/
	//
	//double transvec[3][chain->NAA - 1];
	for (int i = 1; i < sim_params->NAA; i++) {
		if (chain->aa[i].etc & FIXED)
			return 0;
	}

	if (sim_params->protein_model.external_potential_type != 5) {
		return 0;
	}
	double transvec[3];
	int i, j;
	for (j = 1; j < chain->NAA; j++) {
		chaint->aat[j].etc     = chain->aa[j].etc;
		chaint->aat[j].num     = chain->aa[j].num;
		chaint->aat[j].id      = chain->aa[j].id;
		chaint->aat[j].chainid = chain->aa[j].chainid;
		chaint->aat[j].SCRot   = chain->aa[j].SCRot;
		for (i = 0; i < 3; i++) {
			if (chaint->aat[j].id != 'P') {
				chaint->aat[j].h[i] = chain->aa[j].h[i];
			}
			chaint->aat[j].n[i]  = chain->aa[j].n[i];
			chaint->aat[j].ca[i] = chain->aa[j].ca[i];
			chaint->aat[j].c[i]  = chain->aa[j].c[i];
			chaint->aat[j].o[i]  = chain->aa[j].o[i];
			if (chaint->aat[j].id != 'G') {
				chaint->aat[j].cb[i] = chain->aa[j].cb[i];
			}
			if (chaint->aat[j].etc & G__) {
				chaint->aat[j].g[i] = chain->aa[j].g[i];
			}
			if (chaint->aat[j].etc & G2_) {
				chaint->aat[j].g2[i] = chain->aa[j].g2[i];
			}
			chaint->xaat[j][i][0] = chain->xaa[j][i][0];
			chaint->xaat[j][i][1] = chain->xaa[j][i][1];
			chaint->xaat[j][i][2] = chain->xaa[j][i][2];
		}
		//chaint->aat[j] = chain->aa[j];
	}
	for (i = 0; i < 3; i++) {
		chaint->xaat_prev[0][i][0] = chain->xaa_prev[0][i][0];
		chaint->xaat_prev[0][i][1] = chain->xaa_prev[0][i][1];
		chaint->xaat_prev[0][i][2] = chain->xaa_prev[0][i][2];
	}
	//casttriplet(chaint->xaat[0], chain->xaa[0]);
	//for (int i = 1; i <= chain->NAA - 1; i++) {
	//	casttriplet(chaint->xaat[i], chain->xaa[i]);
	//}
	//casttriplet(chaint->xaat_prev[chain->aa[1].chainid], chain->xaa_prev[chain->aa[1].chainid]);

	double movement[3];
	int vecind1 = 0;
	vecind1	    = adcp_rand(chain) % (chain->NAA - 1) + 1;
	int vecind2 = vecind1;
	while (vecind2 == vecind1) {
		vecind2 = adcp_rand(chain) % (chain->NAA - 1) + 1;
	}
	transvec[0]   = chain->aa[vecind1].c[0] - chain->aa[vecind2].c[0];
	transvec[1]   = chain->aa[vecind1].c[1] - chain->aa[vecind2].c[1];
	transvec[2]   = chain->aa[vecind1].c[2] - chain->aa[vecind2].c[2];
	double length = (double)adcp_rand(chain) / RAND_MAX;
	//fprintf(stderr, "translational move %g %g %g %d \n", transvec[0][vecind], transvec[1][vecind], transvec[2][vecind],chain->NAA);
	for (i = 0; i < 3; i++) {
		movement[i] = 0.0;
		if (chain->Erg(0, 0) > 0) {
			if (length > 0.4) {
				movement[i] = 2. * adcp_rand(chain) / RAND_MAX - 1;
			} else {
				movement[i] = transvec[i] * length / ADCP_IABS(vecind2 - vecind1);
			}
		} else {
			if (length > 0.4) {
				movement[i] = 2. * adcp_rand(chain) / RAND_MAX - 1;
			} else {
				movement[i] = transvec[i] * length / ADCP_IABS(vecind2 - vecind1);
			}
		}
		for (j = 1; j < chain->NAA; j++) {
			if (chaint->aat[j].etc & G__) {
				chaint->aat[j].g[i] += movement[i];
			}
			if (chaint->aat[j].etc & G2_) {
				chaint->aat[j].g2[i] += movement[i];
			}
			if (chaint->aat[j].id != 'P') {
				chaint->aat[j].h[i] += movement[i];
			}
			chaint->aat[j].n[i] += movement[i];
			chaint->aat[j].ca[i] += movement[i];
			chaint->aat[j].c[i] += movement[i];
			chaint->aat[j].o[i] += movement[i];

			if (chaint->aat[j].id != 'G') {
				chaint->aat[j].cb[i] += movement[i];
			}
		}
	}

	double ADEnergy_Chaint[ADCP_SCRATCH_NAA - 1];
	//double* ADEnergy_Chaint;

	double externalloss = 0.0;
	//double* ADEnergy_Chaint;
	if (sim_params->protein_model.external_potential_type == 5) {
		ADenergyNoClash(ADEnergy_Chaint, 1, chain->NAA - 1, chain, chaint, &(sim_params->protein_model), 1);
		//ADEnergy_Chaint = ADenergyNoClash(1, chain->NAA-1,chain,chaint,&(sim_params->protein_model), 0);
		for (i = 1; i <= chain->NAA - 1; i++) {
			externalloss += chain->Erg(0, i) - ADEnergy_Chaint[i - 1];
		}
	}
	//if loss is negative, it's worse, bad

	//g_sim.currTargetEnergy = (sim_params->protein_model.opt_extE_weight+sim_params->protein_model.opt_totE_weight)*(extenergy(chain)-externalloss);

	double external_k = 1.0;
	if (sim_params->protein_model.external_potential_type == 5 || sim_params->protein_model.external_potential_type2 == 4)
		external_k = sim_params->protein_model.external_k[0];
	//if (externalloss < -10) external_k = 0.09 * external_k;

	if (externalloss < -10)
		external_k = 0.05 * external_k;
	//if ((g_sim.targetBest > 0 || g_sim.currTargetEnergy - g_sim.targetBest < 25) && externalloss < -10) external_k = 0.05 * external_k;
	//if (chain->Erg(0, 0) > 50) external_k = 0.2 * external_k;

	//if (moved && allowed(chain, chaint, biasmap, 1, chain->NAA - 1, logLstar, currE, sim_params)) {
	if (externalloss < 0.0 && externalloss * RAND_MAX * external_k < -adcp_rand(chain)) {
		//free(ADEnergy_Chaint);
		return 0;
	}

	else {
		//casttriplet(chain->xaa_prev[chain->aa[1].chainid], chaint->xaat_prev[chain->aa[1].chainid]);
		//
		//for (int i = 0; i <= chain->NAA - 1; i++) {
		//	casttriplet(chain->xaa[i], chaint->xaat[i]);
		//}

		chain->Erg(0, 0) = 0.0;

		for (j = 1; j < chain->NAA; j++) {
			chain->Erg(0, j) = ADEnergy_Chaint[j - 1];
			chain->Erg(0, 0) += chain->Erg(0, j);
		}

		for (i = 1; i <= chain->NAA - 1; i++) {
			chain->aa[i] = chaint->aat[i];
		}
		//copybetween(chain, chaint);
		//free(ADEnergy_Chaint);
		return 1;
	}
}


#define CLASH_PAD  1e30		/* far outside any box: never a hit */

#ifndef CLASH_R2
#define CLASH_R2 4.84
#endif

/* The fp32 clash fast paths decide in fp32 wherever fp32 can and fall back to
 * fp64 otherwise, so their result is identical to the fp64-only scan bit for
 * bit rather than approximately.  The band is a derived bound on the fp32
 * error, not a tuned constant: with u = 2^-24, converting the inputs to fp32,
 * subtracting and summing each cost at most u in relative terms, and an ULP of
 * slack is added at the cutoff so the fp32 constant cannot decide the wrong
 * way:
 *
 *     |d2_fp32 - d2_fp64| <= 2u * sum_i |di| (|xi| + |si| + |di|) + 2u * d2
 *
 * CLASH_F32_U is 1.2e-7 = 2u with a little room.  For coordinates of 100 A that
 * bound is ~1e-3, against a largest measured flip distance of 5.86e-6 over
 * 2,290,624,280 point-tests on the 50,000-step case, and 3.6e-5 of tests land
 * inside the band and take the fp64 path.  scripts/sycl/test_clash_f32.c
 * covers the adversarial cases, which put d2 within 1e-9 of the cutoff.
 *
 * Where it is worth it is a property of the hardware, not of the code: on an
 * AD102 SM fp64 runs at 1/64 rate, so the fp32 path took 32% off the
 * cooperative kernel; on a CPU fp64 and fp32 issue at the same rate and only
 * the vector width differs, so the bound's extra instructions can cancel it.
 * docs/stage3a.md has both measurements. */
#define CLASH_F32_U   1.2e-7f
#define CLASH_F32_ULP 1e-6	/* > half an ULP of fp32 at 4.84, ~2.4e-7 */

ADCP_DEV_INLINE float clash_absf(float v)
{
	return v < 0.f ? -v : v;
}

/* --- clash test ------------------------------------------------------------
 *
 * Two shapes, both needed.  The host builds an SoA copy of setCoords once per
 * scoring call and scans it branchlessly, which the compiler vectorises to
 * AVX2; the device reads setCoords where it lies, interleaved, and cannot
 * afford the transpose for twenty-odd atoms.  Both are defined here so there is
 * one copy of each -- they drifted apart once already, when the host scan
 * gained vectorisation and the device copy kept an early return.
 */
struct clash_state {
	const double *sx;
	const double *sy;
	const double *sz;
	int n;		/* real points; the fp32 scan stops here */
	int n4;		/* padded to a multiple of four for the fp64 vector loop */
	int valid;
	double smin[3], smax[3];
};

/* SoA, branchless.  Caller guarantees cs->valid. */
ADCP_DEV_INLINE int clash_query(const struct clash_state *cs,
				double x, double y, double z)
{
	int i, hit = 0;

	if (x < cs->smin[0] || x > cs->smax[0] ||
	    y < cs->smin[1] || y > cs->smax[1] ||
	    z < cs->smin[2] || z > cs->smax[2])
		return 0;

#ifdef CLASH_F32_STATS
	/* Diagnostic only (-DCLASH_F32_STATS): what it would cost to test in
	   fp32, which is 64x the fp64 rate on an AD102 SM.  Counts the tests
	   where the fp32 decision differs from the fp64 one, and the tests that
	   land close enough to the cutoff that a bounded fp32 fast path would
	   have to fall back to fp64.  Defines live in energy.c. */
	extern unsigned long long g_cq_tests, g_cq_flip, g_cq_band[4], g_cq_flip_out;
	extern double g_cq_flip_max;
#endif
	for (i = 0; i < cs->n4; i++) {
		double dx = x - cs->sx[i];
		double dy = y - cs->sy[i];
		double dz = z - cs->sz[i];
		double d2 = dx * dx + dy * dy + dz * dz;

		hit |= d2 < CLASH_R2;
#ifdef CLASH_F32_STATS
		{
			float fx = (float)x - (float)cs->sx[i];
			float fy = (float)y - (float)cs->sy[i];
			float fz = (float)z - (float)cs->sz[i];
			float f2 = fx * fx + fy * fy + fz * fz;
			double ad = d2 > CLASH_R2 ? d2 - CLASH_R2 : CLASH_R2 - d2;

			g_cq_tests++;
			if ((f2 < (float)CLASH_R2) != (d2 < CLASH_R2)) {
				g_cq_flip++;
				if (ad > g_cq_flip_max)
					g_cq_flip_max = ad;
				if (ad >= 1e-2)
					g_cq_flip_out++;
			}
			if (ad < 1e-3) g_cq_band[0]++;
			if (ad < 1e-2) g_cq_band[1]++;
			if (ad < 1e-1) g_cq_band[2]++;
			if (ad < 1.0)  g_cq_band[3]++;
		}
#endif
	}
	return hit;
}

/* The fp32 scan over the SoA copy, which is the shape the CPU uses.
 *
 * Same construction as clash_scan_f32() below: decide in fp32 wherever fp32
 * can, and report "cannot" (a negative return) when any point lands inside the
 * bound around the cutoff, so the caller can redo the whole scan in fp64.  The
 * caller's fp64 scan is the code that was there before, so the result is
 * idempotent to it.
 *
 * The bound costs about ten extra vector instructions per batch, which on a CPU
 * -- where fp64 and fp32 issue at the same rate and only the width differs
 * (4 against 8 doubles) -- may well cancel the width.  That is what the
 * measurement in docs/stage3a.md is for; on the device, where fp64 runs at
 * 1/64 rate, it is a clear win. */
/* (Not gated on ADCP_DEVICE: the SoA form is host-only in practice, but the
   unit test compiles this header with ADCP_DEVICE to reach the device bodies,
   and an unused static inline costs nothing there.) */
ADCP_DEV_INLINE int clash_query_f32(const struct clash_state *cs,
				    double x, double y, double z)
{
	const float fx = (float)x, fy = (float)y, fz = (float)z;
	const float lo = (float)(CLASH_R2 - CLASH_F32_ULP);
	const float hi = (float)(CLASH_R2 + CLASH_F32_ULP);
	int i, hit = 0, unc = 0;

	for (i = 0; i < cs->n; i++) {
		const float sx = (float)cs->sx[i];
		const float sy = (float)cs->sy[i];
		const float sz = (float)cs->sz[i];
		const float dx = fx - sx;
		const float dy = fy - sy;
		const float dz = fz - sz;
		const float d2 = dx * dx + dy * dy + dz * dz;
		const float e = CLASH_F32_U *
			(clash_absf(dx) * (clash_absf(fx) + clash_absf(sx) + clash_absf(dx)) +
			 clash_absf(dy) * (clash_absf(fy) + clash_absf(sy) + clash_absf(dy)) +
			 clash_absf(dz) * (clash_absf(fz) + clash_absf(sz) + clash_absf(dz)) +
			 d2);

		hit |= (d2 < lo - e);
		unc |= (d2 >= lo - e) & (d2 <= hi + e);
	}
	return unc ? -1 : hit;
}

/* Interleaved setCoords, branchless, no transpose needed.  This is the fp64
   version, kept for the flat kernel: see clash_scan_f32() below for the
   measured reason the two exist. */
ADCP_DEV_INLINE int clash_scan(double x, double y, double z,
			       const double *setCoords, int ind)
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

/* The same decisions, made in fp32 whenever fp32 can make them, and in fp64
 * otherwise.  The fp32 squared distance is compared against the cutoff widened
 * by a bound on its own error; inside that band fp32 cannot decide, and the
 * double computation runs exactly as it always did.  So the result is identical
 * to clash_scan() bit for bit -- this is not an approximation, it is the same
 * decision reached more cheaply.
 *
 * It exists because an AD102 SM runs fp64 at 2 ops/cycle against 128 for fp32,
 * and the cooperative search is fp64 bound on that pipe: measured 2.4 fp64
 * ops/cycle/SM against the peak of 2 (docs/stage3a.md section 3).
 *
 * It is NOT used by the flat kernel, and that is a measurement, not a
 * preference: with it the cooperative kernel fell from 14.2 s to 9.7 s on the
 * 4090, while the flat kernel's staging kernel rose from 7.6 s to 8.3 s.  The
 * flat kernel is latency bound, not fp64 bound, and there the conversions of
 * setCoords to fp32 and the bound's arithmetic are simply more work.
 *
 * The bound is derived, not tuned.  With u = 2^-24, converting the two inputs
 * to fp32, subtracting and summing each cost at most u in relative terms, and
 * an ULP of slack is added at the cutoff so that the fp32 constant itself
 * cannot decide the wrong way:
 *
 *     |d2_fp32 - d2_fp64| <= 2u * sum_i |di| (|xi| + |si| + |di|) + 2u * d2
 *
 * CLASH_F32_U is 1.2e-7 = 2u with a little room.  For coordinates of 100 A
 * that bound is ~1e-3, against a largest measured flip distance of 5.86e-6
 * (over 2,290,624,280 point-tests on the 50,000-step case), and 3.6e-5 of
 * tests land inside the band and take the fp64 path.
 * scripts/sycl/test_clash_f32.c covers the adversarial cases, which put d2
 * within 1e-9 of the cutoff, and its random cases span 0.1 to 1000 A. */
ADCP_DEV_INLINE int clash_scan_f32(double x, double y, double z,
				   const double *setCoords, int ind)
{
	const float fx = (float)x, fy = (float)y, fz = (float)z;
	const float lo = (float)(CLASH_R2 - CLASH_F32_ULP);
	const float hi = (float)(CLASH_R2 + CLASH_F32_ULP);
	int i, hit = 0;

	/* Straight-line bar one branch, taken when a point is too close to the
	   cutoff for fp32 to call; the fallback loops are out of the hot path. */
	for (i = 0; i < ind; i += 3) {
		const float sx = (float)setCoords[i];
		const float sy = (float)setCoords[i + 1];
		const float sz = (float)setCoords[i + 2];
		const float dx = fx - sx;
		const float dy = fy - sy;
		const float dz = fz - sz;
		const float d2 = dx * dx + dy * dy + dz * dz;
		const float e = CLASH_F32_U *
			(clash_absf(dx) * (clash_absf(fx) + clash_absf(sx) + clash_absf(dx)) +
			 clash_absf(dy) * (clash_absf(fy) + clash_absf(sy) + clash_absf(dy)) +
			 clash_absf(dz) * (clash_absf(fz) + clash_absf(sz) + clash_absf(dz)) +
			 d2);

		if (d2 >= lo - e && d2 <= hi + e)
			break;			/* fp32 cannot call this one */
		hit |= d2 < lo - e;
	}
	if (i < ind) {
		for (; i < ind; i += 3) {
			const double ddx = x - setCoords[i];
			const double ddy = y - setCoords[i + 1];
			const double ddz = z - setCoords[i + 2];

			hit |= (ddx * ddx + ddy * ddy + ddz * ddz) < CLASH_R2;
		}
	}
	return hit;
}

/* --- clash testing and the rotamer search, shared ------------------- */

#ifndef ADCP_DEVICE
static double clash_residue_radius(int nbRot, int nbAtoms, const double *coords, const AA *a)
{
	static double rmax_cache[26];
	static int rmax_ready = 0;
	if (!rmax_ready) {
		for (int t = 0; t < 26; t++) rmax_cache[t] = -1.0;
		rmax_ready = 1;
	}
	double *slot = &rmax_cache[a->id - 'A'];
	if (*slot < 0.0) {
		double rmax = 0.0;
		for (int r = 0; r < nbRot; r++)
			for (int j = 0; j < nbAtoms; j++) {
				const double *p = coords + (r * nbAtoms + j) * 3;
				double radius = sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
				if (radius > rmax) rmax = radius;
			}
		*slot = rmax + 0.05;
	}
	return *slot;
}
#endif

static void clash_soa_build(const double *setCoords, int ind, double cax, double cay, double caz, double rmax)
{
#ifdef ADCP_DEVICE
	/* Body excluded, not merely skipped: it reads the host SoA buffers and
	   an early return would still have to compile them.  A device calls
	   clash_scan on setCoords where it lies. */
	(void)setCoords; (void)ind; (void)cax; (void)cay; (void)caz; (void)rmax;
#else
	int k, n = ind / 3, kept = 0;
	int cap_need = (n + 3) & ~3;
	const double cutoff2 = (rmax + 2.21) * (rmax + 2.21);
	double smin[3] = {DBL_MAX, DBL_MAX, DBL_MAX};
	double smax[3] = {-DBL_MAX, -DBL_MAX, -DBL_MAX};

	g_svalid = 0;
	g_sn	 = 0;
	g_sn4	 = 0;
	if (n <= 0) {
		for (k = 0; k < 3; k++) {
			g_smin[k] = DBL_MAX;
			g_smax[k] = -DBL_MAX;
		}
		g_svalid = 1;
		return;
	}
	if (cap_need > g_scap) {
		double *nx = NULL, *ny = NULL, *nz = NULL;
		if (posix_memalign((void **)&nx, 32, (size_t)cap_need * sizeof(double)) != 0 ||
		    posix_memalign((void **)&ny, 32, (size_t)cap_need * sizeof(double)) != 0 ||
		    posix_memalign((void **)&nz, 32, (size_t)cap_need * sizeof(double)) != 0) {
			free(nx);
			free(ny);
			free(nz);
			return;
		}
		free(g_sx);
		free(g_sy);
		free(g_sz);
		g_sx   = nx;
		g_sy   = ny;
		g_sz   = nz;
		g_scap = cap_need;
	}
	if (!g_sx || !g_sy || !g_sz)
		return;
	for (k = 0; k < n; k++) {
		double px = setCoords[3 * k], py = setCoords[3 * k + 1], pz = setCoords[3 * k + 2];
		double dx = px - cax, dy = py - cay, dz = pz - caz;
		if (dx * dx + dy * dy + dz * dz <= cutoff2) {
			g_sx[kept] = px;
			g_sy[kept] = py;
			g_sz[kept] = pz;
			if (px < smin[0]) smin[0] = px;
			if (py < smin[1]) smin[1] = py;
			if (pz < smin[2]) smin[2] = pz;
			if (px > smax[0]) smax[0] = px;
			if (py > smax[1]) smax[1] = py;
			if (pz > smax[2]) smax[2] = pz;
			kept++;
		}
	}
	g_sn = kept;
	g_sn4 = (kept + 3) & ~3;
	for (k = kept; k < g_sn4; k++)
		g_sx[k] = g_sy[k] = g_sz[k] = CLASH_PAD;
	if (kept > 0) {
		for (k = 0; k < 3; k++) {
			g_smin[k] = smin[k] - 2.201;
			g_smax[k] = smax[k] + 2.201;
		}
	} else {
		for (k = 0; k < 3; k++) {
			g_smin[k] = DBL_MAX;
			g_smax[k] = -DBL_MAX;
		}
	}
	g_svalid = 1;
#endif
}

ADCP_DEV_INLINE ADCP_NOINLINE float scoreSideChain(int nbRot, int nbAtoms, double *charges, int *atypes, void *coords_, AA *a, int numRand, struct _Chain *chain_rng)
{
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
	/* The 0-slot dummy (aat[0]: id 0, num 0) and any non-residue must not be
	   scored: an empty library view and an out-of-range SCRot read unwritten
	   scratch floats as sNaN and poison the gamma atom. */
	if (a->num <= 0 || a->id < 'A' || a->id > 'Z')
		return 0.0f;
	if (nbRot <= 0 || nbAtoms <= 0)
		return 0.0f;
	{
		const vec3 *av[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
		for (int at = 0; at < 8; at++)
			if (adcp_bad_fp64((*av[at])[0]) || adcp_bad_fp64((*av[at])[1]) || adcp_bad_fp64((*av[at])[2]))
				return 0.0f;   /* a poisoned atom contributes nothing */
	}
#endif
#endif
	/* VLA pointer alias: keeps the body below unchanged, and lets callers
	   pass any double[nbRot][nbAtoms][3] without a cast (void* is implicit). */
#if defined(ADCP_DEVICE) && defined(ADCP_F32_LIBS)
	/* A2-M3 lever 1: fp32 library rows keep the whole transform in float. */
	const float (*coords)[3] = (const float (*)[3])coords_;
#else
	double (*coords)[3] = (double (*)[3])coords_;
#endif

#ifdef ADCP_DEVICE
	/* A1 5.1: scoreSideChain is the ONLY writer of aat[1].g inside the
	   ADenergyNoClash window (residue 1 is PRO and takes this path, not
	   scoreSideChainNoClash).  Last-wins per call: these slots always hold
	   the state of the most recent call, until a poison latch (148/153)
	   freezes them.  Slots 92..96, 97..120, 209, 210, 248..251. */
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0
	    && adcp_snap[148] == -12345.0 && adcp_snap[153] == -12345.0) {
		const vec3 *av[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
		int badat = 0;
		adcp_snap[92] = (double)a->id;
		adcp_snap[93] = (double)a->num;
		adcp_snap[94] = (double)nbRot;
		adcp_snap[95] = (double)nbAtoms;
		for (int at = 0; at < 8; at++)
			for (int c = 0; c < 3; c++) {
				adcp_snap[97 + at * 3 + c] = (*av[at])[c];
				if (adcp_bad_fp64((*av[at])[c]))
					badat = 1;
			}
		adcp_snap[96] = (double)badat;
		adcp_snap[209] = charges[0];
		{
			int at0;
			__builtin_memcpy(&at0, &atypes[0], sizeof at0);
			adcp_snap[210] = (double)at0;
		}
		adcp_snap[248] = coords[0][0];		/* library row 0, atom 0: x, y, z */
		adcp_snap[249] = coords[0][1];
		adcp_snap[250] = coords[0][2];
		adcp_snap[251] = (double)(unsigned long long)coords_;
	}
#endif

	int i, j;
	float n; /* used to normalized vectors */
	float sideChainCenter[3], bestSideChainCenter[3];
	float N[3]  = {a->n[0], a->n[1], a->n[2]};    /* coordiantes from 1crn.pdb:TYR29:N */
	float CA[3] = {a->ca[0], a->ca[1], a->ca[2]}; /* coordiantes from 1crn.pdb:TYR29:CA */
	float CB[3] = {a->cb[0], a->cb[1], a->cb[2]}; /* coordiantes from 1crn.pdb:TYR29:CB */
	float v1[3], v2[3], v3[3], mat[3][4];	      /* used to compute xform matrix to align canonical rotamer to amino acid */
#ifdef ADCP_DEVICE
	float (*tc)[ADCP_SCRATCH_ATOMS][3] = (float (*)[ADCP_SCRATCH_ATOMS][3])((adcp_chain_env(chain_rng) ? adcp_chain_env(chain_rng)->scratch_f32 : adcp_scratch_f32) + ADCP_SCR_F32_OFF_TC);
	/* scratch table persists across calls; the original's fresh VLA read finite
	   stack bytes for unwritten entries, the device pool hands back sNaN
	   patterns instead.  Zero per call so unwritten entries read 0.0. */
	for (int z = 0; z < ADCP_SCRATCH_ROT * ADCP_SCRATCH_ATOMS * 3; z++)
		((float *)tc)[z] = 0.0f;
#else
	float tc[ADCP_SCRATCH_ROT][ADCP_SCRATCH_ATOMS][3];	/* list of transformed coordinates */
#endif
						      /*
					   #ifndef ADCP_DEVICE
printf("VAL, %d atoms %d rotamers\n", VAL.nbAtoms, VAL.nbRot);
#endif
					   for (i=0; i<VAL.nbRot; i++) {
					   #ifndef ADCP_DEVICE
printf("Rotamer %d\n", i);
#endif
					   for (j=0; j<VAL.nbAtoms; j++) {
					   #ifndef ADCP_DEVICE
printf("  %c %f %f %f\n",VAL.atypes[j], VAL.coords[(i)*nbAtoms+(j)][0],
					   VAL.coords[(i)*nbAtoms+(j)][1], VAL.coords[(i)*nbAtoms+(j)][2]);
#endif
					   }
					   }
					   */
						      /* compute matrix to align canonical TYR rotamer to 1crn:TYR29 backbone */
	float score	= 0.0;
	float bestScore = 99999.0;
	float randx, randy, randz;

	int nbHeavyAtoms = 0;

	for (int nn = 0; nn < nbAtoms; nn++) {
		if (atypes[nn] != 3)
			nbHeavyAtoms++;
	}
	/*scan a little bit more space, number of random trials*/
	for (int pertInd = 0; pertInd < numRand; pertInd++) {
		if (pertInd != 0) {
			randx = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			randy = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			randz = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			N[0]  = a->n[0] + randx - 0.25;
			N[1]  = a->n[1] + randy - 0.25;
			N[2]  = a->n[2] + randz - 0.25;
		}

		//N[3] = { a->n[0] + randx - 0.5, a->n[1] + randy - 0.5, a->n[2] + randz - 0.5 }
		normalizedVector(N, CA, v1); /* X vec3 */
					     /* printf("V1 %f %f %f %f\n", v1[0], v1[1], v1[2], v1[0]*v1[0]+ v1[1]*v1[1]+ v1[2]*v1[2]); */
		normalizedVector(CA, CB, v3);
		/* printf("V3 %f %f %f %f\n", v3[0], v3[1], v3[2], v3[0]*v3[0]+ v3[1]*v3[1]+ v3[2]*v3[2]); */
		vectorProduct(v3, v1, v2); /* Y vec3*/
					   /* printf("V2 %f %f %f %f\n", v2[0], v2[1], v2[2], v2[0]*v2[0]+ v2[1]*v2[1]+ v2[2]*v2[2]); */
#ifdef ADCP_DEVICE
		/* A1 5.1 nanbits follow-up: on this stack sycl::sqrt(negative
		   float) mints exactly 0x7FFFFFFF, the poison signature.  Catch
		   the first sqrt argument here that is negative or not a finite
		   float, with its bits.  Slots 188..190, latch 188. */
		if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL && adcp_snap[188] == -12345.0) {
			double sarg = (double)(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
			float sargf = (float)sarg;
			if (!(sargf >= 0.0f) || adcp_bad_fp64((double)sargf)) {
				unsigned sb;
				__builtin_memcpy(&sb, &sargf, sizeof sb);
				adcp_snap[188] = 2.0;		/* site 2: v2 normalization */
				adcp_snap[189] = sarg;
				adcp_snap[190] = (double)sb;
			}
		}
#endif
		n = 1. / sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
		for (i = 0; i < 3; i++)
			v2[i] = v2[i] * n;
		vectorProduct(v1, v2, v3); /* Z vec3*/
#ifdef ADCP_DEVICE
		if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL && adcp_snap[188] == -12345.0) {
			double sarg = (double)(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
			float sargf = (float)sarg;
			if (!(sargf >= 0.0f) || adcp_bad_fp64((double)sargf)) {
				unsigned sb;
				__builtin_memcpy(&sb, &sargf, sizeof sb);
				adcp_snap[188] = 3.0;		/* site 3: v3 renormalization */
				adcp_snap[189] = sarg;
				adcp_snap[190] = (double)sb;
			}
		}
#endif
		n = 1. / sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
		for (i = 0; i < 3; i++)
			v3[i] = v3[i] * n;
		/* printf("V3 %f %f %f %f\n", v3[0], v3[1], v3[2], v3[0]*v3[0]+ v3[1]*v3[1]+ v3[2]*v3[2]); */
		/* xform matrix */
		for (i = 0; i < 3; i++) {
			mat[i][0] = v1[i];
			mat[i][1] = v2[i];
			mat[i][2] = v3[i];
			mat[i][3] = CA[i];
		}
#ifdef ADCP_DEVICE
		/* A1 5.1: classify the first non-finite quantity in the frame
		   chain.  Stage codes: 4 = v1 bad, 5 = v2 bad, 6 = v3 bad,
		   1 = mat bad with v* finite (mint inside the fill/normalize).
		   Dump: mat (121..129, 164..166), v1/v2/v3 (269..277), the live
		   N/CA/CB float triples (278..286), latch+stage in 148. */
		if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL && adcp_snap[148] == -12345.0) {
			int stage = 0;
			const float *mf = (const float *)mat;
			if (adcp_bad_fp64((double)v1[0]) || adcp_bad_fp64((double)v1[1]) || adcp_bad_fp64((double)v1[2]))
				stage = 4;
			else if (adcp_bad_fp64((double)v2[0]) || adcp_bad_fp64((double)v2[1]) || adcp_bad_fp64((double)v2[2]))
				stage = 5;
			else if (adcp_bad_fp64((double)v3[0]) || adcp_bad_fp64((double)v3[1]) || adcp_bad_fp64((double)v3[2]))
				stage = 6;
			else {
				for (int a = 0; a < 12; a++)
					if (adcp_bad_fp64((double)mf[a])) {
						stage = 1;
						break;
					}
			}
			if (stage) {
				for (int a = 0; a < 12; a++)
					adcp_snap[a < 9 ? 121 + a : 164 + (a - 9)] = (double)mf[a];
				for (int a = 0; a < 3; a++) {
					adcp_snap[269 + a] = v1[a];
					adcp_snap[272 + a] = v2[a];
					adcp_snap[275 + a] = v3[a];
					adcp_snap[278 + a] = N[a];
					adcp_snap[281 + a] = CA[a];
					adcp_snap[284 + a] = CB[a];
				}
				adcp_snap[149] = (double)pertInd;
				adcp_snap[148] = (double)stage;
			}
		}
#endif
		/*
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[0][0],mat[0][1],mat[0][2],mat[0][3]);
#endif
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[1][0],mat[1][1],mat[1][2],mat[1][3]);
#endif
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[2][0],mat[2][1],mat[2][2],mat[2][3]);
#endif
		*/
		/* apply transformation to canonical all rot side chains coordinates */
		score = 0.0;

		for (i = 0; i < nbRot; i++) {
			score		   = 0.0;
			sideChainCenter[0] = 0.0;
			sideChainCenter[1] = 0.0;
			sideChainCenter[2] = 0.0;
			for (j = 0; j < nbAtoms; j++) {
				//fprintf(stderr, "test type %i score %g \n", atypes[i], score);
				tc[i][j][0] = mat[0][0] * coords[(i)*nbAtoms+(j)][0] + mat[0][1] * coords[(i)*nbAtoms+(j)][1] + mat[0][2] * coords[(i)*nbAtoms+(j)][2] + mat[0][3];
				tc[i][j][1] = mat[1][0] * coords[(i)*nbAtoms+(j)][0] + mat[1][1] * coords[(i)*nbAtoms+(j)][1] + mat[1][2] * coords[(i)*nbAtoms+(j)][2] + mat[1][3];
				tc[i][j][2] = mat[2][0] * coords[(i)*nbAtoms+(j)][0] + mat[2][1] * coords[(i)*nbAtoms+(j)][1] + mat[2][2] * coords[(i)*nbAtoms+(j)][2] + mat[2][3];
#ifdef ADCP_DEVICE
				/* A1 5.1: the mint site.  Stage 2 = the coords row is
				   already non-finite (library), 3 = mat and coords are
				   finite yet tc is not (arithmetic).  Dump mat, the
				   coords row, the minted tc with bits, and the frames.
				   Latch 148 shared with the post-mat stage probe. */
				if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL && adcp_snap[148] == -12345.0
				    && (adcp_bad_fp64((double)tc[i][j][0]) || adcp_bad_fp64((double)tc[i][j][1]) || adcp_bad_fp64((double)tc[i][j][2]))) {
					int stage = 3;
					const float *mf = (const float *)mat;
					for (int a = 0; a < 12; a++)
						if (adcp_bad_fp64((double)mf[a])) {
							stage = 1;
							break;
						}
					if (stage == 3)
						for (int a = 0; a < 3; a++)
							if (adcp_bad_fp64(coords[(size_t)i * nbAtoms + j][a])) {
								stage = 2;
								break;
							}
					for (int a = 0; a < 12; a++)
						adcp_snap[a < 9 ? 121 + a : 164 + (a - 9)] = (double)mf[a];
					for (int a = 0; a < 3; a++)
						adcp_snap[167 + a] = coords[(size_t)i * nbAtoms + j][a];
					for (int a = 0; a < 3; a++) {
						unsigned tb;
						__builtin_memcpy(&tb, &tc[i][j][a], sizeof tb);
						adcp_snap[263 + a] = tc[i][j][a];
						adcp_snap[266 + a] = (double)tb;
					}
					for (int a = 0; a < 3; a++) {
						adcp_snap[269 + a] = v1[a];
						adcp_snap[272 + a] = v2[a];
						adcp_snap[275 + a] = v3[a];
						adcp_snap[278 + a] = N[a];
						adcp_snap[281 + a] = CA[a];
						adcp_snap[284 + a] = CB[a];
					}
					adcp_snap[149] = (double)i + (double)j * 0.001;
					adcp_snap[148] = (double)stage;
				}
#endif
				//fprintf(stderr, "test type %i\n", atypes[i]);
				if (atypes[j] != 3) {
					sideChainCenter[0] += tc[i][j][0];
					sideChainCenter[1] += tc[i][j][1];
					sideChainCenter[2] += tc[i][j][2];
				}

				score += gridenergy(tc[i][j][0], tc[i][j][1], tc[i][j][2], atypes[j], charges[j]);
				//fprintf(stderr, "test nbROT %i type %i score %g \n", i, atypes[j], score);
			}
			if (score < bestScore) {
				bestScore	       = score;
				a->SCRot	       = i;
				bestSideChainCenter[0] = sideChainCenter[0] / nbHeavyAtoms;
				bestSideChainCenter[1] = sideChainCenter[1] / nbHeavyAtoms;
				bestSideChainCenter[2] = sideChainCenter[2] / nbHeavyAtoms;
			}
		}
	}

	switch (a->id) {
	case 'I':
		a->g[0]	 = (tc[a->SCRot][0][0] + tc[a->SCRot][1][0]) / 2;
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1]	 = (tc[a->SCRot][0][1] + tc[a->SCRot][1][1]) / 2;
		a->g[2]	 = (tc[a->SCRot][0][2] + tc[a->SCRot][1][2]) / 2;
		a->g2[0] = tc[a->SCRot][2][0];
		a->g2[1] = tc[a->SCRot][2][1];
		a->g2[2] = tc[a->SCRot][2][2];
		break;
	case 'S':
		a->g[0] = tc[a->SCRot][0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = tc[a->SCRot][0][1];
		a->g[2] = tc[a->SCRot][0][2];
		break;
	case 'P':
#ifdef ADCP_DEVICE
		/* A1 5.1: the exact float that becomes aat[1].g[0], and the SCRot
		   that selects it -- captured BEFORE the unguarded read, because
		   ADCP_SIDECHAIN_GUARD is not compiled into this build.  Latch
		   153 first-wins; slots 153..159. */
		if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL && adcp_snap[153] == -12345.0) {
			unsigned tb;
			int scr = a->SCRot;
			__builtin_memcpy(&tb, &tc[scr][0][0], sizeof tb);
			adcp_snap[153] = (double)scr;
			adcp_snap[154] = (double)nbRot;
			adcp_snap[155] = (double)tb;
			adcp_snap[156] = tc[scr][0][0];
			adcp_snap[157] = (double)bestScore;
			adcp_snap[158] = (double)score;
		}
#endif
		a->g[0] = tc[a->SCRot][0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = tc[a->SCRot][0][1];
		a->g[2] = tc[a->SCRot][0][2];
		break;
	default:
		a->g[0] = tc[a->SCRot][0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = tc[a->SCRot][0][1];
		a->g[2] = tc[a->SCRot][0][2];
		//a->g[0] = bestSideChainCenter[0];
		//a->g[1] = bestSideChainCenter[1];
		//a->g[2] = bestSideChainCenter[2];
		break;
	}

	//fprintf(stderr, "score %g \n", bestScore);
	//free(tc),free(v1),free(v2),free(v3),free(mat);

	return bestScore;
}

ADCP_DEV_INLINE ADCP_NOINLINE double scoreSideChainNoClash(int nbRot, int nbAtoms, const double *charges, const int *atypes, void *coords_, AA *a, double *setCoords, int ind, int numRand, struct _Chain *chain_rng)
{
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
	/* Same 0-slot guard as scoreSideChain above. */
	if (a->num <= 0 || a->id < 'A' || a->id > 'Z')
		return 0.0;
	if (nbRot <= 0 || nbAtoms <= 0)
		return 0.0;
	{
		const vec3 *av[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
		for (int at = 0; at < 8; at++)
			if (adcp_bad_fp64((*av[at])[0]) || adcp_bad_fp64((*av[at])[1]) || adcp_bad_fp64((*av[at])[2]))
				return 0.0;   /* a poisoned atom contributes nothing */
	}
#endif
#endif
	/* VLA pointer alias: keeps the body below unchanged, and lets callers
	   pass any double[nbRot][nbAtoms][3] without a cast (void* is implicit). */
#if defined(ADCP_DEVICE) && defined(ADCP_F32_LIBS)
	/* A2-M3 lever 1: fp32 library rows keep the whole transform in float. */
	const float (*coords)[3] = (const float (*)[3])coords_;
#else
	double (*coords)[3] = (double (*)[3])coords_;
#endif

#if defined(USE_SYCL) && !defined(ADCP_DEVICE)
	/* One cooperative launch for the whole residue: every perturbation, the
	   transform, the ordered sums and the winner in a single work group.  It
	   draws the perturbations from the engine's rand() in the order the loop
	   below would, so the random stream cannot move, and it is bit-identical
	   to the flat two-kernel path (scripts/sycl/test_coop.cpp).  Falls
	   through to the loop below when the device is not available. */
	if (sycl_score_rotamers_coop_ready(nbRot, nbAtoms)) {
		double coop_best = 0.0;
		double coop_rnd[6];
		int t;

		/* Only drawn once the device path is known to run: a draw followed by
		   a fallback would move the engine's random stream.  Same values, same
		   stream, same order as the loop below. */
		for (t = 0; t < 3 * (numRand - 1); t++)
			coop_rnd[t] = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;

		if (sycl_score_rotamers_coop(nbRot, nbAtoms, &coords[0][0], atypes, charges,
					     a, numRand, setCoords, ind, coop_rnd, 1,
					     &coop_best, NULL, NULL, NULL))
			return coop_best > 90000.0 ? 10.0 : coop_best;
	}
#endif

	int i, j;
	double n; /* used to normalized vectors */
	double sideChainCenter[3];
#if !defined(ADCP_SC_CENTER) || defined(ADCP_DEVICE) || defined(USE_SYCL)
	double bestSideChainCenter[3];
#endif
	float N[3]  = {a->n[0], a->n[1], a->n[2]};    /* coordinates from 1crn.pdb:TYR29:N */
	float CA[3] = {a->ca[0], a->ca[1], a->ca[2]}; /* coordinates from 1crn.pdb:TYR29:CA */
	float CB[3] = {a->cb[0], a->cb[1], a->cb[2]}; /* coordinates from 1crn.pdb:TYR29:CB */
	float v1[3], v2[3], v3[3], mat[3][4];	      /* used to compute xform matrix to align canonical rotamer to amino acid */
#ifndef ADCP_DEVICE
	double residue_rmax = clash_residue_radius(nbRot, nbAtoms, &coords[0][0], a);
	double clash_ca[3] = {CA[0], CA[1], CA[2]};
	clash_soa_build(setCoords, ind, clash_ca[0], clash_ca[1], clash_ca[2], residue_rmax);
#endif
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
	double host_suffix[ADCP_SCRATCH_ATOMS + 1];
	host_suffix[nbAtoms] = 0.0;
	for (int nn = nbAtoms - 1; nn >= 0; nn--)
		host_suffix[nn] = host_suffix[nn + 1] + gridenergy_lower_bound(atypes[nn], charges[nn]);
#endif
#if defined(ADCP_DEVICE)
	float (*tc)[ADCP_SCRATCH_ATOMS][3] = (float (*)[ADCP_SCRATCH_ATOMS][3])((adcp_chain_env(chain_rng) ? adcp_chain_env(chain_rng)->scratch_f32 : adcp_scratch_f32) + ADCP_SCR_F32_OFF_TC);
	/* scratch table persists across calls; the original's fresh VLA read finite
	   stack bytes for unwritten entries, the device pool hands back sNaN
	   patterns instead.  Zero per call so unwritten entries read 0.0. */
	for (int z = 0; z < ADCP_SCRATCH_ROT * ADCP_SCRATCH_ATOMS * 3; z++)
		((float *)tc)[z] = 0.0f;
#elif defined(USE_SYCL)
	float tc[ADCP_SCRATCH_ROT][ADCP_SCRATCH_ATOMS][3];	/* list of transformed coordinates */
#else
	/* Host hot path: only the winner's first three transformed atoms are ever
	   read, so the full table is not materialized.  tcw holds them, recomputed
	   from the final perturbation's matrix after the scan; the matrix entries
	   are hoisted here so the inner loop and that recompute share them. */
	float tcw[3][3] = {{0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}, {0.f, 0.f, 0.f}};
	double m00, m01, m02, m03, m10, m11, m12, m13, m20, m21, m22, m23;
#ifdef ADCP_SC_CENTER
	double bestSideChainCenter[3] = {0.0, 0.0, 0.0};
	double wm00 = 0.0, wm01 = 0.0, wm02 = 0.0, wm03 = 0.0;
	double wm10 = 0.0, wm11 = 0.0, wm12 = 0.0, wm13 = 0.0;
	double wm20 = 0.0, wm21 = 0.0, wm22 = 0.0, wm23 = 0.0;
#endif
#endif
						      /*
					   #ifndef ADCP_DEVICE
printf("VAL, %d atoms %d rotamers\n", VAL.nbAtoms, VAL.nbRot);
#endif
					   for (i=0; i<VAL.nbRot; i++) {
					   #ifndef ADCP_DEVICE
printf("Rotamer %d\n", i);
#endif
					   for (j=0; j<VAL.nbAtoms; j++) {
					   #ifndef ADCP_DEVICE
printf("  %c %f %f %f\n",VAL.atypes[j], VAL.coords[(i)*nbAtoms+(j)][0],
					   VAL.coords[(i)*nbAtoms+(j)][1], VAL.coords[(i)*nbAtoms+(j)][2]);
#endif
					   }
					   }
					   */
						      /* compute matrix to align canonical TYR rotamer to 1crn:TYR29 backbone */
	double score	 = 0.0;
	double bestScore = 99999.0;
	double randx, randy, randz;
	int clash	 = 0;
	int nbHeavyAtoms = 0;

	for (int nn = 0; nn < nbAtoms; nn++) {
		if (atypes[nn] != 3)
			nbHeavyAtoms++;
	}
	/*scan a little bit more space, number of random trials*/
	for (int pertInd = 0; pertInd < numRand; pertInd++) {
		if (pertInd != 0) {
			randx = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			randy = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			randz = 0.5 * adcp_rand(chain_rng) / (double)RAND_MAX;
			N[0]  = a->n[0] + randx - 0.25;
			N[1]  = a->n[1] + randy - 0.25;
			N[2]  = a->n[2] + randz - 0.25;
		}

		//N[3] = { a->n[0] + randx - 0.5, a->n[1] + randy - 0.5, a->n[2] + randz - 0.5 }
		normalizedVector(N, CA, v1); /* X vec3 */
					     /* printf("V1 %f %f %f %f\n", v1[0], v1[1], v1[2], v1[0]*v1[0]+ v1[1]*v1[1]+ v1[2]*v1[2]); */
		normalizedVector(CA, CB, v3);
		/* printf("V3 %f %f %f %f\n", v3[0], v3[1], v3[2], v3[0]*v3[0]+ v3[1]*v3[1]+ v3[2]*v3[2]); */
		vectorProduct(v3, v1, v2); /* Y vec3*/
					   /* printf("V2 %f %f %f %f\n", v2[0], v2[1], v2[2], v2[0]*v2[0]+ v2[1]*v2[1]+ v2[2]*v2[2]); */
		n = 1. / sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
		for (i = 0; i < 3; i++)
			v2[i] = v2[i] * n;
		vectorProduct(v1, v2, v3); /* Z vec3*/
		n = 1. / sqrt(v3[0] * v3[0] + v3[1] * v3[1] + v3[2] * v3[2]);
		for (i = 0; i < 3; i++)
			v3[i] = v3[i] * n;
		/* printf("V3 %f %f %f %f\n", v3[0], v3[1], v3[2], v3[0]*v3[0]+ v3[1]*v3[1]+ v3[2]*v3[2]); */
		/* xform matrix */
		for (i = 0; i < 3; i++) {
			mat[i][0] = v1[i];
			mat[i][1] = v2[i];
			mat[i][2] = v3[i];
			mat[i][3] = CA[i];
		}
		/*
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[0][0],mat[0][1],mat[0][2],mat[0][3]);
#endif
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[1][0],mat[1][1],mat[1][2],mat[1][3]);
#endif
#ifndef ADCP_DEVICE
		printf("%8.3f %8.3f %8.3f %8.3f\n",mat[2][0],mat[2][1],mat[2][2],mat[2][3]);
#endif
		*/
		/* apply transformation to canonical all rot side chains coordinates */

#if defined(USE_SYCL) && !defined(ADCP_DEVICE)
		/* One work-item per rotamer; see sycl_score.cpp.  The device code is a
		   literal transcription of this loop, so scores and transformed
		   coordinates come out identical. */
		static float *h_score = NULL, *h_center = NULL;
		static int h_cap = 0;
		if (nbRot > h_cap) {
			free(h_score);
			free(h_center);
			h_score	 = (float *)malloc((size_t)nbRot * sizeof(float));
			h_center = (float *)malloc((size_t)nbRot * 3 * sizeof(float));
			h_cap	 = nbRot;
		}
		/* Tell the device which library this is: everything libs_init
		   uploaded is already resident, so a recognised library means the
		   call sends only setCoords. */
		sycl_score_rotamers(nbRot, nbAtoms, &coords[0][0], atypes, charges,
				    (const float(*)[4])mat, setCoords, ind,
				    &tc[0][0][0], h_score, h_center,
				    sycl_lib_index(&coords[0][0], atypes, charges));
		for (i = 0; i < nbRot; i++) {
			score = h_score[i];
			if (score < bestScore) {
				bestScore	       = score;
				a->SCRot	       = i;
				bestSideChainCenter[0] = h_center[i * 3 + 0] / nbHeavyAtoms;
				bestSideChainCenter[1] = h_center[i * 3 + 1] / nbHeavyAtoms;
				bestSideChainCenter[2] = h_center[i * 3 + 2] / nbHeavyAtoms;
			}
		}
#else
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
		/* Hoist the transform matrix entries: the products still happen in
		   double, exactly as mat[a][b] * coords[..] did with the float
		   promoted per term, so the rounded float coordinates do not move. */
		m00 = mat[0][0]; m01 = mat[0][1]; m02 = mat[0][2]; m03 = mat[0][3];
		m10 = mat[1][0]; m11 = mat[1][1]; m12 = mat[1][2]; m13 = mat[1][3];
		m20 = mat[2][0]; m21 = mat[2][1]; m22 = mat[2][2]; m23 = mat[2][3];
#endif
		/* suffix[j] = sum of the lower bounds of atoms j..nbAtoms-1.  A rotamer
		   whose running score already exceeds bestScore minus that remainder
		   cannot win, so the scan can stop early without changing any result. */
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
		double *suffix = host_suffix;
#elif defined(ADCP_DEVICE)
		double *suffix = (adcp_chain_env(chain_rng) ? adcp_chain_env(chain_rng)->scratch_f64 : adcp_scratch_f64) + ADCP_SCR_OFF_SUFFIX;
		suffix[nbAtoms] = 0.0;
		for (int nn = nbAtoms - 1; nn >= 0; nn--)
			suffix[nn] = suffix[nn + 1] + gridenergy_lower_bound(atypes[nn], charges[nn]);
#else
		double suffix[ADCP_SCRATCH_ATOMS + 1];
		suffix[nbAtoms] = 0.0;
		for (int nn = nbAtoms - 1; nn >= 0; nn--)
			suffix[nn] = suffix[nn + 1] + gridenergy_lower_bound(atypes[nn], charges[nn]);
#endif

#if !defined(ADCP_DEVICE) && !defined(USE_SYCL) && defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
		int rotCount = 0;
#endif
		for (i = 0; i < nbRot; i++) {
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL) && defined(ADCP_ROTAMER_CAP) && (ADCP_ROTAMER_CAP > 0)
			if (nbRot > ADCP_ROTAMER_CAP) {
				i = adcp_rand(chain_rng) % nbRot;
				rotCount++;
				if (rotCount > ADCP_ROTAMER_CAP)
					break;
			}
#endif
			score		   = 0.0;
			clash		   = 0;
			int pruned = 0;	/* set once the bound proves this rotamer cannot win */
#if defined(ADCP_DEVICE) || defined(USE_SYCL)
			sideChainCenter[0] = 0.0;
			sideChainCenter[1] = 0.0;
			sideChainCenter[2] = 0.0;
#endif
			for (j = 0; j < nbAtoms; j++) {
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
				/* Host hot path: transform one atom at a time and stop this
				   rotamer as soon as the pruning bound proves it cannot win.
				   The old table kept writing the remaining atoms of a pruned
				   rotamer only so tc[a->SCRot] would be complete for the
				   final switch; tcw now covers that. */
				const double *cr = coords[(i)*nbAtoms+(j)];
				float tx = (float)(m00 * cr[0] + m01 * cr[1] + m02 * cr[2] + m03);
				float ty = (float)(m10 * cr[0] + m11 * cr[1] + m12 * cr[2] + m13);
				float tz = (float)(m20 * cr[0] + m21 * cr[1] + m22 * cr[2] + m23);
					if (atypes[j] != 3) { // ignore H atoms when calculating center of side chain
						clash = checkClash(tx, ty, tz, setCoords, ind);
						if (clash) {
							score += 6.5;
							if (score + suffix[j] >= bestScore) {
								pruned = 1;
								break;
							}
						}
					}


				score += gridenergy_core(&g_map, tx, ty, tz, atypes[j], charges[j]);
				if (score + suffix[j + 1] >= bestScore) {
					pruned = 1;	/* cannot beat the incumbent */
					break;
				}
#else
				//fprintf(stderr, "test type %i score %g \n", atypes[i], score);
				tc[i][j][0] = mat[0][0] * coords[(i)*nbAtoms+(j)][0] + mat[0][1] * coords[(i)*nbAtoms+(j)][1] + mat[0][2] * coords[(i)*nbAtoms+(j)][2] + mat[0][3];
				tc[i][j][1] = mat[1][0] * coords[(i)*nbAtoms+(j)][0] + mat[1][1] * coords[(i)*nbAtoms+(j)][1] + mat[1][2] * coords[(i)*nbAtoms+(j)][2] + mat[1][3];
				tc[i][j][2] = mat[2][0] * coords[(i)*nbAtoms+(j)][0] + mat[2][1] * coords[(i)*nbAtoms+(j)][1] + mat[2][2] * coords[(i)*nbAtoms+(j)][2] + mat[2][3];
#ifdef ADCP_DEVICE
				if (adcp_nan != NULL && *adcp_nan < 0 && adcp_snap != NULL
				    && (adcp_bad_fp64((double)tc[i][j][0]) || adcp_bad_fp64((double)tc[i][j][1]) || adcp_bad_fp64((double)tc[i][j][2]))) {
					/* first non-finite float born in the transform: dump the
					   matrix, the two frames that built it and the coords row */
					adcp_snap[130] = (double)i;
					adcp_snap[131] = (double)j;
					{
						/* mat is float[3][4]: read the floats one by one.
						   The old ((const double *)mat)[a] reinterpreted 12
						   floats as 6 doubles and then read 6 doubles past
						   the object -- garbage in the dump. */
						const float *mf = (const float *)mat;
						for (int a = 0; a < 12; a++)
							adcp_snap[132 + a] = (double)mf[a];
					}
					for (int a = 0; a < 3; a++)
						adcp_snap[144 + a] = coords[(size_t)i * nbAtoms + j][a];
					for (int a = 0; a < 3; a++)
						adcp_snap[147 + a] = mat[0][a];
					adcp_snap[150] = tc[i][j][0];
					adcp_snap[151] = (double)a->num;
					adcp_snap[152] = (double)nbRot;
				}
#endif
				//fprintf(stderr, "test type %i\n", atypes[i]);
				if (pruned)
					continue;	/* coordinates are still needed for tc[a->SCRot] */
				if (atypes[j] != 3) { // ignore H atoms when calculating center of side chain
					sideChainCenter[0] += tc[i][j][0];
					sideChainCenter[1] += tc[i][j][1];
					sideChainCenter[2] += tc[i][j][2];
					clash = checkClash(tc[i][j][0], tc[i][j][1], tc[i][j][2], setCoords, ind);
					if (clash)
						score += 6.5;
				}

				score += gridenergy(tc[i][j][0], tc[i][j][1], tc[i][j][2], atypes[j], charges[j]);
				if (score + suffix[j + 1] >= bestScore)
					pruned = 1;	/* cannot beat the incumbent */
#endif
			}
			//fprintf(stderr, "num %d id %c test nbROT %i type %i score %g \n",a->num,a->id, i, atypes[j], score);
			//if (clash) break;
			/* j == nbAtoms means the scan was not pruned, i.e. score is a
			   complete score; a pruned rotamer's partial score is meaningless. */
			if (!pruned && score < bestScore) {
				bestScore	       = score;
				a->SCRot	       = i;
#if !defined(ADCP_DEVICE) && !defined(USE_SYCL) && defined(ADCP_SC_CENTER)
				wm00 = m00; wm01 = m01; wm02 = m02; wm03 = m03;
				wm10 = m10; wm11 = m11; wm12 = m12; wm13 = m13;
				wm20 = m20; wm21 = m21; wm22 = m22; wm23 = m23;
#endif
#if defined(ADCP_DEVICE) || defined(USE_SYCL)
				bestSideChainCenter[0] = sideChainCenter[0] / nbHeavyAtoms;
				bestSideChainCenter[1] = sideChainCenter[1] / nbHeavyAtoms;
				bestSideChainCenter[2] = sideChainCenter[2] / nbHeavyAtoms;
#endif
			}
		}
#endif
	}

#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
	/* The switch below reads the winner's first three transformed atoms.  With
	   the tc table gone they are recomputed from the final perturbation's
	   matrix -- exactly the last value the table would have held, since the
	   table was overwritten on every perturbation. */
	if (bestScore <= 90000.0) {
#ifdef ADCP_SC_CENTER
		if (nbHeavyAtoms > 0) {
			double scx = 0.0, scy = 0.0, scz = 0.0;
			for (int jj = 0; jj < nbAtoms; jj++) {
				if (atypes[jj] != 3) {
					const double *cr = coords[(a->SCRot) * nbAtoms + jj];
					scx += (double)(float)(wm00 * cr[0] + wm01 * cr[1] + wm02 * cr[2] + wm03);
					scy += (double)(float)(wm10 * cr[0] + wm11 * cr[1] + wm12 * cr[2] + wm13);
					scz += (double)(float)(wm20 * cr[0] + wm21 * cr[1] + wm22 * cr[2] + wm23);
				}
			}
			bestSideChainCenter[0] = scx / nbHeavyAtoms;
			bestSideChainCenter[1] = scy / nbHeavyAtoms;
			bestSideChainCenter[2] = scz / nbHeavyAtoms;
		}
#endif
		for (int jj = 0; jj < 3 && jj < nbAtoms; jj++) {
			const double *cr = coords[(a->SCRot) * nbAtoms + jj];
			tcw[jj][0] = (float)(m00 * cr[0] + m01 * cr[1] + m02 * cr[2] + m03);
			tcw[jj][1] = (float)(m10 * cr[0] + m11 * cr[1] + m12 * cr[2] + m13);
			tcw[jj][2] = (float)(m20 * cr[0] + m21 * cr[1] + m22 * cr[2] + m23);
		}
	}
#endif

	if (bestScore > 90000) {
#ifdef ADCP_FIX_OUTOFBOX
		return 1000.0;
#else
		return 10.0;
#endif
	}


#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
#define ADCP_WIN_TC tcw
#else
#define ADCP_WIN_TC tc[a->SCRot]
#endif
	switch (a->id) {
	case 'I':
		a->g[0]	 = (ADCP_WIN_TC[0][0] + ADCP_WIN_TC[1][0]) / 2;
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1]	 = (ADCP_WIN_TC[0][1] + ADCP_WIN_TC[1][1]) / 2;
		a->g[2]	 = (ADCP_WIN_TC[0][2] + ADCP_WIN_TC[1][2]) / 2;
		a->g2[0] = ADCP_WIN_TC[2][0];
		a->g2[1] = ADCP_WIN_TC[2][1];
		a->g2[2] = ADCP_WIN_TC[2][2];
		break;
	case 'S':
		a->g[0] = ADCP_WIN_TC[0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = ADCP_WIN_TC[0][1];
		a->g[2] = ADCP_WIN_TC[0][2];
		break;
	case 'P':
		a->g[0] = ADCP_WIN_TC[0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = ADCP_WIN_TC[0][1];
		a->g[2] = ADCP_WIN_TC[0][2];
		break;
	case 'T':
		a->g[0]	 = ADCP_WIN_TC[1][0];
		a->g[1]	 = ADCP_WIN_TC[1][1];
		a->g[2]	 = ADCP_WIN_TC[1][2];
		a->g2[0] = ADCP_WIN_TC[0][0];
		a->g2[1] = ADCP_WIN_TC[0][1];
		a->g2[2] = ADCP_WIN_TC[0][2];
		break;
	case 'V':
		a->g[0]	 = ADCP_WIN_TC[1][0];
		a->g[1]	 = ADCP_WIN_TC[1][1];
		a->g[2]	 = ADCP_WIN_TC[1][2];
		a->g2[0] = ADCP_WIN_TC[0][0];
		a->g2[1] = ADCP_WIN_TC[0][1];
		a->g2[2] = ADCP_WIN_TC[0][2];
		break;
	default:
#ifdef ADCP_SC_CENTER
		a->g[0] = bestSideChainCenter[0];
		a->g[1] = bestSideChainCenter[1];
		a->g[2] = bestSideChainCenter[2];
#else
		a->g[0] = ADCP_WIN_TC[0][0];
#ifdef ADCP_SIDECHAIN_GUARD
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0 && adcp_snap[173] == 0
		    && (a->SCRot < 0 || a->SCRot >= nbRot)) {
			adcp_snap[170] = a->SCRot;
			adcp_snap[171] = nbRot;
			adcp_snap[172] = nbAtoms;
			adcp_snap[174] = (double)a->id;
			adcp_snap[175] = (double)a->num;
			adcp_snap[173] = 1;	/* first capture only; the nan cell is already taken */
		}
		if (a->SCRot < 0)
			a->SCRot = 0;
		if (a->SCRot >= nbRot)
			a->SCRot = nbRot - 1;
#endif
#endif
#ifdef ADCP_DEVICE
		if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
			adcp_snap[173] += 1;	/* the clamp fired */
		}
#endif
		a->g[1] = ADCP_WIN_TC[0][1];
		a->g[2] = ADCP_WIN_TC[0][2];
		//a->g[0] = bestSideChainCenter[0];
		//a->g[1] = bestSideChainCenter[1];
		//a->g[2] = bestSideChainCenter[2];
#endif
		break;
	}

#undef ADCP_WIN_TC
	//fprintf(stderr, "score %g \n", bestScore);
	//free(tc),free(v1),free(v2),free(v3),free(mat);

	return bestScore;
}

ADCP_DEV_INLINE int checkClash(double x, double y, double z, double *setCoords, int ind)
{
#ifndef ADCP_DEVICE
	/* The host keeps a transposed copy of setCoords and scans it branchlessly
	   so the compiler can vectorise.  A device never builds that copy, so the
	   SoA state is host-only and must not be compiled there. */
	struct clash_state cs;

	cs.sx = g_sx; cs.sy = g_sy; cs.sz = g_sz;
	cs.n = g_sn; cs.n4 = g_sn4; cs.valid = g_svalid;
	for (int c = 0; c < 3; c++) {
		cs.smin[c] = g_smin[c];
		cs.smax[c] = g_smax[c];
	}
	if (cs.valid) {
#ifdef CLASH_F32_CPU
		if (x < cs.smin[0] || x > cs.smax[0] ||
		    y < cs.smin[1] || y > cs.smax[1] ||
		    z < cs.smin[2] || z > cs.smax[2])
			return 0;
		/* Measured 1.63x SLOWER than the fp64 scan on a 40-core Xeon node
		   (15.2 s -> 24.7 s over 50,000 steps, bit-identical output), so it
		   is off by default.  A CPU issues fp64 and fp32 at the same rate
		   and only the width differs, while the bound costs about ten extra
		   vector instructions per batch: 2.5 instructions per point for the
		   fp64 scan against ~3.9 for this one, which is the 1.63x.  It pays
		   only where fp64 is starved, i.e. on the device
		   (clash_scan_f32(), where it is worth 32%).  docs/stage3a.md 10. */
		const int h = clash_query_f32(&cs, x, y, z);

		return h >= 0 ? h : clash_query(&cs, x, y, z);
#else
		return clash_query(&cs, x, y, z);
#endif
	}
#endif
	return clash_scan(x, y, z, setCoords, ind);
}



ADCP_DEV_INLINE int getindex_core(const struct map_state *gmp, int x, int y, int z)
{
	return (z * gmp->NX * gmp->NY + y * gmp->NX + x);
}

#if !defined(ADCP_DEVICE) && !defined(USE_SYCL)
/* Keep the infrequent penalty and diagnostic path out of the interpolation. */
static ADCP_COLD_NOINLINE double gridenergy_outofbox_host(const struct map_state *gmp,
						     double exactGridX, double exactGridY, double exactGridZ)
{
	double erg = 0.0;
#ifdef ADCP_FIX_OUTOFBOX
	int outofBox = 0;
	double outofBoxPen = 0.0;
	if (exactGridX <= 0.0 || exactGridX >= gmp->gridMaxX) {
		double outD = (exactGridX <= 0.0) ? (-exactGridX) : (exactGridX - gmp->gridMaxX);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (exactGridY <= 0.0 || exactGridY >= gmp->gridMaxY) {
		double outD = (exactGridY <= 0.0) ? (-exactGridY) : (exactGridY - gmp->gridMaxY);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (exactGridZ <= 0.0 || exactGridZ >= gmp->gridMaxZ) {
		double outD = (exactGridZ <= 0.0) ? (-exactGridZ) : (exactGridZ - gmp->gridMaxZ);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (outofBox)
		return erg > 10000.0 ? 10000.0 : (erg / 100.0);
#else
	int lowLowLowIndex = getindex_core(gmp, (int)exactGridX, (int)exactGridY, (int)exactGridZ);
	if (lowLowLowIndex < 0 || lowLowLowIndex > gmp->gridTotal)
		return 0;

	int outofBox = 0;
	double outofBoxPen = 0.0;
	if (exactGridX < 0 || exactGridX > gmp->gridMaxX) {
		outofBoxPen = ((exactGridX - gmp->NX / 2) * (exactGridX - gmp->NX / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			fprintf(stderr, "xX %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridY < 0 || exactGridY > gmp->gridMaxY) {
		outofBoxPen = ((exactGridY - gmp->NY / 2) * (exactGridY - gmp->NY / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			fprintf(stderr, "X %g yY %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridZ < 0 || exactGridZ > gmp->gridMaxZ) {
		outofBoxPen = ((exactGridZ - gmp->NZ / 2) * (exactGridZ - gmp->NZ / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			fprintf(stderr, "X %g Y %g zZ %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (outofBox)
		return erg;
#endif
	return 0.0;
}

static ADCP_COLD_NOINLINE void gridenergy_bad_host(const struct map_state *gmp,
						   int i, double erg, double perAtomtype,
						   double deSolv, double eStatic,
						   int lowLowLowIndex,
						   double exactGridX, double exactGridY, double exactGridZ,
						   double X, double Y, double Z)
{
	fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", i, erg, perAtomtype, deSolv, eStatic);
	if (perAtomtype != 0) {
		int llh = lowLowLowIndex + gmp->planeXY;
		int lhl = lowLowLowIndex + gmp->NX;
		int lhh = llh + gmp->NX;
		adcp_map_t *mapvalue = gmp->gridmapvalues[i];
		fprintf(stderr, "exenergy %g atom %g estatic %g des %g %g %g %g %g \n",
			mapvalue[lowLowLowIndex], mapvalue[llh], mapvalue[lhl], mapvalue[lhh],
			mapvalue[lowLowLowIndex + 1], mapvalue[llh + 1],
			mapvalue[lhl + 1], mapvalue[lhh + 1]);
		fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
		fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
		stop("baddd");
	}
	fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
	fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
}

static inline double gridenergy_core(const struct map_state *gmp,
				     double X, double Y, double Z, int i, double charge)
{
	/* Precomputed invSpacing eliminates three 14-cycle vdivsd operations per
	   atom while preserving golden bit-identity on GCC and Intel icx. */
	double exactGridX = (X - gmp->centerX) * gmp->invSpacing + gmp->gridHalfX;
	double exactGridY = (Y - gmp->centerY) * gmp->invSpacing + gmp->gridHalfY;
	double exactGridZ = (Z - gmp->centerZ) * gmp->invSpacing + gmp->gridHalfZ;
	int lowGridX = (int)exactGridX, lowGridY = (int)exactGridY, lowGridZ = (int)exactGridZ;
#ifdef ADCP_FIX_OUTOFBOX
	if (__builtin_expect(exactGridX <= 0.0 || exactGridX >= gmp->gridMaxX ||
			     exactGridY <= 0.0 || exactGridY >= gmp->gridMaxY ||
			     exactGridZ <= 0.0 || exactGridZ >= gmp->gridMaxZ, 0))
		return gridenergy_outofbox_host(gmp, exactGridX, exactGridY, exactGridZ);
	int lowLowLowIndex = getindex_core(gmp, lowGridX, lowGridY, lowGridZ);
#else
	int lowLowLowIndex = getindex_core(gmp, lowGridX, lowGridY, lowGridZ);
	if (__builtin_expect(lowLowLowIndex < 0 || lowLowLowIndex > gmp->gridTotal ||
			     exactGridX < 0 || exactGridX > gmp->gridMaxX ||
			     exactGridY < 0 || exactGridY > gmp->gridMaxY ||
			     exactGridZ < 0 || exactGridZ > gmp->gridMaxZ, 0))
		return gridenergy_outofbox_host(gmp, exactGridX, exactGridY, exactGridZ);
#endif

	adcp_ge_t highFracX = exactGridX - lowGridX,
		  highFracY = exactGridY - lowGridY,
		  highFracZ = exactGridZ - lowGridZ;
	adcp_ge_t lowFracX = 1. - highFracX,
		  lowFracY = 1. - highFracY,
		  lowFracZ = 1. - highFracZ;
	adcp_ge_t lowLowLowFrac = lowFracX * lowFracY * lowFracZ,
		   lowLowHighFrac = lowFracX * lowFracY * highFracZ,
		   lowHighLowFrac = lowFracX * highFracY * lowFracZ,
		   lowHighHighFrac = lowFracX * highFracY * highFracZ,
		   highLowLowFrac = highFracX * lowFracY * lowFracZ,
		   highLowHighFrac = highFracX * lowFracY * highFracZ,
		   highHighLowFrac = highFracX * highFracY * lowFracZ,
		   highHighHighFrac = highFracX * highFracY * highFracZ;

	double abscharge = (charge >= 0. ? charge : -charge);
	double perAtomtype, deSolv, eStatic;
	const adcp_map_t *mv = gmp->gridmapvalues[i];
	const adcp_map_t *ed = gmp->edmap;
	int c000 = lowLowLowIndex, c001 = c000 + gmp->planeXY;
	int c010 = c000 + gmp->NX, c011 = c001 + gmp->NX;
	int c100 = c000 + 1, c101 = c001 + 1, c110 = c010 + 1, c111 = c011 + 1;
#if !defined(ADCP_F32_MAPS) && !defined(ADCP_F32_GE) && defined(__SSE2__)
	/* Fused 128-bit SIMD evaluation of interleaved {e, d} corners: preserves
	   exact IEEE-754 left-to-right addition order in both lanes while cutting
	   cache lines from 12 to 8 and halving eStatic/deSolv vector ops. */
	perAtomtype = lowLowLowFrac * mv[c000] + lowLowHighFrac * mv[c001] +
		      lowHighLowFrac * mv[c010] + lowHighHighFrac * mv[c011] +
		      highLowLowFrac * mv[c100] + highLowHighFrac * mv[c101] +
		      highHighLowFrac * mv[c110] + highHighHighFrac * mv[c111];
	__m128d ed_acc = _mm_mul_pd(_mm_set1_pd(lowLowLowFrac), _mm_loadu_pd(ed + 2 * c000));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(lowLowHighFrac), _mm_loadu_pd(ed + 2 * c001)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(lowHighLowFrac), _mm_loadu_pd(ed + 2 * c010)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(lowHighHighFrac), _mm_loadu_pd(ed + 2 * c011)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(highLowLowFrac), _mm_loadu_pd(ed + 2 * c100)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(highLowHighFrac), _mm_loadu_pd(ed + 2 * c101)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(highHighLowFrac), _mm_loadu_pd(ed + 2 * c110)));
	ed_acc = _mm_add_pd(ed_acc, _mm_mul_pd(_mm_set1_pd(highHighHighFrac), _mm_loadu_pd(ed + 2 * c111)));
	__m128d ed_res = _mm_mul_pd(_mm_set_pd(abscharge, charge), ed_acc);
	eStatic = _mm_cvtsd_f64(ed_res);
	deSolv  = _mm_cvtsd_f64(_mm_unpackhi_pd(ed_res, ed_res));
#elif defined(ADCP_F32_GE)
	adcp_ge_t s_pt =
		lowLowLowFrac * (adcp_ge_t)mv[c000] + lowLowHighFrac * (adcp_ge_t)mv[c001] +
		lowHighLowFrac * (adcp_ge_t)mv[c010] + lowHighHighFrac * (adcp_ge_t)mv[c011] +
		highLowLowFrac * (adcp_ge_t)mv[c100] + highLowHighFrac * (adcp_ge_t)mv[c101] +
		highHighLowFrac * (adcp_ge_t)mv[c110] + highHighHighFrac * (adcp_ge_t)mv[c111];
	adcp_ge_t s_es =
		lowLowLowFrac * (adcp_ge_t)ed[2 * c000] + lowLowHighFrac * (adcp_ge_t)ed[2 * c001] +
		lowHighLowFrac * (adcp_ge_t)ed[2 * c010] + lowHighHighFrac * (adcp_ge_t)ed[2 * c011] +
		highLowLowFrac * (adcp_ge_t)ed[2 * c100] + highLowHighFrac * (adcp_ge_t)ed[2 * c101] +
		highHighLowFrac * (adcp_ge_t)ed[2 * c110] + highHighHighFrac * (adcp_ge_t)ed[2 * c111];
	adcp_ge_t s_ds =
		lowLowLowFrac * (adcp_ge_t)ed[2 * c000 + 1] + lowLowHighFrac * (adcp_ge_t)ed[2 * c001 + 1] +
		lowHighLowFrac * (adcp_ge_t)ed[2 * c010 + 1] + lowHighHighFrac * (adcp_ge_t)ed[2 * c011 + 1] +
		highLowLowFrac * (adcp_ge_t)ed[2 * c100 + 1] + highLowHighFrac * (adcp_ge_t)ed[2 * c101 + 1] +
		highHighLowFrac * (adcp_ge_t)ed[2 * c110 + 1] + highHighHighFrac * (adcp_ge_t)ed[2 * c111 + 1];
	perAtomtype = (double)s_pt;
	eStatic = (double)((adcp_ge_t)charge * s_es);
	deSolv  = (double)((adcp_ge_t)abscharge * s_ds);
#else
	perAtomtype = lowLowLowFrac * mv[c000] + lowLowHighFrac * mv[c001] +
		      lowHighLowFrac * mv[c010] + lowHighHighFrac * mv[c011] +
		      highLowLowFrac * mv[c100] + highLowHighFrac * mv[c101] +
		      highHighLowFrac * mv[c110] + highHighHighFrac * mv[c111];
	eStatic = charge * (lowLowLowFrac * ed[2 * c000] + lowLowHighFrac * ed[2 * c001] +
			    lowHighLowFrac * ed[2 * c010] + lowHighHighFrac * ed[2 * c011] +
			    highLowLowFrac * ed[2 * c100] + highLowHighFrac * ed[2 * c101] +
			    highHighLowFrac * ed[2 * c110] + highHighHighFrac * ed[2 * c111]);
	deSolv = abscharge * (lowLowLowFrac * ed[2 * c000 + 1] + lowLowHighFrac * ed[2 * c001 + 1] +
			      lowHighLowFrac * ed[2 * c010 + 1] + lowHighHighFrac * ed[2 * c011 + 1] +
			      highLowLowFrac * ed[2 * c100 + 1] + highLowHighFrac * ed[2 * c101 + 1] +
			      highHighLowFrac * ed[2 * c110 + 1] + highHighHighFrac * ed[2 * c111 + 1]);
#endif
	double erg = perAtomtype + deSolv + eStatic;
#ifdef SCORE_TERMS
	g_terms_pt += perAtomtype;
	g_terms_es += eStatic;
	g_terms_ds += deSolv;
#endif
	if (__builtin_expect(erg > 1000000 || erg < -1000000, 0))
		gridenergy_bad_host(gmp, i, erg, perAtomtype, deSolv, eStatic,
				    lowLowLowIndex, exactGridX, exactGridY, exactGridZ, X, Y, Z);
	return erg;
}
#else

ADCP_DEV_INLINE double gridenergy_core(const struct map_state *gmp,
				      double X, double Y, double Z, int i, double charge)
{
	//fprintf(stderr, "X %g Y %g Z %g charge \n", X, Y, Z, i);
	double erg = 0.0;

	double exactGridX  = (X - gmp->centerX) / gmp->spacing + gmp->gridHalfX;
	double exactGridY  = (Y - gmp->centerY) / gmp->spacing + gmp->gridHalfY;
	double exactGridZ  = (Z - gmp->centerZ) / gmp->spacing + gmp->gridHalfZ;
	double perAtomtype = 0.0, deSolv = 0.0, eStatic = 0.0;
	//fprintf(stderr, "type %i charge %g \n", i, charge);
	adcp_map_t *mapvalue = gmp->gridmapvalues[i];
	;
	adcp_map_t *emapvalue = gmp->gridmapvalues[7];
	adcp_map_t *dmapvalue = gmp->gridmapvalues[8];
	//fprintf(stderr, "type %i charge %g \n", i, charge);
	/* elements are 0:C, 1:N, 2:O, 3:H, 4:S, 5:CA, 6:NA ,7:elec 8:desolv      */

	double abscharge = (charge >= 0. ? charge : -charge);
	//charge = 0.;
#ifdef ADCP_FIX_OUTOFBOX
	int lowLowLowIndex;
	int outofBox	   = 0;
	double outofBoxPen = 0.0;
	if (exactGridX <= 0.0 || exactGridX >= gmp->gridMaxX) {
		double outD = (exactGridX <= 0.0) ? (-exactGridX) : (exactGridX - gmp->gridMaxX);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (exactGridY <= 0.0 || exactGridY >= gmp->gridMaxY) {
		double outD = (exactGridY <= 0.0) ? (-exactGridY) : (exactGridY - gmp->gridMaxY);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (exactGridZ <= 0.0 || exactGridZ >= gmp->gridMaxZ) {
		double outD = (exactGridZ <= 0.0) ? (-exactGridZ) : (exactGridZ - gmp->gridMaxZ);
		outofBoxPen = outD * outD;
		outofBox    = 1;
		if (outofBoxPen > 1000000000)
			return erg + 10.0;
		erg += outofBoxPen;
	}
	if (outofBox)
		return erg > 10000.0 ? 10000.0 : (erg / 100.0);
	if (!outofBox) {
		lowLowLowIndex = getindex_core(gmp, (int)exactGridX, (int)exactGridY, (int)exactGridZ);
#else
	int lowLowLowIndex = getindex_core(gmp, (int)exactGridX, (int)exactGridY, (int)exactGridZ);
	if (lowLowLowIndex < 0 || lowLowLowIndex > gmp->gridTotal)
		return 0;

	int outofBox	   = 0;
	double outofBoxPen = 0.0;
	if (exactGridX < 0 || exactGridX > gmp->gridMaxX) {
		outofBoxPen = ((exactGridX - gmp->NX / 2) * (exactGridX - gmp->NX / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "xX %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridY < 0 || exactGridY > gmp->gridMaxY) {
		outofBoxPen = ((exactGridY - gmp->NY / 2) * (exactGridY - gmp->NY / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g yY %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	if (exactGridZ < 0 || exactGridZ > gmp->gridMaxZ) {
		outofBoxPen = ((exactGridZ - gmp->NZ / 2) * (exactGridZ - gmp->NZ / 2)) / 20.;
		outofBox    = 1;
		if (outofBoxPen > 1000000000) {
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g zZ %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
#endif
			return erg + 10;
		}
		erg += outofBoxPen;
	}
	//if (outofBox)
	//fprintf(stderr, "X %g Y %g Z %g Erg %g \n", exactGridX, exactGridY, exactGridZ, outofBoxPen);
	if (!outofBox) {
#endif
		int lowGridX	     = (int)exactGridX,
		    lowGridY	     = (int)exactGridY,
		    lowGridZ	     = (int)exactGridZ;
		/* adcp_ge_t is double unless -DADCP_F32_GE asks for the interpolation's
		   arithmetic in float as well; the conversions then happen here, once per
		   coordinate, rather than at every map read */
		adcp_ge_t highFracX = exactGridX - lowGridX,
			  highFracY = exactGridY - lowGridY,
			  highFracZ = exactGridZ - lowGridZ;
		adcp_ge_t lowFracX	= 1. - highFracX,
			  lowFracY	= 1. - highFracY,
			  lowFracZ	= 1. - highFracZ;
		adcp_ge_t lowLowLowFrac = lowFracX * lowFracY * lowFracZ,
			   lowLowHighFrac = lowFracX * lowFracY * highFracZ,
			   lowHighLowFrac = lowFracX * highFracY * lowFracZ,
			   lowHighHighFrac = lowFracX * highFracY * highFracZ,
			   highLowLowFrac = highFracX * lowFracY * lowFracZ,
			   highLowHighFrac = highFracX * lowFracY * highFracZ,
			   highHighLowFrac = highFracX * highFracY * lowFracZ,
			   highHighHighFrac = highFracX * highFracY * highFracZ;

		int lowLowHighIndex   = lowLowLowIndex + gmp->planeXY,
		    lowHighLowIndex   = lowLowLowIndex + gmp->NX,
		    lowHighHighIndex  = lowLowHighIndex + gmp->NX,
		    highLowLowIndex   = lowLowLowIndex + 1,
		    highLowHighIndex  = lowLowHighIndex + 1,
		    highHighLowIndex  = lowHighLowIndex + 1,
		    highHighHighIndex = lowHighHighIndex + 1;
#ifdef ADCP_F32_GE
		/* one cast per map read, but the sum itself is float: this is the
		   arithmetic the fp64 pipe on Ada is made of */
		adcp_ge_t s_pt =
			lowLowLowFrac * (adcp_ge_t)mapvalue[lowLowLowIndex] +
			lowLowHighFrac * (adcp_ge_t)mapvalue[lowLowHighIndex] +
			lowHighLowFrac * (adcp_ge_t)mapvalue[lowHighLowIndex] +
			lowHighHighFrac * (adcp_ge_t)mapvalue[lowHighHighIndex] +
			highLowLowFrac * (adcp_ge_t)mapvalue[highLowLowIndex] +
			highLowHighFrac * (adcp_ge_t)mapvalue[highLowHighIndex] +
			highHighLowFrac * (adcp_ge_t)mapvalue[highHighLowIndex] +
			highHighHighFrac * (adcp_ge_t)mapvalue[highHighHighIndex];
		adcp_ge_t s_es =
			lowLowLowFrac * (adcp_ge_t)emapvalue[lowLowLowIndex] +
			lowLowHighFrac * (adcp_ge_t)emapvalue[lowLowHighIndex] +
			lowHighLowFrac * (adcp_ge_t)emapvalue[lowHighLowIndex] +
			lowHighHighFrac * (adcp_ge_t)emapvalue[lowHighHighIndex] +
			highLowLowFrac * (adcp_ge_t)emapvalue[highLowLowIndex] +
			highLowHighFrac * (adcp_ge_t)emapvalue[highLowHighIndex] +
			highHighLowFrac * (adcp_ge_t)emapvalue[highHighLowIndex] +
			highHighHighFrac * (adcp_ge_t)emapvalue[highHighHighIndex];
		adcp_ge_t s_ds =
			lowLowLowFrac * (adcp_ge_t)dmapvalue[lowLowLowIndex] +
			lowLowHighFrac * (adcp_ge_t)dmapvalue[lowLowHighIndex] +
			lowHighLowFrac * (adcp_ge_t)dmapvalue[lowHighLowIndex] +
			lowHighHighFrac * (adcp_ge_t)dmapvalue[lowHighHighIndex] +
			highLowLowFrac * (adcp_ge_t)dmapvalue[highLowLowIndex] +
			highLowHighFrac * (adcp_ge_t)dmapvalue[highLowHighIndex] +
			highHighLowFrac * (adcp_ge_t)dmapvalue[highHighLowIndex] +
			highHighHighFrac * (adcp_ge_t)dmapvalue[highHighHighIndex];
		perAtomtype = (double)s_pt;
		eStatic	    = (double)((adcp_ge_t)charge * s_es);
		deSolv	    = (double)((adcp_ge_t)abscharge * s_ds);
#else
		perAtomtype = lowLowLowFrac * mapvalue[lowLowLowIndex] +
			      lowLowHighFrac * mapvalue[lowLowHighIndex] +
			      lowHighLowFrac * mapvalue[lowHighLowIndex] +
			      lowHighHighFrac * mapvalue[lowHighHighIndex] +
			      highLowLowFrac * mapvalue[highLowLowIndex] +
			      highLowHighFrac * mapvalue[highLowHighIndex] +
			      highHighLowFrac * mapvalue[highHighLowIndex] +
			      highHighHighFrac * mapvalue[highHighHighIndex];
		eStatic = charge * (lowLowLowFrac * emapvalue[lowLowLowIndex] +
				    lowLowHighFrac * emapvalue[lowLowHighIndex] +
				    lowHighLowFrac * emapvalue[lowHighLowIndex] +
				    lowHighHighFrac * emapvalue[lowHighHighIndex] +
				    highLowLowFrac * emapvalue[highLowLowIndex] +
				    highLowHighFrac * emapvalue[highLowHighIndex] +
				    highHighLowFrac * emapvalue[highHighLowIndex] +
				    highHighHighFrac * emapvalue[highHighHighIndex]);
		deSolv = abscharge * (lowLowLowFrac * dmapvalue[lowLowLowIndex] +
				      lowLowHighFrac * dmapvalue[lowLowHighIndex] +
				      lowHighLowFrac * dmapvalue[lowHighLowIndex] +
				      lowHighHighFrac * dmapvalue[lowHighHighIndex] +
				      highLowLowFrac * dmapvalue[highLowLowIndex] +
				      highLowHighFrac * dmapvalue[highLowHighIndex] +
				      highHighLowFrac * dmapvalue[highHighLowIndex] +
				      highHighHighFrac * dmapvalue[highHighHighIndex]);
#endif /* ADCP_F32_GE */

		erg = perAtomtype + deSolv + eStatic;
#ifdef SCORE_TERMS
		g_terms_pt += perAtomtype;
		g_terms_es += eStatic;
		g_terms_ds += deSolv;
#endif
	}

	//fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", highHighHighIndex, erg, perAtomtype, deSolv, eStatic);
	if (erg > 1000000 || erg < -1000000) {
		//0 / 0;
		#ifndef ADCP_DEVICE
fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", i, erg, perAtomtype, deSolv, eStatic);
#endif
		if (perAtomtype != 0) {
			#ifndef ADCP_DEVICE
			int llh = lowLowLowIndex + gmp->planeXY;
			int lhl = lowLowLowIndex + gmp->NX;
			int lhh = llh + gmp->NX;
			fprintf(stderr, "exenergy %g atom %g estatic %g des %g %g %g %g %g \n",
				mapvalue[lowLowLowIndex], mapvalue[llh],
				mapvalue[lhl], mapvalue[lhh],
				mapvalue[lowLowLowIndex + 1], mapvalue[llh + 1],
				mapvalue[lhl + 1], mapvalue[lhh + 1]);
fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
#endif
			#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
#endif
#ifndef ADCP_DEVICE
			stop("baddd");
#else
			return erg;	/* a device call cannot abort */
#endif
		}

		#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", exactGridX, exactGridY, exactGridZ);
#endif
		#ifndef ADCP_DEVICE
fprintf(stderr, "X %g Y %g Z %g \n", X, Y, Z);
#endif
		//return erg;
		//0/0;
	}
	//fprintf(stderr, "index %i exenergy %g atom %g estatic %g des %g \n", highHighHighIndex, erg, perAtomtype, deSolv, eStatic);
	return erg;
}
#endif /* host gridenergy_core */

#endif /* ADCP_ENERGY_DEVICE_H */

/* allowed() is the Metropolis test the machinery turns on, 186 lines.  Its
   trial-chain reads go through ADCP_ERGT, not the ambient Ergt: the two host
   files define that name differently, and compiled into energy.c's unit the
   ambient one would index the trial array by (I) instead of (I - start).
   Placed at the end of the header: every function it calls is defined above. */
ADCP_DEV_INLINE ADCP_NOINLINE int allowed(Chain *chain, Chaint *chaint, Biasmap *biasmap, int start, int end, double logLstar, double *currE, simulation_params *sim_params)
{
	int i, j;
	double q, loss = 0.0;
	int linked = 0;
	//get the AD energy first as it will set position for gamma atoms
	double externalloss = 0.0;
#ifdef ADCP_DEVICE
	double *ADEnergy_Chaint = (adcp_chain_env(chain) ? adcp_chain_env(chain)->scratch_f64 : adcp_scratch_f64) + ADCP_SCR_OFF_ALLOWED_ADE;
#else
	double ADEnergy_Chaint[ADCP_SCRATCH_RANGE];
#endif
	ADCP_CKPT(120);
#ifdef ADCP_ERG_RESTORE
	/* Track-B containment.  A degenerate proposal makes q NaN, and q is written
	   into the energy matrix *before* accept/reject is decided -- so one rejected
	   NaN proposal poisons erg, every later totenergy() sums the NaN, and every
	   following proposal is rejected too: the run freezes with targetBest frozen
	   at its initial value.  Snapshot both matrices at entry (sanitised) and
	   restore any entry that came out non-finite once the verdict is in.  Build
	   switch: the control arm stays byte-identical to the stored baseline. */
	/* v2: no snapshot arrays.  The first version snapshotted both matrices into
	   196 KB of locals (ergt alone was 160 KB), which -- on top of coordsSet,
	   tc and the rest -- grew the inlined kernel frame to STACK:244648 bytes.
	   CUDA reserves local-memory backing per potential resident thread, and the
	   reservation no longer fit 24 GB of VRAM: cudaLaunchKernel failed and the
	   kernel silently never ran (diag all -12345, rng taken 0, rc=0).  The
	   restore is now a sanitising sweep: a non-finite entry left by a rejected
	   degenerate proposal is set to 0 (= no interaction), which is what the next
	   evaluation of that pair would compute anyway. */
#endif
	//double* ADEnergy_Chaint;
	if (sim_params->protein_model.external_potential_type == 5) { // AD potential enabled
	ADCP_CKPT(121);
		ADenergyNoClash(ADEnergy_Chaint, start, end, chain, chaint, &(sim_params->protein_model), 0);
	ADCP_CKPT(122);
		//ADEnergy_Chaint = ADenergyNoClash(start,end,chain,chaint,&(sim_params->protein_model), 0);
		for (i = start; i <= end; i++) {
		ADCP_CKPT(1141);
			//ADEnergy_Chaint[i-start] = chaint->Ergt(0, i);
			externalloss += chain->Erg(0, reModNum(i, chain->NAA - 1)) - ADEnergy_Chaint[i - start];
		}
	}
#ifdef ADCP_ERG_RESTORE
	for (int k = 0; k < chain->NAA * chain->NAA; k++)
		if (!(chain->erg[k] == chain->erg[k]))
			chain->erg[k] = 0.0;
	for (int k = 0; k < 5 * chain->NAA * chain->NAA; k++)
		if (!(chaint->ergt[k] == chaint->ergt[k]))
			chaint->ergt[k] = 0.0;
#endif
#ifdef ADCP_DEVICE
	/* A1: the TRUE memory content of aat[1].g[0] right before the sweep, read
	   through a volatile lvalue (this probe was accidentally deleted by a bulk
	   edit once -- the zeroed snapshot slot then masqueraded as a reading). */
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
		adcp_snap[163] = *(const volatile double *)&chaint->aat[1].g[0];
#endif
	/* A1: sweep the trial chain at allowed() entry -- was the g2 already NaN
	   when the move handed it over (crankshaft construction), or does it turn
	   during this evaluation?  Codes 4000 + res*8 + atom. */
#ifdef ADCP_DEVICE
	if (adcp_nan != NULL && *adcp_nan < 0) {
		for (int r = 1; r < chain->NAA; r++) {
			const vec3 *vv[8] = {&chaint->aat[r].h, &chaint->aat[r].n, &chaint->aat[r].ca, &chaint->aat[r].c, &chaint->aat[r].o, &chaint->aat[r].cb, &chaint->aat[r].g, &chaint->aat[r].g2};
			for (int at = 0; at < 8; at++)
				if (adcp_bad_fp64((*vv[at])[0]) || adcp_bad_fp64((*vv[at])[1]) || adcp_bad_fp64((*vv[at])[2])) {
					if (adcp_snap != NULL) {
						/* dump the firing residue and both neighbours: a later
						   residue's acidate stomping an earlier one shows up as
						   the neighbour carrying the same bytes.  3 blocks of 26
						   (id, etc, 8 atoms x 3). */
						adcp_snap[162] = chaint->aat[r].g[0];	/* timeline: at firing */
						adcp_snap[0] = 4014;
						adcp_snap[1] = r;
						adcp_snap[2] = at;
						adcp_snap[3] = chain->NAA;
						int base = 4;
						for (int rr = r - 1; rr <= r + 1; rr++) {
							if (rr < 1 || rr > chain->NAA - 1) {
								adcp_snap[base] = -12345;
								for (int z = 1; z < 26; z++)
									adcp_snap[base + z] = 0;
								base += 26;
								continue;
							}
							const AA *ar = &chaint->aat[rr];
							adcp_snap[base] = (double)ar->id;
							adcp_snap[base + 1] = (double)ar->etc;
							const vec3 *vw[8] = {&ar->h, &ar->n, &ar->ca, &ar->c, &ar->o, &ar->cb, &ar->g, &ar->g2};
							for (int at2 = 0; at2 < 8; at2++) {
								adcp_snap[base + 2 + at2 * 3] = (*vw[at2])[0];
								adcp_snap[base + 3 + at2 * 3] = (*vw[at2])[1];
								adcp_snap[base + 4 + at2 * 3] = (*vw[at2])[2];
							}
							base += 26;
						}
					}
					*adcp_nan = 4000 + r * 8 + at;
					break;
				}
			if (*adcp_nan >= 0)
				break;
		}
	}
#endif
	if (end > chain->NAA - 1)
		linked = 1;
	for (i = start; i <= end; i++) {
		for (j = 1; j < chain->NAA; j++) {
			ADCP_CKPT(1142);
			if (j == reModNum(i, chain->NAA - 1)) {
				q = energy1(chaint->aat + j, &(sim_params->protein_model));
				ADCP_CKPT(1143);
				if ((j == 1 || j == chain->NAA - 1)) {
					if (sim_params->protein_model.external_potential_type2 != 4)
						q += 0;
					else if (j == 1 && indMoved(2, start, reModNum(end, chain->NAA - 1)) && linked)
						q += ramabias(chaint->aat + chain->NAA - 1, chaint->aat + 1, chaint->aat + 2);
					else if (j == 1 && linked)
						q += ramabias(chaint->aat + chain->NAA - 1, chaint->aat + 1, chain->aa + 2);
					else if (j == 1 && indMoved(2, start, reModNum(end, chain->NAA - 1)))
						q += ramabias(chain->aa + chain->NAA - 1, chaint->aat + 1, chaint->aat + 2);
					else if (j == 1)
						/* residue 2 unmoved (single-residue N-terminal pivot): read the
					   committed neighbor, not the stale trial copy. */
						q += ramabias(chain->aa + chain->NAA - 1, chaint->aat + 1, chain->aa + 2);
					else if (j == chain->NAA - 1 && indMoved(chain->NAA - 1, start, reModNum(end, chain->NAA - 1)) && linked)
						q += ramabias(chaint->aat + j - 1, chaint->aat + j, chaint->aat + 1);
					else if (j == chain->NAA - 1 && linked)
						q += ramabias(chain->aa + j - 1, chaint->aat + j, chaint->aat + 1);
					else if (indMoved(chain->NAA - 2, start, reModNum(end, chain->NAA - 1)))
						q += ramabias(chaint->aat + j - 1, chaint->aat + j, chain->aa + 1);
					else
						/* residue NAA-2 unmoved (single-residue C-terminal pivot): read
					   the committed neighbor, not the stale trial copy. */
						q += ramabias(chain->aa + j - 1, chaint->aat + j, chain->aa + 1);
				} else if (i == start && i == end)
					/* interior single-residue move: both neighbors are unmoved. */
					q += ramabias(chain->aa + reModNum(i - 1, chain->NAA - 1), chaint->aat + reModNum(i, chain->NAA - 1), chain->aa + reModNum(i + 1, chain->NAA - 1));
				else if (i == start)
					q += ramabias(chain->aa + reModNum(i - 1, chain->NAA - 1), chaint->aat + reModNum(i, chain->NAA - 1), chaint->aat + reModNum(i + 1, chain->NAA - 1));
				else if (i == end)
					q += ramabias(chaint->aat + reModNum(i - 1, chain->NAA - 1), chaint->aat + reModNum(i, chain->NAA - 1), chain->aa + reModNum(i + 1, chain->NAA - 1));
				else
					q += ramabias(chaint->aat + reModNum(i - 1, chain->NAA - 1), chaint->aat + reModNum(i, chain->NAA - 1), chaint->aat + reModNum(i + 1, chain->NAA - 1));
			} else if (indMoved(j, start, reModNum(end, chain->NAA - 1))) {
				if ((reModNum(i, chain->NAA - 1) == 1 && j == chain->NAA - 1 && sim_params->protein_model.external_potential_type2 == 4)) {
					q					     = energy2cyclic(biasmap, chaint->aat + 1, chaint->aat + chain->NAA - 1, &(sim_params->protein_model), chain);
					chaint->ADCP_ERGT(j, reModNum(i, chain->NAA - 1)) = q;
				} else if (j > reModNum(i, chain->NAA - 1)) {
					//fprintf(stderr,"MC move q = %d %d, loss = %d %d haha %d %d,",i,j,start,end,indMoved(j,start,reModNum(end,chain->NAA-1)),linked);
					q = energy2(biasmap, (chaint->aat) + reModNum(i, chain->NAA - 1), (chaint->aat) + j, &(sim_params->protein_model), chain);
					if (j < start && linked) {
						//fprintf(stderr,"aaa move q = %d %d, loss = %d %d haha %d %d,\n",i,j,start,end,indMoved(j,start,reModNum(end,chain->NAA-1)),linked);
						chaint->ADCP_ERGT(j + chain->NAA - 1, reModNum(i, chain->NAA - 1)) = q;
					} else {
						//fprintf(stderr,"MC move q = %d %d, loss = %d %d haha %d %d,\n",i,j,start,end,indMoved(j,start,reModNum(end,chain->NAA-1)),linked);
						chaint->ADCP_ERGT(j, reModNum(i, chain->NAA - 1)) = q;
					}
				} else {
					//q = energy2(biasmap,(chaint->aat) + reModNum(i, chain->NAA-1), (chaint->aat) + j, &(sim_params->protein_model));
					//chaint->Ergt(reModNum(i, chain->NAA-1), j) = chaint->Ergt(j, reModNum(i, chain->NAA-1));
					continue;
				}
			} else {
				if (j == 1 && i == chain->NAA - 1 && sim_params->protein_model.external_potential_type2 == 4)
					q = energy2cyclic(biasmap, chain->aa + 1, chaint->aat + chain->NAA - 1, &(sim_params->protein_model), chain);
				else if (i == 1 && j == chain->NAA - 1 && sim_params->protein_model.external_potential_type2 == 4)
					q = energy2cyclic(biasmap, chaint->aat + 1, chain->aa + chain->NAA - 1, &(sim_params->protein_model), chain);
				else
					q = energy2(biasmap, chaint->aat + reModNum(i, chain->NAA - 1), (chain->aa) + j, &(sim_params->protein_model), chain);
			}

			ADCP_CKPT(1144);
			chaint->ADCP_ERGT(i, j) = q;
			loss += (chain->Erg(reModNum(i, chain->NAA - 1), j) - q);
			ADCP_CKPT(1145);
			//fprintf(stderr,"MC move i = %d, j = %d, %g\n",i,j,loss);
		}
	}
	/*Also take into account the global_energy term */
	double SSEnergy = global_energy(start, end, chain, chaint, biasmap, &(sim_params->protein_model));
	ADCP_CKPT_IF_NAN(1123, SSEnergy);
	double SSloss	= 0.0;
	SSloss		= chain->Erg(chain->NAA - 1, 0) - SSEnergy;
	//loss += (chain->Erg(0, 0) - q);
	//fprintf(stderr,"MC move q = %g, loss = %g,",q,loss);
	//double externalloss = (chain->Erg(0, 0) - q);

	(void)0; /* was: g_sim.currTargetEnergy = ...; the replica owns this state now */

			/* A1: sweep at the end of allowed() -- are the atoms themselves
			   non-finite here (transient, mid-proposal), or is only the
			   energy?  Codes 3000 + res*8 + atom; current chain +100000. */
#ifdef ADCP_DEVICE
			if (adcp_nan != NULL && *adcp_nan < 0) {
				const AA *chains[2] = { chaint->aat, chain->aa };
				for (int cc = 0; cc < 2 && *adcp_nan < 0; cc++) {
					const AA *arr = chains[cc];
					for (int r = 1; r < chain->NAA; r++) {
						const vec3 *vv[8] = {&arr[r].h, &arr[r].n, &arr[r].ca, &arr[r].c, &arr[r].o, &arr[r].cb, &arr[r].g, &arr[r].g2};
						for (int at = 0; at < 8; at++)
							if (!((*vv[at])[0] == (*vv[at])[0]) || !((*vv[at])[1] == (*vv[at])[1]) || !((*vv[at])[2] == (*vv[at])[2])) {
								*adcp_nan = 3000 + r * 8 + at + cc * 100000;
								break;
							}
						if (*adcp_nan >= 0)
							break;
					}
				}
			}
#endif
			/* (the sweep above runs first; loss only records if the atoms were finite) */
	ADCP_CKPT_IF_NAN(1122, loss);
	double internalloss = loss;
	double external_k   = 1.0;
	if (sim_params->protein_model.external_potential_type == 5 || sim_params->protein_model.external_potential_type2 == 4)
		external_k = sim_params->protein_model.external_k[0];
	//if (chain->Erg(0, 0) > 5 || g_sim.currTargetEnergy - g_sim.targetBest > 15) external_k = 0.5;
	//if ((g_sim.targetBest > 0 || g_sim.currTargetEnergy - g_sim.targetBest < 25.) && (externalloss < -10 || loss < -10 )) external_k = 0.05 * external_k;
	//if (chain->Erg(0, 0) < 1000 && rand()%100<10) external_k = 0.05 * external_k;
	//if (externalloss < -10 || loss < -10) external_k = 0.15 * external_k;
	//if (chain->Erg(0, 0) > 20 ||chain->Erg(0, 0) > 50) external_k = 0.2 * external_k;
	//if ((g_sim.targetBest > 0 || g_sim.currTargetEnergy - g_sim.targetBest < 25.) && (externalloss < -10 || loss < -10 )) external_k = 0.05 * external_k;

	//loss is negative!! if loss is negative, it's worse, bad
	/* Metropolis criteria */
	//loss += q - chain->Erg(0, 0);
	//loss = loss/sqrt(chain->NAA) + externalloss;
	//external_k = 0.05 * external_k;
	double cyclicBondEnergy = 0.0;
	/*special cyclic*/ // needs attention !!! sign might be wrong...!!!GARY HACK
	if (sim_params->protein_model.external_potential_type2 == 4) {
		if (linked)
			cyclicBondEnergy = cyclic_energy((chaint->aat) + 1, (chaint->aat) + chain->NAA - 1, 0);
		else if (start == 1)
			cyclicBondEnergy = cyclic_energy((chaint->aat) + 1, (chain->aa) + chain->NAA - 1, 0);
		else if (end == chain->NAA - 1)
			cyclicBondEnergy = cyclic_energy((chain->aa) + 1, (chaint->aat) + chain->NAA - 1, 0);
		else
			cyclicBondEnergy = cyclic_energy((chain->aa) + 1, (chain->aa) + chain->NAA - 1, 0);
		externalloss += chain->Erg(1, 0) - cyclicBondEnergy;
	}

	loss = loss + SSloss + externalloss;
	if (loss < -10)
		external_k = 0.15 * external_k;

	//loss = 0.25 * (loss + SSloss) + externalloss;
	//if (externalloss > 0.) loss = loss + externalloss;

	//if (loss < 0.0  && !sim_params->NS &&  loss * RAND_MAX * external_k < -rand()) {
	//	return 0;	/* disregard rejected changes */
	//}
	//if (loss < 0.0 ) {
	////	//fprintf(stderr," rejected\n");
	//	return 0;	/* disregard rejected changes */
	//}

	//if (loss < 0.0  && !sim_params->NS &&  exp(sim_params->thermobeta * loss) * RAND_MAX < rand()) {
	//	//fprintf(stderr," rejected\n", );
	//	return 0;	/* disregard rejected changes */
	//}
	//
	if (loss < 0.0 && !sim_params->NS && exp(sim_params->thermobeta * loss * external_k) * RAND_MAX < adcp_rand(chain)) {
		//fprintf(stderr," rejected\n", );
		//if (sim_params->protein_model.external_potential_type == 5)
		//free(ADEnergy_Chaint);
		return 0; /* disregard rejected changes */
	}

	//if ((g_sim.currTargetEnergy - g_sim.targetBest > 5.) ) external_k = sim_params->protein_model.external_k[0];
	//if (sim_params->protein_model.external_potential_type == 5 && externalloss < -0.0 && !sim_params->NS &&   externalloss * RAND_MAX * external_k < -rand()) {
	//	return 0;
	//}

	//if (sim_params->protein_model.external_potential_type == 5 && !sim_params->NS && externalloss < -0.0 &&   exp(sim_params->thermobeta * externalloss *external_k) * RAND_MAX < rand()) {
	//	return 0;	/* disregard rejected changes */
	//}

	//fprintf(stderr," accepted\n");
	/*Nested Sampling criteria -- important second possibility is for FLEX and is otherwise ignored */

	if (sim_params->NS && ((-logLstar > *currE && -logLstar < *currE - loss) || (-logLstar < *currE && loss < 0))) {
		//free(ADEnergy_Chaint);
		//if (sim_params->protein_model.external_potential_type == 5)
		//free(ADEnergy_Chaint);
		return 0;
	}

	/* commit accepted changes */
	for (i = start; i <= end; i++)
		for (j = 1; j < chain->NAA; j++)
			chain->Erg(reModNum(i, chain->NAA - 1), j) = chain->Erg(j, reModNum(i, chain->NAA - 1)) = chaint->ADCP_ERGT(i, j);
	if (sim_params->protein_model.external_potential_type == 5) {
		for (j = start; j <= end; j++)
			chain->Erg(0, reModNum(j, chain->NAA - 1)) = ADEnergy_Chaint[j - start];
		//free(ADEnergy_Chaint);
	}
	chain->Erg(0, 0) = 0.0;

	for (j = 1; j < chain->NAA; j++) {
		chain->Erg(0, 0) += chain->Erg(0, j);
	}

	if (sim_params->protein_model.external_potential_type2 == 4) {
		chain->Erg(1, 0) = cyclicBondEnergy;
	}
	chain->Erg(chain->NAA - 1, 0) = SSEnergy;
	*currE -= internalloss + externalloss;
	//free(ADEnergy_Chaint);
	return 1;
#ifndef ADCP_DEVICE
	if (adcp_ergt_neg != 0 && !adcp_ergt_neg_reported) {
		adcp_ergt_neg_reported = 1;
		fprintf(stderr, "A1 diag: ergt slots before the array: %ld\n", adcp_ergt_neg);
	}
#endif
}


/* transmutate() rebuilds a sidechain from its chi angles, 107 lines; its two
   fprintf diagnostics are compiled out under ADCP_DEVICE.  Placed at the end
   of the header, like allowed(): every function it calls is defined above. */
ADCP_DEV_INLINE ADCP_NOINLINE void transmutate(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	for (int i = 1; i < sim_params->NAA; i++) {
		if (chain->aa[i].etc & FIXED)
			return;
	}

	if (sim_params->protein_model.external_potential_type != 5) {
		return; /* was "return 0;" - a constraint violation in a void
		             function; gcc only warns, clang/icx refuse to build */
	}

	//no transPts identified. g_map.transPtsCount == 1 means only the center of box is found.
	if (g_map.transPtsCount == 1)
		return;
	double transvec[3];
	//copy chain to chaint
	for (int j = 1; j < chain->NAA; j++) {
		chaint->aat[j].etc     = chain->aa[j].etc;
		chaint->aat[j].num     = chain->aa[j].num;
		chaint->aat[j].id      = chain->aa[j].id;
		chaint->aat[j].chainid = chain->aa[j].chainid;
		chaint->aat[j].SCRot   = chain->aa[j].SCRot;
		for (int i = 0; i < 3; i++) {
			chaint->aat[j].h[i]   = chain->aa[j].h[i];
			chaint->aat[j].n[i]   = chain->aa[j].n[i];
			chaint->aat[j].ca[i]  = chain->aa[j].ca[i];
			chaint->aat[j].c[i]   = chain->aa[j].c[i];
			chaint->aat[j].o[i]   = chain->aa[j].o[i];
			chaint->aat[j].cb[i]  = chain->aa[j].cb[i];
			chaint->aat[j].g[i]   = chain->aa[j].g[i];
			chaint->aat[j].g2[i]  = chain->aa[j].g2[i];
			chaint->xaat[j][i][0] = chain->xaa[j][i][0];
			chaint->xaat[j][i][1] = chain->xaa[j][i][1];
			chaint->xaat[j][i][2] = chain->xaa[j][i][2];
		}
		//chaint->aat[j] = chain->aa[j];
	}

	casttriplet(chaint->xaat[0], chain->xaa[0]);
	for (int i = 1; i <= chain->NAA - 1; i++) {
		casttriplet(chaint->xaat[i], chain->xaa[i]);
	}
	casttriplet(chaint->xaat_prev[chain->aa[1].chainid], chain->xaa_prev[chain->aa[1].chainid]);

	//get a random transpoints
	int transPtsID = adcp_rand(chain) % g_map.transPtsCount;

	//get the transvec
	int centerAAID = (chain->NAA + 1) / 2;
	transvec[0]    = -chain->aa[centerAAID].c[0] + g_map.Xpts[transPtsID];
	transvec[1]    = -chain->aa[centerAAID].c[1] + g_map.Ypts[transPtsID];
	transvec[2]    = -chain->aa[centerAAID].c[2] + g_map.Zpts[transPtsID];

	//apply the transvec to all atoms
	double movement = 0;
	//fprintf(stderr, "translational move %g %g %g %d \n", transvec[0][vecind], transvec[1][vecind], transvec[2][vecind],chain->NAA);
	for (int i = 0; i < 3; i++) {
		movement = transvec[i];
		for (int j = 1; j < chain->NAA; j++) {
			if (chaint->aat[j].etc & G__) {
				chaint->aat[j].g[i] += movement;
			}
			if (chaint->aat[j].etc & G2_) {
				chaint->aat[j].g2[i] += movement;
			}

			if (chaint->aat[j].id != 'P') {
				chaint->aat[j].h[i] += movement;
			}
			chaint->aat[j].n[i] += movement;
			chaint->aat[j].ca[i] += movement;
			chaint->aat[j].c[i] += movement;
			chaint->aat[j].o[i] += movement;
			if (chaint->aat[j].id != 'G') {
				chaint->aat[j].cb[i] += movement;
			}
		}
	}

	//score the external energy, the internal energy stays the same
	double ADEnergy_Chaint[ADCP_SCRATCH_NAA - 1];
	//double* ADEnergy_Chaint;
	ADenergyNoClash(ADEnergy_Chaint, 1, chain->NAA - 1, chain, chaint, &(sim_params->protein_model), 0);

	//default is to accept all transmutate move and commit the move
	casttriplet(chain->xaa[0], chaint->xaat[0]);

	for (int i = 1; i <= chain->NAA - 1; i++) {
		casttriplet(chain->xaa[i], chaint->xaat[i]);
	}

	chain->Erg(0, 0) = 0.0;
	//if (transExtEne < -30) fprintf(stderr, "committing moved !!\n");
	for (int j = 1; j < chain->NAA; j++) {
		chain->Erg(0, j) = ADEnergy_Chaint[j - 1];
		chain->Erg(0, 0) += chain->Erg(0, j);
	}

	for (int i = 1; i <= chain->NAA - 1; i++) {
		chain->aa[i] = chaint->aat[i];
	}
#ifndef ADCP_DEVICE
	fprintf(stderr, "transmutate!!! %g %g %g\n", chain->aa[centerAAID].c[0], chain->aa[centerAAID].c[1], chain->aa[centerAAID].c[2]);
#endif
#ifndef ADCP_DEVICE
	fprintf(stderr, "transmutate!!! %g %g %g\n", g_map.Xpts[transPtsID], g_map.Ypts[transPtsID], g_map.Zpts[transPtsID]);
#endif
	//copybetween(chain, chaint);
	//free(ADEnergy_Chaint);
}


/* transopt() is the trial-rotation optimiser, 186 lines, and it keeps its
   #ifdef NO_TRANSOPT block exactly as written -- a compile switch, not a
   dependency.  Placed at the end of the header, like allowed(). */
ADCP_DEV_INLINE ADCP_NOINLINE int transopt(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params, int mod)
{
#ifdef NO_TRANSOPT
	/* Ablation switch: transopt() is 72% of the runtime at the paper's
	   goodEnergyDiff and the paper never describes it.  Returning here
	   leaves the chain untouched, which is what the function does anyway
	   when it finds no improvement. */
	(void)chain; (void)chaint; (void)biasmap; (void)ampl; (void)logLstar;
	(void)currE; (void)sim_params; (void)mod;
	return 0;
#endif
	for (int i = 1; i < sim_params->NAA; i++) {
		if (chain->aa[i].etc & FIXED)
			return 0;
	}

	ADCP_CKPT(1200);
	if (sim_params->protein_model.external_potential_type != 5) {
		return 0;
	}
	ADCP_CKPT(1201);
	ADCP_CKPT_IF_NAN(1207, chain->aa[1].ca[0]);
	/*translational optimization*/
	//
	//double transvec[3][chain->NAA - 1];
	double transvec[3];

	//copy chain to chiant
	int i, j;
	for (j = 1; j < chain->NAA; j++) {
		chaint->aat[j].etc     = chain->aa[j].etc;
		chaint->aat[j].num     = chain->aa[j].num;
		chaint->aat[j].id      = chain->aa[j].id;
		chaint->aat[j].chainid = chain->aa[j].chainid;
		chaint->aat[j].SCRot   = chain->aa[j].SCRot;
		for (i = 0; i < 3; i++) {
			chaint->aat[j].h[i]   = chain->aa[j].h[i];
			chaint->aat[j].n[i]   = chain->aa[j].n[i];
			chaint->aat[j].ca[i]  = chain->aa[j].ca[i];
			chaint->aat[j].c[i]   = chain->aa[j].c[i];
			chaint->aat[j].o[i]   = chain->aa[j].o[i];
			chaint->aat[j].cb[i]  = chain->aa[j].cb[i];
			chaint->aat[j].g[i]   = chain->aa[j].g[i];
			chaint->aat[j].g2[i]  = chain->aa[j].g2[i];
			chaint->xaat[j][i][0] = chain->xaa[j][i][0];
			chaint->xaat[j][i][1] = chain->xaa[j][i][1];
			chaint->xaat[j][i][2] = chain->xaa[j][i][2];
		}
		//chaint->aat[j] = chain->aa[j];
	}
	for (i = 0; i < 3; i++) {
		chaint->xaat_prev[0][i][0] = chain->xaa_prev[0][i][0];
		chaint->xaat_prev[0][i][1] = chain->xaa_prev[0][i][1];
		chaint->xaat_prev[0][i][2] = chain->xaa_prev[0][i][2];
	}

	double movement[3];
	int noImprovStep = 0;
	double currExtE	 = 0.0;
	double currADEnergy[ADCP_SCRATCH_NAA - 1], ADEnergy_Chaint[ADCP_SCRATCH_NAA - 1];
	double extE	    = chain->Erg(0, 0); //This is the current best E and will be updated
	int step	    = 0;
	/* The mod == 1 branch here used to re-declare maxStep and
	   maxNoImprovStep instead of assigning them, so its 30/5 never took
	   effect and every call site ran with 10/3.  The two are left at 10/3
	   deliberately: the six call sites that pass mod == 1 are the ones
	   goodEnergyDiff gates, and honouring the 30 would triple the cost of
	   transopt(), which is already 72% of the runtime.  Raising it is a
	   behaviour change to be measured, not a typo to be corrected. */
	int maxStep	    = 10;
	int maxNoImprovStep = 3;
#ifdef TRANSOPT_MOD1_FULL
	/* What the shadowed declarations above were meant to do. */
	if (mod == 1) {
		maxStep		= 30;
		maxNoImprovStep = 5;
	}
#endif

#ifdef ADCP_STATS
	adcp_stat_transopt_calls++;
#endif
	for (step = 0; step < maxStep; step++) {
		ADCP_CKPT(1202);
#ifdef ADCP_STATS
		adcp_stat_transopt_steps++;
#endif
		if (noImprovStep >= maxNoImprovStep)
			break;
		for (i = 0; i < 3; i++) {
			if (step == 0)
				movement[i] = 0.0;
			if (step == 1)
				movement[i] = 0.2 * adcp_rand(chain) / RAND_MAX - 0.1;
			for (j = 1; j < chain->NAA; j++) {
				if (chaint->aat[j].etc & G__) {
					chaint->aat[j].g[i] += movement[i];
				}
				if (chaint->aat[j].etc & G2_) {
					chaint->aat[j].g2[i] += movement[i];
				}
				if (chaint->aat[j].id != 'P') {
					chaint->aat[j].h[i] += movement[i];
				}
				chaint->aat[j].n[i] += movement[i];
				chaint->aat[j].ca[i] += movement[i];
				chaint->aat[j].c[i] += movement[i];
				chaint->aat[j].o[i] += movement[i];
				if (chaint->aat[j].id != 'G') {
					chaint->aat[j].cb[i] += movement[i];
				}
			}
		}
		ADCP_CKPT(1203);
		ADCP_CKPT_IF_NAN(1208, chain->aa[1].ca[0]);
#if defined(ADCP_TRANSOPT_FAST) && (ADCP_TRANSOPT_FAST == 1)
		int to_mod = (step == 0) ? 1 : 2;
#elif defined(ADCP_TRANSOPT_FAST) && (ADCP_TRANSOPT_FAST >= 2)
		int to_mod = (step == 0) ? 1 : 0;
#else
		int to_mod = 1;
#endif
		ADenergyNoClash(currADEnergy, 1, chain->NAA - 1, chain, chaint, &(sim_params->protein_model), to_mod);
		ADCP_CKPT(1204);
		ADCP_CKPT_IF_NAN(1209, currADEnergy[0]);
		currExtE = 0.0;
		for (i = 1; i <= chain->NAA - 1; i++) {
			currExtE += currADEnergy[i - 1];
			//fprintf(stderr,"%g !!!", currADEnergy[i-1]);
		}
		//fprintf(stderr,"transopt %g \n!!!", currExtE);
	ADCP_CKPT(1205);
		if (currExtE < extE) {
			//find better energy
			extE = currExtE;
			//free(ADEnergy_Chaint);
			for (i = 1; i <= chain->NAA - 1; i++) {
				ADEnergy_Chaint[i - 1] = currADEnergy[i - 1];
			}
			noImprovStep = 0;
			for (i = 0; i < 3; i++)
				movement[i] = 0.2 * adcp_rand(chain) / RAND_MAX - 0.1;
		} else {
			//redo the change and make the step smaller
			for (i = 0; i < 3; i++) {
				for (j = 1; j < chain->NAA; j++) {
					if (chaint->aat[j].etc & G__) {
						chaint->aat[j].g[i] -= movement[i];
					}
					if (chaint->aat[j].etc & G2_) {
						chaint->aat[j].g2[i] -= movement[i];
					}
					if (chaint->aat[j].id != 'P') {
						chaint->aat[j].h[i] -= movement[i];
					}
					chaint->aat[j].n[i] -= movement[i];
					chaint->aat[j].ca[i] -= movement[i];
					chaint->aat[j].c[i] -= movement[i];
					chaint->aat[j].o[i] -= movement[i];
					if (chaint->aat[j].id != 'G') {
						chaint->aat[j].cb[i] -= movement[i];
					}
				}
				if (adcp_rand(chain) % 100 > 20)
					movement[i] = -movement[i] / 2;
			}
			noImprovStep += 1;
		}

		//for (int i = 1; i <= chain->NAA -1; i++) {
		//	fprintf(stderr, " %d", (chaint->aat + i)->SCRot);
		//}
		//fprintf(stderr," transopt %g %g %g %g %g %d!!!\n", currExtE, extE ,movement[0] ,movement[1], movement[2], noImprovStep);
	}
	if (extE - chain->Erg(0, 0) > -0.00001)
		return 0;
#ifdef ADCP_STATS
	adcp_stat_transopt_commit++;
#endif
	//casttriplet(chain->xaa_prev[chain->aa[1].chainid], chaint->xaat_prev[chain->aa[1].chainid]);
	//
	//for (int i = 0; i <= chain->NAA - 1; i++) {
	//	casttriplet(chain->xaa[i], chaint->xaat[i]);
	//}

	//fprintf(stderr," transopt %g %g %g %g %g %d!!!\n", chain->Erg(0, 0), extE ,chaint->aat[1].c[0] - chain->aa[1].c[0], chaint->aat[1].c[1] - chain->aa[1].c[1], chaint->aat[1].c[2] - chain->aa[1].c[2], step);
	chain->Erg(0, 0) = 0.0;

	for (j = 1; j < chain->NAA; j++) {
		chain->Erg(0, j) = ADEnergy_Chaint[j - 1];
		chain->Erg(0, 0) += chain->Erg(0, j);
	}

	//free(ADEnergy_Chaint);
	//free(currADEnergy);

	for (i = 1; i <= chain->NAA - 1; i++) {
		chain->aa[i] = chaint->aat[i];
	}
	//copybetween(chain, chaint);
	return step;
	ADCP_CKPT(1206);
}


/* sphereframe() builds a rotation frame from a direction (double * return);
   it uses sin_cos, which the header now carries.  Placed at the end. */
ADCP_DEV_INLINE double *sphereframe(vec3 a, triplet x, double r, double theta, double chi)
{
	double st, ct, sc, cc;
	vec3 b;

	sin_cos(st, ct, theta);
	sin_cos(sc, cc, chi);

	b[0] = r * st * cc;
	b[1] = r * st * sc;
	b[2] = r * ct;

	vectortriplet(a, b, x);

	return a;
}


/* beta_gamma_dist() is the sidechain gamma-table lookup gammalate() uses;
   its fprintf diagnostics are compiled out under ADCP_DEVICE. */
ADCP_DEV_INLINE int beta_gamma_dist(char id, int which_gamma, double *r, double *theta, sidechain_properties_ *sidechain_properties)
{
	int i;
	if ((i = convert_to_index(id)) != -1) {
		if (which_gamma == 1) {
			*r     = sidechain_properties[i].beta_gamma1_distance;
			*theta = sidechain_properties[i].alpha_beta_gamma1_angle;
			return 0;
		} else if (which_gamma == 2) {
			*r     = sidechain_properties[i].beta_gamma2_distance;
			*theta = sidechain_properties[i].alpha_beta_gamma2_angle;
			return 0;
		} else {
#ifndef ADCP_DEVICE
			fprintf(stderr, "Unknown value %d of which_gamma, must be 1 or 2.\n", which_gamma);
#endif
			return 1;
		}
	}
#ifndef ADCP_DEVICE
	fprintf(stderr, "invalid amino acid character %c%d%d\n", id, isalpha(id), isupper(id));
#endif
	return 0;
}


/* gammalate() rebuilds a sidechain from its gamma angle, 39 lines; its two
   sprintf diagnostics feed stop(), which is a no-op on the device. */
ADCP_DEV_INLINE void gammalate(AA *a, double chi, int which_gamma, model_params *mod_params)
{
	double c1, r, theta;
	triplet x;
	vec3 b;
	char routine_name[]			      = "gammalate";
	char error_string[DEFAULT_LONG_STRING_LENGTH] = "";

	if (chi == DBL_MAX)
		return;
	ADCP_CKPT_IF_NAN(1251, chi);

	/* set the CB-G distance and CA-CB-G angle from the dictionary */
	if (beta_gamma_dist(a->id, which_gamma, &r, &theta, mod_params->sidechain_properties) != 0) {
#ifndef ADCP_DEVICE
		sprintf(error_string, "%s: could not calculate r and theta.", routine_name);
#endif
		stop(error_string);
	}

	/* local frame */
	subtract(x[2], a->cb, a->ca);
	//fprintf(stderr,"cb - ca = [%g %g %g] - [%g %g %g]\n",a->cb[0],a->cb[1],a->cb[2],a->ca[0],a->ca[1],a->ca[2]);
	normalize(x[2]);
	subtract(x[0], a->n, a->ca);
	c1 = dotprod(x[0], x[2]);
	fling(x[0], x[0], -c1, x[2]);
	normalize(x[0]);
	crossprod(x[1], x[2], x[0]);

	ADCP_CKPT_IF_NAN(1252, r);
	ADCP_CKPT_IF_NAN(1253, theta);
	/* spherical coordinates */
	/* in the Euler coordintes PI-(ca-cb-g)angle is the theta angle */
	sphereframe(b, x, r, M_PI - theta, chi);
	ADCP_CKPT_IF_NAN(1250, b[0]);
	if (which_gamma == 1) {
		add(a->g, a->cb, b);
	} else if (which_gamma == 2) {
		add(a->g2, a->cb, b);
	} else {
#ifndef ADCP_DEVICE
		sprintf(error_string, "%s: invalid value for which gamma (%d).", routine_name, which_gamma);
#endif
		stop(error_string);
	}

#ifdef ADCP_SIDECHAIN_GUARD
	/* gammalate() can be reached with a chi whose frame is degenerate, and then
	   the constructed gamma atom is NaN -- which poisons hydrophobic(),
	   electrostatic() and every energy that reads the atom, i.e. the whole
	   energy matrix.  The guard covers BOTH gamma branches (the first version
	   sat inside the which_gamma == 2 branch only, and the which_gamma == 1
	   write of a->g went out unguarded).  The engine's own idiom for a
	   meaningless atom is parking it at FAR (see the initialisation above), so
	   do exactly that.  Build switch: the control arm stays byte-identical. */
	if (!(a->g[0] == a->g[0]) || !(a->g[1] == a->g[1]) || !(a->g[2] == a->g[2])) {
		a->g[0] = FAR * a->num;
		a->g[1] = 0.0;
		a->g[2] = 0.0;
	}
	if (!(a->g2[0] == a->g2[0]) || !(a->g2[1] == a->g2[1]) || !(a->g2[2] == a->g2[2])) {
		a->g2[0] = FAR * a->num;
		a->g2[1] = 0.0;
		a->g2[2] = 0.0;
	}
#endif
}


/* acidate() rebuilds an amino acid's atoms from its chi angles, 67 lines; it is
   what rotate_cyclic() and flipChain() were waiting for, and it carries no live
   diagnostics (the fprintf its body mentions is inside a block comment). */
ADCP_DEV_INLINE void acidate(AA *a, triplet xnt, triplet xct, simulation_params *sim_params)
{
	double *nn, *hh;
	vec3 zz, can, cac; /* bonds Ca-N and Ca-C */
	//double chi1, chi2;

	if (a->etc & CIS) {
		hh = h_;
		nn = n_;
	} else {
		hh = h;
		nn = n;
	}

	/* backbone atoms */
	if (a->id != 'P') {
		vectortriplet(zz, hh, xnt);
		add(a->h, a->ca, zz);
	} else
		scale(a->h, -FAR * a->num, h); /* meaninglessly far */

	vectortriplet(can, nn, xnt);
	add(a->n, a->ca, can);

	vectortriplet(zz, o, xct);
	add(a->o, a->ca, zz);

	vectortriplet(cac, c, xct);
	add(a->c, a->ca, cac);

	/* side chain */
	/* initialise meaninglessly far all */
	scale(a->cb, FAR * a->num, h);
	if ((sim_params->protein_model).use_gamma_atoms != NO_GAMMA) {
		scale(a->g, FAR * a->num, h);
		scale(a->g2, FAR * a->num, h);
	}
#ifdef ADCP_DEVICE
	/* A1: the parking itself can be the poison if the frame table this call
	   reads is device-side and uninitialised -- record the value right here. */
	ADCP_CKPT_IF_NAN(6100, a->g[0]);
	ADCP_CKPT_VAL(6100, a->g[0]);
#endif
	if (a->id != 'G') {
		/* beta carbon */
		branch(zz, can, cac, a->etc & LEV);
		add(a->cb, a->ca, zz);
		//fprintf(stderr,"zz = [%g %g %g]\n",zz[0],zz[1],zz[2]);
		//fprintf(stderr,"a->ca = [%g %g %g]\n",a->ca[0],a->ca[1],a->ca[2]);
		//fprintf(stderr,"a->cb = [%g %g %g]\n",a->cb[0],a->cb[1],a->cb[2]);
		/* possibly gamma atoms */
		if ((sim_params->protein_model).use_gamma_atoms != NO_GAMMA) {
#ifdef LINUS_1995
			/* LINUS 1995 doesn't have CG for PRO */
			if (a->id != 'A' && a->id != 'P') {
#else
			if (a->id != 'A') {
#endif
				/* gamma atom */
				//fprintf(stderr,"gammalate, %d %c\n",a->num,a->id);
				//fprintf(stderr,"a->cb = [%g %g %g]\n",a->cb[0],a->cb[1],a->cb[2]);
	#ifdef ADCP_DEVICE
			if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
				adcp_snap[193] = a->chi1;	/* chi1 pre-gammalate */
#endif
			gammalate(a, a->chi1, 1, &(sim_params->protein_model));
#ifdef ADCP_DEVICE
				ADCP_CKPT_IF_NAN(6101, a->g[0]);
				ADCP_CKPT_VAL(6101, a->g[0]);
#endif
				if (a->id == 'I' || a->id == 'T' || a->id == 'V') {
					/* second gamma atom */
					gammalate(a, a->chi2, 2, &(sim_params->protein_model));
				}
			}
		}
	}

#ifdef ADCP_DEVICE
	/* A1: acidate tail -- this residue's own eight atoms, right where the
	   builder hands it back.  Codes 6000 + atom (h n ca c o cb g g2).  With the
	   volatile cell this splits "NaN born inside acidate" from "NaN written
	   after acidate returned" without any reordering doubt. */
	if (adcp_nan != NULL && *adcp_nan < 0) {
		const vec3 *vv[8] = {&a->h, &a->n, &a->ca, &a->c, &a->o, &a->cb, &a->g, &a->g2};
		for (int at = 0; at < 8; at++)
			if (adcp_bad_fp64((*vv[at])[0]) || adcp_bad_fp64((*vv[at])[1]) || adcp_bad_fp64((*vv[at])[2])) {
				*adcp_nan = 6000 + at;
				break;
			}
	}
#endif

	/* fprintf(stderr, "%g %g\n",
	   cosine(zz, xaa[pos - 1][2]), cosine(zz, xaa[pos][2])); */
}


/* flipChain() reverses a chain segment, 113 lines.  Its one tests() call is a
   probe.c diagnostic hook, compiled out under ADCP_DEVICE as in phase A0. */
ADCP_DEV_INLINE ADCP_NOINLINE int flipChain(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	int start, end, len, toss;
	double alpha;
	vec3 a;
	matrix t;
	const double discrete = 2.0 / RAND_MAX;

	//if(sim_params->NS){
	for (int i = 1; i < chain->NAA; i++) {
		chaint->aat[i].etc     = chain->aa[i].etc;
		chaint->aat[i].num     = chain->aa[i].num;
		chaint->aat[i].id      = chain->aa[i].id;
		chaint->aat[i].chainid = chain->aa[i].chainid;
		chaint->aat[i].SCRot   = chain->aa[i].SCRot;
	}
	//}

	//TODO multi-chain protein
	int pivot_around_end   = 0;
	int pivot_around_start = 0;

	toss = adcp_rand(chain);

	start = 1;
	end   = chain->NAA - 1;

	for (int j = start; j < end; j++) {
		for (int i = 0; i < 3; i++) {
			chaint->xaat[j][i][0] = -chain->xaa[end - j + start - 1][i][0];
			chaint->xaat[j][i][1] = -chain->xaa[end - j + start - 1][i][1];
			chaint->xaat[j][i][2] = -chain->xaa[end - j + start - 1][i][2];
		}
	}

	for (int i = 0; i < 3; i++) {
		chaint->xaat_prev[0][i][0]   = -chain->xaa[end][i][0];
		chaint->xaat_prev[0][i][1]   = -chain->xaa[end][i][1];
		chaint->xaat_prev[0][i][2]   = -chain->xaa[end][i][2];
		chaint->xaat[end][i][0]	     = -chain->xaa_prev[0][i][0];
		chaint->xaat[end][i][1]	     = -chain->xaa_prev[0][i][1];
		chaint->xaat[end][i][2]	     = -chain->xaa_prev[0][i][2];
		(chaint->aat + start)->ca[i] = (chain->aa + end)->ca[i];
	}

	for (int i = start; i < end; i++) { //moving residues start+1 to end-1
		carbonate_f(chaint->aat + i + 1, chaint->aat + i, chaint->xaat[i]);
	}

	//if (swappp == 1) fprintf(stderr, "s %d e %d \n", start, end);

	//building the peptide bonds of the amino acids
	//by now start and end have been adjusted if pivoting
	for (int i = start; i <= end; i++) {
		//if starting at the beginning of the chain with pivot or crankshaft
		//fprintf(stderr,"metropolis pivot %d", pivot_around_end);
		//fprintf(stderr," start %d", start);
		//fprintf(stderr," current %d", i);
		//if (pivot_around_end == 1 && i == start){
		//	fprintf(stderr,"\n");
		//} else {
		//	fprintf(stderr," chain(current) %d", chain->aa[i].chainid);
		//	fprintf(stderr," chain(prev) %d\n", chain->aa[i-1].chainid);
		//}
		if (i == start) {
			//use this chain's xaa_prev for the the direction of the N-terminal NH
			//fprintf(stderr,"acidate %d with xaat_prev1 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat_prev[chain->aa[i].chainid][0][0],chaint->xaat_prev[chain->aa[i].chainid][0][1],chaint->xaat_prev[chain->aa[i].chainid][0][2],chaint->xaat_prev[chain->aa[i].chainid][1][0],chaint->xaat_prev[chain->aa[i].chainid][1][1],chaint->xaat_prev[chain->aa[i].chainid][1][2],chaint->xaat_prev[chain->aa[i].chainid][2][0],chaint->xaat_prev[chain->aa[i].chainid][2][1],chaint->xaat_prev[chain->aa[i].chainid][2][2]);
			//fprintf(stderr,"acidate %d with xaat2 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i][0][0],chaint->xaat[i][0][1],chaint->xaat[i][0][2],chaint->xaat[i][1][0],chaint->xaat[i][1][1],chaint->xaat[i][1][2],chaint->xaat[i][2][0],chaint->xaat[i][2][1],chaint->xaat[i][2][2]);
			acidate(chaint->aat + i, chaint->xaat_prev[chain->aa[i].chainid], chaint->xaat[i], sim_params);
		} else {
			//fprintf(stderr,"acidate %d with xaat1 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i-1][0][0],chaint->xaat[i-1][0][1],chaint->xaat[i-1][0][2],chaint->xaat[i-1][1][0],chaint->xaat[i-1][1][1],chaint->xaat[i-1][1][2],chaint->xaat[i-1][2][0],chaint->xaat[i-1][2][1],chaint->xaat[i-1][2][2]);
			//fprintf(stderr,"acidate %d with xaat2 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i][0][0],chaint->xaat[i][0][1],chaint->xaat[i][0][2],chaint->xaat[i][1][0],chaint->xaat[i][1][1],chaint->xaat[i][1][2],chaint->xaat[i][2][0],chaint->xaat[i][2][1],chaint->xaat[i][2][2]);
			acidate(chaint->aat + i, chaint->xaat[i - 1], chaint->xaat[i], sim_params);
		}
	}

#ifdef ADCP_DEVICE
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
		adcp_snap[160] = chaint->aat[1].g[0];	/* timeline: crankshaft, pre-allowed */
#endif

	//fprintf(stderr, "before flip %g \n", chain->Erg(0,0));
	//double eK = sim_params->protein_model.external_k[0];
	//sim_params->protein_model.external_k[0] = 0.0000001;
	/* testing if move is allowed */
	//if (!allowed(chain,chaint,biasmap,start, end, logLstar,currE, sim_params))
	//	return 0;	/* disregard rejected changes */
	//fprintf(stderr, "after flip %g \n", chain->Erg(0,0));
	//sim_params->protein_model.external_k[0] = eK;

	double ADEnergy_Chaint[ADCP_SCRATCH_NAA - 1];
	//double* ADEnergy_Chaint;
	ADenergyNoClash(ADEnergy_Chaint, 1, chain->NAA - 1, chain, chaint, &(sim_params->protein_model), 0);

	chain->Erg(0, 0) = 0.0;

	for (int j = 1; j < chain->NAA; j++) {
		chain->Erg(0, j) = ADEnergy_Chaint[j - 1];
		chain->Erg(0, 0) += chain->Erg(0, j);
	}

	/* commit accepted changes */

	//fprintf(stderr,"committing amino acid xaa %d - %d\n",start-1,end);

	casttriplet(chain->xaa_prev[chain->aa[end].chainid], chaint->xaat_prev[chain->aa[end].chainid]);

	for (int i = start; i <= end; i++) {
		casttriplet(chain->xaa[i], chaint->xaat[i]);
	}

	//fprintf(stderr,"committing amino acid aa %d - %d\n",start,end);
	for (int i = start; i <= end; i++) {
		chain->aa[i] = chaint->aat[i];
	}
#ifndef ADCP_DEVICE
	tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
#endif
	return 1;
}


/* rotate_cyclic() rotates a stretch of the cyclic chain, 138 lines.  Its two
   fprintf diagnostics and two tests() hooks are compiled out under
   ADCP_DEVICE, as in phase A0. */
ADCP_DEV_INLINE int rotate_cyclic(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	int start, end, len, toss;
	double alpha;
	vec3 a;
	matrix t;
	const double discrete = 2.0 / RAND_MAX;
	//if(sim_params->NS){
	for (int i = 1; i < chain->NAA; i++) {
		chaint->aat[i].etc     = chain->aa[i].etc;
		chaint->aat[i].num     = chain->aa[i].num;
		chaint->aat[i].id      = chain->aa[i].id;
		chaint->aat[i].chainid = chain->aa[i].chainid;
		chaint->aat[i].SCRot   = chain->aa[i].SCRot;
	}
	//}

	//TODO multi-chain protein
	int pivot_around_end   = 0;
	int pivot_around_start = 0;

	toss = adcp_rand(chain);

	start = 1;
	end   = chain->NAA - 1;

	int direction = toss % 100 > 50 ? 1 : -1;

	// shift the middle segments according to directions
	for (int j = start + 1; j < end; j++) {
		for (int i = 0; i < 3; i++) {
			chaint->xaat[j][i][0]	 = chain->xaa[j + direction][i][0];
			chaint->xaat[j][i][1]	 = chain->xaa[j + direction][i][1];
			chaint->xaat[j][i][2]	 = chain->xaa[j + direction][i][2];
			(chaint->aat + j)->ca[i] = (chain->aa + j + direction)->ca[i];
		}
	}

	// handle two terminus, this is designed to work for cyclic peptide but should work for non-cyclic
	if (direction == 1) {
		for (int i = 0; i < 3; i++) {
			chaint->xaat_prev[0][i][0]   = chain->xaa[1][i][0];
			chaint->xaat_prev[0][i][1]   = chain->xaa[1][i][1];
			chaint->xaat_prev[0][i][2]   = chain->xaa[1][i][2];
			chaint->xaat[end][i][0]	     = chain->xaa[1][i][0];
			chaint->xaat[end][i][1]	     = chain->xaa[1][i][1];
			chaint->xaat[end][i][2]	     = chain->xaa[1][i][2];
			chaint->xaat[1][i][0]	     = chain->xaa[2][i][0];
			chaint->xaat[1][i][1]	     = chain->xaa[2][i][1];
			chaint->xaat[1][i][2]	     = chain->xaa[2][i][2];
			(chaint->aat + start)->ca[i] = (chain->aa + 2)->ca[i];
		}
		for (int i = start; i < end; i++) { //moving residues start+1 to end-1
			carbonate_f(chaint->aat + i + 1, chaint->aat + i, chaint->xaat[i]);
		}
	} else {
		for (int i = 0; i < 3; i++) {
			chaint->xaat_prev[0][i][0] = chain->xaa[end - 1][i][0];
			chaint->xaat_prev[0][i][1] = chain->xaa[end - 1][i][1];
			chaint->xaat_prev[0][i][2] = chain->xaa[end - 1][i][2];
			chaint->xaat[end][i][0]	   = chain->xaa[end - 1][i][0];
			chaint->xaat[end][i][1]	   = chain->xaa[end - 1][i][1];
			chaint->xaat[end][i][2]	   = chain->xaa[end - 1][i][2];
			chaint->xaat[1][i][0]	   = chain->xaa[end][i][0];
			chaint->xaat[1][i][1]	   = chain->xaa[end][i][1];
			chaint->xaat[1][i][2]	   = chain->xaa[end][i][2];
			(chaint->aat + end)->ca[i] = (chain->aa + end - 1)->ca[i];
		}
		for (int i = end - 1; i > start; i--) { //moving residues end-1 to start+1
			carbonate_b(chaint->aat + i, chaint->aat + i + 1, chaint->xaat[i]);
		}
	}

	//if (swappp == 1) fprintf(stderr, "s %d e %d \n", start, end);

	//building the peptide bonds of the amino acids
	//by now start and end have been adjusted if pivoting
	for (int i = start; i <= end; i++) {
		//if starting at the beginning of the chain with pivot or crankshaft
		//fprintf(stderr,"metropolis pivot %d", pivot_around_end);
		//fprintf(stderr," start %d", start);
		//fprintf(stderr," current %d", i);
		//if (pivot_around_end == 1 && i == start){
		//	fprintf(stderr,"\n");
		//} else {
		//	fprintf(stderr," chain(current) %d", chain->aa[i].chainid);
		//	fprintf(stderr," chain(prev) %d\n", chain->aa[i-1].chainid);
		//}
		if (i == start) {
			//use this chain's xaa_prev for the the direction of the N-terminal NH
			//fprintf(stderr,"acidate %d with xaat_prev1 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat_prev[chain->aa[i].chainid][0][0],chaint->xaat_prev[chain->aa[i].chainid][0][1],chaint->xaat_prev[chain->aa[i].chainid][0][2],chaint->xaat_prev[chain->aa[i].chainid][1][0],chaint->xaat_prev[chain->aa[i].chainid][1][1],chaint->xaat_prev[chain->aa[i].chainid][1][2],chaint->xaat_prev[chain->aa[i].chainid][2][0],chaint->xaat_prev[chain->aa[i].chainid][2][1],chaint->xaat_prev[chain->aa[i].chainid][2][2]);
			//fprintf(stderr,"acidate %d with xaat2 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i][0][0],chaint->xaat[i][0][1],chaint->xaat[i][0][2],chaint->xaat[i][1][0],chaint->xaat[i][1][1],chaint->xaat[i][1][2],chaint->xaat[i][2][0],chaint->xaat[i][2][1],chaint->xaat[i][2][2]);
			acidate(chaint->aat + i, chaint->xaat_prev[chain->aa[i].chainid], chaint->xaat[i], sim_params);
		} else {
			//fprintf(stderr,"acidate %d with xaat1 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i-1][0][0],chaint->xaat[i-1][0][1],chaint->xaat[i-1][0][2],chaint->xaat[i-1][1][0],chaint->xaat[i-1][1][1],chaint->xaat[i-1][1][2],chaint->xaat[i-1][2][0],chaint->xaat[i-1][2][1],chaint->xaat[i-1][2][2]);
			//fprintf(stderr,"acidate %d with xaat2 %g %g %g %g %g %g %g %g %g\n",i,chaint->xaat[i][0][0],chaint->xaat[i][0][1],chaint->xaat[i][0][2],chaint->xaat[i][1][0],chaint->xaat[i][1][1],chaint->xaat[i][1][2],chaint->xaat[i][2][0],chaint->xaat[i][2][1],chaint->xaat[i][2][2]);
			acidate(chaint->aat + i, chaint->xaat[i - 1], chaint->xaat[i], sim_params);
		}
	}

	//fprintf(stderr, "before rotate %g \n", chain->Erg(0,0));
	double eK				= sim_params->protein_model.external_k[0];
	sim_params->protein_model.external_k[0] = 0.01;
	/* testing if move is allowed */
	if (!allowed(chain, chaint, biasmap, start, end, logLstar, currE, sim_params))
		return 0; /* disregard rejected changes */
#ifndef ADCP_DEVICE
	fprintf(stderr, "after rotate %g \n", chain->Erg(0, 0));
#endif
	sim_params->protein_model.external_k[0] = eK;

#ifndef ADCP_DEVICE
	tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
#endif
	//double ADEnergy_Chaint[chain->NAA-1];
	//double* ADEnergy_Chaint;
	//ADenergyNoClash(ADEnergy_Chaint, 1, chain->NAA-1,chain,chaint,&(sim_params->protein_model), 0);

	//chain->Erg(0, 0) = 0.0;
	//
	//for (int j = 1; j < chain->NAA; j++) {
	//	chain->Erg(0, j) = ADEnergy_Chaint[j - 1];
	//    chain->Erg(0, 0) += chain->Erg(0, j);
	//}

	/* commit accepted changes */

	//fprintf(stderr,"committing amino acid xaa %d - %d\n",start-1,end);

	casttriplet(chain->xaa_prev[chain->aa[end].chainid], chaint->xaat_prev[chain->aa[end].chainid]);

	for (int i = start; i <= end; i++) {
		casttriplet(chain->xaa[i], chaint->xaat[i]);
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "committing rotating amino acid aa %d - %d\n", start, end);
#endif
	for (int i = start; i <= end; i++) {
		chain->aa[i] = chaint->aat[i];
	}
#ifndef ADCP_DEVICE
	tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
#endif
	return 1;
}


/* rotmatrix(), shared with the device (A1's move). */
ADCP_DEV_INLINE void rotmatrix(matrix t, vec3 x, double alpha)
{
	double si, co, q0, q1, q2, q3, p;

	alpha *= 0.5;

	sin_cos(si, co, alpha);

	si *= M_SQRT2;
	co *= M_SQRT2;

	q0 = co;
	q1 = x[0] * si;
	q2 = x[1] * si;
	q3 = x[2] * si;

	p	= q0 * q0 - 1.0;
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


/* sidechain_dihedral2(), shared with the device (A1's move). */
ADCP_DEV_INLINE double sidechain_dihedral2(char id, double chi, sidechain_properties_ *sidechain_properties)
{
	double chi2 = DBL_MAX;
	if (id == 'T' || id == 'I') {
		if (fabs(chi - M_PI_180 * 180) < 1e-5)
			chi2 = 60 * M_PI_180;
		if (fabs(chi - M_PI_180 * 60) < 1e-5)
			chi2 = -60 * M_PI_180;
		if (fabs(chi - M_PI_180 * -60) < 1e-5)
			chi2 = 180 * M_PI_180;
	} else if (id == 'V') {
		if (fabs(chi - M_PI_180 * 180) < 1e-5)
			chi2 = -60 * M_PI_180;
		if (fabs(chi - M_PI_180 * 60) < 1e-5)
			chi2 = 180 * M_PI_180;
		if (fabs(chi - M_PI_180 * -60) < 1e-5)
			chi2 = 60 * M_PI_180;
	}
	//if(chi2 == 0) fprintf(stderr,"Error: cannot calculate chi2 for id %c\n",id);
	return chi2;
}


/* randvector(), shared with the device (A1's move). */
ADCP_DEV_INLINE void randvector(vec3 z, void *rng_owner)
{
	double x1, x2, ll, l;
	const double discrete = 2.0 / RAND_MAX;

	do {
		x1 = discrete * adcp_rand(rng_owner) - 1.0;
		x2 = discrete * adcp_rand(rng_owner) - 1.0;
		ll = x1 * x1 + x2 * x2;
	} while (ll > 1.0);

	z[0] = 1.0 - 2.0 * ll;

	l    = 2.0 * sqrt(1.0 - ll);
	z[1] = x1 * l;
	z[2] = x2 * l;
}


/* matrixvector(), shared with the device (A1's move). */
ADCP_DEV_INLINE void matrixvector(vec3 x, matrix t, vec3 y)
{
	x[0] = dotprod(t[0], y);
	x[1] = dotprod(t[1], y);
	x[2] = dotprod(t[2], y);
}


/* sidechain_dihedral(), shared with the device (A1's move). */
ADCP_DEV_INLINE double sidechain_dihedral(char id, sidechain_properties_ *sidechain_properties)
{
	int i;
	double p_plus60	 = 1 / 3.;
	double p_minus60 = 1 / 3.;
	double ans;
	if ((i = convert_to_index(id)) != -1) {
		p_plus60  = sidechain_properties[i].sidechain_dihedral_gauche_plus_prob;
		p_minus60 = sidechain_properties[i].sidechain_dihedral_gauche_minus_prob;
		double u  = ADCP_RAND() / (double)RAND_MAX;
		if (u < p_plus60)
			ans = 60 * M_PI_180;
		else if (u < p_plus60 + p_minus60)
			ans = -60 * M_PI_180;
		else
			ans = 180 * M_PI_180;
		//Proline is special, it has +- 30 not +- 60
		if (id == 'P')
			ans /= 2;
		return ans;
	}

#ifndef ADCP_DEVICE
	fprintf(stderr, "Error in calculating side chain dihedral angles for residue %c\n", id);
#endif
	return 1;
}


/* rotation(), shared with the device (A1's move). */
ADCP_DEV_INLINE void rotation(triplet x, matrix t, triplet x0)
{
	matrixvector(x[2], t, x0[2]);
	matrixvector(x[1], t, x0[1]);
	crossprod(x[0], x[1], x[2]);
}


/* crankshaftcyclic() is the cyclic-chain crankshaft, 126 lines; its diagnostics are
   compiled out under ADCP_DEVICE. */
ADCP_DEV_INLINE ADCP_NOINLINE int crankshaftcyclic(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	int start, end, len, toss;
	double alpha;
	vec3 a;
	matrix t;
	const double discrete = 2.0 / RAND_MAX;
#ifdef ADCP_DEVICE
	if (adcp_val != NULL && *adcp_val == 0.0)
		*adcp_val = discrete;	/* measured once: inf means RAND_MAX was 0 */
#endif
#ifdef ADCP_AMP_CLAMP
	/* The engine clamps the amplitude only in the negative direction, and only
	   inside move()'s changeamp block, so a positive amplitude can reach inf --
	   and then alpha = inf * (0 - 1) is inf, sin(inf) is NaN, and the rotation
	   matrix poisons every energy the run computes.  Clamp where it is used. */
	if (ampl > M_PI)
		ampl = M_PI;
	else if (ampl < -M_PI)
		ampl = -M_PI;
#endif

	//if(sim_params->NS){
	for (int j = 1; j < chain->NAA; j++) {
		chaint->aat[j].etc     = chain->aa[j].etc;
		chaint->aat[j].num     = chain->aa[j].num;
		chaint->aat[j].id      = chain->aa[j].id;
		chaint->aat[j].chainid = chain->aa[j].chainid;
		chaint->aat[j].SCRot   = chain->aa[j].SCRot;
		for (int i = 0; i < 3; i++) {
			chaint->aat[j].h[i]   = chain->aa[j].h[i];
			chaint->aat[j].n[i]   = chain->aa[j].n[i];
			chaint->aat[j].ca[i]  = chain->aa[j].ca[i];
			chaint->aat[j].c[i]   = chain->aa[j].c[i];
			chaint->aat[j].o[i]   = chain->aa[j].o[i];
			chaint->aat[j].cb[i]  = chain->aa[j].cb[i];
			chaint->aat[j].g[i]   = chain->aa[j].g[i];
			chaint->aat[j].g2[i]  = chain->aa[j].g2[i];
			chaint->xaat[j][i][0] = chain->xaa[j][i][0];
			chaint->xaat[j][i][1] = chain->xaa[j][i][1];
			chaint->xaat[j][i][2] = chain->xaa[j][i][2];
		}
		//chaint->aat[j] = chain->aa[j];
	}
	//}

	/* setup sidechain dihedral angles */
	/* They change with P = 1/4 (unless fixed) */
	if ((sim_params->protein_model).use_gamma_atoms != NO_GAMMA) {
		if (!(sim_params->protein_model).fix_chi_angles && adcp_rand(chain) / (double)RAND_MAX < 0.25) { /* change chi angles */
			for (int i = 1; i < chain->NAA; i++) {
				//fprintf(stderr,"chi angles of amino acid %d",i);
				//fprintf(stderr," %c",chain->aa[i].id);
				//fprintf(stderr," %g",chain->aa[i].chi1); //would fail for G,A
				//fprintf(stderr," %g\n",chain->aa[i].chi2); //would fail for all but V,I,T
				if (chain->aa[i].id != 'G' && chain->aa[i].id != 'A' && chain->aa[i].chi1 != DBL_MAX) {
					chaint->aat[i].chi1 = sidechain_dihedral(chain->aa[i].id, sim_params->protein_model.sidechain_properties); //aa[i].chi1;
				}
				if ((chain->aa[i].id == 'V' || chain->aa[i].id == 'I' || chain->aa[i].id == 'T') && chain->aa[i].chi2 != DBL_MAX) {
					chaint->aat[i].chi2 = sidechain_dihedral2(chain->aa[i].id, chaint->aat[i].chi1, sim_params->protein_model.sidechain_properties); //aa[i].chi2;
				}
			}
#ifdef ADCP_DEVICE
			if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
				adcp_snap[192] = chaint->aat[1].chi1;	/* chi1 after the chi block */
#endif
		} else {
			for (int i = 1; i < chain->NAA; i++) {
				//TODO: we might need this here: if(chain->aa[i].id != 'G' && chain->aa[i].id != 'A') {
				chaint->aat[i].chi1 = chain->aa[i].chi1;
				chaint->aat[i].chi2 = chain->aa[i].chi2;
				//}
			}
		}
	}

	toss = adcp_rand(chain);
	/* segment length */
	len = toss & 0x3; /* segment length minus one */
	/* A segment of len+1 == NAA-1 bonds wraps the moved interval onto its own
	   start (reModNum(end, NAA-1) == start), which makes the rotation axis
	   CA(start)-CA(start) zero and the whole trial NaN.  Cap the segment so the
	   interval stays representable; this only binds for NAA <= 5. */
	if (len > chain->NAA - 3)
		len = chain->NAA - 3;
	if (len < 0)
		len = 0;

	/* segment start */
	start = reModNum(adcp_rand(chain), chain->NAA - 1);
	/* segment end */
	end = (start + len + 1);

	//fprintf(stderr,"committing amino acid xaa %d - %d %d\n",start,end,len);

	/* setup fixed ends for crankshaft or pivot */
	castvec(chaint->aat[start].ca, chain->aa[start].ca);
	casttriplet(chaint->xaat[reModNum(start - 1, chain->NAA - 1)], chain->xaa[reModNum(start - 1, chain->NAA - 1)]);
	castvec(chaint->aat[reModNum(end, chain->NAA - 1)].ca, chain->aa[reModNum(end, chain->NAA - 1)].ca);
	casttriplet(chaint->xaat[reModNum(end, chain->NAA - 1)], chain->xaa[reModNum(end, chain->NAA - 1)]);

	/* magnitude of rotation */
	/* rotate triplets, alpha in [-ampl; +ampl] */
	//ampl = ampl/5;
	{
		/* Same expression, one draw; the diagnostic only runs on the device
		   (A1), and a device printf is the one way to see the value. */
		int dr = adcp_rand(chain);
		alpha = ampl * (discrete * dr - 1.0);
#ifdef ADCP_DEVICE
		if (adcp_val != NULL && adcp_nan != NULL && *adcp_nan < 0 && alpha != alpha)
			*adcp_val = discrete;	/* 2.0/RAND_MAX: inf means RAND_MAX is 0 */
#endif
	}

	/* axis of rotation */
	/* CA_start->CA_end vec3 for internal crankshaft */
	subtract(a, chain->aa[reModNum(end, chain->NAA - 1)].ca, chain->aa[start].ca);
	normalize(a);

	/* rotation matrix */
	rotmatrix(t, a, alpha);
	ADCP_CKPT_IF_NAN(1081, t[0][0]);

	/* rotating the CA_i->CA_i+1 vectors */
	for (int i = start; i < end; i++) {
		rotation(chaint->xaat[reModNum(i, chain->NAA - 1)], t, chain->xaa[reModNum(i, chain->NAA - 1)]);
	}

	/* build trial amino acid CAs using the CA-CA vectors */

	for (int i = start; i < end - 1; i++) { //moving residues start+1 to end-1
		carbonate_f(chaint->aat + reModNum(i + 1, chain->NAA - 1), chaint->aat + reModNum(i, chain->NAA - 1), chaint->xaat[reModNum(i, chain->NAA - 1)]);
	}

	//building the peptide bonds of the amino acids
	//by now start and end have been adjusted if pivoting
	for (int i = start; i <= end; i++) {
		acidate(chaint->aat + reModNum(i, chain->NAA - 1), chaint->xaat[reModNum(i - 1, chain->NAA - 1)], chaint->xaat[reModNum(i, chain->NAA - 1)], sim_params);
	}

#ifdef ADCP_DEVICE
	/* A1: sweep the trial chain after the acidate loop and before allowed, and
	   dump the firing residue, its neighbours AND the two xaa frames that built
	   them.  Degenerate frames (all atoms rebuilt to one identical point) vs a
	   writer between here and allowed -- this one probe separates them.
	   Codes 6200 + res*8 + atom. */
	if (adcp_nan != NULL && *adcp_nan < 0) {
		for (int r = 1; r < chain->NAA; r++) {
			const vec3 *vv[8] = {&chaint->aat[r].h, &chaint->aat[r].n, &chaint->aat[r].ca, &chaint->aat[r].c, &chaint->aat[r].o, &chaint->aat[r].cb, &chaint->aat[r].g, &chaint->aat[r].g2};
			for (int at = 0; at < 8; at++)
				if (adcp_bad_fp64((*vv[at])[0]) || adcp_bad_fp64((*vv[at])[1]) || adcp_bad_fp64((*vv[at])[2])) {
					if (adcp_snap != NULL) {
						adcp_snap[0] = 6200;
						adcp_snap[1] = r;
						adcp_snap[2] = at;
						adcp_snap[3] = chain->NAA;
						int base = 4;
						for (int rr = r - 1; rr <= r + 1; rr++) {
							if (rr < 1 || rr > chain->NAA - 1) {
								adcp_snap[base] = -12345;
								for (int z = 1; z < 26; z++)
									adcp_snap[base + z] = 0;
								base += 26;
								continue;
							}
							const AA *ar = &chaint->aat[rr];
							adcp_snap[base] = (double)ar->id;
							adcp_snap[base + 1] = (double)ar->etc;
							const vec3 *vw[8] = {&ar->h, &ar->n, &ar->ca, &ar->c, &ar->o, &ar->cb, &ar->g, &ar->g2};
							for (int at2 = 0; at2 < 8; at2++) {
								adcp_snap[base + 2 + at2 * 3] = (*vw[at2])[0];
								adcp_snap[base + 3 + at2 * 3] = (*vw[at2])[1];
								adcp_snap[base + 4 + at2 * 3] = (*vw[at2])[2];
							}
							base += 26;
						}
						/* the two frames that built residue r */
						const triplet *fr[2] = {&chaint->xaat[reModNum(r - 1, chain->NAA - 1)], &chaint->xaat[reModNum(r, chain->NAA - 1)]};
						for (int f = 0; f < 2; f++)
							for (int row = 0; row < 3; row++)
								for (int c = 0; c < 3; c++)
									adcp_snap[base + f * 9 + row * 3 + c] = (*fr[f])[row][c];
					}
					*adcp_nan = 6200 + r * 8 + at;
					break;
				}
			if (*adcp_nan >= 0)
				break;
		}
	}
#endif
	/* testing if move is allowed */
	if (!allowed(chain, chaint, biasmap, start, end, logLstar, currE, sim_params))
		return 0; /* disregard rejected changes */
	//if (swappp == 1) fprintf(stderr, "s %d e %d \n", start, end);

	/* commit accepted changes */

	//fprintf(stderr,"committing amino acid xaa %d - %d\n",start-1,end);

	casttriplet(chain->xaa[reModNum(start - 1, chain->NAA - 1)], chaint->xaat[reModNum(start - 1, chain->NAA - 1)]);
	for (int i = start; i <= end; i++) {
		casttriplet(chain->xaa[reModNum(i, chain->NAA - 1)], chaint->xaat[reModNum(i, chain->NAA - 1)]);
	}
	//fprintf(stderr,"committing amino acid aa %d - %d\n",start,end);
	for (int i = start; i <= end; i++) {
		chain->aa[reModNum(i, chain->NAA - 1)] = chaint->aat[reModNum(i, chain->NAA - 1)];
	}
	return 1;
}


/* crankshaft() rotates a bond-driven segment: 436 lines, the machinery's last
   dependency besides move() itself.  Its 27 diagnostic statements become
   (void)0 -- compiled out on the device and silent on the host, which is the
   A0 treatment; the PDB the golden hash covers does not carry them. */
ADCP_DEV_INLINE ADCP_NOINLINE int crankshaft(Chain *chain, Chaint *chaint, Biasmap *biasmap, double ampl, double logLstar, double *currE, simulation_params *sim_params)
{
	int start, end, len, toss;
	double alpha;
	vec3 a;
	matrix t;
	const double discrete = 2.0 / RAND_MAX;
#ifdef ADCP_DEVICE
	if (adcp_val != NULL && *adcp_val == 0.0)
		*adcp_val = discrete;	/* measured once: inf means RAND_MAX was 0 */
#endif
#ifdef ADCP_AMP_CLAMP
	/* The engine clamps the amplitude only in the negative direction, and only
	   inside move()'s changeamp block, so a positive amplitude can reach inf --
	   and then alpha = inf * (0 - 1) is inf, sin(inf) is NaN, and the rotation
	   matrix poisons every energy the run computes.  Clamp where it is used. */
	if (ampl > M_PI)
		ampl = M_PI;
	else if (ampl < -M_PI)
		ampl = -M_PI;
#endif

	//if(sim_params->NS){
	for (int i = 1; i < chain->NAA; i++) {
		chaint->aat[i].etc     = chain->aa[i].etc;
		chaint->aat[i].num     = chain->aa[i].num;
		chaint->aat[i].id      = chain->aa[i].id;
		chaint->aat[i].chainid = chain->aa[i].chainid;
		chaint->aat[i].SCRot   = chain->aa[i].SCRot;
	ADCP_CKPT_IF_NAN(1071, ampl);
	ADCP_CKPT(100);
	}
	//}

	ADCP_CKPT(101);
	/* setup sidechain dihedral angles */
	/* They change with P = 1/4 (unless fixed) */
	if ((sim_params->protein_model).use_gamma_atoms != NO_GAMMA) {
		if (!(sim_params->protein_model).fix_chi_angles && adcp_rand(chain) / (double)RAND_MAX < 0.25) { /* change chi angles */
			for (int i = 1; i < chain->NAA; i++) {
				//(void)0;
				//(void)0;
				//(void)0; //would fail for G,A
				//(void)0; //would fail for all but V,I,T
				if (chain->aa[i].id != 'G' && chain->aa[i].id != 'A' && chain->aa[i].chi1 != DBL_MAX) {
					chaint->aat[i].chi1 = sidechain_dihedral(chain->aa[i].id, sim_params->protein_model.sidechain_properties); //aa[i].chi1;
				}
				if ((chain->aa[i].id == 'V' || chain->aa[i].id == 'I' || chain->aa[i].id == 'T') && chain->aa[i].chi2 != DBL_MAX) {
					chaint->aat[i].chi2 = sidechain_dihedral2(chain->aa[i].id, chaint->aat[i].chi1, sim_params->protein_model.sidechain_properties); //aa[i].chi2;
				}
			}
#ifdef ADCP_DEVICE
			if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
				adcp_snap[192] = chaint->aat[1].chi1;	/* chi1 after the chi block */
#endif
		} else {
			for (int i = 1; i < chain->NAA; i++) {
				//TODO: we might need this here: if(chain->aa[i].id != 'G' && chain->aa[i].id != 'A') {
				chaint->aat[i].chi1 = chain->aa[i].chi1;
				chaint->aat[i].chi2 = chain->aa[i].chi2;
				//}
			}
		}
	}

	ADCP_CKPT(102);
	// Calculate the look-up table of allowed MC moves on the 1st call.
	// This will avoid moves involving residues on more than 1 chain
	//            TODO:                     and fixed atoms.
	if (!sim_params->MC_lookup_table_filled) {
		(void)0;
		// Use the sequence for this, where chain breaks are marked.
		if (sim_params->seq == NULL || sim_params->sequence == NULL) {
			(void)0;
			(void)0;
			stop("sequence is not present in sim_params for MC lookup table calculation\n");
		}
		//allocate memory
		//(void)0;
		int N			      = (sim_params->NAA - 1 + sim_params->Nchains);
		if (4 * N > MAX_MC_LOOKUP)
			stop("MC_lookup_table bound MAX_MC_LOOKUP exceeded.");
		sim_params->MC_lookup_table_filled = 1;

		(void)0;
		for (int i = 1; i < sim_params->NAA; i++) {
			(void)0;
		}
		(void)0;
		(void)0;
		for (int i = 1; i < sim_params->NAA; i++) {
			if (chain->aa[i].etc & FIXED)
				(void)0;
			else
				(void)0;
		}
		(void)0;
		(void)0;
		for (int i = 1; i < sim_params->NAA; i++) {
			if (chain->aa[i].etc & CONSTRAINED)
				(void)0;
			else
				(void)0;
		}
		(void)0;
		(void)0;
		for (int i = 1; i < sim_params->NAA; i++) {
			(void)0;
		}
		(void)0;

		//(void)0;
		//fill in lookup table
		for (int i = 0; i < 4; i++) { // loop length can be 0-4
			int next = 0;
			(void)0;
			int fixed_moves = 0;				  //counter for moves disallowed due to fixed atoms
			for (int j = 1; j < (sim_params->NAA - i); j++) { //start of loop

				//Check if any of the atoms would be fixed
				int any_fixed = 0;
				for (int k = j; k < j + i + 1; k++) {
					if ((chain->aa[k].etc & FIXED) && (chain->aa[j].chainid == chain->aa[k].chainid))
						any_fixed = 1;
				}
				if (any_fixed) {
					if (chain->aa[j].chainid == chain->aa[j + i].chainid) {
						(void)0;

						fixed_moves++;
					}
					//also count the extra move at the beginning of the chain
					if (j == 1) {
						if (chain->aa[j].chainid == chain->aa[j + i].chainid)
							fixed_moves++;
					} else {
						if (chain->aa[j].chainid != chain->aa[j - 1].chainid && chain->aa[j].chainid == chain->aa[j + i].chainid)
							fixed_moves++;
					}
					//also count the extra move at the end of the mid-chain
					if (chain->aa[j].chainid != chain->aa[j + 1].chainid && !chain->aa[j + 1].etc & FIXED)
						fixed_moves++;
					continue;
				}

				//no fixed atoms, add the move(s).

				//if it's the beginning of the chain, and the chain is long enough, also add the previous amino acid
				if (j == 1) { //first beginning
					if (chain->aa[j].chainid == chain->aa[j + i].chainid) {
						sim_params->MC_lookup_table[i * N + next] = j - 1;
						(void)0;
						next++;
					}
				} else { // j > 1, also check chainID differs from previous aa
					if (chain->aa[j].chainid != chain->aa[j - 1].chainid && chain->aa[j].chainid == chain->aa[j + i].chainid && !chain->aa[j - i].etc & FIXED) {
						sim_params->MC_lookup_table[i * N + next] = j - 1;
						(void)0;
						next++;
					}
				}
				//if it's inside the chain or at the end
				if (chain->aa[j].chainid == chain->aa[j + i].chainid) {
					sim_params->MC_lookup_table[i * N + next] = j;
					(void)0;
					next++;
				}
			}
			//(void)0;
			(void)0;
			int N_len = (sim_params->NAA - 1) + (1 - i) * sim_params->Nchains; //number of possibilities for this len
			if ((next + fixed_moves) != N_len) {
				//(void)0;
				stop("Something has gone wrong.  Maybe too short chains?\n");
				//} else {
				//	(void)0;
			}
			sim_params->MC_lookup_table_n[i] = next; //the number of valid moves
			for (int j = next; j < (sim_params->NAA - 1 + sim_params->Nchains); j++) {
				sim_params->MC_lookup_table[i * N + next] = -1;
				(void)0;
				next++;
			}
			(void)0;
		}
	}

	ADCP_CKPT(103);
	//stop("Everything is OK.");

	//TODO multi-chain protein
	int pivot_around_end   = 0;
	int pivot_around_start = 0;

	toss = adcp_rand(chain);
	/* segment length */
	len = toss & 0x3; /* segment length minus one */
	if (len > chain->NAA - 2)
		len = chain->NAA - 2;

	//(void)0;
	/* amino acids are numbered from 1 to NAA-1 */
	/* segment could start 1 before the first amino acid and end 1 after the last amino acid (pivot moves) or within the chain (crankshaft moves) */

	int N = (sim_params->NAA - 1 + sim_params->Nchains);
	//int N_len = (chain->NAA - 1) + (1 - len) * sim_params->Nchains; //number of possibilities for this len (this has been checked when building the lookup table)
	int N_len = sim_params->MC_lookup_table_n[len]; //the number of valid moves (taking into account fixed amino acids)
	//(void)0;

	/* segment start */
	start = sim_params->MC_lookup_table[len * N + (toss >> 2) % N_len];
	/* segment end */
	if ((sim_params->protein_model).fix_CA_atoms) {
		end = start + 1;
	} else {
		end = start + len + 1;
	}
	if (start < 0 || end < 0) { //hit a -1 in the table!
		stop("Something has gone wrong when selecting amino acids for the MC move.\n");
	}
	//(void)0;
	for (int ai = start; ai < end; ai++) {
		if (chain->aa[ai].etc & FIXED) {
			(void)0;
			(void)0;
			stop("crankshaft: tried to move fixed amino acid.\n");
		}
	}
	ADCP_CKPT(104);
	int swappp = 0;
	//for cyclic peptide Gary Hack
	while (sim_params->protein_model.external_potential_type2 == 4 && (start == 0 || end == chain->NAA) && ((toss % 50) > chain->Erg(1, 0))) {
		toss = adcp_rand(chain);
		len  = toss & 0x3; /* segment length minus one */
		if (len > chain->NAA - 2)
			len = chain->NAA - 2;
		N_len = sim_params->MC_lookup_table_n[len];
		start = sim_params->MC_lookup_table[len * N + (toss >> 2) % N_len];
		if ((sim_params->protein_model).fix_CA_atoms) {
			end = start + 1;
		} else {
			end = start + len + 1;
		}
		swappp = 1;
		//(void)0;
	}
	//if (swappp == 1) (void)0;
	//(void)0;

	if (chain->Erg(0, 0) > 1000)
		ampl = 2 * ampl;

	/* pivot or crankshaft */
	if (start == 0) {
		pivot_around_end = 1;
		//(void)0;
		ampl = 1.5 * ampl;
	} else if (end == sim_params->NAA) {
		pivot_around_start = 1;
		ampl		   = 1.5 * ampl;
		//(void)0;
	} else if (chain->aa[start].chainid != chain->aa[end].chainid) {
		//(void)0;
		if (len == 0) {
			/* special case for multi-chain protein at chain break for len=0 (2 amino acids) */
			if (adcp_rand(chain) & 0x2) {
				pivot_around_start = 1;
				//(void)0;
			} else {
				pivot_around_end = 1;
				//(void)0;
			}
		} else {
			if (chain->aa[start].chainid == chain->aa[start + 1].chainid) {
				pivot_around_start = 1;
				//(void)0;
			} else if (chain->aa[end].chainid == chain->aa[end - 1].chainid) {
				pivot_around_end = 1;
				//(void)0;
			} else {
				stop("something has gone wrong at the MC move selection\n");
			}
		}
		//} else {// else crankshaft
		//(void)0;
		//(void)0;
	}

	ADCP_CKPT(105);
	/* setup fixed ends for crankshaft or pivot */
	if (pivot_around_end != 1) {				     // there is a fixed start site
		casttriplet(chaint->xaat[start], chain->xaa[start]); //TODO: use start - 1 ??
		castvec(chaint->aat[start].ca, chain->aa[start].ca);
		//TODO we will also need xaa[start-1]
		if (start == 1) { //if chain start, use x_prev
			casttriplet(chaint->xaat_prev[chain->aa[end].chainid], chain->xaa_prev[chain->aa[end].chainid]);
			//(void)0;
			//(void)0;
		} else if (chain->aa[start].chainid != chain->aa[start - 1].chainid) {
			casttriplet(chaint->xaat_prev[chain->aa[end].chainid], chain->xaa_prev[chain->aa[end].chainid]);
			//(void)0;
			//(void)0;
		} else {
			casttriplet(chaint->xaat[start - 1], chain->xaa[start - 1]);
		}
	} else {
		//we will also need the xaa[start-1], stored in xaa_prev for chain beginnings
		casttriplet(chaint->xaat_prev[chain->aa[end].chainid], chain->xaa_prev[chain->aa[end].chainid]);
		//(void)0;
		//(void)0;
	}
	if (pivot_around_start != 1) { // there is a fixed end site
		casttriplet(chaint->xaat[end], chain->xaa[end]);
		castvec(chaint->aat[end].ca, chain->aa[end].ca);
	}

	ADCP_CKPT(106);
	/* magnitude of rotation */
	/* rotate triplets, alpha in [-ampl; +ampl] */
	alpha = ampl * (discrete * adcp_rand(chain) - 1.0);
	ADCP_CKPT_IF_NAN(1072, alpha);
#ifdef ADCP_DEVICE
	if (adcp_val != NULL && adcp_nan != NULL && *adcp_nan == 1072)
		*adcp_val = alpha;
#endif

	ADCP_CKPT(107);
	/* axis of rotation */
	if (pivot_around_start != 1 && pivot_around_end != 1) {
		/* CA_start->CA_end vec3 for internal crankshaft */
		subtract(a, chain->aa[end].ca, chain->aa[start].ca);
		normalize(a);
	} else
		/* random vec3 for pivot at chain end */
		randvector(a, chain);
	ADCP_CKPT_IF_NAN(1073, a[0]);

	/* rotation matrix */
	rotmatrix(t, a, alpha);

#ifdef ADCP_DEVICE
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
		for (int c = 0; c < 9; c++)
			adcp_snap[218 + c] = ((const double *)chaint->xaat)[((size_t)1) * 9 + c];	/* xaat[1] before rotation */
		for (int c = 0; c < 9; c++)
			adcp_snap[227 + c] = ((const double *)chain->xaa)[((size_t)chain->aa[1].chainid) * 9 + c];	/* xaa_prev[chainid] source */
		for (int c = 0; c < 9; c++)
			adcp_snap[236 + c] = ((const double *)chain->xaa)[((size_t)1) * 9 + c];	/* xaa[1] source */
		for (int c = 0; c < 3; c++)
			adcp_snap[245 + c] = t[c][0];
	}
#endif
	ADCP_CKPT(108);
	/* rotating the CA_i->CA_i+1 vectors */
	for (int i = start; i < end; i++) {
		if (pivot_around_end == 1 && i == start) {
			//do not change the xaa of the previous chain, use this chain's xaa_prev instead
			rotation(chaint->xaat_prev[chain->aa[end].chainid], t, chain->xaa_prev[chain->aa[end].chainid]);
		} else {
			rotation(chaint->xaat[i], t, chain->xaa[i]);
		}
	}
	ADCP_CKPT(109);
#ifdef ADCP_DEVICE
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0) {
		for (int c = 0; c < 9; c++)
			adcp_snap[254 + c] = ((const double *)chaint->xaat)[((size_t)1) * 9 + c];	/* xaat[1] after rotation */
		for (int c = 0; c < 9; c++)
			adcp_snap[263 + c] = ((const double *)chain->xaa)[((size_t)chain->aa[1].chainid) * 9 + c];	/* xaa_prev[chainid] after */
	}
#endif
	ADCP_CKPT(109);
	ADCP_CKPT_IF_NAN(1091, chaint->xaat[start][0][0]);
	/* build trial amino acid CAs using the CA-CA vectors */
	if (pivot_around_end != 1) {			// start rotation from the start site
		for (int i = start; i < end - 1; i++) { //moving residues start+1 to end-1
			carbonate_f(chaint->aat + i + 1, chaint->aat + i, chaint->xaat[i]);
		}
		if (pivot_around_start == 1)
			end--;
	} else {					//pivot around end
		for (int i = end - 1; i > start; i--) { //moving residues end-1 to start+1
			carbonate_b(chaint->aat + i, chaint->aat + i + 1, chaint->xaat[i]);
		}
		start++;
	}

	//if (swappp == 1) (void)0;

	ADCP_CKPT(110);
	ADCP_CKPT_IF_NAN(1101, chaint->aat[end].ca[0]);
	//building the peptide bonds of the amino acids
	//by now start and end have been adjusted if pivoting
	for (int i = start; i <= end; i++) {
		//if starting at the beginning of the chain with pivot or crankshaft
		//(void)0;
		//(void)0;
		//(void)0;
		//if (pivot_around_end == 1 && i == start){
		//	(void)0;
		//} else {
		//	(void)0;
		//	(void)0;
		//}
		if ((pivot_around_end == 1 && i == start) || (chain->aa[i].chainid != chain->aa[i - 1].chainid)) {
			//use this chain's xaa_prev for the the direction of the N-terminal NH
			//(void)0;
			//(void)0;
			acidate(chaint->aat + i, chaint->xaat_prev[chain->aa[i].chainid], chaint->xaat[i], sim_params);
		} else {
			//(void)0;
			//(void)0;
			acidate(chaint->aat + i, chaint->xaat[i - 1], chaint->xaat[i], sim_params);
		}
	}

	ADCP_CKPT(111);
	ADCP_CKPT_IF_NAN(1111, chain->aa[start].ca[0]);
	/* testing if move is allowed */
	if (!allowed(chain, chaint, biasmap, start, end, logLstar, currE, sim_params))
		return 0; /* disregard rejected changes */
	ADCP_CKPT(112);
	//if (swappp == 1) (void)0;

	/* commit accepted changes */

	//(void)0;
	if ((pivot_around_end == 1) || (chain->aa[start].chainid != chain->aa[start - 1].chainid)) { //update this chain's xaa_prev
		casttriplet(chain->xaa_prev[chain->aa[end].chainid], chaint->xaat_prev[chain->aa[end].chainid]);
		//(void)0;
	} else {
		casttriplet(chain->xaa[start - 1], chaint->xaat[start - 1]);
	}
	for (int i = start; i <= end; i++) {
		casttriplet(chain->xaa[i], chaint->xaat[i]);
	}

	//(void)0;
	for (int i = start; i <= end; i++) {
		chain->aa[i] = chaint->aat[i];
	}

	ADCP_CKPT(113);
	return 1;
}


/* move() dispatches every move type the sampler uses -- the last function of
   the metropolis.c machinery, 145 lines.  Its diagnostics become (void)0. */
ADCP_DEV_INLINE int move(Chain *chain, Chaint *chaint, Biasmap *biasmap, double logLstar, double *currE, int changeamp, simulation_params *sim_params)
{ /*Changed so amplitude does not depend on history of chain 

	changeamp = 0 for normal use
	changeamp = 1 if we are wanting to use the MC move in calculation of new
				amplitude
	changeamp = -1 if we are reseting accept and reject to start the calculation of 
					a new amplitude 

*/
	//static int score = 0
	static int transaccept = 0, reject = 0;
	int moved = 0;
#ifdef ADCP_STATS
	adcp_stat_moves++;
#endif
	if (changeamp == -1) {
		sim_params->accept_counter = 0;
		sim_params->reject_counter = 0;
		transaccept		   = 0;
	}
	if (sim_params->protein_model.external_potential_type2 == 4 && chain->Erg(1, 0) < 0.1) {
		if (crankshaftcyclic(chain, chaint, biasmap, sim_params->amplitude, logLstar, currE, sim_params)) {
			sim_params->accept_counter++;
			moved = 1;
		}

	} else if (crankshaft(chain, chaint, biasmap, sim_params->amplitude, logLstar, currE, sim_params)) { /* accepted */
		sim_params->accept_counter++;
#ifdef ADCP_STATS
		adcp_stat_accept++;
#endif
		moved = 1;
		//(void)0;
		/*if (changeamp && amplitude < 0.0 && ++score > 16 && amplitude > -M_PI) {
			score = 0;
			amplitude *= 1.1;
		}*/
	}

	else if (sim_params->protein_model.external_potential_type == 5 && adcp_rand(chain) % 100 < 10 && transmove(chain, chaint, biasmap, sim_params->amplitude, logLstar, currE, sim_params)) { /* accepted */
																							 //	//sim_params->accept_counter++;
		transaccept++;
#ifdef ADCP_STATS
		adcp_stat_transaccept++;
#endif
		moved = 1;
		//	//(void)0;
		//	/*if (changeamp && amplitude < 0.0 && ++score > 16 && amplitude > -M_PI) {
		//	score = 0;
		//	amplitude *= 1.1;
		//	}*/
	} else { /* rejected */
		sim_params->reject_counter++;
#ifdef ADCP_STATS
		adcp_stat_reject++;
#endif
		/*if (changeamp && amplitude < 0.0 && --score < -32) {
			score = 0;
			amplitude *= 0.9;
		}*/
	}
	// used to be 1024!! gary hack
	if (sim_params->accept_counter + sim_params->reject_counter + transaccept == 100000) {
		sim_params->acceptance = sim_params->accept_counter / 100000.;
		if (sim_params->acceptance < 0.01)
			(void)0;
		if (changeamp) {
			if (sim_params->acceptance_rate_tolerance <= 0)
				stop("The acceptance rate tolerance must be positive.");
			if (sim_params->acceptance_rate_tolerance >= 1)
				stop("The acceptance rate tolerance must be smaller than 1.");
			if (sim_params->amplitude_changing_factor <= 0)
				stop("The amplitude changing factor must be positive.");
			if (sim_params->amplitude_changing_factor >= 1)
				stop("The amplitude changing factor must be smaller than 1.");
			if (sim_params->amplitude < 0.0 && sim_params->acceptance < sim_params->acceptance_rate - sim_params->acceptance_rate_tolerance)
				sim_params->amplitude *= sim_params->amplitude_changing_factor;
			else if (sim_params->acceptance > sim_params->acceptance_rate + sim_params->acceptance_rate_tolerance)
				sim_params->amplitude /= sim_params->amplitude_changing_factor;
			if (sim_params->amplitude < -M_PI)
				sim_params->amplitude = -M_PI;
#ifdef ADCP_AMP_CLAMP
			/* Only the negative direction is bounded, so a positive amplitude
			   grows without limit -- and once it is inf, alpha = ampl * 0 is
			   NaN and the whole run is void.  A build switch: the control arm
			   of the Track-B licence stays byte-identical to the baseline. */
			if (sim_params->amplitude > M_PI)
				sim_params->amplitude = M_PI;
#endif
		}
		sim_params->accept_counter = 0;
		sim_params->reject_counter = 0;
		transaccept		   = 0;
	}
	return moved;
}


/* adcp_mc_loop() is the step function phase A0 extracted: one replica, no file
   writes, no allocation, no globals.  It is here so the device translation
   unit can drive it, and the logging/probe names it uses are defined above
   with main.c's semantics on the host. */
ADCP_DEV_INLINE void adcp_mc_loop(struct adcp_replica *rep, Chain *chain, Chaint *chaint,
			 Biasmap *biasmap, simulation_params *sim_params)
{
	unsigned int i;
	double temp;


	int swapLength		= 10;
	int noImprovHeatSteps	= 1000000;
	int noImprovStopSteps	= 10000000;
	int swapBadSteps	= 50000;
	int swapMutateSteps	= 200000;
	int swapGoodSteps	= 100000;
	double goodEnergyDiff	= 5.0;
	double rmsdCutoff	= 4;
	int annealSteps		= 10000;
	double annealFactor	= 1.02;
	double heatFactor	= 0.5;
	int swapAneal		= 1;
	int swapGoodProb	= 5000;
	int swapBadProb		= 9500;
	int swapTransMutate	= 1;
	int swapFlipChain	= 0;


		for (i = 1; i < sim_params->stretch * sim_params->pace; i++) {
			if (rep->stopSignal)
				break;
			ADCP_CKPT_IF_NAN(1184, sim_params->amplitude);
			ADCP_CKPT_IF_NAN(1185, sim_params->amplitude_changing_factor);
			ADCP_CKPT_IF_NAN(1186, sim_params->acceptance);
			ADCP_CKPT_IF_NAN(1187, sim_params->acceptance_rate);
			//rep->targetBestTemp = g_sim.targetBest;
			if (!sim_params->keep_amplitude_fixed) { // potentially alter amplitude
				if ((i % 1000000 == 1 && i < 10000000) || (i % 10000000 == 1)) {
					energy_matrix_print(rep->swapChains[swapLength], biasmap, &(sim_params->protein_model));
					/* This bit ensures the amplitude of the moves
					is independent of the chain's history*/
					//copybetween(chain2, chain);
					move(chain, chaint, biasmap, 0.0, &temp, -1, sim_params);
					//for (j = 1; (j < sim_params->pace || j < 1024); j++) {
					//	move(chain2, chaint, biasmap, 0.0, &temp, 1, sim_params);
					//}
				} else {
					rep->moved = move(chain, chaint, biasmap, 0, &temp, 0, sim_params);
				}
			}

			/* A1: sweep BEFORE the first move -- did the uploaded state already carry a
	   non-finite sidechain atom (aat_init leaves coordinates unset; the host's
	   fulfill builds them, the copy is faithful), or is it created here?
	   Codes 5000 + res*8 + atom; current chain +100000. */
#ifdef ADCP_DEVICE
	if (adcp_nan != NULL && *adcp_nan < 0) {
		const AA *chains[2] = { chaint->aat, chain->aa };
		for (int cc = 0; cc < 2 && *adcp_nan < 0; cc++) {
			const AA *arr = chains[cc];
			for (int r = 1; r < chain->NAA; r++) {
				const vec3 *vv[8] = {&arr[r].h, &arr[r].n, &arr[r].ca, &arr[r].c, &arr[r].o, &arr[r].cb, &arr[r].g, &arr[r].g2};
				for (int at = 0; at < 8; at++)
					if (!((*vv[at])[0] == (*vv[at])[0]) || !((*vv[at])[1] == (*vv[at])[1]) || !((*vv[at])[2] == (*vv[at])[2])) {
						*adcp_nan = 5000 + r * 8 + at + cc * 100000;
						break;
					}
				if (*adcp_nan >= 0)
					break;
			}
		}
	}
#endif
#ifdef ADCP_DEVICE
	if (adcp_snap != NULL && adcp_nan != NULL && *adcp_nan < 0)
		adcp_snap[161] = chaint->aat[1].g[0];	/* timeline: post-move */
#endif
	/* A1: after any move, sweep the trial and current chains for the
			   first non-finite coordinate.  Code 2000 + res*8 + atom
			   (atom order: h n ca c o cb g g2; trial +100000). */
#ifdef ADCP_DEVICE
			if (adcp_nan != NULL && *adcp_nan < 0) {
				const AA *chains[2] = { chaint->aat, chain->aa };
				for (int cc = 0; cc < 2 && *adcp_nan < 0; cc++) {
					const AA *arr = chains[cc];
					for (int r = 1; r < chain->NAA; r++) {
						const vec3 *vv[8] = {&arr[r].h, &arr[r].n, &arr[r].ca, &arr[r].c, &arr[r].o, &arr[r].cb, &arr[r].g, &arr[r].g2};
						for (int at = 0; at < 8; at++)
							if (!((*vv[at])[0] == (*vv[at])[0]) || !((*vv[at])[1] == (*vv[at])[1]) || !((*vv[at])[2] == (*vv[at])[2])) {
								*adcp_nan = 2000 + r * 8 + at + cc * 100000;
								break;
							}
						if (*adcp_nan >= 0)
							break;
					}
				}
			}
#endif
			if (rep->moved && adcp_rand(chain) % 1000 < 10)
				transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 0);

			rep->inCache		       = 0;
			rep->currIndex	       = i;
			{
				/* Same expression, same order; the split only says which term
				   went non-finite first (A1 diagnosis). */
				double tt = totenergy(chain);
				double ee = extenergy(chain);
				double ll = locenergy(chain);
				ADCP_CKPT_IF_NAN(1181, tt);
				ADCP_CKPT_IF_NAN(1182, ee);
				ADCP_CKPT_IF_NAN(1183, ll);
				g_sim.currTargetEnergy = sim_params->protein_model.opt_totE_weight * tt + sim_params->protein_model.opt_extE_weight * ee + sim_params->protein_model.opt_firstlastE_weight * ll;
			}
			ADCP_CKPT_IF_NAN(1131, g_sim.currTargetEnergy);

			//do a hard minimization if energy is good
			if (g_sim.currTargetEnergy - g_sim.targetBest <= goodEnergyDiff) {
				// also do a hard minimization
				transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
				// update the energy
				{
					/* Same expression, same order; the split only says which term
					   went non-finite first (A1 diagnosis). */
					double tt = totenergy(chain);
					double ee = extenergy(chain);
					double ll = locenergy(chain);
					ADCP_CKPT_IF_NAN(1181, tt);
					ADCP_CKPT_IF_NAN(1182, ee);
					ADCP_CKPT_IF_NAN(1183, ll);
					g_sim.currTargetEnergy = sim_params->protein_model.opt_totE_weight * tt + sim_params->protein_model.opt_extE_weight * ee + sim_params->protein_model.opt_firstlastE_weight * ll;
				}
			}

			if (sim_params->protein_model.external_k[0] < rep->external_k && rep->currIndex % annealSteps == 0) {
				sim_params->protein_model.external_k[0] = annealFactor * sim_params->protein_model.external_k[0];
				//ADCP_LOG( "annealing %g \n", sim_params->protein_model.external_k[0]);
			} else if (sim_params->protein_model.external_k[0] > rep->external_k) {
				ADCP_LOG( "annealing complete \n");
				sim_params->protein_model.external_k[0] = rep->external_k;
			}

			if (g_sim.currTargetEnergy - rep->lastTargetEnergy < 0.001 && g_sim.currTargetEnergy - rep->lastTargetEnergy > -0.001) {
				rep->stuckcount++;
				if (rep->stuckcount >= 1000) {
					rep->swapInd = adcp_rand(chain) % (swapLength + 1);
					{
						int cand = rep->swapInd;
						int swapTries = 1000;
						while (swapTries-- > 0) {
							if (rep->swapEnergy[cand] <  g_sim.currTargetEnergy)
								break;
							cand = adcp_rand(chain) % (swapLength + 1);
						}
						rep->swapInd = cand;
					}
					//rep->swapInd = swapLength;
					ADCP_LOG( "swap out stuck curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
					copybetween(chain, rep->swapChains[rep->swapInd]);
					rep->lastTargetEnergy = rep->swapEnergy[rep->swapInd];
					rep->lastIndex	 = rep->currIndex;
					rep->stuckcount	 = 0;
				}
				continue;
			} else {
				rep->stuckcount	 = 0;
				rep->lastTargetEnergy = g_sim.currTargetEnergy;
			}
			//best energy found
			if (g_sim.currTargetEnergy - g_sim.targetBest < -0.001) {
				//reset temp;
				if (sim_params->protein_model.external_k[0] != rep->external_k && rep->currIndex > 100000) {
					ADCP_LOG( "best energy found, reset temp\n");
					sim_params->protein_model.external_k[0] = rep->external_k;
				}

				//record energy and reset indices;
				rep->resetIndex    = rep->currIndex;
				rep->bestIndex     = rep->currIndex;
				rep->lastIndex     = rep->currIndex;
				rep->lastGoodIndex = rep->currIndex;
				//write to swap pool
				for (rep->ind = 0; rep->ind < swapLength; rep->ind++) {
					if (rep->swapEnergy[rep->ind] == 9999.)
						rep->swapInd = rep->ind;
					if (calculateRMSD(rep->swapChains[rep->ind], chain) < rmsdCutoff) {
						rep->inCache = 1;
						//ADCP_LOG( "rep->inCache");
						if (g_sim.currTargetEnergy < rep->swapEnergy[rep->ind]) {
							//ADCP_LOG( "rep->inCache %d \n",rep->ind);
							g_sim.targetBest = g_sim.currTargetEnergy;
							ADCP_LOG( "swap between best curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->ind], g_sim.targetBest);
							copybetween(rep->swapChains[rep->ind], chain);
							rep->swapEnergy[rep->ind] = g_sim.currTargetEnergy;
							//sprintf(rep->swapname, "swap%d.pdb", rep->ind);
							//swapFile = fopen(rep->swapname, "w+");
							//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
						}
						break;
					}
				}
				if (rep->inCache != 1) {
					if (rep->swapEnergy[rep->swapInd] != 9999.) {
						rep->swapInd	 = adcp_rand(chain) % swapLength;
						rep->swapInd2 = adcp_rand(chain) % swapLength;
						rep->swapInd	 = rep->swapEnergy[rep->swapInd] > rep->swapEnergy[rep->swapInd2] ? rep->swapInd : rep->swapInd2;
					}

					//sprintf(rep->swapname, "swap%d.pdb", rep->swapInd);
					//swapFile = fopen(rep->swapname, "w+");
					//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
					//fclose(rep->swapname);
					//copybetween(chain, rep->swapChains[rep->swapInd]);
					if (rep->swapEnergy[rep->swapInd] < 0) {
						ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
						ADCP_PROBE(rep->swapChains[rep->swapInd], biasmap, sim_params->tmask, sim_params, 0x11, NULL);
					}

					ADCP_LOG( "swap in best curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
					copybetween(rep->swapChains[rep->swapInd], rep->swapChains[swapLength]);
					rep->swapEnergy[rep->swapInd] = rep->swapEnergy[swapLength];
					//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
					//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
					//copybetween(rep->swapChains[rep->swapInd2], rep->swapChains[swapLength]);
					//rep->swapEnergy[rep->swapInd2] = rep->swapEnergy[swapLength];
				}
				g_sim.targetBest = g_sim.currTargetEnergy;
				//write out best solutions to output pdb
				if (g_sim.currTargetEnergy < 0) {
					ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
					ADCP_PROBE(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
				}

				//write to last element of swap pool;
				copybetween(rep->swapChains[swapLength], chain);
				rep->swapEnergy[swapLength] = g_sim.currTargetEnergy;
				//sprintf(rep->swapname, "swap%d.pdb", swapLength);
				//swapFile = fopen(rep->swapname, "w+");
				//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
				//fclose(rep->swapname);
			} else if ((rep->currIndex - rep->bestIndex) > noImprovStopSteps) {
				ADCP_LOG( "No improvement after %d runs last best %d, stops here.\n", i, rep->bestIndex);
				rep->stopSignal = 1;
				break;
			} else if ((rep->currIndex - rep->resetIndex) > noImprovHeatSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps && sim_params->protein_model.external_k[0] == rep->external_k) {
				sim_params->protein_model.external_k[0] = rep->external_k * heatFactor;
				ADCP_LOG( "No improvement after %d, Heat up system\n", noImprovHeatSteps);
				rep->swapInd = adcp_rand(chain) % (swapLength + 1);
				{
					int cand = rep->swapInd;
					int swapTries = 1000;
					while (swapTries-- > 0) {
						if (rep->swapEnergy[cand] <= g_sim.targetBest + goodEnergyDiff)
							break;
						cand = adcp_rand(chain) % (swapLength + 1);
					}
					rep->swapInd = cand;
				}
				//ADCP_LOG( "swap in best %d \n", rep->swapInd);
				//rep->swapInd = swapLength;

				copybetween(chain, rep->swapChains[rep->swapInd]);

				if (swapTransMutate == 1 && adcp_rand(chain) % 10000 > swapBadProb) {
					ADCP_LOG( "heat and transmutate curr %g best %g curriter %d \n", g_sim.currTargetEnergy, g_sim.targetBest, i);
					transmutate(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					rep->mutateIndex = rep->currIndex;
				} else if (adcp_rand(chain) % 100 < 0 && g_sim.targetBest < 0 && swapFlipChain) {
					ADCP_LOG( "before flip %g \n", extenergy(chain));
					rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					ADCP_LOG( "after flip %g \n", extenergy(chain));
					rep->mutateIndex = rep->currIndex;
				}
				rep->lastGoodIndex = rep->currIndex;
				rep->resetIndex    = rep->currIndex;
				rep->lastIndex     = rep->currIndex;
				ADCP_LOG( "swap out no improv curr %g swap %g best %g \n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
			}
			// good energy found
			else if (g_sim.currTargetEnergy - g_sim.targetBest <= goodEnergyDiff) {
				// check RMSD with the swapping pool
				for (rep->ind = 0; rep->ind < swapLength; rep->ind++) {
					if (rep->swapEnergy[rep->ind] == 9999.)
						rep->swapInd = rep->ind;
					// it is within the clusters
					if (calculateRMSD(rep->swapChains[rep->ind], chain) < rmsdCutoff) {
						rep->inCache = 1;
						// update the energy and swap in if curr has better energy
						if (g_sim.currTargetEnergy < rep->swapEnergy[rep->ind]) {
							copybetween(rep->swapChains[rep->ind], chain);
							ADCP_LOG( "swap between good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->ind], g_sim.targetBest);
							rep->swapEnergy[rep->ind] = g_sim.currTargetEnergy;
							//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
							//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
							//sprintf(rep->swapname, "swap%d.pdb", rep->ind);
							//swapFile = fopen(rep->swapname, "w+");
							//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
							rep->lastGoodIndex = rep->currIndex;
						}
						break;
					}
				}
				// it is a new cluster, swap in
				if (rep->inCache != 1) {
					if (rep->swapEnergy[rep->swapInd] != 9999.) {
						rep->swapInd	 = adcp_rand(chain) % swapLength;
						rep->swapInd2 = adcp_rand(chain) % swapLength;
						rep->swapInd	 = rep->swapEnergy[rep->swapInd] > rep->swapEnergy[rep->swapInd2] ? rep->swapInd : rep->swapInd2;
					}
					if (rep->swapEnergy[rep->swapInd] > g_sim.currTargetEnergy) {
						//copybetween(chain, rep->swapChains[rep->swapInd]);
						ADCP_LOG( "swap in good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
						//sprintf(rep->swapname, "swap%d.pdb", rep->swapInd);
						//swapFile = fopen(rep->swapname, "w+");
						//pdbprint(chain->aa, chain->NAA, &(sim_params->protein_model), swapFile, &g_sim.currTargetEnergy);
						//fclose(rep->swapname);
						if (rep->swapEnergy[rep->swapInd] < 0) {
							ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
							ADCP_PROBE(rep->swapChains[rep->swapInd], biasmap, sim_params->tmask, sim_params, 0x11, NULL);
						}
						copybetween(rep->swapChains[rep->swapInd], chain);
						rep->swapEnergy[rep->swapInd] = g_sim.currTargetEnergy;
						//ADCP_LOGF(sim_params, "-+- TEST BLOCK %5d -+-\n", i);
						//tests(chain, biasmap, sim_params->tmask, sim_params, 0x11, NULL);
						rep->lastGoodIndex = rep->currIndex;
					}
				}

				if (rep->currIndex - rep->lastGoodIndex > swapGoodSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps && adcp_rand(chain) % 10000 < swapGoodProb) {
					if (swapAneal || rep->external_k == sim_params->protein_model.external_k[0]) {
						rep->swapInd = adcp_rand(chain) % (swapLength + 1);
						{
							int cand = rep->swapInd;
							int swapTries = 1000;
							while (swapTries-- > 0) {
								if (rep->swapEnergy[cand] <= g_sim.currTargetEnergy)
									break;
								cand = adcp_rand(chain) % (swapLength + 1);
							}
							rep->swapInd = cand;
						}
						//rep->swapInd = swapLength;
						ADCP_LOG( "swap out good curr %g swap %g best %g\n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest);
						copybetween(chain, rep->swapChains[rep->swapInd]);
						if (adcp_rand(chain) % 100 < 10 && g_sim.targetBest < 0 && swapFlipChain) {
							ADCP_LOG( "before flip %g \n", extenergy(chain));
							rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
							transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
							ADCP_LOG( "after flip %g \n", extenergy(chain));
							rep->mutateIndex = rep->currIndex;
						}
						rep->lastGoodIndex = rep->currIndex;
						//sim_params->protein_model.external_k[0] = rep->external_k;
					}
				}
				rep->lastIndex = rep->currIndex;
			} else if (rep->currIndex - rep->lastIndex > swapBadSteps && rep->currIndex - rep->mutateIndex > swapMutateSteps) {
				if (adcp_rand(chain) % 10000 < swapBadProb) {
					if (swapAneal || rep->external_k == sim_params->protein_model.external_k[0]) {
						//energy_matrix_print(chain, biasmap, &(sim_params->protein_model));
						rep->swapInd = adcp_rand(chain) % (swapLength + 1);
						{
							int cand = rep->swapInd;
							int swapTries = 1000;
							while (swapTries-- > 0) {
								if (rep->swapEnergy[cand] - g_sim.targetBest <= goodEnergyDiff)
									break;
								cand = adcp_rand(chain) % (swapLength + 1);
							}
							rep->swapInd = cand;
						}
						//rep->swapInd = swapLength;
						ADCP_LOG( "swap out bad curr %g swap %g best %g curriter %d \n", g_sim.currTargetEnergy, rep->swapEnergy[rep->swapInd], g_sim.targetBest, i);
						copybetween(chain, rep->swapChains[rep->swapInd]);
						if (adcp_rand(chain) % 100 < 0 && g_sim.targetBest < 0 && swapFlipChain) {
							ADCP_LOG( "before flip %g \n", extenergy(chain));
							rotate_cyclic(chain, chaint, biasmap, 0, 0, &temp, sim_params);
							transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
							ADCP_LOG( "after flip %g \n", extenergy(chain));
							rep->mutateIndex = rep->currIndex;
						}

						rep->lastIndex = rep->currIndex;
						//sim_params->protein_model.external_k[0] = rep->external_k;
					}
				} else if (swapTransMutate == 1) {
					//energy_matrix_print(chain, biasmap, &(sim_params->protein_model));
					rep->swapInd = adcp_rand(chain) % (swapLength + 1);
					{
						int cand = rep->swapInd;
						int swapTries = 1000;
						while (swapTries-- > 0) {
							if (rep->swapEnergy[cand] <= g_sim.currTargetEnergy)
								break;
							cand = adcp_rand(chain) % (swapLength + 1);
						}
						rep->swapInd = cand;
					}
					//rep->swapInd = swapLength;
					ADCP_LOG( "transmutate bad curr %g best %g curriter %d \n", g_sim.currTargetEnergy, g_sim.targetBest, i);
					copybetween(chain, rep->swapChains[rep->swapInd]);
					transmutate(chain, chaint, biasmap, 0, 0, &temp, sim_params);
					transopt(chain, chaint, biasmap, 0, 0, &temp, sim_params, 1);
					//flipChain(chain, chaint, biasmap, 0, 0, &temp, sim_params);

					rep->lastIndex   = rep->currIndex;
					rep->mutateIndex = rep->currIndex;
				}
			}
		}
}

