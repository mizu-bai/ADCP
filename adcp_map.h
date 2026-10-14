/* The storage type of the grid maps, shared by every translation unit that
   names it (the loader, the interpolation, and the SYCL upload path).
   docs/fp-decisions.md section 7 is the reasoning; -DADCP_F32_MAPS selects it. */
#ifndef ADCP_MAP_H
#define ADCP_MAP_H

#if defined(ADCP_F32_GE) && !defined(ADCP_F32_MAPS)
#define ADCP_F32_MAPS 1	/* level 1b contains level 1a */
#endif

#ifdef ADCP_F32_MAPS
typedef float adcp_map_t;
#else
typedef double adcp_map_t;
#endif

/* Level 1b: the interpolation's *arithmetic* in float as well, not just the
   storage.  The weights and the three eight-corner sums become adcp_ge_t, so
   the conversions happen once per coordinate and once per charge instead of
   once per map read -- which is what made level 1a cost 4% on a CPU.  The
   bounds, the clash, the per-residue and total accumulators and every decision
   stay double. */
#ifdef ADCP_F32_GE
typedef float adcp_ge_t;
#else
typedef double adcp_ge_t;
#endif

#endif
