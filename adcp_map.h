/* The storage type of the grid maps, shared by every translation unit that
   names it (the loader, the interpolation, and the SYCL upload path).
   docs/fp-decisions.md section 7 is the reasoning; -DADCP_F32_MAPS selects it. */
#ifndef ADCP_MAP_H
#define ADCP_MAP_H

#ifdef ADCP_F32_MAPS
typedef float adcp_map_t;
#else
typedef double adcp_map_t;
#endif

#endif
