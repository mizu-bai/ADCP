#ifndef ADCP_ACPP_RNG_HPP
#define ADCP_ACPP_RNG_HPP

/* M3 device RNG: Philox-4x32-10 counter-based generator plus a move-tape
 * replay adapter.
 *
 * AcPhiloxRng is the standard Philox-4x32-10 (Random123) with a two-word key
 * (seed, replica_id) and a 64-bit counter in ctr[0..1].  Every replica draws
 * from a deterministic, uncorrelated stream on CPU/NV/AMD: the arithmetic is
 * pure 32-bit integer multiply-high/low, so it is bit-identical across
 * AdaptiveCpp backends (omp.accelerated and generic SSCP).
 *
 * AcMoveTapeRng replays the exact rand() draw stream recorded by m3_ref.c
 * (and, optionally, a recorded double stream for rand16()/uniform draws), so
 * M3 parity tests execute the same random draws as CPU metropolis.c /
 * peptide.c / energy_device.h.  The moves in scope consume only rand(); the
 * double tape is carried for completeness and stays empty in the M3 dump.
 *
 * Self-contained SYCL 2020 / C++17 header: no engine includes, no pointers
 * inside state structs, no vendor ifdefs.
 */

#include <cstdint>

namespace adcp_acpp {

/* glibc RAND_MAX, the modulus ADCP's host rand() stream uses. */
constexpr double kAcRandMax = 2147483647.0;
constexpr double kAcDiscrete = 2.0 / 2147483647.0;

struct AcPhiloxRng {
	uint32_t key[2]; /* seed, replica_id */
	uint32_t ctr[4]; /* ctr[0..1]: 64-bit counter; ctr[2..3]: stream salt (0) */
	uint32_t out[4];
	int idx; /* next output word; 4 means the block is exhausted */

	inline AcPhiloxRng(uint32_t seed, uint32_t replica_id, uint64_t counter = 0)
		: idx(4)
	{
		key[0] = seed;
		key[1] = replica_id;
		ctr[0] = static_cast<uint32_t>(counter);
		ctr[1] = static_cast<uint32_t>(counter >> 32);
		ctr[2] = 0;
		ctr[3] = 0;
		out[0] = out[1] = out[2] = out[3] = 0;
	}

	static inline uint32_t mulhilo32(uint32_t a, uint32_t b, uint32_t *hi)
	{
		const uint64_t p = static_cast<uint64_t>(a) * static_cast<uint64_t>(b);
		*hi = static_cast<uint32_t>(p >> 32);
		return static_cast<uint32_t>(p);
	}

	/* One Philox-4x32 round: two 32-bit multiply-high/low pairs, then the
	   S-box-free bijection with the round key. */
	static inline void round(uint32_t *c, const uint32_t *k)
	{
		uint32_t hi0, hi1;
		const uint32_t lo0 = mulhilo32(0xD2511F53u, c[0], &hi0);
		const uint32_t lo1 = mulhilo32(0xCD9E8D57u, c[2], &hi1);
		c[0] = hi1 ^ c[1] ^ k[0];
		c[1] = lo1;
		c[2] = hi0 ^ c[3] ^ k[1];
		c[3] = lo0;
	}

	inline void bump()
	{
		if (++ctr[0] == 0) {
			++ctr[1];
		}
	}

	/* One Philox-4x32-10 block for an explicit (key, 64-bit counter) with the
	   stream salt words fixed to zero.  Shared by generate() and the M4 parallel
	   tape fill so both emit bit-identical words on every backend. */
	static inline void philox4x32_block(uint32_t k0, uint32_t k1, uint64_t ctr,
	                                    uint32_t out[4])
	{
		uint32_t c[4] = {static_cast<uint32_t>(ctr),
		                 static_cast<uint32_t>(ctr >> 32), 0u, 0u};
		uint32_t k[2] = {k0, k1};
		for (int i = 0; i < 10; ++i) {
			round(c, k);
			k[0] += 0x9E3779B9u;
			k[1] += 0xBB67AE85u;
		}
		out[0] = c[0];
		out[1] = c[1];
		out[2] = c[2];
		out[3] = c[3];
	}

	inline void generate()
	{
		const uint64_t counter = (static_cast<uint64_t>(ctr[1]) << 32) | ctr[0];
		philox4x32_block(key[0], key[1], counter, out);
		idx = 0;
		bump();
	}

	inline uint32_t next_u32()
	{
		if (idx == 4) {
			generate();
		}
		return out[idx++];
	}

	/* In [0, 2147483647], matching glibc RAND_MAX. */
	inline int32_t next_rand31()
	{
		return static_cast<int32_t>(next_u32() & 0x7FFFFFFFu);
	}

	/* In [0.0, 1.0): top 24 bits, so 0 is reachable and 1 is not. */
	inline double next_uniform()
	{
		return static_cast<double>(next_u32() >> 8) * (1.0 / 16777216.0);
	}

	inline float next_uniform_f32()
	{
		return static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
	}

	/* In [-1.0, 1.0), the same shape as ADCP's (2.0/RAND_MAX)*rand() - 1.0
	   uniform draws (randvector, crankshaft alpha, transmove movement). */
	inline double next_pm1()
	{
		return kAcDiscrete * static_cast<double>(next_rand31()) - 1.0;
	}
};

/* Replay adapter over the recorded reference streams.  next_int() returns the
 * next recorded rand() value verbatim; the derived helpers apply the exact
 * host arithmetic (division by RAND_MAX, the 2/RAND_MAX spread) so a move
 * replaying the tape reproduces the CPU proposal bit for bit. */
struct AcMoveTapeRng {
	const int32_t *draws; /* recorded rand() stream */
	int cursor;
	int n; /* tape capacity, for the used-count assertion */
	const double *draws_f64; /* recorded rand16()/uniform double stream (may be null) */
	int cursor_f64;

	inline int next_int() { return draws[cursor++]; }

	/* rand()/RAND_MAX in [0, 1]. */
	inline double next_unit()
	{
		return static_cast<double>(next_int()) / kAcRandMax;
	}

	/* (2.0/RAND_MAX)*rand() - 1.0 in [-1, 1). */
	inline double next_pm1() { return kAcDiscrete * static_cast<double>(next_int()) - 1.0; }

	/* Recorded double draw (rand16-derived or vec3 uniform); empty in M3. */
	inline double next_f64() { return draws_f64 ? draws_f64[cursor_f64++] : 0.0; }

	inline int used() const { return cursor; }
};

} // namespace adcp_acpp

#endif /* ADCP_ACPP_RNG_HPP */