#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <cstdint>
int main() {
	sycl::queue q{sycl::gpu_selector_v};
	float res[6];
	{
		sycl::buffer<float, 1> b(res, sycl::range<1>(6));
		q.submit([&](sycl::handler &h) {
			auto acc = b.get_access<sycl::access::mode::write>();
			h.single_task([=]() {
				float a = 0.0f, b2 = 0.0f;
				acc[0] = a / b2;                      /* 0.0f/0.0f */
				float c = -1.0f;
				acc[1] = sycl::sqrt(c);               /* sqrt(-1) */
				float big = 3.4028234663852886e38f;
				acc[2] = big * big;                   /* overflow */
				int im = 2147483647;
				float f;
				__builtin_memcpy(&f, &im, sizeof f);
				acc[3] = f;                           /* INT_MAX reinterpreted */
				double d;
				unsigned long long ud = 0x7fffffffe0000000ULL;
				__builtin_memcpy(&d, &ud, sizeof d);
				acc[4] = (float)d;                    /* our poison double -> float */
				double dd;
				unsigned long long ud2 = 0x7fffffffe0000000ULL;
				__builtin_memcpy(&dd, &ud2, sizeof dd);
				acc[5] = (float)(double)dd;           /* same, explicit */
			});
		}).wait();
	}
	for (int i = 0; i < 6; i++) {
		unsigned int u;
		__builtin_memcpy(&u, &res[i], sizeof u);
		printf("case %d: %.17g  0x%08x\n", i, (double)res[i], u);
	}
	return 0;
}
