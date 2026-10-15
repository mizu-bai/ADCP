/* Do the device's transcendentals agree with the host's, bit for bit?
 *
 * A1 needs the device to reproduce the host's trajectory exactly.  The energy
 * path does (measured: totE/extE identical), and it uses only + - * / and sqrt.
 * The move path uses sin/cos/exp/atan2, which on the device are libdevice's
 * (__nv_*) and on the host glibc's -- and the two need not round alike.
 *
 * This prints, per function, how many of N inputs produce a different bit
 * pattern.  Build and run on the GPU node:
 *     scripts/sycl/test_math.sh
 */
#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <cmath>

int main()
{
	sycl::queue q{sycl::gpu_selector_v};
	const int N = 200000;
	double *in = sycl::malloc_shared<double>(N, q);
	unsigned long long *out = sycl::malloc_shared<unsigned long long>(4 * N, q);

	for (int i = 0; i < N; i++)
		in[i] = -50.0 + 100.0 * (double)i / (double)N;	/* -50 .. 50 */

	q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
		const int i = (int)id[0];
		const double x = in[i];
		double v[4];
		v[0] = sycl::sin(x);
		v[1] = sycl::cos(x);
		v[2] = sycl::exp(x);
		v[3] = sycl::atan2(x, 1.5);
		for (int k = 0; k < 4; k++) {
			uint64_t b;
			memcpy(&b, &v[k], sizeof(b));
			out[4 * i + k] = b;
		}
	}).wait();

	int diff[4] = {0, 0, 0, 0};
	int first[4] = {-1, -1, -1, -1};
	for (int i = 0; i < N; i++) {
		const double x = in[i];
		double v[4];
		v[0] = sin(x);
		v[1] = cos(x);
		v[2] = exp(x);
		v[3] = atan2(x, 1.5);
		for (int k = 0; k < 4; k++) {
			uint64_t b;
			memcpy(&b, &v[k], sizeof(b));
			if (b != out[4 * i + k]) {
				diff[k]++;
				if (first[k] < 0)
					first[k] = i;
			}
		}
	}
	const char *nm[4] = {"sin", "cos", "exp", "atan2"};
	for (int k = 0; k < 4; k++)
		printf("%-6s differs in %7d of %d inputs (%.3f%%), first at x = %.17g\n",
		       nm[k], diff[k], N, 100.0 * diff[k] / N,
		       first[k] < 0 ? 0.0 : in[first[k]]);
	sycl::free(in, q);
	sycl::free(out, q);
	return 0;
}
