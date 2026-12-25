// Check both halves of double-double results and enclosure against 256-bit arithmetic.
#include <cuda_runtime.h>
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
#include <kv/differential.hpp>
#include <iostream>
#include <new>
#include <stdexcept>

using kv::dd;
using I = kv::interval<dd>;

struct Sample {
	dd x, y;
	dd values[5];
	I bounds[6];
};

__global__ void evaluate(Sample* samples) {
	auto& s = samples[blockIdx.x * blockDim.x + threadIdx.x];
	const dd x = s.x, y = s.y;
	const I a(x), b(y);
	s.values[0] = x + y;
	s.values[1] = x - y;
	s.values[2] = x * y;
	s.values[3] = x / y;
	s.values[4] = sqrt(abs(x));
	s.bounds[0] = a + b;
	s.bounds[1] = a - b;
	s.bounds[2] = a * b;
	s.bounds[3] = a / b;
	s.bounds[4] = sqrt(I(abs(x)));
	s.bounds[5] = I(-abs(x), abs(x)) * b;
}

void verify(int i, dd a, dd b, const dd* values, const I* bounds);

void check(cudaError_t status) {
	if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Differentiate x³ along h, then vary both x and h by (s,k).
// The second action is 6*x*h*s + 3*x²*k; its x derivative is 6*h*s + 6*x*k.
template <class T> __device__ bool nested() {
	auto first = [](auto x, auto h) {
		return scalar_differential([](auto v) { return v*v*v; }, x, h);
	};
	auto next = [=](auto x, auto h, auto s, auto k) {
		return scalar_differential(first, x, h, s, k);
	};
	T x(2), h(3), s(-2), k(1);
	// The fixed direction h has no tangent; a variable h at zero still has one.
	const std::integral_constant<int, 0> zero{};
	auto fixed = [=](auto a, auto b, auto c) {
		return scalar_differential(first, a, b, c, zero);
	};
	return fixed(x, h, s) == T(-72) &&
		scalar_differential(fixed, x, h, s, k, zero, zero) == T(-36) &&
		next(x, T(0), s, k) == T(12) &&
		next(x, h, s, k) == T(-60) &&
		scalar_differential(next, x, h, s, k, T(1), T(0), T(0), T(0)) == T(-24);
}

__global__ void check_nested(bool* result) {
	*result = nested<dd>() && nested<I>();
}

int main() {
	bool* result;
	check(cudaMallocManaged(&result, sizeof(bool)));
	check_nested<<<1, 1>>>(result);
	check(cudaDeviceSynchronize());
	if (!*result) throw std::runtime_error("nested differential failed");
	check(cudaFree(result));

	constexpr int count = 1024;
	Sample* samples;
	check(cudaMallocManaged(&samples, count * sizeof(Sample)));
	for (int i = 0; i < count; ++i) {
		// Nonzero low words, both signs and cancellation below double precision.
		auto& s = *new (samples + i) Sample;
		s.x = dd((i & 1 ? -1. : 1.) * (1 + i / 1024.), (i % 17 - 8) * 0x1p-57);
		s.y = dd((i & 2 ? -1. : 1.) * (1 + (i * 37 % 1024) / 1024.), (i % 13 - 6) * 0x1p-56);
		s.x = ldexp(s.x, (i % 17 - 8) * 49);
		s.y = ldexp(s.y, (i % 13 - 6) * 60);
	}
	evaluate<<<count / 128, 128>>>(samples);
	check(cudaGetLastError());
	check(cudaDeviceSynchronize());
	for (int i = 0; i < count; ++i) {
		const auto& s = samples[i];
		verify(i, s.x, s.y, s.values, s.bounds);
	}
	check(cudaFree(samples));
	std::cout << "CUDA dd and interval<dd> checks passed\n";
}
