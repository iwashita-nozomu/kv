// Check both halves of double-double results and enclosure against 256-bit arithmetic.
#include <cuda_runtime.h>
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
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

int main() {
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
