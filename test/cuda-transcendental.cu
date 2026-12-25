// Compare device results for the same elementary functions at each precision.
#include <cuda_runtime.h>
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
#include <kv/differential.hpp>
#include <iostream>
#include <new>
#include <stdexcept>

using kv::dd;
using kv::interval;

#include "transcendental.hpp"

// Skip singular derivatives at asin/acos(-1), acosh(1) and the atan2 cut.
inline __host__ __device__ bool differentiable(int op, int i) {
	return !(i == 0 && (op == 7 || op == 8 || op == 15)) && !(op == 10 && i == 32);
}

struct Formula {
	int op;
	template <class T> __device__ T operator()(T x) const { return evaluate(op, x); }
};

template <class T> __global__ void evaluate_all(T* out) {
	const int i = threadIdx.x;
	const int op = blockIdx.x;
	const T x(argument(op, i));
	const int index = op * blockDim.x + i;
	out[index] = evaluate(op, x);
	if (differentiable(op, i))
		out[index + gridDim.x * blockDim.x] = kv::scalar_differential(Formula{op}, x, T(1));
}

void verify(bool derivative, int op, int i, dd point, interval<dd> wide, interval<double> normal, interval<float> single);

void check(cudaError_t status) {
	if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

constexpr int count = 18 * 64;
template <class T> T* compute() {
	T* data;
	check(cudaMallocManaged(&data, 2 * count * sizeof(T)));
	for (int i = 0; i < 2 * count; ++i) new (data + i) T;
	evaluate_all<<<18, 64>>>(data);
	check(cudaGetLastError());
	check(cudaDeviceSynchronize());
	return data;
}

int main() {
	auto p = compute<dd>();
	auto w = compute<interval<dd>>();
	auto n = compute<interval<double>>();
	auto s = compute<interval<float>>();
	for (int i = 0; i < count; ++i) {
		verify(false, i / 64, i % 64, p[i], w[i], n[i], s[i]);
		if (differentiable(i / 64, i % 64)) {
			int j = i + count;
			verify(true, i / 64, i % 64, p[j], w[j], n[j], s[j]);
		}
	}
	check(cudaFree(p));
	check(cudaFree(w));
	check(cudaFree(n));
	check(cudaFree(s));
	std::cout << "CUDA transcendental checks passed\n";
}
