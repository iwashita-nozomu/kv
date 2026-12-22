// Compare device results for the same elementary functions at each precision.
#include <cuda_runtime.h>
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
#include <iostream>
#include <new>
#include <stdexcept>

using kv::dd;
using kv::interval;

#include "transcendental.hpp"

template <class T> __global__ void evaluate_all(T* out) {
	const int i = threadIdx.x;
	const int op = blockIdx.x;
	out[op * blockDim.x + i] = evaluate(op, T(argument(op, i)));
}

void verify(int op, int i, dd point, interval<dd> wide, interval<double> normal, interval<float> single);

void check(cudaError_t status) {
	if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

constexpr int count = 18 * 64;
template <class T> T* compute() {
	T* data;
	check(cudaMallocManaged(&data, count * sizeof(T)));
	for (int i = 0; i < count; ++i) new (data + i) T;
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
	for (int i = 0; i < count; ++i)
		verify(i / 64, i % 64, p[i], w[i], n[i], s[i]);
	check(cudaFree(p));
	check(cudaFree(w));
	check(cudaFree(n));
	check(cudaFree(s));
	std::cout << "CUDA transcendental checks passed\n";
}
