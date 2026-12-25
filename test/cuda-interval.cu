// Check outward rounding and endpoint selection on the GPU.
#include <cuda_runtime.h>
#include <kv/interval.hpp>
#include <kv/rdouble.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

void check(cudaError_t status) {
	if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
__global__ void evaluate(T* bounds, T eps, T tiny, T three) {
	using I = kv::interval<T>;
	const int i = threadIdx.x;
	bounds += 18 * i;
	const I a(i % 5 - 3, i % 5 - 1);
	const I b(i / 5 - 3, i / 5 - 1);
	I x(1);
	x += eps / 4;
	const I results[] = {
		x, I(1) - I(eps / 4), I(1 + eps) * I(1 + eps),
		T(1) / I(three), sqrt(I(three - 1)), I(tiny) * T(0.5),
		a * b, a / b, sqrt(I(-three))
	};
	for (const auto& r : results) {
		bounds[0] = r.lower();
		bounds[1] = r.upper();
		bounds += 2;
	}
}

template <class T> void test() {
	const T eps = std::numeric_limits<T>::epsilon();
	const T tiny = std::numeric_limits<T>::denorm_min();
	T* data;
	check(cudaMallocManaged(&data, 25 * 18 * sizeof(T)));
	evaluate<<<1, 25>>>(data, eps, tiny, T(3));
	check(cudaGetLastError());
	check(cudaDeviceSynchronize());
	const T* p = data;
	auto expect = [&](T lo, T hi) {
		if (p[0] != lo || p[1] != hi) throw std::runtime_error("wrong interval bounds");
		p += 2;
	};
	auto invalid = [&] {
		if (!std::isnan(p[0]) || !std::isnan(p[1])) throw std::runtime_error("expected NaNs");
		p += 2;
	};
	auto down = [](long double x) { return T(x) > x ? std::nextafter(T(x), T(-INFINITY)) : T(x); };
	auto up = [](long double x) { return T(x) < x ? std::nextafter(T(x), T(INFINITY)) : T(x); };
	for (int i = 0; i < 25; ++i) {
		expect(1, 1 + eps);
		expect(1 - eps / 2, 1);
		expect(1 + 2 * eps, 1 + 3 * eps);
		expect(down(1.L / 3), up(1.L / 3));
		expect(down(std::sqrt(2.L)), up(std::sqrt(2.L)));
		expect(0, tiny);

		// Compare the sign-dependent formulas against all four corners.
		long double x = i % 5 - 3, y = i / 5 - 3;
		auto corners = [&](auto op) {
			auto v = {op(x,y), op(x+2,y), op(x,y+2), op(x+2,y+2)};
			expect(down(std::min(v)), up(std::max(v)));
		};
		corners([](auto a, auto b) { return a * b; });
		if (y <= 0 && y + 2 >= 0) invalid();
		else corners([](auto a, auto b) { return a / b; });
		invalid();
	}
	check(cudaFree(data));
}

int main() {
	test<float>();
	test<double>();
	std::cout << "CUDA interval checks passed (float, double)\n";
}
