#pragma once

// Instantiate the same expression on the GPU and with Boost on the CPU.
#if defined(__CUDACC__) || defined(__CUDA__)
#define KV_TEST_TARGET __device__
#else
#define KV_TEST_TARGET
#endif

KV_TEST_TARGET inline double argument(int op, int i) {
	double x = (i - 32) / 32.;
	if (op == 2 || op == 15 || op == 17) x += 2.;
	else if (op == 3 || op == 16) x *= 0.9375;
	else if (op == 4 || op == 5) x *= 8.;
	return x;
}

template <class T> KV_TEST_TARGET T evaluate(int op, T x) {
	switch (op) {
	case 0: return exp(x);
	case 1: return expm1(x);
	case 2: return log(x);
	case 3: return log1p(x);
	case 4: return sin(x);
	case 5: return cos(x);
	case 6: return tan(x);
	case 7: return asin(x);
	case 8: return acos(x);
	case 9: return atan(x);
	case 10: return atan2(x, T(-2));
	case 11: return sinh(x);
	case 12: return cosh(x);
	case 13: return tanh(x);
	case 14: return asinh(x);
	case 15: return acosh(x);
	case 16: return atanh(x);
	default: return pow(x, T(1.5));
	}
}

#undef KV_TEST_TARGET
