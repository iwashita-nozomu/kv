#ifndef KV_DIFFERENTIAL_HPP
#define KV_DIFFERENTIAL_HPP

#include <cmath>
#include <type_traits>
#include <utility>

#if defined(__CUDACC__) || defined(__CUDA__)
#define KV_DIFF_HD __host__ __device__
#else
#define KV_DIFF_HD
#endif

namespace kv {
class dd;
template <class T> class interval;

namespace detail {
// One direction is sufficient for a real scalar function. Both components
// use the original arithmetic, including outward rounding for interval T.
template <class T> struct dual {
	T value, tangent;

	KV_DIFF_HD dual() : value{}, tangent{} {}
	KV_DIFF_HD dual(const T& v, const T& d) : value(v), tangent(d) {}
	KV_DIFF_HD dual(const T& v) : value(v), tangent{} {}
	template <class C, typename std::enable_if<std::is_arithmetic<C>::value, int>::type = 0>
	KV_DIFF_HD dual(C c) : value(c), tangent{} {}

	friend KV_DIFF_HD dual operator-(dual x) { return {-x.value, -x.tangent}; }
	friend KV_DIFF_HD dual operator+(dual x, dual y) {
		return {x.value + y.value, x.tangent + y.tangent};
	}
	friend KV_DIFF_HD dual operator-(dual x, dual y) {
		return {x.value - y.value, x.tangent - y.tangent};
	}
	friend KV_DIFF_HD dual operator*(dual x, dual y) {
		return {x.value * y.value, x.tangent * y.value + x.value * y.tangent};
	}
	friend KV_DIFF_HD dual operator/(dual x, dual y) {
		T q = x.value / y.value;
		return {q, (x.tangent - q * y.tangent) / y.value};
	}
	friend KV_DIFF_HD dual exp(dual x) {
		T y = exp(x.value);
		return {y, y * x.tangent};
	}
	friend KV_DIFF_HD dual expm1(dual x) {
		return {expm1(x.value), exp(x.value) * x.tangent};
	}
	friend KV_DIFF_HD dual log(dual x) {
		return {log(x.value), x.tangent / x.value};
	}
	friend KV_DIFF_HD dual log1p(dual x) {
		return {log1p(x.value), x.tangent / (1. + x.value)};
	}
	friend KV_DIFF_HD dual sqrt(dual x) {
		T y = sqrt(x.value);
		return {y, x.tangent / (2. * y)};
	}
	friend KV_DIFF_HD dual sin(dual x) {
		return {sin(x.value), cos(x.value) * x.tangent};
	}
	friend KV_DIFF_HD dual cos(dual x) {
		return {cos(x.value), -sin(x.value) * x.tangent};
	}
	friend KV_DIFF_HD dual tan(dual x) {
		T c = cos(x.value);
		return {tan(x.value), x.tangent / (c * c)};
	}
	friend KV_DIFF_HD dual asin(dual x) {
		return {asin(x.value), x.tangent / sqrt((1. - x.value) * (1. + x.value))};
	}
	friend KV_DIFF_HD dual acos(dual x) {
		return {acos(x.value), -x.tangent / sqrt((1. - x.value) * (1. + x.value))};
	}
	friend KV_DIFF_HD dual atan(dual x) {
		return {atan(x.value), x.tangent / (1. + pow(x.value, 2))};
	}
	friend KV_DIFF_HD dual atan2(dual y, dual x) {
		return {atan2(y.value, x.value), (x.value * y.tangent - y.value * x.tangent)
			/ (pow(x.value, 2) + pow(y.value, 2))};
	}
	friend KV_DIFF_HD dual sinh(dual x) {
		return {sinh(x.value), cosh(x.value) * x.tangent};
	}
	friend KV_DIFF_HD dual cosh(dual x) {
		return {cosh(x.value), sinh(x.value) * x.tangent};
	}
	friend KV_DIFF_HD dual tanh(dual x) {
		T c = cosh(x.value);
		return {tanh(x.value), x.tangent / (c * c)};
	}
	friend KV_DIFF_HD dual asinh(dual x) {
		return {asinh(x.value), x.tangent / sqrt(1. + pow(x.value, 2))};
	}
	friend KV_DIFF_HD dual acosh(dual x) {
		return {acosh(x.value), x.tangent / sqrt((x.value - 1.) * (x.value + 1.))};
	}
	friend KV_DIFF_HD dual atanh(dual x) {
		return {atanh(x.value), x.tangent / (1. - pow(x.value, 2))};
	}
	template <class C, typename std::enable_if<std::is_floating_point<C>::value, int>::type = 0>
	friend KV_DIFF_HD dual pow(dual x, C n) {
		return pow(x, dual(n));
	}
	friend KV_DIFF_HD dual pow(dual x, int n) {
		if (n == 0) return dual(1);
		return {pow(x.value, n), n * pow(x.value, n - 1) * x.tangent};
	}
	friend KV_DIFF_HD dual pow(dual x, dual y) {
		T v = pow(x.value, y.value);
		return {v, v * (y.tangent * log(x.value) + y.value * x.tangent / x.value)};
	}
};

template <class T> struct real_scalar : std::is_same<T, dd> {};
template <class T> struct real_scalar<interval<T>> : std::true_type {};
template <class T> struct real_scalar<dual<T>> : real_scalar<T> {};

// Each invocation adds one independent direction, including when T already
// carries a direction from an enclosing differentiation.
template <class F, class T, std::size_t... I>
KV_DIFF_HD auto differentiate(const F& f, const T* const* args, std::index_sequence<I...>)
	-> std::enable_if_t<std::is_same_v<dual<T>,
		decltype(f(dual<T>(*args[I], *args[sizeof...(I) + I])...))>, T> {
	return f(dual<T>(*args[I], *args[sizeof...(I) + I])...).tangent;
}
} // namespace detail

// All primal arguments precede their corresponding directions.
template <class F, class T, class... Rest,
	std::enable_if_t<detail::real_scalar<T>::value && sizeof...(Rest) % 2 == 1 &&
		(std::is_same_v<T, Rest> && ...), int> = 0>
KV_DIFF_HD auto scalar_differential(const F& f, const T& first, const Rest&... rest)
	-> decltype(detail::differentiate<F, T>(f, nullptr,
		std::make_index_sequence<(1 + sizeof...(Rest)) / 2>{})) {
	const T* args[] = {&first, &rest...};
	return detail::differentiate(f, args, std::make_index_sequence<(1 + sizeof...(Rest)) / 2>{});
}
} // namespace kv

#undef KV_DIFF_HD
#endif
