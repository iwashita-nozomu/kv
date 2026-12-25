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
// Only a statically absent direction is zero. A runtime scalar with
// value zero can itself carry nonzero derivatives.
using zero = std::integral_constant<int, 0>;
template <class V, class D = V> struct dual;
template <class T> struct dense { using type = T; };
template <class T, class D> struct dense<dual<T, D>> {
	using type = dual<typename dense<T>::type>;
};
template <class T> using dense_t = typename dense<T>::type;

template <class V, class D>
KV_DIFF_HD auto pair(V value, D tangent) { return dual<V, D>(value, tangent); }

template <class L, class R> KV_DIFF_HD auto add(L a, R b) {
	if constexpr (std::is_same_v<L, zero>) return b;
	else if constexpr (std::is_same_v<R, zero>) return a;
	else return a + b;
}
template <class L, class R> KV_DIFF_HD auto subtract(L a, R b) {
	if constexpr (std::is_same_v<R, zero>) return a;
	else if constexpr (std::is_same_v<L, zero>) return -b;
	else return a - b;
}
template <class L, class R> KV_DIFF_HD auto multiply(L a, R b) {
	if constexpr (std::is_same_v<L, zero> || std::is_same_v<R, zero>) return zero{};
	else return a * b;
}
template <class L, class R> KV_DIFF_HD auto divide(L a, R b) {
	if constexpr (std::is_same_v<L, zero>) return zero{};
	else return a / b;
}

template <class T, class D> struct dual {
	T value;
	D tangent;

	KV_DIFF_HD dual() : value{}, tangent{} {}
	KV_DIFF_HD dual(const T& v, const D& d) : value(v), tangent(d) {}
	KV_DIFF_HD dual(const T& v) : value(v), tangent{} {}
	template <class C, std::enable_if_t<std::is_arithmetic_v<C>, int> = 0>
	KV_DIFF_HD dual(C c) : value(c), tangent{} {}

	template <class U, class E,
		std::enable_if_t<std::is_same_v<dual, dense_t<dual<U, E>>>, int> = 0>
	KV_DIFF_HD dual(const dual<U, E>& x) : value(x.value), tangent{} {
		if constexpr (!std::is_same_v<E, zero>) tangent = x.tangent;
	}

	friend KV_DIFF_HD auto operator-(dual x) {
		return pair(-x.value, subtract(zero{}, x.tangent));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto operator+(dual x, dual<U, E> y) {
		return pair(x.value + y.value, add(x.tangent, y.tangent));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto operator-(dual x, dual<U, E> y) {
		return pair(x.value - y.value, subtract(x.tangent, y.tangent));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto operator*(dual x, dual<U, E> y) {
		return pair(x.value * y.value,
			add(multiply(x.tangent, y.value), multiply(x.value, y.tangent)));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto operator/(dual x, dual<U, E> y) {
		auto q = x.value / y.value;
		return pair(q, divide(subtract(x.tangent, multiply(q, y.tangent)), y.value));
	}

	template <class C>
	using scalar = std::enable_if_t<std::is_arithmetic_v<C> || std::is_same_v<C, T>, int>;
	template <class C, scalar<C> = 0>
	friend KV_DIFF_HD auto operator+(dual x, C v) { return pair(x.value + v, x.tangent); }
	template <class C, scalar<C> = 0>
	friend KV_DIFF_HD auto operator-(dual x, C v) { return pair(x.value - v, x.tangent); }
	template <class C, scalar<C> = 0>
	friend KV_DIFF_HD auto operator*(dual x, C v) { return pair(x.value * v, multiply(x.tangent, v)); }
	template <class C, scalar<C> = 0>
	friend KV_DIFF_HD auto operator/(dual x, C v) { return pair(x.value / v, divide(x.tangent, v)); }
	friend KV_DIFF_HD auto exp(dual x) {
		auto y = exp(x.value);
		return pair(y, multiply(y, x.tangent));
	}
	friend KV_DIFF_HD auto expm1(dual x) {
		return pair(expm1(x.value), multiply(exp(x.value), x.tangent));
	}
	friend KV_DIFF_HD auto log(dual x) {
		return pair(log(x.value), divide(x.tangent, x.value));
	}
	friend KV_DIFF_HD auto log1p(dual x) {
		return pair(log1p(x.value), divide(x.tangent, 1. + x.value));
	}
	friend KV_DIFF_HD auto sqrt(dual x) {
		auto y = sqrt(x.value);
		return pair(y, divide(x.tangent, 2. * y));
	}
	friend KV_DIFF_HD auto sin(dual x) {
		return pair(sin(x.value), multiply(cos(x.value), x.tangent));
	}
	friend KV_DIFF_HD auto cos(dual x) {
		return pair(cos(x.value), multiply(-sin(x.value), x.tangent));
	}
	friend KV_DIFF_HD auto tan(dual x) {
		auto c = cos(x.value);
		return pair(tan(x.value), divide(x.tangent, c * c));
	}
	friend KV_DIFF_HD auto asin(dual x) {
		return pair(asin(x.value), divide(x.tangent, sqrt((1. - x.value) * (1. + x.value))));
	}
	friend KV_DIFF_HD auto acos(dual x) {
		return pair(acos(x.value), divide(subtract(zero{}, x.tangent),
			sqrt((1. - x.value) * (1. + x.value))));
	}
	friend KV_DIFF_HD auto atan(dual x) {
		return pair(atan(x.value), divide(x.tangent, 1. + pow(x.value, 2)));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto atan2(dual y, dual<U, E> x) {
		auto numerator = subtract(multiply(x.value, y.tangent), multiply(y.value, x.tangent));
		return pair(atan2(y.value, x.value), divide(numerator, pow(x.value, 2) + pow(y.value, 2)));
	}
	friend KV_DIFF_HD auto sinh(dual x) {
		return pair(sinh(x.value), multiply(cosh(x.value), x.tangent));
	}
	friend KV_DIFF_HD auto cosh(dual x) {
		return pair(cosh(x.value), multiply(sinh(x.value), x.tangent));
	}
	friend KV_DIFF_HD auto tanh(dual x) {
		auto c = cosh(x.value);
		return pair(tanh(x.value), divide(x.tangent, c * c));
	}
	friend KV_DIFF_HD auto asinh(dual x) {
		return pair(asinh(x.value), divide(x.tangent, sqrt(1. + pow(x.value, 2))));
	}
	friend KV_DIFF_HD auto acosh(dual x) {
		return pair(acosh(x.value), divide(x.tangent, sqrt((x.value - 1.) * (x.value + 1.))));
	}
	friend KV_DIFF_HD auto atanh(dual x) {
		return pair(atanh(x.value), divide(x.tangent, 1. - pow(x.value, 2)));
	}
	template <class C, std::enable_if_t<std::is_floating_point_v<C>, int> = 0>
	friend KV_DIFF_HD auto pow(dual x, C n) {
		return pow(x, dual(n));
	}
	friend KV_DIFF_HD dense_t<dual> pow(dual x, int n) {
		if (n == 0) return dense_t<dual>(1);
		return pair(pow(x.value, n), multiply(n * pow(x.value, n - 1), x.tangent));
	}
	template <class U, class E>
	friend KV_DIFF_HD auto pow(dual x, dual<U, E> y) {
		auto v = pow(x.value, y.value);
		auto d = add(multiply(y.tangent, log(x.value)), divide(multiply(y.value, x.tangent), x.value));
		return pair(v, multiply(v, d));
	}
};

template <class T> struct real_scalar : std::is_same<T, dd> {};
template <class T> struct real_scalar<interval<T>> : std::true_type {};
template <class T, class D> struct real_scalar<dual<T, D>> : real_scalar<T> {};

// A callable with an explicitly fixed result type can require a full
// tangent. Never squeeze a computed derivative into a structural zero.
template <class F, class... X>
KV_DIFF_HD auto apply_direction(const F& f, const X&... x)
	-> decltype(f(dense_t<X>(x)...).tangent) {
	if constexpr (std::is_invocable_v<const F&, X...>) {
		using R = std::invoke_result_t<const F&, X...>;
		if constexpr (std::is_same_v<R, dense_t<R>>)
			return f(x...).tangent;
	}
	return f(dense_t<X>(x)...).tangent;
}

// Select references without constructing a host tuple in a device call.
template <std::size_t I, class T, class... Rest>
KV_DIFF_HD const auto& argument(const T& first, const Rest&... rest) {
	if constexpr (I == 0) return first;
	else return argument<I - 1>(rest...);
}

template <class F, std::size_t... I, class... X>
KV_DIFF_HD auto differentiate(const F& f, std::index_sequence<I...>, const X&... x)
	-> decltype(apply_direction(f, pair(argument<I>(x...), argument<sizeof...(I) + I>(x...))...)) {
	return apply_direction(f, pair(argument<I>(x...), argument<sizeof...(I) + I>(x...))...);
}
} // namespace detail

template <class F, class T, class... Rest,
	std::enable_if_t<detail::real_scalar<T>::value && sizeof...(Rest) % 2 == 1 &&
		((std::is_same_v<detail::dense_t<T>, detail::dense_t<Rest>> ||
		  std::is_same_v<Rest, detail::zero>) && ...), int> = 0>
KV_DIFF_HD auto scalar_differential(const F& f, const T& first, const Rest&... rest)
	-> decltype(detail::differentiate(f, std::make_index_sequence<(1 + sizeof...(Rest)) / 2>{},
		first, rest...)) {
	return detail::differentiate(f, std::make_index_sequence<(1 + sizeof...(Rest)) / 2>{},
		first, rest...);
}
} // namespace kv

#undef KV_DIFF_HD
#endif
