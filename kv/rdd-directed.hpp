/*
 * Copyright (c) 2013-2026 Masahide Kashiwagi (kashi@waseda.jp)
 */
#ifndef KV_RDD_DIRECTED_HPP
#define KV_RDD_DIRECTED_HPP

#if defined(__CUDACC__) || defined(__CUDA__)
#define KV_RDD_HD __host__ __device__
#else
#define KV_RDD_HD
#endif

namespace kv {
namespace detail {

// R supplies individually rounded double operations and product residuals.
// Negating both the result and one operand reverses the rounding direction.
template <class R> struct directed_dd : R {
private:
	// Exact cancellation in the final nearest-rounded sum yields positive zero.
	KV_RDD_HD static dd opposite(const dd& x) {
		return dd(0. - x.a1, 0. - x.a2);
	}

	KV_RDD_HD static dd overflow_up(double hi) {
		return hi < 0. ? -(std::numeric_limits<dd>::max)() : dd(hi);
	}

	KV_RDD_HD static dd normalize_up(double hi, double lo) {
		double sum, error;
		dd::twosum(hi, lo, sum, error);
		if (std::isinf(sum)) return overflow_up(sum);
		return dd(sum, error);
	}

public:
	KV_RDD_HD static dd add_up(const dd& x, const dd& y) {
		double hi, lo;
		dd::twosum(x.a1, y.a1, hi, lo);
		if (std::isinf(hi)) {
			if (std::isinf(x.a1) || std::isinf(y.a1)) return dd(hi);
			return overflow_up(hi);
		}
		return normalize_up(hi, R::add_up(lo, R::add_up(x.a2, y.a2)));
	}

	KV_RDD_HD static dd add_down(const dd& x, const dd& y) { return opposite(add_up(-x, -y)); }
	KV_RDD_HD static dd sub_up(const dd& x, const dd& y) { return add_up(x, -y); }
	KV_RDD_HD static dd sub_down(const dd& x, const dd& y) { return opposite(add_up(-x, y)); }

	KV_RDD_HD static dd mul_up(const dd& x, const dd& y) {
		if (std::isinf(x.a1) || std::isinf(y.a1)) return dd(x.a1 * y.a1);
		double hi, lo;
		R::twoproduct_up(x.a1, y.a1, hi, lo);
		if (std::isinf(hi)) return overflow_up(hi);
		double cross = R::add_up(R::mul_up(x.a1, y.a2), R::mul_up(x.a2, y.a1));
		return normalize_up(hi, R::add_up(lo, R::add_up(cross, R::mul_up(x.a2, y.a2))));
	}

	KV_RDD_HD static dd mul_down(const dd& x, const dd& y) { return opposite(mul_up(-x, y)); }

	KV_RDD_HD static dd div_up(const dd& x, const dd& y) {
		if (std::isinf(x.a1) || std::isinf(y.a1)) return dd(x.a1 / y.a1);
		// Positive denominator lets us round the entire residual upwards.
		const dd a = y.a1 < 0. ? -x : x;
		const dd b = y.a1 < 0. ? -y : y;
		const double q = a.a1 / b.a1;
		if (std::isinf(q)) return overflow_up(q);
		double hi, lo;
		R::twoproduct_up(-q, b.a1, hi, lo);
		const double scale = std::isinf(hi) ? 0.5 : 1.;
		if (scale != 1.) R::twoproduct_up(-q, b.a1 * scale, hi, lo);
		double residual = R::add_up(hi, a.a1 * scale);
		residual = R::add_up(residual, R::mul_up(-q, b.a2 * scale));
		residual = R::add_up(R::add_up(residual, a.a2 * scale), lo);
		double divisor = residual > 0. ? R::add_down(b.a1 * scale, b.a2 * scale)
		                              : R::add_up(b.a1 * scale, b.a2 * scale);
		return normalize_up(q, R::div_up(residual, divisor));
	}

	KV_RDD_HD static dd div_down(const dd& x, const dd& y) { return opposite(div_up(-x, y)); }

private:
	template <bool Up> KV_RDD_HD static dd root(const dd& x) {
		if (x == 0. || std::isinf(x.a1)) return dd(x.a1);
		const double q = std::sqrt(x.a1);
#if DD_NEW_SQRT == 1
		// sqrt(x) - q = (x - q*q) / (sqrt(x) + q).
		double hi, lo, residual, denominator;
		if (Up) {
			R::twoproduct_up(-q, q, hi, lo);
			residual = R::add_up(R::add_up(R::add_up(hi, x.a1), x.a2), lo);
		} else {
			R::twoproduct_down(-q, q, hi, lo);
			residual = R::add_down(R::add_down(R::add_down(hi, x.a1), x.a2), lo);
		}
		if ((residual > 0.) == Up) {
			denominator = R::add_down(R::sqrt_down(R::add_down(x.a1, x.a2)), q);
		} else {
			// Scale before adding a positive low word at the top of the range.
			double upper = x.a1 == (std::numeric_limits<double>::max)()
				? 2 * R::sqrt_up(R::add_up(x.a1 * 0.25, R::mul_up(x.a2, 0.25)))
				: R::sqrt_up(R::add_up(x.a1, x.a2));
			denominator = R::add_up(upper, q);
		}
		const double correction = Up ? R::div_up(residual, denominator)
		                             : R::div_down(residual, denominator);
		dd::twosum(q, correction, hi, lo);
		return dd(hi, lo);
#else
		const dd r = (dd(q) + x / dd(q)) * 0.5;
		const dd other = Up ? div_up(x, r) : div_down(x, r);
		return (r > other) == Up ? r : other;
#endif
	}

public:
	KV_RDD_HD static dd sqrt_up(const dd& x) { return root<true>(x); }
	KV_RDD_HD static dd sqrt_down(const dd& x) { return root<false>(x); }
	KV_RDD_HD static void begin() {}
	KV_RDD_HD static void end() {}
};
} // namespace detail
} // namespace kv

#undef KV_RDD_HD
#endif
