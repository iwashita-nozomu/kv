/*
 * Copyright (c) 2013-2026 Masahide Kashiwagi (kashi@waseda.jp)
 */

#ifndef RDD_NOHWROUND_HPP
#define RDD_NOHWROUND_HPP

#include <kv/rdouble-nohwround.hpp>


#ifndef DD_NEW_SQRT
#define DD_NEW_SQRT 1
#endif

#include <kv/rdd-directed.hpp>

namespace kv {
namespace detail {

struct software_product : rop<double> {

	static void twoproduct_up(const double& a, const double& b, double& x, double& y) {
		static const double th = std::ldexp(1., 996);
		static const double c1 = std::ldexp(1., -28);
		static const double c2 = std::ldexp(1., 28);
		static const double th2 = std::ldexp(1., 1023);

		double na, nb, a1, a2, b1, b2;

		x = a * b;
		if (std::fabs(a) > th) {
			na = a * c1;
			nb = b * c2;
		} else if (std::fabs(b) > th) {
			na = a * c2;
			nb = b * c1;
		} else {
			na = a;
			nb = b;
		}
		dd::split(na, a1, a2);
		dd::split(nb, b1, b2);
		if (std::fabs(x) > th2) {
			// y = ((((a1 * 0.5) * b1 - (x * 0.5)) * 2. + a2 * b1) + a1 * b2) + a2 * b2;
			y = rop<double>::add_up(rop<double>::add_up(rop<double>::add_up(rop<double>::sub_up(rop<double>::mul_up(a1 * 0.5, b1), x * 0.5) * 2., rop<double>::mul_up(a2, b1)), rop<double>::mul_up(a1, b2)), rop<double>::mul_up(a2, b2));
		} else {
			// y = (((a1 * b1 - x) + a2 * b1) + a1 * b2) + a2 * b2;
			y = rop<double>::add_up(rop<double>::add_up(rop<double>::add_up(rop<double>::sub_up(rop<double>::mul_up(a1, b1), x), rop<double>::mul_up(a2, b1)), rop<double>::mul_up(a1, b2)), rop<double>::mul_up(a2, b2));
		}
	}

	static void twoproduct_down(const double& a, const double& b, double& x, double& y) {
		static const double th = std::ldexp(1., 996);
		static const double c1 = std::ldexp(1., -28);
		static const double c2 = std::ldexp(1., 28);
		static const double th2 = std::ldexp(1., 1023);

		double na, nb, a1, a2, b1, b2;

		x = a * b;
		if (std::fabs(a) > th) {
			na = a * c1;
			nb = b * c2;
		} else if (std::fabs(b) > th) {
			na = a * c2;
			nb = b * c1;
		} else {
			na = a;
			nb = b;
		}
		dd::split(na, a1, a2);
		dd::split(nb, b1, b2);
		if (std::fabs(x) > th2) {
			// y = ((((a1 * 0.5) * b1 - (x * 0.5)) * 2. + a2 * b1) + a1 * b2) + a2 * b2;
			y = rop<double>::add_down(rop<double>::add_down(rop<double>::add_down(rop<double>::sub_down(rop<double>::mul_down(a1 * 0.5, b1), x * 0.5) * 2., rop<double>::mul_down(a2, b1)), rop<double>::mul_down(a1, b2)), rop<double>::mul_down(a2, b2));
		} else {
			// y = (((a1 * b1 - x) + a2 * b1) + a1 * b2) + a2 * b2;
			y = rop<double>::add_down(rop<double>::add_down(rop<double>::add_down(rop<double>::sub_down(rop<double>::mul_down(a1, b1), x), rop<double>::mul_down(a2, b1)), rop<double>::mul_down(a1, b2)), rop<double>::mul_down(a2, b2));
		}
	}

};
} // namespace detail

template <> struct rop<dd> : detail::directed_dd<detail::software_product> {
	static void print_up(const dd& x, std::ostream& s) {
		char format;
		if (s.flags() & s.scientific) {
			if (s.flags() & s.fixed) {
				format = 'g';
			} else {
				format = 'e';
			}
		} else {
			if (s.flags() & s.fixed) {
				format = 'f';
			} else {
				format = 'g';
			}
		}
		s << conv_dd::ddtostring(x.a1, x.a2, s.precision(), format, 1);
	}

	static void print_down(const dd& x, std::ostream& s) {
		char format;
		if (s.flags() & s.scientific) {
			if (s.flags() & s.fixed) {
				format = 'g';
			} else {
				format = 'e';
			}
		} else {
			if (s.flags() & s.fixed) {
				format = 'f';
			} else {
				format = 'g';
			}
		}
		s << conv_dd::ddtostring(x.a1, x.a2, s.precision(), format, -1);
	}

	static dd fromstring_up(const std::string& s) {
		double x1, x2;
		conv_dd::stringtodd(s, x1, x2, 1);
		return dd(x1, x2);
	}

	static dd fromstring_down(const std::string& s) {
		double x1, x2;
		conv_dd::stringtodd(s, x1, x2, -1);
		return dd(x1, x2);
	}
};

} // namespace kv

#endif // RDD_NOHWROUND_HPP
