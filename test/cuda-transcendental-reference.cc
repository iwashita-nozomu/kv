// Boost runs on the CPU and never participates in the device computation.
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <iostream>
#include <stdexcept>

using kv::dd;
using kv::interval;
using namespace boost::multiprecision;
using Real = number<cpp_bin_float<256, digit_base_2>>;

static Real value(dd x) { return Real(x.a1) + x.a2; }

#include "transcendental.hpp"

static Real slope(int op, const Real& x) {
	switch (op) {
	case 0: case 1: return exp(x);
	case 2: return 1/x;
	case 3: return 1/(1+x);
	case 4: return cos(x);
	case 5: return -sin(x);
	case 6: return 1 + pow(tan(x), 2);
	case 7: return 1/sqrt(1-x*x);
	case 8: return -1/sqrt(1-x*x);
	case 9: return 1/(1+x*x);
	case 10: return -2/(4+x*x);
	case 11: return cosh(x);
	case 12: return sinh(x);
	case 13: return 1 - pow(tanh(x), 2);
	case 14: return 1/sqrt(1+x*x);
	case 15: return 1/sqrt(x*x-1);
	case 16: return 1/(1-x*x);
	default: return 1.5*sqrt(x);
	}
}

void verify(bool derivative, int op, int i, dd point, interval<dd> wide, interval<double> normal, interval<float> single) {
	const Real x = argument(op, i);
	const Real ref = derivative ? slope(op, x) : evaluate(op, x);
	const Real scale = 1 + abs(ref);
	auto check = [&](const char* type, Real lo, Real hi, double tolerance) {
		if (!(lo <= ref && ref <= hi && hi - lo <= tolerance * scale)) {
			std::cerr << type << " op=" << op << " x=" << x << " errors " << lo-ref << ", " << hi-ref << "\n";
			throw std::runtime_error("inaccurate interval");
		}
	};
	if (!(abs(value(point) - ref) <= 0x1p-99 * scale)) {
		std::cerr << "dd op=" << op << " x=" << x << " error " << value(point)-ref << "\n";
		throw std::runtime_error("inaccurate dd");
	}
	check("dd", value(wide.lower()), value(wide.upper()), 0x1p-94);
	check("double", normal.lower(), normal.upper(), 0x1p-44);
	check("float", single.lower(), single.upper(), 0x1p-15);
}
