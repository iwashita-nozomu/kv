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

void verify(int op, int i, dd point, interval<dd> wide, interval<double> normal, interval<float> single) {
	const Real x = argument(op, i);
	const Real ref = evaluate(op, x);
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
