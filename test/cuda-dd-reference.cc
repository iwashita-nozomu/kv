// Keep the high precision CPU reference out of the CUDA compilation.
#include <kv/interval.hpp>
#include <kv/dd.hpp>
#include <kv/rdd.hpp>
#include <boost/multiprecision/cpp_bin_float.hpp>
#include <iostream>
#include <stdexcept>

using kv::dd;
using I = kv::interval<dd>;
using namespace boost::multiprecision;
using Real = number<cpp_bin_float<256, digit_base_2>>;

Real value(dd x) { return Real(x.a1) + x.a2; }

void verify(int i, dd a, dd b, const dd* values, const I* bounds) {
	const Real x = value(a), y = value(b);
	const Real expected[] = {x+y, x-y, x*y, x/y, sqrt(abs(x))};
	if (!(value(bounds[5].lower()) <= -abs(x*y) && value(bounds[5].upper()) >= abs(x*y)))
		throw std::runtime_error("incorrect mixed-sign interval product");
	for (int j = 0; j < 5; ++j) {
		const Real ref = expected[j], tolerance = abs(ref) * 0x1p-100;
		const Real lo = value(bounds[j].lower()), hi = value(bounds[j].upper());
		if (!(abs(value(values[j]) - ref) <= tolerance &&
		      lo <= ref && ref <= hi && hi - lo <= tolerance)) {
			std::cerr << "sample " << i << ", operation " << j << " failed\n";
			throw std::runtime_error("incorrect double-double arithmetic");
		}
	}
}
