kv - a C++ Library for Verified Numerical Computation
version 0.4.63

http://verifiedby.me/kv/

Masahide Kashiwagi  kashi@waseda.jp

This software is released under the MIT License, see LICENSE.txt.

CUDA interval arithmetic
------------------------
Include <kv/interval.hpp> in a CUDA translation unit. Device code can use
kv::interval<float> and kv::interval<double> with numeric constructors,
assignment, lower(), upper(), +, -, *, /, compound assignments and sqrt.
Use endpoints and scalar operands representable in the chosen type.
Conversion into that type does not itself perform outward rounding.

For finite ordered inputs the device operations round each bound outwards.
Keep subnormals enabled and avoid fast math. Division by an interval
containing zero and sqrt of an interval with a negative lower bound return
two NaNs on the device. Check these results before further arithmetic.
Host rounding is unchanged; include <kv/rdouble.hpp> for verified double
arithmetic on the host. Host domain errors still throw std::domain_error.

With Boost headers installed, run the GPU test on the local architecture:
    nvcc -std=c++17 -O2 -arch=native -I. test/cuda-interval.cu -o /tmp/kv-interval
    /tmp/kv-interval

For double-double arithmetic include <kv/dd.hpp>. For interval<dd> include
<kv/interval.hpp>, <kv/dd.hpp>, then <kv/rdd.hpp>. Device support covers
numeric construction, arithmetic (+, -, *, /), and sqrt. Supply normalized
dd operands. Keep fast math disabled. A negative square root returns NaN
on the device. String conversion remains a host operation.

The test compares both words and interval bounds against a 256-bit CPU
reference. Compile the reference separately to keep CPU intrinsics out of
the CUDA translation unit:
    c++ -std=c++17 -O2 -I. -c test/cuda-dd-reference.cc -o /tmp/kv-ref.o
    nvcc -std=c++17 -O2 -arch=native -I. test/cuda-dd.cu /tmp/kv-ref.o -o /tmp/kv-dd
    /tmp/kv-dd


CUDA elementary functions
-------------------------
For dd, interval<float>, interval<double> and interval<dd>, call exp, expm1,
log, log1p, pow, sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh,
asinh, acosh and atanh unqualified so argument-dependent lookup finds kv.
For example, use log1p(exp(x)). The host and device share the mathematical
implementation. The device uses binary constants and directed operations.
Use finite inputs in the function domain. The dd trigonometric reduction
uses an int period count and is intended for moderate arguments.

Run the comparison with 256-bit Boost.Multiprecision on the host:
    c++ -std=c++17 -O2 -I. -c test/cuda-transcendental-reference.cc -o /tmp/kv-trans-ref.o
    nvcc -std=c++17 --expt-relaxed-constexpr -O2 -arch=native -I. test/cuda-transcendental.cu /tmp/kv-trans-ref.o -o /tmp/kv-trans
    /tmp/kv-trans

Scalar differentials
--------------------
Include <kv/differential.hpp> alongside the scalar headers. Pass all scalar
arguments followed by their directions, in the same order and scalar type.
For example, scalar_differential(f, x, y, h, k) evaluates Df(x,y)[h,k].
The callable must preserve the scalar type when applied to value/direction
pairs. Nesting the same operation differentiates the resulting expression.

    auto square = [](auto x) -> decltype(x*x) { return x*x; };
    kv::dd x(3.), h(2.);
    auto first = [=](auto a, auto b) { return scalar_differential(square, a, b); };
    auto dy = first(x, h);  // 12
    auto d2 = scalar_differential(first, x, h, h, kv::dd(0));  // 8

For a fixed direction, use std::integral_constant<int, 0> in its tangent
slot. For example, scalar_differential(first, x, h, h, std::integral_constant<int, 0>{})
holds h fixed. A numerical zero remains a differentiable input. Deducing the
return type allows the arithmetic to drop terms with structurally zero
tangents. Callables requiring a uniform pair type can use dense pairs.

The callable must be device-callable for CUDA. The rules cover +, -, *,
/, sqrt and the elementary functions listed above on their differentiable
domains. Use integer exponents for powers of negative bases. Interval
arguments enclose the directional derivative over the input interval;
the entire interval must stay within the differentiable domain.
The computation uses a single direction without allocating a gradient
vector. The CUDA elementary function test also checks these derivatives.
