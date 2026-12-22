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
on the device. String conversion and transcendental functions remain host
operations.

The test compares both words and interval bounds against a 256-bit CPU
reference. Compile the reference separately to keep CPU intrinsics out of
the CUDA translation unit:
    c++ -std=c++17 -O2 -I. -c test/cuda-dd-reference.cc -o /tmp/kv-ref.o
    nvcc -std=c++17 -O2 -arch=native -I. test/cuda-dd.cu /tmp/kv-ref.o -o /tmp/kv-dd
    /tmp/kv-dd
