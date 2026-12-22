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
