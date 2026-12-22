#ifndef KV_INTERVAL_CUDA_HPP
#define KV_INTERVAL_CUDA_HPP

#ifdef __CUDA_ARCH__
namespace kv {
namespace detail {

// Each instruction sets its own rounding direction on CUDA.
template <class T> struct cuda_rounding;

template <> struct cuda_rounding<float> {
	static __device__ float constant_down(double hi, double lo) { return __double2float_rd(__dadd_rd(hi, lo)); }
	static __device__ float constant_up(double hi, double lo) { return __double2float_ru(__dadd_ru(hi, lo)); }
	static __device__ void begin() {}
	static __device__ void end() {}
	static __device__ float add_down(float x, float y) { return __fadd_rd(x, y); }
	static __device__ float add_up(float x, float y) { return __fadd_ru(x, y); }
	static __device__ float sub_down(float x, float y) { return __fsub_rd(x, y); }
	static __device__ float sub_up(float x, float y) { return __fsub_ru(x, y); }
	static __device__ float mul_down(float x, float y) { return __fmul_rd(x, y); }
	static __device__ float mul_up(float x, float y) { return __fmul_ru(x, y); }
	static __device__ float div_down(float x, float y) { return __fdiv_rd(x, y); }
	static __device__ float div_up(float x, float y) { return __fdiv_ru(x, y); }
	static __device__ float sqrt_down(float x) { return __fsqrt_rd(x); }
	static __device__ float sqrt_up(float x) { return __fsqrt_ru(x); }
};

template <> struct cuda_rounding<double> {
	static __device__ double constant_down(double hi, double lo) { return __dadd_rd(hi, lo); }
	static __device__ double constant_up(double hi, double lo) { return __dadd_ru(hi, lo); }
	static __device__ void begin() {}
	static __device__ void end() {}
	static __device__ double add_down(double x, double y) { return __dadd_rd(x, y); }
	static __device__ double add_up(double x, double y) { return __dadd_ru(x, y); }
	static __device__ double sub_down(double x, double y) { return __dsub_rd(x, y); }
	static __device__ double sub_up(double x, double y) { return __dsub_ru(x, y); }
	static __device__ double mul_down(double x, double y) { return __dmul_rd(x, y); }
	static __device__ double mul_up(double x, double y) { return __dmul_ru(x, y); }
	static __device__ double div_down(double x, double y) { return __ddiv_rd(x, y); }
	static __device__ double div_up(double x, double y) { return __ddiv_ru(x, y); }
	static __device__ double sqrt_down(double x) { return __dsqrt_rd(x); }
	static __device__ double sqrt_up(double x) { return __dsqrt_ru(x); }
};

} // namespace detail
} // namespace kv
#endif
#endif
