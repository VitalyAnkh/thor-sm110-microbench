#pragma once

namespace thor {

template <typename T>
__device__ __forceinline__ void volatile_store(T* ptr, T value) {
  volatile T* sink = ptr;
  *sink = value;
}

__device__ __forceinline__ unsigned int black_box_u32(unsigned int value) {
  asm volatile("" : "+r"(value));
  return value;
}

__device__ __forceinline__ float black_box_f32(float value) {
  asm volatile("" : "+f"(value));
  return value;
}

__device__ __forceinline__ double black_box_f64(double value) {
  asm volatile("" : "+d"(value));
  return value;
}

}  // namespace thor
