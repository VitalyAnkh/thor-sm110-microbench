#pragma once

namespace thor {

__device__ __forceinline__ unsigned int read_smid() {
  unsigned int value;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(value));
  return value;
}

__device__ __forceinline__ unsigned int read_warpid() {
  unsigned int value;
  asm volatile("mov.u32 %0, %%warpid;" : "=r"(value));
  return value;
}

__device__ __forceinline__ unsigned int read_laneid() {
  unsigned int value;
  asm volatile("mov.u32 %0, %%laneid;" : "=r"(value));
  return value;
}

}  // namespace thor
