#pragma once

#include <cuda_runtime.h>

namespace thor {

__device__ __forceinline__ unsigned long long read_clock64() {
  return clock64();
}

__device__ __forceinline__ void timing_barrier() {
  asm volatile("bar.sync 0;" ::: "memory");
}

}  // namespace thor
