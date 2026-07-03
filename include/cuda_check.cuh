#pragma once

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(expr)                                                                           \
  do {                                                                                             \
    cudaError_t _cuda_status = (expr);                                                             \
    if (_cuda_status != cudaSuccess) {                                                             \
      std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__, __LINE__,                     \
                   cudaGetErrorString(_cuda_status), static_cast<int>(_cuda_status));              \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

namespace thor {

inline int cuda_driver_version() {
  int version = 0;
  cudaDriverGetVersion(&version);
  return version;
}

inline int cuda_runtime_version() {
  int version = 0;
  cudaRuntimeGetVersion(&version);
  return version;
}

}  // namespace thor
