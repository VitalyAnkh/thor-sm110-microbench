#include <cuda_runtime.h>

#include <cmath>
#include <iostream>
#include <string>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kBlocks = 256;
constexpr size_t kElements = 4 * 1024 * 1024;
constexpr int kIterations = 4;

enum class CacheOperator {
  kCa,
  kCg,
  kCs,
  kLu,
};

__global__ __launch_bounds__(kThreadsPerBlock, 2) void init_kernel(float* data, float* sink,
                                                                   size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = tid; i < n; i += stride) {
    data[i] = 1.0f + static_cast<float>(i & 255U) * 0.001f;
    sink[i] = 0.0f;
  }
}

template <CacheOperator OP>
__device__ __forceinline__ float load_cache_operator(const float* ptr) {
  float value = 0.0f;
  if constexpr (OP == CacheOperator::kCa) {
    asm volatile("ld.global.ca.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
  } else if constexpr (OP == CacheOperator::kCg) {
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
  } else if constexpr (OP == CacheOperator::kCs) {
    asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
  } else {
    asm volatile("ld.global.lu.f32 %0, [%1];" : "=f"(value) : "l"(ptr));
  }
  return value;
}

template <CacheOperator OP>
__global__ __launch_bounds__(kThreadsPerBlock, 2) void cache_operator_read_kernel(
    const float* src, float* sink, size_t n, int iterations) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  float accum = 0.0f;
  for (int iter = 0; iter < iterations; ++iter) {
    for (size_t i = tid; i < n; i += stride) {
      accum += load_cache_operator<OP>(src + i);
    }
  }
  if (tid < n) {
    sink[tid] = accum;
  }
}

void write_cache_operator_record(std::ostream& out, const std::string& case_name,
                                 const std::string& cache_operator,
                                 const thor::BenchConfig& config, int rep, size_t bytes,
                                 float elapsed_ms, float gbps) {
  out << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"memory\","
      << "\"method\":\"cache_operator\","
      << "\"cache_operator\":\"" << thor::json_escape(cache_operator) << "\","
      << "\"ptx_load_hint\":\"." << thor::json_escape(cache_operator) << "\","
      << "\"access_pattern\":\"coalesced\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"bytes\":" << bytes << ","
      << "\"size_bytes\":" << (kElements * sizeof(float)) << ","
      << "\"iterations\":" << kIterations << ","
      << "\"blocks\":" << kBlocks << ","
      << "\"threads_per_block\":" << kThreadsPerBlock << ","
      << "\"elapsed_ms\":" << elapsed_ms << ","
      << "\"gbps\":" << gbps << ","
      << "\"sass_opcode\":\"LDG\","
      << "\"valid_sass\":false"
      << "}\n";
}

template <typename Launcher>
void run_cache_operator_case(std::ostream& out, const thor::BenchConfig& config,
                             const std::string& case_name, const std::string& cache_operator,
                             Launcher launcher) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  const size_t bytes = kElements * sizeof(float) * static_cast<size_t>(kIterations);
  for (int rep = 0; rep < config.reps; ++rep) {
    CUDA_CHECK(cudaEventRecord(start));
    launcher();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    const float gbps =
        elapsed_ms > 0.0f ? static_cast<float>(bytes) / (elapsed_ms * 1.0e6f) : NAN;
    write_cache_operator_record(out, case_name, cache_operator, config, rep, bytes, elapsed_ms,
                                gbps);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  float* d_data = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_data, kElements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_sink, kElements * sizeof(float)));

  init_kernel<<<kBlocks, kThreadsPerBlock>>>(d_data, d_sink, kElements);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  run_cache_operator_case(out, config, "cache_operator_ca_16mb", "ca", [&] {
    cache_operator_read_kernel<CacheOperator::kCa><<<kBlocks, kThreadsPerBlock>>>(
        d_data, d_sink, kElements, kIterations);
    CUDA_CHECK(cudaGetLastError());
  });
  run_cache_operator_case(out, config, "cache_operator_cg_16mb", "cg", [&] {
    cache_operator_read_kernel<CacheOperator::kCg><<<kBlocks, kThreadsPerBlock>>>(
        d_data, d_sink, kElements, kIterations);
    CUDA_CHECK(cudaGetLastError());
  });
  run_cache_operator_case(out, config, "cache_operator_cs_16mb", "cs", [&] {
    cache_operator_read_kernel<CacheOperator::kCs><<<kBlocks, kThreadsPerBlock>>>(
        d_data, d_sink, kElements, kIterations);
    CUDA_CHECK(cudaGetLastError());
  });
  run_cache_operator_case(out, config, "cache_operator_lu_16mb", "lu", [&] {
    cache_operator_read_kernel<CacheOperator::kLu><<<kBlocks, kThreadsPerBlock>>>(
        d_data, d_sink, kElements, kIterations);
    CUDA_CHECK(cudaGetLastError());
  });

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_data));
  CUDA_CHECK(cudaFree(d_sink));
  return 0;
}
