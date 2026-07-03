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

__global__ __launch_bounds__(kThreadsPerBlock, 2) void init_kernel(float* a, float* b, float* c,
                                                                   size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = tid; i < n; i += stride) {
    a[i] = 1.0f + static_cast<float>(i & 255U) * 0.001f;
    b[i] = 2.0f + static_cast<float>(i & 127U) * 0.001f;
    c[i] = 0.0f;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void bandwidth_read_kernel(
    const float* src, float* sink, size_t n, int iterations) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  float accum = 0.0f;
  for (int iter = 0; iter < iterations; ++iter) {
    for (size_t i = tid; i < n; i += stride) {
      accum += src[i];
    }
  }
  if (tid < n) {
    sink[tid] = accum;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void bandwidth_write_kernel(float* dst, size_t n,
                                                                              int iterations) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (int iter = 0; iter < iterations; ++iter) {
    float value = static_cast<float>(iter) + static_cast<float>(tid & 31U);
    for (size_t i = tid; i < n; i += stride) {
      dst[i] = value;
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void bandwidth_copy_kernel(
    const float* src, float* dst, size_t n, int iterations) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (int iter = 0; iter < iterations; ++iter) {
    for (size_t i = tid; i < n; i += stride) {
      dst[i] = src[i];
    }
  }
}

void write_bandwidth_record(std::ostream& out, const std::string& case_name,
                            const std::string& operation, const thor::BenchConfig& config, int rep,
                            size_t bytes, float elapsed_ms, float gbps) {
  out << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"memory\","
      << "\"method\":\"global_bandwidth\","
      << "\"operation\":\"" << thor::json_escape(operation) << "\","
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
      << "\"valid_sass\":false"
      << "}\n";
}

template <typename Launcher>
void run_bandwidth_case(std::ostream& out, const thor::BenchConfig& config,
                        const std::string& case_name, const std::string& operation,
                        size_t bytes_per_iteration, Launcher launcher) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  for (int rep = 0; rep < config.reps; ++rep) {
    CUDA_CHECK(cudaEventRecord(start));
    launcher();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    const size_t bytes = bytes_per_iteration * static_cast<size_t>(kIterations);
    const float gbps =
        elapsed_ms > 0.0f ? static_cast<float>(bytes) / (elapsed_ms * 1.0e6f) : NAN;
    write_bandwidth_record(out, case_name, operation, config, rep, bytes, elapsed_ms, gbps);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, kElements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_b, kElements * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_c, kElements * sizeof(float)));

  init_kernel<<<kBlocks, kThreadsPerBlock>>>(d_a, d_b, d_c, kElements);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  run_bandwidth_case(out, config, "global_bandwidth_read_coalesced_16mb", "read",
                     kElements * sizeof(float), [&] {
                       bandwidth_read_kernel<<<kBlocks, kThreadsPerBlock>>>(d_a, d_c, kElements,
                                                                             kIterations);
                       CUDA_CHECK(cudaGetLastError());
                     });
  run_bandwidth_case(out, config, "global_bandwidth_write_coalesced_16mb", "write",
                     kElements * sizeof(float), [&] {
                       bandwidth_write_kernel<<<kBlocks, kThreadsPerBlock>>>(d_b, kElements,
                                                                              kIterations);
                       CUDA_CHECK(cudaGetLastError());
                     });
  run_bandwidth_case(out, config, "global_bandwidth_copy_coalesced_16mb", "copy",
                     kElements * sizeof(float) * 2, [&] {
                       bandwidth_copy_kernel<<<kBlocks, kThreadsPerBlock>>>(d_a, d_b, kElements,
                                                                             kIterations);
                       CUDA_CHECK(cudaGetLastError());
                     });

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  return 0;
}
