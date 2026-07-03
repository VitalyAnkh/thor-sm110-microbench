#include <cuda_runtime.h>

#include <array>
#include <iostream>
#include <string>
#include <vector>

#include "anti_dce.cuh"
#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

__global__ __launch_bounds__(32, 1) void shared_latency_kernel(unsigned long long* cycles,
                                                               unsigned int* sink, int stride_elems,
                                                               int iters, int reps) {
  __shared__ unsigned int next[1024];
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    next[i] = (i + stride_elems) & 1023;
  }
  thor::timing_barrier();

  unsigned int index = threadIdx.x & 1023;
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
      index = next[index];
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, index);
    }
  }
}

void run_shared_latency_case(std::ostream& out, const thor::BenchConfig& config, int stride_bytes) {
  const int stride_elems = stride_bytes / static_cast<int>(sizeof(unsigned int));
  if (stride_elems <= 0 || stride_elems >= 1024) {
    return;
  }

  unsigned long long* d_cycles = nullptr;
  unsigned int* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned int)));

  shared_latency_kernel<<<1, 32>>>(d_cycles, d_sink, stride_elems, config.payload_instructions,
                                   config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(config.reps);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_cycles));
  CUDA_CHECK(cudaFree(d_sink));

  const std::string case_name = "shared_pointer_chase_stride" + std::to_string(stride_bytes) + "b";
  for (int rep = 0; rep < config.reps; ++rep) {
    thor::write_latency_record(out, case_name, "shared_pointer_chase", config.arch, rep,
                               cycles[rep], config.payload_instructions, "LDS", false);
  }
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  constexpr std::array<int, 6> kStrideBytes = {4, 8, 16, 32, 64, 128};
  for (int stride_bytes : kStrideBytes) {
    run_shared_latency_case(out, config, stride_bytes);
  }
  return 0;
}
