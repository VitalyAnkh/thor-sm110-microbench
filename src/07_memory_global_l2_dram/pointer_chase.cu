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

__global__ __launch_bounds__(32, 1) void pointer_chase_kernel(const unsigned int* next,
                                                              unsigned long long* cycles,
                                                              unsigned int* sink, int count,
                                                              int iters, int reps) {
  unsigned int index = threadIdx.x % count;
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

void run_pointer_chase_case(std::ostream& out, const thor::BenchConfig& config, int size_kb,
                            int stride_bytes) {
  const int count = (size_kb * 1024) / static_cast<int>(sizeof(unsigned int));
  const int stride_elems = stride_bytes / static_cast<int>(sizeof(unsigned int));
  if (count < 2 || stride_elems <= 0 || stride_elems >= count) {
    return;
  }

  std::vector<unsigned int> host_next(count);
  for (int i = 0; i < count; ++i) {
    host_next[i] = static_cast<unsigned int>((i + stride_elems) % count);
  }

  unsigned int* d_next = nullptr;
  unsigned int* d_sink = nullptr;
  unsigned long long* d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_next, sizeof(unsigned int) * count));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  CUDA_CHECK(cudaMemcpy(d_next, host_next.data(), sizeof(unsigned int) * count, cudaMemcpyHostToDevice));

  pointer_chase_kernel<<<1, 32>>>(d_next, d_cycles, d_sink, count, config.payload_instructions,
                                  config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(config.reps);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_next));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_cycles));

  const std::string case_name = "global_pointer_chase_" + std::to_string(size_kb) +
                                "kb_stride" + std::to_string(stride_bytes) + "b";
  for (int rep = 0; rep < config.reps; ++rep) {
    thor::write_latency_record(out, case_name, "pointer_chase", config.arch, rep, cycles[rep],
                               config.payload_instructions, "LDG", false);
  }
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  constexpr std::array<int, 4> kSizesKb = {4, 16, 256, 4096};
  constexpr std::array<int, 7> kStrideBytes = {32, 64, 128, 256, 512, 1024, 4096};
  for (int size_kb : kSizesKb) {
    for (int stride_bytes : kStrideBytes) {
      run_pointer_chase_case(out, config, size_kb, stride_bytes);
    }
  }
  return 0;
}
