#include <cuda_runtime.h>

#include <iostream>
#include <vector>

#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

__global__ __launch_bounds__(32, 1) void timer_calibration_kernel(unsigned long long* cycles,
                                                                  int reps) {
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    thor::timing_barrier();
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
    }
  }
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  unsigned long long* d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  timer_calibration_kernel<<<1, 32>>>(d_cycles, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(config.reps);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_cycles));

  for (int rep = 0; rep < config.reps; ++rep) {
    thor::write_latency_record(out, "timer_barrier_overhead", "clock64_empty", config.arch, rep,
                               cycles[rep], 1, "S2R", true);
  }
  return 0;
}
