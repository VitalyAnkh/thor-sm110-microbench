#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>

#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 32;

__device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
  unsigned int addr = 0;
  asm volatile("{ .reg .u64 uaddr; cvta.to.shared.u64 uaddr, %1; cvt.u32.u64 %0, uaddr; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__global__ __launch_bounds__(kThreadsPerBlock, 1) void mbarrier_latency_kernel(
    unsigned long long* cycles_out, unsigned int* sink_out, int iterations) {
  __align__(8) __shared__ unsigned long long barrier_storage;
  if (threadIdx.x == 0) {
    barrier_storage = 0;
  }
  __syncthreads();

  unsigned long long start = 0;
  unsigned long long stop = 0;
  unsigned int sink = 0;
  const unsigned int barrier_addr = smem_u32(&barrier_storage);
  thor::timing_barrier();
  if (threadIdx.x == 0) {
    start = thor::read_clock64();
    for (int iter = 0; iter < iterations; ++iter) {
      asm volatile("mbarrier.init.shared.b64 [%0], %1;"
                   :
                   : "r"(barrier_addr), "r"(1)
                   : "memory");
      asm volatile("mbarrier.arrive.shared.b64 _, [%0];"
                   :
                   : "r"(barrier_addr)
                   : "memory");
      sink ^= static_cast<unsigned int>(iter) + barrier_addr;
    }
    stop = thor::read_clock64();
  }
  thor::timing_barrier();

  if (threadIdx.x == 0) {
    cycles_out[0] = stop - start;
    sink_out[0] = sink;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 1) void cluster_launch_probe_kernel(
    unsigned int* sink_out) {
  unsigned int value = threadIdx.x + (blockIdx.x << 8);
  if (threadIdx.x == 0) {
    sink_out[blockIdx.x] = value;
  }
}

double elapsed_us_since(const std::chrono::steady_clock::time_point& start) {
  const auto stop = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(stop - start).count();
}

void write_json_number(std::ostream& out, double value) {
  if (std::isfinite(value)) {
    out << value;
  } else {
    out << "null";
  }
}

cudaError_t launch_normal(unsigned int* sink_out) {
  cluster_launch_probe_kernel<<<1, kThreadsPerBlock>>>(sink_out);
  cudaError_t status = cudaGetLastError();
  if (status != cudaSuccess) {
    return status;
  }
  return cudaDeviceSynchronize();
}

cudaError_t launch_cluster(unsigned int* sink_out) {
  cudaLaunchConfig_t config = {0};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(kThreadsPerBlock, 1, 1);
  config.dynamicSmemBytes = 0;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = 1;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  cudaError_t status = cudaLaunchKernelEx(&config, cluster_launch_probe_kernel, sink_out);
  if (status != cudaSuccess) {
    return status;
  }
  return cudaDeviceSynchronize();
}

void write_mbarrier_record(std::ostream& out, const thor::BenchConfig& config, int rep,
                           unsigned long long cycles, int iterations, unsigned int sink) {
  const double cycles_per_operation =
      iterations > 0 ? static_cast<double>(cycles) / static_cast<double>(iterations) : NAN;
  out << "{"
      << "\"case\":\"mbarrier_init_arrive_latency\","
      << "\"suite\":\"async_copy_tma_cluster\","
      << "\"method\":\"mbarrier_latency\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << iterations << ","
      << "\"iterations\":" << iterations << ","
      << "\"operation_count\":" << iterations << ","
      << "\"cycles_per_operation\":" << cycles_per_operation << ","
      << "\"mbarrier_expected_count\":1,"
      << "\"includes_init\":true,"
      << "\"threads_per_block\":" << kThreadsPerBlock << ","
      << "\"sink\":" << sink << ","
      << "\"sass_opcode\":\"SYNCS\","
      << "\"valid_sass\":false,"
      << "\"notes\":[\"Each timed operation reinitializes a count-1 shared-memory mbarrier and then arrives.\"]"
      << "}\n";
}

void write_cluster_record(std::ostream& out, const thor::BenchConfig& config, int rep,
                          double baseline_elapsed_us, double cluster_elapsed_us,
                          double overhead_us, cudaError_t cluster_status) {
  out << std::setprecision(9)
      << "{"
      << "\"case\":\"cluster_launch_overhead\","
      << "\"suite\":\"async_copy_tma_cluster\","
      << "\"method\":\"cluster_launch_overhead\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"status\":\""
      << (cluster_status == cudaSuccess ? "supported" : "unavailable") << "\","
      << "\"elapsed_us\":";
  write_json_number(out, cluster_elapsed_us);
  out << ",\"baseline_elapsed_us\":";
  write_json_number(out, baseline_elapsed_us);
  out << ",\"overhead_us\":";
  write_json_number(out, overhead_us);
  out << ",\"grid_blocks\":1,"
      << "\"block_threads\":" << kThreadsPerBlock << ","
      << "\"cluster_dim_x\":1,"
      << "\"cluster_dim_y\":1,"
      << "\"cluster_dim_z\":1,"
      << "\"notes\":[\"Host-side cudaLaunchKernelEx clusterDim=1 launch plus synchronize minus normal launch plus synchronize.\"]";
  if (cluster_status != cudaSuccess) {
    out << ",\"cuda_error\":\"" << thor::json_escape(cudaGetErrorString(cluster_status)) << "\"";
  }
  out << "}\n";
}

void run_mbarrier_latency(std::ostream& out, const thor::BenchConfig& config,
                          unsigned long long* device_cycles, unsigned int* device_sink) {
  const int iterations = std::max(1, config.payload_instructions);
  for (int rep = 0; rep < config.reps; ++rep) {
    mbarrier_latency_kernel<<<1, kThreadsPerBlock>>>(device_cycles, device_sink, iterations);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long host_cycles = 0;
    unsigned int host_sink = 0;
    CUDA_CHECK(cudaMemcpy(&host_cycles, device_cycles, sizeof(host_cycles), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&host_sink, device_sink, sizeof(host_sink), cudaMemcpyDeviceToHost));
    write_mbarrier_record(out, config, rep, host_cycles, iterations, host_sink);
  }
}

void run_cluster_launch_overhead(std::ostream& out, const thor::BenchConfig& config,
                                 unsigned int* device_sink) {
  CUDA_CHECK(launch_normal(device_sink));
  CUDA_CHECK(launch_cluster(device_sink));
  for (int rep = 0; rep < config.reps; ++rep) {
    const auto baseline_start = std::chrono::steady_clock::now();
    CUDA_CHECK(launch_normal(device_sink));
    const double baseline_us = elapsed_us_since(baseline_start);

    const auto cluster_start = std::chrono::steady_clock::now();
    cudaError_t cluster_status = launch_cluster(device_sink);
    const double cluster_us = elapsed_us_since(cluster_start);
    if (cluster_status != cudaSuccess) {
      write_cluster_record(out, config, rep, baseline_us, cluster_us, NAN, cluster_status);
      cudaGetLastError();
      return;
    }
    write_cluster_record(out, config, rep, baseline_us, cluster_us, cluster_us - baseline_us,
                         cluster_status);
  }
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  unsigned long long* device_cycles = nullptr;
  unsigned int* device_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&device_sink, sizeof(unsigned int)));

  run_mbarrier_latency(out, config, device_cycles, device_sink);
  run_cluster_launch_overhead(out, config, device_sink);

  CUDA_CHECK(cudaFree(device_sink));
  CUDA_CHECK(cudaFree(device_cycles));
  return 0;
}
