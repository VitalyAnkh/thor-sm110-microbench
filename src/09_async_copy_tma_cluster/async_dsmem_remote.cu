#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

#include <cooperative_groups.h>

#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

namespace cg = cooperative_groups;

constexpr int kThreadsPerBlock = 32;
constexpr int kClusterBlocks = 2;

__global__ __launch_bounds__(kThreadsPerBlock, 1) void dsmem_remote_load_kernel(
    unsigned long long* cycles_out, unsigned int* sink_out, int iterations) {
  __shared__ unsigned int shared_values[32];
  cg::cluster_group cluster = cg::this_cluster();
  const unsigned int rank = cluster.block_rank();
  const unsigned int peer_rank = rank ^ 1U;

  if (threadIdx.x == 0) {
    shared_values[0] = 0x1000U + rank;
  }
  __syncthreads();
  cluster.sync();

  unsigned long long start = 0;
  unsigned long long stop = 0;
  unsigned int sink = 0;
  if (threadIdx.x == 0) {
    auto* remote_ptr = static_cast<unsigned int*>(
        __cluster_map_shared_rank(&shared_values[0], peer_rank));
    volatile unsigned int* volatile_remote = remote_ptr;
    start = thor::read_clock64();
    for (int iter = 0; iter < iterations; ++iter) {
      sink += volatile_remote[0] + static_cast<unsigned int>(iter & 1);
    }
    stop = thor::read_clock64();
  }
  cluster.sync();

  if (threadIdx.x == 0) {
    cycles_out[rank] = stop - start;
    sink_out[rank] = sink;
  }
}

cudaError_t launch_dsmem_kernel(unsigned long long* device_cycles, unsigned int* device_sink,
                                int iterations) {
  cudaLaunchConfig_t config = {0};
  config.gridDim = dim3(kClusterBlocks, 1, 1);
  config.blockDim = dim3(kThreadsPerBlock, 1, 1);
  config.dynamicSmemBytes = 0;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeClusterDimension;
  attrs[0].val.clusterDim.x = kClusterBlocks;
  attrs[0].val.clusterDim.y = 1;
  attrs[0].val.clusterDim.z = 1;
  config.attrs = attrs;
  config.numAttrs = 1;
  cudaError_t status =
      cudaLaunchKernelEx(&config, dsmem_remote_load_kernel, device_cycles, device_sink, iterations);
  if (status != cudaSuccess) {
    return status;
  }
  return cudaDeviceSynchronize();
}

void write_dsmem_record(std::ostream& out, const thor::BenchConfig& config, int rep,
                        unsigned long long cycles, int iterations, unsigned int sink,
                        cudaError_t status) {
  const double cycles_per_operation =
      iterations > 0 ? static_cast<double>(cycles) / static_cast<double>(iterations) : NAN;
  out << "{"
      << "\"case\":\"dsmem_remote_shared_load_latency\","
      << "\"suite\":\"async_copy_tma_cluster\","
      << "\"method\":\"dsmem_remote_access\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"status\":\"" << (status == cudaSuccess ? "supported" : "unavailable") << "\","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << iterations << ","
      << "\"iterations\":" << iterations << ","
      << "\"operation_count\":" << iterations << ","
      << "\"cycles_per_operation\":" << cycles_per_operation << ","
      << "\"cluster_dim_x\":" << kClusterBlocks << ","
      << "\"grid_blocks\":" << kClusterBlocks << ","
      << "\"block_threads\":" << kThreadsPerBlock << ","
      << "\"peer_rank\":1,"
      << "\"sink\":" << sink << ","
      << "\"sass_opcode\":\"LD\","
      << "\"valid_sass\":false,"
      << "\"notes\":[\"Rank 0 repeatedly loads a volatile shared-memory word mapped from rank 1 in the same cluster.\"]";
  if (status != cudaSuccess) {
    out << ",\"cuda_error\":\"" << thor::json_escape(cudaGetErrorString(status)) << "\"";
  }
  out << "}\n";
}

void run_dsmem_remote_load(std::ostream& out, const thor::BenchConfig& config,
                           unsigned long long* device_cycles, unsigned int* device_sink) {
  const int iterations = std::max(1, config.payload_instructions);
  for (int rep = 0; rep < config.reps; ++rep) {
    cudaError_t status = launch_dsmem_kernel(device_cycles, device_sink, iterations);
    if (status != cudaSuccess) {
      write_dsmem_record(out, config, rep, 0, iterations, 0, status);
      cudaGetLastError();
      return;
    }
    unsigned long long host_cycles[kClusterBlocks] = {};
    unsigned int host_sink[kClusterBlocks] = {};
    CUDA_CHECK(cudaMemcpy(host_cycles, device_cycles, sizeof(host_cycles), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(host_sink, device_sink, sizeof(host_sink), cudaMemcpyDeviceToHost));
    write_dsmem_record(out, config, rep, host_cycles[0], iterations, host_sink[0], status);
  }
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  unsigned long long* device_cycles = nullptr;
  unsigned int* device_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long) * kClusterBlocks));
  CUDA_CHECK(cudaMalloc(&device_sink, sizeof(unsigned int) * kClusterBlocks));

  run_dsmem_remote_load(out, config, device_cycles, device_sink);

  CUDA_CHECK(cudaFree(device_sink));
  CUDA_CHECK(cudaFree(device_cycles));
  return 0;
}
