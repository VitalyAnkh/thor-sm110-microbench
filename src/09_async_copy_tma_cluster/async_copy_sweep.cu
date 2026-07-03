#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 32;
constexpr int kSharedBytes = 1024;
constexpr int kGlobalBytes = 4096;
constexpr int kBytesPerCopy = 16;

__device__ __forceinline__ unsigned int smem_u32(const void* ptr) {
  unsigned int addr = 0;
  asm volatile("{ .reg .u64 uaddr; cvta.to.shared.u64 uaddr, %1; cvt.u32.u64 %0, uaddr; }"
               : "=r"(addr)
               : "l"(ptr));
  return addr;
}

__device__ __forceinline__ void cp_async_cg_16(void* shared_dst, const void* global_src) {
  unsigned int shared_addr = smem_u32(shared_dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(shared_addr), "l"(global_src)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit_wait() {
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  asm volatile("membar.cta;" ::: "memory");
}

template <int COPY_COUNT>
__global__ __launch_bounds__(kThreadsPerBlock, 1) void cp_async_sweep_kernel(
    const unsigned char* input, unsigned long long* cycles_out, unsigned int* sink_out,
    int iterations) {
  __align__(16) __shared__ unsigned char shared[kSharedBytes];
  if (threadIdx.x < kSharedBytes) {
    shared[threadIdx.x] = 0;
  }
  __syncthreads();

  thor::timing_barrier();
  unsigned long long start = 0;
  unsigned long long stop = 0;
  unsigned int accum = 0;
  if (threadIdx.x == 0) {
    start = thor::read_clock64();
    for (int iter = 0; iter < iterations; ++iter) {
#pragma unroll
      for (int copy = 0; copy < COPY_COUNT; ++copy) {
        const int offset = (copy * kBytesPerCopy) & (kSharedBytes - kBytesPerCopy);
        cp_async_cg_16(shared + offset, input + offset);
      }
      cp_async_commit_wait();
      accum += static_cast<unsigned int>(shared[(iter + COPY_COUNT) & (kSharedBytes - 1)]);
    }
    stop = thor::read_clock64();
  }
  thor::timing_barrier();

  if (threadIdx.x == 0) {
    cycles_out[0] = stop - start;
    sink_out[0] = accum;
  }
}

void write_async_record(std::ostream& out, const std::string& case_name,
                        const std::string& method, const thor::BenchConfig& config, int rep,
                        unsigned long long cycles, int copy_count, int iterations,
                        int inflight_groups, unsigned int sink) {
  const int payload_ops = copy_count * iterations;
  const int total_bytes = payload_ops * kBytesPerCopy;
  const double cycles_per_operation =
      payload_ops > 0 ? static_cast<double>(cycles) / static_cast<double>(payload_ops) : NAN;
  const double bytes_per_cycle =
      cycles > 0 ? static_cast<double>(total_bytes) / static_cast<double>(cycles) : NAN;
  out << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"async_copy_tma_cluster\","
      << "\"method\":\"" << thor::json_escape(method) << "\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << payload_ops << ","
      << "\"bytes_per_operation\":" << kBytesPerCopy << ","
      << "\"copy_count\":" << copy_count << ","
      << "\"iterations\":" << iterations << ","
      << "\"inflight_groups\":" << inflight_groups << ","
      << "\"total_bytes\":" << total_bytes << ","
      << "\"cycles_per_operation\":" << cycles_per_operation << ","
      << "\"bytes_per_cycle\":" << bytes_per_cycle << ","
      << "\"threads_per_block\":" << kThreadsPerBlock << ","
      << "\"sink\":" << sink << ","
      << "\"sass_opcode\":\"LDGSTS\","
      << "\"valid_sass\":false"
      << "}\n";
}

template <int COPY_COUNT>
void run_case(std::ostream& out, const std::string& case_name, const std::string& method,
              const thor::BenchConfig& config, const unsigned char* input,
              unsigned long long* cycles_out, unsigned int* sink_out, int inflight_groups) {
  const int iterations = std::max(1, config.payload_instructions / COPY_COUNT);
  for (int rep = 0; rep < config.reps; ++rep) {
    cp_async_sweep_kernel<COPY_COUNT><<<1, kThreadsPerBlock>>>(input, cycles_out, sink_out,
                                                               iterations);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    unsigned long long host_cycles = 0;
    unsigned int host_sink = 0;
    CUDA_CHECK(cudaMemcpy(&host_cycles, cycles_out, sizeof(host_cycles), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&host_sink, sink_out, sizeof(host_sink), cudaMemcpyDeviceToHost));
    write_async_record(out, case_name, method, config, rep, host_cycles, COPY_COUNT, iterations,
                       inflight_groups, host_sink);
  }
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  std::vector<unsigned char> host_input(kGlobalBytes);
  for (int i = 0; i < kGlobalBytes; ++i) {
    host_input[i] = static_cast<unsigned char>((i * 17 + 3) & 0xff);
  }

  unsigned char* device_input = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned int* device_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&device_input, host_input.size()));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&device_sink, sizeof(unsigned int)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input.data(), host_input.size(), cudaMemcpyHostToDevice));

  run_case<1>(out, "cp_async_latency_16b", "cp_async_latency", config, device_input,
              device_cycles, device_sink, 1);
  run_case<16>(out, "cp_async_throughput_16b_x16", "cp_async_throughput", config,
               device_input, device_cycles, device_sink, 16);
  run_case<1>(out, "cp_async_inflight_depth_1", "cp_async_inflight_depth", config,
              device_input, device_cycles, device_sink, 1);
  run_case<2>(out, "cp_async_inflight_depth_2", "cp_async_inflight_depth", config,
              device_input, device_cycles, device_sink, 2);
  run_case<4>(out, "cp_async_inflight_depth_4", "cp_async_inflight_depth", config,
              device_input, device_cycles, device_sink, 4);
  run_case<8>(out, "cp_async_inflight_depth_8", "cp_async_inflight_depth", config,
              device_input, device_cycles, device_sink, 8);
  run_case<16>(out, "cp_async_inflight_depth_16", "cp_async_inflight_depth", config,
               device_input, device_cycles, device_sink, 16);

  CUDA_CHECK(cudaFree(device_sink));
  CUDA_CHECK(cudaFree(device_cycles));
  CUDA_CHECK(cudaFree(device_input));
  return 0;
}
