#include <cuda.h>
#include <cuda_runtime.h>

#define __cccl_lib_experimental_ctk12_cp_async_exposure
#include <cuda/barrier>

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
constexpr int kTileBytes = 256;

#pragma nv_diag_suppress static_var_with_dynamic_init
__global__ __launch_bounds__(kThreadsPerBlock, 1) void tma_bandwidth_kernel(
    const __grid_constant__ CUtensorMap tensor_map, unsigned long long* cycles_out,
    unsigned int* sink_out, int iterations) {
  __shared__ cuda::barrier<cuda::thread_scope_block> barrier;
  __align__(128) __shared__ unsigned char shared[kTileBytes];

  if (threadIdx.x == 0) {
    init(&barrier, 1);
  }
  for (int idx = threadIdx.x; idx < kTileBytes; idx += blockDim.x) {
    shared[idx] = 0;
  }
  __syncthreads();

  unsigned long long start = 0;
  unsigned long long stop = 0;
  unsigned int sink = 0;
  if (threadIdx.x == 0) {
    cuda::device::experimental::fence_proxy_async_shared_cta();
    start = thor::read_clock64();
    for (int iter = 0; iter < iterations; ++iter) {
      cuda::device::experimental::cp_async_bulk_tensor_1d_global_to_shared(
          shared, &tensor_map, 0, barrier);
      cuda::device::barrier_expect_tx(barrier, kTileBytes);
      barrier.arrive_and_wait();
      sink += static_cast<unsigned int>(shared[iter & (kTileBytes - 1)]);
    }
    stop = thor::read_clock64();
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    cycles_out[0] = stop - start;
    sink_out[0] = sink;
  }
}

std::string cu_result_name(CUresult result) {
  const char* name = nullptr;
  if (cuGetErrorName(result, &name) == CUDA_SUCCESS && name != nullptr) {
    return name;
  }
  return "CUresult(" + std::to_string(static_cast<int>(result)) + ")";
}

std::string cu_result_message(CUresult result) {
  const char* message = nullptr;
  if (cuGetErrorString(result, &message) == CUDA_SUCCESS && message != nullptr) {
    return message;
  }
  return cu_result_name(result);
}

void write_json_number(std::ostream& out, double value) {
  if (std::isfinite(value)) {
    out << value;
  } else {
    out << "null";
  }
}

void write_tma_record(std::ostream& out, const thor::BenchConfig& config, int rep,
                      const std::string& status, unsigned long long cycles, int iterations,
                      unsigned int sink, const std::string& error_name = "",
                      const std::string& error_message = "") {
  const int payload_ops = iterations;
  const int total_bytes = payload_ops * kTileBytes;
  const double cycles_per_operation =
      payload_ops > 0 ? static_cast<double>(cycles) / static_cast<double>(payload_ops) : NAN;
  const double bytes_per_cycle =
      cycles > 0 ? static_cast<double>(total_bytes) / static_cast<double>(cycles) : NAN;
  out << "{"
      << "\"case\":\"tma_1d_global_to_shared_bandwidth\","
      << "\"suite\":\"async_copy_tma_cluster\","
      << "\"method\":\"tma_bandwidth\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"status\":\"" << thor::json_escape(status) << "\","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << payload_ops << ","
      << "\"operation_count\":" << payload_ops << ","
      << "\"bytes_per_operation\":" << kTileBytes << ","
      << "\"total_bytes\":" << total_bytes << ","
      << "\"iterations\":" << iterations << ","
      << "\"cycles_per_operation\":";
  write_json_number(out, cycles_per_operation);
  out << ",\"bytes_per_cycle\":";
  write_json_number(out, bytes_per_cycle);
  out << ",\"tensor_rank\":1,"
      << "\"global_dim_elements\":" << kTileBytes << ","
      << "\"box_dim_elements\":" << kTileBytes << ","
      << "\"block_threads\":" << kThreadsPerBlock << ","
      << "\"sink\":" << sink << ","
      << "\"sass_opcode\":\"UTMALDG\","
      << "\"valid_sass\":false,"
      << "\"notes\":[\"1D CUtensorMap copy from global memory into shared memory using cp_async_bulk_tensor_1d_global_to_shared.\"]";
  if (!error_name.empty()) {
    out << ",\"cuda_error\":\"" << thor::json_escape(error_name) << "\"";
  }
  if (!error_message.empty()) {
    out << ",\"error_message\":\"" << thor::json_escape(error_message) << "\"";
  }
  out << "}\n";
}

CUresult encode_tma_map(CUtensorMap* tensor_map, void* device_input) {
  const cuuint64_t global_dim[1] = {kTileBytes};
  const cuuint64_t global_strides[1] = {0};
  const cuuint32_t box_dim[1] = {kTileBytes};
  const cuuint32_t element_strides[1] = {1};
  return cuTensorMapEncodeTiled(
      tensor_map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, device_input, global_dim, global_strides,
      box_dim, element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

cudaError_t run_tma_kernel(const CUtensorMap& tensor_map, unsigned long long* device_cycles,
                           unsigned int* device_sink, int iterations) {
  tma_bandwidth_kernel<<<1, kThreadsPerBlock>>>(tensor_map, device_cycles, device_sink, iterations);
  cudaError_t launch_status = cudaGetLastError();
  if (launch_status != cudaSuccess) {
    return launch_status;
  }
  return cudaDeviceSynchronize();
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  CUresult init_status = cuInit(0);
  if (init_status != CUDA_SUCCESS) {
    write_tma_record(out, config, 0, "unavailable", 0, 0, 0, cu_result_name(init_status),
                     cu_result_message(init_status));
    return 0;
  }

  std::vector<unsigned char> host_input(kTileBytes);
  for (int i = 0; i < kTileBytes; ++i) {
    host_input[i] = static_cast<unsigned char>((i * 13 + 7) & 0xff);
  }

  unsigned char* device_input = nullptr;
  unsigned long long* device_cycles = nullptr;
  unsigned int* device_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&device_input, host_input.size()));
  CUDA_CHECK(cudaMalloc(&device_cycles, sizeof(unsigned long long)));
  CUDA_CHECK(cudaMalloc(&device_sink, sizeof(unsigned int)));
  CUDA_CHECK(cudaMemcpy(device_input, host_input.data(), host_input.size(), cudaMemcpyHostToDevice));

  CUtensorMap tensor_map;
  CUresult encode_status = encode_tma_map(&tensor_map, device_input);
  if (encode_status != CUDA_SUCCESS) {
    write_tma_record(out, config, 0, "unavailable", 0, 0, 0, cu_result_name(encode_status),
                     cu_result_message(encode_status));
    CUDA_CHECK(cudaFree(device_sink));
    CUDA_CHECK(cudaFree(device_cycles));
    CUDA_CHECK(cudaFree(device_input));
    return 0;
  }

  const int iterations = std::max(1, config.payload_instructions);
  for (int rep = 0; rep < config.reps; ++rep) {
    cudaError_t status = run_tma_kernel(tensor_map, device_cycles, device_sink, iterations);
    if (status != cudaSuccess) {
      write_tma_record(out, config, rep, "unavailable", 0, iterations, 0,
                       cudaGetErrorName(status), cudaGetErrorString(status));
      return 0;
    }
    unsigned long long host_cycles = 0;
    unsigned int host_sink = 0;
    CUDA_CHECK(cudaMemcpy(&host_cycles, device_cycles, sizeof(host_cycles), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(&host_sink, device_sink, sizeof(host_sink), cudaMemcpyDeviceToHost));
    write_tma_record(out, config, rep, "supported", host_cycles, iterations, host_sink);
  }

  CUDA_CHECK(cudaFree(device_sink));
  CUDA_CHECK(cudaFree(device_cycles));
  CUDA_CHECK(cudaFree(device_input));
  return 0;
}
