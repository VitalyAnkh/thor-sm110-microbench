#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <iostream>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

using namespace nvcuda;

__global__ __launch_bounds__(32, 1) void wmma_fp16_probe_kernel(float* output,
                                                                unsigned long long* cycles,
                                                                int reps) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;

  wmma::fill_fragment(a, __float2half(1.0f));
  wmma::fill_fragment(b, __float2half(1.0f));

  for (int rep = 0; rep < reps; ++rep) {
    wmma::fill_fragment(c, 0.0f);
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    wmma::mma_sync(c, a, b, c);
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
    }
  }
  wmma::store_matrix_sync(output, c, 16, wmma::mem_row_major);
}

__global__ __launch_bounds__(32, 1) void wmma_bf16_probe_kernel(float* output,
                                                                unsigned long long* cycles,
                                                                int reps) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;

  wmma::fill_fragment(a, __float2bfloat16(1.0f));
  wmma::fill_fragment(b, __float2bfloat16(1.0f));

  for (int rep = 0; rep < reps; ++rep) {
    wmma::fill_fragment(c, 0.0f);
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    wmma::mma_sync(c, a, b, c);
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
    }
  }
  wmma::store_matrix_sync(output, c, 16, wmma::mem_row_major);
}

__global__ __launch_bounds__(32, 1) void wmma_tf32_probe_kernel(float* output,
                                                                unsigned long long* cycles,
                                                                int reps) {
  wmma::fragment<wmma::matrix_a, 16, 16, 8, wmma::precision::tf32, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 8, wmma::precision::tf32, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;

  wmma::fill_fragment(a, wmma::__float_to_tf32(1.0f));
  wmma::fill_fragment(b, wmma::__float_to_tf32(1.0f));

  for (int rep = 0; rep < reps; ++rep) {
    wmma::fill_fragment(c, 0.0f);
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    wmma::mma_sync(c, a, b, c);
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
    }
  }
  wmma::store_matrix_sync(output, c, 16, wmma::mem_row_major);
}

__global__ __launch_bounds__(32, 1) void wmma_int8_probe_kernel(int* output,
                                                                unsigned long long* cycles,
                                                                int reps) {
  wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, int> c;

  wmma::fill_fragment(a, 1);
  wmma::fill_fragment(b, 1);

  for (int rep = 0; rep < reps; ++rep) {
    wmma::fill_fragment(c, 0);
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    wmma::mma_sync(c, a, b, c);
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
    }
  }
  wmma::store_matrix_sync(output, c, 16, wmma::mem_row_major);
}

using FloatKernel = void (*)(float*, unsigned long long*, int);
using IntKernel = void (*)(int*, unsigned long long*, int);

void emit_records(std::ostream& out, const thor::BenchConfig& config, const std::string& case_name,
                  const std::string& precision, int shape_m, int shape_n, int shape_k,
                  const std::vector<unsigned long long>& cycles, bool correct) {
  for (int rep = 0; rep < config.reps; ++rep) {
    out << "{"
        << "\"suite\":\"tensorcore\","
        << "\"case\":\"" << thor::json_escape(case_name) << "\","
        << "\"method\":\"wmma_mma_sync\","
        << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
        << "\"precision\":\"" << thor::json_escape(precision) << "\","
        << "\"shape_m\":" << shape_m << ","
        << "\"shape_n\":" << shape_n << ","
        << "\"shape_k\":" << shape_k << ","
        << "\"status\":\"supported\","
        << "\"repetition\":" << rep << ","
        << "\"cycles\":" << cycles[rep] << ","
        << "\"payload_instructions\":1,"
        << "\"sass_opcode\":\"MMA\","
        << "\"valid_sass\":false,"
        << "\"correct\":" << (correct ? "true" : "false")
        << "}\n";
  }
}

bool run_float_probe(std::ostream& out, const thor::BenchConfig& config,
                     const std::string& case_name, const std::string& precision,
                     int shape_k, float expected, FloatKernel kernel) {
  float* d_output = nullptr;
  unsigned long long* d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_output, sizeof(float) * 16 * 16));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));

  kernel<<<1, 32>>>(d_output, d_cycles, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(config.reps);
  std::vector<float> host_output(16 * 16);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(host_output.data(), d_output, sizeof(float) * host_output.size(),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaFree(d_cycles));

  bool correct = true;
  for (float value : host_output) {
    if (value != expected) {
      correct = false;
      break;
    }
  }
  emit_records(out, config, case_name, precision, 16, 16, shape_k, cycles, correct);
  return correct;
}

bool run_int_probe(std::ostream& out, const thor::BenchConfig& config,
                   const std::string& case_name, const std::string& precision,
                   int expected, IntKernel kernel) {
  int* d_output = nullptr;
  unsigned long long* d_cycles = nullptr;
  CUDA_CHECK(cudaMalloc(&d_output, sizeof(int) * 16 * 16));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));

  kernel<<<1, 32>>>(d_output, d_cycles, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(config.reps);
  std::vector<int> host_output(16 * 16);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(host_output.data(), d_output, sizeof(int) * host_output.size(),
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_output));
  CUDA_CHECK(cudaFree(d_cycles));

  bool correct = true;
  for (int value : host_output) {
    if (value != expected) {
      correct = false;
      break;
    }
  }
  emit_records(out, config, case_name, precision, 16, 16, 16, cycles, correct);
  return correct;
}

void emit_fp8_status(std::ostream& out, const thor::BenchConfig& config) {
  out << "{"
      << "\"suite\":\"tensorcore\","
      << "\"case\":\"tensorcore_wmma_fp8_probe\","
      << "\"method\":\"wmma_mma_sync\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"precision\":\"fp8\","
      << "\"shape_m\":\"\","
      << "\"shape_n\":\"\","
      << "\"shape_k\":\"\","
      << "\"status\":\"api_unavailable\","
      << "\"support_stage\":\"wmma_fragment_compile_probe\","
      << "\"support_scope\":\"wmma_cpp_api\","
      << "\"official_platform_status\":\"supported\","
      << "\"official_reference_url\":\"https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/\","
      << "\"reason\":\"CUDA WMMA headers do not expose an FP8 fragment specialization in this bounded probe; official Jetson Thor material lists FP8 Tensor Core support\","
      << "\"correct\":false"
      << "}\n";
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  bool correct = true;
  correct &= run_float_probe(out, config, "tensorcore_wmma_fp16_probe", "fp16", 16, 16.0f,
                             wmma_fp16_probe_kernel);
  correct &= run_float_probe(out, config, "tensorcore_wmma_bf16_probe", "bf16", 16, 16.0f,
                             wmma_bf16_probe_kernel);
  correct &= run_float_probe(out, config, "tensorcore_wmma_tf32_probe", "tf32", 8, 8.0f,
                             wmma_tf32_probe_kernel);
  correct &= run_int_probe(out, config, "tensorcore_wmma_int8_probe", "int8", 16,
                           wmma_int8_probe_kernel);
  emit_fp8_status(out, config);
  return correct ? 0 : 3;
}
