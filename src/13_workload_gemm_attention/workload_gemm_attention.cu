#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "result_record.hpp"

#define CUBLAS_CHECK(expr)                                                                       \
  do {                                                                                           \
    cublasStatus_t _cublas_status = (expr);                                                      \
    if (_cublas_status != CUBLAS_STATUS_SUCCESS) {                                               \
      std::fprintf(stderr, "cuBLAS error %s:%d: status %d\n", __FILE__, __LINE__,              \
                   static_cast<int>(_cublas_status));                                            \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)

__global__ __launch_bounds__(128, 1) void attention_qk_component_kernel(
    const float* q, const float* k, float* scores, int sequence_length, int head_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = sequence_length * sequence_length;
  if (idx >= total) {
    return;
  }
  int row = idx / sequence_length;
  int col = idx % sequence_length;
  float acc = 0.0f;
  for (int d = 0; d < head_dim; ++d) {
    acc += q[row * head_dim + d] * k[col * head_dim + d];
  }
  scores[idx] = acc;
}

__global__ __launch_bounds__(128, 1) void attention_softmax_max_component_kernel(
    const float* scores, float* row_max, int sequence_length) {
  __shared__ float scratch[128];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  float local = -3.402823466e38f;
  for (int col = tid; col < sequence_length; col += blockDim.x) {
    local = fmaxf(local, scores[row * sequence_length + col]);
  }
  scratch[tid] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      scratch[tid] = fmaxf(scratch[tid], scratch[tid + stride]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    row_max[row] = scratch[0];
  }
}

__global__ __launch_bounds__(128, 1) void attention_softmax_exp2_component_kernel(
    const float* scores, const float* row_max, float* weights, float* row_sum,
    int sequence_length) {
  __shared__ float scratch[128];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  float local = 0.0f;
  for (int col = tid; col < sequence_length; col += blockDim.x) {
    float value = exp2f(scores[row * sequence_length + col] - row_max[row]);
    weights[row * sequence_length + col] = value;
    local += value;
  }
  scratch[tid] = local;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (tid < stride) {
      scratch[tid] += scratch[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    row_sum[row] = scratch[0];
  }
}

__global__ __launch_bounds__(128, 1) void attention_pv_component_kernel(
    const float* weights, const float* row_sum, const float* v, float* output,
    int sequence_length, int head_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = sequence_length * head_dim;
  if (idx >= total) {
    return;
  }
  int row = idx / head_dim;
  int dim = idx % head_dim;
  float denom = row_sum[row] + 1.0e-20f;
  float acc = 0.0f;
  for (int col = 0; col < sequence_length; ++col) {
    acc += (weights[row * sequence_length + col] / denom) * v[col * head_dim + dim];
  }
  output[idx] = acc;
}

__global__ __launch_bounds__(128, 1) void attention_full_fp32_kernel(
    const float* q, const float* k, const float* v, float* output, int sequence_length,
    int head_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = sequence_length * head_dim;
  if (idx >= total) {
    return;
  }
  int row = idx / head_dim;
  int out_dim = idx % head_dim;

  float max_score = -3.402823466e38f;
  for (int col = 0; col < sequence_length; ++col) {
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      score += q[row * head_dim + d] * k[col * head_dim + d];
    }
    max_score = fmaxf(max_score, score);
  }

  float sum = 0.0f;
  float acc = 0.0f;
  for (int col = 0; col < sequence_length; ++col) {
    float score = 0.0f;
    for (int d = 0; d < head_dim; ++d) {
      score += q[row * head_dim + d] * k[col * head_dim + d];
    }
    float weight = exp2f(score - max_score);
    sum += weight;
    acc += weight * v[col * head_dim + out_dim];
  }

  output[idx] = acc / (sum + 1.0e-20f);
}

template <typename LaunchFn>
std::vector<float> time_repeated(int reps, LaunchFn launch) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  launch();
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> elapsed_ms(reps);
  for (int rep = 0; rep < reps; ++rep) {
    CUDA_CHECK(cudaEventRecord(start));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms[rep], start, stop));
  }
  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  return elapsed_ms;
}

void write_workload_record(std::ostream& out, const std::string& case_name,
                           const std::string& method, const std::string& component,
                           const std::string& precision, const std::string& arch,
                           int repetition, float elapsed_ms, double flops, double bytes,
                           int m, int n, int k, int sequence_length, int head_dim,
                           bool correct, const std::string& notes) {
  double gflops = elapsed_ms > 0.0f ? flops / (static_cast<double>(elapsed_ms) * 1.0e6) : 0.0;
  double gbps = elapsed_ms > 0.0f ? bytes / (static_cast<double>(elapsed_ms) * 1.0e6) : 0.0;
  out << std::fixed << std::setprecision(6)
      << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"workload_gemm_attention\","
      << "\"method\":\"" << thor::json_escape(method) << "\","
      << "\"component\":\"" << thor::json_escape(component) << "\","
      << "\"precision\":\"" << thor::json_escape(precision) << "\","
      << "\"arch\":\"" << thor::json_escape(arch) << "\","
      << "\"repetition\":" << repetition << ","
      << "\"elapsed_ms\":" << elapsed_ms << ","
      << "\"flops\":" << flops << ","
      << "\"bytes\":" << bytes << ","
      << "\"gflops\":" << gflops << ","
      << "\"gbps\":" << gbps << ","
      << "\"m\":" << m << ","
      << "\"n\":" << n << ","
      << "\"k\":" << k << ","
      << "\"sequence_length\":" << sequence_length << ","
      << "\"head_dim\":" << head_dim << ","
      << "\"correct\":" << (correct ? "true" : "false") << ","
      << "\"valid_sass\":false,"
      << "\"notes\":[\"" << thor::json_escape(notes) << "\"]"
      << "}\n";
}

bool finite_sample(const std::vector<float>& values) {
  if (values.empty()) {
    return false;
  }
  for (float value : values) {
    if (!std::isfinite(value)) {
      return false;
    }
  }
  return true;
}

bool run_sgemm_case(std::ostream& out, const thor::BenchConfig& config, cublasHandle_t handle,
                    int m, int n, int k, const std::string& case_name,
                    const std::string& precision, cublasMath_t math_mode,
                    const std::string& notes) {
  std::vector<float> host_a(m * k, 1.0f);
  std::vector<float> host_b(k * n, 1.0f);
  std::vector<float> host_c(m * n, 0.0f);
  float* d_a = nullptr;
  float* d_b = nullptr;
  float* d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, sizeof(float) * host_a.size()));
  CUDA_CHECK(cudaMalloc(&d_b, sizeof(float) * host_b.size()));
  CUDA_CHECK(cudaMalloc(&d_c, sizeof(float) * host_c.size()));
  CUDA_CHECK(cudaMemcpy(d_a, host_a.data(), sizeof(float) * host_a.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, host_b.data(), sizeof(float) * host_b.size(), cudaMemcpyHostToDevice));

  CUBLAS_CHECK(cublasSetMathMode(handle, math_mode));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto gemm_times = time_repeated(config.reps, [&]() {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_a, m, d_b,
                             k, &beta, d_c, m));
  });
  CUDA_CHECK(cudaMemcpy(host_c.data(), d_c, sizeof(float) * host_c.size(), cudaMemcpyDeviceToHost));
  bool gemm_correct = std::fabs(host_c[0] - static_cast<float>(k)) < 1.0e-3f;
  double gemm_flops = 2.0 * static_cast<double>(m) * n * k;
  double gemm_bytes = sizeof(float) * static_cast<double>(m * k + k * n + m * n);
  for (int rep = 0; rep < config.reps; ++rep) {
    write_workload_record(out, case_name, "cublas_gemm", "gemm", precision, config.arch, rep,
                          gemm_times[rep], gemm_flops, gemm_bytes, m, n, k, 0, 0,
                          gemm_correct, notes);
  }
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  return gemm_correct;
}

template <typename Element>
bool run_gemmex_case(std::ostream& out, const thor::BenchConfig& config, cublasHandle_t handle,
                     int m, int n, int k, const std::string& case_name,
                     const std::string& precision, cudaDataType_t input_type, Element one,
                     const std::string& notes) {
  std::vector<Element> host_a(m * k, one);
  std::vector<Element> host_b(k * n, one);
  std::vector<float> host_c(m * n, 0.0f);
  Element* d_a = nullptr;
  Element* d_b = nullptr;
  float* d_c = nullptr;
  CUDA_CHECK(cudaMalloc(&d_a, sizeof(Element) * host_a.size()));
  CUDA_CHECK(cudaMalloc(&d_b, sizeof(Element) * host_b.size()));
  CUDA_CHECK(cudaMalloc(&d_c, sizeof(float) * host_c.size()));
  CUDA_CHECK(cudaMemcpy(d_a, host_a.data(), sizeof(Element) * host_a.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_b, host_b.data(), sizeof(Element) * host_b.size(), cudaMemcpyHostToDevice));

  CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
  const float alpha = 1.0f;
  const float beta = 0.0f;
  auto gemm_times = time_repeated(config.reps, [&]() {
    CUBLAS_CHECK(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_a,
                              input_type, m, d_b, input_type, k, &beta, d_c, CUDA_R_32F, m,
                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  });
  CUDA_CHECK(cudaMemcpy(host_c.data(), d_c, sizeof(float) * host_c.size(), cudaMemcpyDeviceToHost));
  bool gemm_correct = std::fabs(host_c[0] - static_cast<float>(k)) < 5.0e-1f;
  double gemm_flops = 2.0 * static_cast<double>(m) * n * k;
  double gemm_bytes = sizeof(Element) * static_cast<double>(m * k + k * n) +
                      sizeof(float) * static_cast<double>(m * n);
  for (int rep = 0; rep < config.reps; ++rep) {
    write_workload_record(out, case_name, "cublas_gemm", "gemm", precision, config.arch, rep,
                          gemm_times[rep], gemm_flops, gemm_bytes, m, n, k, 0, 0,
                          gemm_correct, notes);
  }
  CUDA_CHECK(cudaFree(d_a));
  CUDA_CHECK(cudaFree(d_b));
  CUDA_CHECK(cudaFree(d_c));
  return gemm_correct;
}

bool run_attention_shape(std::ostream& out, const thor::BenchConfig& config,
                         int sequence_length, int head_dim, bool include_components) {
  std::vector<float> host_q(sequence_length * head_dim);
  std::vector<float> host_k(sequence_length * head_dim);
  std::vector<float> host_v(sequence_length * head_dim);
  for (int i = 0; i < sequence_length * head_dim; ++i) {
    host_q[i] = static_cast<float>((i % 7) + 1) * 0.01f;
    host_k[i] = static_cast<float>((i % 5) + 1) * 0.02f;
    host_v[i] = static_cast<float>((i % 3) + 1) * 0.03f;
  }

  float* d_q = nullptr;
  float* d_k = nullptr;
  float* d_v = nullptr;
  float* d_scores = nullptr;
  float* d_row_max = nullptr;
  float* d_weights = nullptr;
  float* d_row_sum = nullptr;
  float* d_attention_out = nullptr;
  float* d_full_attention_out = nullptr;
  CUDA_CHECK(cudaMalloc(&d_q, sizeof(float) * host_q.size()));
  CUDA_CHECK(cudaMalloc(&d_k, sizeof(float) * host_k.size()));
  CUDA_CHECK(cudaMalloc(&d_v, sizeof(float) * host_v.size()));
  if (include_components) {
    CUDA_CHECK(cudaMalloc(&d_scores, sizeof(float) * sequence_length * sequence_length));
    CUDA_CHECK(cudaMalloc(&d_row_max, sizeof(float) * sequence_length));
    CUDA_CHECK(cudaMalloc(&d_weights, sizeof(float) * sequence_length * sequence_length));
    CUDA_CHECK(cudaMalloc(&d_row_sum, sizeof(float) * sequence_length));
    CUDA_CHECK(cudaMalloc(&d_attention_out, sizeof(float) * sequence_length * head_dim));
  }
  CUDA_CHECK(cudaMalloc(&d_full_attention_out, sizeof(float) * sequence_length * head_dim));
  CUDA_CHECK(cudaMemcpy(d_q, host_q.data(), sizeof(float) * host_q.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_k, host_k.data(), sizeof(float) * host_k.size(), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_v, host_v.data(), sizeof(float) * host_v.size(), cudaMemcpyHostToDevice));

  dim3 threads(128);
  dim3 qk_blocks((sequence_length * sequence_length + threads.x - 1) / threads.x);
  dim3 pv_blocks((sequence_length * head_dim + threads.x - 1) / threads.x);
  dim3 full_blocks((sequence_length * head_dim + threads.x - 1) / threads.x);
  double attention_matmul_flops =
      2.0 * static_cast<double>(sequence_length) * sequence_length * head_dim;
  double attention_matrix_bytes =
      sizeof(float) * static_cast<double>(sequence_length * sequence_length);
  double attention_vector_bytes =
      sizeof(float) * static_cast<double>(sequence_length * head_dim);

  bool attention_correct = true;
  if (include_components) {
    auto qk_times = time_repeated(config.reps, [&]() {
      attention_qk_component_kernel<<<qk_blocks, threads>>>(d_q, d_k, d_scores, sequence_length,
                                                            head_dim);
    });
    auto max_times = time_repeated(config.reps, [&]() {
      attention_softmax_max_component_kernel<<<sequence_length, threads>>>(d_scores, d_row_max,
                                                                           sequence_length);
    });
    auto exp2_times = time_repeated(config.reps, [&]() {
      attention_softmax_exp2_component_kernel<<<sequence_length, threads>>>(
          d_scores, d_row_max, d_weights, d_row_sum, sequence_length);
    });
    auto pv_times = time_repeated(config.reps, [&]() {
      attention_pv_component_kernel<<<pv_blocks, threads>>>(d_weights, d_row_sum, d_v,
                                                            d_attention_out, sequence_length,
                                                            head_dim);
    });

    std::vector<float> host_attention_out(sequence_length * head_dim);
    CUDA_CHECK(cudaMemcpy(host_attention_out.data(), d_attention_out,
                          sizeof(float) * host_attention_out.size(), cudaMemcpyDeviceToHost));
    attention_correct = finite_sample(host_attention_out);

    for (int rep = 0; rep < config.reps; ++rep) {
      write_workload_record(out, "attention_qk_component", "attention_component", "qk", "fp32",
                            config.arch, rep, qk_times[rep], attention_matmul_flops,
                            attention_vector_bytes * 2.0 + attention_matrix_bytes, 0, 0, 0,
                            sequence_length, head_dim, attention_correct,
                            "Self-contained QK dot-product component; not a FlashAttention kernel");
      write_workload_record(out, "attention_softmax_max_component", "attention_component",
                            "softmax_max", "fp32", config.arch, rep, max_times[rep], 0.0,
                            attention_matrix_bytes, 0, 0, 0, sequence_length, head_dim,
                            attention_correct, "Row-wise max reduction component");
      write_workload_record(out, "attention_softmax_exp2_component", "attention_component",
                            "softmax_exp2_sum", "fp32", config.arch, rep, exp2_times[rep], 0.0,
                            attention_matrix_bytes * 2.0, 0, 0, 0, sequence_length, head_dim,
                            attention_correct, "Row-wise exp2 and sum reduction component");
      write_workload_record(out, "attention_pv_component", "attention_component", "pv", "fp32",
                            config.arch, rep, pv_times[rep], attention_matmul_flops,
                            attention_matrix_bytes + attention_vector_bytes * 2.0, 0, 0, 0,
                            sequence_length, head_dim, attention_correct,
                            "Self-contained PV weighted-sum component; not a FlashAttention kernel");
    }
  }

  auto full_times = time_repeated(config.reps, [&]() {
    attention_full_fp32_kernel<<<full_blocks, threads>>>(d_q, d_k, d_v, d_full_attention_out,
                                                        sequence_length, head_dim);
  });
  std::vector<float> host_full_attention_out(sequence_length * head_dim);
  CUDA_CHECK(cudaMemcpy(host_full_attention_out.data(), d_full_attention_out,
                        sizeof(float) * host_full_attention_out.size(), cudaMemcpyDeviceToHost));
  bool full_attention_correct = finite_sample(host_full_attention_out);
  double full_attention_flops =
      static_cast<double>(sequence_length) * head_dim * sequence_length *
      (4.0 * static_cast<double>(head_dim) + 3.0);
  double full_attention_bytes =
      sizeof(float) * static_cast<double>(sequence_length * head_dim * 3 +
                                          sequence_length * head_dim);
  std::string full_case = "attention_full_fp32_s" + std::to_string(sequence_length) + "_d" +
                          std::to_string(head_dim);
  if (sequence_length == 32 && head_dim == 32) {
    full_case = "attention_full_fp32_s32_d32";
  } else if (sequence_length == 64 && head_dim == 64) {
    full_case = "attention_full_fp32_s64_d64";
  }
  for (int rep = 0; rep < config.reps; ++rep) {
    write_workload_record(
        out, full_case, "attention_full", "full_attention", "fp32", config.arch, rep,
        full_times[rep], full_attention_flops, full_attention_bytes, 0, 0, 0, sequence_length,
        head_dim, full_attention_correct,
        "Self-contained naive full attention kernel; recomputes QK inside one bounded kernel");
  }

  CUDA_CHECK(cudaFree(d_q));
  CUDA_CHECK(cudaFree(d_k));
  CUDA_CHECK(cudaFree(d_v));
  if (include_components) {
    CUDA_CHECK(cudaFree(d_scores));
    CUDA_CHECK(cudaFree(d_row_max));
    CUDA_CHECK(cudaFree(d_weights));
    CUDA_CHECK(cudaFree(d_row_sum));
    CUDA_CHECK(cudaFree(d_attention_out));
  }
  CUDA_CHECK(cudaFree(d_full_attention_out));
  return attention_correct && full_attention_correct;
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  cublasHandle_t handle = nullptr;
  CUBLAS_CHECK(cublasCreate(&handle));
  bool all_correct = true;
  all_correct &= run_sgemm_case(
      out, config, handle, 128, 128, 128, "gemm_cublas_sgemm_fp32_128", "fp32",
      CUBLAS_DEFAULT_MATH,
      "cuBLAS Sgemm FP32 baseline; kernel name is resolved from SASS/profiler evidence when available");
  all_correct &= run_sgemm_case(out, config, handle, 256, 256, 256,
                                "gemm_cublas_sgemm_fp32_256", "fp32", CUBLAS_DEFAULT_MATH,
                                "cuBLAS Sgemm FP32 shape-sweep baseline");
  all_correct &= run_sgemm_case(out, config, handle, 128, 128, 128,
                                "gemm_cublas_sgemm_tf32_128", "tf32",
                                CUBLAS_TF32_TENSOR_OP_MATH,
                                "cuBLAS Sgemm with TF32 tensor-op math mode");
  all_correct &= run_gemmex_case(out, config, handle, 128, 128, 128,
                                 "gemm_cublas_gemmex_fp16_128", "fp16", CUDA_R_16F,
                                 __float2half(1.0f),
                                 "cuBLAS GemmEx FP16 inputs with FP32 accumulation");
  all_correct &= run_gemmex_case(out, config, handle, 128, 128, 128,
                                 "gemm_cublas_gemmex_bf16_128", "bf16", CUDA_R_16BF,
                                 __float2bfloat16(1.0f),
                                 "cuBLAS GemmEx BF16 inputs with FP32 accumulation");
  CUBLAS_CHECK(cublasDestroy(handle));

  all_correct &= run_attention_shape(out, config, 32, 32, true);
  all_correct &= run_attention_shape(out, config, 64, 64, false);
  return all_correct ? 0 : 3;
}
