#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "ptx_sreg.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 128;
constexpr int kScratchElements = 1 << 20;
constexpr unsigned int kInvalidSmid = 0xffffffffU;
constexpr const char* kWorkloadClassCaseNames[] = {
    "power_workload_class_alu",
    "power_workload_class_sfu",
    "power_workload_class_ldst",
    "power_workload_class_shared",
    "power_workload_class_tensor",
    "power_workload_class_mixed",
};

enum class WorkloadClass {
  kAlu,
  kSfu,
  kLdst,
  kShared,
  kTensor,
  kMixed,
};

struct PowerArgs {
  std::string workload_class;
  std::string blocks;
  std::string method;
  std::string case_name;
  int duration_ms = 0;
};

__device__ __forceinline__ void record_smid(unsigned int* smids) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_alu_kernel(
    unsigned int* smids, float* scratch, int iterations) {
  record_smid(smids);
  unsigned int x = static_cast<unsigned int>(threadIdx.x + blockIdx.x * 17U + 1U);
  for (int i = 0; i < iterations; ++i) {
    asm volatile("add.u32 %0, %0, 17;" : "+r"(x));
    asm volatile("mad.lo.u32 %0, %0, 33, 7;" : "+r"(x));
  }
  if (threadIdx.x == 0) {
    scratch[blockIdx.x] = static_cast<float>(x);
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_sfu_kernel(
    unsigned int* smids, float* scratch, int iterations) {
  record_smid(smids);
  float x = 0.125f * static_cast<float>((threadIdx.x & 7) + 1);
  for (int i = 0; i < iterations; ++i) {
    asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(x));
    x = fmaf(x, 0.125f, 0.25f);
  }
  if (threadIdx.x == 0) {
    scratch[blockIdx.x] = x;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_ldst_kernel(
    unsigned int* smids, float* scratch, int n, int iterations) {
  record_smid(smids);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  float value = static_cast<float>((tid & 31) + 1);
  for (int iter = 0; iter < iterations; ++iter) {
    for (int i = tid; i < n; i += stride) {
      float x = scratch[i];
      scratch[i] = x + value;
      value += x * 0.0001f;
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_shared_kernel(
    unsigned int* smids, float* scratch, int iterations) {
  __shared__ float tile[kThreadsPerBlock];
  record_smid(smids);
  int lane = threadIdx.x;
  float x = static_cast<float>(lane + 1);
  tile[lane] = x;
  __syncthreads();
  for (int i = 0; i < iterations; ++i) {
    int idx = (lane + i) & (kThreadsPerBlock - 1);
    x = fmaf(tile[idx], 1.0001f, x);
    tile[lane] = x;
  }
  if (threadIdx.x == 0) {
    scratch[blockIdx.x] = x;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_mixed_kernel(
    unsigned int* smids, float* scratch, int n, int iterations) {
  record_smid(smids);
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;
  float x = static_cast<float>((threadIdx.x & 15) + 1);
  unsigned int y = static_cast<unsigned int>(tid + 3);
  for (int iter = 0; iter < iterations; ++iter) {
    for (int i = tid; i < n; i += stride) {
      asm volatile("mad.lo.u32 %0, %0, 17, 5;" : "+r"(y));
      x = fmaf(x, 1.0001f, scratch[i]);
      scratch[i] = x + static_cast<float>(y & 255U);
    }
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void power_tensor_kernel(
    unsigned int* smids, float* scratch, int iterations) {
  record_smid(smids);
  if (threadIdx.x >= 32) {
    return;
  }

  nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::row_major>
      a;
  nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major>
      b;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c;

  nvcuda::wmma::fill_fragment(a, __float2half(1.0f));
  nvcuda::wmma::fill_fragment(b, __float2half(1.0f));
  nvcuda::wmma::fill_fragment(c, 0.0f);
  for (int i = 0; i < iterations; ++i) {
    nvcuda::wmma::mma_sync(c, a, b, c);
  }
  nvcuda::wmma::store_matrix_sync(&scratch[blockIdx.x * 256], c, 16,
                                  nvcuda::wmma::mem_row_major);
}

PowerArgs parse_power_args(int argc, char** argv) {
  PowerArgs args;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--workload-class" && i + 1 < argc) {
      args.workload_class = argv[++i];
    } else if (arg == "--blocks" && i + 1 < argc) {
      args.blocks = argv[++i];
    } else if (arg == "--duration-ms" && i + 1 < argc) {
      args.duration_ms = std::max(0, std::atoi(argv[++i]));
    } else if (arg == "--method" && i + 1 < argc) {
      args.method = argv[++i];
    } else if (arg == "--case-name" && i + 1 < argc) {
      args.case_name = argv[++i];
    }
  }
  return args;
}

int resolve_blocks(const std::string& value, int device_sm_count) {
  if (value == "all") {
    return std::max(1, device_sm_count);
  }
  if (value == "half") {
    return std::max(1, device_sm_count / 2);
  }
  if (value.empty()) {
    return std::max(1, device_sm_count);
  }
  return std::max(1, std::atoi(value.c_str()));
}

WorkloadClass parse_workload_class(const std::string& value) {
  if (value == "sfu") {
    return WorkloadClass::kSfu;
  }
  if (value == "ldst") {
    return WorkloadClass::kLdst;
  }
  if (value == "shared") {
    return WorkloadClass::kShared;
  }
  if (value == "tensor") {
    return WorkloadClass::kTensor;
  }
  if (value == "mixed") {
    return WorkloadClass::kMixed;
  }
  return WorkloadClass::kAlu;
}

std::string workload_class_name(WorkloadClass workload) {
  switch (workload) {
    case WorkloadClass::kSfu:
      return "sfu";
    case WorkloadClass::kLdst:
      return "ldst";
    case WorkloadClass::kShared:
      return "shared";
    case WorkloadClass::kTensor:
      return "tensor";
    case WorkloadClass::kMixed:
      return "mixed";
    case WorkloadClass::kAlu:
    default:
      return "alu";
  }
}

void launch_workload(WorkloadClass workload, int blocks, unsigned int* d_smids, float* d_scratch,
                     int scratch_elements, int iterations) {
  switch (workload) {
    case WorkloadClass::kSfu:
      power_sfu_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch, iterations);
      break;
    case WorkloadClass::kLdst:
      power_ldst_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch, scratch_elements,
                                                       std::max(1, iterations / 32));
      break;
    case WorkloadClass::kShared:
      power_shared_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch, iterations);
      break;
    case WorkloadClass::kTensor:
      power_tensor_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch,
                                                        std::max(1, iterations / 256));
      break;
    case WorkloadClass::kMixed:
      power_mixed_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch, scratch_elements,
                                                        std::max(1, iterations / 64));
      break;
    case WorkloadClass::kAlu:
    default:
      power_alu_kernel<<<blocks, kThreadsPerBlock>>>(d_smids, d_scratch, iterations);
      break;
  }
}

int count_unique_sms(const std::vector<unsigned int>& smids) {
  std::set<unsigned int> unique_sms;
  for (unsigned int smid : smids) {
    if (smid != kInvalidSmid) {
      unique_sms.insert(smid);
    }
  }
  return static_cast<int>(unique_sms.size());
}

void write_power_record(std::ostream& out, const thor::BenchConfig& config,
                        const std::string& case_name, const std::string& method,
                        const std::string& workload_class, int rep, int blocks,
                        int device_sm_count, int active_sm_count, int kernel_launches,
                        int iterations, float elapsed_ms, bool valid) {
  out << "{"
      << "\"suite\":\"power\","
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"method\":\"" << thor::json_escape(method) << "\","
      << "\"workload_class\":\"" << thor::json_escape(workload_class) << "\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"blocks\":" << blocks << ","
      << "\"threads_per_block\":" << kThreadsPerBlock << ","
      << "\"payload_iterations\":" << iterations << ","
      << "\"device_sm_count\":" << device_sm_count << ","
      << "\"active_sm_count\":" << active_sm_count << ","
      << "\"kernel_launches\":" << kernel_launches << ","
      << "\"elapsed_ms\":" << elapsed_ms << ","
      << "\"valid\":" << (valid ? "true" : "false") << ","
      << "\"notes\":[\"bounded power probe; combine with tegrastats thermal guard rows\"]"
      << "}\n";
}

void run_case(std::ostream& out, const thor::BenchConfig& config, const std::string& case_name,
              const std::string& method, WorkloadClass workload, int blocks, int device_sm_count,
              int duration_ms, unsigned int* d_smids, float* d_scratch, int scratch_elements) {
  cudaEvent_t start;
  cudaEvent_t stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  std::vector<unsigned int> smids(static_cast<size_t>(blocks));
  const std::string workload_name = workload_class_name(workload);
  const int iterations = std::max(1, config.payload_instructions);

  for (int rep = 0; rep < config.reps; ++rep) {
    CUDA_CHECK(cudaMemset(d_smids, 0xff, sizeof(unsigned int) * static_cast<size_t>(blocks)));
    int launches = 0;
    auto host_start = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaEventRecord(start));
    do {
      launch_workload(workload, blocks, d_smids, d_scratch, scratch_elements, iterations);
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaDeviceSynchronize());
      ++launches;
      if (duration_ms <= 0) {
        break;
      }
      auto now = std::chrono::steady_clock::now();
      auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(now - host_start).count();
      if (elapsed >= duration_ms) {
        break;
      }
    } while (true);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaMemcpy(smids.data(), d_smids, sizeof(unsigned int) * static_cast<size_t>(blocks),
                          cudaMemcpyDeviceToHost));
    int active_sm_count = count_unique_sms(smids);
    write_power_record(out, config, case_name, method, workload_name, rep, blocks, device_sm_count,
                       active_sm_count, launches, iterations, elapsed_ms, active_sm_count > 0);
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  PowerArgs power_args = parse_power_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, 0));
  int device_sm_count = std::max(1, props.multiProcessorCount);
  int max_blocks = std::max(device_sm_count, resolve_blocks(power_args.blocks, device_sm_count));
  int scratch_elements = std::max(kScratchElements, max_blocks * 256);

  unsigned int* d_smids = nullptr;
  float* d_scratch = nullptr;
  CUDA_CHECK(cudaMalloc(&d_smids, sizeof(unsigned int) * static_cast<size_t>(max_blocks)));
  CUDA_CHECK(cudaMalloc(&d_scratch, sizeof(float) * static_cast<size_t>(scratch_elements)));
  CUDA_CHECK(cudaMemset(d_scratch, 0, sizeof(float) * static_cast<size_t>(scratch_elements)));

  if (!power_args.workload_class.empty()) {
    WorkloadClass workload = parse_workload_class(power_args.workload_class);
    int blocks = resolve_blocks(power_args.blocks, device_sm_count);
    std::string method = power_args.method.empty() ? "workload_class_probe" : power_args.method;
    std::string case_name =
        power_args.case_name.empty() ? ("power_workload_class_" + workload_class_name(workload))
                                     : power_args.case_name;
    run_case(out, config, case_name, method, workload, blocks, device_sm_count,
             power_args.duration_ms, d_smids, d_scratch, scratch_elements);
  } else {
    int half_blocks = std::max(1, device_sm_count / 2);
    int all_blocks = device_sm_count;
    run_case(out, config, "power_active_sm_alu_blocks_1", "active_sm_scaling",
             WorkloadClass::kAlu, 1, device_sm_count, 0, d_smids, d_scratch, scratch_elements);
    run_case(out, config, "power_active_sm_alu_blocks_half", "active_sm_scaling",
             WorkloadClass::kAlu, half_blocks, device_sm_count, 0, d_smids, d_scratch,
             scratch_elements);
    run_case(out, config, "power_active_sm_alu_blocks_all", "active_sm_scaling",
             WorkloadClass::kAlu, all_blocks, device_sm_count, 0, d_smids, d_scratch,
             scratch_elements);

    std::vector<WorkloadClass> workloads = {WorkloadClass::kAlu, WorkloadClass::kSfu,
                                            WorkloadClass::kLdst, WorkloadClass::kShared,
                                            WorkloadClass::kTensor, WorkloadClass::kMixed};
    for (size_t i = 0; i < workloads.size(); ++i) {
      run_case(out, config, kWorkloadClassCaseNames[i], "workload_class_probe", workloads[i],
               all_blocks, device_sm_count, 0, d_smids, d_scratch, scratch_elements);
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFree(d_smids));
  CUDA_CHECK(cudaFree(d_scratch));
  return 0;
}
