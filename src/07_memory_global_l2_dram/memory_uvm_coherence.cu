#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kBlocks = 128;
constexpr size_t kSizeBytes = 1024 * 1024;
constexpr size_t kElements = kSizeBytes / sizeof(float);
constexpr int kIterations = 1;

using Clock = std::chrono::steady_clock;

__global__ __launch_bounds__(kThreadsPerBlock, 2) void init_device_kernel(float* data, size_t n) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  for (size_t i = tid; i < n; i += stride) {
    data[i] = 1.0f + static_cast<float>(i & 255U) * 0.001f;
  }
}

__global__ __launch_bounds__(kThreadsPerBlock, 2) void gpu_read_kernel(const float* data,
                                                                       float* sink,
                                                                       size_t n,
                                                                       int iterations) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  float accum = 0.0f;
  for (int iter = 0; iter < iterations; ++iter) {
    for (size_t i = tid; i < n; i += stride) {
      accum += data[i];
    }
  }
  if (tid < 1024) {
    sink[tid] = accum;
  }
}

double milliseconds_since(Clock::time_point start, Clock::time_point stop) {
  return std::chrono::duration<double, std::milli>(stop - start).count();
}

double fill_host_buffer(float* data, size_t n, int rep) {
  auto start = Clock::now();
  for (size_t i = 0; i < n; ++i) {
    data[i] = 1.0f + static_cast<float>((i + static_cast<size_t>(rep)) & 255U) * 0.001f;
  }
  auto stop = Clock::now();
  return milliseconds_since(start, stop);
}

void json_number_or_null(std::ostream& out, const char* name, double value) {
  out << "\"" << name << "\":";
  if (std::isfinite(value)) {
    out << value;
  } else {
    out << "null";
  }
}

void write_uvm_record(std::ostream& out, const std::string& case_name,
                      const std::string& allocation_type, const std::string& access_pattern,
                      const std::string& support_status, const thor::BenchConfig& config,
                      int rep, int concurrent_managed_access,
                      int pageable_memory_access_uses_host_page_tables, double cpu_write_ms,
                      double gpu_elapsed_ms, const std::vector<std::string>& notes) {
  const double roundtrip_ms =
      std::isfinite(cpu_write_ms) && std::isfinite(gpu_elapsed_ms) ? cpu_write_ms + gpu_elapsed_ms
                                                                   : gpu_elapsed_ms;
  const double gbps =
      std::isfinite(gpu_elapsed_ms) && gpu_elapsed_ms > 0.0
          ? static_cast<double>(kSizeBytes) * static_cast<double>(kIterations) /
                (gpu_elapsed_ms * 1.0e6)
          : NAN;

  out << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"memory\","
      << "\"method\":\"uvm_coherence\","
      << "\"allocation_type\":\"" << thor::json_escape(allocation_type) << "\","
      << "\"access_pattern\":\"" << thor::json_escape(access_pattern) << "\","
      << "\"support_status\":\"" << thor::json_escape(support_status) << "\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"size_bytes\":" << kSizeBytes << ","
      << "\"iterations\":" << kIterations << ","
      << "\"blocks\":" << kBlocks << ","
      << "\"threads_per_block\":" << kThreadsPerBlock << ","
      << "\"concurrent_managed_access\":" << concurrent_managed_access << ","
      << "\"pageable_memory_access_uses_host_page_tables\":"
      << pageable_memory_access_uses_host_page_tables << ",";
  json_number_or_null(out, "cpu_write_ms", cpu_write_ms);
  out << ",";
  json_number_or_null(out, "gpu_elapsed_ms", gpu_elapsed_ms);
  out << ",";
  json_number_or_null(out, "roundtrip_ms", roundtrip_ms);
  out << ",";
  json_number_or_null(out, "gbps", gbps);
  out << ",\"valid_sass\":false,\"notes\":[";
  for (size_t i = 0; i < notes.size(); ++i) {
    if (i) {
      out << ",";
    }
    out << "\"" << thor::json_escape(notes[i]) << "\"";
  }
  out << "]}\n";
}

bool time_gpu_read(const float* ptr, float* sink, float* elapsed_ms_out) {
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaError_t status = cudaEventCreate(&start);
  if (status != cudaSuccess) {
    return false;
  }
  status = cudaEventCreate(&stop);
  if (status != cudaSuccess) {
    cudaEventDestroy(start);
    return false;
  }

  status = cudaEventRecord(start);
  if (status == cudaSuccess) {
    gpu_read_kernel<<<kBlocks, kThreadsPerBlock>>>(ptr, sink, kElements, kIterations);
    status = cudaGetLastError();
  }
  if (status == cudaSuccess) {
    status = cudaEventRecord(stop);
  }
  if (status == cudaSuccess) {
    status = cudaEventSynchronize(stop);
  }
  if (status == cudaSuccess) {
    status = cudaEventElapsedTime(elapsed_ms_out, start, stop);
  }

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return status == cudaSuccess;
}

void write_unsupported(std::ostream& out, const std::string& case_name,
                       const std::string& allocation_type, const std::string& access_pattern,
                       const thor::BenchConfig& config, int concurrent_managed_access,
                       int pageable_memory_access_uses_host_page_tables,
                       const std::string& note) {
  write_uvm_record(out, case_name, allocation_type, access_pattern, "unsupported", config, 0,
                   concurrent_managed_access, pageable_memory_access_uses_host_page_tables, NAN,
                   NAN, {note});
}

void run_device_case(std::ostream& out, const thor::BenchConfig& config, float* d_data,
                     float* d_sink, int concurrent_managed_access,
                     int pageable_memory_access_uses_host_page_tables) {
  for (int rep = 0; rep < config.reps; ++rep) {
    init_device_kernel<<<kBlocks, kThreadsPerBlock>>>(d_data, kElements);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    float gpu_ms = NAN;
    const bool ok = time_gpu_read(d_data, d_sink, &gpu_ms);
    CUDA_CHECK(cudaDeviceSynchronize());
    write_uvm_record(out, "device_cuda_malloc_gpu_read", "cudaMalloc",
                     "gpu_read_after_gpu_write", ok ? "supported" : "unavailable", config, rep,
                     concurrent_managed_access, pageable_memory_access_uses_host_page_tables, NAN,
                     ok ? static_cast<double>(gpu_ms) : NAN, ok ? std::vector<std::string>{}
                                                                : std::vector<std::string>{"GPU read failed"});
  }
}

void run_managed_case(std::ostream& out, const thor::BenchConfig& config, float* managed,
                      float* d_sink, int concurrent_managed_access,
                      int pageable_memory_access_uses_host_page_tables) {
  std::vector<std::string> notes;
  if (!concurrent_managed_access) {
    notes.push_back("cudaDevAttrConcurrentManagedAccess is 0; rows are still measured but full concurrent access is unavailable");
  }
  for (int rep = 0; rep < config.reps; ++rep) {
    const double cpu_ms = fill_host_buffer(managed, kElements, rep);
    float gpu_ms = NAN;
    const bool ok = time_gpu_read(managed, d_sink, &gpu_ms);
    CUDA_CHECK(cudaDeviceSynchronize());
    write_uvm_record(out, "uvm_managed_gpu_read_after_cpu_write", "cudaMallocManaged",
                     "gpu_read_after_cpu_write", ok ? "supported" : "unavailable", config, rep,
                     concurrent_managed_access, pageable_memory_access_uses_host_page_tables,
                     cpu_ms, ok ? static_cast<double>(gpu_ms) : NAN,
                     ok ? notes : std::vector<std::string>{"managed-memory GPU read failed"});
  }
}

void run_host_pointer_case(std::ostream& out, const std::string& case_name,
                           const std::string& allocation_type, const std::string& access_pattern,
                           float* host, const float* device_ptr, float* d_sink,
                           const thor::BenchConfig& config, int concurrent_managed_access,
                           int pageable_memory_access_uses_host_page_tables,
                           const std::vector<std::string>& notes) {
  for (int rep = 0; rep < config.reps; ++rep) {
    const double cpu_ms = fill_host_buffer(host, kElements, rep);
    float gpu_ms = NAN;
    const bool ok = time_gpu_read(device_ptr, d_sink, &gpu_ms);
    cudaError_t sync_status = cudaDeviceSynchronize();
    const bool success = ok && sync_status == cudaSuccess;
    write_uvm_record(out, case_name, allocation_type, access_pattern,
                     success ? "supported" : "unavailable", config, rep,
                     concurrent_managed_access, pageable_memory_access_uses_host_page_tables,
                     cpu_ms, success ? static_cast<double>(gpu_ms) : NAN,
                     success ? notes : std::vector<std::string>{"host-pointer GPU read failed"});
    if (!success) {
      return;
    }
  }
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  cudaError_t flag_status = cudaSetDeviceFlags(cudaDeviceMapHost);
  if (flag_status != cudaSuccess) {
    cudaGetLastError();
  }

  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  int concurrent_managed_access = 0;
  int pageable_memory_access_uses_host_page_tables = 0;
  cudaDeviceGetAttribute(&concurrent_managed_access, cudaDevAttrConcurrentManagedAccess, device);
  cudaDeviceGetAttribute(&pageable_memory_access_uses_host_page_tables,
                         cudaDevAttrPageableMemoryAccessUsesHostPageTables, device);

  float* d_data = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_data, kSizeBytes));
  CUDA_CHECK(cudaMalloc(&d_sink, 1024 * sizeof(float)));
  run_device_case(out, config, d_data, d_sink, concurrent_managed_access,
                  pageable_memory_access_uses_host_page_tables);

  float* managed = nullptr;
  cudaError_t managed_status = cudaMallocManaged(&managed, kSizeBytes);
  if (managed_status == cudaSuccess) {
    run_managed_case(out, config, managed, d_sink, concurrent_managed_access,
                     pageable_memory_access_uses_host_page_tables);
    CUDA_CHECK(cudaFree(managed));
  } else {
    write_unsupported(out, "uvm_managed_gpu_read_after_cpu_write", "cudaMallocManaged",
                      "gpu_read_after_cpu_write", config, concurrent_managed_access,
                      pageable_memory_access_uses_host_page_tables,
                      "cudaMallocManaged allocation failed");
  }

  float* pinned_host = nullptr;
  cudaError_t pinned_status = cudaHostAlloc(&pinned_host, kSizeBytes, cudaHostAllocMapped);
  if (pinned_status == cudaSuccess) {
    float* pinned_device = nullptr;
    cudaError_t pointer_status = cudaHostGetDevicePointer(&pinned_device, pinned_host, 0);
    if (pointer_status == cudaSuccess) {
      run_host_pointer_case(out, "host_pinned_gpu_read", "cudaHostAllocMapped",
                            "gpu_read_after_cpu_write", pinned_host, pinned_device, d_sink, config,
                            concurrent_managed_access,
                            pageable_memory_access_uses_host_page_tables, {});
    } else {
      write_unsupported(out, "host_pinned_gpu_read", "cudaHostAllocMapped",
                        "gpu_read_after_cpu_write", config, concurrent_managed_access,
                        pageable_memory_access_uses_host_page_tables,
                        "cudaHostGetDevicePointer failed for mapped pinned memory");
    }
    CUDA_CHECK(cudaFreeHost(pinned_host));
  } else {
    write_unsupported(out, "host_pinned_gpu_read", "cudaHostAllocMapped",
                      "gpu_read_after_cpu_write", config, concurrent_managed_access,
                      pageable_memory_access_uses_host_page_tables,
                      "cudaHostAllocMapped allocation failed");
  }

  if (pageable_memory_access_uses_host_page_tables) {
    float* pageable = static_cast<float*>(std::malloc(kSizeBytes));
    if (pageable) {
      run_host_pointer_case(out, "pageable_host_gpu_read_probe", "malloc",
                            "gpu_read_after_cpu_write", pageable, pageable, d_sink, config,
                            concurrent_managed_access,
                            pageable_memory_access_uses_host_page_tables,
                            {"pageable host pointer measured because CUDA reports host page-table access support"});
      std::free(pageable);
    } else {
      write_unsupported(out, "pageable_host_gpu_read_probe", "malloc",
                        "gpu_read_after_cpu_write", config, concurrent_managed_access,
                        pageable_memory_access_uses_host_page_tables, "malloc failed");
    }

    void* mapped = mmap(nullptr, kSizeBytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS,
                        -1, 0);
    if (mapped != MAP_FAILED) {
      run_host_pointer_case(out, "mmap_pageable_gpu_read_probe", "mmap",
                            "gpu_read_after_cpu_write", static_cast<float*>(mapped),
                            static_cast<float*>(mapped), d_sink, config, concurrent_managed_access,
                            pageable_memory_access_uses_host_page_tables,
                            {"mmap host pointer measured because CUDA reports host page-table access support"});
      munmap(mapped, kSizeBytes);
    } else {
      write_unsupported(out, "mmap_pageable_gpu_read_probe", "mmap",
                        "gpu_read_after_cpu_write", config, concurrent_managed_access,
                        pageable_memory_access_uses_host_page_tables, "mmap failed");
    }
  } else {
    write_unsupported(out, "pageable_host_gpu_read_probe", "malloc", "gpu_read_after_cpu_write",
                      config, concurrent_managed_access,
                      pageable_memory_access_uses_host_page_tables,
                      "cudaDevAttrPageableMemoryAccessUsesHostPageTables is 0");
    write_unsupported(out, "mmap_pageable_gpu_read_probe", "mmap", "gpu_read_after_cpu_write",
                      config, concurrent_managed_access,
                      pageable_memory_access_uses_host_page_tables,
                      "cudaDevAttrPageableMemoryAccessUsesHostPageTables is 0");
  }

  cudaFree(d_data);
  cudaFree(d_sink);
  return 0;
}
