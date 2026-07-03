#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kThreadsPerBlock = 256;
constexpr int kBlocks = 256;
constexpr size_t kKiB = 1024;
constexpr size_t kMiB = 1024 * kKiB;
constexpr size_t kDefaultMaxMiB = 2048;

__global__ __launch_bounds__(kThreadsPerBlock, 2) void touch_pages_kernel(
    const unsigned char* data, size_t page_count, unsigned long long* sink) {
  size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  unsigned long long accum = 0;
  for (size_t page = tid; page < page_count; page += stride) {
    accum += static_cast<unsigned long long>(data[page * 4096]);
  }
  if (accum != 0) {
    atomicAdd(sink, accum);
  }
}

size_t host_available_bytes() {
  long pages = sysconf(_SC_AVPHYS_PAGES);
  long page_size = sysconf(_SC_PAGESIZE);
  if (pages <= 0 || page_size <= 0) {
    return 0;
  }
  return static_cast<size_t>(pages) * static_cast<size_t>(page_size);
}

size_t env_capacity_cap_bytes(std::string* source) {
  const char* value = std::getenv("THOR_MEMORY_CAPACITY_MAX_MB");
  if (value == nullptr || value[0] == '\0') {
    *source = "default_2048mb_safety_cap";
    return kDefaultMaxMiB * kMiB;
  }
  char* end = nullptr;
  unsigned long long mib = std::strtoull(value, &end, 10);
  if (end == value || mib == 0) {
    *source = "invalid_THOR_MEMORY_CAPACITY_MAX_MB_default_2048mb";
    return kDefaultMaxMiB * kMiB;
  }
  *source = "THOR_MEMORY_CAPACITY_MAX_MB";
  return static_cast<size_t>(mib) * kMiB;
}

std::string size_case_name(size_t bytes) {
  if (bytes % kMiB == 0) {
    return "memory_capacity_touch_" + std::to_string(bytes / kMiB) + "mb";
  }
  if (bytes % kKiB == 0) {
    return "memory_capacity_touch_" + std::to_string(bytes / kKiB) + "kb";
  }
  return "memory_capacity_touch_" + std::to_string(bytes) + "b";
}

void write_capacity_record(std::ostream& out, const std::string& case_name,
                           const std::string& status, const thor::BenchConfig& config, int rep,
                           size_t size_bytes, size_t safe_limit_bytes, size_t gpu_free_bytes,
                           size_t gpu_total_bytes, size_t host_available, const std::string& cap_source,
                           double elapsed_ms, double gbps, const std::string& reason,
                           const std::vector<std::string>& notes) {
  out << "{"
      << "\"case\":\"" << thor::json_escape(case_name) << "\","
      << "\"suite\":\"memory\","
      << "\"method\":\"capacity_sweep\","
      << "\"status\":\"" << thor::json_escape(status) << "\","
      << "\"arch\":\"" << thor::json_escape(config.arch) << "\","
      << "\"repetition\":" << rep << ","
      << "\"size_bytes\":" << size_bytes << ","
      << "\"safe_limit_bytes\":" << safe_limit_bytes << ","
      << "\"gpu_free_bytes\":" << gpu_free_bytes << ","
      << "\"gpu_total_bytes\":" << gpu_total_bytes << ","
      << "\"host_available_bytes\":" << host_available << ","
      << "\"safety_cap_source\":\"" << thor::json_escape(cap_source) << "\",";
  out << "\"elapsed_ms\":";
  if (std::isfinite(elapsed_ms)) {
    out << elapsed_ms;
  } else {
    out << "null";
  }
  out << ",\"gbps\":";
  if (std::isfinite(gbps)) {
    out << gbps;
  } else {
    out << "null";
  }
  out << ",\"reason\":\"" << thor::json_escape(reason) << "\","
      << "\"valid_sass\":false,"
      << "\"notes\":[";
  for (size_t i = 0; i < notes.size(); ++i) {
    if (i) {
      out << ",";
    }
    out << "\"" << thor::json_escape(notes[i]) << "\"";
  }
  out << "]}\n";
}

void run_capacity_touch(std::ostream& out, const thor::BenchConfig& config, size_t size_bytes,
                        size_t safe_limit_bytes, size_t gpu_free_bytes, size_t gpu_total_bytes,
                        size_t host_available, const std::string& cap_source) {
  unsigned char* data = nullptr;
  unsigned long long* sink = nullptr;
  cudaError_t status = cudaMalloc(&data, size_bytes);
  if (status != cudaSuccess) {
    write_capacity_record(out, size_case_name(size_bytes), "allocation_failed", config, 0,
                          size_bytes, safe_limit_bytes, gpu_free_bytes, gpu_total_bytes,
                          host_available, cap_source, NAN, NAN, cudaGetErrorString(status),
                          {"cudaMalloc failed inside the configured safe capacity limit"});
    cudaGetLastError();
    return;
  }
  CUDA_CHECK(cudaMalloc(&sink, sizeof(unsigned long long)));

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));

  int samples = std::min(config.reps, 3);
  size_t page_count = std::max<size_t>(1, size_bytes / 4096);
  for (int rep = 0; rep < samples; ++rep) {
    CUDA_CHECK(cudaMemset(sink, 0, sizeof(unsigned long long)));
    CUDA_CHECK(cudaEventRecord(start));
    CUDA_CHECK(cudaMemset(data, 0xA5, size_bytes));
    touch_pages_kernel<<<kBlocks, kThreadsPerBlock>>>(data, page_count, sink);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    double gbps = elapsed_ms > 0.0f ? static_cast<double>(size_bytes) / (elapsed_ms * 1.0e6) : NAN;
    write_capacity_record(out, size_case_name(size_bytes), "measured", config, rep, size_bytes,
                          safe_limit_bytes, gpu_free_bytes, gpu_total_bytes, host_available,
                          cap_source, elapsed_ms, gbps, "", {});
  }

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(sink));
  CUDA_CHECK(cudaFree(data));
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  size_t gpu_free = 0;
  size_t gpu_total = 0;
  CUDA_CHECK(cudaMemGetInfo(&gpu_free, &gpu_total));
  const size_t host_available = host_available_bytes();
  std::string cap_source;
  const size_t configured_cap = env_capacity_cap_bytes(&cap_source);
  size_t safe_limit = std::min(configured_cap, gpu_free / 4);
  if (host_available > 0) {
    safe_limit = std::min(safe_limit, host_available / 2);
  }
  safe_limit = std::max<size_t>(safe_limit, 4 * kKiB);

  const std::vector<size_t> candidate_sizes = {
      4 * kKiB, 1 * kMiB, 64 * kMiB, 256 * kMiB, 1024 * kMiB,
      2048ULL * kMiB, 4096ULL * kMiB, 8192ULL * kMiB, 16384ULL * kMiB,
  };

  bool emitted_skip = false;
  for (size_t size_bytes : candidate_sizes) {
    if (size_bytes <= safe_limit && size_bytes < gpu_free) {
      run_capacity_touch(out, config, size_bytes, safe_limit, gpu_free, gpu_total, host_available,
                         cap_source);
    } else if (!emitted_skip && size_bytes <= gpu_total) {
      write_capacity_record(
          out, size_case_name(size_bytes), "skipped_safety_cap", config, 0, size_bytes,
          safe_limit, gpu_free, gpu_total, host_available, cap_source, NAN, NAN,
          "size exceeds configured safe capacity limit",
          {"Set THOR_MEMORY_CAPACITY_MAX_MB to a larger value for an explicit larger sweep."});
      emitted_skip = true;
    }
  }

  CUDA_CHECK(cudaDeviceSynchronize());
  return 0;
}
