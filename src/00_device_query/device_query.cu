#include <cuda_runtime.h>

#include <fstream>
#include <iostream>
#include <string>

#include "bench_config.hpp"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

int device_attribute_or_zero(int device, cudaDeviceAttr attr) {
  int value = 0;
  cudaError_t status = cudaDeviceGetAttribute(&value, attr, device);
  if (status != cudaSuccess) {
    return 0;
  }
  return value;
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  out << "{"
      << "\"case\":\"device_query\","
      << "\"device_count\":" << count << ","
      << "\"driver_version\":" << thor::cuda_driver_version() << ","
      << "\"runtime_version\":" << thor::cuda_runtime_version() << ","
      << "\"devices\":[";

  for (int i = 0; i < count; ++i) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
    int clock_rate = device_attribute_or_zero(i, cudaDevAttrClockRate);
    int memory_clock_rate = device_attribute_or_zero(i, cudaDevAttrMemoryClockRate);
    if (i > 0) {
      out << ",";
    }
    out << "{"
        << "\"ordinal\":" << i << ","
        << "\"name\":\"" << thor::json_escape(prop.name) << "\","
        << "\"major\":" << prop.major << ","
        << "\"minor\":" << prop.minor << ","
        << "\"compute_capability\":\"" << prop.major << "." << prop.minor << "\","
        << "\"multiProcessorCount\":" << prop.multiProcessorCount << ","
        << "\"clockRate\":" << clock_rate << ","
        << "\"memoryClockRate\":" << memory_clock_rate << ","
        << "\"memoryBusWidth\":" << prop.memoryBusWidth << ","
        << "\"totalGlobalMem\":" << static_cast<unsigned long long>(prop.totalGlobalMem) << ","
        << "\"l2CacheSize\":" << prop.l2CacheSize << ","
        << "\"sharedMemPerMultiprocessor\":" << static_cast<unsigned long long>(prop.sharedMemPerMultiprocessor) << ","
        << "\"sharedMemPerBlock\":" << static_cast<unsigned long long>(prop.sharedMemPerBlock) << ","
        << "\"sharedMemPerBlockOptin\":" << static_cast<unsigned long long>(prop.sharedMemPerBlockOptin) << ","
        << "\"regsPerBlock\":" << prop.regsPerBlock << ","
        << "\"regsPerMultiprocessor\":" << prop.regsPerMultiprocessor << ","
        << "\"warpSize\":" << prop.warpSize << ","
        << "\"maxThreadsPerMultiProcessor\":" << prop.maxThreadsPerMultiProcessor << ","
        << "\"cooperativeLaunch\":" << (prop.cooperativeLaunch ? "true" : "false") << ","
        << "\"concurrentManagedAccess\":" << (prop.concurrentManagedAccess ? "true" : "false") << ","
        << "\"pageableMemoryAccessUsesHostPageTables\":"
        << (prop.pageableMemoryAccessUsesHostPageTables ? "true" : "false")
        << "}";
  }

  out << "]}\n";
  return 0;
}
