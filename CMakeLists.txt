cmake_minimum_required(VERSION 3.24)
set(CMAKE_CUDA_ARCHITECTURES OFF)
project(thor_sm110_microbench LANGUAGES CXX CUDA)
find_package(CUDAToolkit REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/DetectCudaArch.cmake)

set(THOR_ARCH "sm_110" CACHE STRING "CUDA architecture to build: sm_110 or sm_110a")
set_property(CACHE THOR_ARCH PROPERTY STRINGS sm_110 sm_110a)

probe_cuda_arch("compute_110" "sm_110" THOR_HAS_SM110)
probe_cuda_arch("compute_110a" "sm_110a" THOR_HAS_SM110A)
probe_cuda_arch("compute_110" "compute_110" THOR_HAS_COMPUTE110)
probe_cuda_arch("compute_110a" "compute_110a" THOR_HAS_COMPUTE110A)

if(THOR_ARCH STREQUAL "sm_110a" AND THOR_HAS_SM110A)
  set(THOR_GENCODE_ARCH "compute_110a")
  set(THOR_GENCODE_CODE "sm_110a")
elseif(THOR_HAS_SM110)
  set(THOR_GENCODE_ARCH "compute_110")
  set(THOR_GENCODE_CODE "sm_110")
  if(THOR_ARCH STREQUAL "sm_110a")
    message(WARNING "sm_110a was requested but the probe failed; falling back to sm_110")
  endif()
else()
  set(THOR_GENCODE_ARCH "compute_110")
  set(THOR_GENCODE_CODE "sm_110")
  message(WARNING "sm_110 probe failed during configure; build may fail on this toolchain")
endif()

set(THOR_GENCODE_FLAG "-gencode=arch=${THOR_GENCODE_ARCH},code=${THOR_GENCODE_CODE}")
message(STATUS "THOR_ARCH=${THOR_ARCH}")
message(STATUS "THOR_GENCODE_FLAG=${THOR_GENCODE_FLAG}")
message(STATUS "THOR_HAS_SM110=${THOR_HAS_SM110}")
message(STATUS "THOR_HAS_SM110A=${THOR_HAS_SM110A}")
message(STATUS "THOR_HAS_COMPUTE110=${THOR_HAS_COMPUTE110}")
message(STATUS "THOR_HAS_COMPUTE110A=${THOR_HAS_COMPUTE110A}")

function(add_cuda_benchmark target source)
  set(THOR_KEEP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build/keep/${target}")
  file(MAKE_DIRECTORY "${THOR_KEEP_DIR}")
  add_executable(${target} ${source})
  target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_options(${target} PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
      -O3
      -lineinfo
      --keep
      --keep-dir=${THOR_KEEP_DIR}
      -Xptxas=-v
      ${THOR_GENCODE_FLAG}
    >
  )
  target_compile_features(${target} PRIVATE cxx_std_17)
  set_target_properties(${target} PROPERTIES
    CUDA_ARCHITECTURES OFF
    CUDA_SEPARABLE_COMPILATION OFF
  )
endfunction()

add_cuda_benchmark(device_query src/00_device_query/device_query.cu)
add_cuda_benchmark(timer_calibration src/01_timer_calibration/timer_calibration.cu)
add_cuda_benchmark(instruction_latency src/03_instruction_latency/instruction_latency.cu)
add_cuda_benchmark(instruction_throughput src/04_instruction_throughput/instruction_throughput.cu)
add_cuda_benchmark(issue_pipeline src/05_issue_pipeline/issue_pipeline.cu)
add_cuda_benchmark(pointer_chase src/07_memory_global_l2_dram/pointer_chase.cu)
add_cuda_benchmark(shared_latency src/08_memory_shared_l1/shared_latency.cu)
add_cuda_benchmark(memory_bandwidth src/07_memory_global_l2_dram/memory_bandwidth.cu)
add_cuda_benchmark(memory_cache_ops src/07_memory_global_l2_dram/memory_cache_ops.cu)
add_cuda_benchmark(memory_uvm_coherence src/07_memory_global_l2_dram/memory_uvm_coherence.cu)
add_cuda_benchmark(memory_capacity_probe src/07_memory_global_l2_dram/memory_capacity_probe.cu)
add_cuda_benchmark(async_copy_sweep src/09_async_copy_tma_cluster/async_copy_sweep.cu)
add_cuda_benchmark(async_mbarrier_cluster src/09_async_copy_tma_cluster/async_mbarrier_cluster.cu)
add_cuda_benchmark(async_dsmem_remote src/09_async_copy_tma_cluster/async_dsmem_remote.cu)
add_cuda_benchmark(async_tma_bandwidth src/09_async_copy_tma_cluster/async_tma_bandwidth.cu)
target_link_libraries(async_tma_bandwidth PRIVATE CUDA::cuda_driver)
add_cuda_benchmark(tensorcore_probe src/10_tensorcore/tensorcore_probe.cu)
add_cuda_benchmark(power_active_sm src/12_power_model/power_active_sm.cu)
add_cuda_benchmark(workload_gemm_attention src/13_workload_gemm_attention/workload_gemm_attention.cu)
target_link_libraries(workload_gemm_attention PRIVATE CUDA::cublas)
