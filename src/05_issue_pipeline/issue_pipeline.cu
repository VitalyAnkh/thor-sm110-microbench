#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <set>
#include <string>
#include <vector>

#include "anti_dce.cuh"
#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "ptx_sreg.cuh"
#include "result_record.hpp"

namespace {

struct IssueRunSpec {
  std::string case_name;
  std::string method;
  std::string opcode;
  std::string secondary_opcode;
  std::string instruction_a;
  std::string instruction_b;
  int payload_instructions = 0;
  int ilp = 8;
  int active_warps = 1;
  int blocks = 1;
  int threads_per_block = 32;
};

// The runner writes the scheduler inference note to subcore_model.md after summarizing these rows.

__device__ __forceinline__ void step_iadd3(unsigned int& value) {
  asm volatile("add.u32 %0, %0, 1;" : "+r"(value));
}

__device__ __forceinline__ void step_ffma(float& value, float mul, float add) {
  asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(value) : "f"(mul), "f"(add));
}

__device__ __forceinline__ void step_mufu_ex2(float& value) {
  asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(value));
}

__global__ __launch_bounds__(1024, 1) void issue_iadd3_ilp8_saturation_kernel(
    unsigned long long* cycles, unsigned int* sink, unsigned int* smids, int iterations, int reps) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
  unsigned int r0 = thor::black_box_u32(threadIdx.x + blockIdx.x + 1);
  unsigned int r1 = thor::black_box_u32(r0 + 1);
  unsigned int r2 = thor::black_box_u32(r0 + 2);
  unsigned int r3 = thor::black_box_u32(r0 + 3);
  unsigned int r4 = thor::black_box_u32(r0 + 4);
  unsigned int r5 = thor::black_box_u32(r0 + 5);
  unsigned int r6 = thor::black_box_u32(r0 + 6);
  unsigned int r7 = thor::black_box_u32(r0 + 7);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      step_iadd3(r0);
      step_iadd3(r1);
      step_iadd3(r2);
      step_iadd3(r3);
      step_iadd3(r4);
      step_iadd3(r5);
      step_iadd3(r6);
      step_iadd3(r7);
    }
    unsigned long long stop = thor::read_clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, r0 ^ r1 ^ r2 ^ r3 ^ r4 ^ r5 ^ r6 ^ r7);
    }
  }
}

__global__ __launch_bounds__(1024, 1) void issue_ffma_ilp8_saturation_kernel(
    unsigned long long* cycles, float* sink, unsigned int* smids, int iterations, int reps) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
  float mul = thor::black_box_f32(1.00001f);
  float add = thor::black_box_f32(0.00001f);
  float f0 = thor::black_box_f32(1.0f + threadIdx.x * 0.001f);
  float f1 = thor::black_box_f32(f0 + 1.0f);
  float f2 = thor::black_box_f32(f0 + 2.0f);
  float f3 = thor::black_box_f32(f0 + 3.0f);
  float f4 = thor::black_box_f32(f0 + 4.0f);
  float f5 = thor::black_box_f32(f0 + 5.0f);
  float f6 = thor::black_box_f32(f0 + 6.0f);
  float f7 = thor::black_box_f32(f0 + 7.0f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      step_ffma(f0, mul, add);
      step_ffma(f1, mul, add);
      step_ffma(f2, mul, add);
      step_ffma(f3, mul, add);
      step_ffma(f4, mul, add);
      step_ffma(f5, mul, add);
      step_ffma(f6, mul, add);
      step_ffma(f7, mul, add);
    }
    unsigned long long stop = thor::read_clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7);
    }
  }
}

__global__ __launch_bounds__(1024, 1) void issue_mufu_ex2_saturation_kernel(
    unsigned long long* cycles, float* sink, unsigned int* smids, int iterations, int reps) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
  float f0 = thor::black_box_f32(0.001f + threadIdx.x * 0.0001f);
  float f1 = thor::black_box_f32(f0 + 0.01f);
  float f2 = thor::black_box_f32(f0 + 0.02f);
  float f3 = thor::black_box_f32(f0 + 0.03f);
  float f4 = thor::black_box_f32(f0 + 0.04f);
  float f5 = thor::black_box_f32(f0 + 0.05f);
  float f6 = thor::black_box_f32(f0 + 0.06f);
  float f7 = thor::black_box_f32(f0 + 0.07f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      step_mufu_ex2(f0);
      step_mufu_ex2(f1);
      step_mufu_ex2(f2);
      step_mufu_ex2(f3);
      step_mufu_ex2(f4);
      step_mufu_ex2(f5);
      step_mufu_ex2(f6);
      step_mufu_ex2(f7);
    }
    unsigned long long stop = thor::read_clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, f0 + f1 + f2 + f3 + f4 + f5 + f6 + f7);
    }
  }
}

__global__ __launch_bounds__(1024, 1) void coissue_iadd3_ffma_kernel(
    unsigned long long* cycles, unsigned int* int_sink, float* float_sink, unsigned int* smids,
    int iterations, int reps) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
  unsigned int r0 = thor::black_box_u32(threadIdx.x + 1);
  unsigned int r1 = thor::black_box_u32(r0 + 1);
  unsigned int r2 = thor::black_box_u32(r0 + 2);
  unsigned int r3 = thor::black_box_u32(r0 + 3);
  float mul = thor::black_box_f32(1.00001f);
  float add = thor::black_box_f32(0.00001f);
  float f0 = thor::black_box_f32(1.0f + threadIdx.x * 0.001f);
  float f1 = thor::black_box_f32(f0 + 1.0f);
  float f2 = thor::black_box_f32(f0 + 2.0f);
  float f3 = thor::black_box_f32(f0 + 3.0f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      step_iadd3(r0);
      step_ffma(f0, mul, add);
      step_iadd3(r1);
      step_ffma(f1, mul, add);
      step_iadd3(r2);
      step_ffma(f2, mul, add);
      step_iadd3(r3);
      step_ffma(f3, mul, add);
    }
    unsigned long long stop = thor::read_clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(int_sink, r0 ^ r1 ^ r2 ^ r3);
      thor::volatile_store(float_sink, f0 + f1 + f2 + f3);
    }
  }
}

__global__ __launch_bounds__(1024, 1) void coissue_iadd3_mufu_kernel(
    unsigned long long* cycles, unsigned int* int_sink, float* float_sink, unsigned int* smids,
    int iterations, int reps) {
  if (threadIdx.x == 0) {
    smids[blockIdx.x] = thor::read_smid();
  }
  unsigned int r0 = thor::black_box_u32(threadIdx.x + 1);
  unsigned int r1 = thor::black_box_u32(r0 + 1);
  unsigned int r2 = thor::black_box_u32(r0 + 2);
  unsigned int r3 = thor::black_box_u32(r0 + 3);
  float f0 = thor::black_box_f32(0.001f + threadIdx.x * 0.0001f);
  float f1 = thor::black_box_f32(f0 + 0.01f);
  float f2 = thor::black_box_f32(f0 + 0.02f);
  float f3 = thor::black_box_f32(f0 + 0.03f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < iterations; ++i) {
      step_iadd3(r0);
      step_mufu_ex2(f0);
      step_iadd3(r1);
      step_mufu_ex2(f1);
      step_iadd3(r2);
      step_mufu_ex2(f2);
      step_iadd3(r3);
      step_mufu_ex2(f3);
    }
    unsigned long long stop = thor::read_clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(int_sink, r0 ^ r1 ^ r2 ^ r3);
      thor::volatile_store(float_sink, f0 + f1 + f2 + f3);
    }
  }
}

int unique_sm_count(const std::vector<unsigned int>& smids) {
  std::set<unsigned int> unique;
  for (unsigned int smid : smids) {
    unique.insert(smid);
  }
  return static_cast<int>(unique.size());
}

void write_issue_record(std::ostream& out, const IssueRunSpec& spec, const std::string& arch, int repetition,
                        unsigned long long cycles, int observed_sm_count) {
  out << "{"
      << "\"case\":\"" << thor::json_escape(spec.case_name) << "\","
      << "\"suite\":\"issue_pipeline\","
      << "\"method\":\"" << thor::json_escape(spec.method) << "\","
      << "\"arch\":\"" << thor::json_escape(arch) << "\","
      << "\"repetition\":" << repetition << ","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << spec.payload_instructions << ","
      << "\"sass_opcode\":\"" << thor::json_escape(spec.opcode) << "\",";
  if (!spec.secondary_opcode.empty()) {
    out << "\"sass_opcode_secondary\":\"" << thor::json_escape(spec.secondary_opcode) << "\",";
  }
  out << "\"valid_sass\":false,"
      << "\"instruction_a\":\"" << thor::json_escape(spec.instruction_a) << "\","
      << "\"instruction_b\":\"" << thor::json_escape(spec.instruction_b) << "\","
      << "\"ilp\":" << spec.ilp << ","
      << "\"active_warps\":" << spec.active_warps << ","
      << "\"blocks\":" << spec.blocks << ","
      << "\"threads_per_block\":" << spec.threads_per_block << ","
      << "\"observed_sm_count\":" << observed_sm_count
      << "}\n";
}

template <typename LaunchFn>
void run_case(std::ostream& out, const IssueRunSpec& spec, const std::string& arch, int reps, LaunchFn launch) {
  unsigned long long* d_cycles = nullptr;
  unsigned int* d_int_sink = nullptr;
  float* d_float_sink = nullptr;
  unsigned int* d_smids = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * reps));
  CUDA_CHECK(cudaMalloc(&d_int_sink, sizeof(unsigned int)));
  CUDA_CHECK(cudaMalloc(&d_float_sink, sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_smids, sizeof(unsigned int) * spec.blocks));
  CUDA_CHECK(cudaMemset(d_smids, 0, sizeof(unsigned int) * spec.blocks));

  launch(d_cycles, d_int_sink, d_float_sink, d_smids);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<unsigned long long> cycles(reps);
  std::vector<unsigned int> smids(spec.blocks);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaMemcpy(smids.data(), d_smids, sizeof(unsigned int) * spec.blocks,
                        cudaMemcpyDeviceToHost));
  int observed = unique_sm_count(smids);

  CUDA_CHECK(cudaFree(d_cycles));
  CUDA_CHECK(cudaFree(d_int_sink));
  CUDA_CHECK(cudaFree(d_float_sink));
  CUDA_CHECK(cudaFree(d_smids));

  for (int rep = 0; rep < reps; ++rep) {
    write_issue_record(out, spec, arch, rep, cycles[rep], observed);
  }
}

IssueRunSpec base_spec(const std::string& case_name, const std::string& method,
                       const std::string& opcode, const std::string& secondary_opcode,
                       const std::string& instruction_a, const std::string& instruction_b,
                       int payload_instructions, int active_warps, int blocks,
                       int threads_per_block) {
  IssueRunSpec spec;
  spec.case_name = case_name;
  spec.method = method;
  spec.opcode = opcode;
  spec.secondary_opcode = secondary_opcode;
  spec.instruction_a = instruction_a;
  spec.instruction_b = instruction_b;
  spec.payload_instructions = payload_instructions;
  spec.ilp = 8;
  spec.active_warps = active_warps;
  spec.blocks = blocks;
  spec.threads_per_block = threads_per_block;
  return spec;
}

int iterations_for(const thor::BenchConfig& config, int instructions_per_iteration) {
  return std::max(1, config.payload_instructions / instructions_per_iteration);
}

void run_single_instruction_cases(std::ostream& out, const thor::BenchConfig& config) {
  int iterations = iterations_for(config, 8);
  int payload = iterations * 8;
  IssueRunSpec iadd3 = base_spec("issue_iadd3_ilp8_saturation", "single_pipeline_saturation",
                                 "IADD3", "", "IADD3", "", payload, 1, 1, 32);
  run_case(out, iadd3, config.arch, config.reps,
           [iterations, reps = config.reps](auto cycles, auto int_sink, auto, auto smids) {
    issue_iadd3_ilp8_saturation_kernel<<<1, 32>>>(cycles, int_sink, smids, iterations, reps);
  });

  IssueRunSpec ffma = base_spec("issue_ffma_ilp8_saturation", "single_pipeline_saturation",
                                "FFMA", "", "FFMA", "", payload, 1, 1, 32);
  run_case(out, ffma, config.arch, config.reps,
           [iterations, reps = config.reps](auto cycles, auto, auto float_sink, auto smids) {
    issue_ffma_ilp8_saturation_kernel<<<1, 32>>>(cycles, float_sink, smids, iterations, reps);
  });

  IssueRunSpec mufu = base_spec("issue_mufu_ex2_saturation", "single_pipeline_saturation",
                                "MUFU", "", "MUFU.EX2", "", payload, 1, 1, 32);
  run_case(out, mufu, config.arch, config.reps,
           [iterations, reps = config.reps](auto cycles, auto, auto float_sink, auto smids) {
    issue_mufu_ex2_saturation_kernel<<<1, 32>>>(cycles, float_sink, smids, iterations, reps);
  });
}

void run_coissue_cases(std::ostream& out, const thor::BenchConfig& config) {
  int iterations = iterations_for(config, 8);
  int payload = iterations * 8;
  IssueRunSpec ffma = base_spec("coissue_iadd3_ffma_ilp8", "coissue_matrix", "IADD3", "FFMA",
                                "IADD3", "FFMA", payload, 1, 1, 32);
  run_case(out, ffma, config.arch, config.reps,
           [iterations, reps = config.reps](auto cycles, auto int_sink, auto float_sink, auto smids) {
    coissue_iadd3_ffma_kernel<<<1, 32>>>(cycles, int_sink, float_sink, smids, iterations, reps);
  });

  IssueRunSpec mufu = base_spec("coissue_iadd3_mufu_ilp8", "coissue_matrix", "IADD3", "MUFU",
                                "IADD3", "MUFU.EX2", payload, 1, 1, 32);
  run_case(out, mufu, config.arch, config.reps,
           [iterations, reps = config.reps](auto cycles, auto int_sink, auto float_sink, auto smids) {
    coissue_iadd3_mufu_kernel<<<1, 32>>>(cycles, int_sink, float_sink, smids, iterations, reps);
  });
}

void run_active_warp_cases(std::ostream& out, const thor::BenchConfig& config) {
  int iterations = iterations_for(config, 8);
  int payload = iterations * 8;
  // Emits active_warp_iadd3_w64 as the high-end point in this bounded scheduler sweep.
  const int active_warps[] = {1, 2, 4, 8, 16, 24, 32, 48, 64};
  for (int warps : active_warps) {
    int blocks = (warps + 31) / 32;
    int warps_per_block = (warps + blocks - 1) / blocks;
    int threads_per_block = warps_per_block * 32;
    IssueRunSpec spec = base_spec("active_warp_iadd3_w" + std::to_string(warps),
                                  "active_warp_sweep", "IADD3", "", "IADD3", "", payload,
                                  warps, blocks, threads_per_block);
    run_case(out, spec, config.arch, config.reps,
             [iterations, reps = config.reps, blocks, threads_per_block](auto cycles, auto int_sink,
                                                                         auto, auto smids) {
               issue_iadd3_ilp8_saturation_kernel<<<blocks, threads_per_block>>>(
                   cycles, int_sink, smids, iterations, reps);
             });
  }
}

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  run_single_instruction_cases(out, config);
  run_coissue_cases(out, config);
  run_active_warp_cases(out, config);
  return 0;
}
