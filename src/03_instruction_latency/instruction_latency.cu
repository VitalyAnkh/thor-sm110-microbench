#include <cuda_runtime.h>

#include <iostream>
#include <string>
#include <vector>

#include "anti_dce.cuh"
#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

enum class UIntLatencyOp {
  kImad,
  kImadHi,
  kShf,
  kPrmt,
  kPopc,
  kFlo,
  kDp4a,
  kByteHalfwordSimd,
  kInt32Add,
  kInt32Mul
};
enum class UInt64LatencyOp { kInt64Add, kInt64Mul };
enum class Fp64LatencyOp { kDadd, kDmul, kDfma };
enum class SfuLatencyOp { kMufuLg2, kMufuSin, kMufuCos, kRcp, kRsq, kSqrt };
enum class WarpLatencyOp { kShfl, kVote, kMatch, kRedux };

constexpr const char* kPhase11LatencyCaseNames[] = {
    "imad_dep_chain",
    "imad_hi_dep_chain",
    "shf_dep_chain",
    "prmt_dep_chain",
    "popc_dep_chain",
    "flo_dep_chain",
    "dp4a_dep_chain",
    "byte_halfword_simd_dep_chain",
    "int32_add_dep_chain",
    "int32_mul_dep_chain",
    "int64_add_dep_chain",
    "int64_mul_dep_chain",
    "dadd_dep_chain",
    "dmul_dep_chain",
    "dfma_dep_chain",
    "mufu_lg2_dep_chain",
    "mufu_sin_dep_chain",
    "mufu_cos_dep_chain",
    "rcp_dep_chain",
    "rsq_dep_chain",
    "sqrt_dep_chain",
    "shfl_dep_chain",
    "vote_dep_chain",
    "match_dep_chain",
    "redux_dep_chain",
    "s2r_dep_chain",
    "bra_dep_chain",
};

template <UIntLatencyOp OP>
__device__ __forceinline__ void integer_latency_body(unsigned long long* cycles,
                                                     unsigned int* sink, int payload,
                                                     int reps) {
  unsigned int value = thor::black_box_u32(threadIdx.x + 3);
  unsigned int arg_a = thor::black_box_u32(0x01020304U + threadIdx.x);
  unsigned int arg_b = thor::black_box_u32(7U);
  unsigned int shift = thor::black_box_u32(threadIdx.x & 31U);
  unsigned int selector = thor::black_box_u32(0x5410U);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      if constexpr (OP == UIntLatencyOp::kImad) {
        asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(value) : "r"(arg_a), "r"(arg_b));
      } else if constexpr (OP == UIntLatencyOp::kImadHi) {
        asm volatile("mad.hi.u32 %0, %0, %1, %2;" : "+r"(value) : "r"(arg_a), "r"(arg_b));
      } else if constexpr (OP == UIntLatencyOp::kShf) {
        asm volatile("shf.l.wrap.b32 %0, %0, %1, %2;" : "+r"(value) : "r"(arg_a), "r"(shift));
      } else if constexpr (OP == UIntLatencyOp::kPrmt) {
        asm volatile("prmt.b32 %0, %0, %1, %2;" : "+r"(value) : "r"(arg_a), "r"(selector));
      } else if constexpr (OP == UIntLatencyOp::kPopc) {
        asm volatile("popc.b32 %0, %0;" : "+r"(value));
      } else if constexpr (OP == UIntLatencyOp::kDp4a) {
        value = static_cast<unsigned int>(__dp4a(static_cast<int>(value), static_cast<int>(arg_a),
                                                static_cast<int>(arg_b)));
      } else if constexpr (OP == UIntLatencyOp::kByteHalfwordSimd) {
        asm volatile("vadd4.u32.u32.u32.add %0, %0, %1, %2;" : "+r"(value) : "r"(arg_a),
                     "r"(arg_b));
      } else if constexpr (OP == UIntLatencyOp::kInt32Add) {
        asm volatile("add.u32 %0, %0, %1;" : "+r"(value) : "r"(arg_b));
      } else if constexpr (OP == UIntLatencyOp::kInt32Mul) {
        asm volatile("mul.lo.u32 %0, %0, %1;" : "+r"(value) : "r"(arg_a));
      } else {
        asm volatile("bfind.u32 %0, %0;" : "+r"(value));
      }
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

template <UInt64LatencyOp OP>
__device__ __forceinline__ void integer64_latency_body(unsigned long long* cycles,
                                                       unsigned long long* sink, int payload,
                                                       int reps) {
  unsigned long long value =
      static_cast<unsigned long long>(threadIdx.x + 3U) + 0x100000000ULL;
  unsigned long long add = 0x12345ULL + static_cast<unsigned long long>(threadIdx.x & 7U);
  unsigned long long mul = 0x100000001ULL;
  asm volatile("" : "+l"(value));
  asm volatile("" : "+l"(add));
  asm volatile("" : "+l"(mul));
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      if constexpr (OP == UInt64LatencyOp::kInt64Add) {
        asm volatile("add.u64 %0, %0, %1;" : "+l"(value) : "l"(add));
      } else {
        asm volatile("mul.lo.u64 %0, %0, %1;" : "+l"(value) : "l"(mul));
      }
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

template <Fp64LatencyOp OP>
__device__ __forceinline__ void fp64_latency_body(unsigned long long* cycles, double* sink,
                                                  int payload, int reps) {
  double value = thor::black_box_f64(1.0 + static_cast<double>(threadIdx.x) * 0.001);
  double mul = thor::black_box_f64(1.000000000000001);
  double add = thor::black_box_f64(0.000000000000001);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      if constexpr (OP == Fp64LatencyOp::kDadd) {
        asm volatile("add.rn.f64 %0, %0, %1;" : "+d"(value) : "d"(add));
      } else if constexpr (OP == Fp64LatencyOp::kDmul) {
        asm volatile("mul.rn.f64 %0, %0, %1;" : "+d"(value) : "d"(mul));
      } else {
        asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(value) : "d"(mul), "d"(add));
      }
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

template <SfuLatencyOp OP>
__device__ __forceinline__ void sfu_latency_body(unsigned long long* cycles, float* sink,
                                                 int payload, int reps) {
  float value = thor::black_box_f32(1.25f + static_cast<float>(threadIdx.x) * 0.001f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      if constexpr (OP == SfuLatencyOp::kMufuLg2) {
        asm volatile("lg2.approx.ftz.f32 %0, %0;" : "+f"(value));
      } else if constexpr (OP == SfuLatencyOp::kMufuSin) {
        asm volatile("sin.approx.ftz.f32 %0, %0;" : "+f"(value));
      } else if constexpr (OP == SfuLatencyOp::kMufuCos) {
        asm volatile("cos.approx.ftz.f32 %0, %0;" : "+f"(value));
      } else if constexpr (OP == SfuLatencyOp::kRcp) {
        asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(value));
      } else if constexpr (OP == SfuLatencyOp::kRsq) {
        asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(value));
      } else {
        asm volatile("sqrt.rn.f32 %0, %0;" : "+f"(value));
      }
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

template <WarpLatencyOp OP>
__device__ __forceinline__ void warp_latency_body(unsigned long long* cycles, unsigned int* sink,
                                                  int payload, int reps) {
  unsigned int value = thor::black_box_u32(threadIdx.x + 1);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      if constexpr (OP == WarpLatencyOp::kShfl) {
        value = __shfl_sync(0xffffffffU, value, 0);
      } else if constexpr (OP == WarpLatencyOp::kVote) {
        value = __any_sync(0xffffffffU, value & 1U);
      } else if constexpr (OP == WarpLatencyOp::kMatch) {
        value = __match_any_sync(0xffffffffU, value & 3U);
      } else {
        value = __reduce_add_sync(0xffffffffU, value & 7U);
      }
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

}  // namespace

__global__ __launch_bounds__(32, 1) void iadd3_latency_kernel(unsigned long long* cycles,
                                                              unsigned int* sink, int payload,
                                                              int reps) {
  unsigned int value = thor::black_box_u32(threadIdx.x + 1);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      asm volatile("add.u32 %0, %0, 1;" : "+r"(value));
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

__global__ __launch_bounds__(32, 1) void imad_latency_kernel(unsigned long long* cycles,
                                                             unsigned int* sink, int payload,
                                                             int reps) {
  integer_latency_body<UIntLatencyOp::kImad>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void imad_hi_latency_kernel(unsigned long long* cycles,
                                                                unsigned int* sink, int payload,
                                                                int reps) {
  integer_latency_body<UIntLatencyOp::kImadHi>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void shf_latency_kernel(unsigned long long* cycles,
                                                            unsigned int* sink, int payload,
                                                            int reps) {
  integer_latency_body<UIntLatencyOp::kShf>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void prmt_latency_kernel(unsigned long long* cycles,
                                                             unsigned int* sink, int payload,
                                                             int reps) {
  integer_latency_body<UIntLatencyOp::kPrmt>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void popc_latency_kernel(unsigned long long* cycles,
                                                             unsigned int* sink, int payload,
                                                             int reps) {
  integer_latency_body<UIntLatencyOp::kPopc>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void flo_latency_kernel(unsigned long long* cycles,
                                                            unsigned int* sink, int payload,
                                                            int reps) {
  integer_latency_body<UIntLatencyOp::kFlo>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void dp4a_latency_kernel(unsigned long long* cycles,
                                                            unsigned int* sink, int payload,
                                                            int reps) {
  integer_latency_body<UIntLatencyOp::kDp4a>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void byte_halfword_simd_latency_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload, int reps) {
  integer_latency_body<UIntLatencyOp::kByteHalfwordSimd>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void int32_add_latency_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload, int reps) {
  integer_latency_body<UIntLatencyOp::kInt32Add>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void int32_mul_latency_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload, int reps) {
  integer_latency_body<UIntLatencyOp::kInt32Mul>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void int64_add_latency_kernel(
    unsigned long long* cycles, unsigned long long* sink, int payload, int reps) {
  integer64_latency_body<UInt64LatencyOp::kInt64Add>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void int64_mul_latency_kernel(
    unsigned long long* cycles, unsigned long long* sink, int payload, int reps) {
  integer64_latency_body<UInt64LatencyOp::kInt64Mul>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void dadd_latency_kernel(unsigned long long* cycles,
                                                             double* sink, int payload,
                                                             int reps) {
  fp64_latency_body<Fp64LatencyOp::kDadd>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void dmul_latency_kernel(unsigned long long* cycles,
                                                             double* sink, int payload,
                                                             int reps) {
  fp64_latency_body<Fp64LatencyOp::kDmul>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void dfma_latency_kernel(unsigned long long* cycles,
                                                             double* sink, int payload,
                                                             int reps) {
  fp64_latency_body<Fp64LatencyOp::kDfma>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void mufu_lg2_latency_kernel(unsigned long long* cycles,
                                                                 float* sink, int payload,
                                                                 int reps) {
  sfu_latency_body<SfuLatencyOp::kMufuLg2>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void mufu_sin_latency_kernel(unsigned long long* cycles,
                                                                 float* sink, int payload,
                                                                 int reps) {
  sfu_latency_body<SfuLatencyOp::kMufuSin>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void mufu_cos_latency_kernel(unsigned long long* cycles,
                                                                 float* sink, int payload,
                                                                 int reps) {
  sfu_latency_body<SfuLatencyOp::kMufuCos>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void rcp_latency_kernel(unsigned long long* cycles,
                                                            float* sink, int payload, int reps) {
  sfu_latency_body<SfuLatencyOp::kRcp>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void rsq_latency_kernel(unsigned long long* cycles,
                                                            float* sink, int payload, int reps) {
  sfu_latency_body<SfuLatencyOp::kRsq>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void sqrt_latency_kernel(unsigned long long* cycles,
                                                             float* sink, int payload, int reps) {
  sfu_latency_body<SfuLatencyOp::kSqrt>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void shfl_latency_kernel(unsigned long long* cycles,
                                                             unsigned int* sink, int payload,
                                                             int reps) {
  warp_latency_body<WarpLatencyOp::kShfl>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void vote_latency_kernel(unsigned long long* cycles,
                                                             unsigned int* sink, int payload,
                                                             int reps) {
  warp_latency_body<WarpLatencyOp::kVote>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void match_latency_kernel(unsigned long long* cycles,
                                                              unsigned int* sink, int payload,
                                                              int reps) {
  warp_latency_body<WarpLatencyOp::kMatch>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void redux_latency_kernel(unsigned long long* cycles,
                                                              unsigned int* sink, int payload,
                                                              int reps) {
  warp_latency_body<WarpLatencyOp::kRedux>(cycles, sink, payload, reps);
}

__global__ __launch_bounds__(32, 1) void s2r_latency_kernel(unsigned long long* cycles,
                                                            unsigned int* sink, int payload,
                                                            int reps) {
  unsigned int value = thor::black_box_u32(threadIdx.x + 1);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      asm volatile("{ .reg .u32 tick; mov.u32 tick, %%clock; xor.b32 %0, %0, tick; }"
                   : "+r"(value));
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

__global__ __launch_bounds__(32, 1) void bra_latency_kernel(unsigned long long* cycles,
                                                            unsigned int* sink, int payload,
                                                            int reps) {
  unsigned int predicate = thor::black_box_u32(1U);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; @p bra.uni L_bra_taken_latency; "
                   "add.u32 %0, %0, 1; bra.uni L_bra_done_latency; "
                   "L_bra_taken_latency: add.u32 %0, %0, 0; L_bra_done_latency: }"
                   : "+r"(predicate)
                   :
                   : "memory");
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, predicate);
    }
  }
}

__global__ __launch_bounds__(32, 1) void ffma_latency_kernel(unsigned long long* cycles,
                                                            float* sink, int payload, int reps) {
  float value = thor::black_box_f32(1.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float mul = 1.000001f;
  float add = 0.000001f;
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(value) : "f"(mul), "f"(add));
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

__global__ __launch_bounds__(32, 1) void mufu_ex2_latency_kernel(unsigned long long* cycles,
                                                                float* sink, int payload,
                                                                int reps) {
  float value = thor::black_box_f32(-8.0f + static_cast<float>(threadIdx.x) * 0.001f);
  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
    #pragma unroll 1
    for (int i = 0; i < payload; ++i) {
      asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(value));
    }
    unsigned long long stop = thor::read_clock64();
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, value);
    }
  }
}

template <typename Sink>
void emit_case(std::ostream& out, const thor::BenchConfig& config, const std::string& case_name,
               const std::string& opcode, unsigned long long* d_cycles, Sink* d_sink) {
  std::vector<unsigned long long> cycles(config.reps);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_cycles));
  CUDA_CHECK(cudaFree(d_sink));

  for (int rep = 0; rep < config.reps; ++rep) {
    thor::write_latency_record(out, case_name, "dependent_chain", config.arch, rep, cycles[rep],
                               config.payload_instructions, opcode, false);
  }
}

void run_iadd3(std::ostream& out, const thor::BenchConfig& config) {
  unsigned long long* d_cycles = nullptr;
  unsigned int* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned int)));
  iadd3_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  emit_case(out, config, "iadd3_dep_chain", "IADD3", d_cycles, d_sink);
}

#define THOR_RUN_UINT_LATENCY(NAME, OPCODE)                                                        \
  void run_##NAME(std::ostream& out, const thor::BenchConfig& config) {                             \
    unsigned long long* d_cycles = nullptr;                                                         \
    unsigned int* d_sink = nullptr;                                                                 \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned int)));                                          \
    NAME##_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);   \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, #NAME "_dep_chain", OPCODE, d_cycles, d_sink);                          \
  }

THOR_RUN_UINT_LATENCY(imad, "IMAD")
THOR_RUN_UINT_LATENCY(imad_hi, "IMAD")
THOR_RUN_UINT_LATENCY(shf, "SHF")
THOR_RUN_UINT_LATENCY(prmt, "PRMT")
THOR_RUN_UINT_LATENCY(popc, "POPC")
THOR_RUN_UINT_LATENCY(flo, "FLO")
THOR_RUN_UINT_LATENCY(dp4a, "IDP")
THOR_RUN_UINT_LATENCY(byte_halfword_simd, "IDP")
THOR_RUN_UINT_LATENCY(int32_add, "IADD3")
THOR_RUN_UINT_LATENCY(int32_mul, "IMAD")
THOR_RUN_UINT_LATENCY(shfl, "SHFL")
THOR_RUN_UINT_LATENCY(vote, "VOTE")
THOR_RUN_UINT_LATENCY(match, "MATCH")
THOR_RUN_UINT_LATENCY(redux, "REDUX")
THOR_RUN_UINT_LATENCY(s2r, "S2UR")
THOR_RUN_UINT_LATENCY(bra, "BRA")

#undef THOR_RUN_UINT_LATENCY

#define THOR_RUN_UINT64_LATENCY(NAME, OPCODE)                                                      \
  void run_##NAME(std::ostream& out, const thor::BenchConfig& config) {                             \
    unsigned long long* d_cycles = nullptr;                                                         \
    unsigned long long* d_sink = nullptr;                                                           \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));                                    \
    NAME##_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);   \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, #NAME "_dep_chain", OPCODE, d_cycles, d_sink);                          \
  }

THOR_RUN_UINT64_LATENCY(int64_add, "IADD3")
THOR_RUN_UINT64_LATENCY(int64_mul, "IMAD")

#undef THOR_RUN_UINT64_LATENCY

#define THOR_RUN_FP64_LATENCY(NAME, OPCODE)                                                        \
  void run_##NAME(std::ostream& out, const thor::BenchConfig& config) {                             \
    unsigned long long* d_cycles = nullptr;                                                         \
    double* d_sink = nullptr;                                                                       \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(double)));                                                \
    NAME##_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);   \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, #NAME "_dep_chain", OPCODE, d_cycles, d_sink);                          \
  }

THOR_RUN_FP64_LATENCY(dadd, "DADD")
THOR_RUN_FP64_LATENCY(dmul, "DMUL")
THOR_RUN_FP64_LATENCY(dfma, "DFMA")

#undef THOR_RUN_FP64_LATENCY

#define THOR_RUN_FLOAT_LATENCY(NAME, OPCODE)                                                       \
  void run_##NAME(std::ostream& out, const thor::BenchConfig& config) {                             \
    unsigned long long* d_cycles = nullptr;                                                         \
    float* d_sink = nullptr;                                                                        \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));                                                 \
    NAME##_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);   \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, #NAME "_dep_chain", OPCODE, d_cycles, d_sink);                          \
  }

THOR_RUN_FLOAT_LATENCY(mufu_lg2, "MUFU")
THOR_RUN_FLOAT_LATENCY(mufu_sin, "MUFU")
THOR_RUN_FLOAT_LATENCY(mufu_cos, "MUFU")
THOR_RUN_FLOAT_LATENCY(rcp, "MUFU")
THOR_RUN_FLOAT_LATENCY(rsq, "MUFU")
THOR_RUN_FLOAT_LATENCY(sqrt, "MUFU")

#undef THOR_RUN_FLOAT_LATENCY

void run_ffma(std::ostream& out, const thor::BenchConfig& config) {
  unsigned long long* d_cycles = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
  ffma_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  emit_case(out, config, "ffma_dep_chain", "FFMA", d_cycles, d_sink);
}

void run_mufu_ex2(std::ostream& out, const thor::BenchConfig& config) {
  unsigned long long* d_cycles = nullptr;
  float* d_sink = nullptr;
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));
  mufu_ex2_latency_kernel<<<1, 32>>>(d_cycles, d_sink, config.payload_instructions, config.reps);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  emit_case(out, config, "mufu_ex2_dep_chain", "MUFU", d_cycles, d_sink);
}

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  (void)kPhase11LatencyCaseNames;
  run_iadd3(out, config);
  run_imad(out, config);
  run_imad_hi(out, config);
  run_shf(out, config);
  run_prmt(out, config);
  run_popc(out, config);
  run_flo(out, config);
  run_dp4a(out, config);
  run_byte_halfword_simd(out, config);
  run_int32_add(out, config);
  run_int32_mul(out, config);
  run_int64_add(out, config);
  run_int64_mul(out, config);
  run_dadd(out, config);
  run_dmul(out, config);
  run_dfma(out, config);
  run_mufu_lg2(out, config);
  run_mufu_sin(out, config);
  run_mufu_cos(out, config);
  run_rcp(out, config);
  run_rsq(out, config);
  run_sqrt(out, config);
  run_shfl(out, config);
  run_vote(out, config);
  run_match(out, config);
  run_redux(out, config);
  run_s2r(out, config);
  run_bra(out, config);
  run_ffma(out, config);
  run_mufu_ex2(out, config);
  return 0;
}
