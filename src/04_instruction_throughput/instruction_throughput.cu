#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cuda_fp6.h>

#include <iostream>
#include <string>
#include <vector>

#include "anti_dce.cuh"
#include "bench_config.hpp"
#include "clock_timer.cuh"
#include "cuda_check.cuh"
#include "result_record.hpp"

namespace {

constexpr int kIlpCases[] = {1, 2, 4, 8, 16, 32};
constexpr const char* kThroughputCaseNames[] = {
    "iadd3_ilp1_throughput", "iadd3_ilp2_throughput", "iadd3_ilp4_throughput",
    "iadd3_ilp8_throughput", "iadd3_ilp16_throughput", "iadd3_ilp32_throughput",
    "int32_add_ilp1_throughput", "int32_add_ilp2_throughput",
    "int32_add_ilp4_throughput", "int32_add_ilp8_throughput",
    "int32_add_ilp16_throughput", "int32_add_ilp32_throughput",
    "int32_mul_ilp1_throughput", "int32_mul_ilp2_throughput",
    "int32_mul_ilp4_throughput", "int32_mul_ilp8_throughput",
    "int32_mul_ilp16_throughput", "int32_mul_ilp32_throughput",
    "int64_add_ilp1_throughput", "int64_add_ilp2_throughput",
    "int64_add_ilp4_throughput", "int64_add_ilp8_throughput",
    "int64_add_ilp16_throughput", "int64_add_ilp32_throughput",
    "int64_mul_ilp1_throughput", "int64_mul_ilp2_throughput",
    "int64_mul_ilp4_throughput", "int64_mul_ilp8_throughput",
    "int64_mul_ilp16_throughput", "int64_mul_ilp32_throughput",
    "lop3_ilp1_throughput",  "lop3_ilp2_throughput",  "lop3_ilp4_throughput",
    "lop3_ilp8_throughput",  "lop3_ilp16_throughput", "lop3_ilp32_throughput",
    "ffma_ilp1_throughput",  "ffma_ilp2_throughput",  "ffma_ilp4_throughput",
    "ffma_ilp8_throughput",  "ffma_ilp16_throughput", "ffma_ilp32_throughput",
    "fadd_ilp1_throughput",  "fadd_ilp2_throughput",  "fadd_ilp4_throughput",
    "fadd_ilp8_throughput",  "fadd_ilp16_throughput", "fadd_ilp32_throughput",
    "fmul_ilp1_throughput",  "fmul_ilp2_throughput",  "fmul_ilp4_throughput",
    "fmul_ilp8_throughput",  "fmul_ilp16_throughput", "fmul_ilp32_throughput",
    "imad_ilp1_throughput",  "imad_ilp2_throughput",  "imad_ilp4_throughput",
    "imad_ilp8_throughput",  "imad_ilp16_throughput", "imad_ilp32_throughput",
    "imad_hi_ilp1_throughput", "imad_hi_ilp2_throughput",
    "imad_hi_ilp4_throughput", "imad_hi_ilp8_throughput",
    "imad_hi_ilp16_throughput", "imad_hi_ilp32_throughput",
    "shf_ilp1_throughput",   "shf_ilp2_throughput",   "shf_ilp4_throughput",
    "shf_ilp8_throughput",   "shf_ilp16_throughput",  "shf_ilp32_throughput",
    "prmt_ilp1_throughput",  "prmt_ilp2_throughput",  "prmt_ilp4_throughput",
    "prmt_ilp8_throughput",  "prmt_ilp16_throughput", "prmt_ilp32_throughput",
    "popc_ilp1_throughput",  "popc_ilp2_throughput",  "popc_ilp4_throughput",
    "popc_ilp8_throughput",  "popc_ilp16_throughput", "popc_ilp32_throughput",
    "flo_ilp1_throughput",   "flo_ilp2_throughput",   "flo_ilp4_throughput",
    "flo_ilp8_throughput",   "flo_ilp16_throughput",  "flo_ilp32_throughput",
    "isetp_ilp1_throughput", "isetp_ilp2_throughput", "isetp_ilp4_throughput",
    "isetp_ilp8_throughput", "isetp_ilp16_throughput", "isetp_ilp32_throughput",
    "sel_ilp1_throughput", "sel_ilp2_throughput", "sel_ilp4_throughput",
    "sel_ilp8_throughput", "sel_ilp16_throughput", "sel_ilp32_throughput",
    "dp4a_ilp1_throughput", "dp4a_ilp2_throughput", "dp4a_ilp4_throughput",
    "dp4a_ilp8_throughput", "dp4a_ilp16_throughput", "dp4a_ilp32_throughput",
    "byte_halfword_simd_ilp1_throughput", "byte_halfword_simd_ilp2_throughput",
    "byte_halfword_simd_ilp4_throughput", "byte_halfword_simd_ilp8_throughput",
    "byte_halfword_simd_ilp16_throughput", "byte_halfword_simd_ilp32_throughput",
    "dadd_ilp1_throughput",  "dadd_ilp2_throughput",  "dadd_ilp4_throughput",
    "dadd_ilp8_throughput",  "dadd_ilp16_throughput", "dadd_ilp32_throughput",
    "dmul_ilp1_throughput",  "dmul_ilp2_throughput",  "dmul_ilp4_throughput",
    "dmul_ilp8_throughput",  "dmul_ilp16_throughput", "dmul_ilp32_throughput",
    "dfma_ilp1_throughput",  "dfma_ilp2_throughput",  "dfma_ilp4_throughput",
    "dfma_ilp8_throughput",  "dfma_ilp16_throughput", "dfma_ilp32_throughput",
    "mufu_ex2_ilp1_throughput", "mufu_ex2_ilp2_throughput",
    "mufu_ex2_ilp4_throughput", "mufu_ex2_ilp8_throughput",
    "mufu_ex2_ilp16_throughput", "mufu_ex2_ilp32_throughput",
    "mufu_lg2_ilp1_throughput", "mufu_lg2_ilp2_throughput",
    "mufu_lg2_ilp4_throughput", "mufu_lg2_ilp8_throughput",
    "mufu_lg2_ilp16_throughput", "mufu_lg2_ilp32_throughput",
    "mufu_sin_ilp1_throughput", "mufu_sin_ilp2_throughput",
    "mufu_sin_ilp4_throughput", "mufu_sin_ilp8_throughput",
    "mufu_sin_ilp16_throughput", "mufu_sin_ilp32_throughput",
    "mufu_cos_ilp1_throughput", "mufu_cos_ilp2_throughput",
    "mufu_cos_ilp4_throughput", "mufu_cos_ilp8_throughput",
    "mufu_cos_ilp16_throughput", "mufu_cos_ilp32_throughput",
    "rcp_ilp1_throughput", "rcp_ilp2_throughput", "rcp_ilp4_throughput",
    "rcp_ilp8_throughput", "rcp_ilp16_throughput", "rcp_ilp32_throughput",
    "rsq_ilp1_throughput", "rsq_ilp2_throughput", "rsq_ilp4_throughput",
    "rsq_ilp8_throughput", "rsq_ilp16_throughput", "rsq_ilp32_throughput",
    "sqrt_ilp1_throughput", "sqrt_ilp2_throughput", "sqrt_ilp4_throughput",
    "sqrt_ilp8_throughput", "sqrt_ilp16_throughput", "sqrt_ilp32_throughput",
    "shfl_ilp1_throughput", "shfl_ilp2_throughput", "shfl_ilp4_throughput",
    "shfl_ilp8_throughput", "shfl_ilp16_throughput", "shfl_ilp32_throughput",
    "vote_ilp1_throughput", "vote_ilp2_throughput", "vote_ilp4_throughput",
    "vote_ilp8_throughput", "vote_ilp16_throughput", "vote_ilp32_throughput",
    "match_ilp1_throughput", "match_ilp2_throughput", "match_ilp4_throughput",
    "match_ilp8_throughput", "match_ilp16_throughput", "match_ilp32_throughput",
    "redux_ilp1_throughput", "redux_ilp2_throughput", "redux_ilp4_throughput",
    "redux_ilp8_throughput", "redux_ilp16_throughput", "redux_ilp32_throughput",
    "fp32_fp16_ilp1_throughput", "fp32_fp16_ilp2_throughput",
    "fp32_fp16_ilp4_throughput", "fp32_fp16_ilp8_throughput",
    "fp32_fp16_ilp16_throughput", "fp32_fp16_ilp32_throughput",
    "fp32_bf16_ilp1_throughput", "fp32_bf16_ilp2_throughput",
    "fp32_bf16_ilp4_throughput", "fp32_bf16_ilp8_throughput",
    "fp32_bf16_ilp16_throughput", "fp32_bf16_ilp32_throughput",
    "fp8_pack_ilp1_throughput", "fp8_pack_ilp2_throughput",
    "fp8_pack_ilp4_throughput", "fp8_pack_ilp8_throughput",
    "fp8_pack_ilp16_throughput", "fp8_pack_ilp32_throughput",
    "fp8_unpack_ilp1_throughput", "fp8_unpack_ilp2_throughput",
    "fp8_unpack_ilp4_throughput", "fp8_unpack_ilp8_throughput",
    "fp8_unpack_ilp16_throughput", "fp8_unpack_ilp32_throughput",
    "fp4_convert_ilp1_throughput", "fp4_convert_ilp2_throughput",
    "fp4_convert_ilp4_throughput", "fp4_convert_ilp8_throughput",
    "fp4_convert_ilp16_throughput", "fp4_convert_ilp32_throughput",
    "fp6_convert_ilp1_throughput", "fp6_convert_ilp2_throughput",
    "fp6_convert_ilp4_throughput", "fp6_convert_ilp8_throughput",
    "fp6_convert_ilp16_throughput", "fp6_convert_ilp32_throughput",
    "mx_convert_ilp1_throughput", "mx_convert_ilp2_throughput",
    "mx_convert_ilp4_throughput", "mx_convert_ilp8_throughput",
    "mx_convert_ilp16_throughput", "mx_convert_ilp32_throughput",
    "s2r_ilp1_throughput", "s2r_ilp2_throughput", "s2r_ilp4_throughput",
    "s2r_ilp8_throughput", "s2r_ilp16_throughput", "s2r_ilp32_throughput",
    "bra_ilp1_throughput", "bra_ilp2_throughput", "bra_ilp4_throughput",
    "bra_ilp8_throughput", "bra_ilp16_throughput", "bra_ilp32_throughput",
};

enum class UIntOp {
  kIadd3,
  kLop3,
  kImad,
  kImadHi,
  kShf,
  kPrmt,
  kPopc,
  kFlo,
  kIsetp,
  kSel,
  kDp4a,
  kByteHalfwordSimd,
  kInt32Add,
  kInt32Mul
};
enum class UInt64Op { kInt64Add, kInt64Mul };
enum class FloatOp { kFfma, kFadd, kFmul };
enum class DoubleOp { kDadd, kDmul, kDfma };
enum class SfuOp { kMufuEx2, kMufuLg2, kMufuSin, kMufuCos, kRcp, kRsq, kSqrt };
enum class WarpOp { kShfl, kVote, kMatch, kRedux };
enum class ConvertOp {
  kFp32Fp16,
  kFp32Bf16,
  kFp8Pack,
  kFp8Unpack,
  kFp4Convert,
  kFp6Convert,
  kMxConvert
};

#define THOR_UINT_STEP(idx)                                                             \
  do {                                                                                  \
    if constexpr (OP == UIntOp::kIadd3) {                                               \
      asm volatile("add.u32 %0, %0, 1;" : "+r"(r##idx));                               \
    } else if constexpr (OP == UIntOp::kInt32Add) {                                     \
      asm volatile("add.u32 %0, %0, %1;" : "+r"(r##idx) : "r"(arg_b));                \
    } else if constexpr (OP == UIntOp::kInt32Mul) {                                     \
      asm volatile("mul.lo.u32 %0, %0, %1;" : "+r"(r##idx) : "r"(arg_a));             \
    } else if constexpr (OP == UIntOp::kLop3) {                                         \
      asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(r##idx) : "r"(mask_a),     \
                   "r"(mask_b));                                                       \
    } else if constexpr (OP == UIntOp::kImad) {                                         \
      asm volatile("mad.lo.u32 %0, %0, %1, %2;" : "+r"(r##idx) : "r"(arg_a),          \
                   "r"(arg_b));                                                        \
    } else if constexpr (OP == UIntOp::kImadHi) {                                       \
      asm volatile("mad.hi.u32 %0, %0, %1, %2;" : "+r"(r##idx) : "r"(arg_a),          \
                   "r"(arg_b));                                                        \
    } else if constexpr (OP == UIntOp::kShf) {                                          \
      asm volatile("shf.l.wrap.b32 %0, %0, %1, %2;" : "+r"(r##idx) : "r"(arg_a),     \
                   "r"(shift));                                                        \
    } else if constexpr (OP == UIntOp::kPrmt) {                                         \
      asm volatile("prmt.b32 %0, %0, %1, %2;" : "+r"(r##idx) : "r"(arg_a),           \
                   "r"(selector));                                                     \
    } else if constexpr (OP == UIntOp::kPopc) {                                         \
      asm volatile("popc.b32 %0, %0;" : "+r"(r##idx));                                \
    } else if constexpr (OP == UIntOp::kFlo) {                                          \
      asm volatile("bfind.u32 %0, %0;" : "+r"(r##idx));                               \
    } else if constexpr (OP == UIntOp::kIsetp) {                                        \
      asm volatile("{ .reg .pred p; setp.lt.u32 p, %0, %1; }" : : "r"(r##idx),         \
                   "r"(arg_a));                                                        \
    } else if constexpr (OP == UIntOp::kSel) {                                          \
      asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; selp.u32 %0, %0, %1, p; }"   \
                   : "+r"(r##idx) : "r"(arg_a));                                      \
    } else if constexpr (OP == UIntOp::kDp4a) {                                         \
      r##idx = static_cast<unsigned int>(__dp4a(static_cast<int>(r##idx),               \
                                                static_cast<int>(mask_a),               \
                                                static_cast<int>(arg_b)));              \
    } else {                                                                            \
      asm volatile("vadd4.u32.u32.u32.add %0, %0, %1, %2;" : "+r"(r##idx)              \
                   : "r"(arg_a), "r"(arg_b));                                         \
    }                                                                                   \
  } while (0)

#define THOR_UINT64_STEP(idx)                                                            \
  do {                                                                                   \
    if constexpr (OP == UInt64Op::kInt64Add) {                                           \
      asm volatile("add.u64 %0, %0, %1;" : "+l"(q##idx) : "l"(addend));                \
    } else {                                                                             \
      asm volatile("mul.lo.u64 %0, %0, %1;" : "+l"(q##idx) : "l"(mul));               \
    }                                                                                    \
  } while (0)

#define THOR_FLOAT_STEP(idx)                                                            \
  do {                                                                                  \
    if constexpr (OP == FloatOp::kFfma) {                                               \
      asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f##idx) : "f"(mul), "f"(add)); \
    } else if constexpr (OP == FloatOp::kFadd) {                                       \
      asm volatile("add.rn.f32 %0, %0, %1;" : "+f"(f##idx) : "f"(add));               \
    } else {                                                                            \
      asm volatile("mul.rn.f32 %0, %0, %1;" : "+f"(f##idx) : "f"(mul));               \
    }                                                                                   \
  } while (0)

#define THOR_DOUBLE_STEP(idx)                                                           \
  do {                                                                                  \
    if constexpr (OP == DoubleOp::kDadd) {                                              \
      asm volatile("add.rn.f64 %0, %0, %1;" : "+d"(d##idx) : "d"(add));               \
    } else if constexpr (OP == DoubleOp::kDmul) {                                       \
      asm volatile("mul.rn.f64 %0, %0, %1;" : "+d"(d##idx) : "d"(mul));               \
    } else {                                                                            \
      asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(d##idx) : "d"(mul), "d"(add)); \
    }                                                                                   \
  } while (0)

#define THOR_SFU_STEP(idx)                                                              \
  do {                                                                                  \
    if constexpr (OP == SfuOp::kMufuEx2) {                                              \
      asm volatile("ex2.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                      \
    } else if constexpr (OP == SfuOp::kMufuLg2) {                                       \
      asm volatile("lg2.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                      \
    } else if constexpr (OP == SfuOp::kMufuSin) {                                       \
      asm volatile("sin.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                      \
    } else if constexpr (OP == SfuOp::kMufuCos) {                                       \
      asm volatile("cos.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                      \
    } else if constexpr (OP == SfuOp::kRcp) {                                           \
      asm volatile("rcp.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                      \
    } else if constexpr (OP == SfuOp::kRsq) {                                           \
      asm volatile("rsqrt.approx.ftz.f32 %0, %0;" : "+f"(s##idx));                    \
    } else {                                                                            \
      asm volatile("sqrt.rn.f32 %0, %0;" : "+f"(s##idx));                             \
    }                                                                                   \
  } while (0)

#define THOR_WARP_STEP(idx)                                                             \
  do {                                                                                  \
    if constexpr (OP == WarpOp::kShfl) {                                                \
      w##idx = __shfl_sync(0xffffffffU, w##idx, 0);                                     \
    } else if constexpr (OP == WarpOp::kVote) {                                         \
      w##idx = __any_sync(0xffffffffU, w##idx & 1U);                                    \
    } else if constexpr (OP == WarpOp::kMatch) {                                        \
      w##idx = __match_any_sync(0xffffffffU, w##idx & 3U);                              \
    } else {                                                                            \
      w##idx = __reduce_add_sync(0xffffffffU, w##idx & 7U);                             \
    }                                                                                   \
  } while (0)

#define THOR_CONVERT_STEP(idx)                                                          \
  do {                                                                                  \
    if constexpr (OP == ConvertOp::kFp32Fp16) {                                         \
      asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(c##idx) : "f"(cf##idx));          \
    } else if constexpr (OP == ConvertOp::kFp32Bf16) {                                  \
      asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(c##idx) : "f"(cf##idx));         \
    } else if constexpr (OP == ConvertOp::kFp8Pack) {                                   \
      float2 values = make_float2(cf##idx, cg##idx);                                    \
      __nv_fp8x2_e4m3 packed(values);                                                   \
      c##idx = static_cast<unsigned short>(packed.__x);                                 \
    } else if constexpr (OP == ConvertOp::kFp8Unpack) {                                 \
      __nv_fp8_e4m3 packed;                                                             \
      packed.__x = static_cast<__nv_fp8_storage_t>(c##idx & 0xffU);                     \
      cf##idx = static_cast<float>(packed);                                             \
    } else if constexpr (OP == ConvertOp::kFp4Convert) {                                \
      __nv_fp4_e2m1 packed(cf##idx);                                                     \
      c##idx = static_cast<unsigned short>(packed.__x);                                 \
    } else if constexpr (OP == ConvertOp::kFp6Convert) {                                \
      __nv_fp6_e3m2 packed(cf##idx);                                                     \
      c##idx = static_cast<unsigned short>(packed.__x);                                 \
    } else {                                                                            \
      __nv_fp8_e8m0 scale(cf##idx);                                                      \
      c##idx = static_cast<unsigned short>(scale.__x);                                  \
    }                                                                                   \
  } while (0)

#define THOR_S2R_STEP(idx)                                                              \
  do {                                                                                  \
    asm volatile("{ .reg .u32 tick; mov.u32 tick, %%clock; xor.b32 %0, %0, tick; }"    \
                 : "+r"(r##idx));                                                      \
  } while (0)

#define THOR_BRA_STEP(idx)                                                              \
  do {                                                                                  \
    asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, 0; "                               \
                 "@p bra.uni L_bra_taken_" #idx "; add.u32 %0, %0, 1; "               \
                 "bra.uni L_bra_done_" #idx "; L_bra_taken_" #idx                     \
                 ": add.u32 %0, %0, 0; L_bra_done_" #idx ": }"                        \
                 : "+r"(r##idx)                                                        \
                 :                                                                      \
                 : "memory");                                                          \
  } while (0)

#define THOR_STEP_1(STEP) STEP(0)
#define THOR_STEP_2(STEP) \
  STEP(0);                \
  STEP(1)
#define THOR_STEP_4(STEP) \
  STEP(2);                \
  STEP(3)
#define THOR_STEP_8(STEP) \
  STEP(4);                \
  STEP(5);                \
  STEP(6);                \
  STEP(7)
#define THOR_STEP_16(STEP) \
  STEP(8);                 \
  STEP(9);                 \
  STEP(10);                \
  STEP(11);                \
  STEP(12);                \
  STEP(13);                \
  STEP(14);                \
  STEP(15)
#define THOR_STEP_32(STEP) \
  STEP(16);                \
  STEP(17);                \
  STEP(18);                \
  STEP(19);                \
  STEP(20);                \
  STEP(21);                \
  STEP(22);                \
  STEP(23);                \
  STEP(24);                \
  STEP(25);                \
  STEP(26);                \
  STEP(27);                \
  STEP(28);                \
  STEP(29);                \
  STEP(30);                \
  STEP(31)

template <int ILP, UIntOp OP>
__device__ __forceinline__ void uint_throughput_body(unsigned long long* cycles,
                                                     unsigned int* sink,
                                                     int payload_iterations, int reps) {
  unsigned int r0 = thor::black_box_u32(threadIdx.x + 1);
  unsigned int r1 = thor::black_box_u32(threadIdx.x + 2);
  unsigned int r2 = thor::black_box_u32(threadIdx.x + 3);
  unsigned int r3 = thor::black_box_u32(threadIdx.x + 4);
  unsigned int r4 = thor::black_box_u32(threadIdx.x + 5);
  unsigned int r5 = thor::black_box_u32(threadIdx.x + 6);
  unsigned int r6 = thor::black_box_u32(threadIdx.x + 7);
  unsigned int r7 = thor::black_box_u32(threadIdx.x + 8);
  unsigned int r8 = thor::black_box_u32(threadIdx.x + 9);
  unsigned int r9 = thor::black_box_u32(threadIdx.x + 10);
  unsigned int r10 = thor::black_box_u32(threadIdx.x + 11);
  unsigned int r11 = thor::black_box_u32(threadIdx.x + 12);
  unsigned int r12 = thor::black_box_u32(threadIdx.x + 13);
  unsigned int r13 = thor::black_box_u32(threadIdx.x + 14);
  unsigned int r14 = thor::black_box_u32(threadIdx.x + 15);
  unsigned int r15 = thor::black_box_u32(threadIdx.x + 16);
  unsigned int r16 = thor::black_box_u32(threadIdx.x + 17);
  unsigned int r17 = thor::black_box_u32(threadIdx.x + 18);
  unsigned int r18 = thor::black_box_u32(threadIdx.x + 19);
  unsigned int r19 = thor::black_box_u32(threadIdx.x + 20);
  unsigned int r20 = thor::black_box_u32(threadIdx.x + 21);
  unsigned int r21 = thor::black_box_u32(threadIdx.x + 22);
  unsigned int r22 = thor::black_box_u32(threadIdx.x + 23);
  unsigned int r23 = thor::black_box_u32(threadIdx.x + 24);
  unsigned int r24 = thor::black_box_u32(threadIdx.x + 25);
  unsigned int r25 = thor::black_box_u32(threadIdx.x + 26);
  unsigned int r26 = thor::black_box_u32(threadIdx.x + 27);
  unsigned int r27 = thor::black_box_u32(threadIdx.x + 28);
  unsigned int r28 = thor::black_box_u32(threadIdx.x + 29);
  unsigned int r29 = thor::black_box_u32(threadIdx.x + 30);
  unsigned int r30 = thor::black_box_u32(threadIdx.x + 31);
  unsigned int r31 = thor::black_box_u32(threadIdx.x + 32);
  unsigned int mask_a = thor::black_box_u32(0x5a5a5a5aU ^ threadIdx.x);
  unsigned int mask_b = thor::black_box_u32(0xa5a5a5a5U + threadIdx.x);
  unsigned int arg_a = thor::black_box_u32(0x01020304U + threadIdx.x);
  unsigned int arg_b = thor::black_box_u32(7U);
  unsigned int shift = thor::black_box_u32(threadIdx.x & 31U);
  unsigned int selector = thor::black_box_u32(0x5410U);

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_UINT_STEP);
      if constexpr (ILP >= 2) THOR_UINT_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_UINT_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_UINT_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_UINT_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_UINT_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned int total = r0;
    if constexpr (ILP >= 2) total ^= r1;
    if constexpr (ILP >= 4) total ^= r2 ^ r3;
    if constexpr (ILP >= 8) total ^= r4 ^ r5 ^ r6 ^ r7;
    if constexpr (ILP >= 16) total ^= r8 ^ r9 ^ r10 ^ r11 ^ r12 ^ r13 ^ r14 ^ r15;
    if constexpr (ILP >= 32) {
      total ^= r16 ^ r17 ^ r18 ^ r19 ^ r20 ^ r21 ^ r22 ^ r23;
      total ^= r24 ^ r25 ^ r26 ^ r27 ^ r28 ^ r29 ^ r30 ^ r31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, UInt64Op OP>
__device__ __forceinline__ void uint64_throughput_body(unsigned long long* cycles,
                                                       unsigned long long* sink,
                                                       int payload_iterations, int reps) {
  unsigned long long q0 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 1);
  unsigned long long q1 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 2);
  unsigned long long q2 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 3);
  unsigned long long q3 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 4);
  unsigned long long q4 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 5);
  unsigned long long q5 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 6);
  unsigned long long q6 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 7);
  unsigned long long q7 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 8);
  unsigned long long q8 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 9);
  unsigned long long q9 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 10);
  unsigned long long q10 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 11);
  unsigned long long q11 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 12);
  unsigned long long q12 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 13);
  unsigned long long q13 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 14);
  unsigned long long q14 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 15);
  unsigned long long q15 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 16);
  unsigned long long q16 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 17);
  unsigned long long q17 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 18);
  unsigned long long q18 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 19);
  unsigned long long q19 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 20);
  unsigned long long q20 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 21);
  unsigned long long q21 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 22);
  unsigned long long q22 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 23);
  unsigned long long q23 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 24);
  unsigned long long q24 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 25);
  unsigned long long q25 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 26);
  unsigned long long q26 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 27);
  unsigned long long q27 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 28);
  unsigned long long q28 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 29);
  unsigned long long q29 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 30);
  unsigned long long q30 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 31);
  unsigned long long q31 = 0x100000000ULL + static_cast<unsigned long long>(threadIdx.x + 32);
  unsigned long long addend =
      0x12345ULL + static_cast<unsigned long long>((threadIdx.x & 7U) + 1U);
  unsigned long long mul = 0x100000001ULL;
  asm volatile("" : "+l"(addend));
  asm volatile("" : "+l"(mul));

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_UINT64_STEP);
      if constexpr (ILP >= 2) THOR_UINT64_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_UINT64_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_UINT64_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_UINT64_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_UINT64_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned long long total = q0;
    if constexpr (ILP >= 2) total ^= q1;
    if constexpr (ILP >= 4) total ^= q2 ^ q3;
    if constexpr (ILP >= 8) total ^= q4 ^ q5 ^ q6 ^ q7;
    if constexpr (ILP >= 16) total ^= q8 ^ q9 ^ q10 ^ q11 ^ q12 ^ q13 ^ q14 ^ q15;
    if constexpr (ILP >= 32) {
      total ^= q16 ^ q17 ^ q18 ^ q19 ^ q20 ^ q21 ^ q22 ^ q23;
      total ^= q24 ^ q25 ^ q26 ^ q27 ^ q28 ^ q29 ^ q30 ^ q31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, FloatOp OP>
__device__ __forceinline__ void float_throughput_body(unsigned long long* cycles, float* sink,
                                                      int payload_iterations, int reps) {
  float f0 = thor::black_box_f32(1.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float f1 = thor::black_box_f32(1.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float f2 = thor::black_box_f32(1.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float f3 = thor::black_box_f32(1.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float f4 = thor::black_box_f32(1.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float f5 = thor::black_box_f32(1.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float f6 = thor::black_box_f32(1.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float f7 = thor::black_box_f32(1.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float f8 = thor::black_box_f32(1.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float f9 = thor::black_box_f32(1.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float f10 = thor::black_box_f32(2.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float f11 = thor::black_box_f32(2.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float f12 = thor::black_box_f32(2.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float f13 = thor::black_box_f32(2.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float f14 = thor::black_box_f32(2.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float f15 = thor::black_box_f32(2.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float f16 = thor::black_box_f32(2.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float f17 = thor::black_box_f32(2.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float f18 = thor::black_box_f32(2.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float f19 = thor::black_box_f32(2.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float f20 = thor::black_box_f32(3.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float f21 = thor::black_box_f32(3.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float f22 = thor::black_box_f32(3.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float f23 = thor::black_box_f32(3.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float f24 = thor::black_box_f32(3.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float f25 = thor::black_box_f32(3.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float f26 = thor::black_box_f32(3.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float f27 = thor::black_box_f32(3.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float f28 = thor::black_box_f32(3.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float f29 = thor::black_box_f32(3.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float f30 = thor::black_box_f32(4.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float f31 = thor::black_box_f32(4.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float mul = thor::black_box_f32(1.000001f);
  float add = thor::black_box_f32(0.000001f);

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_FLOAT_STEP);
      if constexpr (ILP >= 2) THOR_FLOAT_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_FLOAT_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_FLOAT_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_FLOAT_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_FLOAT_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    float total = f0;
    if constexpr (ILP >= 2) total += f1;
    if constexpr (ILP >= 4) total += f2 + f3;
    if constexpr (ILP >= 8) total += f4 + f5 + f6 + f7;
    if constexpr (ILP >= 16) total += f8 + f9 + f10 + f11 + f12 + f13 + f14 + f15;
    if constexpr (ILP >= 32) {
      total += f16 + f17 + f18 + f19 + f20 + f21 + f22 + f23;
      total += f24 + f25 + f26 + f27 + f28 + f29 + f30 + f31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, SfuOp OP>
__device__ __forceinline__ void sfu_throughput_body(unsigned long long* cycles, float* sink,
                                                    int payload_iterations, int reps) {
  float s0 = thor::black_box_f32(1.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float s1 = thor::black_box_f32(1.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float s2 = thor::black_box_f32(1.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float s3 = thor::black_box_f32(1.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float s4 = thor::black_box_f32(1.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float s5 = thor::black_box_f32(1.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float s6 = thor::black_box_f32(1.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float s7 = thor::black_box_f32(1.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float s8 = thor::black_box_f32(1.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float s9 = thor::black_box_f32(1.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float s10 = thor::black_box_f32(2.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float s11 = thor::black_box_f32(2.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float s12 = thor::black_box_f32(2.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float s13 = thor::black_box_f32(2.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float s14 = thor::black_box_f32(2.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float s15 = thor::black_box_f32(2.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float s16 = thor::black_box_f32(2.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float s17 = thor::black_box_f32(2.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float s18 = thor::black_box_f32(2.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float s19 = thor::black_box_f32(2.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float s20 = thor::black_box_f32(3.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float s21 = thor::black_box_f32(3.1f + static_cast<float>(threadIdx.x) * 0.001f);
  float s22 = thor::black_box_f32(3.2f + static_cast<float>(threadIdx.x) * 0.001f);
  float s23 = thor::black_box_f32(3.3f + static_cast<float>(threadIdx.x) * 0.001f);
  float s24 = thor::black_box_f32(3.4f + static_cast<float>(threadIdx.x) * 0.001f);
  float s25 = thor::black_box_f32(3.5f + static_cast<float>(threadIdx.x) * 0.001f);
  float s26 = thor::black_box_f32(3.6f + static_cast<float>(threadIdx.x) * 0.001f);
  float s27 = thor::black_box_f32(3.7f + static_cast<float>(threadIdx.x) * 0.001f);
  float s28 = thor::black_box_f32(3.8f + static_cast<float>(threadIdx.x) * 0.001f);
  float s29 = thor::black_box_f32(3.9f + static_cast<float>(threadIdx.x) * 0.001f);
  float s30 = thor::black_box_f32(4.0f + static_cast<float>(threadIdx.x) * 0.001f);
  float s31 = thor::black_box_f32(4.1f + static_cast<float>(threadIdx.x) * 0.001f);

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_SFU_STEP);
      if constexpr (ILP >= 2) THOR_SFU_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_SFU_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_SFU_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_SFU_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_SFU_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    float total = s0;
    if constexpr (ILP >= 2) total += s1;
    if constexpr (ILP >= 4) total += s2 + s3;
    if constexpr (ILP >= 8) total += s4 + s5 + s6 + s7;
    if constexpr (ILP >= 16) total += s8 + s9 + s10 + s11 + s12 + s13 + s14 + s15;
    if constexpr (ILP >= 32) {
      total += s16 + s17 + s18 + s19 + s20 + s21 + s22 + s23;
      total += s24 + s25 + s26 + s27 + s28 + s29 + s30 + s31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, DoubleOp OP>
__device__ __forceinline__ void double_throughput_body(unsigned long long* cycles, double* sink,
                                                       int payload_iterations, int reps) {
  double d0 = thor::black_box_f64(1.0 + static_cast<double>(threadIdx.x) * 0.001);
  double d1 = thor::black_box_f64(1.1 + static_cast<double>(threadIdx.x) * 0.001);
  double d2 = thor::black_box_f64(1.2 + static_cast<double>(threadIdx.x) * 0.001);
  double d3 = thor::black_box_f64(1.3 + static_cast<double>(threadIdx.x) * 0.001);
  double d4 = thor::black_box_f64(1.4 + static_cast<double>(threadIdx.x) * 0.001);
  double d5 = thor::black_box_f64(1.5 + static_cast<double>(threadIdx.x) * 0.001);
  double d6 = thor::black_box_f64(1.6 + static_cast<double>(threadIdx.x) * 0.001);
  double d7 = thor::black_box_f64(1.7 + static_cast<double>(threadIdx.x) * 0.001);
  double d8 = thor::black_box_f64(1.8 + static_cast<double>(threadIdx.x) * 0.001);
  double d9 = thor::black_box_f64(1.9 + static_cast<double>(threadIdx.x) * 0.001);
  double d10 = thor::black_box_f64(2.0 + static_cast<double>(threadIdx.x) * 0.001);
  double d11 = thor::black_box_f64(2.1 + static_cast<double>(threadIdx.x) * 0.001);
  double d12 = thor::black_box_f64(2.2 + static_cast<double>(threadIdx.x) * 0.001);
  double d13 = thor::black_box_f64(2.3 + static_cast<double>(threadIdx.x) * 0.001);
  double d14 = thor::black_box_f64(2.4 + static_cast<double>(threadIdx.x) * 0.001);
  double d15 = thor::black_box_f64(2.5 + static_cast<double>(threadIdx.x) * 0.001);
  double d16 = thor::black_box_f64(2.6 + static_cast<double>(threadIdx.x) * 0.001);
  double d17 = thor::black_box_f64(2.7 + static_cast<double>(threadIdx.x) * 0.001);
  double d18 = thor::black_box_f64(2.8 + static_cast<double>(threadIdx.x) * 0.001);
  double d19 = thor::black_box_f64(2.9 + static_cast<double>(threadIdx.x) * 0.001);
  double d20 = thor::black_box_f64(3.0 + static_cast<double>(threadIdx.x) * 0.001);
  double d21 = thor::black_box_f64(3.1 + static_cast<double>(threadIdx.x) * 0.001);
  double d22 = thor::black_box_f64(3.2 + static_cast<double>(threadIdx.x) * 0.001);
  double d23 = thor::black_box_f64(3.3 + static_cast<double>(threadIdx.x) * 0.001);
  double d24 = thor::black_box_f64(3.4 + static_cast<double>(threadIdx.x) * 0.001);
  double d25 = thor::black_box_f64(3.5 + static_cast<double>(threadIdx.x) * 0.001);
  double d26 = thor::black_box_f64(3.6 + static_cast<double>(threadIdx.x) * 0.001);
  double d27 = thor::black_box_f64(3.7 + static_cast<double>(threadIdx.x) * 0.001);
  double d28 = thor::black_box_f64(3.8 + static_cast<double>(threadIdx.x) * 0.001);
  double d29 = thor::black_box_f64(3.9 + static_cast<double>(threadIdx.x) * 0.001);
  double d30 = thor::black_box_f64(4.0 + static_cast<double>(threadIdx.x) * 0.001);
  double d31 = thor::black_box_f64(4.1 + static_cast<double>(threadIdx.x) * 0.001);
  double mul = thor::black_box_f64(1.000000000000001);
  double add = thor::black_box_f64(0.000000000000001);

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_DOUBLE_STEP);
      if constexpr (ILP >= 2) THOR_DOUBLE_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_DOUBLE_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_DOUBLE_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_DOUBLE_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_DOUBLE_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    double total = d0;
    if constexpr (ILP >= 2) total += d1;
    if constexpr (ILP >= 4) total += d2 + d3;
    if constexpr (ILP >= 8) total += d4 + d5 + d6 + d7;
    if constexpr (ILP >= 16) total += d8 + d9 + d10 + d11 + d12 + d13 + d14 + d15;
    if constexpr (ILP >= 32) {
      total += d16 + d17 + d18 + d19 + d20 + d21 + d22 + d23;
      total += d24 + d25 + d26 + d27 + d28 + d29 + d30 + d31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, WarpOp OP>
__device__ __forceinline__ void warp_throughput_body(unsigned long long* cycles,
                                                     unsigned int* sink,
                                                     int payload_iterations, int reps) {
  unsigned int w0 = thor::black_box_u32(threadIdx.x + 1);
  unsigned int w1 = thor::black_box_u32(threadIdx.x + 2);
  unsigned int w2 = thor::black_box_u32(threadIdx.x + 3);
  unsigned int w3 = thor::black_box_u32(threadIdx.x + 4);
  unsigned int w4 = thor::black_box_u32(threadIdx.x + 5);
  unsigned int w5 = thor::black_box_u32(threadIdx.x + 6);
  unsigned int w6 = thor::black_box_u32(threadIdx.x + 7);
  unsigned int w7 = thor::black_box_u32(threadIdx.x + 8);
  unsigned int w8 = thor::black_box_u32(threadIdx.x + 9);
  unsigned int w9 = thor::black_box_u32(threadIdx.x + 10);
  unsigned int w10 = thor::black_box_u32(threadIdx.x + 11);
  unsigned int w11 = thor::black_box_u32(threadIdx.x + 12);
  unsigned int w12 = thor::black_box_u32(threadIdx.x + 13);
  unsigned int w13 = thor::black_box_u32(threadIdx.x + 14);
  unsigned int w14 = thor::black_box_u32(threadIdx.x + 15);
  unsigned int w15 = thor::black_box_u32(threadIdx.x + 16);
  unsigned int w16 = thor::black_box_u32(threadIdx.x + 17);
  unsigned int w17 = thor::black_box_u32(threadIdx.x + 18);
  unsigned int w18 = thor::black_box_u32(threadIdx.x + 19);
  unsigned int w19 = thor::black_box_u32(threadIdx.x + 20);
  unsigned int w20 = thor::black_box_u32(threadIdx.x + 21);
  unsigned int w21 = thor::black_box_u32(threadIdx.x + 22);
  unsigned int w22 = thor::black_box_u32(threadIdx.x + 23);
  unsigned int w23 = thor::black_box_u32(threadIdx.x + 24);
  unsigned int w24 = thor::black_box_u32(threadIdx.x + 25);
  unsigned int w25 = thor::black_box_u32(threadIdx.x + 26);
  unsigned int w26 = thor::black_box_u32(threadIdx.x + 27);
  unsigned int w27 = thor::black_box_u32(threadIdx.x + 28);
  unsigned int w28 = thor::black_box_u32(threadIdx.x + 29);
  unsigned int w29 = thor::black_box_u32(threadIdx.x + 30);
  unsigned int w30 = thor::black_box_u32(threadIdx.x + 31);
  unsigned int w31 = thor::black_box_u32(threadIdx.x + 32);

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_WARP_STEP);
      if constexpr (ILP >= 2) THOR_WARP_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_WARP_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_WARP_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_WARP_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_WARP_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned int total = w0;
    if constexpr (ILP >= 2) total ^= w1;
    if constexpr (ILP >= 4) total ^= w2 ^ w3;
    if constexpr (ILP >= 8) total ^= w4 ^ w5 ^ w6 ^ w7;
    if constexpr (ILP >= 16) total ^= w8 ^ w9 ^ w10 ^ w11 ^ w12 ^ w13 ^ w14 ^ w15;
    if constexpr (ILP >= 32) {
      total ^= w16 ^ w17 ^ w18 ^ w19 ^ w20 ^ w21 ^ w22 ^ w23;
      total ^= w24 ^ w25 ^ w26 ^ w27 ^ w28 ^ w29 ^ w30 ^ w31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP, ConvertOp OP>
__device__ __forceinline__ void convert_throughput_body(unsigned long long* cycles,
                                                        unsigned int* sink,
                                                        int payload_iterations, int reps) {
#define THOR_DECL_CONVERT_REG(idx)                                                      \
  float cf##idx = thor::black_box_f32(1.0f + static_cast<float>((threadIdx.x + idx) & 7)); \
  float cg##idx = thor::black_box_f32(2.0f + static_cast<float>((threadIdx.x + idx) & 7)); \
  unsigned short c##idx = static_cast<unsigned short>(0x38U + ((threadIdx.x + idx) & 1U))

  THOR_DECL_CONVERT_REG(0);
  THOR_DECL_CONVERT_REG(1);
  THOR_STEP_4(THOR_DECL_CONVERT_REG);
  THOR_STEP_8(THOR_DECL_CONVERT_REG);
  THOR_STEP_16(THOR_DECL_CONVERT_REG);
  THOR_STEP_32(THOR_DECL_CONVERT_REG);

#undef THOR_DECL_CONVERT_REG

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_CONVERT_STEP);
      if constexpr (ILP >= 2) THOR_CONVERT_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_CONVERT_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_CONVERT_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_CONVERT_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_CONVERT_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned int total = static_cast<unsigned int>(c0) ^ __float_as_uint(cf0);
    if constexpr (ILP >= 2) total ^= static_cast<unsigned int>(c1) ^ __float_as_uint(cf1);
    if constexpr (ILP >= 4) total ^= static_cast<unsigned int>(c2) ^ static_cast<unsigned int>(c3);
    if constexpr (ILP >= 8) total ^= static_cast<unsigned int>(c4) ^ static_cast<unsigned int>(c5) ^
                                      static_cast<unsigned int>(c6) ^ static_cast<unsigned int>(c7);
    if constexpr (ILP >= 16) {
      total ^= static_cast<unsigned int>(c8) ^ static_cast<unsigned int>(c9) ^
               static_cast<unsigned int>(c10) ^ static_cast<unsigned int>(c11);
      total ^= static_cast<unsigned int>(c12) ^ static_cast<unsigned int>(c13) ^
               static_cast<unsigned int>(c14) ^ static_cast<unsigned int>(c15);
    }
    if constexpr (ILP >= 32) {
      total ^= static_cast<unsigned int>(c16) ^ static_cast<unsigned int>(c17) ^
               static_cast<unsigned int>(c18) ^ static_cast<unsigned int>(c19);
      total ^= static_cast<unsigned int>(c20) ^ static_cast<unsigned int>(c21) ^
               static_cast<unsigned int>(c22) ^ static_cast<unsigned int>(c23);
      total ^= static_cast<unsigned int>(c24) ^ static_cast<unsigned int>(c25) ^
               static_cast<unsigned int>(c26) ^ static_cast<unsigned int>(c27);
      total ^= static_cast<unsigned int>(c28) ^ static_cast<unsigned int>(c29) ^
               static_cast<unsigned int>(c30) ^ static_cast<unsigned int>(c31);
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP>
__device__ __forceinline__ void s2r_throughput_body(unsigned long long* cycles,
                                                    unsigned int* sink,
                                                    int payload_iterations, int reps) {
#define THOR_DECL_S2R_REG(idx) \
  unsigned int r##idx = thor::black_box_u32(threadIdx.x + idx + 1)

  THOR_DECL_S2R_REG(0);
  THOR_DECL_S2R_REG(1);
  THOR_STEP_4(THOR_DECL_S2R_REG);
  THOR_STEP_8(THOR_DECL_S2R_REG);
  THOR_STEP_16(THOR_DECL_S2R_REG);
  THOR_STEP_32(THOR_DECL_S2R_REG);

#undef THOR_DECL_S2R_REG

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_S2R_STEP);
      if constexpr (ILP >= 2) THOR_S2R_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_S2R_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_S2R_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_S2R_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_S2R_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned int total = r0;
    if constexpr (ILP >= 2) total ^= r1;
    if constexpr (ILP >= 4) total ^= r2 ^ r3;
    if constexpr (ILP >= 8) total ^= r4 ^ r5 ^ r6 ^ r7;
    if constexpr (ILP >= 16) total ^= r8 ^ r9 ^ r10 ^ r11 ^ r12 ^ r13 ^ r14 ^ r15;
    if constexpr (ILP >= 32) {
      total ^= r16 ^ r17 ^ r18 ^ r19 ^ r20 ^ r21 ^ r22 ^ r23;
      total ^= r24 ^ r25 ^ r26 ^ r27 ^ r28 ^ r29 ^ r30 ^ r31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP>
__device__ __forceinline__ void bra_throughput_body(unsigned long long* cycles,
                                                    unsigned int* sink,
                                                    int payload_iterations, int reps) {
#define THOR_DECL_BRA_REG(idx) \
  unsigned int r##idx = thor::black_box_u32(threadIdx.x + idx + 1)

  THOR_DECL_BRA_REG(0);
  THOR_DECL_BRA_REG(1);
  THOR_STEP_4(THOR_DECL_BRA_REG);
  THOR_STEP_8(THOR_DECL_BRA_REG);
  THOR_STEP_16(THOR_DECL_BRA_REG);
  THOR_STEP_32(THOR_DECL_BRA_REG);

#undef THOR_DECL_BRA_REG

  for (int rep = 0; rep < reps; ++rep) {
    thor::timing_barrier();
    unsigned long long start = thor::read_clock64();
#pragma unroll 1
    for (int i = 0; i < payload_iterations; ++i) {
      if constexpr (ILP >= 1) THOR_STEP_1(THOR_BRA_STEP);
      if constexpr (ILP >= 2) THOR_BRA_STEP(1);
      if constexpr (ILP >= 4) {
        THOR_STEP_4(THOR_BRA_STEP);
      }
      if constexpr (ILP >= 8) {
        THOR_STEP_8(THOR_BRA_STEP);
      }
      if constexpr (ILP >= 16) {
        THOR_STEP_16(THOR_BRA_STEP);
      }
      if constexpr (ILP >= 32) {
        THOR_STEP_32(THOR_BRA_STEP);
      }
    }
    unsigned long long stop = thor::read_clock64();
    unsigned int total = r0;
    if constexpr (ILP >= 2) total ^= r1;
    if constexpr (ILP >= 4) total ^= r2 ^ r3;
    if constexpr (ILP >= 8) total ^= r4 ^ r5 ^ r6 ^ r7;
    if constexpr (ILP >= 16) total ^= r8 ^ r9 ^ r10 ^ r11 ^ r12 ^ r13 ^ r14 ^ r15;
    if constexpr (ILP >= 32) {
      total ^= r16 ^ r17 ^ r18 ^ r19 ^ r20 ^ r21 ^ r22 ^ r23;
      total ^= r24 ^ r25 ^ r26 ^ r27 ^ r28 ^ r29 ^ r30 ^ r31;
    }
    if (threadIdx.x == 0) {
      cycles[rep] = stop - start;
      thor::volatile_store(sink, total);
    }
  }
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void iadd3_throughput_kernel(unsigned long long* cycles,
                                                                 unsigned int* sink,
                                                                 int payload_iterations,
                                                                 int reps) {
  uint_throughput_body<ILP, UIntOp::kIadd3>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void lop3_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kLop3>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void int32_add_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kInt32Add>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void int32_mul_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kInt32Mul>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void int64_add_throughput_kernel(
    unsigned long long* cycles, unsigned long long* sink, int payload_iterations, int reps) {
  uint64_throughput_body<ILP, UInt64Op::kInt64Add>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void int64_mul_throughput_kernel(
    unsigned long long* cycles, unsigned long long* sink, int payload_iterations, int reps) {
  uint64_throughput_body<ILP, UInt64Op::kInt64Mul>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void imad_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kImad>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void imad_hi_throughput_kernel(unsigned long long* cycles,
                                                                  unsigned int* sink,
                                                                  int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kImadHi>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void shf_throughput_kernel(unsigned long long* cycles,
                                                              unsigned int* sink,
                                                              int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kShf>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void prmt_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kPrmt>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void popc_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kPopc>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void flo_throughput_kernel(unsigned long long* cycles,
                                                              unsigned int* sink,
                                                              int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kFlo>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void isetp_throughput_kernel(unsigned long long* cycles,
                                                                unsigned int* sink,
                                                                int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kIsetp>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void sel_throughput_kernel(unsigned long long* cycles,
                                                              unsigned int* sink,
                                                              int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kSel>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void dp4a_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kDp4a>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void byte_halfword_simd_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  uint_throughput_body<ILP, UIntOp::kByteHalfwordSimd>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void ffma_throughput_kernel(unsigned long long* cycles,
                                                               float* sink,
                                                               int payload_iterations,
                                                               int reps) {
  float_throughput_body<ILP, FloatOp::kFfma>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fadd_throughput_kernel(unsigned long long* cycles,
                                                               float* sink,
                                                               int payload_iterations,
                                                               int reps) {
  float_throughput_body<ILP, FloatOp::kFadd>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fmul_throughput_kernel(unsigned long long* cycles,
                                                               float* sink,
                                                               int payload_iterations,
                                                               int reps) {
  float_throughput_body<ILP, FloatOp::kFmul>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void dadd_throughput_kernel(unsigned long long* cycles,
                                                               double* sink,
                                                               int payload_iterations,
                                                               int reps) {
  double_throughput_body<ILP, DoubleOp::kDadd>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void dmul_throughput_kernel(unsigned long long* cycles,
                                                               double* sink,
                                                               int payload_iterations,
                                                               int reps) {
  double_throughput_body<ILP, DoubleOp::kDmul>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void dfma_throughput_kernel(unsigned long long* cycles,
                                                               double* sink,
                                                               int payload_iterations,
                                                               int reps) {
  double_throughput_body<ILP, DoubleOp::kDfma>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void mufu_ex2_throughput_kernel(unsigned long long* cycles,
                                                                   float* sink,
                                                                   int payload_iterations,
                                                                   int reps) {
  sfu_throughput_body<ILP, SfuOp::kMufuEx2>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void mufu_lg2_throughput_kernel(unsigned long long* cycles,
                                                                   float* sink,
                                                                   int payload_iterations,
                                                                   int reps) {
  sfu_throughput_body<ILP, SfuOp::kMufuLg2>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void mufu_sin_throughput_kernel(unsigned long long* cycles,
                                                                   float* sink,
                                                                   int payload_iterations,
                                                                   int reps) {
  sfu_throughput_body<ILP, SfuOp::kMufuSin>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void mufu_cos_throughput_kernel(unsigned long long* cycles,
                                                                   float* sink,
                                                                   int payload_iterations,
                                                                   int reps) {
  sfu_throughput_body<ILP, SfuOp::kMufuCos>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void rcp_throughput_kernel(unsigned long long* cycles,
                                                              float* sink,
                                                              int payload_iterations, int reps) {
  sfu_throughput_body<ILP, SfuOp::kRcp>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void rsq_throughput_kernel(unsigned long long* cycles,
                                                               float* sink,
                                                               int payload_iterations, int reps) {
  sfu_throughput_body<ILP, SfuOp::kRsq>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void sqrt_throughput_kernel(unsigned long long* cycles,
                                                               float* sink,
                                                               int payload_iterations, int reps) {
  sfu_throughput_body<ILP, SfuOp::kSqrt>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void shfl_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  warp_throughput_body<ILP, WarpOp::kShfl>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void vote_throughput_kernel(unsigned long long* cycles,
                                                               unsigned int* sink,
                                                               int payload_iterations, int reps) {
  warp_throughput_body<ILP, WarpOp::kVote>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void match_throughput_kernel(unsigned long long* cycles,
                                                                unsigned int* sink,
                                                                int payload_iterations, int reps) {
  warp_throughput_body<ILP, WarpOp::kMatch>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void redux_throughput_kernel(unsigned long long* cycles,
                                                                unsigned int* sink,
                                                                int payload_iterations, int reps) {
  warp_throughput_body<ILP, WarpOp::kRedux>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp32_fp16_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp32Fp16>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp32_bf16_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp32Bf16>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp8_pack_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp8Pack>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp8_unpack_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp8Unpack>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp4_convert_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp4Convert>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void fp6_convert_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kFp6Convert>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void mx_convert_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  convert_throughput_body<ILP, ConvertOp::kMxConvert>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void s2r_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  s2r_throughput_body<ILP>(cycles, sink, payload_iterations, reps);
}

template <int ILP>
__global__ __launch_bounds__(32, 1) void bra_throughput_kernel(
    unsigned long long* cycles, unsigned int* sink, int payload_iterations, int reps) {
  bra_throughput_body<ILP>(cycles, sink, payload_iterations, reps);
}

#undef THOR_UINT_STEP
#undef THOR_UINT64_STEP
#undef THOR_FLOAT_STEP
#undef THOR_DOUBLE_STEP
#undef THOR_SFU_STEP
#undef THOR_WARP_STEP
#undef THOR_CONVERT_STEP
#undef THOR_S2R_STEP
#undef THOR_BRA_STEP
#undef THOR_STEP_1
#undef THOR_STEP_2
#undef THOR_STEP_4
#undef THOR_STEP_8
#undef THOR_STEP_16
#undef THOR_STEP_32

template <typename Sink>
void emit_case(std::ostream& out, const thor::BenchConfig& config, const std::string& case_name,
               const std::string& opcode, int ilp_chains, unsigned long long* d_cycles,
               Sink* d_sink) {
  std::vector<unsigned long long> cycles(config.reps);
  CUDA_CHECK(cudaMemcpy(cycles.data(), d_cycles, sizeof(unsigned long long) * config.reps,
                        cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(d_cycles));
  CUDA_CHECK(cudaFree(d_sink));

  int payload_instructions = config.payload_instructions * ilp_chains;
  for (int rep = 0; rep < config.reps; ++rep) {
    thor::write_latency_record(out, case_name, "ilp_throughput", config.arch, rep, cycles[rep],
                               payload_instructions, opcode, false);
  }
}

#define THOR_RUN_UINT_CASE(NAME, PREFIX, OPCODE)                                                   \
  template <int ILP>                                                                                \
  void run_##NAME##_case(std::ostream& out, const thor::BenchConfig& config) {                      \
    unsigned long long* d_cycles = nullptr;                                                         \
    unsigned int* d_sink = nullptr;                                                                 \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned int)));                                          \
    NAME##_throughput_kernel<ILP><<<1, 32>>>(d_cycles, d_sink, config.payload_instructions,         \
                                             config.reps);                                         \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, std::string(PREFIX) + "_ilp" + std::to_string(ILP) + "_throughput",    \
              OPCODE, ILP, d_cycles, d_sink);                                                       \
  }

#define THOR_RUN_UINT64_CASE(NAME, PREFIX, OPCODE)                                                 \
  template <int ILP>                                                                                \
  void run_##NAME##_case(std::ostream& out, const thor::BenchConfig& config) {                      \
    unsigned long long* d_cycles = nullptr;                                                         \
    unsigned long long* d_sink = nullptr;                                                           \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long)));                                    \
    NAME##_throughput_kernel<ILP><<<1, 32>>>(d_cycles, d_sink, config.payload_instructions,         \
                                             config.reps);                                         \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, std::string(PREFIX) + "_ilp" + std::to_string(ILP) + "_throughput",    \
              OPCODE, ILP, d_cycles, d_sink);                                                       \
  }

#define THOR_RUN_FLOAT_CASE(NAME, PREFIX, OPCODE)                                                  \
  template <int ILP>                                                                                \
  void run_##NAME##_case(std::ostream& out, const thor::BenchConfig& config) {                      \
    unsigned long long* d_cycles = nullptr;                                                         \
    float* d_sink = nullptr;                                                                        \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(float)));                                                 \
    NAME##_throughput_kernel<ILP><<<1, 32>>>(d_cycles, d_sink, config.payload_instructions,         \
                                             config.reps);                                         \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, std::string(PREFIX) + "_ilp" + std::to_string(ILP) + "_throughput",    \
              OPCODE, ILP, d_cycles, d_sink);                                                       \
  }

#define THOR_RUN_DOUBLE_CASE(NAME, PREFIX, OPCODE)                                                 \
  template <int ILP>                                                                                \
  void run_##NAME##_case(std::ostream& out, const thor::BenchConfig& config) {                      \
    unsigned long long* d_cycles = nullptr;                                                         \
    double* d_sink = nullptr;                                                                       \
    CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(unsigned long long) * config.reps));                    \
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(double)));                                                \
    NAME##_throughput_kernel<ILP><<<1, 32>>>(d_cycles, d_sink, config.payload_instructions,         \
                                             config.reps);                                         \
    CUDA_CHECK(cudaGetLastError());                                                                 \
    CUDA_CHECK(cudaDeviceSynchronize());                                                            \
    emit_case(out, config, std::string(PREFIX) + "_ilp" + std::to_string(ILP) + "_throughput",    \
              OPCODE, ILP, d_cycles, d_sink);                                                       \
  }

THOR_RUN_UINT_CASE(iadd3, "iadd3", "IADD3")
THOR_RUN_UINT_CASE(int32_add, "int32_add", "IADD3")
THOR_RUN_UINT_CASE(int32_mul, "int32_mul", "IMAD")
THOR_RUN_UINT64_CASE(int64_add, "int64_add", "IADD3")
THOR_RUN_UINT64_CASE(int64_mul, "int64_mul", "IMAD")
THOR_RUN_UINT_CASE(lop3, "lop3", "LOP3")
THOR_RUN_UINT_CASE(imad, "imad", "IMAD")
THOR_RUN_UINT_CASE(imad_hi, "imad_hi", "IMAD")
THOR_RUN_UINT_CASE(shf, "shf", "SHF")
THOR_RUN_UINT_CASE(prmt, "prmt", "PRMT")
THOR_RUN_UINT_CASE(popc, "popc", "POPC")
THOR_RUN_UINT_CASE(flo, "flo", "FLO")
THOR_RUN_UINT_CASE(isetp, "isetp", "ISETP")
THOR_RUN_UINT_CASE(sel, "sel", "SEL")
THOR_RUN_UINT_CASE(dp4a, "dp4a", "IDP")
THOR_RUN_UINT_CASE(byte_halfword_simd, "byte_halfword_simd", "IDP")
THOR_RUN_FLOAT_CASE(ffma, "ffma", "FFMA")
THOR_RUN_FLOAT_CASE(fadd, "fadd", "FADD")
THOR_RUN_FLOAT_CASE(fmul, "fmul", "FMUL")
THOR_RUN_FLOAT_CASE(mufu_ex2, "mufu_ex2", "MUFU")
THOR_RUN_FLOAT_CASE(mufu_lg2, "mufu_lg2", "MUFU")
THOR_RUN_FLOAT_CASE(mufu_sin, "mufu_sin", "MUFU")
THOR_RUN_FLOAT_CASE(mufu_cos, "mufu_cos", "MUFU")
THOR_RUN_FLOAT_CASE(rcp, "rcp", "MUFU")
THOR_RUN_FLOAT_CASE(rsq, "rsq", "MUFU")
THOR_RUN_FLOAT_CASE(sqrt, "sqrt", "MUFU")
THOR_RUN_UINT_CASE(shfl, "shfl", "SHFL")
THOR_RUN_UINT_CASE(vote, "vote", "VOTE")
THOR_RUN_UINT_CASE(match, "match", "MATCH")
THOR_RUN_UINT_CASE(redux, "redux", "REDUX")
THOR_RUN_UINT_CASE(fp32_fp16, "fp32_fp16", "F2FP")
THOR_RUN_UINT_CASE(fp32_bf16, "fp32_bf16", "F2FP")
THOR_RUN_UINT_CASE(fp8_pack, "fp8_pack", "F2FP")
THOR_RUN_UINT_CASE(fp8_unpack, "fp8_unpack", "F2FP")
THOR_RUN_UINT_CASE(fp4_convert, "fp4_convert", "F2FP")
THOR_RUN_UINT_CASE(fp6_convert, "fp6_convert", "F2FP")
THOR_RUN_UINT_CASE(mx_convert, "mx_convert", "F2FP")
THOR_RUN_UINT_CASE(s2r, "s2r", "S2UR")
THOR_RUN_UINT_CASE(bra, "bra", "BRA")
THOR_RUN_DOUBLE_CASE(dadd, "dadd", "DADD")
THOR_RUN_DOUBLE_CASE(dmul, "dmul", "DMUL")
THOR_RUN_DOUBLE_CASE(dfma, "dfma", "DFMA")

#undef THOR_RUN_UINT_CASE
#undef THOR_RUN_UINT64_CASE
#undef THOR_RUN_FLOAT_CASE
#undef THOR_RUN_DOUBLE_CASE

#define THOR_RUN_ILP_GROUP(NAME)   \
  run_##NAME##_case<1>(out, config);  \
  run_##NAME##_case<2>(out, config);  \
  run_##NAME##_case<4>(out, config);  \
  run_##NAME##_case<8>(out, config);  \
  run_##NAME##_case<16>(out, config); \
  run_##NAME##_case<32>(out, config)

void run_iadd3(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(iadd3);
}

void run_int32_add(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(int32_add);
}

void run_int32_mul(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(int32_mul);
}

void run_int64_add(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(int64_add);
}

void run_int64_mul(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(int64_mul);
}

void run_lop3(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(lop3);
}

void run_imad(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(imad);
}

void run_imad_hi(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(imad_hi);
}

void run_shf(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(shf);
}

void run_prmt(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(prmt);
}

void run_popc(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(popc);
}

void run_flo(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(flo);
}

void run_isetp(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(isetp);
}

void run_sel(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(sel);
}

void run_dp4a(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(dp4a);
}

void run_byte_halfword_simd(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(byte_halfword_simd);
}

void run_ffma(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(ffma);
}

void run_fadd(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fadd);
}

void run_fmul(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fmul);
}

void run_mufu_ex2(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(mufu_ex2);
}

void run_mufu_lg2(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(mufu_lg2);
}

void run_mufu_sin(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(mufu_sin);
}

void run_mufu_cos(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(mufu_cos);
}

void run_rcp(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(rcp);
}

void run_rsq(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(rsq);
}

void run_sqrt(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(sqrt);
}

void run_shfl(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(shfl);
}

void run_vote(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(vote);
}

void run_match(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(match);
}

void run_redux(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(redux);
}

void run_fp32_fp16(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp32_fp16);
}

void run_fp32_bf16(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp32_bf16);
}

void run_fp8_pack(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp8_pack);
}

void run_fp8_unpack(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp8_unpack);
}

void run_fp4_convert(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp4_convert);
}

void run_fp6_convert(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(fp6_convert);
}

void run_mx_convert(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(mx_convert);
}

void run_s2r(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(s2r);
}

void run_bra(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(bra);
}

void run_dadd(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(dadd);
}

void run_dmul(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(dmul);
}

void run_dfma(std::ostream& out, const thor::BenchConfig& config) {
  THOR_RUN_ILP_GROUP(dfma);
}

#undef THOR_RUN_ILP_GROUP

}  // namespace

int main(int argc, char** argv) {
  thor::BenchConfig config = thor::parse_common_args(argc, argv);
  thor::Output output(config.output);
  std::ostream& out = output.stream();

  (void)kIlpCases;
  (void)kThroughputCaseNames;
  run_iadd3(out, config);
  run_int32_add(out, config);
  run_int32_mul(out, config);
  run_int64_add(out, config);
  run_int64_mul(out, config);
  run_lop3(out, config);
  run_imad(out, config);
  run_imad_hi(out, config);
  run_shf(out, config);
  run_prmt(out, config);
  run_popc(out, config);
  run_flo(out, config);
  run_isetp(out, config);
  run_sel(out, config);
  run_dp4a(out, config);
  run_byte_halfword_simd(out, config);
  run_ffma(out, config);
  run_fadd(out, config);
  run_fmul(out, config);
  run_mufu_ex2(out, config);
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
  run_fp32_fp16(out, config);
  run_fp32_bf16(out, config);
  run_fp8_pack(out, config);
  run_fp8_unpack(out, config);
  if (config.arch == "sm_110a") {
    run_fp4_convert(out, config);
    run_fp6_convert(out, config);
    run_mx_convert(out, config);
  }
  run_s2r(out, config);
  run_bra(out, config);
  run_dadd(out, config);
  run_dmul(out, config);
  run_dfma(out, config);
  return 0;
}
