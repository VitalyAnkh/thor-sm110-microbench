# GEMM And Attention Workload Suite

Status: implemented slice.

This suite currently records a bounded cuBLAS FP32 SGEMM baseline and
self-contained attention component timings for QK, row max, exp2/sum, and PV.
It is intentionally a slice, not a complete workload model.

Remaining gaps include CUTLASS profiler coverage, lower-precision GEMM variants,
larger shape sweeps, full attention kernels, and ecosystem support limitations
for `sm_110`. Gaps must be recorded as limitations, not patched into unexplained
behavior.

Planned outputs:
- `gemm_baselines.csv`
- `attention_component_breakdown.csv`
