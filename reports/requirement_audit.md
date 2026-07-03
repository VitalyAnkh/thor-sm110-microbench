# Requirement Audit

- Created: `2026-07-03T07:21:03+00:00`
- Objective: `/home/vitalyr/.codex/attachments/046505e2-845f-4fd2-8fcf-16fdd6ab9963/pasted-text-1.txt`
- Latest manifest: `data/raw/phase39_all_devicequery_20260703_141926/manifest.json`
- Completion achieved: `False`
- Completion note: Scaffold, smoke evidence, SASS/web reports, latency/issue/async slices, and workload GEMM/attention slice are present, but most full research suites remain partial.

## Summary

| Status | Count |
|---|---:|
| complete | 6 |
| partial | 12 |
| missing | 0 |
| deferred | 0 |
| total | 18 |

## Next Measured Suite

- next measured suite: `latency`
- reason: latency residual rows have runtime probe evidence but no observed native opcode evidence; revisit them only when a native opcode or architecture-specific timing method is found.
- first slice: Revisit residual division, P2R, FP4/FP6, and MX rows only if a native opcode or architecture-specific timing method is found.

## Safety Gates

- `no_power_ocp_thermal_bypass`
- `no_automatic_reboot`
- `maxn_requires_explicit_user_request`
- `unsafe_sass_requires_quarantine_and_explicit_opt_in`
- `no_publish_without_confirmation`

## Requirement Items

| ID | Status | Evidence | Gaps | Next Steps |
|---|---|---|---|---|
| repo_scaffold | complete | 45 scaffold paths present | none | none |
| docker_environment | complete | Dockerfile and Jetson runtime runner scripts are present | none | none |
| host_perf_safety | complete | host_prepare_perf_mode.sh records state and avoids automatic reboot | none | none |
| device_query_environment | partial | data/raw/phase39_all_devicequery_20260703_141926/manifest.json reports device NVIDIA Thor<br>toolchain.json captured nvcc/ptxas/cuobjdump/nvdisasm/nvidia-smi<br>ldd captured for 5 key binaries<br>CUDA samples deviceQuery raw stdout captured (cuda_samples_deviceQuery_stdout.txt) | none | none |
| cmake_codegen | partial | sm_110 and sm_110a probes are recorded in manifests<br>compute_110 and compute_110a compile-only probes are recorded in manifests<br>CMake uses --keep-dir build/keep/<target> | compile artifact retention is smoke-target scoped, not every planned case | none |
| timing_statistics | partial | 326 benchmark summary rows in data/raw/phase39_all_devicequery_20260703_141926/manifest.json<br>summaries include min, median, p05/p95, stdev, and outlier_count | Only smoke cases are measured; full generated case matrix is pending<br>Thermal throttling invalidation is documented but not enforced in runner logic | none |
| sass_validation | partial | 326 rows have opcode evidence<br>1 rows have strict SASS count matches<br>data/processed/sass_manifest.json exists | Looped smoke payloads do not strict-match most expected instruction counts<br>Control-code/scheduling fields are not parsed from disassembler output<br>Unexpected helper instruction filtering is limited | none |
| full_latency_throughput | partial | 33 dependent-chain latency rows exist<br>235 BRA/DADD/DFMA/DMUL/F2FP/FADD/FFMA/FLO/FMUL/IADD3/IDP/IMAD/ISETP/LDGSTS/LOP3/MATCH/MUFU/POPC/PRMT/REDUX/S2UR/SEL/SHF/SHFL/VOTE ILP throughput rows exist<br>40 instruction compile probe rows recorded<br>46 instruction matrix status rows recorded<br>40 instruction status rows are measured<br>0 instruction status rows are compile-supported only<br>6 instruction status rows are runtime-supported only<br>0 instruction status rows are unsupported by compile probe | Compile/runtime probe coverage now exists for every instruction status row<br>Residual runtime-supported-only forms currently lack observed native SASS opcode evidence or lower through helper/software paths: INT32_DIV, INT64_DIV, P2R, FP4_CONVERT, FP6_CONVERT, MX_CONVERT | Keep residual latency rows as support evidence until a native opcode or architecture-specific measurement method is available<br>Avoid promoting software-lowered helper sequences as measured latency/throughput kernels |
| issue_pipeline_scheduler | partial | 14 issue-pipeline summary rows recorded<br>3 single-pipeline saturation rows recorded<br>2 co-issue matrix rows recorded<br>9 active-warp sweep rows recorded<br>pipeline_coissue_matrix.csv generated<br>warp_scheduler_sweep.csv generated<br>subcore_model.md generated | none | none |
| memory_hierarchy | partial | 27 global pointer-chase sweep rows<br>6 shared bank-conflict stride rows<br>300 global bandwidth raw rows<br>400 cache-operator raw rows<br>500 UVM/full-coherence access rows<br>3 PMU/perf probe rows (supported)<br>19 safe-capacity probe rows (measured, skipped_safety_cap)<br>memory_hierarchy.csv generated<br>shared_bank_conflicts.csv generated<br>bandwidth_sweep.csv generated<br>cache_operator_sweep.csv generated<br>uvm_coherence_sweep.csv generated<br>memory_pmu_perf.csv generated<br>memory_capacity_sweep.csv generated | none | none |
| async_tma_cluster | partial | 6 async feature compile/runtime probe rows recorded<br>6 async features compile/runtime-supported<br>5 async features runtime-supported<br>0 async features unsupported or unavailable<br>7 async copy measured rows recorded<br>1 mbarrier measured row recorded<br>100 cluster launch overhead rows recorded<br>1 DSMEM remote access row recorded<br>1 TMA bandwidth row recorded<br>async_tma_cluster feature matrix generated<br>async_tma_cluster raw probe JSON generated<br>async_copy_sweep.csv generated<br>async_mbarrier_cluster.csv generated<br>async_dsmem_remote.csv generated<br>async_tma_bandwidth.csv generated | none | none |
| tensorcore_low_precision | partial | 1 FP16 WMMA tensorcore row recorded<br>1 BF16 WMMA tensorcore row recorded<br>1 TF32 WMMA tensorcore row recorded<br>1 INT8 WMMA tensorcore row recorded<br>FP8 WMMA status row recorded (api_unavailable)<br>FP8 official platform support noted; current status is scoped to the WMMA API path<br>Tensorcore rows have expected SASS opcode evidence<br>tensorcore feature matrix generated<br>tensorcore latency/throughput artifact generated<br>cutlass_profiler_best.csv generated with bounded-slice status<br>CUTLASS profiler status recorded (measured)<br>1 FP8 CUTLASS Blackwell TCGen05 tensorcore row recorded<br>FP8 CUTLASS Blackwell SASS opcode evidence recorded (UTCQMMA)<br>1 FP4 CUTLASS Blackwell TCGen05 tensorcore row recorded<br>FP4 CUTLASS Blackwell SASS opcode evidence recorded (UTCOMMA)<br>1 MX CUTLASS Blackwell TCGen05 tensorcore row recorded<br>MX CUTLASS Blackwell SASS opcode evidence recorded (UTCQMMA)<br>1 sparse CUTLASS Blackwell TCGen05 tensorcore row recorded<br>sparse CUTLASS Blackwell SASS opcode evidence recorded (UTCOMMA)<br>1 FP6 CUTLASS-derived Blackwell TCGen05 tensorcore row recorded<br>FP6 CUTLASS-derived Blackwell SASS opcode evidence recorded (UTCQMMA) | none | none |
| power_thermal_model | partial | 12 power phase rows recorded<br>idle_baseline window recorded<br>load_probe window recorded<br>cooldown window recorded<br>power_model.csv generated<br>thermal guard log generated<br>12 thermal guard events recorded, 0 invalid<br>300 active-SM scaling rows recorded across 3 active-SM counts<br>600 workload-class power rows recorded across 6 classes<br>power_active_sm_scaling.csv generated<br>power_workload_classes.csv generated<br>power_rail_aggregation.csv generated<br>24 rail aggregation rows recorded, 24 measured<br>power_empirical_model.json generated<br>empirical power model fit from 10 rows | none | none |
| workload_gemm_attention | partial | 1100 workload rows recorded<br>500 cuBLAS GEMM baseline rows recorded<br>400 attention component rows recorded<br>GEMM precision/shape sweep covers 4 precisions and 2 shapes<br>200 full attention kernel rows recorded<br>Full attention kernel sweep covers 2 sequence/head shapes<br>cuBLAS GEMM baseline artifact generated<br>attention component breakdown artifact generated<br>full attention kernel artifact generated<br>workload raw JSONL artifact declared | none | none |
| report_generation | complete | reports/ and docs/ artifacts are generated from the latest scaffold manifest | none | none |
| run_entrypoints | partial | run_all supports quick, latency, issue_pipeline, async_copy_tma_cluster, workload_gemm_attention, memory, tensorcore, power, all, sm_110, sm_110a, reps, output | Full power modeling, broader tensorcore/CUTLASS, memory, async, and workload sweeps remain partial beyond bounded slices | none |
| readme_quality_gates | complete | README covers Docker, performance mode, quick/full suites, restore, report, risks, and interpretation | none | none |
| unsafe_experiment_quarantine | complete | No unsafe SASS patching experiments are present or enabled | If unsafe experiments are added later, require explicit opt-in, timeout, small inputs, and correctness checks | none |
