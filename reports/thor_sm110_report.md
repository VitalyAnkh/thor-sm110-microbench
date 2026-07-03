# Dissecting Jetson Thor SM_110 through Microbenchmarking

## 0. Executive Summary
- This report contains smoke-test data only unless later suites have populated the manifest.
- Architecture conclusions are limited to observed data; unmeasured features remain unknown.

## 1. Platform
- Jetson model/device: NVIDIA Thor
- Compute capability: 11.0
- nvcc: nvcc: NVIDIA (R) Cuda compiler driver
- ptxas: ptxas: NVIDIA (R) Ptx optimizing assembler
- ldd captured for key binaries: 5/5
- CUDA samples deviceQuery stdout: cuda_samples_deviceQuery_stdout.txt
- Power mode: unknown
- sm_110: supported (`-gencode=arch=compute_110,code=sm_110`)
- sm_110a: supported (`-gencode=arch=compute_110a,code=sm_110a`)
- compute_110: supported (`-gencode=arch=compute_110,code=compute_110`)
- compute_110a: supported (`-gencode=arch=compute_110a,code=compute_110a`)

## 2. Methodology
- Kernel timing uses `clock64()` records where CUDA benchmark binaries are available.
- Payload results must be tied to SASS validation before being used as conclusions.
- Summaries report min, median, p05, p95, stdev, and outlier count. Mean is not the primary latency metric.
- Thermal throttling or SASS mismatch invalidates the affected run.

### Suite Scaffold
- quick: implemented_smoke (manifest.json, summary.json, sass_manifest.json)
- latency: implemented_slice (instruction_latency_matrix.csv, instruction_throughput_matrix.csv, instruction_compile_probes.json, instruction_matrix_status.json)
- issue_pipeline: implemented_slice (pipeline_coissue_matrix.csv, warp_scheduler_sweep.csv, subcore_model.md)
- memory: implemented_slice (memory_hierarchy.csv, shared_bank_conflicts.csv, bandwidth_sweep.csv, cache_operator_sweep.csv, uvm_coherence_sweep.csv, memory_pmu_perf.csv, memory_pmu_probe.json, memory_capacity_sweep.csv)
- async_copy_tma_cluster: implemented_slice (async_tma_cluster_feature_matrix.md, async_tma_cluster_probes.json, async_copy_sweep.csv, async_mbarrier_cluster.csv, async_dsmem_remote.csv, async_tma_bandwidth.csv)
- tensorcore: implemented_slice (tensorcore_feature_matrix.md, tensorcore_latency_throughput.csv, cutlass_profiler_best.csv)
- power: implemented_probe_slice (power_model.csv, thermal_guard_log.jsonl, power_active_sm_scaling.csv, power_workload_classes.csv, power_rail_aggregation.csv, power_empirical_model.json)
- workload_gemm_attention: implemented_slice (gemm_baselines.csv, attention_component_breakdown.csv, attention_full_kernels.csv)

## 3. Instruction Latency and Throughput
| Case | Min cycles | Median cycles | Strict SASS | SASS evidence | SASS manifest |
|---|---:|---:|---|---|---|
| timer_barrier_overhead | 7.0 | 8.0 | True | S2R present (1); static 1; dynamic payload 1; strict count match | sass_manifest.json#timer_barrier_overhead |
| iadd3_dep_chain | 23567.0 | 23567.0 | False | IADD3 present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#iadd3_dep_chain |
| imad_dep_chain | 23567.0 | 23567.0 | False | IMAD present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#imad_dep_chain |
| imad_hi_dep_chain | 25615.0 | 25615.0 | False | IMAD present (6); static 6; dynamic payload 1024; strict count mismatch | sass_manifest.json#imad_hi_dep_chain |
| shf_dep_chain | 23567.0 | 23567.0 | False | SHF present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shf_dep_chain |
| prmt_dep_chain | 23567.0 | 23567.0 | False | PRMT present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#prmt_dep_chain |
| popc_dep_chain | 23567.0 | 23567.0 | False | POPC present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#popc_dep_chain |
| flo_dep_chain | 23567.0 | 23567.0 | False | FLO present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#flo_dep_chain |
| dp4a_dep_chain | 23569.0 | 23569.0 | False | IDP present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dp4a_dep_chain |
| byte_halfword_simd_dep_chain | 23569.0 | 23569.0 | False | IDP present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#byte_halfword_simd_dep_chain |
| int32_add_dep_chain | 23567.0 | 23567.0 | False | IADD3 present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#int32_add_dep_chain |
| int32_mul_dep_chain | 23567.0 | 23567.0 | False | IMAD present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#int32_mul_dep_chain |
| int64_add_dep_chain | 23567.0 | 23567.0 | False | IADD3 present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#int64_add_dep_chain |
| int64_mul_dep_chain | 25615.0 | 25615.0 | False | IMAD present (6); static 6; dynamic payload 1024; strict count mismatch | sass_manifest.json#int64_mul_dep_chain |
| dadd_dep_chain | 56337.0 | 56337.0 | False | DADD present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dadd_dep_chain |
| dmul_dep_chain | 56337.0 | 56337.0 | False | DMUL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dmul_dep_chain |
| dfma_dep_chain | 60435.0 | 60435.0 | False | DFMA present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#dfma_dep_chain |
| mufu_lg2_dep_chain | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_lg2_dep_chain |
| mufu_sin_dep_chain | 24591.0 | 24591.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_sin_dep_chain |
| mufu_cos_dep_chain | 24591.0 | 24591.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_cos_dep_chain |
| rcp_dep_chain | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#rcp_dep_chain |
| rsq_dep_chain | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#rsq_dep_chain |
| sqrt_dep_chain | 66575.0 | 66575.0 | False | MUFU present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#sqrt_dep_chain |
| shfl_dep_chain | 24591.0 | 24591.0 | False | SHFL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shfl_dep_chain |
| vote_dep_chain | 32786.0 | 32786.0 | False | VOTE present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#vote_dep_chain |
| match_dep_chain | 57327.0 | 57327.0 | False | MATCH present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#match_dep_chain |
| redux_dep_chain | 61455.0 | 61455.0 | False | REDUX present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#redux_dep_chain |
| s2r_dep_chain | 58383.0 | 58383.0 | False | S2UR present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#s2r_dep_chain |
| bra_dep_chain | 25614.0 | 25614.0 | False | BRA present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#bra_dep_chain |
| ffma_dep_chain | 23569.0 | 23569.0 | False | FFMA present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#ffma_dep_chain |
| mufu_ex2_dep_chain | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_ex2_dep_chain |
| shared_pointer_chase_stride4b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride4b |
| shared_pointer_chase_stride8b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride8b |
| shared_pointer_chase_stride16b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride16b |
| shared_pointer_chase_stride32b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride32b |
| shared_pointer_chase_stride64b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride64b |
| shared_pointer_chase_stride128b | 29706.0 | 29706.0 | False | LDS present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shared_pointer_chase_stride128b |
| global_pointer_chase_4kb_stride32b | 38988.0 | 38988.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride32b |
| global_pointer_chase_4kb_stride64b | 38972.0 | 38972.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride64b |
| global_pointer_chase_4kb_stride128b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride128b |
| global_pointer_chase_4kb_stride256b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride256b |
| global_pointer_chase_4kb_stride512b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride512b |
| global_pointer_chase_4kb_stride1024b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4kb_stride1024b |
| global_pointer_chase_16kb_stride32b | 38999.0 | 38999.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride32b |
| global_pointer_chase_16kb_stride64b | 38979.0 | 38979.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride64b |
| global_pointer_chase_16kb_stride128b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride128b |
| global_pointer_chase_16kb_stride256b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride256b |
| global_pointer_chase_16kb_stride512b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride512b |
| global_pointer_chase_16kb_stride1024b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride1024b |
| global_pointer_chase_16kb_stride4096b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_16kb_stride4096b |
| global_pointer_chase_256kb_stride32b | 189326.0 | 246435.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride32b |
| global_pointer_chase_256kb_stride64b | 218530.0 | 247466.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride64b |
| global_pointer_chase_256kb_stride128b | 191526.0 | 224381.5 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride128b |
| global_pointer_chase_256kb_stride256b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride256b |
| global_pointer_chase_256kb_stride512b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride512b |
| global_pointer_chase_256kb_stride1024b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride1024b |
| global_pointer_chase_256kb_stride4096b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_256kb_stride4096b |
| global_pointer_chase_4096kb_stride32b | 260227.0 | 260320.5 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride32b |
| global_pointer_chase_4096kb_stride64b | 261488.0 | 261517.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride64b |
| global_pointer_chase_4096kb_stride128b | 263878.0 | 263910.5 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride128b |
| global_pointer_chase_4096kb_stride256b | 263748.0 | 263780.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride256b |
| global_pointer_chase_4096kb_stride512b | 263903.0 | 263942.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride512b |
| global_pointer_chase_4096kb_stride1024b | 263864.0 | 263913.5 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride1024b |
| global_pointer_chase_4096kb_stride4096b | 38940.0 | 38940.0 | False | LDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#global_pointer_chase_4096kb_stride4096b |
| tensorcore_wmma_fp16_probe | 2.0 | 2.0 | False | HMMA present (2); static 2; dynamic payload 1; strict count mismatch | sass_manifest.json#tensorcore_wmma_fp16_probe |
| tensorcore_wmma_bf16_probe | 2.0 | 2.0 | False | HMMA present (2); static 2; dynamic payload 1; strict count mismatch | sass_manifest.json#tensorcore_wmma_bf16_probe |
| tensorcore_wmma_tf32_probe | 2.0 | 2.0 | False | HMMA present (6); static 6; dynamic payload 1; strict count mismatch | sass_manifest.json#tensorcore_wmma_tf32_probe |
| tensorcore_wmma_int8_probe | 2.0 | 2.0 | False | IMMA present (3); static 3; dynamic payload 1; strict count mismatch | sass_manifest.json#tensorcore_wmma_int8_probe |
| iadd3_ilp1_throughput | 23567.0 | 23567.0 | False | IADD3 present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#iadd3_ilp1_throughput |
| iadd3_ilp2_throughput | 23567.0 | 23567.0 | False | IADD3 present (6); static 6; dynamic payload 2048; strict count mismatch | sass_manifest.json#iadd3_ilp2_throughput |
| iadd3_ilp4_throughput | 23567.0 | 23567.0 | False | IADD3 present (10); static 10; dynamic payload 4096; strict count mismatch | sass_manifest.json#iadd3_ilp4_throughput |
| iadd3_ilp8_throughput | 28686.0 | 28686.0 | False | IADD3 present (18); static 18; dynamic payload 8192; strict count mismatch | sass_manifest.json#iadd3_ilp8_throughput |
| iadd3_ilp16_throughput | 45070.0 | 45070.0 | False | IADD3 present (34); static 34; dynamic payload 16384; strict count mismatch | sass_manifest.json#iadd3_ilp16_throughput |
| iadd3_ilp32_throughput | 77838.0 | 77838.0 | False | IADD3 present (66); static 66; dynamic payload 32768; strict count mismatch | sass_manifest.json#iadd3_ilp32_throughput |
| int32_add_ilp1_throughput | 23567.0 | 23567.0 | False | IADD3 present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#int32_add_ilp1_throughput |
| int32_add_ilp2_throughput | 23567.0 | 23567.0 | False | IADD3 present (6); static 6; dynamic payload 2048; strict count mismatch | sass_manifest.json#int32_add_ilp2_throughput |
| int32_add_ilp4_throughput | 23567.0 | 23567.0 | False | IADD3 present (10); static 10; dynamic payload 4096; strict count mismatch | sass_manifest.json#int32_add_ilp4_throughput |
| int32_add_ilp8_throughput | 28686.0 | 28686.0 | False | IADD3 present (18); static 18; dynamic payload 8192; strict count mismatch | sass_manifest.json#int32_add_ilp8_throughput |
| int32_add_ilp16_throughput | 45070.0 | 45070.0 | False | IADD3 present (34); static 34; dynamic payload 16384; strict count mismatch | sass_manifest.json#int32_add_ilp16_throughput |
| int32_add_ilp32_throughput | 77838.0 | 77838.0 | False | IADD3 present (66); static 66; dynamic payload 32768; strict count mismatch | sass_manifest.json#int32_add_ilp32_throughput |
| int32_mul_ilp1_throughput | 23567.0 | 23567.0 | False | IMAD present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#int32_mul_ilp1_throughput |
| int32_mul_ilp2_throughput | 23567.0 | 23567.0 | False | IMAD present (5); static 5; dynamic payload 2048; strict count mismatch | sass_manifest.json#int32_mul_ilp2_throughput |
| int32_mul_ilp4_throughput | 23567.0 | 23567.0 | False | IMAD present (7); static 7; dynamic payload 4096; strict count mismatch | sass_manifest.json#int32_mul_ilp4_throughput |
| int32_mul_ilp8_throughput | 26640.0 | 26640.0 | False | IMAD present (11); static 11; dynamic payload 8192; strict count mismatch | sass_manifest.json#int32_mul_ilp8_throughput |
| int32_mul_ilp16_throughput | 43024.0 | 43024.0 | False | IMAD present (19); static 19; dynamic payload 16384; strict count mismatch | sass_manifest.json#int32_mul_ilp16_throughput |
| int32_mul_ilp32_throughput | 75792.0 | 75792.0 | False | IMAD present (35); static 35; dynamic payload 32768; strict count mismatch | sass_manifest.json#int32_mul_ilp32_throughput |
| int64_add_ilp1_throughput | 23567.0 | 23567.0 | False | IADD3 present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#int64_add_ilp1_throughput |
| int64_add_ilp2_throughput | 23567.0 | 23567.0 | False | IADD3 present (7); static 7; dynamic payload 2048; strict count mismatch | sass_manifest.json#int64_add_ilp2_throughput |
| int64_add_ilp4_throughput | 23569.0 | 23569.0 | False | IADD3 present (11); static 11; dynamic payload 4096; strict count mismatch | sass_manifest.json#int64_add_ilp4_throughput |
| int64_add_ilp8_throughput | 31761.0 | 31761.0 | False | IADD3 present (19); static 19; dynamic payload 8192; strict count mismatch | sass_manifest.json#int64_add_ilp8_throughput |
| int64_add_ilp16_throughput | 49168.0 | 49168.0 | False | IADD3 present (35); static 35; dynamic payload 16384; strict count mismatch | sass_manifest.json#int64_add_ilp16_throughput |
| int64_add_ilp32_throughput | 81936.0 | 81936.0 | False | IADD3 present (67); static 67; dynamic payload 32768; strict count mismatch | sass_manifest.json#int64_add_ilp32_throughput |
| int64_mul_ilp1_throughput | 25615.0 | 25615.0 | False | IMAD present (6); static 6; dynamic payload 1024; strict count mismatch | sass_manifest.json#int64_mul_ilp1_throughput |
| int64_mul_ilp2_throughput | 27663.0 | 27663.0 | False | IMAD present (9); static 9; dynamic payload 2048; strict count mismatch | sass_manifest.json#int64_mul_ilp2_throughput |
| int64_mul_ilp4_throughput | 45070.0 | 45070.0 | False | IMAD present (15); static 15; dynamic payload 4096; strict count mismatch | sass_manifest.json#int64_mul_ilp4_throughput |
| int64_mul_ilp8_throughput | 77838.0 | 77838.0 | False | IMAD present (27); static 27; dynamic payload 8192; strict count mismatch | sass_manifest.json#int64_mul_ilp8_throughput |
| int64_mul_ilp16_throughput | 143374.0 | 143374.0 | False | IMAD present (51); static 51; dynamic payload 16384; strict count mismatch | sass_manifest.json#int64_mul_ilp16_throughput |
| int64_mul_ilp32_throughput | 273422.0 | 273422.0 | False | IMAD present (99); static 99; dynamic payload 32768; strict count mismatch | sass_manifest.json#int64_mul_ilp32_throughput |
| lop3_ilp1_throughput | 23567.0 | 23567.0 | False | LOP3 present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#lop3_ilp1_throughput |
| lop3_ilp2_throughput | 23567.0 | 23567.0 | False | LOP3 present (4); static 4; dynamic payload 2048; strict count mismatch | sass_manifest.json#lop3_ilp2_throughput |
| lop3_ilp4_throughput | 23567.0 | 23567.0 | False | LOP3 present (7); static 7; dynamic payload 4096; strict count mismatch | sass_manifest.json#lop3_ilp4_throughput |
| lop3_ilp8_throughput | 26640.0 | 26640.0 | False | LOP3 present (13); static 13; dynamic payload 8192; strict count mismatch | sass_manifest.json#lop3_ilp8_throughput |
| lop3_ilp16_throughput | 43024.0 | 43024.0 | False | LOP3 present (25); static 25; dynamic payload 16384; strict count mismatch | sass_manifest.json#lop3_ilp16_throughput |
| lop3_ilp32_throughput | 75792.0 | 75792.0 | False | LOP3 present (49); static 49; dynamic payload 32768; strict count mismatch | sass_manifest.json#lop3_ilp32_throughput |
| imad_ilp1_throughput | 23567.0 | 23567.0 | False | IMAD present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#imad_ilp1_throughput |
| imad_ilp2_throughput | 23567.0 | 23567.0 | False | IMAD present (5); static 5; dynamic payload 2048; strict count mismatch | sass_manifest.json#imad_ilp2_throughput |
| imad_ilp4_throughput | 23567.0 | 23567.0 | False | IMAD present (7); static 7; dynamic payload 4096; strict count mismatch | sass_manifest.json#imad_ilp4_throughput |
| imad_ilp8_throughput | 26640.0 | 26640.0 | False | IMAD present (11); static 11; dynamic payload 8192; strict count mismatch | sass_manifest.json#imad_ilp8_throughput |
| imad_ilp16_throughput | 43024.0 | 43024.0 | False | IMAD present (19); static 19; dynamic payload 16384; strict count mismatch | sass_manifest.json#imad_ilp16_throughput |
| imad_ilp32_throughput | 75792.0 | 75792.0 | False | IMAD present (35); static 35; dynamic payload 32768; strict count mismatch | sass_manifest.json#imad_ilp32_throughput |
| imad_hi_ilp1_throughput | 25615.0 | 25615.0 | False | IMAD present (6); static 6; dynamic payload 1024; strict count mismatch | sass_manifest.json#imad_hi_ilp1_throughput |
| imad_hi_ilp2_throughput | 28688.0 | 28688.0 | False | IMAD present (9); static 9; dynamic payload 2048; strict count mismatch | sass_manifest.json#imad_hi_ilp2_throughput |
| imad_hi_ilp4_throughput | 47120.0 | 47120.0 | False | IMAD present (12); static 12; dynamic payload 4096; strict count mismatch | sass_manifest.json#imad_hi_ilp4_throughput |
| imad_hi_ilp8_throughput | 71696.0 | 71696.0 | False | IMAD present (17); static 17; dynamic payload 8192; strict count mismatch | sass_manifest.json#imad_hi_ilp8_throughput |
| imad_hi_ilp16_throughput | 126992.0 | 126992.0 | False | IMAD present (29); static 29; dynamic payload 16384; strict count mismatch | sass_manifest.json#imad_hi_ilp16_throughput |
| imad_hi_ilp32_throughput | 225296.0 | 225296.0 | False | IMAD present (45); static 45; dynamic payload 32768; strict count mismatch | sass_manifest.json#imad_hi_ilp32_throughput |
| shf_ilp1_throughput | 23567.0 | 23567.0 | False | SHF present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shf_ilp1_throughput |
| shf_ilp2_throughput | 23567.0 | 23567.0 | False | SHF present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#shf_ilp2_throughput |
| shf_ilp4_throughput | 23567.0 | 23567.0 | False | SHF present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#shf_ilp4_throughput |
| shf_ilp8_throughput | 26640.0 | 26640.0 | False | SHF present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#shf_ilp8_throughput |
| shf_ilp16_throughput | 43024.0 | 43024.0 | False | SHF present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#shf_ilp16_throughput |
| shf_ilp32_throughput | 75792.0 | 75792.0 | False | SHF present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#shf_ilp32_throughput |
| prmt_ilp1_throughput | 23567.0 | 23567.0 | False | PRMT present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#prmt_ilp1_throughput |
| prmt_ilp2_throughput | 23567.0 | 23567.0 | False | PRMT present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#prmt_ilp2_throughput |
| prmt_ilp4_throughput | 23567.0 | 23567.0 | False | PRMT present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#prmt_ilp4_throughput |
| prmt_ilp8_throughput | 26640.0 | 26640.0 | False | PRMT present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#prmt_ilp8_throughput |
| prmt_ilp16_throughput | 43024.0 | 43024.0 | False | PRMT present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#prmt_ilp16_throughput |
| prmt_ilp32_throughput | 75792.0 | 75792.0 | False | PRMT present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#prmt_ilp32_throughput |
| popc_ilp1_throughput | 23567.0 | 23567.0 | False | POPC present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#popc_ilp1_throughput |
| popc_ilp2_throughput | 23567.0 | 23567.0 | False | POPC present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#popc_ilp2_throughput |
| popc_ilp4_throughput | 32779.0 | 32779.0 | False | POPC present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#popc_ilp4_throughput |
| popc_ilp8_throughput | 75773.0 | 75773.0 | False | POPC present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#popc_ilp8_throughput |
| popc_ilp16_throughput | 141308.0 | 141308.0 | False | POPC present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#popc_ilp16_throughput |
| popc_ilp32_throughput | 272380.0 | 272380.0 | False | POPC present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#popc_ilp32_throughput |
| flo_ilp1_throughput | 23567.0 | 23567.0 | False | FLO present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#flo_ilp1_throughput |
| flo_ilp2_throughput | 23567.0 | 23567.0 | False | FLO present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#flo_ilp2_throughput |
| flo_ilp4_throughput | 32779.0 | 32779.0 | False | FLO present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#flo_ilp4_throughput |
| flo_ilp8_throughput | 75773.0 | 75773.0 | False | FLO present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#flo_ilp8_throughput |
| flo_ilp16_throughput | 141308.0 | 141308.0 | False | FLO present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#flo_ilp16_throughput |
| flo_ilp32_throughput | 272380.0 | 272380.0 | False | FLO present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#flo_ilp32_throughput |
| isetp_ilp1_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 1024; strict count mismatch | sass_manifest.json#isetp_ilp1_throughput |
| isetp_ilp2_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 2048; strict count mismatch | sass_manifest.json#isetp_ilp2_throughput |
| isetp_ilp4_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 4096; strict count mismatch | sass_manifest.json#isetp_ilp4_throughput |
| isetp_ilp8_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 8192; strict count mismatch | sass_manifest.json#isetp_ilp8_throughput |
| isetp_ilp16_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 16384; strict count mismatch | sass_manifest.json#isetp_ilp16_throughput |
| isetp_ilp32_throughput | 2.0 | 2.0 | False | ISETP present (3); static 3; dynamic payload 32768; strict count mismatch | sass_manifest.json#isetp_ilp32_throughput |
| sel_ilp1_throughput | 23567.0 | 23567.0 | False | SEL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#sel_ilp1_throughput |
| sel_ilp2_throughput | 23567.0 | 23567.0 | False | SEL present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#sel_ilp2_throughput |
| sel_ilp4_throughput | 26640.0 | 26640.0 | False | SEL present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#sel_ilp4_throughput |
| sel_ilp8_throughput | 43024.0 | 43024.0 | False | SEL present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#sel_ilp8_throughput |
| sel_ilp16_throughput | 75792.0 | 75792.0 | False | SEL present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#sel_ilp16_throughput |
| sel_ilp32_throughput | 140304.0 | 140304.0 | False | SEL present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#sel_ilp32_throughput |
| dp4a_ilp1_throughput | 23569.0 | 23569.0 | False | IDP present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dp4a_ilp1_throughput |
| dp4a_ilp2_throughput | 23569.0 | 23569.0 | False | IDP present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#dp4a_ilp2_throughput |
| dp4a_ilp4_throughput | 23569.0 | 23569.0 | False | IDP present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#dp4a_ilp4_throughput |
| dp4a_ilp8_throughput | 26642.0 | 26642.0 | False | IDP present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#dp4a_ilp8_throughput |
| dp4a_ilp16_throughput | 47120.0 | 47120.0 | False | IDP present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#dp4a_ilp16_throughput |
| dp4a_ilp32_throughput | 79888.0 | 79888.0 | False | IDP present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#dp4a_ilp32_throughput |
| byte_halfword_simd_ilp1_throughput | 23569.0 | 23569.0 | False | IDP present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp1_throughput |
| byte_halfword_simd_ilp2_throughput | 23572.0 | 23572.0 | False | IDP present (3); static 3; dynamic payload 2048; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp2_throughput |
| byte_halfword_simd_ilp4_throughput | 26643.0 | 26643.0 | False | IDP present (5); static 5; dynamic payload 4096; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp4_throughput |
| byte_halfword_simd_ilp8_throughput | 40980.0 | 40980.0 | False | IDP present (9); static 9; dynamic payload 8192; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp8_throughput |
| byte_halfword_simd_ilp16_throughput | 69652.0 | 69652.0 | False | IDP present (17); static 17; dynamic payload 16384; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp16_throughput |
| byte_halfword_simd_ilp32_throughput | 133140.0 | 133140.0 | False | IDP present (33); static 33; dynamic payload 32768; strict count mismatch | sass_manifest.json#byte_halfword_simd_ilp32_throughput |
| ffma_ilp1_throughput | 23569.0 | 23569.0 | False | FFMA present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#ffma_ilp1_throughput |
| ffma_ilp2_throughput | 23569.0 | 23569.0 | False | FFMA present (4); static 4; dynamic payload 2048; strict count mismatch | sass_manifest.json#ffma_ilp2_throughput |
| ffma_ilp4_throughput | 23569.0 | 23569.0 | False | FFMA present (8); static 8; dynamic payload 4096; strict count mismatch | sass_manifest.json#ffma_ilp4_throughput |
| ffma_ilp8_throughput | 23569.0 | 23569.0 | False | FFMA present (16); static 16; dynamic payload 8192; strict count mismatch | sass_manifest.json#ffma_ilp8_throughput |
| ffma_ilp16_throughput | 32784.0 | 32784.0 | False | FFMA present (32); static 32; dynamic payload 16384; strict count mismatch | sass_manifest.json#ffma_ilp16_throughput |
| ffma_ilp32_throughput | 49168.0 | 49168.0 | False | FFMA present (64); static 64; dynamic payload 32768; strict count mismatch | sass_manifest.json#ffma_ilp32_throughput |
| fadd_ilp1_throughput | 23567.0 | 23567.0 | False | FADD present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#fadd_ilp1_throughput |
| fadd_ilp2_throughput | 23567.0 | 23567.0 | False | FADD present (3); static 3; dynamic payload 2048; strict count mismatch | sass_manifest.json#fadd_ilp2_throughput |
| fadd_ilp4_throughput | 23567.0 | 23567.0 | False | FADD present (7); static 7; dynamic payload 4096; strict count mismatch | sass_manifest.json#fadd_ilp4_throughput |
| fadd_ilp8_throughput | 23567.0 | 23567.0 | False | FADD present (15); static 15; dynamic payload 8192; strict count mismatch | sass_manifest.json#fadd_ilp8_throughput |
| fadd_ilp16_throughput | 28688.0 | 28688.0 | False | FADD present (31); static 31; dynamic payload 16384; strict count mismatch | sass_manifest.json#fadd_ilp16_throughput |
| fadd_ilp32_throughput | 45072.0 | 45072.0 | False | FADD present (63); static 63; dynamic payload 32768; strict count mismatch | sass_manifest.json#fadd_ilp32_throughput |
| fmul_ilp1_throughput | 23567.0 | 23567.0 | False | FMUL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#fmul_ilp1_throughput |
| fmul_ilp2_throughput | 23567.0 | 23567.0 | False | FMUL present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#fmul_ilp2_throughput |
| fmul_ilp4_throughput | 23567.0 | 23567.0 | False | FMUL present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#fmul_ilp4_throughput |
| fmul_ilp8_throughput | 23567.0 | 23567.0 | False | FMUL present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#fmul_ilp8_throughput |
| fmul_ilp16_throughput | 28688.0 | 28688.0 | False | FMUL present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#fmul_ilp16_throughput |
| fmul_ilp32_throughput | 45072.0 | 45072.0 | False | FMUL present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#fmul_ilp32_throughput |
| mufu_ex2_ilp1_throughput | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_ex2_ilp1_throughput |
| mufu_ex2_ilp2_throughput | 23567.0 | 23567.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#mufu_ex2_ilp2_throughput |
| mufu_ex2_ilp4_throughput | 28687.0 | 28687.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#mufu_ex2_ilp4_throughput |
| mufu_ex2_ilp8_throughput | 43021.0 | 43021.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#mufu_ex2_ilp8_throughput |
| mufu_ex2_ilp16_throughput | 75788.0 | 75788.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#mufu_ex2_ilp16_throughput |
| mufu_ex2_ilp32_throughput | 141324.0 | 141324.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#mufu_ex2_ilp32_throughput |
| mufu_lg2_ilp1_throughput | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_lg2_ilp1_throughput |
| mufu_lg2_ilp2_throughput | 23567.0 | 23567.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#mufu_lg2_ilp2_throughput |
| mufu_lg2_ilp4_throughput | 32779.0 | 32779.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#mufu_lg2_ilp4_throughput |
| mufu_lg2_ilp8_throughput | 75773.0 | 75773.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#mufu_lg2_ilp8_throughput |
| mufu_lg2_ilp16_throughput | 141308.0 | 141308.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#mufu_lg2_ilp16_throughput |
| mufu_lg2_ilp32_throughput | 272380.0 | 272380.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#mufu_lg2_ilp32_throughput |
| mufu_sin_ilp1_throughput | 24591.0 | 24591.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_sin_ilp1_throughput |
| mufu_sin_ilp2_throughput | 31754.0 | 31754.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#mufu_sin_ilp2_throughput |
| mufu_sin_ilp4_throughput | 46083.0 | 46083.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#mufu_sin_ilp4_throughput |
| mufu_sin_ilp8_throughput | 84988.0 | 84988.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#mufu_sin_ilp8_throughput |
| mufu_sin_ilp16_throughput | 158715.0 | 158715.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#mufu_sin_ilp16_throughput |
| mufu_sin_ilp32_throughput | 306171.0 | 306171.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#mufu_sin_ilp32_throughput |
| mufu_cos_ilp1_throughput | 24591.0 | 24591.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#mufu_cos_ilp1_throughput |
| mufu_cos_ilp2_throughput | 31754.0 | 31754.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#mufu_cos_ilp2_throughput |
| mufu_cos_ilp4_throughput | 46083.0 | 46083.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#mufu_cos_ilp4_throughput |
| mufu_cos_ilp8_throughput | 84988.0 | 84988.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#mufu_cos_ilp8_throughput |
| mufu_cos_ilp16_throughput | 158715.0 | 158715.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#mufu_cos_ilp16_throughput |
| mufu_cos_ilp32_throughput | 306171.0 | 306171.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#mufu_cos_ilp32_throughput |
| rcp_ilp1_throughput | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#rcp_ilp1_throughput |
| rcp_ilp2_throughput | 23567.0 | 23567.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#rcp_ilp2_throughput |
| rcp_ilp4_throughput | 32779.0 | 32779.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#rcp_ilp4_throughput |
| rcp_ilp8_throughput | 75773.0 | 75773.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#rcp_ilp8_throughput |
| rcp_ilp16_throughput | 141308.0 | 141308.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#rcp_ilp16_throughput |
| rcp_ilp32_throughput | 272380.0 | 272380.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#rcp_ilp32_throughput |
| rsq_ilp1_throughput | 23567.0 | 23567.0 | False | MUFU present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#rsq_ilp1_throughput |
| rsq_ilp2_throughput | 23567.0 | 23567.0 | False | MUFU present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#rsq_ilp2_throughput |
| rsq_ilp4_throughput | 32779.0 | 32779.0 | False | MUFU present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#rsq_ilp4_throughput |
| rsq_ilp8_throughput | 75773.0 | 75773.0 | False | MUFU present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#rsq_ilp8_throughput |
| rsq_ilp16_throughput | 141308.0 | 141308.0 | False | MUFU present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#rsq_ilp16_throughput |
| rsq_ilp32_throughput | 272380.0 | 272380.0 | False | MUFU present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#rsq_ilp32_throughput |
| sqrt_ilp1_throughput | 66575.0 | 66575.0 | False | MUFU present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#sqrt_ilp1_throughput |
| sqrt_ilp2_throughput | 124943.0 | 124943.0 | False | MUFU present (3); static 3; dynamic payload 2048; strict count mismatch | sass_manifest.json#sqrt_ilp2_throughput |
| sqrt_ilp4_throughput | 237583.0 | 237583.0 | False | MUFU present (5); static 5; dynamic payload 4096; strict count mismatch | sass_manifest.json#sqrt_ilp4_throughput |
| sqrt_ilp8_throughput | 462863.0 | 462863.0 | False | MUFU present (9); static 9; dynamic payload 8192; strict count mismatch | sass_manifest.json#sqrt_ilp8_throughput |
| sqrt_ilp16_throughput | 915471.0 | 915471.0 | False | MUFU present (17); static 17; dynamic payload 16384; strict count mismatch | sass_manifest.json#sqrt_ilp16_throughput |
| sqrt_ilp32_throughput | 1833986.0 | 1833986.0 | False | MUFU present (33); static 33; dynamic payload 32768; strict count mismatch | sass_manifest.json#sqrt_ilp32_throughput |
| shfl_ilp1_throughput | 24591.0 | 24591.0 | False | SHFL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#shfl_ilp1_throughput |
| shfl_ilp2_throughput | 24591.0 | 24591.0 | False | SHFL present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#shfl_ilp2_throughput |
| shfl_ilp4_throughput | 24591.0 | 24591.0 | False | SHFL present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#shfl_ilp4_throughput |
| shfl_ilp8_throughput | 53250.0 | 53250.0 | False | SHFL present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#shfl_ilp8_throughput |
| shfl_ilp16_throughput | 86018.0 | 86018.0 | False | SHFL present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#shfl_ilp16_throughput |
| shfl_ilp32_throughput | 151554.0 | 151554.0 | False | SHFL present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#shfl_ilp32_throughput |
| vote_ilp1_throughput | 32786.0 | 32786.0 | False | VOTE present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#vote_ilp1_throughput |
| vote_ilp2_throughput | 34834.0 | 34834.0 | False | VOTE present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#vote_ilp2_throughput |
| vote_ilp4_throughput | 47120.0 | 47120.0 | False | VOTE present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#vote_ilp4_throughput |
| vote_ilp8_throughput | 76814.0 | 76814.0 | False | VOTE present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#vote_ilp8_throughput |
| vote_ilp16_throughput | 142350.0 | 142350.0 | False | VOTE present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#vote_ilp16_throughput |
| vote_ilp32_throughput | 273422.0 | 273422.0 | False | VOTE present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#vote_ilp32_throughput |
| match_ilp1_throughput | 57327.0 | 57327.0 | False | MATCH present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#match_ilp1_throughput |
| match_ilp2_throughput | 63466.0 | 63466.0 | False | MATCH present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#match_ilp2_throughput |
| match_ilp4_throughput | 76807.0 | 76807.0 | False | MATCH present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#match_ilp4_throughput |
| match_ilp8_throughput | 115713.0 | 115713.0 | False | MATCH present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#match_ilp8_throughput |
| match_ilp16_throughput | 181224.0 | 181224.0 | False | MATCH present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#match_ilp16_throughput |
| match_ilp32_throughput | 312296.0 | 312296.0 | False | MATCH present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#match_ilp32_throughput |
| redux_ilp1_throughput | 61455.0 | 61455.0 | False | REDUX present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#redux_ilp1_throughput |
| redux_ilp2_throughput | 62480.0 | 62480.0 | False | REDUX present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#redux_ilp2_throughput |
| redux_ilp4_throughput | 79888.0 | 79888.0 | False | REDUX present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#redux_ilp4_throughput |
| redux_ilp8_throughput | 128014.0 | 128014.0 | False | REDUX present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#redux_ilp8_throughput |
| redux_ilp16_throughput | 220174.0 | 220174.0 | False | REDUX present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#redux_ilp16_throughput |
| redux_ilp32_throughput | 403470.0 | 403470.0 | False | REDUX present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#redux_ilp32_throughput |
| fp32_fp16_ilp1_throughput | 22.0 | 22.0 | False | F2FP present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp32_fp16_ilp1_throughput |
| fp32_fp16_ilp2_throughput | 26.0 | 26.0 | False | F2FP present (1); static 1; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp32_fp16_ilp2_throughput |
| fp32_fp16_ilp4_throughput | 28.0 | 28.0 | False | F2FP present (2); static 2; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp32_fp16_ilp4_throughput |
| fp32_fp16_ilp8_throughput | 36.0 | 36.0 | False | F2FP present (4); static 4; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp32_fp16_ilp8_throughput |
| fp32_fp16_ilp16_throughput | 52.0 | 52.0 | False | F2FP present (4); static 4; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp32_fp16_ilp16_throughput |
| fp32_fp16_ilp32_throughput | 84.0 | 84.0 | False | F2FP present (4); static 4; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp32_fp16_ilp32_throughput |
| fp32_bf16_ilp1_throughput | 22.0 | 22.0 | False | F2FP present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp32_bf16_ilp1_throughput |
| fp32_bf16_ilp2_throughput | 26.0 | 26.0 | False | F2FP present (1); static 1; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp32_bf16_ilp2_throughput |
| fp32_bf16_ilp4_throughput | 28.0 | 28.0 | False | F2FP present (2); static 2; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp32_bf16_ilp4_throughput |
| fp32_bf16_ilp8_throughput | 36.0 | 36.0 | False | F2FP present (4); static 4; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp32_bf16_ilp8_throughput |
| fp32_bf16_ilp16_throughput | 52.0 | 52.0 | False | F2FP present (4); static 4; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp32_bf16_ilp16_throughput |
| fp32_bf16_ilp32_throughput | 84.0 | 84.0 | False | F2FP present (4); static 4; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp32_bf16_ilp32_throughput |
| fp8_pack_ilp1_throughput | 8.0 | 9.5 | False | F2FP present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp8_pack_ilp1_throughput |
| fp8_pack_ilp2_throughput | 13.0 | 14.0 | False | F2FP present (10); static 10; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp8_pack_ilp2_throughput |
| fp8_pack_ilp4_throughput | 18.0 | 21.0 | False | F2FP present (20); static 20; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp8_pack_ilp4_throughput |
| fp8_pack_ilp8_throughput | 39.0 | 40.0 | False | F2FP present (40); static 40; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp8_pack_ilp8_throughput |
| fp8_pack_ilp16_throughput | 55.0 | 56.0 | False | F2FP present (40); static 40; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp8_pack_ilp16_throughput |
| fp8_pack_ilp32_throughput | 87.0 | 91.0 | False | F2FP present (24); static 24; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp8_pack_ilp32_throughput |
| fp8_unpack_ilp1_throughput | 8.0 | 9.0 | False | F2FP present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp8_unpack_ilp1_throughput |
| fp8_unpack_ilp2_throughput | 12.0 | 13.5 | False | F2FP present (10); static 10; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp8_unpack_ilp2_throughput |
| fp8_unpack_ilp4_throughput | 12.0 | 13.5 | False | F2FP present (10); static 10; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp8_unpack_ilp4_throughput |
| fp8_unpack_ilp8_throughput | 12.0 | 13.5 | False | F2FP present (10); static 10; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp8_unpack_ilp8_throughput |
| fp8_unpack_ilp16_throughput | 12.0 | 13.5 | False | F2FP present (10); static 10; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp8_unpack_ilp16_throughput |
| fp8_unpack_ilp32_throughput | 12.0 | 13.5 | False | F2FP present (10); static 10; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp8_unpack_ilp32_throughput |
| fp4_convert_ilp1_throughput | 12.0 | 13.0 | False | F2FP present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp4_convert_ilp1_throughput |
| fp4_convert_ilp2_throughput | 17.0 | 18.0 | False | F2FP present (10); static 10; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp4_convert_ilp2_throughput |
| fp4_convert_ilp4_throughput | 41.0 | 42.0 | False | F2FP present (20); static 20; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp4_convert_ilp4_throughput |
| fp4_convert_ilp8_throughput | 67.0 | 68.0 | False | F2FP present (40); static 40; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp4_convert_ilp8_throughput |
| fp4_convert_ilp16_throughput | 75.0 | 76.0 | False | F2FP present (40); static 40; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp4_convert_ilp16_throughput |
| fp4_convert_ilp32_throughput | 109.0 | 113.0 | False | F2FP present (24); static 24; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp4_convert_ilp32_throughput |
| fp6_convert_ilp1_throughput | 12.0 | 13.0 | False | F2FP present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#fp6_convert_ilp1_throughput |
| fp6_convert_ilp2_throughput | 17.0 | 20.0 | False | F2FP present (10); static 10; dynamic payload 2048; strict count mismatch | sass_manifest.json#fp6_convert_ilp2_throughput |
| fp6_convert_ilp4_throughput | 43.0 | 44.0 | False | F2FP present (20); static 20; dynamic payload 4096; strict count mismatch | sass_manifest.json#fp6_convert_ilp4_throughput |
| fp6_convert_ilp8_throughput | 71.0 | 72.0 | False | F2FP present (40); static 40; dynamic payload 8192; strict count mismatch | sass_manifest.json#fp6_convert_ilp8_throughput |
| fp6_convert_ilp16_throughput | 79.0 | 80.0 | False | F2FP present (40); static 40; dynamic payload 16384; strict count mismatch | sass_manifest.json#fp6_convert_ilp16_throughput |
| fp6_convert_ilp32_throughput | 109.0 | 113.0 | False | F2FP present (24); static 24; dynamic payload 32768; strict count mismatch | sass_manifest.json#fp6_convert_ilp32_throughput |
| mx_convert_ilp1_throughput | 12.0 | 13.0 | False | F2FP present (5); static 5; dynamic payload 1024; strict count mismatch | sass_manifest.json#mx_convert_ilp1_throughput |
| mx_convert_ilp2_throughput | 17.0 | 20.0 | False | F2FP present (10); static 10; dynamic payload 2048; strict count mismatch | sass_manifest.json#mx_convert_ilp2_throughput |
| mx_convert_ilp4_throughput | 43.0 | 44.0 | False | F2FP present (20); static 20; dynamic payload 4096; strict count mismatch | sass_manifest.json#mx_convert_ilp4_throughput |
| mx_convert_ilp8_throughput | 71.0 | 72.0 | False | F2FP present (40); static 40; dynamic payload 8192; strict count mismatch | sass_manifest.json#mx_convert_ilp8_throughput |
| mx_convert_ilp16_throughput | 79.0 | 80.0 | False | F2FP present (40); static 40; dynamic payload 16384; strict count mismatch | sass_manifest.json#mx_convert_ilp16_throughput |
| mx_convert_ilp32_throughput | 109.0 | 113.0 | False | F2FP present (24); static 24; dynamic payload 32768; strict count mismatch | sass_manifest.json#mx_convert_ilp32_throughput |
| s2r_ilp1_throughput | 58383.0 | 58383.0 | False | S2UR present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#s2r_ilp1_throughput |
| s2r_ilp2_throughput | 100367.0 | 100367.0 | False | S2UR present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#s2r_ilp2_throughput |
| s2r_ilp4_throughput | 184335.0 | 184335.0 | False | S2UR present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#s2r_ilp4_throughput |
| s2r_ilp8_throughput | 352271.0 | 352271.0 | False | S2UR present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#s2r_ilp8_throughput |
| s2r_ilp16_throughput | 688143.0 | 688143.0 | False | S2UR present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#s2r_ilp16_throughput |
| s2r_ilp32_throughput | 1359887.0 | 1359887.0 | False | S2UR present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#s2r_ilp32_throughput |
| bra_ilp1_throughput | 25616.0 | 25616.0 | False | BRA present (4); static 4; dynamic payload 1024; strict count mismatch | sass_manifest.json#bra_ilp1_throughput |
| bra_ilp2_throughput | 27664.0 | 27664.0 | False | BRA present (5); static 5; dynamic payload 2048; strict count mismatch | sass_manifest.json#bra_ilp2_throughput |
| bra_ilp4_throughput | 31760.0 | 31760.0 | False | BRA present (5); static 5; dynamic payload 4096; strict count mismatch | sass_manifest.json#bra_ilp4_throughput |
| bra_ilp8_throughput | 44046.0 | 44046.0 | False | BRA present (5); static 5; dynamic payload 8192; strict count mismatch | sass_manifest.json#bra_ilp8_throughput |
| bra_ilp16_throughput | 76814.0 | 76814.0 | False | BRA present (5); static 5; dynamic payload 16384; strict count mismatch | sass_manifest.json#bra_ilp16_throughput |
| bra_ilp32_throughput | 142350.0 | 142350.0 | False | BRA present (5); static 5; dynamic payload 32768; strict count mismatch | sass_manifest.json#bra_ilp32_throughput |
| dadd_ilp1_throughput | 56337.0 | 56337.0 | False | DADD present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dadd_ilp1_throughput |
| dadd_ilp2_throughput | 122897.0 | 122897.0 | False | DADD present (3); static 3; dynamic payload 2048; strict count mismatch | sass_manifest.json#dadd_ilp2_throughput |
| dadd_ilp4_throughput | 257039.0 | 257039.0 | False | DADD present (7); static 7; dynamic payload 4096; strict count mismatch | sass_manifest.json#dadd_ilp4_throughput |
| dadd_ilp8_throughput | 519183.0 | 519183.0 | False | DADD present (15); static 15; dynamic payload 8192; strict count mismatch | sass_manifest.json#dadd_ilp8_throughput |
| dadd_ilp16_throughput | 1044494.0 | 1044494.0 | False | DADD present (31); static 31; dynamic payload 16384; strict count mismatch | sass_manifest.json#dadd_ilp16_throughput |
| dadd_ilp32_throughput | 2092047.0 | 2092047.0 | False | DADD present (63); static 63; dynamic payload 32768; strict count mismatch | sass_manifest.json#dadd_ilp32_throughput |
| dmul_ilp1_throughput | 56337.0 | 56337.0 | False | DMUL present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#dmul_ilp1_throughput |
| dmul_ilp2_throughput | 122897.0 | 122897.0 | False | DMUL present (2); static 2; dynamic payload 2048; strict count mismatch | sass_manifest.json#dmul_ilp2_throughput |
| dmul_ilp4_throughput | 257039.0 | 257039.0 | False | DMUL present (4); static 4; dynamic payload 4096; strict count mismatch | sass_manifest.json#dmul_ilp4_throughput |
| dmul_ilp8_throughput | 519183.0 | 519183.0 | False | DMUL present (8); static 8; dynamic payload 8192; strict count mismatch | sass_manifest.json#dmul_ilp8_throughput |
| dmul_ilp16_throughput | 1044494.0 | 1044494.0 | False | DMUL present (16); static 16; dynamic payload 16384; strict count mismatch | sass_manifest.json#dmul_ilp16_throughput |
| dmul_ilp32_throughput | 2092047.0 | 2092047.0 | False | DMUL present (32); static 32; dynamic payload 32768; strict count mismatch | sass_manifest.json#dmul_ilp32_throughput |
| dfma_ilp1_throughput | 60435.0 | 60435.0 | False | DFMA present (2); static 2; dynamic payload 1024; strict count mismatch | sass_manifest.json#dfma_ilp1_throughput |
| dfma_ilp2_throughput | 126995.0 | 126995.0 | False | DFMA present (4); static 4; dynamic payload 2048; strict count mismatch | sass_manifest.json#dfma_ilp2_throughput |
| dfma_ilp4_throughput | 266255.0 | 266255.0 | False | DFMA present (8); static 8; dynamic payload 4096; strict count mismatch | sass_manifest.json#dfma_ilp4_throughput |
| dfma_ilp8_throughput | 528399.0 | 528399.0 | False | DFMA present (16); static 16; dynamic payload 8192; strict count mismatch | sass_manifest.json#dfma_ilp8_throughput |
| dfma_ilp16_throughput | 1052687.0 | 1052687.0 | False | DFMA present (32); static 32; dynamic payload 16384; strict count mismatch | sass_manifest.json#dfma_ilp16_throughput |
| dfma_ilp32_throughput | 2101263.0 | 2101263.0 | False | DFMA present (64); static 64; dynamic payload 32768; strict count mismatch | sass_manifest.json#dfma_ilp32_throughput |
| issue_iadd3_ilp8_saturation | 3344.0 | 3344.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#issue_iadd3_ilp8_saturation |
| issue_ffma_ilp8_saturation | 2960.0 | 2960.0 | False | FFMA present (9); static 9; dynamic payload 1024; strict count mismatch | sass_manifest.json#issue_ffma_ilp8_saturation |
| issue_mufu_ex2_saturation | 5388.0 | 5388.0 | False | MUFU present (8); static 8; dynamic payload 1024; strict count mismatch | sass_manifest.json#issue_mufu_ex2_saturation |
| coissue_iadd3_ffma_ilp8 | 2960.0 | 2960.0 | False | IADD3 present (10); static 10; dynamic payload 1024; strict count mismatch | sass_manifest.json#coissue_iadd3_ffma_ilp8 |
| coissue_iadd3_mufu_ilp8 | 3086.0 | 3086.0 | False | IADD3 present (10); static 10; dynamic payload 1024; strict count mismatch | sass_manifest.json#coissue_iadd3_mufu_ilp8 |
| active_warp_iadd3_w1 | 3344.0 | 3344.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w1 |
| active_warp_iadd3_w2 | 3344.0 | 3344.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w2 |
| active_warp_iadd3_w4 | 3344.0 | 3344.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w4 |
| active_warp_iadd3_w8 | 5261.0 | 5261.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w8 |
| active_warp_iadd3_w16 | 8346.0 | 8346.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w16 |
| active_warp_iadd3_w24 | 12471.0 | 12490.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w24 |
| active_warp_iadd3_w32 | 16649.0 | 16665.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w32 |
| active_warp_iadd3_w48 | 12471.0 | 12490.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w48 |
| active_warp_iadd3_w64 | 16649.0 | 16665.0 | False | IADD3 present (18); static 18; dynamic payload 1024; strict count mismatch | sass_manifest.json#active_warp_iadd3_w64 |
| cp_async_latency_16b | 270756.0 | 271368.0 | False | LDGSTS present (29); static 29; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_latency_16b |
| cp_async_throughput_16b_x16 | 22561.0 | 22624.0 | False | LDGSTS present (240); static 240; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_throughput_16b_x16 |
| cp_async_inflight_depth_1 | 270146.0 | 270200.0 | False | LDGSTS present (29); static 29; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_inflight_depth_1 |
| cp_async_inflight_depth_2 | 135957.0 | 136243.0 | False | LDGSTS present (30); static 30; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_inflight_depth_2 |
| cp_async_inflight_depth_4 | 70572.0 | 70678.5 | False | LDGSTS present (60); static 60; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_inflight_depth_4 |
| cp_async_inflight_depth_8 | 38357.0 | 38466.0 | False | LDGSTS present (120); static 120; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_inflight_depth_8 |
| cp_async_inflight_depth_16 | 22411.0 | 22474.0 | False | LDGSTS present (240); static 240; dynamic payload 1024; strict count mismatch | sass_manifest.json#cp_async_inflight_depth_16 |
| mbarrier_init_arrive_latency | 40332.0 | 40332.0 | False | SYNCS present (58); static 58; dynamic payload 1024; strict count mismatch | sass_manifest.json#mbarrier_init_arrive_latency |
| dsmem_remote_shared_load_latency | 16754.0 | 16754.0 | False | LD present (29); static 29; dynamic payload 1024; strict count mismatch | sass_manifest.json#dsmem_remote_shared_load_latency |
| tma_1d_global_to_shared_bandwidth | 358612.0 | 358612.0 | False | UTMALDG present (1); static 1; dynamic payload 1024; strict count mismatch | sass_manifest.json#tma_1d_global_to_shared_bandwidth |

### Instruction Matrix Status
| Instruction | Category | Status | Compile | Latency | Throughput | Measured cases | Compile probes | Notes |
|---|---|---|---|---|---|---|---|---|
| IADD3 | integer_logic | measured | compile_probe_pending | measured | measured | active_warp_iadd3_w1, active_warp_iadd3_w16, active_warp_iadd3_w2, active_warp_iadd3_w24, active_warp_iadd3_w32, active_warp_iadd3_w4, active_warp_iadd3_w48, active_warp_iadd3_w64, active_warp_iadd3_w8, coissue_iadd3_ffma_ilp8, coissue_iadd3_mufu_ilp8, iadd3_dep_chain, iadd3_ilp16_throughput, iadd3_ilp1_throughput, iadd3_ilp2_throughput, iadd3_ilp32_throughput, iadd3_ilp4_throughput, iadd3_ilp8_throughput, issue_iadd3_ilp8_saturation | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| IMAD | integer_logic | measured | runtime_supported | measured | measured | imad_dep_chain, imad_ilp16_throughput, imad_ilp1_throughput, imad_ilp2_throughput, imad_ilp32_throughput, imad_ilp4_throughput, imad_ilp8_throughput | imad_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| IMAD.HI | integer_logic | measured | runtime_supported | measured | measured | imad_hi_dep_chain, imad_hi_ilp16_throughput, imad_hi_ilp1_throughput, imad_hi_ilp2_throughput, imad_hi_ilp32_throughput, imad_hi_ilp4_throughput, imad_hi_ilp8_throughput | imad_hi_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| LOP3 | integer_logic | measured | compile_probe_pending | compile_probe_pending | measured | lop3_ilp16_throughput, lop3_ilp1_throughput, lop3_ilp2_throughput, lop3_ilp32_throughput, lop3_ilp4_throughput, lop3_ilp8_throughput | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| SHF | integer_logic | measured | runtime_supported | measured | measured | shf_dep_chain, shf_ilp16_throughput, shf_ilp1_throughput, shf_ilp2_throughput, shf_ilp32_throughput, shf_ilp4_throughput, shf_ilp8_throughput | shf_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| PRMT | integer_logic | measured | runtime_supported | measured | measured | prmt_dep_chain, prmt_ilp16_throughput, prmt_ilp1_throughput, prmt_ilp2_throughput, prmt_ilp32_throughput, prmt_ilp4_throughput, prmt_ilp8_throughput | prmt_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| POPC | integer_logic | measured | runtime_supported | measured | measured | popc_dep_chain, popc_ilp16_throughput, popc_ilp1_throughput, popc_ilp2_throughput, popc_ilp32_throughput, popc_ilp4_throughput, popc_ilp8_throughput | popc_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FLO | integer_logic | measured | runtime_supported | measured | measured | flo_dep_chain, flo_ilp16_throughput, flo_ilp1_throughput, flo_ilp2_throughput, flo_ilp32_throughput, flo_ilp4_throughput, flo_ilp8_throughput | flo_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| ISETP | integer_logic | measured | runtime_supported | not_measured | measured | isetp_ilp16_throughput, isetp_ilp1_throughput, isetp_ilp2_throughput, isetp_ilp32_throughput, isetp_ilp4_throughput, isetp_ilp8_throughput | isetp_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| SEL | integer_logic | measured | runtime_supported | not_measured | measured | sel_ilp16_throughput, sel_ilp1_throughput, sel_ilp2_throughput, sel_ilp32_throughput, sel_ilp4_throughput, sel_ilp8_throughput | sel_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| INT32_ADD | integer_logic | measured | runtime_supported | measured | measured | int32_add_dep_chain, int32_add_ilp16_throughput, int32_add_ilp1_throughput, int32_add_ilp2_throughput, int32_add_ilp32_throughput, int32_add_ilp4_throughput, int32_add_ilp8_throughput | int32_add_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| INT32_MUL | integer_logic | measured | runtime_supported | measured | measured | int32_mul_dep_chain, int32_mul_ilp16_throughput, int32_mul_ilp1_throughput, int32_mul_ilp2_throughput, int32_mul_ilp32_throughput, int32_mul_ilp4_throughput, int32_mul_ilp8_throughput | int32_mul_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| INT32_DIV | integer_logic | runtime_supported | runtime_supported | not_measured | not_measured | none | int32_div_compile_probe | Runtime probe launched successfully; latency/throughput benchmark is not measured yet. |
| INT64_ADD | integer_logic | measured | runtime_supported | measured | measured | int64_add_dep_chain, int64_add_ilp16_throughput, int64_add_ilp1_throughput, int64_add_ilp2_throughput, int64_add_ilp32_throughput, int64_add_ilp4_throughput, int64_add_ilp8_throughput | int64_add_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| INT64_MUL | integer_logic | measured | runtime_supported | measured | measured | int64_mul_dep_chain, int64_mul_ilp16_throughput, int64_mul_ilp1_throughput, int64_mul_ilp2_throughput, int64_mul_ilp32_throughput, int64_mul_ilp4_throughput, int64_mul_ilp8_throughput | int64_mul_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| INT64_DIV | integer_logic | runtime_supported | runtime_supported | not_measured | not_measured | none | int64_div_compile_probe | Runtime probe launched successfully; latency/throughput benchmark is not measured yet. |
| DP4A | integer_logic | measured | runtime_supported | measured | measured | dp4a_dep_chain, dp4a_ilp16_throughput, dp4a_ilp1_throughput, dp4a_ilp2_throughput, dp4a_ilp32_throughput, dp4a_ilp4_throughput, dp4a_ilp8_throughput | dp4a_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| BYTE_HALFWORD_SIMD | integer_logic | measured | runtime_supported | measured | measured | byte_halfword_simd_dep_chain, byte_halfword_simd_ilp16_throughput, byte_halfword_simd_ilp1_throughput, byte_halfword_simd_ilp2_throughput, byte_halfword_simd_ilp32_throughput, byte_halfword_simd_ilp4_throughput, byte_halfword_simd_ilp8_throughput | byte_halfword_simd_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FADD | fp32_fp64 | measured | compile_probe_pending | compile_probe_pending | measured | fadd_ilp16_throughput, fadd_ilp1_throughput, fadd_ilp2_throughput, fadd_ilp32_throughput, fadd_ilp4_throughput, fadd_ilp8_throughput | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FMUL | fp32_fp64 | measured | compile_probe_pending | compile_probe_pending | measured | fmul_ilp16_throughput, fmul_ilp1_throughput, fmul_ilp2_throughput, fmul_ilp32_throughput, fmul_ilp4_throughput, fmul_ilp8_throughput | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FFMA | fp32_fp64 | measured | compile_probe_pending | measured | measured | coissue_iadd3_ffma_ilp8, ffma_dep_chain, ffma_ilp16_throughput, ffma_ilp1_throughput, ffma_ilp2_throughput, ffma_ilp32_throughput, ffma_ilp4_throughput, ffma_ilp8_throughput, issue_ffma_ilp8_saturation | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| RCP | fp32_fp64 | measured | runtime_supported | measured | measured | rcp_dep_chain, rcp_ilp16_throughput, rcp_ilp1_throughput, rcp_ilp2_throughput, rcp_ilp32_throughput, rcp_ilp4_throughput, rcp_ilp8_throughput | rcp_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| RSQ | fp32_fp64 | measured | runtime_supported | measured | measured | rsq_dep_chain, rsq_ilp16_throughput, rsq_ilp1_throughput, rsq_ilp2_throughput, rsq_ilp32_throughput, rsq_ilp4_throughput, rsq_ilp8_throughput | rsq_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| SQRT | fp32_fp64 | measured | runtime_supported | measured | measured | sqrt_dep_chain, sqrt_ilp16_throughput, sqrt_ilp1_throughput, sqrt_ilp2_throughput, sqrt_ilp32_throughput, sqrt_ilp4_throughput, sqrt_ilp8_throughput | sqrt_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. sqrt.rn.f32 PTX mapping lowers through MUFU.RSQ plus helper FP instructions on sm_110; treat benchmark rows as mapping evidence, not a standalone SQRT SASS opcode claim. |
| DADD | fp32_fp64 | measured | runtime_supported | measured | measured | dadd_dep_chain, dadd_ilp16_throughput, dadd_ilp1_throughput, dadd_ilp2_throughput, dadd_ilp32_throughput, dadd_ilp4_throughput, dadd_ilp8_throughput | dadd_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| DMUL | fp32_fp64 | measured | runtime_supported | measured | measured | dmul_dep_chain, dmul_ilp16_throughput, dmul_ilp1_throughput, dmul_ilp2_throughput, dmul_ilp32_throughput, dmul_ilp4_throughput, dmul_ilp8_throughput | dmul_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| DFMA | fp32_fp64 | measured | runtime_supported | measured | measured | dfma_dep_chain, dfma_ilp16_throughput, dfma_ilp1_throughput, dfma_ilp2_throughput, dfma_ilp32_throughput, dfma_ilp4_throughput, dfma_ilp8_throughput | dfma_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| MUFU.EX2 | sfu_mufu | measured | compile_probe_pending | measured | measured | issue_mufu_ex2_saturation, mufu_ex2_dep_chain, mufu_ex2_ilp16_throughput, mufu_ex2_ilp1_throughput, mufu_ex2_ilp2_throughput, mufu_ex2_ilp32_throughput, mufu_ex2_ilp4_throughput, mufu_ex2_ilp8_throughput | none | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| MUFU.LG2 | sfu_mufu | measured | runtime_supported | measured | measured | mufu_lg2_dep_chain, mufu_lg2_ilp16_throughput, mufu_lg2_ilp1_throughput, mufu_lg2_ilp2_throughput, mufu_lg2_ilp32_throughput, mufu_lg2_ilp4_throughput, mufu_lg2_ilp8_throughput | mufu_lg2_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| MUFU.SIN | sfu_mufu | measured | runtime_supported | measured | measured | mufu_sin_dep_chain, mufu_sin_ilp16_throughput, mufu_sin_ilp1_throughput, mufu_sin_ilp2_throughput, mufu_sin_ilp32_throughput, mufu_sin_ilp4_throughput, mufu_sin_ilp8_throughput | mufu_sin_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| MUFU.COS | sfu_mufu | measured | runtime_supported | measured | measured | mufu_cos_dep_chain, mufu_cos_ilp16_throughput, mufu_cos_ilp1_throughput, mufu_cos_ilp2_throughput, mufu_cos_ilp32_throughput, mufu_cos_ilp4_throughput, mufu_cos_ilp8_throughput | mufu_cos_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| BRA | control_warp | measured | runtime_supported | measured | measured | bra_dep_chain, bra_ilp16_throughput, bra_ilp1_throughput, bra_ilp2_throughput, bra_ilp32_throughput, bra_ilp4_throughput, bra_ilp8_throughput | bra_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. BRA benchmark rows use a warp-uniform taken branch payload; treat them as control-flow mapping evidence, not an arithmetic dependency-chain latency. |
| P2R | control_warp | runtime_supported | runtime_supported | not_measured | not_measured | none | p2r_compile_probe | Runtime probe launched successfully; latency/throughput benchmark is not measured yet. expected SASS opcode P2R was not observed |
| S2R | control_warp | measured | runtime_supported | measured | measured | s2r_dep_chain, s2r_ilp16_throughput, s2r_ilp1_throughput, s2r_ilp2_throughput, s2r_ilp32_throughput, s2r_ilp4_throughput, s2r_ilp8_throughput | s2r_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| BAR.SYNC | control_warp | measured | runtime_supported | measured | not_measured | mbarrier_init_arrive_latency, timer_barrier_overhead | bar_sync_compile_probe | Benchmark rows exist with at least one strict SASS-valid row. |
| SHFL | control_warp | measured | runtime_supported | measured | measured | shfl_dep_chain, shfl_ilp16_throughput, shfl_ilp1_throughput, shfl_ilp2_throughput, shfl_ilp32_throughput, shfl_ilp4_throughput, shfl_ilp8_throughput | shfl_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| VOTE | control_warp | measured | runtime_supported | measured | measured | vote_dep_chain, vote_ilp16_throughput, vote_ilp1_throughput, vote_ilp2_throughput, vote_ilp32_throughput, vote_ilp4_throughput, vote_ilp8_throughput | vote_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| MATCH | control_warp | measured | runtime_supported | measured | measured | match_dep_chain, match_ilp16_throughput, match_ilp1_throughput, match_ilp2_throughput, match_ilp32_throughput, match_ilp4_throughput, match_ilp8_throughput | match_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| REDUX | control_warp | measured | runtime_supported | measured | measured | redux_dep_chain, redux_ilp16_throughput, redux_ilp1_throughput, redux_ilp2_throughput, redux_ilp32_throughput, redux_ilp4_throughput, redux_ilp8_throughput | redux_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FP32_FP16_CONVERT | conversion_pack | measured | runtime_supported | not_measured | measured | fp32_fp16_ilp16_throughput, fp32_fp16_ilp1_throughput, fp32_fp16_ilp2_throughput, fp32_fp16_ilp32_throughput, fp32_fp16_ilp4_throughput, fp32_fp16_ilp8_throughput | fp32_fp16_convert_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FP32_BF16_CONVERT | conversion_pack | measured | runtime_supported | not_measured | measured | fp32_bf16_ilp16_throughput, fp32_bf16_ilp1_throughput, fp32_bf16_ilp2_throughput, fp32_bf16_ilp32_throughput, fp32_bf16_ilp4_throughput, fp32_bf16_ilp8_throughput | fp32_bf16_convert_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FP8_PACK | conversion_pack | measured | runtime_supported | not_measured | measured | fp8_pack_ilp16_throughput, fp8_pack_ilp1_throughput, fp8_pack_ilp2_throughput, fp8_pack_ilp32_throughput, fp8_pack_ilp4_throughput, fp8_pack_ilp8_throughput | fp8_pack_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FP8_UNPACK | conversion_pack | measured | runtime_supported | not_measured | measured | fp8_unpack_ilp16_throughput, fp8_unpack_ilp1_throughput, fp8_unpack_ilp2_throughput, fp8_unpack_ilp32_throughput, fp8_unpack_ilp4_throughput, fp8_unpack_ilp8_throughput | fp8_unpack_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |
| FP4_CONVERT | conversion_pack | measured | runtime_supported | not_measured | measured | fp4_convert_ilp16_throughput, fp4_convert_ilp1_throughput, fp4_convert_ilp2_throughput, fp4_convert_ilp32_throughput, fp4_convert_ilp4_throughput, fp4_convert_ilp8_throughput | fp4_convert_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. sm_110a native narrow-conversion probes lower FP4 e2m1 packing to F2FP; sm_110 baseline probes may still compile without an observed F2FP opcode. |
| FP6_CONVERT | conversion_pack | measured | runtime_supported | not_measured | measured | fp6_convert_ilp16_throughput, fp6_convert_ilp1_throughput, fp6_convert_ilp2_throughput, fp6_convert_ilp32_throughput, fp6_convert_ilp4_throughput, fp6_convert_ilp8_throughput | fp6_convert_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. sm_110a native narrow-conversion probes lower FP6 e3m2 packing to F2FP; sm_110 baseline probes may still compile without an observed F2FP opcode. |
| MX_CONVERT | conversion_pack | measured | runtime_supported | not_measured | measured | mx_convert_ilp16_throughput, mx_convert_ilp1_throughput, mx_convert_ilp2_throughput, mx_convert_ilp32_throughput, mx_convert_ilp4_throughput, mx_convert_ilp8_throughput | mx_convert_compile_probe | Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete. |

## 4. Pipeline / Issue / Scheduler
- Issue-pipeline artifact outputs generated from summary rows:
  - `pipeline_coissue_matrix.csv`
  - `warp_scheduler_sweep.csv`
  - `subcore_model.md`
- Future rows must continue to distinguish observed data from inferred models.

## 5. Memory Hierarchy
- Memory hierarchy artifact outputs generated from measured rows:
  - `memory_hierarchy.csv`
  - `shared_bank_conflicts.csv`
  - `bandwidth_sweep.csv`
  - `cache_operator_sweep.csv`
  - `uvm_coherence_sweep.csv`
  - `memory_pmu_perf.csv`
  - `memory_capacity_sweep.csv`
- 300 memory bandwidth rows recorded.
- 400 cache-operator rows recorded.
- 500 UVM/coherence rows recorded.
- 3 PMU/perf rows recorded.
- 19 capacity rows recorded.
- Remaining memory gaps are outside the conservative safe-capacity probe scope.

## 6. Async Copy / TMA / Cluster
- 6 async feature probe rows recorded.
- 7 async copy sweep rows recorded.
- 1 mbarrier row recorded.
- 100 cluster launch overhead rows recorded.
- 1 DSMEM remote access row recorded.
- 1 TMA bandwidth row recorded.
- Async/TMA/cluster artifact outputs generated from compile/runtime probes and bounded sweeps:
  - `async_tma_cluster_feature_matrix.md`
  - `async_tma_cluster_probes.json`
  - `async_copy_sweep.csv`
  - `async_mbarrier_cluster.csv`
  - `async_dsmem_remote.csv`
  - `async_tma_bandwidth.csv`
- Feature probe status: 5 runtime-supported, 1 compile-supported only, 0 unsupported or unavailable.
- Async-copy, mbarrier/cluster, DSMEM, and TMA rows are bounded measurements; broader async/TMA coverage remains pending.

## 7. TensorCore
- 4 tensorcore rows recorded.
- 1 tensorcore feature-status row recorded.
- FP8 official platform support is noted separately from the bounded WMMA C++ API probe status.
- CUTLASS profiler status recorded: measured.
- CUTLASS Blackwell FP8 measured through the TCGen05 Tensor Core path: m=512,n=512,k=512, 21.559 TFLOP/s, SASS UTCQMMA count 2.
- CUTLASS Blackwell NVFP4 measured through the TCGen05 Tensor Core path: m=512,n=512,k=512, 11.3836 TFLOP/s, SASS UTCOMMA count 8.
- CUTLASS Blackwell MXFP8/MXFP4 measured through the TCGen05 Tensor Core path: m=512,n=512,k=512, 3.11937 TFLOP/s, SASS UTCQMMA count 16.
- CUTLASS Blackwell NVFP4 Sparse measured through the TCGen05 Tensor Core path: m=512,n=512,k=512, 12.9694 TFLOP/s, SASS UTCOMMA count 2.
- CUTLASS-derived Blackwell MXFP8/MXFP6 measured through the TCGen05 Tensor Core path: m=512,n=512,k=512, 2.68745 TFLOP/s, SASS UTCQMMA count 16.
- Tensorcore artifact outputs generated from bounded probe rows:
  - `tensorcore_feature_matrix.md`
  - `tensorcore_latency_throughput.csv`
  - `cutlass_profiler_best.csv`
- FP8 is covered in this slice by CUTLASS Blackwell/TCGen05; the WMMA FP8 row only records that the CUDA WMMA C++ API path is unavailable. Broader tensorcore shape sweeps remain pending.

## 8. Workload Implications
- 1100 workload rows recorded.
- Workload artifact outputs generated from raw elapsed-time rows:
  - `gemm_baselines.csv`
  - `attention_component_breakdown.csv`
  - `attention_full_kernels.csv`
  - `workload_gemm_attention.jsonl`
- cuBLAS GEMM baseline rows: 500.
- cuBLAS GEMM precision/shape coverage: 4 precision(s), 2 shape(s).
- Attention component rows: 400.
- Full attention kernel rows: 200.
- Full attention sequence/head shapes: 2.
- CUTLASS workload profiler sweeps and ecosystem-library support checks remain pending.

## 9. Power / Thermal / Efficiency
- 12 power phase rows recorded.
- Power/thermal artifact outputs generated from host-side samples:
  - `power_model.csv`
  - `thermal_guard_log.jsonl`
  - `power_active_sm_scaling.csv`
  - `power_workload_classes.csv`
  - `power_rail_aggregation.csv`
  - `power_empirical_model.json`
- 900 power active-SM/workload rows recorded.
- 24 power rail aggregation rows recorded.
- power workload classes: 6.
- empirical power model status: fit.
- empirical coefficients: P_idle=397.0 mW, alpha=20.744877049180328 mW/active-SM.
- thermal guard events: 12; invalid phases: 0.
- thermal guard summary: enforced=True, run_valid=True, stopped_early=False.
- This is a bounded empirical power-model slice; coefficients are empirical and not hardware truth.

## 10. Comparison with SM_120 Methodology
This repository follows the SM_120 methodology style but does not transfer SM_120 conclusions to Thor.

## 11. Open Questions
- Which TMA, cluster, DSMEM, and low-precision tensorcore forms compile and run on Thor?
- What measured scheduler and pipeline model best fits Thor data?

## Appendix A. Raw Case Manifest
See the run directory manifest and JSONL records for raw evidence.

## Appendix B. SASS Snippets
See `data/processed/sass_manifest.json` or per-run SASS files when generated.

## Appendix C. Reproduction Commands
```bash
python3 scripts/run_all.py --suite quick --arch sm_110 --reps 100 --output data/raw/$(date +%Y%m%d_%H%M%S)
```
