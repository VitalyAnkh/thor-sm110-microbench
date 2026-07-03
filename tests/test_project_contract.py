import pathlib
import json
import subprocess
import sys
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class ProjectContractTests(unittest.TestCase):
    def test_cmake_declares_arch_probe_and_smoke_targets(self):
        text = (ROOT / "CMakeLists.txt").read_text()

        self.assertIn("probe_cuda_arch", text)
        self.assertIn("sm_110", text)
        self.assertIn("sm_110a", text)
        self.assertIn('probe_cuda_arch("compute_110" "compute_110"', text)
        self.assertIn('probe_cuda_arch("compute_110a" "compute_110a"', text)
        self.assertIn("device_query", text)
        self.assertIn("timer_calibration", text)
        self.assertIn("instruction_latency", text)

    def test_cmake_declares_issue_pipeline_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/05_issue_pipeline/issue_pipeline.cu"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        self.assertIn("issue_pipeline", cmake)
        self.assertIn("src/05_issue_pipeline/issue_pipeline.cu", cmake)
        for case in [
            "issue_iadd3_ilp8_saturation",
            "issue_ffma_ilp8_saturation",
            "coissue_iadd3_ffma_ilp8",
            "active_warp_iadd3_w64",
        ]:
            self.assertIn(case, source)
        self.assertIn("subcore_model", source)

    def test_cmake_declares_workload_gemm_attention_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/13_workload_gemm_attention/workload_gemm_attention.cu"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        self.assertIn("workload_gemm_attention", cmake)
        self.assertIn("src/13_workload_gemm_attention/workload_gemm_attention.cu", cmake)
        self.assertIn("cublas", cmake.lower())
        for token in [
            "cublasSgemm",
            "gemm_cublas_sgemm_fp32_128",
            "gemm_cublas_sgemm_fp32_256",
            "gemm_cublas_sgemm_tf32_128",
            "gemm_cublas_gemmex_fp16_128",
            "gemm_cublas_gemmex_bf16_128",
            "attention_qk_component",
            "attention_softmax_max_component",
            "attention_softmax_exp2_component",
            "attention_pv_component",
            "attention_full_fp32_s32_d32",
            "attention_full_fp32_s64_d64",
        ]:
            self.assertIn(token, source)

    def test_cmake_declares_power_active_sm_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/12_power_model/power_active_sm.cu"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        self.assertIn("power_active_sm", cmake)
        self.assertIn("src/12_power_model/power_active_sm.cu", cmake)
        for token in [
            "power_active_sm_alu_blocks_1",
            "power_active_sm_alu_blocks_half",
            "power_active_sm_alu_blocks_all",
            "power_workload_class_alu",
            "power_workload_class_sfu",
            "power_workload_class_ldst",
            "power_workload_class_shared",
            "power_workload_class_mixed",
            "read_smid",
        ]:
            self.assertIn(token, source)

    def test_cmake_declares_memory_cache_operator_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/07_memory_global_l2_dram/memory_cache_ops.cu"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        self.assertIn("memory_cache_ops", cmake)
        self.assertIn("src/07_memory_global_l2_dram/memory_cache_ops.cu", cmake)
        for token in [
            "cache_operator_ca_16mb",
            "cache_operator_cg_16mb",
            "cache_operator_cs_16mb",
            "cache_operator_lu_16mb",
            "ld.global.ca.f32",
            "ld.global.cg.f32",
            "ld.global.cs.f32",
            "ld.global.lu.f32",
        ]:
            self.assertIn(token, source)

    def test_cmake_declares_memory_uvm_coherence_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/07_memory_global_l2_dram/memory_uvm_coherence.cu"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        self.assertIn("memory_uvm_coherence", cmake)
        self.assertIn("src/07_memory_global_l2_dram/memory_uvm_coherence.cu", cmake)
        for token in [
            "uvm_managed_gpu_read_after_cpu_write",
            "device_cuda_malloc_gpu_read",
            "host_pinned_gpu_read",
            "pageable_host_gpu_read_probe",
            "cudaDevAttrConcurrentManagedAccess",
            "cudaDevAttrPageableMemoryAccessUsesHostPageTables",
        ]:
            self.assertIn(token, source)

    def test_cmake_declares_memory_capacity_probe_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/07_memory_global_l2_dram/memory_capacity_probe.cu"

        self.assertTrue(source_path.exists())
        self.assertIn("memory_capacity_probe", cmake)
        self.assertIn("src/07_memory_global_l2_dram/memory_capacity_probe.cu", cmake)
        source = source_path.read_text()
        for token in [
            "memory_capacity_touch",
            "THOR_MEMORY_CAPACITY_MAX_MB",
            "cudaMemGetInfo",
            "skipped_safety_cap",
            "safe_limit_bytes",
        ]:
            self.assertIn(token, source)

    def test_cmake_declares_latency_throughput_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source_path = ROOT / "src/04_instruction_throughput/instruction_throughput.cu"
        latency_source_path = ROOT / "src/03_instruction_latency/instruction_latency.cu"

        self.assertTrue(source_path.exists())
        self.assertTrue(latency_source_path.exists())
        source = source_path.read_text()
        latency_source = latency_source_path.read_text()
        self.assertIn("instruction_throughput", cmake)
        self.assertIn("src/04_instruction_throughput/instruction_throughput.cu", cmake)
        self.assertIn("iadd3_ilp1_throughput", source)
        self.assertIn("iadd3_ilp32_throughput", source)
        self.assertIn("ffma_ilp1_throughput", source)
        self.assertIn("ffma_ilp32_throughput", source)
        self.assertIn("lop3_ilp32_throughput", source)
        self.assertIn("fadd_ilp32_throughput", source)
        self.assertIn("fmul_ilp32_throughput", source)
        for opcode in ["imad", "shf", "prmt", "popc", "flo"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["imad_hi", "dp4a", "byte_halfword_simd"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["isetp", "sel"]:
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["dadd", "dmul", "dfma"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["mufu_lg2", "mufu_sin", "mufu_cos", "rcp", "rsq"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["shfl", "vote", "match", "redux"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        for opcode in ["fp32_fp16", "fp32_bf16", "fp8_pack", "fp8_unpack"]:
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
        self.assertIn("mufu_ex2_ilp1_throughput", source)
        self.assertIn("mufu_ex2_ilp32_throughput", source)
        self.assertIn("__launch_bounds__(32, 1)", source)

    def test_phase42_sm110a_narrow_conversion_throughput_cases_declared(self):
        source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()
        status_source = (ROOT / "tools/instruction_matrix_status.py").read_text()

        for opcode in ["fp4_convert", "fp6_convert", "mx_convert"]:
            self.assertIn(f"{opcode}_ilp1_throughput", source)
            self.assertIn(f"{opcode}_ilp32_throughput", source)
            self.assertIn(f'("{opcode}", "F2FP")', run_all)
        self.assertIn('instruction": "FP4_CONVERT"', status_source)
        self.assertIn('"sass_opcodes": ["F2FP"]', status_source)

    def test_phase16_integer_alias_latency_throughput_cases_declared(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        for opcode in ["int32_add", "int32_mul"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", throughput_source)
            self.assertIn(f"{opcode}_ilp32_throughput", throughput_source)
        self.assertIn('("int32_add", "IADD3")', run_all)
        self.assertIn('("int32_mul", "IMAD")', run_all)

    def test_phase17_int64_alias_latency_throughput_cases_declared(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        for opcode in ["int64_add", "int64_mul"]:
            self.assertIn(f"{opcode}_dep_chain", latency_source)
            self.assertIn(f"{opcode}_ilp1_throughput", throughput_source)
            self.assertIn(f"{opcode}_ilp32_throughput", throughput_source)
        self.assertIn('("int64_add", "IADD3")', run_all)
        self.assertIn('("int64_mul", "IMAD")', run_all)

    def test_phase21_s2r_latency_throughput_cases_declared(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        self.assertIn("s2r_dep_chain", latency_source)
        self.assertIn("s2r_latency_kernel", latency_source)
        self.assertIn("s2r_ilp1_throughput", throughput_source)
        self.assertIn("s2r_ilp32_throughput", throughput_source)
        self.assertIn('("s2r", "S2UR")', run_all)

    def test_phase24_sqrt_latency_throughput_cases_declared(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        self.assertIn("sqrt_dep_chain", latency_source)
        self.assertIn("sqrt_latency_kernel", latency_source)
        self.assertIn("sqrt.rn.f32", latency_source)
        self.assertIn("sqrt_ilp1_throughput", throughput_source)
        self.assertIn("sqrt_ilp32_throughput", throughput_source)
        self.assertIn("sqrt.rn.f32", throughput_source)
        self.assertIn('("sqrt", "MUFU")', run_all)

    def test_phase28_bra_latency_throughput_cases_declared(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        self.assertIn("bra_dep_chain", latency_source)
        self.assertIn("bra_latency_kernel", latency_source)
        self.assertIn("bra.uni", latency_source)
        self.assertIn("bra_ilp1_throughput", throughput_source)
        self.assertIn("bra_ilp32_throughput", throughput_source)
        self.assertIn("THOR_BRA_STEP", throughput_source)
        self.assertIn("L_bra_taken_", throughput_source)
        self.assertIn("L_bra_done", latency_source)
        self.assertIn("L_bra_done_", throughput_source)
        self.assertIn("#idx", throughput_source)
        self.assertIn('("bra", "BRA")', run_all)
        self.assertNotIn("nop;", latency_source)
        self.assertNotIn("nop;", throughput_source)

    def test_phase21_s2r_read_is_consumed_inside_inline_asm(self):
        latency_source = (ROOT / "src/03_instruction_latency/instruction_latency.cu").read_text()
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        expected = "mov.u32 tick, %%clock; xor.b32 %0, %0, tick;"

        self.assertIn(expected, latency_source)
        self.assertIn(expected, throughput_source)
        self.assertNotIn('asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));', latency_source)
        self.assertNotIn('asm volatile("mov.u32 %0, %%laneid;" : "=r"(lane));', throughput_source)
        self.assertNotIn("mov.u32 lane, %%laneid", latency_source)
        self.assertNotIn("mov.u32 lane, %%laneid", throughput_source)

    def test_phase22_keeps_mx_convert_out_of_sm110_baseline_results(self):
        throughput_source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        run_all = (ROOT / "scripts/run_all.py").read_text()

        self.assertIn("mx_convert_ilp1_throughput", throughput_source)
        self.assertIn("mx_convert_ilp32_throughput", throughput_source)
        self.assertIn("ConvertOp::kMxConvert", throughput_source)
        self.assertIn('if (config.arch == "sm_110a")', throughput_source)
        self.assertIn("run_mx_convert(out, config);", throughput_source)
        self.assertNotIn('("mx_convert", "F2F")', run_all)
        self.assertIn('("mx_convert", "F2FP")', run_all)

    def test_sel_throughput_predicate_depends_on_lane_register(self):
        source = (ROOT / "src/04_instruction_throughput/instruction_throughput.cu").read_text()
        sel_block = source.split("OP == UIntOp::kSel", 1)[1].split("OP == UIntOp::kDp4a", 1)[0]

        self.assertIn("setp.ne.u32 p, %0, 0; selp.u32 %0, %0, %1, p;", sel_block)
        self.assertNotIn('"r"(selector)', sel_block)

    def test_cmake_disables_default_arch_and_creates_keep_dirs(self):
        text = (ROOT / "CMakeLists.txt").read_text()

        self.assertIn("CUDA_ARCHITECTURES OFF", text)
        self.assertIn("file(MAKE_DIRECTORY", text)
        self.assertIn("build/keep", text)

    def test_required_smoke_source_files_exist(self):
        required = [
            "include/cuda_check.cuh",
            "include/clock_timer.cuh",
            "include/ptx_sreg.cuh",
            "include/anti_dce.cuh",
            "include/bench_config.hpp",
            "include/result_record.hpp",
            "src/00_device_query/device_query.cu",
            "src/01_timer_calibration/timer_calibration.cu",
            "src/03_instruction_latency/instruction_latency.cu",
            "src/07_memory_global_l2_dram/pointer_chase.cu",
            "src/08_memory_shared_l1/shared_latency.cu",
            "src/10_tensorcore/tensorcore_probe.cu",
        ]

        missing = [path for path in required if not (ROOT / path).exists()]

        self.assertEqual(missing, [])

    def test_phase6_expansion_source_dirs_are_documented(self):
        required = [
            "src/04_instruction_throughput/README.md",
            "src/05_issue_pipeline/README.md",
            "src/06_scheduler_warp/README.md",
            "src/09_async_copy_tma_cluster/README.md",
            "src/11_launch_occupancy/README.md",
            "src/12_power_model/README.md",
            "src/13_workload_gemm_attention/README.md",
        ]

        missing = [path for path in required if not (ROOT / path).exists()]

        self.assertEqual(missing, [])

    def test_device_query_uses_cuda13_clock_attributes(self):
        text = (ROOT / "src/00_device_query/device_query.cu").read_text()

        self.assertIn("cudaDevAttrClockRate", text)
        self.assertIn("cudaDevAttrMemoryClockRate", text)
        self.assertNotIn("prop.clockRate", text)
        self.assertNotIn("prop.memoryClockRate", text)

    def test_dockerfile_has_apt_fallback_for_python_science_packages(self):
        text = (ROOT / "Dockerfile").read_text()

        self.assertIn("python3-numpy", text)
        self.assertIn("python3-pandas", text)
        self.assertIn("python3-matplotlib", text)
        self.assertIn("pip install", text)
        self.assertIn("python3 - <<'PY'", text)

    def test_docker_runners_use_jetson_nvidia_runtime(self):
        for relative in ["docker/run_dev.sh", "docker/run_bench.sh"]:
            text = (ROOT / relative).read_text()
            self.assertIn("--runtime nvidia", text)
            self.assertNotIn("--gpus all", text)

    def test_run_all_clears_stale_cmake_cache_for_mounted_container_paths(self):
        text = (ROOT / "scripts/run_all.py").read_text()

        self.assertIn("CMAKE_HOME_DIRECTORY", text)
        self.assertIn("shutil.rmtree(build_dir)", text)

    def test_run_all_dry_run_writes_manifest_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "quick",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("suite=quick", result.stdout)
            self.assertTrue((output / "manifest.json").exists())
            self.assertTrue((ROOT / "reports/thor_sm110_report.md").exists())
            self.assertTrue((ROOT / "reports/thor_sm110_params.json").exists())
            self.assertTrue((ROOT / "docs/index.html").exists())
            self.assertTrue((ROOT / "docs/.nojekyll").exists())
            self.assertFalse((ROOT / ".github/workflows/pages.yml").exists())

    def test_run_all_all_suite_dry_run_records_explicit_suite_scaffold(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "all",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            suite_names = {row["suite"] for row in manifest["suite_scaffold"]}
            suite_rows = {row["suite"]: row for row in manifest["suite_scaffold"]}
            suite_scaffold_exists = (output / "suite_scaffold.json").exists()

        self.assertIn("quick", suite_names)
        self.assertIn("latency", suite_names)
        self.assertIn("issue_pipeline", suite_names)
        self.assertIn("memory", suite_names)
        self.assertIn("async_copy_tma_cluster", suite_names)
        self.assertIn("tensorcore", suite_names)
        self.assertIn("power", suite_names)
        self.assertIn("workload_gemm_attention", suite_names)
        self.assertEqual(suite_rows["latency"]["status"], "implemented_slice")
        self.assertIn("instruction_throughput", suite_rows["latency"]["targets"])
        self.assertEqual(suite_rows["memory"]["status"], "implemented_slice")
        self.assertIn("pointer_chase", suite_rows["memory"]["targets"])
        self.assertIn("shared_latency", suite_rows["memory"]["targets"])
        self.assertIn("memory_bandwidth", suite_rows["memory"]["targets"])
        self.assertEqual(suite_rows["tensorcore"]["status"], "implemented_slice")
        self.assertIn("tensorcore_probe", suite_rows["tensorcore"]["targets"])
        self.assertEqual(suite_rows["power"]["status"], "implemented_probe_slice")
        self.assertIn("device_query", suite_rows["power"]["targets"])
        self.assertNotIn("suite:latency:planned_not_implemented", manifest["unsupported_features"])
        self.assertNotIn("suite:memory:planned_not_implemented", manifest["unsupported_features"])
        self.assertNotIn("suite:tensorcore:planned_not_implemented", manifest["unsupported_features"])
        self.assertNotIn("suite:power:planned_not_implemented", manifest["unsupported_features"])
        self.assertNotIn("suite:workload_gemm_attention:planned_not_implemented", manifest["unsupported_features"])
        self.assertTrue(suite_scaffold_exists)

    def test_run_all_issue_pipeline_dry_run_records_runnable_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "issue_pipeline",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "issue_pipeline")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("issue_pipeline", scaffold["targets"])
        self.assertIn("pipeline_coissue_matrix.csv", scaffold["planned_outputs"])
        self.assertIn("warp_scheduler_sweep.csv", scaffold["planned_outputs"])
        self.assertIn("subcore_model.md", scaffold["planned_outputs"])
        self.assertNotIn("suite:issue_pipeline:planned_not_implemented", manifest["unsupported_features"])

    def test_run_all_latency_suite_dry_run_records_runnable_throughput_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "latency",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            instruction_status_exists = (output / "instruction_matrix_status.json").exists()
            instruction_compile_probes_exists = (output / "instruction_compile_probes.json").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "latency")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("instruction_latency", scaffold["targets"])
        self.assertIn("instruction_throughput", scaffold["targets"])
        self.assertTrue(instruction_status_exists)
        self.assertEqual(manifest["instruction_matrix_status_raw"], "instruction_matrix_status.json")
        self.assertTrue(instruction_compile_probes_exists)
        self.assertEqual(manifest["instruction_compile_probes_raw"], "instruction_compile_probes.json")
        self.assertEqual(manifest["instruction_compile_probes"], [])
        status_by_instruction = {row["instruction"]: row for row in manifest["instruction_matrix_status"]}
        self.assertIn("IADD3", status_by_instruction)
        self.assertIn("IMAD", status_by_instruction)
        self.assertIn("status", status_by_instruction["IMAD"])
        self.assertEqual(status_by_instruction["IMAD"]["measured_cases"], [])
        self.assertNotIn("suite:latency:planned_not_implemented", manifest["unsupported_features"])

    def test_run_all_async_suite_dry_run_records_probe_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "async_copy_tma_cluster",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            async_raw_exists = (output / "async_tma_cluster_probes.json").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "async_copy_tma_cluster")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("async_copy_sweep", scaffold["targets"])
        self.assertIn("async_mbarrier_cluster", scaffold["targets"])
        self.assertIn("async_dsmem_remote", scaffold["targets"])
        self.assertIn("async_tma_bandwidth", scaffold["targets"])
        self.assertIn("async_tma_cluster_feature_matrix.md", scaffold["planned_outputs"])
        self.assertIn("async_tma_cluster_probes.json", scaffold["planned_outputs"])
        self.assertIn("async_copy_sweep.csv", scaffold["planned_outputs"])
        self.assertIn("async_mbarrier_cluster.csv", scaffold["planned_outputs"])
        self.assertIn("async_dsmem_remote.csv", scaffold["planned_outputs"])
        self.assertIn("async_tma_bandwidth.csv", scaffold["planned_outputs"])
        self.assertTrue(async_raw_exists)
        self.assertEqual(manifest["async_tma_cluster_probes_raw"], "async_tma_cluster_probes.json")
        self.assertEqual(manifest["async_tma_cluster_probes"], [])
        self.assertEqual(manifest["async_tma_cluster"]["copy_sweep"], "async_copy_sweep.csv")
        self.assertEqual(manifest["async_tma_cluster"]["mbarrier_cluster"], "async_mbarrier_cluster.csv")
        self.assertEqual(manifest["async_tma_cluster"]["dsmem_remote"], "async_dsmem_remote.csv")
        self.assertEqual(manifest["async_tma_cluster"]["tma_bandwidth"], "async_tma_bandwidth.csv")
        self.assertNotIn(
            "suite:async_copy_tma_cluster:planned_not_implemented",
            manifest["unsupported_features"],
        )

    def test_cmake_declares_async_copy_sweep_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source = ROOT / "src/09_async_copy_tma_cluster/async_copy_sweep.cu"

        self.assertTrue(source.exists())
        self.assertIn(
            "add_cuda_benchmark(async_copy_sweep src/09_async_copy_tma_cluster/async_copy_sweep.cu)",
            cmake,
        )
        text = source.read_text()
        self.assertIn("cp.async.cg.shared.global", text)
        self.assertIn("cp_async_latency", text)
        self.assertIn("cp_async_throughput", text)
        self.assertIn("cp_async_inflight_depth", text)

    def test_cmake_declares_async_mbarrier_cluster_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source = ROOT / "src/09_async_copy_tma_cluster/async_mbarrier_cluster.cu"

        self.assertTrue(source.exists())
        self.assertIn(
            "add_cuda_benchmark(async_mbarrier_cluster src/09_async_copy_tma_cluster/async_mbarrier_cluster.cu)",
            cmake,
        )
        text = source.read_text()
        self.assertIn("mbarrier.arrive.shared.b64", text)
        self.assertIn("mbarrier_init_arrive_latency", text)
        self.assertIn("cluster_launch_overhead", text)
        self.assertIn("cudaLaunchKernelEx", text)

    def test_cmake_declares_async_dsmem_remote_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source = ROOT / "src/09_async_copy_tma_cluster/async_dsmem_remote.cu"

        self.assertTrue(source.exists())
        self.assertIn(
            "add_cuda_benchmark(async_dsmem_remote src/09_async_copy_tma_cluster/async_dsmem_remote.cu)",
            cmake,
        )
        text = source.read_text()
        self.assertIn("__cluster_map_shared_rank", text)
        self.assertIn("dsmem_remote_shared_load_latency", text)
        self.assertIn("cudaLaunchKernelEx", text)

    def test_cmake_declares_async_tma_bandwidth_target(self):
        cmake = (ROOT / "CMakeLists.txt").read_text()
        source = ROOT / "src/09_async_copy_tma_cluster/async_tma_bandwidth.cu"

        self.assertTrue(source.exists())
        self.assertIn(
            "add_cuda_benchmark(async_tma_bandwidth src/09_async_copy_tma_cluster/async_tma_bandwidth.cu)",
            cmake,
        )
        text = source.read_text()
        self.assertIn("cuTensorMapEncodeTiled", text)
        self.assertIn("cp_async_bulk_tensor_1d_global_to_shared", text)
        self.assertIn("tma_1d_global_to_shared_bandwidth", text)

    def test_run_all_workload_suite_dry_run_records_runnable_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "workload_gemm_attention",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            gemm_csv_exists = (output / "gemm_baselines.csv").exists()
            attention_csv_exists = (output / "attention_component_breakdown.csv").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "workload_gemm_attention")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("workload_gemm_attention", scaffold["targets"])
        self.assertIn("gemm_baselines.csv", scaffold["planned_outputs"])
        self.assertIn("attention_component_breakdown.csv", scaffold["planned_outputs"])
        self.assertTrue(gemm_csv_exists)
        self.assertTrue(attention_csv_exists)
        self.assertEqual(manifest["workload_gemm_attention"]["gemm_baselines"], "gemm_baselines.csv")
        self.assertEqual(
            manifest["workload_gemm_attention"]["attention_component_breakdown"],
            "attention_component_breakdown.csv",
        )
        self.assertEqual(manifest["workload_gemm_attention_rows"], [])
        self.assertNotIn(
            "suite:workload_gemm_attention:planned_not_implemented",
            manifest["unsupported_features"],
        )

    def test_run_all_memory_suite_dry_run_records_runnable_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "memory",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            memory_csv_exists = (output / "memory_hierarchy.csv").exists()
            shared_csv_exists = (output / "shared_bank_conflicts.csv").exists()
            bandwidth_csv_exists = (output / "bandwidth_sweep.csv").exists()
            cache_ops_csv_exists = (output / "cache_operator_sweep.csv").exists()
            uvm_csv_exists = (output / "uvm_coherence_sweep.csv").exists()
            pmu_csv_exists = (output / "memory_pmu_perf.csv").exists()
            capacity_csv_exists = (output / "memory_capacity_sweep.csv").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "memory")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("pointer_chase", scaffold["targets"])
        self.assertIn("shared_latency", scaffold["targets"])
        self.assertIn("memory_bandwidth", scaffold["targets"])
        self.assertIn("memory_cache_ops", scaffold["targets"])
        self.assertIn("memory_uvm_coherence", scaffold["targets"])
        self.assertIn("memory_capacity_probe", scaffold["targets"])
        self.assertIn("memory_hierarchy.csv", scaffold["planned_outputs"])
        self.assertIn("shared_bank_conflicts.csv", scaffold["planned_outputs"])
        self.assertIn("bandwidth_sweep.csv", scaffold["planned_outputs"])
        self.assertIn("cache_operator_sweep.csv", scaffold["planned_outputs"])
        self.assertIn("uvm_coherence_sweep.csv", scaffold["planned_outputs"])
        self.assertIn("memory_pmu_perf.csv", scaffold["planned_outputs"])
        self.assertIn("memory_capacity_sweep.csv", scaffold["planned_outputs"])
        self.assertTrue(memory_csv_exists)
        self.assertTrue(shared_csv_exists)
        self.assertTrue(bandwidth_csv_exists)
        self.assertTrue(cache_ops_csv_exists)
        self.assertTrue(uvm_csv_exists)
        self.assertTrue(pmu_csv_exists)
        self.assertTrue(capacity_csv_exists)
        self.assertEqual(manifest["memory"]["memory_hierarchy"], "memory_hierarchy.csv")
        self.assertEqual(manifest["memory"]["shared_bank_conflicts"], "shared_bank_conflicts.csv")
        self.assertEqual(manifest["memory"]["bandwidth_sweep"], "bandwidth_sweep.csv")
        self.assertEqual(manifest["memory"]["cache_operator_sweep"], "cache_operator_sweep.csv")
        self.assertEqual(manifest["memory"]["uvm_coherence_sweep"], "uvm_coherence_sweep.csv")
        self.assertEqual(manifest["memory"]["pmu_perf"], "memory_pmu_perf.csv")
        self.assertEqual(manifest["memory"]["capacity_sweep"], "memory_capacity_sweep.csv")
        self.assertEqual(manifest["memory_rows"], [])
        self.assertNotIn("suite:memory:planned_not_implemented", manifest["unsupported_features"])

    def test_run_all_tensorcore_suite_dry_run_records_runnable_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "tensorcore",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            feature_matrix_exists = (output / "tensorcore_feature_matrix.md").exists()
            latency_csv_exists = (output / "tensorcore_latency_throughput.csv").exists()
            cutlass_csv_exists = (output / "cutlass_profiler_best.csv").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "tensorcore")
        self.assertEqual(scaffold["status"], "implemented_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("tensorcore_probe", scaffold["targets"])
        self.assertIn("tensorcore_feature_matrix.md", scaffold["planned_outputs"])
        self.assertIn("tensorcore_latency_throughput.csv", scaffold["planned_outputs"])
        self.assertIn("cutlass_profiler_best.csv", scaffold["planned_outputs"])
        self.assertTrue(feature_matrix_exists)
        self.assertTrue(latency_csv_exists)
        self.assertTrue(cutlass_csv_exists)
        self.assertEqual(manifest["tensorcore"]["feature_matrix"], "tensorcore_feature_matrix.md")
        self.assertEqual(
            manifest["tensorcore"]["latency_throughput"],
            "tensorcore_latency_throughput.csv",
        )
        self.assertEqual(manifest["tensorcore"]["cutlass_profiler_best"], "cutlass_profiler_best.csv")
        self.assertNotIn("suite:tensorcore:planned_not_implemented", manifest["unsupported_features"])

    def test_run_all_power_suite_dry_run_records_probe_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = pathlib.Path(tmp) / "run"
            result = subprocess.run(
                [
                    sys.executable,
                    "scripts/run_all.py",
                    "--suite",
                    "power",
                    "--arch",
                    "sm_110",
                    "--reps",
                    "3",
                    "--output",
                    str(output),
                    "--dry-run",
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            manifest = json.loads((output / "manifest.json").read_text())
            power_csv_exists = (output / "power_model.csv").exists()
            guard_log_exists = (output / "thermal_guard_log.jsonl").exists()
            rail_csv_exists = (output / "power_rail_aggregation.csv").exists()
            empirical_json_exists = (output / "power_empirical_model.json").exists()

        scaffold = manifest["suite_scaffold"][0]
        self.assertEqual(scaffold["suite"], "power")
        self.assertEqual(scaffold["status"], "implemented_probe_slice")
        self.assertIn("device_query", scaffold["targets"])
        self.assertIn("power_active_sm", scaffold["targets"])
        self.assertIn("power_model.csv", scaffold["planned_outputs"])
        self.assertIn("thermal_guard_log.jsonl", scaffold["planned_outputs"])
        self.assertIn("power_active_sm_scaling.csv", scaffold["planned_outputs"])
        self.assertIn("power_workload_classes.csv", scaffold["planned_outputs"])
        self.assertIn("power_rail_aggregation.csv", scaffold["planned_outputs"])
        self.assertIn("power_empirical_model.json", scaffold["planned_outputs"])
        self.assertTrue(power_csv_exists)
        self.assertTrue(guard_log_exists)
        self.assertTrue(rail_csv_exists)
        self.assertTrue(empirical_json_exists)
        self.assertEqual(manifest["power_model"]["power_model"], "power_model.csv")
        self.assertEqual(manifest["power_model"]["thermal_guard_log"], "thermal_guard_log.jsonl")
        self.assertEqual(manifest["power_model"]["active_sm_scaling"], "power_active_sm_scaling.csv")
        self.assertEqual(manifest["power_model"]["workload_classes"], "power_workload_classes.csv")
        self.assertEqual(manifest["power_model"]["rail_aggregation"], "power_rail_aggregation.csv")
        self.assertEqual(manifest["power_model"]["empirical_model"], "power_empirical_model.json")
        self.assertEqual(manifest["power_model_rows"], [])
        self.assertEqual(manifest["power_active_sm_rows"], [])
        self.assertEqual(manifest["power_rail_rows"], [])
        self.assertEqual(manifest["power_empirical_model"]["status"], "insufficient_data")
        self.assertEqual(manifest["thermal_guard_events"], [])
        self.assertNotIn("suite:power:planned_not_implemented", manifest["unsupported_features"])

    def test_tensorcore_probe_records_requested_repetitions(self):
        source = (ROOT / "src/10_tensorcore/tensorcore_probe.cu").read_text()

        self.assertIn("sizeof(unsigned long long) * config.reps", source)
        self.assertIn("for (int rep = 0; rep < config.reps; ++rep)", source)
        self.assertIn("\"\\\"repetition\\\":\" << rep", source)

    def test_tensorcore_probe_declares_low_precision_wmma_and_fp8_status_cases(self):
        source = (ROOT / "src/10_tensorcore/tensorcore_probe.cu").read_text()

        for token in [
            "wmma_bf16_probe_kernel",
            "wmma_tf32_probe_kernel",
            "wmma_int8_probe_kernel",
            "tensorcore_wmma_bf16_probe",
            "tensorcore_wmma_tf32_probe",
            "tensorcore_wmma_int8_probe",
            "tensorcore_wmma_fp8_probe",
            "api_unavailable",
            "wmma_cpp_api",
            "developer.nvidia.com/blog/introducing-nvidia-jetson-thor",
        ]:
            self.assertIn(token, source)

    def test_async_feature_probe_tool_declares_requested_registry(self):
        source_path = ROOT / "tools/async_feature_probes.py"

        self.assertTrue(source_path.exists())
        source = source_path.read_text()
        for token in [
            "cp_async_cg",
            "cp_async_bulk",
            "mbarrier",
            "cluster_launch",
            "dsmem",
            "tma_tensormap",
        ]:
            self.assertIn(token, source)


if __name__ == "__main__":
    unittest.main()
