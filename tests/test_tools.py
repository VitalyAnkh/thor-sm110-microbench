import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


def load_module(relative_path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ParseTegrastatsTests(unittest.TestCase):
    def test_parse_line_extracts_gpu_power_freq_and_temperature(self):
        mod = load_module("tools/parse_tegrastats.py", "parse_tegrastats")
        line = (
            "RAM 5032/62831MB CPU [1%@729,0%@729] "
            "GR3D_FREQ 42%@1000 EMC_FREQ 10%@2133 "
            "GPU@48.5C CPU@45.0C VDD_GPU 3456mW/5123mW"
        )

        parsed = mod.parse_line(line)

        self.assertEqual(parsed["gr3d_util_pct"], 42.0)
        self.assertEqual(parsed["gr3d_freq_mhz"], 1000.0)
        self.assertEqual(parsed["emc_util_pct"], 10.0)
        self.assertEqual(parsed["emc_freq_mhz"], 2133.0)
        self.assertEqual(parsed["gpu_temp_c"], 48.5)
        self.assertEqual(parsed["vdd_gpu_mw"], 3456.0)

    def test_parse_line_accepts_lowercase_jetson_temperature_keys(self):
        mod = load_module("tools/parse_tegrastats.py", "parse_tegrastats")
        line = "gpu@37.156C cpu@36.781C soc012@36.593C VDD_GPU 2382mW/2382mW"

        parsed = mod.parse_line(line)

        self.assertEqual(parsed["gpu_temp_c"], 37.156)
        self.assertEqual(parsed["cpu_temp_c"], 36.781)
        self.assertEqual(parsed["soc_temp_c"], 36.593)


class ParseSassTests(unittest.TestCase):
    def test_extract_kernel_entries_counts_payload_opcode(self):
        mod = load_module("tools/parse_sass.py", "parse_sass")
        sass = """
        Function : _Z18iadd3_latency_kernelPyy
        /*0000*/                   IADD3 R1, R1, 0x1, RZ ;
        /*0010*/                   IADD3 R1, R1, 0x1, RZ ;
        /*0020*/                   STG.E [R2], R1 ;
        Function : _Z17ffma_latency_kernelPfy
        /*0000*/                   FFMA R4, R4, R5, R6 ;
        """

        entries = mod.extract_kernel_entries(sass)

        self.assertEqual(entries[0]["kernel"], "_Z18iadd3_latency_kernelPyy")
        self.assertEqual(entries[0]["opcode_counts"]["IADD3"], 2)
        self.assertEqual(entries[0]["opcode_counts"]["STG"], 1)
        self.assertEqual(entries[1]["opcode_counts"]["FFMA"], 1)

    def test_extract_kernel_entries_records_control_words_and_reuse_metadata(self):
        mod = load_module("tools/parse_sass.py", "parse_sass")
        sass = """
        Function : _Z18iadd3_latency_kernelPyy
        /*0000*/                   IADD3 R1, R2.reuse, 0x1, RZ ;                  /* 0x0000000102017810 */
                                                                                  /* 0x000fe20007ffe0ff */
        /*0010*/                   STG.E [R4], R1 ;                              /* 0x0000000104007986 */
                                                                                  /* 0x001fe2000c101b04 */
        """

        entries = mod.extract_kernel_entries(sass)

        first = entries[0]["instructions"][0]
        self.assertEqual(first["address"], "0000")
        self.assertEqual(first["instruction_encoding"], "0x0000000102017810")
        self.assertEqual(first["control_word"], "0x000fe20007ffe0ff")
        self.assertTrue(first["reuse_present"])
        self.assertEqual(entries[0]["encoded_instruction_count"], 2)
        self.assertEqual(entries[0]["control_word_count"], 2)
        self.assertTrue(entries[0]["has_reuse_flags"])

    def test_validate_payload_separates_opcode_evidence_from_strict_match(self):
        mod = load_module("tools/parse_sass.py", "parse_sass")
        entry = {
            "kernel": "_Z20iadd3_latency_kernelPyPjii",
            "opcode_counts": {"IADD3": 4, "STG": 1},
            "spill_or_local_access": False,
        }

        validation = mod.validate_payload(entry, "IADD3", expected_count=1024)

        self.assertTrue(validation["opcode_present"])
        self.assertEqual(validation["actual_opcode_count"], 4)
        self.assertEqual(validation["expected_opcode_count"], 1024)
        self.assertFalse(validation["strict_count_match"])
        self.assertFalse(validation["valid_sass"])
        self.assertIn("expected 1024 IADD3, found 4", validation["errors"])
        self.assertEqual(validation["static_opcode_count"], 4)
        self.assertEqual(validation["dynamic_expected_opcode_count"], 1024)
        self.assertFalse(validation["static_matches_dynamic_payload"])

    def test_validate_payload_can_record_static_count_without_dynamic_payload(self):
        mod = load_module("tools/parse_sass.py", "parse_sass")
        entry = {
            "kernel": "_Z22ffma_throughput_kernelILi32EEvPyPfii",
            "opcode_counts": {"FFMA": 64},
            "spill_or_local_access": False,
        }

        validation = mod.validate_payload(entry, "FFMA")

        self.assertEqual(validation["static_opcode_count"], 64)
        self.assertIsNone(validation["dynamic_expected_opcode_count"])
        self.assertIsNone(validation["static_matches_dynamic_payload"])
        self.assertTrue(validation["opcode_present"])

    def test_validate_payload_reports_non_payload_helper_opcode_summary(self):
        mod = load_module("tools/parse_sass.py", "parse_sass")
        entry = {
            "kernel": "_Z20iadd3_latency_kernelPyPjii",
            "opcode_counts": {"IADD3": 4, "CS2R": 2, "STG": 1, "LDC": 3},
            "spill_or_local_access": False,
        }

        validation = mod.validate_payload(entry, "IADD3")

        self.assertEqual(validation["helper_instruction_count"], 6)
        self.assertEqual(validation["helper_opcode_counts"], {"CS2R": 2, "LDC": 3, "STG": 1})
        self.assertEqual(validation["helper_opcode_count"], 3)


class RunAllSassAnnotationTests(unittest.TestCase):
    def test_sass_validation_rules_cover_latency_throughput_cases(self):
        mod = load_module("scripts/run_all.py", "run_all_throughput_rules")

        for opcode in ["iadd3", "ffma", "lop3", "fadd", "fmul"]:
            self.assertIn(f"{opcode}_ilp1_throughput", mod.SASS_VALIDATION_RULES)
            self.assertIn(f"{opcode}_ilp32_throughput", mod.SASS_VALIDATION_RULES)
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["iadd3_ilp32_throughput"]["target"],
            "instruction_throughput",
        )
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["ffma_ilp32_throughput"]["target"],
            "instruction_throughput",
        )
        self.assertEqual(mod.SASS_VALIDATION_RULES["lop3_ilp32_throughput"]["opcode"], "LOP3")
        self.assertEqual(mod.SASS_VALIDATION_RULES["fadd_ilp32_throughput"]["opcode"], "FADD")
        self.assertEqual(mod.SASS_VALIDATION_RULES["fmul_ilp32_throughput"]["opcode"], "FMUL")
        for prefix, opcode in [
            ("imad", "IMAD"),
            ("imad_hi", "IMAD"),
            ("shf", "SHF"),
            ("prmt", "PRMT"),
            ("popc", "POPC"),
            ("flo", "FLO"),
            ("dp4a", "IDP"),
            ("byte_halfword_simd", "IDP"),
            ("dadd", "DADD"),
            ("dmul", "DMUL"),
            ("dfma", "DFMA"),
            ("mufu_lg2", "MUFU"),
            ("mufu_sin", "MUFU"),
            ("mufu_cos", "MUFU"),
            ("rcp", "MUFU"),
            ("rsq", "MUFU"),
            ("sqrt", "MUFU"),
            ("bra", "BRA"),
            ("shfl", "SHFL"),
            ("vote", "VOTE"),
            ("match", "MATCH"),
            ("redux", "REDUX"),
            ("s2r", "S2UR"),
        ]:
            self.assertIn(f"{prefix}_dep_chain", mod.SASS_VALIDATION_RULES)
            self.assertIn(f"{prefix}_ilp1_throughput", mod.SASS_VALIDATION_RULES)
            self.assertIn(f"{prefix}_ilp32_throughput", mod.SASS_VALIDATION_RULES)
            self.assertEqual(mod.SASS_VALIDATION_RULES[f"{prefix}_dep_chain"]["opcode"], opcode)
            self.assertEqual(mod.SASS_VALIDATION_RULES[f"{prefix}_ilp32_throughput"]["opcode"], opcode)
        for prefix, opcode in [
            ("isetp", "ISETP"),
            ("sel", "SEL"),
        ]:
            self.assertIn(f"{prefix}_ilp1_throughput", mod.SASS_VALIDATION_RULES)
            self.assertIn(f"{prefix}_ilp32_throughput", mod.SASS_VALIDATION_RULES)
            self.assertNotIn(f"{prefix}_dep_chain", mod.SASS_VALIDATION_RULES)
            self.assertEqual(mod.SASS_VALIDATION_RULES[f"{prefix}_ilp32_throughput"]["opcode"], opcode)
        self.assertIn("mufu_ex2_ilp1_throughput", mod.SASS_VALIDATION_RULES)
        self.assertIn("mufu_ex2_ilp32_throughput", mod.SASS_VALIDATION_RULES)
        self.assertEqual(mod.SASS_VALIDATION_RULES["mufu_ex2_ilp32_throughput"]["opcode"], "MUFU")
        for prefix, opcode in [
            ("fp32_fp16", "F2FP"),
            ("fp32_bf16", "F2FP"),
            ("fp8_pack", "F2FP"),
            ("fp8_unpack", "F2FP"),
            ("fp4_convert", "F2FP"),
            ("fp6_convert", "F2FP"),
            ("mx_convert", "F2FP"),
        ]:
            self.assertIn(f"{prefix}_ilp1_throughput", mod.SASS_VALIDATION_RULES)
            self.assertIn(f"{prefix}_ilp32_throughput", mod.SASS_VALIDATION_RULES)
            self.assertEqual(mod.SASS_VALIDATION_RULES[f"{prefix}_ilp32_throughput"]["opcode"], opcode)
        for case, opcode in [
            ("issue_iadd3_ilp8_saturation", "IADD3"),
            ("issue_ffma_ilp8_saturation", "FFMA"),
            ("issue_mufu_ex2_saturation", "MUFU"),
            ("active_warp_iadd3_w64", "IADD3"),
        ]:
            self.assertIn(case, mod.SASS_VALIDATION_RULES)
            self.assertEqual(mod.SASS_VALIDATION_RULES[case]["target"], "issue_pipeline")
            self.assertEqual(mod.SASS_VALIDATION_RULES[case]["opcode"], opcode)
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["coissue_iadd3_ffma_ilp8"]["secondary_opcode"],
            "FFMA",
        )
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["coissue_iadd3_mufu_ilp8"]["secondary_opcode"],
            "MUFU",
        )
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["tma_1d_global_to_shared_bandwidth"]["target"],
            "async_tma_bandwidth",
        )
        self.assertEqual(
            mod.SASS_VALIDATION_RULES["tma_1d_global_to_shared_bandwidth"]["opcode"],
            "UTMALDG",
        )

    def test_prepare_build_dir_falls_back_when_stale_cache_cannot_be_removed(self):
        mod = load_module("scripts/run_all.py", "run_all_build_dir")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            output_dir = root / "data/raw/run"
            primary = root / "build/sm_110"
            primary.mkdir(parents=True)
            (primary / "CMakeCache.txt").write_text("CMAKE_HOME_DIRECTORY:INTERNAL=/workspace\n")
            original_root = mod.ROOT
            original_rmtree = mod.shutil.rmtree

            def deny_primary_rmtree(path):
                if pathlib.Path(path) == primary:
                    raise PermissionError("denied")
                return original_rmtree(path)

            mod.ROOT = root
            mod.shutil.rmtree = deny_primary_rmtree
            try:
                build_dir, statuses = mod.prepare_build_dir("sm_110", output_dir)
                build_dir_exists = build_dir.exists()
            finally:
                mod.ROOT = original_root
                mod.shutil.rmtree = original_rmtree

        self.assertEqual(build_dir, root / "build/host/sm_110")
        self.assertTrue(build_dir_exists)
        self.assertTrue(statuses[0]["stale"])
        self.assertFalse(statuses[0]["cleared"])
        self.assertIn("PermissionError", statuses[0]["reason"])

    def test_dump_sass_uses_kept_cubin_for_nvdisasm(self):
        mod = load_module("scripts/run_all.py", "run_all_nvdisasm_cubin")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            build_dir = root / "build/sm_110a"
            build_dir.mkdir(parents=True)
            exe = build_dir / "instruction_latency"
            exe.write_text("elf placeholder\n")
            keep_dir = root / "build/keep/instruction_latency"
            keep_dir.mkdir(parents=True)
            kept_cubin = keep_dir / "instruction_latency.cubin"
            kept_cubin.write_text("cubin placeholder\n")
            output_dir = root / "run"
            output_dir.mkdir()
            commands = []
            original_root = mod.ROOT
            original_which = mod.shutil.which
            original_run = mod.run_command
            try:
                mod.ROOT = root
                mod.shutil.which = lambda name: f"/usr/local/cuda/bin/{name}" if name in {"cuobjdump", "nvdisasm"} else original_which(name)

                def fake_run(cmd, cwd=None, timeout=None):
                    commands.append(cmd)
                    return {
                        "cmd": cmd,
                        "cwd": str(root),
                        "started": "2026-07-03T00:00:00+00:00",
                        "finished": "2026-07-03T00:00:00+00:00",
                        "returncode": 0,
                        "stdout": "Function : kernel\n/*0000*/ IADD3 R1, R2, R3, RZ ;\n",
                        "stderr": "",
                    }

                mod.run_command = fake_run
                result = mod.dump_sass(build_dir, "instruction_latency", output_dir)
                nvdisasm_sass_exists = (output_dir / "sass/instruction_latency.nvdisasm.sass").exists()
            finally:
                mod.ROOT = original_root
                mod.shutil.which = original_which
                mod.run_command = original_run

        nvdisasm_cmds = [cmd for cmd in commands if cmd[0] == "nvdisasm"]
        self.assertEqual(nvdisasm_cmds[0][1], str(kept_cubin))
        self.assertEqual(result["nvdisasm_input"], str(kept_cubin))
        self.assertTrue(nvdisasm_sass_exists)

    def test_collect_compile_artifacts_records_target_source_keep_outputs_and_sass(self):
        mod = load_module("scripts/run_all.py", "run_all_compile_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "CMakeLists.txt").write_text(
                "add_cuda_benchmark(device_query src/00_device_query/device_query.cu)\n"
                "add_cuda_benchmark(instruction_latency src/03_instruction_latency/instruction_latency.cu)\n"
            )
            source = root / "src/03_instruction_latency/instruction_latency.cu"
            source.parent.mkdir(parents=True)
            source.write_text("__global__ void k() {}\n")
            build_dir = root / "build/sm_110a"
            build_dir.mkdir(parents=True)
            (build_dir / "instruction_latency").write_text("exe\n")
            keep_dir = root / "build/keep/instruction_latency"
            keep_dir.mkdir(parents=True)
            (keep_dir / "instruction_latency.ptx").write_text("// ptx\n")
            (keep_dir / "instruction_latency.cubin").write_text("cubin\n")
            output_dir = root / "run"
            sass_dir = output_dir / "sass"
            sass_dir.mkdir(parents=True)
            (output_dir / "cmake_configure.log").write_text("configure\n")
            (output_dir / "cmake_build.log").write_text("build\n")
            (sass_dir / "instruction_latency.cuobjdump.log").write_text("cuobjdump log\n")
            (sass_dir / "instruction_latency.nvdisasm.log").write_text("nvdisasm log\n")
            (sass_dir / "instruction_latency.cuobjdump.sass").write_text("sass\n")
            (sass_dir / "instruction_latency.nvdisasm.sass").write_text("nvdisasm sass\n")
            original_root = mod.ROOT
            try:
                mod.ROOT = root
                rows = mod.collect_compile_artifacts(
                    build_dir,
                    output_dir,
                    [{"suite": "latency", "targets": ["device_query", "instruction_latency"]}],
                    [
                        {
                            "target": "instruction_latency",
                            "cuobjdump": str(sass_dir / "instruction_latency.cuobjdump.sass"),
                            "nvdisasm": str(sass_dir / "instruction_latency.nvdisasm.sass"),
                            "nvdisasm_input": str(keep_dir / "instruction_latency.cubin"),
                        }
                    ],
                )
            finally:
                mod.ROOT = original_root

        by_target = {row["target"]: row for row in rows}
        row = by_target["instruction_latency"]
        self.assertTrue(row["source_exists"])
        self.assertTrue(row["executable_exists"])
        self.assertEqual(row["ptx_count"], 1)
        self.assertEqual(row["cubin_count"], 1)
        self.assertTrue(row["cuobjdump_exists"])
        self.assertTrue(row["nvdisasm_exists"])
        self.assertTrue(row["cmake_configure_log_exists"])
        self.assertTrue(row["cmake_build_log_exists"])
        self.assertTrue(row["complete"])

    def test_annotate_sass_validation_links_opcode_evidence_without_strict_validity(self):
        mod = load_module("scripts/run_all.py", "run_all")
        benchmarks = [
            {
                "case": "iadd3_dep_chain",
                "payload_instructions": 1024,
                "cycles_min": 11,
                "valid_sass": False,
            }
        ]
        sass_results = [
            {
                "target": "instruction_latency",
                "entries": [
                    {
                        "kernel": "_Z20iadd3_latency_kernelPyPjii",
                        "opcode_counts": {"IADD3": 4},
                        "encoded_instruction_count": 4,
                        "control_word_count": 4,
                        "has_reuse_flags": True,
                        "spill_or_local_access": False,
                    }
                ],
            }
        ]

        mod.annotate_sass_validation(benchmarks, sass_results)

        row = benchmarks[0]
        self.assertEqual(row["sass_manifest"], "sass_manifest.json#iadd3_dep_chain")
        self.assertEqual(row["sass_kernel"], "_Z20iadd3_latency_kernelPyPjii")
        self.assertEqual(row["sass_expected_opcode"], "IADD3")
        self.assertTrue(row["sass_opcode_present"])
        self.assertEqual(row["sass_opcode_count"], 4)
        self.assertEqual(row["sass_static_opcode_count"], 4)
        self.assertEqual(row["sass_dynamic_expected_opcode_count"], 1024)
        self.assertFalse(row["sass_static_matches_dynamic_payload"])
        self.assertFalse(row["sass_strict_count_match"])
        self.assertFalse(row["valid_sass"])
        self.assertIn("expected 1024 IADD3, found 4", row["sass_validation_errors"])
        self.assertEqual(row["sass_control_word_count"], 4)
        self.assertEqual(row["sass_encoded_instruction_count"], 4)
        self.assertTrue(row["sass_reuse_flags_present"])
        self.assertEqual(row["sass_helper_instruction_count"], 0)

    def test_annotate_sass_validation_records_secondary_coissue_opcode(self):
        mod = load_module("scripts/run_all.py", "run_all_coissue_sass")
        benchmarks = [
            {
                "case": "coissue_iadd3_ffma_ilp8",
                "payload_instructions": 2048,
                "cycles_min": 22,
                "valid_sass": False,
            }
        ]
        sass_results = [
            {
                "target": "issue_pipeline",
                "entries": [
                    {
                        "kernel": "_Z25coissue_iadd3_ffma_kernelPyPjii",
                        "opcode_counts": {"IADD3": 8, "FFMA": 8},
                        "spill_or_local_access": False,
                    }
                ],
            }
        ]

        mod.annotate_sass_validation(benchmarks, sass_results)

        row = benchmarks[0]
        self.assertTrue(row["sass_opcode_present"])
        self.assertEqual(row["sass_expected_opcode"], "IADD3")
        self.assertTrue(row["sass_secondary_opcode_present"])
        self.assertEqual(row["sass_secondary_expected_opcode"], "FFMA")
        self.assertEqual(row["sass_secondary_opcode_count"], 8)

    def test_issue_pipeline_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_issue_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            benchmarks = [
                {
                    "case": "issue_iadd3_ilp8_saturation",
                    "method": "single_pipeline_saturation",
                    "instruction_a": "IADD3",
                    "cycles_median": 100.0,
                    "cycles_per_instruction_median": 0.1,
                    "sass_opcode_present": True,
                },
                {
                    "case": "coissue_iadd3_ffma_ilp8",
                    "method": "coissue_matrix",
                    "instruction_a": "IADD3",
                    "instruction_b": "FFMA",
                    "cycles_median": 130.0,
                    "cycles_per_instruction_median": 0.13,
                    "sass_opcode_present": True,
                    "sass_secondary_opcode_present": True,
                },
                {
                    "case": "active_warp_iadd3_w64",
                    "method": "active_warp_sweep",
                    "instruction_a": "IADD3",
                    "active_warps": 64,
                    "observed_sm_count": 2,
                    "cycles_median": 200.0,
                    "cycles_per_instruction_median": 0.2,
                    "sass_opcode_present": True,
                },
            ]

            artifacts = mod.write_issue_pipeline_artifacts(output_dir, benchmarks)

            coissue = (output_dir / "pipeline_coissue_matrix.csv").read_text()
            warp = (output_dir / "warp_scheduler_sweep.csv").read_text()
            model = (output_dir / "subcore_model.md").read_text()

        self.assertEqual(artifacts["pipeline_coissue_matrix"], "pipeline_coissue_matrix.csv")
        self.assertIn("coissue_iadd3_ffma_ilp8", coissue)
        self.assertIn("secondary_opcode_present", coissue)
        self.assertIn("active_warp_iadd3_w64", warp)
        self.assertIn("## Observed", model)
        self.assertIn("## Inferred", model)
        self.assertIn("No fixed subcore mapping is inferred", model)

    def test_async_copy_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_async_copy_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            benchmarks = [
                {
                    "case": "cp_async_latency_16b",
                    "suite": "async_copy_tma_cluster",
                    "method": "cp_async_latency",
                    "bytes_per_operation": 16,
                    "copy_count": 1,
                    "inflight_groups": 1,
                    "cycles_median": 120.0,
                    "cycles_per_operation_median": 120.0,
                    "bytes_per_cycle_median": 0.13,
                    "sass_expected_opcode": "LDGSTS",
                    "sass_opcode_present": True,
                    "samples": 3,
                },
                {
                    "case": "cp_async_throughput_16b_x16",
                    "suite": "async_copy_tma_cluster",
                    "method": "cp_async_throughput",
                    "bytes_per_operation": 16,
                    "copy_count": 16,
                    "inflight_groups": 4,
                    "cycles_median": 320.0,
                    "cycles_per_operation_median": 20.0,
                    "bytes_per_cycle_median": 0.8,
                    "sass_expected_opcode": "LDGSTS",
                    "sass_opcode_present": True,
                    "samples": 3,
                },
                {
                    "case": "cp_async_inflight_depth_8",
                    "suite": "async_copy_tma_cluster",
                    "method": "cp_async_inflight_depth",
                    "bytes_per_operation": 16,
                    "copy_count": 8,
                    "inflight_groups": 8,
                    "cycles_median": 280.0,
                    "cycles_per_operation_median": 35.0,
                    "bytes_per_cycle_median": 0.45,
                    "sass_expected_opcode": "LDGSTS",
                    "sass_opcode_present": True,
                    "samples": 3,
                },
            ]

            artifacts = mod.write_async_copy_artifacts(output_dir, benchmarks)
            sweep = (output_dir / "async_copy_sweep.csv").read_text()

        self.assertEqual(artifacts["copy_sweep"], "async_copy_sweep.csv")
        self.assertIn("cp_async_latency_16b", sweep)
        self.assertIn("cp_async_throughput_16b_x16", sweep)
        self.assertIn("cp_async_inflight_depth_8", sweep)
        self.assertIn("bytes_per_cycle_median", sweep)

    def test_async_mbarrier_cluster_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_async_mbarrier_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            benchmarks = [
                {
                    "case": "mbarrier_init_arrive_latency",
                    "suite": "async_copy_tma_cluster",
                    "method": "mbarrier_latency",
                    "cycles_median": 80.0,
                    "cycles_per_operation_median": 0.08,
                    "payload_instructions": 1024,
                    "sass_expected_opcode": "SYNCS",
                    "sass_opcode_present": True,
                    "samples": 3,
                },
                {
                    "case": "cluster_launch_overhead",
                    "suite": "async_copy_tma_cluster",
                    "method": "cluster_launch_overhead",
                    "elapsed_us_median": 9.5,
                    "baseline_elapsed_us_median": 8.0,
                    "overhead_us_median": 1.5,
                    "cluster_dim_x": 1,
                    "samples": 3,
                },
            ]

            artifacts = mod.write_async_copy_artifacts(output_dir, benchmarks)
            sweep = (output_dir / "async_mbarrier_cluster.csv").read_text()

        self.assertEqual(artifacts["mbarrier_cluster"], "async_mbarrier_cluster.csv")
        self.assertIn("mbarrier_init_arrive_latency", sweep)
        self.assertIn("cluster_launch_overhead", sweep)
        self.assertIn("overhead_us_median", sweep)

    def test_async_dsmem_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_async_dsmem_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            benchmarks = [
                {
                    "case": "dsmem_remote_shared_load_latency",
                    "suite": "async_copy_tma_cluster",
                    "method": "dsmem_remote_access",
                    "cycles_median": 96.0,
                    "cycles_per_operation_median": 0.096,
                    "payload_instructions": 1024,
                    "cluster_dim_x": 2,
                    "peer_rank": 1,
                    "sass_expected_opcode": "LD",
                    "sass_opcode_present": True,
                    "samples": 3,
                }
            ]

            artifacts = mod.write_async_copy_artifacts(output_dir, benchmarks)
            sweep = (output_dir / "async_dsmem_remote.csv").read_text()

        self.assertEqual(artifacts["dsmem_remote"], "async_dsmem_remote.csv")
        self.assertIn("dsmem_remote_shared_load_latency", sweep)
        self.assertIn("cycles_per_operation_median", sweep)
        self.assertIn("cluster_dim_x", sweep)

    def test_async_tma_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_async_tma_artifacts")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            benchmarks = [
                {
                    "case": "tma_1d_global_to_shared_bandwidth",
                    "suite": "async_copy_tma_cluster",
                    "method": "tma_bandwidth",
                    "status": "supported",
                    "bytes_per_operation": 1024,
                    "total_bytes": 1048576,
                    "cycles_median": 4096.0,
                    "bytes_per_cycle_median": 256.0,
                    "payload_instructions": 1024,
                    "sass_expected_opcode": "UTMALDG",
                    "sass_opcode_present": True,
                    "samples": 3,
                }
            ]

            artifacts = mod.write_async_copy_artifacts(output_dir, benchmarks)
            sweep = (output_dir / "async_tma_bandwidth.csv").read_text()

        self.assertEqual(artifacts["tma_bandwidth"], "async_tma_bandwidth.csv")
        self.assertIn("tma_1d_global_to_shared_bandwidth", sweep)
        self.assertIn("bytes_per_cycle_median", sweep)
        self.assertIn("sass_opcode_present", sweep)

    def test_workload_artifacts_are_written_from_raw_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_workload_artifacts")
        records = [
            {
                "case": "gemm_cublas_sgemm_fp32_128",
                "suite": "workload_gemm_attention",
                "method": "cublas_gemm",
                "component": "gemm",
                "precision": "fp32",
                "m": 128,
                "n": 128,
                "k": 128,
                "elapsed_ms": 0.12,
                "gflops": 34.9,
                "correct": True,
            },
            {
                "case": "gemm_cublas_gemmex_fp16_128",
                "suite": "workload_gemm_attention",
                "method": "cublas_gemm",
                "component": "gemm",
                "precision": "fp16",
                "m": 128,
                "n": 128,
                "k": 128,
                "elapsed_ms": 0.08,
                "gflops": 52.1,
                "correct": True,
            },
            {
                "case": "attention_qk_component",
                "suite": "workload_gemm_attention",
                "method": "attention_component",
                "component": "qk",
                "sequence_length": 32,
                "head_dim": 32,
                "elapsed_ms": 0.04,
                "gflops": 1.6,
                "correct": True,
            },
            {
                "case": "attention_full_fp32_s32_d32",
                "suite": "workload_gemm_attention",
                "method": "attention_full",
                "component": "full_attention",
                "precision": "fp32",
                "sequence_length": 32,
                "head_dim": 32,
                "elapsed_ms": 0.20,
                "gflops": 0.9,
                "correct": True,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            artifacts = mod.write_workload_artifacts(output_dir, records)
            gemm = (output_dir / "gemm_baselines.csv").read_text()
            attention = (output_dir / "attention_component_breakdown.csv").read_text()
            full_attention = (output_dir / "attention_full_kernels.csv").read_text()

        self.assertEqual(artifacts["gemm_baselines"], "gemm_baselines.csv")
        self.assertEqual(artifacts["attention_component_breakdown"], "attention_component_breakdown.csv")
        self.assertEqual(artifacts["attention_full_kernels"], "attention_full_kernels.csv")
        self.assertIn("gemm_cublas_sgemm_fp32_128", gemm)
        self.assertIn("gemm_cublas_gemmex_fp16_128", gemm)
        self.assertIn("elapsed_ms_median", gemm)
        self.assertIn("attention_qk_component", attention)
        self.assertIn("gflops_max", attention)
        self.assertIn("attention_full_fp32_s32_d32", full_attention)

    def test_memory_artifacts_are_written_from_summary_and_raw_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_memory_artifacts")
        benchmarks = [
            {
                "case": "global_pointer_chase_16kb_stride256b",
                "method": "pointer_chase",
                "cycles_per_instruction_median": 12.5,
                "sass_opcode_present": True,
                "samples": 3,
            },
            {
                "case": "shared_pointer_chase_stride32b",
                "method": "shared_pointer_chase",
                "cycles_per_instruction_median": 3.25,
                "sass_opcode_present": True,
                "samples": 3,
            },
        ]
        records = [
            {
                "suite": "memory",
                "case": "global_bandwidth_copy_coalesced_16mb",
                "method": "global_bandwidth",
                "operation": "copy",
                "bytes": 16777216,
                "elapsed_ms": 0.25,
                "gbps": 67.1,
            },
            {
                "suite": "memory",
                "case": "global_bandwidth_read_coalesced_16mb",
                "method": "global_bandwidth",
                "operation": "read",
                "bytes": 16777216,
                "elapsed_ms": 0.20,
                "gbps": 83.8,
            },
            {
                "suite": "memory",
                "case": "cache_operator_ca_16mb",
                "method": "cache_operator",
                "cache_operator": "ca",
                "access_pattern": "coalesced",
                "size_bytes": 16777216,
                "bytes": 67108864,
                "iterations": 4,
                "blocks": 256,
                "threads_per_block": 256,
                "elapsed_ms": 0.19,
                "gbps": 353.2,
            },
            {
                "suite": "memory",
                "case": "cache_operator_cg_16mb",
                "method": "cache_operator",
                "cache_operator": "cg",
                "access_pattern": "coalesced",
                "size_bytes": 16777216,
                "bytes": 67108864,
                "iterations": 4,
                "blocks": 256,
                "threads_per_block": 256,
                "elapsed_ms": 0.22,
                "gbps": 305.0,
            },
            {
                "suite": "memory",
                "case": "uvm_managed_gpu_read_after_cpu_write",
                "method": "uvm_coherence",
                "allocation_type": "cudaMallocManaged",
                "access_pattern": "gpu_read_after_cpu_write",
                "support_status": "supported",
                "size_bytes": 1048576,
                "cpu_write_ms": 0.10,
                "gpu_elapsed_ms": 0.15,
                "roundtrip_ms": 0.25,
                "gbps": 6.99,
            },
            {
                "suite": "memory",
                "case": "perf_tool_availability",
                "method": "pmu_perf",
                "pmu_scope": "tool",
                "status": "unavailable",
                "perf_available": False,
                "event_count": 0,
                "reason": "perf command not found",
                "notes": ["perf command not found"],
            },
            {
                "suite": "memory",
                "case": "memory_capacity_touch_64mb",
                "method": "capacity_sweep",
                "status": "measured",
                "size_bytes": 67108864,
                "safe_limit_bytes": 1073741824,
                "gpu_free_bytes": 8589934592,
                "gpu_total_bytes": 17179869184,
                "elapsed_ms": 0.5,
                "gbps": 134.2,
                "notes": [],
            },
            {
                "suite": "memory",
                "case": "memory_capacity_touch_2048mb",
                "method": "capacity_sweep",
                "status": "skipped_safety_cap",
                "size_bytes": 2147483648,
                "safe_limit_bytes": 1073741824,
                "gpu_free_bytes": 8589934592,
                "gpu_total_bytes": 17179869184,
                "reason": "size exceeds configured safety cap",
                "notes": ["set THOR_MEMORY_CAPACITY_MAX_MB to opt in"],
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            (output_dir / "memory_pmu_probe.json").write_text(
                json.dumps({"rows": records[-1:], "commands": [{"name": "perf_list_pmu"}]})
            )
            artifacts = mod.write_memory_artifacts(output_dir, benchmarks, records)
            memory = (output_dir / "memory_hierarchy.csv").read_text()
            shared = (output_dir / "shared_bank_conflicts.csv").read_text()
            bandwidth = (output_dir / "bandwidth_sweep.csv").read_text()
            cache_ops = (output_dir / "cache_operator_sweep.csv").read_text()
            uvm = (output_dir / "uvm_coherence_sweep.csv").read_text()
            pmu = (output_dir / "memory_pmu_perf.csv").read_text()
            capacity = (output_dir / "memory_capacity_sweep.csv").read_text()
            pmu_raw = json.loads((output_dir / "memory_pmu_probe.json").read_text())

        self.assertEqual(artifacts["memory_hierarchy"], "memory_hierarchy.csv")
        self.assertEqual(artifacts["shared_bank_conflicts"], "shared_bank_conflicts.csv")
        self.assertEqual(artifacts["bandwidth_sweep"], "bandwidth_sweep.csv")
        self.assertEqual(artifacts["cache_operator_sweep"], "cache_operator_sweep.csv")
        self.assertEqual(artifacts["uvm_coherence_sweep"], "uvm_coherence_sweep.csv")
        self.assertEqual(artifacts["pmu_perf"], "memory_pmu_perf.csv")
        self.assertEqual(artifacts["capacity_sweep"], "memory_capacity_sweep.csv")
        self.assertIn("global_pointer_chase_16kb_stride256b", memory)
        self.assertIn("shared_pointer_chase_stride32b", shared)
        self.assertIn("global_bandwidth_copy_coalesced_16mb", bandwidth)
        self.assertIn("cache_operator_ca_16mb", cache_ops)
        self.assertIn("cache_operator_cg_16mb", cache_ops)
        self.assertIn("gbps_median", cache_ops)
        self.assertIn("uvm_managed_gpu_read_after_cpu_write", uvm)
        self.assertIn("roundtrip_ms_median", uvm)
        self.assertIn("perf_tool_availability", pmu)
        self.assertIn("perf command not found", pmu)
        self.assertIn("memory_capacity_touch_64mb", capacity)
        self.assertIn("skipped_safety_cap", capacity)
        self.assertIn("safe_limit_bytes", capacity)
        self.assertEqual(pmu_raw["commands"][0]["name"], "perf_list_pmu")

    def test_tensorcore_artifacts_are_written_from_summary_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_tensorcore_artifacts")
        benchmarks = [
            {
                "case": "tensorcore_wmma_fp16_probe",
                "method": "wmma_mma_sync",
                "cycles_median": 48,
                "cycles_per_instruction_median": 48,
                "payload_instructions": 1,
                "sass_expected_opcode": "HMMA",
                "sass_opcode_present": True,
                "samples": 3,
                "correct": True,
            },
            {
                "case": "tensorcore_wmma_bf16_probe",
                "method": "wmma_mma_sync",
                "cycles_median": 52,
                "cycles_per_instruction_median": 52,
                "payload_instructions": 1,
                "sass_expected_opcode": "HMMA",
                "sass_opcode_present": True,
                "samples": 3,
                "correct": True,
            },
            {
                "case": "tensorcore_wmma_tf32_probe",
                "method": "wmma_mma_sync",
                "cycles_median": 56,
                "cycles_per_instruction_median": 56,
                "payload_instructions": 1,
                "sass_expected_opcode": "HMMA",
                "sass_opcode_present": True,
                "samples": 3,
                "correct": True,
            },
            {
                "case": "tensorcore_wmma_int8_probe",
                "method": "wmma_mma_sync",
                "cycles_median": 44,
                "cycles_per_instruction_median": 44,
                "payload_instructions": 1,
                "sass_expected_opcode": "IMMA",
                "sass_opcode_present": True,
                "samples": 3,
                "correct": True,
            },
        ]
        raw_records = [
            {
                "case": "tensorcore_wmma_fp8_probe",
                "method": "wmma_mma_sync",
                "precision": "fp8",
                "status": "api_unavailable",
                "support_stage": "wmma_fragment_compile_probe",
                "support_scope": "wmma_cpp_api",
                "official_platform_status": "supported",
                "official_reference_url": "https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/",
                "reason": "CUDA WMMA headers do not expose an FP8 fragment in this bounded probe; official Jetson Thor material lists FP8 Tensor Core support",
            }
        ]
        cutlass_rows = [
            {
                "status": "unavailable",
                "arch": "sm_110",
                "kernel": "",
                "precision": "",
                "shape": "",
                "throughput_tflops": "",
                "notes": "cutlass_profiler command not found",
            },
            {
                "status": "measured",
                "arch": "sm_110a",
                "kernel": "/tmp/70_blackwell_fp8_gemm",
                "precision": "fp8",
                "shape": "m=512,n=512,k=512",
                "throughput_tflops": "9.46155",
                "runtime_ms": "0.0283712",
                "gflops": "9461.55",
                "sass_expected_opcode": "UTCQMMA",
                "sass_opcode_present": True,
                "sass_opcode_count": 2,
                "source": "cutlass_example_70_blackwell_fp8_gemm",
                "notes": "CUTLASS example 70 Blackwell FP8 E4M3 GEMM",
            },
            {
                "status": "measured",
                "arch": "sm_110a",
                "kernel": "/tmp/72a_blackwell_nvfp4_bf16_gemm",
                "precision": "fp4",
                "shape": "m=512,n=512,k=512",
                "throughput_tflops": "18.2",
                "runtime_ms": "0.01475",
                "gflops": "18200",
                "sass_expected_opcode": "UTCOMMA",
                "sass_opcode_present": True,
                "sass_opcode_count": 3,
                "source": "cutlass_example_72a_blackwell_nvfp4_bf16_gemm",
                "notes": "CUTLASS example 72a Blackwell NVFP4/BF16 block-scaled GEMM",
            },
            {
                "status": "measured",
                "arch": "sm_110a",
                "kernel": "/tmp/72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm",
                "precision": "mx",
                "shape": "m=512,n=512,k=512",
                "throughput_tflops": "17.8",
                "runtime_ms": "0.01508",
                "gflops": "17800",
                "sass_expected_opcode": "UTCQMMA",
                "sass_opcode_present": True,
                "sass_opcode_count": 3,
                "source": "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm",
                "notes": "CUTLASS example 72c Blackwell mixed MXFP8/MXFP4 block-scaled GEMM",
            },
            {
                "status": "measured",
                "arch": "sm_110a",
                "kernel": "/tmp/84a_blackwell_nvfp4_bf16_sparse_gemm",
                "precision": "fp4",
                "shape": "m=512,n=512,k=512",
                "throughput_tflops": "12.063",
                "runtime_ms": "0.0222528",
                "gflops": "12063",
                "sass_expected_opcode": "UTCOMMA",
                "sass_opcode_present": True,
                "sass_opcode_count": 2,
                "source": "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm",
                "notes": "CUTLASS example 84a Blackwell NVFP4/BF16 sparse block-scaled GEMM",
            },
            {
                "status": "measured",
                "arch": "sm_110a",
                "kernel": "/tmp/72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
                "precision": "fp6",
                "shape": "m=512,n=512,k=512",
                "throughput_tflops": "2.67707",
                "runtime_ms": "0.100272",
                "gflops": "2677.07",
                "sass_expected_opcode": "UTCQMMA",
                "sass_opcode_present": True,
                "sass_opcode_count": 16,
                "source": "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
                "notes": "CUTLASS-derived 72d Blackwell mixed MXFP8/MXFP6 block-scaled GEMM",
            }
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            artifacts = mod.write_tensorcore_artifacts(output_dir, benchmarks, raw_records, cutlass_rows)
            matrix = (output_dir / "tensorcore_feature_matrix.md").read_text()
            latency = (output_dir / "tensorcore_latency_throughput.csv").read_text()
            cutlass = (output_dir / "cutlass_profiler_best.csv").read_text()

        self.assertEqual(artifacts["feature_matrix"], "tensorcore_feature_matrix.md")
        self.assertEqual(artifacts["latency_throughput"], "tensorcore_latency_throughput.csv")
        self.assertEqual(artifacts["cutlass_profiler_best"], "cutlass_profiler_best.csv")
        self.assertIn("FP16 WMMA", matrix)
        self.assertIn("BF16 WMMA", matrix)
        self.assertIn("TF32 WMMA", matrix)
        self.assertIn("INT8 WMMA", matrix)
        self.assertIn("FP8 WMMA", matrix)
        self.assertIn("api_unavailable", matrix)
        self.assertIn("official Jetson Thor", matrix)
        self.assertIn("tensorcore_wmma_fp16_probe", latency)
        self.assertIn("tensorcore_wmma_bf16_probe", latency)
        self.assertIn("tensorcore_wmma_tf32_probe", latency)
        self.assertIn("tensorcore_wmma_int8_probe", latency)
        self.assertIn("tensorcore_wmma_fp8_probe", latency)
        self.assertIn("unavailable", cutlass)
        self.assertIn("UTCQMMA", cutlass)
        self.assertIn("cutlass_example_70_blackwell_fp8_gemm", cutlass)
        self.assertIn("cutlass_example_72a_blackwell_nvfp4_bf16_gemm", cutlass)
        self.assertIn("cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm", cutlass)
        self.assertIn("cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm", cutlass)
        self.assertIn("cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm", cutlass)
        self.assertIn("CUTLASS Blackwell FP8", matrix)
        self.assertIn("CUTLASS Blackwell NVFP4", matrix)
        self.assertIn("CUTLASS Blackwell MXFP8/MXFP4", matrix)
        self.assertIn("CUTLASS Blackwell NVFP4 Sparse", matrix)
        self.assertIn("CUTLASS-derived Blackwell MXFP8/MXFP6", matrix)
        self.assertIn("UTCQMMA", matrix)
        self.assertNotIn("| FP6 | pending", matrix)
        self.assertNotIn("| FP4 | pending", matrix)
        self.assertNotIn("| MX/block-scale | pending", matrix)
        self.assertNotIn("| Sparse | pending", matrix)

    def test_find_cutlass_profiler_honors_env_path(self):
        mod = load_module("scripts/run_all.py", "run_all_cutlass_env")
        previous = os.environ.get("THOR_CUTLASS_PROFILER")
        with tempfile.TemporaryDirectory() as tmp:
            profiler = pathlib.Path(tmp) / "cutlass_profiler"
            profiler.write_text("#!/bin/sh\n")
            profiler.chmod(0o755)
            os.environ["THOR_CUTLASS_PROFILER"] = str(profiler)
            try:
                self.assertEqual(mod._find_cutlass_profiler(), profiler)
            finally:
                if previous is None:
                    os.environ.pop("THOR_CUTLASS_PROFILER", None)
                else:
                    os.environ["THOR_CUTLASS_PROFILER"] = previous

    def test_cutlass_profiler_csv_is_parsed_as_measured_rows(self):
        mod = load_module("scripts/run_all.py", "run_all_cutlass_csv")
        csv_text = (
            "Problem,Provider,OperationKind,Operation,Disposition,Status,gemm_kind,m,n,k,A,B,C,D,"
            "Bytes,Flops,Flops/Byte,Runtime,GB/s,GFLOPs\n"
            "1,CUTLASS,gemm,cutlass_tensorop_s16816gemm_f16_256x128_32x3_nn_align8,"
            "not_verified,success,universal,256,128,64,f16:column,f16:column,f32:column,f32:column,"
            "180224,4259840,23,0.0287253,5.84316,148.296\n"
            "1,CUTLASS,gemm,cutlass_tensorop_i16832gemm_s8_256x128_64x3_tn_align16,"
            "not_verified,success,universal,256,128,64,s8:row,s8:column,s32:column,s32:column,"
            "155648,4259840,27,0.026592,5.45121,160.193\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = pathlib.Path(tmp) / "cutlass_profiler_probe.gemm.csv"
            csv_path.write_text(csv_text)

            rows = mod._parse_cutlass_profiler_csv(csv_path, "sm_110")

        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["status"], "measured")
        self.assertEqual(rows[0]["precision"], "fp16")
        self.assertEqual(rows[0]["shape"], "m=256,n=128,k=64")
        self.assertEqual(rows[0]["throughput_tflops"], "0.148296")
        self.assertEqual(rows[1]["precision"], "int8")

    def test_blackwell_fp8_example_output_is_parsed_as_measured_row(self):
        mod = load_module("scripts/run_all.py", "run_all_blackwell_fp8_output")
        output = (
            "  Disposition: Passed\n"
            "  Problem Size: 512x512x512x1\n"
            "  Avg runtime: 0.0283712 ms\n"
            "  GFLOPS: 9461.55\n"
        )

        row = mod._parse_blackwell_fp8_example_output(
            output,
            "sm_110a",
            "/tmp/70_blackwell_fp8_gemm",
            sass_opcode_count=2,
        )

        self.assertEqual(row["status"], "measured")
        self.assertEqual(row["precision"], "fp8")
        self.assertEqual(row["shape"], "m=512,n=512,k=512")
        self.assertEqual(row["runtime_ms"], "0.0283712")
        self.assertEqual(row["throughput_tflops"], "9.46155")
        self.assertEqual(row["sass_expected_opcode"], "UTCQMMA")
        self.assertTrue(row["sass_opcode_present"])

    def test_blackwell_narrow_precision_example_output_is_parsed_as_measured_row(self):
        mod = load_module("scripts/run_all.py", "run_all_blackwell_narrow_output")
        output = (
            "  Disposition: Passed\n"
            "  Problem Size: 512x512x512\n"
            "  Avg runtime: 0.01475 ms\n"
            "  GFLOPS: 18200\n"
        )

        row = mod._parse_blackwell_example_output(
            output,
            "sm_110a",
            "/tmp/72a_blackwell_nvfp4_bf16_gemm",
            mod.CUTLASS_BLACKWELL_EXAMPLES["nvfp4"],
            sass_opcode_count=3,
        )

        self.assertEqual(row["status"], "measured")
        self.assertEqual(row["precision"], "fp4")
        self.assertEqual(row["shape"], "m=512,n=512,k=512")
        self.assertEqual(row["throughput_tflops"], "18.2")
        self.assertEqual(row["sass_expected_opcode"], "UTCOMMA")
        self.assertEqual(row["source"], "cutlass_example_72a_blackwell_nvfp4_bf16_gemm")
        self.assertIn("block-scaled", row["notes"])

    def test_collect_tensorcore_cutlass_rows_profiles_and_parses_csv(self):
        mod = load_module("scripts/run_all.py", "run_all_cutlass_collect")
        original_find = mod._find_cutlass_profiler
        original_find_fp8 = mod._find_cutlass_blackwell_fp8_example
        original_find_example = mod._find_cutlass_blackwell_example
        original_run = mod.run_command
        csv_text = (
            "Problem,Provider,OperationKind,Operation,Disposition,Status,gemm_kind,m,n,k,A,B,C,D,"
            "Bytes,Flops,Flops/Byte,Runtime,GB/s,GFLOPs\n"
            "1,CUTLASS,gemm,cutlass_tensorop_s1688gemm_tf32_256x128_16x3_nn_align4,"
            "not_verified,success,universal,256,128,64,tf32:column,tf32:column,f32:column,f32:column,"
            "229376,4259840,18,0.0355307,6.01236,119.892\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)

            def fake_run(cmd, cwd=None, timeout=None, env=None):
                self.assertIn("--mode=profile", cmd)
                output_arg = next(arg for arg in cmd if arg.startswith("--output="))
                pathlib.Path(output_arg.split("=", 1)[1] + ".gemm.csv").write_text(csv_text)
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "started": "2026-07-02T00:00:00+00:00",
                    "finished": "2026-07-02T00:00:01+00:00",
                    "returncode": 0,
                    "stdout": "Wrote results\n",
                    "stderr": "",
                }

            mod._find_cutlass_profiler = lambda: pathlib.Path("/tmp/fake_cutlass_profiler")
            mod._find_cutlass_blackwell_fp8_example = lambda: None
            mod._find_cutlass_blackwell_example = lambda config: None
            mod.run_command = fake_run
            try:
                rows = mod.collect_tensorcore_cutlass_rows(output_dir, "sm_110")
                log_exists = (output_dir / "cutlass_profiler_probe.log").exists()
            finally:
                mod._find_cutlass_profiler = original_find
                mod._find_cutlass_blackwell_fp8_example = original_find_fp8
                mod._find_cutlass_blackwell_example = original_find_example
                mod.run_command = original_run

            self.assertEqual(rows[0]["status"], "measured")
            self.assertEqual(rows[0]["precision"], "tf32")
            self.assertTrue(log_exists)

    def test_collect_tensorcore_cutlass_rows_includes_blackwell_fp8_example(self):
        mod = load_module("scripts/run_all.py", "run_all_cutlass_fp8_collect")
        original_find_profiler = mod._find_cutlass_profiler
        original_find_fp8 = mod._find_cutlass_blackwell_fp8_example
        original_run = mod.run_command
        original_dump = mod._collect_binary_sass_opcode_count

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)

            def fake_run(cmd, cwd=None, timeout=None, env=None):
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "started": "2026-07-02T00:00:00+00:00",
                    "finished": "2026-07-02T00:00:01+00:00",
                    "returncode": 0,
                    "stdout": (
                        "  Disposition: Passed\n"
                        "  Problem Size: 512x512x512x1\n"
                        "  Avg runtime: 0.0283712 ms\n"
                        "  GFLOPS: 9461.55\n"
                    ),
                    "stderr": "",
                }

            mod._find_cutlass_profiler = lambda: None
            mod._find_cutlass_blackwell_fp8_example = lambda: pathlib.Path("/tmp/70_blackwell_fp8_gemm")
            mod.run_command = fake_run
            mod._collect_binary_sass_opcode_count = lambda binary, opcode, output_path: 2
            try:
                rows = mod.collect_tensorcore_cutlass_rows(output_dir, "sm_110a")
            finally:
                mod._find_cutlass_profiler = original_find_profiler
                mod._find_cutlass_blackwell_fp8_example = original_find_fp8
                mod.run_command = original_run
                mod._collect_binary_sass_opcode_count = original_dump

            fp8_rows = [row for row in rows if row.get("precision") == "fp8"]
            self.assertEqual(fp8_rows[0]["status"], "measured")
            self.assertEqual(fp8_rows[0]["sass_opcode_count"], 2)
            self.assertTrue((output_dir / "blackwell_fp8_example.log").exists())

    def test_collect_tensorcore_cutlass_rows_includes_blackwell_narrow_examples(self):
        mod = load_module("scripts/run_all.py", "run_all_cutlass_narrow_collect")
        original_find_profiler = mod._find_cutlass_profiler
        original_find_example = mod._find_cutlass_blackwell_example
        original_run = mod.run_command
        original_dump = mod._collect_binary_sass_opcode_count

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)

            def fake_find(config):
                source = config["source"]
                if source == "cutlass_example_70_blackwell_fp8_gemm":
                    return None
                return pathlib.Path(f"/tmp/{source}")

            def fake_run(cmd, cwd=None, timeout=None, env=None):
                binary = pathlib.Path(cmd[0]).name
                if "84a" in binary:
                    gflops = "12063"
                    runtime = "0.0222528"
                elif "72d" in binary:
                    gflops = "2677.07"
                    runtime = "0.100272"
                elif "72a" in binary:
                    gflops = "18200"
                    runtime = "0.01475"
                else:
                    gflops = "17800"
                    runtime = "0.01508"
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "started": "2026-07-02T00:00:00+00:00",
                    "finished": "2026-07-02T00:00:01+00:00",
                    "returncode": 0,
                    "stdout": (
                        "  Disposition: Passed\n"
                        "  Problem Size: 512x512x512x1\n"
                        f"  Avg runtime: {runtime} ms\n"
                        f"  GFLOPS: {gflops}\n"
                    ),
                    "stderr": "",
                }

            mod._find_cutlass_profiler = lambda: None
            mod._find_cutlass_blackwell_example = fake_find
            mod.run_command = fake_run
            mod._collect_binary_sass_opcode_count = lambda binary, opcode, output_path: 3
            try:
                rows = mod.collect_tensorcore_cutlass_rows(output_dir, "sm_110a")
            finally:
                mod._find_cutlass_profiler = original_find_profiler
                mod._find_cutlass_blackwell_example = original_find_example
                mod.run_command = original_run
                mod._collect_binary_sass_opcode_count = original_dump

            by_source = {row.get("source"): row for row in rows}
            self.assertEqual(by_source["cutlass_example_72a_blackwell_nvfp4_bf16_gemm"]["precision"], "fp4")
            self.assertEqual(by_source["cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm"]["precision"], "mx")
            self.assertEqual(by_source["cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm"]["precision"], "fp4")
            self.assertEqual(by_source["cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm"]["precision"], "fp6")
            self.assertEqual(by_source["cutlass_example_72a_blackwell_nvfp4_bf16_gemm"]["sass_opcode_count"], 3)
            self.assertEqual(by_source["cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm"]["source"], "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm")
            self.assertTrue((output_dir / "blackwell_nvfp4_example.log").exists())
            self.assertTrue((output_dir / "blackwell_mxfp8_mxfp4_example.log").exists())
            self.assertTrue((output_dir / "blackwell_nvfp4_sparse_example.log").exists())
            self.assertTrue((output_dir / "blackwell_mxfp8_mxfp6_example.log").exists())

    def test_sass_validation_rules_cover_tensorcore_low_precision_cases(self):
        mod = load_module("scripts/run_all.py", "run_all_tensorcore_sass_rules")

        expected = {
            "tensorcore_wmma_fp16_probe": ("wmma_fp16_probe_kernel", "HMMA"),
            "tensorcore_wmma_bf16_probe": ("wmma_bf16_probe_kernel", "HMMA"),
            "tensorcore_wmma_tf32_probe": ("wmma_tf32_probe_kernel", "HMMA"),
            "tensorcore_wmma_int8_probe": ("wmma_int8_probe_kernel", "IMMA"),
        }
        for case, (kernel, opcode) in expected.items():
            self.assertIn(case, mod.SASS_VALIDATION_RULES)
            self.assertEqual(mod.SASS_VALIDATION_RULES[case]["target"], "tensorcore_probe")
            self.assertEqual(mod.SASS_VALIDATION_RULES[case]["kernel_fragment"], kernel)
            self.assertEqual(mod.SASS_VALIDATION_RULES[case]["opcode"], opcode)

    def test_power_artifacts_are_written_from_phase_rows_and_guard_events(self):
        mod = load_module("scripts/run_all.py", "run_all_power_artifacts")
        rows = [
            {
                "phase": "idle_baseline",
                "source": "tegrastats",
                "sample_count": 2,
                "vdd_gpu_mw_median": 1200.0,
                "gr3d_util_pct_median": 0.0,
                "gpu_temp_c_max": 42.0,
                "valid": True,
                "notes": "",
            },
            {
                "phase": "load_probe",
                "source": "tegrastats",
                "sample_count": 3,
                "vdd_gpu_mw_median": 3456.0,
                "gr3d_util_pct_median": 91.0,
                "gpu_temp_c_max": 51.5,
                "workload_class": "alu",
                "active_sm_count": 6,
                "device_sm_count": 14,
                "valid": True,
                "notes": "instruction_throughput",
            },
            {
                "phase": "active_sm_alu_blocks_1",
                "source": "tegrastats",
                "sample_count": 3,
                "vdd_gpu_mw_median": 1500.0,
                "workload_class": "alu",
                "active_sm_count": 1,
                "device_sm_count": 14,
                "valid": True,
                "notes": "",
            },
            {
                "phase": "active_sm_alu_blocks_all",
                "source": "tegrastats",
                "sample_count": 3,
                "vdd_gpu_mw_median": 2500.0,
                "workload_class": "alu",
                "active_sm_count": 14,
                "device_sm_count": 14,
                "valid": True,
                "notes": "",
            },
            {
                "phase": "workload_sfu",
                "source": "tegrastats",
                "sample_count": 3,
                "vdd_gpu_mw_median": 2700.0,
                "workload_class": "sfu",
                "active_sm_count": 14,
                "device_sm_count": 14,
                "valid": True,
                "notes": "",
            },
        ]
        active_rows = [
            {
                "case": "power_active_sm_alu_blocks_1",
                "method": "active_sm_scaling",
                "workload_class": "alu",
                "blocks": 1,
                "active_sm_count": 1,
                "device_sm_count": 14,
                "elapsed_ms_median": 0.12,
                "valid": True,
            },
            {
                "case": "power_workload_class_sfu",
                "method": "workload_class_probe",
                "workload_class": "sfu",
                "blocks": 14,
                "active_sm_count": 12,
                "device_sm_count": 14,
                "elapsed_ms_median": 0.42,
                "valid": True,
            },
        ]
        events = [
            {
                "event": "thermal_guard",
                "phase": "load_probe",
                "valid": True,
                "gpu_temp_c_max": 51.5,
                "threshold_c": 85.0,
                "throttling_observed": False,
            }
        ]
        rail_rows = [
            {
                "phase": "idle_baseline",
                "sample_point": "start",
                "status": "measured",
                "rail_count": 2,
                "rail_total_mw": 1500.0,
                "hwmon": "/sys/bus/i2c/devices/0/hwmon/hwmon0",
                "hwmon_name": "ina3221",
                "rail_label": "VDD_GPU",
                "input": "power1_input",
                "power_mw": 1000.0,
            },
            {
                "phase": "load_probe",
                "sample_point": "end",
                "status": "measured",
                "rail_count": 2,
                "rail_total_mw": 4200.0,
                "hwmon": "/sys/bus/i2c/devices/0/hwmon/hwmon0",
                "hwmon_name": "ina3221",
                "rail_label": "VDD_GPU",
                "input": "power1_input",
                "power_mw": 3200.0,
            },
        ]

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            artifacts = mod.write_power_artifacts(output_dir, rows, events, active_rows, rail_rows)
            power = (output_dir / "power_model.csv").read_text()
            active = (output_dir / "power_active_sm_scaling.csv").read_text()
            classes = (output_dir / "power_workload_classes.csv").read_text()
            guard = (output_dir / "thermal_guard_log.jsonl").read_text()
            rails = (output_dir / "power_rail_aggregation.csv").read_text()
            empirical = json.loads((output_dir / "power_empirical_model.json").read_text())

        self.assertEqual(artifacts["power_model"], "power_model.csv")
        self.assertEqual(artifacts["thermal_guard_log"], "thermal_guard_log.jsonl")
        self.assertEqual(artifacts["active_sm_scaling"], "power_active_sm_scaling.csv")
        self.assertEqual(artifacts["workload_classes"], "power_workload_classes.csv")
        self.assertEqual(artifacts["rail_aggregation"], "power_rail_aggregation.csv")
        self.assertEqual(artifacts["empirical_model"], "power_empirical_model.json")
        self.assertIn("idle_baseline", power)
        self.assertIn("load_probe", power)
        self.assertIn("vdd_gpu_mw_median", power)
        self.assertIn("workload_class", power)
        self.assertIn("power_active_sm_alu_blocks_1", active)
        self.assertIn("active_sm_count", active)
        self.assertIn("power_workload_class_sfu", classes)
        self.assertIn("rail_total_mw", rails)
        self.assertIn("VDD_GPU", rails)
        self.assertEqual(empirical["status"], "fit")
        self.assertEqual(empirical["model"], "P = P_idle + alpha_active_sm * active_sm + beta_workload_class")
        self.assertIn("alpha_active_sm_mw", empirical["coefficients"])
        self.assertIn("sfu", empirical["coefficients"]["beta_workload_mw"])
        self.assertIn('"thermal_guard"', guard)

    def test_collect_power_model_rows_stops_after_invalid_thermal_guard_event(self):
        mod = load_module("scripts/run_all.py", "run_all_power_guard_stop")
        original_collect = mod._collect_tegrastats_phase
        original_executable_path = mod.executable_path
        calls = []

        def fake_executable_path(build_dir, target):
            return pathlib.Path("/tmp") / target

        def fake_collect(output_dir, phase, duration_sec, command=None, phase_metadata=None):
            calls.append(phase)
            valid = phase != "load_probe"
            row = {
                "phase": phase,
                "valid": valid,
                "gpu_temp_c_max": 92.0 if not valid else 48.0,
            }
            event = {
                "event": "thermal_guard",
                "phase": phase,
                "valid": valid,
                "gpu_temp_c_max": row["gpu_temp_c_max"],
                "threshold_c": 85.0,
                "throttling_observed": not valid,
            }
            return row, event, []

        mod._collect_tegrastats_phase = fake_collect
        mod.executable_path = fake_executable_path
        try:
            with tempfile.TemporaryDirectory() as tmp:
                rows, events, rail_rows = mod.collect_power_model_rows(
                    pathlib.Path(tmp),
                    {"build_dir": "/tmp/build"},
                    "sm_110a",
                    3,
                )
        finally:
            mod._collect_tegrastats_phase = original_collect
            mod.executable_path = original_executable_path

        self.assertEqual(calls, ["idle_baseline", "load_probe"])
        self.assertEqual([row["phase"] for row in rows], ["idle_baseline", "load_probe"])
        self.assertEqual(rail_rows, [])
        self.assertEqual(events[-1]["event"], "thermal_guard_stop")
        self.assertFalse(events[-1]["valid"])
        self.assertTrue(events[-1]["stopped_early"])
        self.assertIn("load_probe", events[-1]["reason"])

    def test_create_manifest_records_thermal_guard_run_summary(self):
        mod = load_module("scripts/run_all.py", "run_all_thermal_guard_summary")

        class Args:
            suite = "power"
            arch = "sm_110a"
            reps = 3
            dry_run = False

        events = [
            {
                "event": "thermal_guard",
                "phase": "idle_baseline",
                "valid": True,
                "gpu_temp_c_max": 45.0,
                "threshold_c": 85.0,
                "throttling_observed": False,
            },
            {
                "event": "thermal_guard",
                "phase": "load_probe",
                "valid": False,
                "gpu_temp_c_max": 92.0,
                "threshold_c": 85.0,
                "throttling_observed": True,
            },
            {
                "event": "thermal_guard_stop",
                "phase": "load_probe",
                "valid": False,
                "stopped_early": True,
                "reason": "thermal guard invalidated load_probe",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            manifest = mod.create_manifest(
                Args(),
                output_dir,
                {},
                "sm_110a",
                False,
                {"sm_110a": {"supported": True}},
                {"available": False, "build_required": False},
                [],
                [],
                [
                    {
                        "suite": "power",
                        "status": "implemented_probe_slice",
                        "targets": [],
                        "planned_outputs": ["power_model.csv", "thermal_guard_log.jsonl"],
                    }
                ],
                False,
                [],
                power_model_rows=[{"phase": "load_probe", "valid": False}],
                thermal_guard_events=events,
            )

        summary = manifest["thermal_guard_summary"]
        self.assertTrue(summary["enforced"])
        self.assertFalse(summary["valid"])
        self.assertTrue(summary["stopped_early"])
        self.assertEqual(summary["invalid_event_count"], 1)
        self.assertEqual(summary["invalid_phases"], ["load_probe"])
        self.assertTrue(summary["throttling_observed"])
        self.assertTrue(summary["over_temp_observed"])

    def test_create_manifest_records_compile_artifact_summary(self):
        mod = load_module("scripts/run_all.py", "run_all_compile_artifact_manifest")

        class Args:
            suite = "latency"
            arch = "sm_110a"
            reps = 3
            dry_run = False

        original_collect = getattr(mod, "collect_compile_artifacts", None)
        original_write = getattr(mod, "write_compile_artifacts", None)
        try:
            mod.collect_compile_artifacts = lambda build_dir, output_dir, scaffold, sass: [
                {"target": "instruction_latency", "complete": True, "ptx_count": 1, "cubin_count": 1}
            ]
            mod.write_compile_artifacts = lambda output_dir, rows: {
                "raw": "compile_artifacts.json",
                "targets": len(rows),
                "complete_targets": sum(1 for row in rows if row.get("complete")),
            }
            with tempfile.TemporaryDirectory() as tmp:
                output_dir = pathlib.Path(tmp)
                manifest = mod.create_manifest(
                    Args(),
                    output_dir,
                    {},
                    "sm_110a",
                    False,
                    {"sm_110a": {"supported": True}},
                    {"available": True, "build_required": True, "build_dir": str(output_dir / "build")},
                    [],
                    [],
                    [{"suite": "latency", "status": "implemented_slice", "targets": ["instruction_latency"]}],
                    False,
                    [],
                )
        finally:
            if original_collect is not None:
                mod.collect_compile_artifacts = original_collect
            if original_write is not None:
                mod.write_compile_artifacts = original_write

        self.assertEqual(manifest["compile_artifacts"]["raw"], "compile_artifacts.json")
        self.assertEqual(manifest["compile_artifacts"]["targets"], 1)
        self.assertEqual(manifest["compile_artifacts"]["complete_targets"], 1)
        self.assertEqual(manifest["compile_artifact_rows"][0]["target"], "instruction_latency")


class ToolchainCaptureTests(unittest.TestCase):
    def test_choose_arch_records_sm_and_compute_only_probe_results(self):
        mod = load_module("scripts/run_all.py", "run_all_arch_probe_matrix")
        calls = []
        original_probe_arch = mod.probe_arch

        def fake_probe_arch(arch, output_dir):
            calls.append(arch)
            return {
                "arch": arch,
                "supported": arch in {"sm_110", "compute_110", "compute_110a"},
            }

        mod.probe_arch = fake_probe_arch
        try:
            with tempfile.TemporaryDirectory() as tmp:
                selected, fallback, probes = mod.choose_arch("sm_110a", pathlib.Path(tmp))
        finally:
            mod.probe_arch = original_probe_arch

        self.assertEqual(calls, ["sm_110", "sm_110a", "compute_110", "compute_110a"])
        self.assertEqual(selected, "sm_110")
        self.assertTrue(fallback)
        self.assertEqual(set(probes), {"sm_110", "sm_110a", "compute_110", "compute_110a"})
        self.assertTrue(probes["compute_110"]["supported"])
        self.assertTrue(probes["compute_110a"]["supported"])

    def test_capture_toolchain_records_ldd_for_key_binaries(self):
        mod = load_module("scripts/run_all.py", "run_all_toolchain_ldd")
        original_which = mod.shutil.which
        original_run_command = mod.run_command
        paths = {
            "nvcc": "/usr/local/cuda/bin/nvcc",
            "ptxas": "/usr/local/cuda/bin/ptxas",
            "cuobjdump": "/usr/local/cuda/bin/cuobjdump",
            "nvdisasm": "/usr/local/cuda/bin/nvdisasm",
            "nvidia-smi": "/usr/bin/nvidia-smi",
            "ldd": "/usr/bin/ldd",
        }

        def fake_which(command):
            return paths.get(command)

        def fake_run_command(cmd, cwd=None, timeout=None, env=None):
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "started": "start",
                "finished": "finish",
                "returncode": 0,
                "stdout": f"stdout for {' '.join(cmd)}",
                "stderr": "",
            }

        mod.shutil.which = fake_which
        mod.run_command = fake_run_command
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output_dir = pathlib.Path(tmp)
                toolchain = mod.capture_toolchain(output_dir)
                raw = json.loads((output_dir / "toolchain.json").read_text())
        finally:
            mod.shutil.which = original_which
            mod.run_command = original_run_command

        self.assertEqual(toolchain["ldd"]["nvcc"]["binary"], "/usr/local/cuda/bin/nvcc")
        self.assertEqual(toolchain["ldd"]["nvcc"]["cmd"], ["ldd", "/usr/local/cuda/bin/nvcc"])
        self.assertIn("stdout for ldd /usr/local/cuda/bin/nvcc", raw["ldd"]["nvcc"]["stdout"])
        self.assertEqual(raw["ldd"]["nvidia_smi"]["binary"], "/usr/bin/nvidia-smi")

    def test_capture_toolchain_records_cuda_samples_device_query_stdout(self):
        mod = load_module("scripts/run_all.py", "run_all_toolchain_cuda_samples_device_query")
        original_which = mod.shutil.which
        original_run_command = mod.run_command
        old_direct = os.environ.get("THOR_CUDA_SAMPLES_DEVICE_QUERY")
        paths = {
            "nvcc": "/usr/local/cuda/bin/nvcc",
            "ptxas": "/usr/local/cuda/bin/ptxas",
            "cuobjdump": "/usr/local/cuda/bin/cuobjdump",
            "nvdisasm": "/usr/local/cuda/bin/nvdisasm",
            "nvidia-smi": "/usr/bin/nvidia-smi",
            "ldd": "/usr/bin/ldd",
        }

        def fake_which(command):
            return paths.get(command)

        def fake_run_command(cmd, cwd=None, timeout=None, env=None):
            stdout = f"stdout for {' '.join(cmd)}"
            if cmd and str(cmd[0]).endswith("deviceQuery"):
                stdout = "CUDA Device Query (Runtime API) version\nDevice 0: NVIDIA Thor\nResult = PASS\n"
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "started": "start",
                "finished": "finish",
                "returncode": 0,
                "stdout": stdout,
                "stderr": "",
            }

        mod.shutil.which = fake_which
        mod.run_command = fake_run_command
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output_dir = pathlib.Path(tmp) / "out"
                output_dir.mkdir()
                sample = pathlib.Path(tmp) / "deviceQuery"
                sample.write_text("#!/bin/sh\n")
                sample.chmod(0o755)
                os.environ["THOR_CUDA_SAMPLES_DEVICE_QUERY"] = str(sample)

                toolchain = mod.capture_toolchain(output_dir)
                raw = json.loads((output_dir / "toolchain.json").read_text())
                stdout_path = output_dir / "cuda_samples_deviceQuery_stdout.txt"
                stdout_exists = stdout_path.exists()
                stdout = stdout_path.read_text() if stdout_exists else ""
        finally:
            mod.shutil.which = original_which
            mod.run_command = original_run_command
            if old_direct is None:
                os.environ.pop("THOR_CUDA_SAMPLES_DEVICE_QUERY", None)
            else:
                os.environ["THOR_CUDA_SAMPLES_DEVICE_QUERY"] = old_direct

        self.assertIn("cuda_samples_device_query", toolchain)
        sample_result = toolchain["cuda_samples_device_query"]
        self.assertTrue(stdout_exists)
        self.assertTrue(sample_result["available"])
        self.assertEqual(sample_result["stdout_artifact"], "cuda_samples_deviceQuery_stdout.txt")
        self.assertIn("Result = PASS", stdout)
        self.assertIn("NVIDIA Thor", raw["cuda_samples_device_query"]["stdout"])

    def test_capture_toolchain_builds_cmake_cuda_samples_device_query(self):
        mod = load_module("scripts/run_all.py", "run_all_toolchain_cuda_samples_device_query_cmake")
        original_which = mod.shutil.which
        original_run_command = mod.run_command
        old_root = os.environ.get("THOR_CUDA_SAMPLES_DIR")
        old_direct = os.environ.get("THOR_CUDA_SAMPLES_DEVICE_QUERY")
        paths = {
            "nvcc": "/usr/local/cuda/bin/nvcc",
            "ptxas": "/usr/local/cuda/bin/ptxas",
            "cuobjdump": "/usr/local/cuda/bin/cuobjdump",
            "nvdisasm": "/usr/local/cuda/bin/nvdisasm",
            "nvidia-smi": "/usr/bin/nvidia-smi",
            "ldd": "/usr/bin/ldd",
            "cmake": "/usr/bin/cmake",
        }
        commands = []

        def fake_which(command):
            return paths.get(command)

        def fake_run_command(cmd, cwd=None, timeout=None, env=None):
            commands.append(cmd)
            if cmd[:2] == ["cmake", "--build"]:
                build_dir = pathlib.Path(cmd[2])
                binary = build_dir / "deviceQuery"
                binary.write_text("#!/bin/sh\n")
                binary.chmod(0o755)
            stdout = f"stdout for {' '.join(cmd)}"
            if cmd and str(cmd[0]).endswith("deviceQuery"):
                stdout = "CUDA Device Query (Runtime API) version\nDevice 0: NVIDIA Thor\nResult = PASS\n"
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "started": "start",
                "finished": "finish",
                "returncode": 0,
                "stdout": stdout,
                "stderr": "",
            }

        mod.shutil.which = fake_which
        mod.run_command = fake_run_command
        try:
            with tempfile.TemporaryDirectory() as tmp:
                output_dir = pathlib.Path(tmp) / "out"
                output_dir.mkdir()
                samples_root = pathlib.Path(tmp) / "cuda-samples"
                sample_dir = samples_root / "cpp/1_Utilities/deviceQuery"
                sample_dir.mkdir(parents=True)
                (sample_dir / "CMakeLists.txt").write_text("add_executable(deviceQuery deviceQuery.cpp)\n")
                os.environ.pop("THOR_CUDA_SAMPLES_DEVICE_QUERY", None)
                os.environ["THOR_CUDA_SAMPLES_DIR"] = str(samples_root)

                toolchain = mod.capture_toolchain(output_dir)
        finally:
            mod.shutil.which = original_which
            mod.run_command = original_run_command
            if old_root is None:
                os.environ.pop("THOR_CUDA_SAMPLES_DIR", None)
            else:
                os.environ["THOR_CUDA_SAMPLES_DIR"] = old_root
            if old_direct is None:
                os.environ.pop("THOR_CUDA_SAMPLES_DEVICE_QUERY", None)
            else:
                os.environ["THOR_CUDA_SAMPLES_DEVICE_QUERY"] = old_direct

        sample_result = toolchain["cuda_samples_device_query"]
        self.assertTrue(sample_result["available"])
        self.assertTrue(any(cmd[:3] == ["cmake", "-S", str(sample_dir)] for cmd in commands))
        self.assertTrue(any(cmd[:2] == ["cmake", "--build"] for cmd in commands))
        self.assertIn("Result = PASS", sample_result["stdout"])

    def test_create_manifest_embeds_toolchain_ldd_summary(self):
        mod = load_module("scripts/run_all.py", "run_all_manifest_ldd")

        class Args:
            suite = "quick"
            arch = "sm_110"
            reps = 1

        toolchain = {
            "nvcc": {"stdout": "Cuda compilation tools, release 13.0\n"},
            "ptxas": {"stdout": "ptxas 13.0\n"},
            "cuobjdump": {"stdout": "cuobjdump 13.0\n"},
            "nvdisasm": {"stdout": "nvdisasm 13.0\n"},
            "ldd": {
                "nvcc": {
                    "available": True,
                    "binary": "/usr/local/cuda/bin/nvcc",
                    "returncode": 0,
                    "stdout": "linux-vdso.so.1\n",
                }
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            mod.create_manifest(
                Args(),
                output_dir,
                toolchain,
                "sm_110",
                False,
                {"sm_110": {"supported": True}},
                {"available": False, "build_required": False},
                [],
                [],
                [{"suite": "quick", "status": "implemented_smoke", "targets": []}],
                True,
                [],
            )
            manifest = json.loads((output_dir / "manifest.json").read_text())

        self.assertEqual(manifest["toolchain_ldd"]["nvcc"]["binary"], "/usr/local/cuda/bin/nvcc")
        self.assertEqual(manifest["toolchain_ldd"]["nvcc"]["returncode"], 0)
        self.assertEqual(manifest["toolchain_ldd_raw"], "toolchain.json#ldd")


class InstructionCompileProbeTests(unittest.TestCase):
    def test_probe_runner_records_supported_and_unsupported_compile_results(self):
        mod = load_module("tools/instruction_compile_probes.py", "instruction_compile_probes")
        commands = []

        def fake_run(cmd, cwd=None, timeout=None):
            commands.append(cmd)
            joined = " ".join(cmd)
            if cmd[0] == "nvcc" and "imad_compile_probe.cu" in joined:
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "",
                    "stderr": "ptxas info    : 0 bytes gmem\n",
                }
            if cmd[0] == "cuobjdump" and "imad_compile_probe.cubin" in joined:
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "Function : imad_compile_probe_kernel\n/*0000*/ IMAD R1, R2, R3, R4 ;\n",
                    "stderr": "",
                }
            if cmd[0].endswith("imad_compile_probe.runtime"):
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "{\"runtime_status\":\"runtime_supported\",\"result\":42}\n",
                    "stderr": "",
                }
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "returncode": 1,
                "stdout": "",
                "stderr": "ptxas fatal   : Unsupported instruction\n",
            }

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            rows = mod.run_instruction_compile_probes(
                output_dir,
                "sm_110",
                selected_instructions=["IMAD", "FP8_PACK"],
                run_command=fake_run,
            )

            raw = json.loads((output_dir / "instruction_compile_probes.json").read_text())

        by_instruction = {row["instruction"]: row for row in rows}
        self.assertEqual(raw, rows)
        self.assertEqual(by_instruction["IMAD"]["status"], "runtime_supported")
        self.assertEqual(by_instruction["IMAD"]["runtime_status"], "runtime_supported")
        self.assertEqual(by_instruction["IMAD"]["runtime_returncode"], 0)
        self.assertTrue(by_instruction["IMAD"]["sass_opcode_present"])
        self.assertEqual(by_instruction["IMAD"]["sass_expected_opcode"], "IMAD")
        self.assertEqual(by_instruction["FP8_PACK"]["status"], "unsupported")
        self.assertFalse(by_instruction["FP8_PACK"]["compile_supported"])
        self.assertTrue(any(cmd[0] == "nvcc" for cmd in commands))
        self.assertTrue(any(cmd[0] == "cuobjdump" for cmd in commands))
        self.assertTrue(any(cmd[0].endswith("imad_compile_probe.runtime") for cmd in commands))

    def test_probe_source_is_generated_from_registry_not_handwritten_files(self):
        mod = load_module("tools/instruction_compile_probes.py", "instruction_compile_probe_source")

        source = mod.probe_source(mod.probe_by_instruction("IMAD"))

        self.assertIn("imad_compile_probe_kernel", source)
        self.assertIn("mad.lo.u32", source)
        self.assertIn("__global__", source)
        self.assertIn("int main()", source)
        self.assertIn("cudaDeviceSynchronize", source)

    def test_probe_runner_notes_missing_expected_sass_opcode(self):
        mod = load_module("tools/instruction_compile_probes.py", "instruction_compile_probe_missing_sass")

        def fake_run(cmd, cwd=None, timeout=None):
            joined = " ".join(cmd)
            if cmd[0] == "cuobjdump":
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "Function : p2r_compile_probe_kernel\n/*0000*/ SEL R2, RZ, 0x1, !P0 ;\n",
                    "stderr": "",
                }
            if cmd[0].endswith("p2r_compile_probe.runtime"):
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "{\"runtime_status\":\"runtime_supported\",\"result\":1}\n",
                    "stderr": "",
                }
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "returncode": 0,
                "stdout": "",
                "stderr": "ptxas info    : 0 bytes gmem\n",
            }

        with tempfile.TemporaryDirectory() as tmp:
            rows = mod.run_instruction_compile_probes(
                pathlib.Path(tmp),
                "sm_110",
                selected_instructions=["P2R"],
                run_command=fake_run,
            )

        row = rows[0]
        self.assertEqual(row["status"], "runtime_supported")
        self.assertFalse(row["sass_opcode_present"])
        self.assertIn("expected SASS opcode P2R was not observed", row["notes"])

    def test_default_probe_registry_covers_unmeasured_instruction_forms(self):
        probes = load_module("tools/instruction_compile_probes.py", "instruction_compile_probe_defaults")
        matrix = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_defaults")

        already_measured = {"IADD3", "LOP3", "FADD", "FMUL", "FFMA", "MUFU.EX2"}
        required_probe_forms = {
            form["instruction"]
            for form in matrix.REQUIRED_INSTRUCTION_FORMS
            if form["instruction"] not in already_measured
        }

        self.assertTrue(required_probe_forms.issubset(probes.DEFAULT_COMPILE_PROBE_INSTRUCTIONS))

    def test_mx_convert_probe_expects_native_e8m0_opcode_not_bf16_fallback(self):
        probes = load_module("tools/instruction_compile_probes.py", "instruction_compile_probe_mx_opcode")
        matrix = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_mx_opcode")

        probe = probes.probe_by_instruction("MX_CONVERT")
        form = next(row for row in matrix.REQUIRED_INSTRUCTION_FORMS if row["instruction"] == "MX_CONVERT")

        self.assertEqual(probe["sass_opcode"], "F2FP")
        self.assertIn("__nv_fp8_e8m0 scale", probe["body"])
        self.assertEqual(form["sass_opcodes"], ["F2FP"])


class AsyncFeatureProbeTests(unittest.TestCase):
    def test_default_async_probe_registry_covers_requested_features(self):
        mod = load_module("tools/async_feature_probes.py", "async_feature_probe_defaults")
        feature_names = {feature["name"] for feature in mod.DEFAULT_ASYNC_FEATURES}

        self.assertTrue(
            {
                "cp_async_cg",
                "cp_async_bulk",
                "mbarrier",
                "cluster_launch",
                "dsmem",
                "tma_tensormap",
            }.issubset(feature_names)
        )
        self.assertEqual(mod.feature_by_name("cp_async_cg")["area"], "async_copy")
        self.assertEqual(mod.feature_by_name("tma_tensormap")["area"], "tma")

    def test_probe_runner_records_compile_and_runtime_results(self):
        mod = load_module("tools/async_feature_probes.py", "async_feature_probe_runner")
        commands = []

        def fake_run(cmd, cwd=None, timeout=None):
            commands.append(cmd)
            joined = " ".join(cmd)
            if cmd[0] == "nvcc" and "cp_async_cg_async_feature_probe" in joined:
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "",
                    "stderr": "ptxas info    : 0 bytes gmem\n",
                }
            if cmd[0] == "cuobjdump" and "cp_async_cg_async_feature_probe" in joined:
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "Function : cp_async_cg_async_feature_probe_kernel\n/*0000*/ LDGSTS.E.BYPASS.128 [R2], [R4] ;\n",
                    "stderr": "",
                }
            if cmd[0].endswith("cp_async_cg_async_feature_probe.runtime"):
                return {
                    "cmd": cmd,
                    "cwd": str(cwd),
                    "returncode": 0,
                    "stdout": "{\"runtime_status\":\"runtime_supported\",\"result\":7}\n",
                    "stderr": "",
                }
            return {
                "cmd": cmd,
                "cwd": str(cwd),
                "returncode": 1,
                "stdout": "",
                "stderr": "ptxas fatal   : Unsupported instruction\n",
            }

        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)
            rows = mod.run_async_feature_probes(
                output_dir,
                "sm_110",
                selected_features=["cp_async_cg", "tma_tensormap"],
                run_command=fake_run,
            )
            raw = json.loads((output_dir / "async_tma_cluster_probes.json").read_text())
            matrix = (output_dir / "async_tma_cluster_feature_matrix.md").read_text()

        by_name = {row["feature"]: row for row in rows}
        self.assertEqual(raw, rows)
        self.assertEqual(by_name["cp_async_cg"]["status"], "runtime_supported")
        self.assertEqual(by_name["cp_async_cg"]["runtime_status"], "runtime_supported")
        self.assertTrue(by_name["cp_async_cg"]["sass_opcode_present"])
        self.assertEqual(by_name["cp_async_cg"]["sass_expected_opcodes"], ["LDGSTS", "CPASYNC"])
        self.assertEqual(by_name["tma_tensormap"]["status"], "unsupported")
        self.assertEqual(by_name["tma_tensormap"]["runtime_status"], "not_run")
        self.assertTrue(any(cmd[0] == "nvcc" for cmd in commands))
        self.assertTrue(any(cmd[0] == "cuobjdump" for cmd in commands))
        self.assertTrue(any(cmd[0].endswith("cp_async_cg_async_feature_probe.runtime") for cmd in commands))
        self.assertIn("## Observed", matrix)
        self.assertIn("cp_async_cg", matrix)
        self.assertIn("## Unsupported Or Unavailable", matrix)
        self.assertIn("tma_tensormap", matrix)

    def test_write_async_feature_matrix_documents_observed_vs_unsupported(self):
        mod = load_module("tools/async_feature_probes.py", "async_feature_matrix_writer")
        rows = [
            {
                "feature": "cp_async_cg",
                "area": "async_copy",
                "status": "runtime_supported",
                "runtime_status": "runtime_supported",
                "sass_opcode_present": True,
                "notes": ["runtime probe launched successfully"],
            },
            {
                "feature": "dsmem",
                "area": "cluster_memory",
                "status": "unsupported",
                "runtime_status": "not_run",
                "sass_opcode_present": False,
                "notes": ["compile probe failed"],
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = mod.write_async_feature_matrix(pathlib.Path(tmp), rows)
            matrix = path.read_text()

        self.assertEqual(path.name, "async_tma_cluster_feature_matrix.md")
        self.assertIn("## Observed", matrix)
        self.assertIn("cp_async_cg", matrix)
        self.assertIn("## Unsupported Or Unavailable", matrix)
        self.assertIn("dsmem", matrix)


class InstructionMatrixStatusTests(unittest.TestCase):
    def test_status_matrix_keeps_measured_opcodes_and_pending_required_forms(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status")
        benchmarks = [
            {
                "case": "iadd3_ilp32_throughput",
                "method": "ilp_throughput",
                "sass_expected_opcode": "IADD3",
                "sass_opcode_present": True,
                "valid_sass": False,
            },
            {
                "case": "lop3_ilp8_throughput",
                "method": "ilp_throughput",
                "sass_expected_opcode": "LOP3",
                "sass_opcode_present": True,
                "valid_sass": False,
            },
            {
                "case": "ffma_dep_chain",
                "method": "dependent_chain",
                "sass_expected_opcode": "FFMA",
                "sass_opcode_present": True,
                "valid_sass": False,
            },
            {
                "case": "fadd_ilp4_throughput",
                "method": "ilp_throughput",
                "sass_expected_opcode": "FADD",
                "sass_opcode_present": True,
                "valid_sass": True,
            },
            {
                "case": "fmul_ilp4_throughput",
                "method": "ilp_throughput",
                "sass_expected_opcode": "FMUL",
                "sass_opcode_present": True,
                "valid_sass": True,
            },
        ]

        rows = mod.build_instruction_matrix_status(benchmarks)
        by_instruction = {row["instruction"]: row for row in rows}

        required_forms = {
            "IADD3",
            "LOP3",
            "IMAD",
            "IMAD.HI",
            "SHF",
            "PRMT",
            "POPC",
            "FLO",
            "ISETP",
            "SEL",
            "FFMA",
            "FADD",
            "FMUL",
            "DADD",
            "DMUL",
            "DFMA",
            "MUFU.EX2",
            "MUFU.LG2",
            "SHFL",
            "VOTE",
            "MATCH",
            "FP8_PACK",
            "FP4_CONVERT",
        }
        self.assertTrue(required_forms.issubset(by_instruction))
        for instruction in ["IADD3", "LOP3", "FFMA", "FADD", "FMUL"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertTrue(by_instruction[instruction]["sass_opcode_present"])
            self.assertTrue(by_instruction[instruction]["measured_cases"])

        self.assertEqual(by_instruction["IMAD"]["status"], "compile_probe_pending")
        self.assertEqual(by_instruction["IMAD"]["measured_cases"], [])
        self.assertIn("No compile/runtime probe has been implemented", by_instruction["IMAD"]["notes"][0])

    def test_status_matrix_writer_records_raw_json_artifact(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_writer")
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = pathlib.Path(tmp)

            path = mod.write_instruction_matrix_status(output_dir, [])

            self.assertEqual(path, output_dir / "instruction_matrix_status.json")
            self.assertEqual(json.loads(path.read_text()), mod.build_instruction_matrix_status([]))

    def test_status_matrix_does_not_cross_match_prefix_instructions(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_prefixes")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "imad_hi_ilp1_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "shfl_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "SHFL",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["IMAD.HI"]["status"], "measured")
        self.assertEqual(by_instruction["IMAD"]["status"], "compile_probe_pending")
        self.assertEqual(by_instruction["SHFL"]["status"], "measured")
        self.assertEqual(by_instruction["SHF"]["status"], "compile_probe_pending")

    def test_status_matrix_merges_compile_probe_supported_and_unsupported_rows(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_compile")
        rows = mod.build_instruction_matrix_status(
            [],
            [
                {
                    "case": "imad_compile_probe",
                    "instruction": "IMAD",
                    "category": "integer_logic",
                    "status": "runtime_supported",
                    "runtime_status": "runtime_supported",
                    "sass_opcode_present": True,
                    "sass_expected_opcode": "IMAD",
                },
                {
                    "case": "fp8_pack_compile_probe",
                    "instruction": "FP8_PACK",
                    "category": "conversion_pack",
                    "status": "unsupported",
                    "sass_opcode_present": False,
                    "sass_expected_opcode": None,
                },
            ],
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["IMAD"]["status"], "runtime_supported")
        self.assertEqual(by_instruction["IMAD"]["compile_status"], "runtime_supported")
        self.assertEqual(by_instruction["IMAD"]["runtime_status"], "runtime_supported")
        self.assertEqual(by_instruction["IMAD"]["latency_status"], "not_measured")
        self.assertEqual(by_instruction["IMAD"]["throughput_status"], "not_measured")
        self.assertEqual(by_instruction["IMAD"]["compile_probe_cases"], ["imad_compile_probe"])
        self.assertTrue(by_instruction["IMAD"]["sass_opcode_present"])
        self.assertEqual(by_instruction["FP8_PACK"]["status"], "unsupported")
        self.assertEqual(by_instruction["FP8_PACK"]["compile_status"], "unsupported")
        self.assertEqual(by_instruction["FP8_PACK"]["latency_status"], "unsupported")
        self.assertEqual(by_instruction["FP8_PACK"]["compile_probe_cases"], ["fp8_pack_compile_probe"])

    def test_status_matrix_preserves_compile_probe_notes(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_compile_notes")
        rows = mod.build_instruction_matrix_status(
            [],
            [
                {
                    "case": "p2r_compile_probe",
                    "instruction": "P2R",
                    "category": "control_warp",
                    "status": "runtime_supported",
                    "runtime_status": "runtime_supported",
                    "sass_opcode_present": False,
                    "sass_expected_opcode": "P2R",
                    "notes": ["expected SASS opcode P2R was not observed"],
                },
            ],
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertIn("expected SASS opcode P2R was not observed", by_instruction["P2R"]["notes"])

    def test_status_matrix_marks_phase11_integer_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "imad_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "imad_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "popc_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "POPC",
                    "sass_opcode_present": True,
                },
                {
                    "case": "popc_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "POPC",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["IMAD", "POPC"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase11_fp64_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11_fp64")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "dadd_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "DADD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dadd_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "DADD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dmul_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "DMUL",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dmul_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "DMUL",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dfma_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "DFMA",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dfma_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "DFMA",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["DADD", "DMUL", "DFMA"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase11_sfu_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11_sfu")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "mufu_lg2_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_lg2_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_sin_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_sin_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_cos_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_cos_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "rcp_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "rcp_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "rsq_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "rsq_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_ex2_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mufu_ex2_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["MUFU.LG2", "MUFU.SIN", "MUFU.COS", "RCP", "RSQ", "MUFU.EX2"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase11_warp_collective_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11_warp")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "shfl_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "SHFL",
                    "sass_opcode_present": True,
                },
                {
                    "case": "shfl_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "SHFL",
                    "sass_opcode_present": True,
                },
                {
                    "case": "vote_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "VOTE",
                    "sass_opcode_present": True,
                },
                {
                    "case": "vote_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "VOTE",
                    "sass_opcode_present": True,
                },
                {
                    "case": "match_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MATCH",
                    "sass_opcode_present": True,
                },
                {
                    "case": "match_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MATCH",
                    "sass_opcode_present": True,
                },
                {
                    "case": "redux_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "REDUX",
                    "sass_opcode_present": True,
                },
                {
                    "case": "redux_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "REDUX",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["SHFL", "VOTE", "MATCH", "REDUX"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase11_conversion_pack_throughput_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11_convert")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "fp32_fp16_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "fp32_bf16_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "fp8_pack_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "fp8_unpack_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["FP32_FP16_CONVERT", "FP32_BF16_CONVERT", "FP8_PACK", "FP8_UNPACK"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "compile_probe_pending")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase42_sm110a_narrow_conversion_throughput_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase42_convert")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "fp4_convert_ilp32_throughput",
                    "method": "ilp_throughput",
                    "arch": "sm_110a",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "fp6_convert_ilp32_throughput",
                    "method": "ilp_throughput",
                    "arch": "sm_110a",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "mx_convert_ilp32_throughput",
                    "method": "ilp_throughput",
                    "arch": "sm_110a",
                    "sass_expected_opcode": "F2FP",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["FP4_CONVERT", "FP6_CONVERT", "MX_CONVERT"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "compile_probe_pending")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")
            self.assertEqual(by_instruction[instruction]["sass_opcodes"], ["F2FP"])
            self.assertTrue(by_instruction[instruction]["sass_opcode_present"])

    def test_status_matrix_marks_phase11_scalar_simd_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase11_scalar_simd")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "imad_hi_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "imad_hi_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dp4a_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IDP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "dp4a_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IDP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "byte_halfword_simd_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IDP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "byte_halfword_simd_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IDP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "isetp_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "ISETP",
                    "sass_opcode_present": True,
                },
                {
                    "case": "sel_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "SEL",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["IMAD.HI", "DP4A", "BYTE_HALFWORD_SIMD"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

        for instruction in ["ISETP", "SEL"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "compile_probe_pending")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase16_integer_alias_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase16_alias")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "int32_add_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IADD3",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int32_add_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IADD3",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int32_mul_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int32_mul_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["INT32_ADD", "INT32_MUL"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase17_int64_alias_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase17_alias")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "int64_add_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IADD3",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int64_add_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IADD3",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int64_mul_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
                {
                    "case": "int64_mul_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "IMAD",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        for instruction in ["INT64_ADD", "INT64_MUL"]:
            self.assertEqual(by_instruction[instruction]["status"], "measured")
            self.assertEqual(by_instruction[instruction]["latency_status"], "measured")
            self.assertEqual(by_instruction[instruction]["throughput_status"], "measured")

    def test_status_matrix_marks_phase21_s2r_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase21_s2r")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "s2r_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "S2UR",
                    "sass_opcode_present": True,
                },
                {
                    "case": "s2r_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "S2UR",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["S2R"]["status"], "measured")
        self.assertEqual(by_instruction["S2R"]["latency_status"], "measured")
        self.assertEqual(by_instruction["S2R"]["throughput_status"], "measured")

    def test_status_matrix_marks_phase24_sqrt_measurements(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase24_sqrt")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "sqrt_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
                {
                    "case": "sqrt_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "MUFU",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["SQRT"]["status"], "measured")
        self.assertEqual(by_instruction["SQRT"]["latency_status"], "measured")
        self.assertEqual(by_instruction["SQRT"]["throughput_status"], "measured")
        self.assertIn("sqrt_dep_chain", by_instruction["SQRT"]["measured_cases"])
        self.assertIn("sqrt_ilp32_throughput", by_instruction["SQRT"]["measured_cases"])
        self.assertEqual(by_instruction["SQRT"]["sass_opcodes"], ["SQRT", "MUFU"])
        self.assertTrue(by_instruction["SQRT"]["sass_opcode_present"])
        self.assertTrue(
            any("sqrt.rn.f32 PTX mapping" in note for note in by_instruction["SQRT"]["notes"])
        )

    def test_status_matrix_marks_phase28_bra_measurements_with_control_flow_note(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase28_bra")
        rows = mod.build_instruction_matrix_status(
            [
                {
                    "case": "bra_dep_chain",
                    "method": "dependent_chain",
                    "sass_expected_opcode": "BRA",
                    "sass_opcode_present": True,
                },
                {
                    "case": "bra_ilp32_throughput",
                    "method": "ilp_throughput",
                    "sass_expected_opcode": "BRA",
                    "sass_opcode_present": True,
                },
            ]
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["BRA"]["status"], "measured")
        self.assertEqual(by_instruction["BRA"]["latency_status"], "measured")
        self.assertEqual(by_instruction["BRA"]["throughput_status"], "measured")
        self.assertIn("bra_dep_chain", by_instruction["BRA"]["measured_cases"])
        self.assertIn("bra_ilp32_throughput", by_instruction["BRA"]["measured_cases"])
        self.assertTrue(
            any("warp-uniform taken branch" in note for note in by_instruction["BRA"]["notes"])
        )

    def test_status_matrix_keeps_phase22_mx_convert_runtime_supported_when_only_probe_exists(self):
        mod = load_module("tools/instruction_matrix_status.py", "instruction_matrix_status_phase22_mx")
        rows = mod.build_instruction_matrix_status(
            benchmarks=[],
            compile_probes=[
                {
                    "case": "mx_convert_compile_probe",
                    "instruction": "MX_CONVERT",
                    "status": "runtime_supported",
                    "runtime_status": "runtime_supported",
                    "sass_opcode_present": False,
                    "notes": ["expected SASS opcode F2FP was not observed"],
                },
            ],
        )
        by_instruction = {row["instruction"]: row for row in rows}

        self.assertEqual(by_instruction["MX_CONVERT"]["status"], "runtime_supported")
        self.assertEqual(by_instruction["MX_CONVERT"]["latency_status"], "not_measured")
        self.assertEqual(by_instruction["MX_CONVERT"]["throughput_status"], "not_measured")
        self.assertEqual(by_instruction["MX_CONVERT"]["sass_opcodes"], ["F2FP"])
        self.assertFalse(by_instruction["MX_CONVERT"]["sass_opcode_present"])


class SummaryTests(unittest.TestCase):
    def test_summarize_records_reports_median_percentiles_and_outliers(self):
        mod = load_module("scripts/summarize_results.py", "summarize_results")
        records = [
            {"case": "iadd3_dep_chain", "cycles": v, "valid_sass": True}
            for v in [100, 101, 102, 103, 104, 300]
        ]

        summary = mod.summarize_records(records)

        row = summary["iadd3_dep_chain"]
        self.assertEqual(row["cycles_min"], 100)
        self.assertEqual(row["cycles_median"], 102.5)
        self.assertEqual(row["samples"], 6)
        self.assertEqual(row["outlier_count"], 1)
        self.assertGreater(row["cycles_p95"], row["cycles_median"])


class ReportTests(unittest.TestCase):
    def sample_manifest(self):
        return {
            "device": {"name": "Jetson Thor", "compute_capability": "11.0"},
            "toolchain": {"nvcc": "Cuda compilation tools, release 13.0"},
            "compile_artifacts": {
                "raw": "compile_artifacts.json",
                "targets": 2,
                "complete_targets": 2,
            },
            "compile_artifact_rows": [
                {
                    "target": "device_query",
                    "complete": True,
                    "ptx_count": 1,
                    "cubin_count": 1,
                    "cuobjdump_exists": True,
                    "nvdisasm_exists": True,
                },
                {
                    "target": "instruction_latency",
                    "complete": True,
                    "ptx_count": 1,
                    "cubin_count": 1,
                    "cuobjdump_exists": True,
                    "nvdisasm_exists": True,
                },
            ],
            "cuda_samples_device_query": {
                "available": True,
                "stdout_artifact": "cuda_samples_deviceQuery_stdout.txt",
                "returncode": 0,
            },
            "benchmarks": [
                {
                    "case": "iadd3_dep_chain",
                    "cycles_min": 1234,
                    "cycles_median": 1236,
                    "sass_expected_opcode": "IADD3",
                    "sass_opcode_count": 4,
                    "sass_opcode_present": True,
                    "sass_strict_count_match": False,
                    "sass_control_word_count": 4,
                    "sass_encoded_instruction_count": 4,
                    "sass_reuse_flags_present": True,
                    "sass_helper_opcode_count": 2,
                    "sass_helper_instruction_count": 3,
                    "sass_helper_opcode_counts": {"CS2R": 2, "STG": 1},
                    "valid_sass": True,
                    "sass_manifest": "sass_manifest.json#iadd3_dep_chain",
                },
                {
                    "case": "ffma_ilp32_throughput",
                    "method": "ilp_throughput",
                    "cycles_min": 49168,
                    "cycles_median": 49170,
                    "payload_instructions": 32768,
                    "sass_expected_opcode": "FFMA",
                    "sass_opcode_count": 64,
                    "sass_static_opcode_count": 64,
                    "sass_dynamic_expected_opcode_count": 32768,
                    "sass_static_matches_dynamic_payload": False,
                    "sass_opcode_present": True,
                    "sass_strict_count_match": False,
                    "valid_sass": False,
                    "sass_manifest": "sass_manifest.json#ffma_ilp32_throughput",
                }
            ],
            "unsupported_features": ["sm_110a"],
            "instruction_matrix_status_raw": "instruction_matrix_status.json",
            "instruction_matrix_status": [
                {
                    "instruction": "IADD3",
                    "category": "integer_logic",
                    "status": "measured",
                    "latency_status": "measured",
                    "throughput_status": "measured",
                    "measured_cases": ["iadd3_dep_chain"],
                    "sass_opcode_present": True,
                    "valid_sass_rows": 1,
                    "notes": ["Benchmark rows exist for this instruction form."],
                },
                {
                    "instruction": "IMAD",
                    "category": "integer_logic",
                    "status": "compile_probe_pending",
                    "latency_status": "compile_probe_pending",
                    "throughput_status": "compile_probe_pending",
                    "measured_cases": [],
                    "sass_opcode_present": False,
                    "valid_sass_rows": 0,
                    "notes": ["No compile/runtime probe has been implemented for this instruction form yet."],
                },
            ],
            "suite_scaffold": [
                {
                    "suite": "memory",
                    "status": "planned_not_implemented",
                    "planned_outputs": ["memory_hierarchy.csv"],
                }
            ],
            "arch_probes": {
                "sm_110": {"supported": True},
                "sm_110a": {"supported": False},
            },
        }

    def test_build_report_marks_unverified_and_links_raw_manifest(self):
        mod = load_module("tools/make_report.py", "make_report")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "manifest.json").write_text(json.dumps(self.sample_manifest()))

            report, params = mod.build_report(root)

        self.assertIn("# Dissecting Jetson Thor SM_110 through Microbenchmarking", report)
        self.assertIn("Jetson Thor", report)
        self.assertIn("iadd3_dep_chain", report)
        self.assertIn("Strict SASS", report)
        self.assertIn("IADD3 present (4)", report)
        self.assertIn("control words 4/4", report)
        self.assertIn("helpers 3 inst / 2 opcodes", report)
        self.assertIn("Compile Artifact Retention", report)
        self.assertIn("complete compile artifact targets: 2/2", report)
        self.assertEqual(params["compile_artifacts"]["complete_targets"], 2)
        self.assertEqual(params["compile_artifact_rows"][1]["target"], "instruction_latency")
        self.assertIn("ffma_ilp32_throughput", report)
        self.assertIn("static 64; dynamic payload 32768", report)
        self.assertIn("sass_manifest.json#iadd3_dep_chain", report)
        self.assertIn("Suite Scaffold", report)
        self.assertIn("memory: planned_not_implemented", report)
        self.assertIn("Instruction Matrix Status", report)
        self.assertIn("IMAD", report)
        self.assertIn("compile_probe_pending", report)
        self.assertIn("sm_110: supported", report)
        self.assertIn("sm_110a: unsupported", report)
        self.assertIn("CUDA samples deviceQuery stdout: cuda_samples_deviceQuery_stdout.txt", report)
        self.assertFalse(report.encode().endswith(b"\n\n"))
        self.assertEqual(params["cuda_samples_device_query"]["stdout_artifact"], "cuda_samples_deviceQuery_stdout.txt")
        self.assertIn("ffma_ilp32_throughput", params["instruction_latency"])
        self.assertEqual(params["instruction_matrix_status"][1]["instruction"], "IMAD")
        self.assertEqual(params["suite_scaffold"][0]["suite"], "memory")
        self.assertEqual(params["unsupported_features"], ["sm_110a"])

    def test_build_report_links_issue_pipeline_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_issue_pipeline")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "issue_pipeline",
                    "status": "implemented_slice",
                    "planned_outputs": [
                        "pipeline_coissue_matrix.csv",
                        "warp_scheduler_sweep.csv",
                        "subcore_model.md",
                    ],
                }
            ]
            manifest["issue_pipeline"] = {
                "pipeline_coissue_matrix": "pipeline_coissue_matrix.csv",
                "warp_scheduler_sweep": "warp_scheduler_sweep.csv",
                "subcore_model": "subcore_model.md",
            }
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("pipeline_coissue_matrix.csv", report)
        self.assertIn("warp_scheduler_sweep.csv", report)
        self.assertIn("subcore_model.md", report)
        self.assertEqual(params["issue_pipeline"]["subcore_model"], "subcore_model.md")

    def test_build_report_links_async_feature_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_async_features")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "async_copy_tma_cluster",
                    "status": "implemented_probe_slice",
                    "planned_outputs": [
                        "async_tma_cluster_feature_matrix.md",
                        "async_tma_cluster_probes.json",
                    ],
                }
            ]
            manifest["async_tma_cluster"] = {
                "feature_matrix": "async_tma_cluster_feature_matrix.md",
                "raw": "async_tma_cluster_probes.json",
                "copy_sweep": "async_copy_sweep.csv",
                "mbarrier_cluster": "async_mbarrier_cluster.csv",
                "dsmem_remote": "async_dsmem_remote.csv",
                "tma_bandwidth": "async_tma_bandwidth.csv",
            }
            manifest["async_tma_cluster_probes"] = [
                {
                    "feature": "cp_async_cg",
                    "area": "async_copy",
                    "status": "runtime_supported",
                    "runtime_status": "runtime_supported",
                },
                {
                    "feature": "tma_tensormap",
                    "area": "tma",
                    "status": "unsupported",
                    "runtime_status": "not_run",
                },
            ]
            manifest["benchmarks"].append(
                {
                    "case": "cp_async_latency_16b",
                    "suite": "async_copy_tma_cluster",
                    "method": "cp_async_latency",
                    "sass_opcode_present": True,
                    "sass_expected_opcode": "LDGSTS",
                }
            )
            manifest["benchmarks"].append(
                {
                    "case": "mbarrier_init_arrive_latency",
                    "suite": "async_copy_tma_cluster",
                    "method": "mbarrier_latency",
                    "sass_opcode_present": True,
                    "sass_expected_opcode": "SYNCS",
                }
            )
            manifest["benchmarks"].append(
                {
                    "case": "cluster_launch_overhead",
                    "suite": "async_copy_tma_cluster",
                    "method": "cluster_launch_overhead",
                    "overhead_us_median": 1.5,
                }
            )
            manifest["benchmarks"].append(
                {
                    "case": "dsmem_remote_shared_load_latency",
                    "suite": "async_copy_tma_cluster",
                    "method": "dsmem_remote_access",
                    "sass_opcode_present": True,
                    "sass_expected_opcode": "LD",
                }
            )
            manifest["benchmarks"].append(
                {
                    "case": "tma_1d_global_to_shared_bandwidth",
                    "suite": "async_copy_tma_cluster",
                    "method": "tma_bandwidth",
                    "status": "supported",
                    "sass_opcode_present": True,
                    "sass_expected_opcode": "UTMALDG",
                }
            )
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("async_tma_cluster_feature_matrix.md", report)
        self.assertIn("async_tma_cluster_probes.json", report)
        self.assertIn("async_copy_sweep.csv", report)
        self.assertIn("async_mbarrier_cluster.csv", report)
        self.assertIn("async_dsmem_remote.csv", report)
        self.assertIn("async_tma_bandwidth.csv", report)
        self.assertIn("1 async copy sweep row", report)
        self.assertIn("1 mbarrier row", report)
        self.assertIn("1 cluster launch overhead row", report)
        self.assertIn("1 DSMEM remote access row", report)
        self.assertIn("1 TMA bandwidth row", report)
        self.assertIn("2 async feature probe rows", report)
        self.assertEqual(params["async_tma_cluster"]["feature_matrix"], "async_tma_cluster_feature_matrix.md")
        self.assertEqual(params["async_tma_cluster"]["copy_sweep"], "async_copy_sweep.csv")
        self.assertEqual(params["async_tma_cluster"]["mbarrier_cluster"], "async_mbarrier_cluster.csv")
        self.assertEqual(params["async_tma_cluster"]["dsmem_remote"], "async_dsmem_remote.csv")
        self.assertEqual(params["async_tma_cluster"]["tma_bandwidth"], "async_tma_bandwidth.csv")
        self.assertEqual(params["async_tma_cluster_probes"][0]["feature"], "cp_async_cg")

    def test_build_report_links_workload_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_workload")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "workload_gemm_attention",
                    "status": "implemented_slice",
                    "planned_outputs": [
                        "gemm_baselines.csv",
                        "attention_component_breakdown.csv",
                        "attention_full_kernels.csv",
                    ],
                }
            ]
            manifest["workload_gemm_attention"] = {
                "gemm_baselines": "gemm_baselines.csv",
                "attention_component_breakdown": "attention_component_breakdown.csv",
                "attention_full_kernels": "attention_full_kernels.csv",
                "raw": "workload_gemm_attention.jsonl",
            }
            manifest["workload_gemm_attention_rows"] = [
                {
                    "case": "gemm_cublas_sgemm_fp32_128",
                    "method": "cublas_gemm",
                    "component": "gemm",
                    "precision": "fp32",
                    "m": 128,
                    "n": 128,
                    "k": 128,
                    "elapsed_ms": 0.12,
                    "gflops": 34.9,
                },
                {
                    "case": "gemm_cublas_gemmex_fp16_128",
                    "method": "cublas_gemm",
                    "component": "gemm",
                    "precision": "fp16",
                    "m": 128,
                    "n": 128,
                    "k": 128,
                    "elapsed_ms": 0.08,
                    "gflops": 52.1,
                },
                {
                    "case": "attention_qk_component",
                    "method": "attention_component",
                    "component": "qk",
                    "elapsed_ms": 0.04,
                    "gflops": 1.6,
                },
                {
                    "case": "attention_full_fp32_s32_d32",
                    "method": "attention_full",
                    "component": "full_attention",
                    "sequence_length": 32,
                    "head_dim": 32,
                    "elapsed_ms": 0.20,
                    "gflops": 0.9,
                },
            ]
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("gemm_baselines.csv", report)
        self.assertIn("attention_component_breakdown.csv", report)
        self.assertIn("attention_full_kernels.csv", report)
        self.assertIn("4 workload rows", report)
        self.assertIn("Full attention kernel rows: 1", report)
        self.assertEqual(params["workload_gemm_attention"]["gemm_baselines"], "gemm_baselines.csv")
        self.assertEqual(params["workload_gemm_attention"]["attention_full_kernels"], "attention_full_kernels.csv")
        self.assertEqual(params["workload_gemm_attention_rows"][0]["case"], "gemm_cublas_sgemm_fp32_128")

    def test_build_report_links_memory_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_memory")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "memory",
                    "status": "implemented_slice",
                    "planned_outputs": [
                        "memory_hierarchy.csv",
                        "shared_bank_conflicts.csv",
                        "bandwidth_sweep.csv",
                        "cache_operator_sweep.csv",
                        "uvm_coherence_sweep.csv",
                        "memory_pmu_perf.csv",
                        "memory_capacity_sweep.csv",
                    ],
                }
            ]
            manifest["memory"] = {
                "memory_hierarchy": "memory_hierarchy.csv",
                "shared_bank_conflicts": "shared_bank_conflicts.csv",
                "bandwidth_sweep": "bandwidth_sweep.csv",
                "cache_operator_sweep": "cache_operator_sweep.csv",
                "uvm_coherence_sweep": "uvm_coherence_sweep.csv",
                "pmu_perf": "memory_pmu_perf.csv",
                "capacity_sweep": "memory_capacity_sweep.csv",
            }
            manifest["memory_rows"] = [
                {
                    "case": "global_bandwidth_copy_coalesced_16mb",
                    "method": "global_bandwidth",
                    "operation": "copy",
                    "gbps": 67.1,
                },
                {
                    "case": "cache_operator_ca_16mb",
                    "method": "cache_operator",
                    "cache_operator": "ca",
                    "gbps": 353.2,
                },
                {
                    "case": "uvm_managed_gpu_read_after_cpu_write",
                    "method": "uvm_coherence",
                    "allocation_type": "cudaMallocManaged",
                    "support_status": "supported",
                    "roundtrip_ms": 0.25,
                },
                {
                    "case": "perf_tool_availability",
                    "method": "pmu_perf",
                    "pmu_scope": "tool",
                    "status": "unavailable",
                    "perf_available": False,
                    "reason": "perf command not found",
                },
                {
                    "case": "memory_capacity_touch_64mb",
                    "method": "capacity_sweep",
                    "status": "measured",
                    "size_bytes": 67108864,
                    "safe_limit_bytes": 1073741824,
                },
            ]
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("memory_hierarchy.csv", report)
        self.assertIn("shared_bank_conflicts.csv", report)
        self.assertIn("bandwidth_sweep.csv", report)
        self.assertIn("cache_operator_sweep.csv", report)
        self.assertIn("uvm_coherence_sweep.csv", report)
        self.assertIn("memory_pmu_perf.csv", report)
        self.assertIn("memory_capacity_sweep.csv", report)
        self.assertIn("1 memory bandwidth row", report)
        self.assertIn("1 cache-operator row", report)
        self.assertIn("1 UVM/coherence row", report)
        self.assertIn("1 PMU/perf row", report)
        self.assertIn("1 capacity row", report)
        self.assertEqual(params["memory"]["memory_hierarchy"], "memory_hierarchy.csv")
        self.assertEqual(params["memory"]["cache_operator_sweep"], "cache_operator_sweep.csv")
        self.assertEqual(params["memory"]["uvm_coherence_sweep"], "uvm_coherence_sweep.csv")
        self.assertEqual(params["memory"]["pmu_perf"], "memory_pmu_perf.csv")
        self.assertEqual(params["memory"]["capacity_sweep"], "memory_capacity_sweep.csv")
        self.assertEqual(params["memory_rows"][0]["case"], "global_bandwidth_copy_coalesced_16mb")

    def test_build_report_links_tensorcore_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_tensorcore")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "tensorcore",
                    "status": "implemented_slice",
                    "planned_outputs": [
                        "tensorcore_feature_matrix.md",
                        "tensorcore_latency_throughput.csv",
                        "cutlass_profiler_best.csv",
                    ],
                }
            ]
            manifest["benchmarks"].append(
                {
                    "case": "tensorcore_wmma_fp16_probe",
                    "method": "wmma_mma_sync",
                    "cycles_median": 48,
                    "sass_expected_opcode": "HMMA",
                    "sass_opcode_present": True,
                }
            )
            manifest["tensorcore"] = {
                "feature_matrix": "tensorcore_feature_matrix.md",
                "latency_throughput": "tensorcore_latency_throughput.csv",
                "cutlass_profiler_best": "cutlass_profiler_best.csv",
            }
            manifest["tensorcore_feature_rows"] = [
                {
                    "case": "tensorcore_wmma_fp8_probe",
                    "precision": "fp8",
                    "status": "api_unavailable",
                    "support_scope": "wmma_cpp_api",
                    "official_platform_status": "supported",
                }
            ]
            manifest["tensorcore_cutlass_rows"] = [
                {
                    "status": "measured",
                    "arch": "sm_110a",
                    "precision": "fp8",
                    "shape": "m=512,n=512,k=512",
                    "throughput_tflops": "9.46155",
                    "sass_expected_opcode": "UTCQMMA",
                    "sass_opcode_present": True,
                    "sass_opcode_count": 2,
                    "source": "cutlass_example_70_blackwell_fp8_gemm",
                },
                {
                    "status": "measured",
                    "arch": "sm_110a",
                    "precision": "fp4",
                    "shape": "m=512,n=512,k=512",
                    "throughput_tflops": "18.2",
                    "sass_expected_opcode": "UTCOMMA",
                    "sass_opcode_present": True,
                    "sass_opcode_count": 3,
                    "source": "cutlass_example_72a_blackwell_nvfp4_bf16_gemm",
                },
                {
                    "status": "measured",
                    "arch": "sm_110a",
                    "precision": "mx",
                    "shape": "m=512,n=512,k=512",
                    "throughput_tflops": "17.8",
                    "sass_expected_opcode": "UTCQMMA",
                    "sass_opcode_present": True,
                    "sass_opcode_count": 3,
                    "source": "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm",
                },
                {
                    "status": "measured",
                    "arch": "sm_110a",
                    "precision": "fp4",
                    "shape": "m=512,n=512,k=512",
                    "throughput_tflops": "12.063",
                    "sass_expected_opcode": "UTCOMMA",
                    "sass_opcode_present": True,
                    "sass_opcode_count": 2,
                    "source": "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm",
                },
                {
                    "status": "measured",
                    "arch": "sm_110a",
                    "precision": "fp6",
                    "shape": "m=512,n=512,k=512",
                    "throughput_tflops": "2.67707",
                    "sass_expected_opcode": "UTCQMMA",
                    "sass_opcode_present": True,
                    "sass_opcode_count": 16,
                    "source": "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
                }
            ]
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("tensorcore_feature_matrix.md", report)
        self.assertIn("tensorcore_latency_throughput.csv", report)
        self.assertIn("cutlass_profiler_best.csv", report)
        self.assertIn("1 tensorcore row", report)
        self.assertIn("CUTLASS Blackwell FP8", report)
        self.assertIn("CUTLASS Blackwell NVFP4", report)
        self.assertIn("CUTLASS Blackwell MXFP8/MXFP4", report)
        self.assertIn("CUTLASS Blackwell NVFP4 Sparse", report)
        self.assertIn("CUTLASS-derived Blackwell MXFP8/MXFP6", report)
        self.assertIn("UTCQMMA", report)
        self.assertNotIn("FP6/sparse", report)
        self.assertNotIn("FP6 and broader", report)
        self.assertNotIn("broader and broader", report)
        self.assertNotIn("FP8 needs a non-WMMA Tensor Core path", report)
        self.assertEqual(params["tensorcore"]["feature_matrix"], "tensorcore_feature_matrix.md")

    def test_build_report_links_power_artifacts(self):
        mod = load_module("tools/make_report.py", "make_report_power")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["suite_scaffold"] = [
                {
                    "suite": "power",
                    "status": "implemented_probe_slice",
                    "planned_outputs": [
                        "power_model.csv",
                        "thermal_guard_log.jsonl",
                        "power_active_sm_scaling.csv",
                        "power_workload_classes.csv",
                        "power_rail_aggregation.csv",
                        "power_empirical_model.json",
                    ],
                }
            ]
            manifest["power_model"] = {
                "power_model": "power_model.csv",
                "thermal_guard_log": "thermal_guard_log.jsonl",
                "active_sm_scaling": "power_active_sm_scaling.csv",
                "workload_classes": "power_workload_classes.csv",
                "rail_aggregation": "power_rail_aggregation.csv",
                "empirical_model": "power_empirical_model.json",
            }
            manifest["power_model_rows"] = [
                {
                    "phase": "idle_baseline",
                    "sample_count": 2,
                    "vdd_gpu_mw_median": 1200.0,
                    "gpu_temp_c_max": 42.0,
                    "valid": True,
                },
                {
                    "phase": "load_probe",
                    "sample_count": 3,
                    "vdd_gpu_mw_median": 3456.0,
                    "gpu_temp_c_max": 51.5,
                    "workload_class": "alu",
                    "active_sm_count": 6,
                    "device_sm_count": 14,
                    "valid": True,
                },
            ]
            manifest["power_active_sm_rows"] = [
                {
                    "case": "power_active_sm_alu_blocks_1",
                    "method": "active_sm_scaling",
                    "workload_class": "alu",
                    "blocks": 1,
                    "active_sm_count": 1,
                    "device_sm_count": 14,
                    "valid": True,
                },
                {
                    "case": "power_workload_class_sfu",
                    "method": "workload_class_probe",
                    "workload_class": "sfu",
                    "blocks": 14,
                    "active_sm_count": 12,
                    "device_sm_count": 14,
                    "valid": True,
                },
            ]
            manifest["thermal_guard_events"] = [
                {"event": "thermal_guard", "phase": "load_probe", "valid": True}
            ]
            manifest["thermal_guard_summary"] = {
                "enforced": True,
                "valid": True,
                "event_count": 1,
                "invalid_event_count": 0,
                "invalid_phases": [],
                "throttling_observed": False,
                "over_temp_observed": False,
                "stopped_early": False,
                "stop_reason": "",
            }
            manifest["power_rail_rows"] = [
                {
                    "phase": "idle_baseline",
                    "sample_point": "start",
                    "status": "measured",
                    "rail_count": 1,
                    "rail_total_mw": 1200.0,
                    "rail_label": "VDD_GPU",
                },
                {
                    "phase": "load_probe",
                    "sample_point": "end",
                    "status": "measured",
                    "rail_count": 1,
                    "rail_total_mw": 3456.0,
                    "rail_label": "VDD_GPU",
                },
            ]
            manifest["power_empirical_model"] = {
                "status": "fit",
                "model": "P = P_idle + alpha_active_sm * active_sm + beta_workload_class",
                "power_source": "vdd_gpu_mw_median",
                "coefficients": {
                    "p_idle_mw": 1200.0,
                    "alpha_active_sm_mw": 25.0,
                    "beta_workload_mw": {"alu": 2100.0, "sfu": 2300.0},
                },
                "fit_rows": 2,
            }
            (root / "manifest.json").write_text(json.dumps(manifest))

            report, params = mod.build_report(root)

        self.assertIn("power_model.csv", report)
        self.assertIn("thermal_guard_log.jsonl", report)
        self.assertIn("power_active_sm_scaling.csv", report)
        self.assertIn("power_workload_classes.csv", report)
        self.assertIn("power_rail_aggregation.csv", report)
        self.assertIn("power_empirical_model.json", report)
        self.assertIn("2 power phase rows", report)
        self.assertIn("2 power active-SM/workload rows", report)
        self.assertIn("2 power rail aggregation rows", report)
        self.assertIn("empirical power model status: fit", report)
        self.assertIn("power workload classes: 2", report)
        self.assertIn("thermal guard events: 1", report)
        self.assertIn("thermal guard summary: enforced=True, run_valid=True, stopped_early=False", report)
        self.assertEqual(params["power_model"]["power_model"], "power_model.csv")
        self.assertEqual(params["power_model"]["active_sm_scaling"], "power_active_sm_scaling.csv")
        self.assertEqual(params["power_model"]["rail_aggregation"], "power_rail_aggregation.csv")
        self.assertTrue(params["thermal_guard_summary"]["enforced"])
        self.assertTrue(params["thermal_guard_summary"]["valid"])
        self.assertEqual(params["power_active_sm_rows"][0]["case"], "power_active_sm_alu_blocks_1")
        self.assertEqual(params["power_rail_rows"][0]["rail_label"], "VDD_GPU")
        self.assertEqual(params["power_empirical_model"]["status"], "fit")
        self.assertEqual(params["power_model_rows"][1]["phase"], "load_probe")

    def test_write_web_report_generates_static_docs_without_publish_workflow(self):
        mod = load_module("tools/make_report.py", "make_report_web")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            (root / "manifest.json").write_text(json.dumps(manifest))
            report, params = mod.build_report(root)
            web_dir = root / "docs"

            mod.write_web_report(root, web_dir, report, params)

            index = (web_dir / "index.html").read_text()
            docs_readme = (web_dir / "README.md").read_text()
            copied_params = json.loads((web_dir / "thor_sm110_params.json").read_text())

            self.assertTrue((web_dir / ".nojekyll").exists())
            self.assertTrue((web_dir / "assets/style.css").exists())
            self.assertTrue((web_dir / "assets/suite_status.svg").exists())
            self.assertTrue((web_dir / "paper.html").exists())
            self.assertTrue((web_dir / "manifest.json").exists())
            self.assertIn("<!doctype html>", index.lower())
            self.assertIn("Dissecting Jetson Thor SM_110", index)
            self.assertIn('href="paper.html"', index)
            self.assertIn("iadd3_dep_chain", index)
            self.assertIn("memory", index)
            self.assertIn("GitHub Pages source path", docs_readme)
            self.assertIn("https://vitalyankh.github.io/thor-sm110-microbench/", docs_readme)
            self.assertEqual(copied_params["unsupported_features"], ["sm_110a"])
            self.assertFalse((root / ".github/workflows/pages.yml").exists())

            paper = (web_dir / "paper.html").read_text()
            self.assertIn('<html lang="zh-CN">', paper)
            self.assertIn("Jetson Thor SM_110 微架构综述", paper)
            self.assertIn("摘要", paper)
            self.assertIn("目录", paper)
            self.assertIn("证据边界", paper)
            self.assertIn("指令延迟与吞吐", paper)
            self.assertIn("Tensor Core 与 TCGen05", paper)
            self.assertIn("功耗、温度与经验模型", paper)
            self.assertIn("CUDA samples deviceQuery", paper)
            self.assertIn("Jetson Thor", paper)
            self.assertGreaterEqual(paper.count('<section id="'), 16)
            self.assertGreaterEqual(paper.count("<p>"), 45)
            self.assertIn("核心结论", paper)
            self.assertIn("本文贡献", paper)
            self.assertIn("SASS validation", paper)
            self.assertIn("raw control/scheduling word", paper)
            self.assertIn("helper opcode summary", paper)
            self.assertIn("编译产物留档", paper)
            self.assertIn("complete compile artifact targets", paper)
            self.assertIn(".ptx", paper)
            self.assertIn(".cubin", paper)
            self.assertIn("nvdisasm", paper)
            self.assertIn("官方规格与本机证据的对齐", paper)
            self.assertIn("tcgen05.mma", paper)
            self.assertIn("WMMA 只是兼容性探针", paper)
            self.assertIn("FP8 不应再被判为 Thor 不支持", paper)
            self.assertIn("读法建议", paper)
            self.assertIn("微基准不是结论本身", paper)
            self.assertIn("Blackwell 第五代 Tensor Core", paper)
            self.assertFalse((web_dir / "thor_sm110_report.md").read_bytes().endswith(b"\n\n"))

    def test_make_report_cli_writes_report_without_extra_blank_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            (root / "manifest.json").write_text(json.dumps(self.sample_manifest()))
            report = root / "report.md"
            params = root / "params.json"

            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools/make_report.py"),
                    "--input",
                    str(root),
                    "--report",
                    str(report),
                    "--params",
                    str(params),
                ],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            self.assertFalse(report.read_bytes().endswith(b"\n\n"))

    def test_write_reports_writes_report_without_extra_blank_line(self):
        mod = load_module("scripts/run_all.py", "run_all_write_reports_eof")
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = pathlib.Path(tmp)
            input_dir = temp_root / "run"
            input_dir.mkdir()
            (input_dir / "manifest.json").write_text(json.dumps(self.sample_manifest()))
            original_root = mod.ROOT
            mod.ROOT = temp_root
            try:
                report_path, params_path, web_dir = mod.write_reports(input_dir)
            finally:
                mod.ROOT = original_root

            self.assertTrue(params_path.exists())
            self.assertTrue((web_dir / "thor_sm110_report.md").exists())
            self.assertFalse(report_path.read_bytes().endswith(b"\n\n"))
            self.assertFalse((web_dir / "thor_sm110_report.md").read_bytes().endswith(b"\n\n"))

    def test_write_web_report_compacts_published_manifest_json(self):
        mod = load_module("tools/make_report.py", "make_report_web_compact_manifest")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            manifest = self.sample_manifest()
            manifest["sass"] = [
                {
                    "target": "instruction_latency",
                    "available": True,
                    "entries": [
                        {
                            "kernel": "_Z20iadd3_latency_kernelPyPjii",
                            "instruction_count": 10,
                            "encoded_instruction_count": 10,
                            "control_word_count": 10,
                            "has_reuse_flags": True,
                            "opcode_counts": {"IADD3": 4, "CS2R": 2},
                            "instructions": [
                                {
                                    "address": f"{idx:04x}",
                                    "opcode": "IADD3",
                                    "raw_opcode": "IADD3",
                                    "instruction_encoding": "0x0000000102017810",
                                    "control_word": "0x000fe20007ffe0ff",
                                    "reuse_present": True,
                                    "line": "IADD3 R1, R2.reuse, 0x1, RZ ;",
                                }
                                for idx in range(10)
                            ],
                        }
                    ],
                }
            ]
            (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            report, params = mod.build_report(root)
            web_dir = root / "docs"

            mod.write_web_report(root, web_dir, report, params)

            published = (web_dir / "manifest.json").read_text()
            copied_manifest = json.loads(published)
            self.assertEqual(copied_manifest["benchmarks"][0]["case"], "iadd3_dep_chain")
            self.assertIn("sass", copied_manifest)
            sass_entry = copied_manifest["sass"][0]["entries"][0]
            self.assertNotIn("instructions", sass_entry)
            self.assertEqual(len(sass_entry["sample_instructions"]), 8)
            self.assertEqual(sass_entry["instructions_omitted"], 2)
            self.assertNotIn("line", sass_entry["sample_instructions"][0])
            self.assertNotIn('\n  "benchmarks"', published)
            self.assertLess(len(published), len((root / "manifest.json").read_text()))


class RequirementAuditTests(unittest.TestCase):
    def test_latest_manifest_prefers_newest_run_not_hardcoded_scaffold(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_latest")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            older = root / "data/raw/all_scaffold_20260701_204819"
            newer = root / "data/raw/latency_throughput_20260701_212703"
            older.mkdir(parents=True)
            newer.mkdir(parents=True)
            (older / "manifest.json").write_text(json.dumps({"suite": "all"}))
            (newer / "manifest.json").write_text(json.dumps({"suite": "latency"}))
            os.utime(older / "manifest.json", (1, 1))
            os.utime(newer / "manifest.json", (2, 2))

            selected = mod.latest_manifest(root)

        self.assertEqual(selected, newer / "manifest.json")

    def test_audit_repository_classifies_full_objective_and_next_suite(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements")

        audit = mod.audit_repository(ROOT)

        by_id = {item["id"]: item for item in audit["items"]}
        self.assertGreaterEqual(len(audit["items"]), 15)
        self.assertEqual(by_id["repo_scaffold"]["status"], "complete")
        self.assertEqual(by_id["full_latency_throughput"]["status"], "partial")
        self.assertTrue(
            any("throughput" in evidence.lower() for evidence in by_id["full_latency_throughput"]["evidence"])
        )
        self.assertTrue(
            any(
                "instruction matrix status" in evidence.lower()
                for evidence in by_id["full_latency_throughput"]["evidence"]
            )
        )
        self.assertEqual(audit["next_measured_suite"]["suite"], "latency")
        self.assertIn("residual", audit["next_measured_suite"]["first_slice"])
        self.assertFalse(by_id["workload_gemm_attention"]["gaps"])
        self.assertFalse(by_id["power_thermal_model"]["gaps"])
        self.assertTrue(
            any("TMA bandwidth row" in evidence for evidence in by_id["async_tma_cluster"]["evidence"])
        )
        self.assertFalse(by_id["async_tma_cluster"]["gaps"])
        self.assertTrue(
            any("Residual runtime-supported-only" in gap for gap in by_id["full_latency_throughput"]["gaps"])
        )
        self.assertIn("safety_gates", audit)
        self.assertIn("no_publish_without_confirmation", audit["safety_gates"])
        self.assertEqual(audit["summary"]["total"], len(audit["items"]))
        self.assertGreater(audit["summary"]["partial"] + audit["summary"]["missing"], 0)

    def test_audit_next_latency_step_moves_past_compile_probes_when_no_rows_pending(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_no_pending")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/instruction_probe_expansion_20260701_232314"
            run.mkdir(parents=True)
            manifest = {
                "suite": "latency",
                "benchmarks": [
                    {"case": "iadd3_dep_chain", "method": "dependent_chain"},
                    {"case": "ffma_ilp1_throughput", "method": "ilp_throughput", "sass_expected_opcode": "FFMA"},
                    {
                        "case": "cp_async_latency_16b",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_latency",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cp_async_throughput_16b_x16",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_throughput",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cp_async_inflight_depth_8",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_inflight_depth",
                        "sass_opcode_present": True,
                    },
                ],
                "instruction_compile_probes": [{"instruction": "IMAD", "status": "runtime_supported"}],
                "instruction_matrix_status": [
                    {"instruction": "IADD3", "status": "measured"},
                    {
                        "instruction": "IMAD",
                        "status": "runtime_supported",
                        "sass_opcode_present": True,
                        "sass_opcodes": ["IMAD"],
                    },
                ],
                "suite_scaffold": [{"suite": "latency", "status": "implemented_slice"}],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        full_latency = {item["id"]: item for item in audit["items"]}["full_latency_throughput"]
        self.assertFalse(any("pending for 0" in gap for gap in full_latency["gaps"]))
        self.assertFalse(any("pending instruction forms" in step for step in full_latency["next_steps"]))
        self.assertIn("measured latency/throughput", full_latency["next_steps"][0])
        self.assertIn("runtime probe evidence", audit["next_measured_suite"]["reason"])

    def test_audit_next_suite_moves_past_latency_when_residual_rows_lack_opcode_evidence(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_latency_residual")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/phase28_all_bra_20260702_123218"
            run.mkdir(parents=True)
            manifest = {
                "suite": "all",
                "benchmarks": [
                    {"case": "iadd3_dep_chain", "method": "dependent_chain"},
                    {"case": "ffma_ilp1_throughput", "method": "ilp_throughput", "sass_expected_opcode": "FFMA"},
                ],
                "instruction_compile_probes": [
                    {"instruction": "INT32_DIV", "status": "runtime_supported"},
                    {"instruction": "P2R", "status": "runtime_supported"},
                ],
                "instruction_matrix_status": [
                    {"instruction": "IADD3", "status": "measured"},
                    {
                        "instruction": "INT32_DIV",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": ["IDIV"],
                    },
                    {
                        "instruction": "INT64_DIV",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": ["IDIV"],
                    },
                    {
                        "instruction": "P2R",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": ["P2R"],
                        "notes": ["expected SASS opcode P2R was not observed"],
                    },
                    {
                        "instruction": "FP4_CONVERT",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": [],
                    },
                    {
                        "instruction": "FP6_CONVERT",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": [],
                    },
                    {
                        "instruction": "MX_CONVERT",
                        "status": "runtime_supported",
                        "sass_opcode_present": False,
                        "sass_opcodes": ["F2FP"],
                        "notes": ["expected SASS opcode F2FP was not observed"],
                    },
                ],
                "suite_scaffold": [
                    {"suite": "latency", "status": "implemented_slice"},
                    {"suite": "async_copy_tma_cluster", "status": "implemented_slice"},
                ],
                "async_tma_cluster_probes": [
                    {"name": "cp_async_cg", "status": "runtime_supported", "runtime_status": "runtime_supported"}
                ],
                "async_tma_cluster": {
                    "feature_matrix": "async_tma_cluster_feature_matrix.md",
                    "raw": "async_tma_cluster_probes.json",
                    "copy_sweep": "async_copy_sweep.csv",
                },
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        full_latency = {item["id"]: item for item in audit["items"]}["full_latency_throughput"]
        self.assertEqual(audit["next_measured_suite"]["suite"], "async_copy_tma_cluster")
        self.assertIn("latency residual", audit["next_measured_suite"]["reason"])
        self.assertTrue(any("INT32_DIV" in gap and "MX_CONVERT" in gap for gap in full_latency["gaps"]))
        self.assertFalse(
            any("Most runtime-supported instruction forms still lack" in gap for gap in full_latency["gaps"])
        )
        self.assertIn("mbarrier", audit["next_measured_suite"]["first_slice"])
        self.assertNotIn("cp.async latency/throughput", audit["next_measured_suite"]["first_slice"])

    def test_audit_recognizes_issue_pipeline_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_issue_pipeline")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/issue_pipeline_20260702_030000"
            run.mkdir(parents=True)
            manifest = {
                "suite": "issue_pipeline",
                "benchmarks": [
                    {"case": "issue_iadd3_ilp8_saturation", "method": "single_pipeline_saturation"},
                    {"case": "coissue_iadd3_ffma_ilp8", "method": "coissue_matrix"},
                    {"case": "active_warp_iadd3_w64", "method": "active_warp_sweep"},
                ],
                "suite_scaffold": [
                    {
                        "suite": "issue_pipeline",
                        "status": "implemented_slice",
                        "targets": ["device_query", "issue_pipeline"],
                    }
                ],
                "issue_pipeline": {
                    "pipeline_coissue_matrix": "pipeline_coissue_matrix.csv",
                    "warp_scheduler_sweep": "warp_scheduler_sweep.csv",
                    "subcore_model": "subcore_model.md",
                },
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        issue_pipeline = {item["id"]: item for item in audit["items"]}["issue_pipeline_scheduler"]
        self.assertEqual(issue_pipeline["status"], "partial")
        self.assertTrue(any("co-issue" in evidence.lower() for evidence in issue_pipeline["evidence"]))
        self.assertFalse(any("No co-issue matrix" in gap for gap in issue_pipeline["gaps"]))

    def test_audit_recognizes_memory_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_memory")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/memory_20260702_060000"
            run.mkdir(parents=True)
            manifest = {
                "suite": "memory",
                "benchmarks": [
                    {"case": "global_pointer_chase_4kb_stride32b", "method": "pointer_chase"},
                    {"case": "shared_pointer_chase_stride32b", "method": "shared_pointer_chase"},
                ],
                "suite_scaffold": [
                    {"suite": "memory", "status": "implemented_slice"}
                ],
                "memory": {
                    "memory_hierarchy": "memory_hierarchy.csv",
                    "shared_bank_conflicts": "shared_bank_conflicts.csv",
                    "bandwidth_sweep": "bandwidth_sweep.csv",
                    "cache_operator_sweep": "cache_operator_sweep.csv",
                    "uvm_coherence_sweep": "uvm_coherence_sweep.csv",
                    "pmu_perf": "memory_pmu_perf.csv",
                    "capacity_sweep": "memory_capacity_sweep.csv",
                },
                "memory_rows": [
                    {
                        "case": "global_bandwidth_copy_coalesced_16mb",
                        "method": "global_bandwidth",
                        "operation": "copy",
                    },
                    {
                        "case": "cache_operator_ca_16mb",
                        "method": "cache_operator",
                        "cache_operator": "ca",
                    },
                    {
                        "case": "uvm_managed_gpu_read_after_cpu_write",
                        "method": "uvm_coherence",
                        "allocation_type": "cudaMallocManaged",
                        "support_status": "supported",
                    },
                    {
                        "case": "perf_tool_availability",
                        "method": "pmu_perf",
                        "pmu_scope": "tool",
                        "status": "unavailable",
                        "reason": "perf command not found",
                    },
                    {
                        "case": "memory_capacity_touch_64mb",
                        "method": "capacity_sweep",
                        "status": "measured",
                        "size_bytes": 67108864,
                    },
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        memory = {item["id"]: item for item in audit["items"]}["memory_hierarchy"]
        self.assertEqual(memory["status"], "partial")
        self.assertTrue(any("pointer-chase sweep" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("shared bank-conflict" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("bandwidth" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("cache-operator" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("UVM/full-coherence" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("PMU/perf" in evidence for evidence in memory["evidence"]))
        self.assertTrue(any("safe-capacity" in evidence for evidence in memory["evidence"]))
        self.assertFalse(any("No bandwidth" in gap for gap in memory["gaps"]))
        self.assertFalse(any("Cache-operator sweep is pending" in gap for gap in memory["gaps"]))
        self.assertFalse(any("UVM/full-coherence" in gap for gap in memory["gaps"]))
        self.assertFalse(any("Perf/uncore PMU" in gap for gap in memory["gaps"]))
        self.assertFalse(any("Full capacity range" in gap for gap in memory["gaps"]))

    def test_audit_recognizes_async_probe_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_async")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/async_probe_20260702_050000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "arch_probes": {"sm_110": {"supported": True}},
                "suite_scaffold": [
                    {"suite": "async_copy_tma_cluster", "status": "implemented_slice"}
                ],
                "benchmarks": [
                    {
                        "case": "cp_async_latency_16b",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_latency",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cp_async_throughput_16b_x16",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_throughput",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cp_async_inflight_depth_8",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_inflight_depth",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "mbarrier_init_arrive_latency",
                        "suite": "async_copy_tma_cluster",
                        "method": "mbarrier_latency",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cluster_launch_overhead",
                        "suite": "async_copy_tma_cluster",
                        "method": "cluster_launch_overhead",
                    },
                    {
                        "case": "dsmem_remote_shared_load_latency",
                        "suite": "async_copy_tma_cluster",
                        "method": "dsmem_remote_access",
                        "sass_opcode_present": True,
                    },
                ],
                "async_tma_cluster": {
                    "feature_matrix": "async_tma_cluster_feature_matrix.md",
                    "raw": "async_tma_cluster_probes.json",
                    "copy_sweep": "async_copy_sweep.csv",
                    "mbarrier_cluster": "async_mbarrier_cluster.csv",
                    "dsmem_remote": "async_dsmem_remote.csv",
                },
                "async_tma_cluster_probes": [
                    {
                        "feature": "cp_async_cg",
                        "area": "async_copy",
                        "status": "runtime_supported",
                        "runtime_status": "runtime_supported",
                    },
                    {
                        "feature": "tma_tensormap",
                        "area": "tma",
                        "status": "unsupported",
                        "runtime_status": "not_run",
                    },
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        by_id = {item["id"]: item for item in audit["items"]}
        async_item = by_id["async_tma_cluster"]
        self.assertEqual(async_item["status"], "partial")
        self.assertTrue(any("2 async feature compile/runtime probe rows" in item for item in async_item["evidence"]))
        self.assertTrue(any("3 async copy measured rows" in item for item in async_item["evidence"]))
        self.assertTrue(any("1 mbarrier measured row" in item for item in async_item["evidence"]))
        self.assertTrue(any("1 cluster launch overhead row" in item for item in async_item["evidence"]))
        self.assertTrue(any("1 DSMEM remote access row" in item for item in async_item["evidence"]))
        self.assertTrue(any("async_copy_sweep.csv generated" in item for item in async_item["evidence"]))
        self.assertTrue(any("async_mbarrier_cluster.csv generated" in item for item in async_item["evidence"]))
        self.assertTrue(any("async_dsmem_remote.csv generated" in item for item in async_item["evidence"]))
        self.assertTrue(any("feature matrix" in item for item in async_item["evidence"]))
        self.assertFalse(any("No compile-only or runtime probes yet" in gap for gap in async_item["gaps"]))
        self.assertFalse(any("Async-copy latency/throughput" in gap for gap in async_item["gaps"]))
        self.assertFalse(any("mbarrier latency, cluster launch overhead" in gap for gap in async_item["gaps"]))
        self.assertFalse(any("DSMEM remote access and TMA bandwidth" in gap for gap in async_item["gaps"]))
        self.assertEqual(async_item["gaps"], ["TMA bandwidth measurements are pending"])

    def test_audit_recognizes_async_tma_bandwidth_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_async_tma")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/async_tma_20260702_160000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "arch_probes": {"sm_110": {"supported": True}},
                "suite_scaffold": [
                    {"suite": "async_copy_tma_cluster", "status": "implemented_slice"}
                ],
                "benchmarks": [
                    {
                        "case": "cp_async_latency_16b",
                        "suite": "async_copy_tma_cluster",
                        "method": "cp_async_latency",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "mbarrier_init_arrive_latency",
                        "suite": "async_copy_tma_cluster",
                        "method": "mbarrier_latency",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "cluster_launch_overhead",
                        "suite": "async_copy_tma_cluster",
                        "method": "cluster_launch_overhead",
                    },
                    {
                        "case": "dsmem_remote_shared_load_latency",
                        "suite": "async_copy_tma_cluster",
                        "method": "dsmem_remote_access",
                        "sass_opcode_present": True,
                    },
                    {
                        "case": "tma_1d_global_to_shared_bandwidth",
                        "suite": "async_copy_tma_cluster",
                        "method": "tma_bandwidth",
                        "status": "supported",
                        "sass_opcode_present": True,
                    },
                ],
                "async_tma_cluster": {
                    "feature_matrix": "async_tma_cluster_feature_matrix.md",
                    "raw": "async_tma_cluster_probes.json",
                    "copy_sweep": "async_copy_sweep.csv",
                    "mbarrier_cluster": "async_mbarrier_cluster.csv",
                    "dsmem_remote": "async_dsmem_remote.csv",
                    "tma_bandwidth": "async_tma_bandwidth.csv",
                },
                "async_tma_cluster_probes": [
                    {
                        "feature": "tma_tensormap",
                        "area": "tma",
                        "status": "compile_supported",
                        "runtime_status": "runtime_failed",
                    }
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        async_item = {item["id"]: item for item in audit["items"]}["async_tma_cluster"]
        self.assertTrue(any("1 TMA bandwidth row" in item for item in async_item["evidence"]))
        self.assertTrue(any("async_tma_bandwidth.csv generated" in item for item in async_item["evidence"]))
        self.assertFalse(any("TMA bandwidth measurements are pending" in gap for gap in async_item["gaps"]))

    def test_audit_recognizes_tensorcore_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_tensorcore")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/tensorcore_20260702_070000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": "tensorcore_wmma_fp16_probe",
                        "method": "wmma_mma_sync",
                        "sass_expected_opcode": "HMMA",
                        "sass_opcode_present": True,
                    }
                ],
                "suite_scaffold": [
                    {"suite": "tensorcore", "status": "implemented_slice"}
                ],
                "tensorcore": {
                    "feature_matrix": "tensorcore_feature_matrix.md",
                    "latency_throughput": "tensorcore_latency_throughput.csv",
                    "cutlass_profiler_best": "cutlass_profiler_best.csv",
                },
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        tensorcore = {item["id"]: item for item in audit["items"]}["tensorcore_low_precision"]
        self.assertEqual(tensorcore["status"], "partial")
        self.assertTrue(any("FP16 WMMA" in evidence for evidence in tensorcore["evidence"]))
        self.assertTrue(any("feature matrix" in evidence for evidence in tensorcore["evidence"]))
        self.assertTrue(any("latency/throughput" in evidence for evidence in tensorcore["evidence"]))
        self.assertFalse(any("No tensorcore feature matrix" in gap for gap in tensorcore["gaps"]))

    def test_audit_recognizes_tensorcore_low_precision_and_cutlass_status(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_tensorcore_phase34")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/tensorcore_phase34_20260702_170000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": f"tensorcore_wmma_{precision}_probe",
                        "method": "wmma_mma_sync",
                        "precision": precision,
                        "sass_expected_opcode": "IMMA" if precision == "int8" else "HMMA",
                        "sass_opcode_present": True,
                        "correct": True,
                    }
                    for precision in ["fp16", "bf16", "tf32", "int8"]
                ],
                "suite_scaffold": [
                    {"suite": "tensorcore", "status": "implemented_slice"}
                ],
                "tensorcore": {
                    "feature_matrix": "tensorcore_feature_matrix.md",
                    "latency_throughput": "tensorcore_latency_throughput.csv",
                    "cutlass_profiler_best": "cutlass_profiler_best.csv",
                },
                "tensorcore_feature_rows": [
                    {
                        "case": "tensorcore_wmma_fp8_probe",
                        "precision": "fp8",
                        "status": "api_unavailable",
                        "support_stage": "wmma_fragment_compile_probe",
                        "support_scope": "wmma_cpp_api",
                        "official_platform_status": "supported",
                        "official_reference_url": "https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/",
                    }
                ],
                "tensorcore_cutlass_rows": [
                    {
                        "status": "unavailable",
                        "arch": "sm_110",
                        "notes": "cutlass_profiler command not found",
                    }
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        tensorcore = {item["id"]: item for item in audit["items"]}["tensorcore_low_precision"]
        evidence = "\n".join(tensorcore["evidence"])
        gaps = "\n".join(tensorcore["gaps"])
        self.assertIn("BF16", evidence)
        self.assertIn("TF32", evidence)
        self.assertIn("INT8", evidence)
        self.assertIn("FP8", evidence)
        self.assertIn("official", evidence)
        self.assertIn("CUTLASS profiler status", evidence)
        self.assertNotIn("BF16/TF32/INT8/FP8", gaps)
        self.assertIn("FP8 WMMA API path", gaps)
        self.assertIn("FP6/FP4/MX/sparse", gaps)

    def test_audit_treats_blackwell_fp8_cutlass_as_measured_tcgen05_path(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_tensorcore_fp8_tcgen05")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/tensorcore_phase34_fp8_20260702_180000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": f"tensorcore_wmma_{precision}_probe",
                        "method": "wmma_mma_sync",
                        "precision": precision,
                        "sass_expected_opcode": "IMMA" if precision == "int8" else "HMMA",
                        "sass_opcode_present": True,
                        "correct": True,
                    }
                    for precision in ["fp16", "bf16", "tf32", "int8"]
                ],
                "suite_scaffold": [
                    {"suite": "tensorcore", "status": "implemented_slice"}
                ],
                "tensorcore": {
                    "feature_matrix": "tensorcore_feature_matrix.md",
                    "latency_throughput": "tensorcore_latency_throughput.csv",
                    "cutlass_profiler_best": "cutlass_profiler_best.csv",
                },
                "tensorcore_feature_rows": [
                    {
                        "case": "tensorcore_wmma_fp8_probe",
                        "precision": "fp8",
                        "status": "api_unavailable",
                        "support_scope": "wmma_cpp_api",
                        "official_platform_status": "supported",
                    }
                ],
                "tensorcore_cutlass_rows": [
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "fp8",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "9.46155",
                        "sass_expected_opcode": "UTCQMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 2,
                        "source": "cutlass_example_70_blackwell_fp8_gemm",
                    }
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        tensorcore = {item["id"]: item for item in audit["items"]}["tensorcore_low_precision"]
        evidence = "\n".join(tensorcore["evidence"])
        gaps = "\n".join(tensorcore["gaps"])
        self.assertIn("FP8 CUTLASS Blackwell", evidence)
        self.assertIn("UTCQMMA", evidence)
        self.assertNotIn("platform-level FP8", gaps)
        self.assertNotIn("FP8 CUTLASS/native", audit["next_measured_suite"]["first_slice"])

    def test_audit_granularly_clears_blackwell_fp4_and_mx_tcgen05_rows(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_tensorcore_phase35")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/tensorcore_phase35_narrow_20260702_190000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": f"tensorcore_wmma_{precision}_probe",
                        "method": "wmma_mma_sync",
                        "precision": precision,
                        "sass_expected_opcode": "IMMA" if precision == "int8" else "HMMA",
                        "sass_opcode_present": True,
                        "correct": True,
                    }
                    for precision in ["fp16", "bf16", "tf32", "int8"]
                ],
                "suite_scaffold": [
                    {"suite": "tensorcore", "status": "implemented_slice"}
                ],
                "tensorcore": {
                    "feature_matrix": "tensorcore_feature_matrix.md",
                    "latency_throughput": "tensorcore_latency_throughput.csv",
                    "cutlass_profiler_best": "cutlass_profiler_best.csv",
                },
                "tensorcore_feature_rows": [
                    {
                        "case": "tensorcore_wmma_fp8_probe",
                        "precision": "fp8",
                        "status": "api_unavailable",
                        "support_scope": "wmma_cpp_api",
                        "official_platform_status": "supported",
                    }
                ],
                "tensorcore_cutlass_rows": [
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "fp8",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "9.46155",
                        "sass_expected_opcode": "UTCQMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 2,
                        "source": "cutlass_example_70_blackwell_fp8_gemm",
                    },
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "fp4",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "18.2",
                        "sass_expected_opcode": "UTCOMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 3,
                        "source": "cutlass_example_72a_blackwell_nvfp4_bf16_gemm",
                    },
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "mx",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "17.8",
                        "sass_expected_opcode": "UTCQMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 3,
                        "source": "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm",
                    },
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "fp4",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "12.063",
                        "sass_expected_opcode": "UTCOMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 2,
                        "source": "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm",
                    },
                    {
                        "status": "measured",
                        "arch": "sm_110a",
                        "precision": "fp6",
                        "shape": "m=512,n=512,k=512",
                        "throughput_tflops": "2.67707",
                        "sass_expected_opcode": "UTCQMMA",
                        "sass_opcode_present": True,
                        "sass_opcode_count": 16,
                        "source": "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
                    },
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        tensorcore = {item["id"]: item for item in audit["items"]}["tensorcore_low_precision"]
        evidence = "\n".join(tensorcore["evidence"])
        gaps = "\n".join(tensorcore["gaps"])
        self.assertIn("FP4 CUTLASS Blackwell", evidence)
        self.assertIn("MX CUTLASS Blackwell", evidence)
        self.assertIn("sparse CUTLASS Blackwell", evidence)
        self.assertIn("FP6 CUTLASS-derived Blackwell", evidence)
        self.assertIn("UTCQMMA", evidence)
        self.assertNotIn("FP6/FP4/MX/sparse", gaps)
        self.assertNotIn("FP6 tensorcore coverage is pending", gaps)
        self.assertNotIn("FP4/MX", audit["next_measured_suite"]["first_slice"])
        self.assertNotIn("sparse", audit["next_measured_suite"]["first_slice"])
        self.assertNotIn("FP6", audit["next_measured_suite"]["first_slice"])

    def test_audit_recognizes_power_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_power")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/power_20260702_080000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": "iadd3_dep_chain",
                        "method": "dependent_chain",
                        "cycles_min": 10,
                        "cycles_median": 12,
                    }
                ],
                "suite_scaffold": [
                    {"suite": "power", "status": "implemented_probe_slice"}
                ],
                "power_model": {
                    "power_model": "power_model.csv",
                    "thermal_guard_log": "thermal_guard_log.jsonl",
                    "active_sm_scaling": "power_active_sm_scaling.csv",
                    "workload_classes": "power_workload_classes.csv",
                    "rail_aggregation": "power_rail_aggregation.csv",
                    "empirical_model": "power_empirical_model.json",
                },
                "power_model_rows": [
                    {"phase": "idle_baseline", "sample_count": 2, "valid": True},
                    {
                        "phase": "load_probe",
                        "sample_count": 3,
                        "workload_class": "alu",
                        "active_sm_count": 6,
                        "valid": True,
                    },
                    {"phase": "cooldown", "sample_count": 2, "valid": True},
                ],
                "power_active_sm_rows": [
                    {
                        "case": "power_active_sm_alu_blocks_1",
                        "method": "active_sm_scaling",
                        "workload_class": "alu",
                        "blocks": 1,
                        "active_sm_count": 1,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_alu",
                        "method": "workload_class_probe",
                        "workload_class": "alu",
                        "blocks": 14,
                        "active_sm_count": 14,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_active_sm_alu_blocks_all",
                        "method": "active_sm_scaling",
                        "workload_class": "alu",
                        "blocks": 14,
                        "active_sm_count": 14,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_sfu",
                        "method": "workload_class_probe",
                        "workload_class": "sfu",
                        "blocks": 14,
                        "active_sm_count": 12,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_ldst",
                        "method": "workload_class_probe",
                        "workload_class": "ldst",
                        "blocks": 14,
                        "active_sm_count": 13,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_shared",
                        "method": "workload_class_probe",
                        "workload_class": "shared",
                        "blocks": 14,
                        "active_sm_count": 14,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_tensor",
                        "method": "workload_class_probe",
                        "workload_class": "tensor",
                        "blocks": 14,
                        "active_sm_count": 14,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                    {
                        "case": "power_workload_class_mixed",
                        "method": "workload_class_probe",
                        "workload_class": "mixed",
                        "blocks": 14,
                        "active_sm_count": 14,
                        "device_sm_count": 14,
                        "valid": True,
                    },
                ],
                "thermal_guard_events": [
                    {"event": "thermal_guard", "phase": "load_probe", "valid": True}
                ],
                "thermal_guard_summary": {
                    "enforced": True,
                    "valid": True,
                    "event_count": 1,
                    "invalid_event_count": 0,
                    "invalid_phases": [],
                    "throttling_observed": False,
                    "over_temp_observed": False,
                    "stopped_early": False,
                    "stop_reason": "",
                },
                "power_rail_rows": [
                    {
                        "phase": "idle_baseline",
                        "sample_point": "start",
                        "status": "measured",
                        "rail_count": 1,
                        "rail_total_mw": 1200.0,
                        "rail_label": "VDD_GPU",
                    },
                    {
                        "phase": "load_probe",
                        "sample_point": "end",
                        "status": "measured",
                        "rail_count": 1,
                        "rail_total_mw": 3456.0,
                        "rail_label": "VDD_GPU",
                    },
                ],
                "power_empirical_model": {
                    "status": "fit",
                    "model": "P = P_idle + alpha_active_sm * active_sm + beta_workload_class",
                    "power_source": "vdd_gpu_mw_median",
                    "coefficients": {
                        "p_idle_mw": 1200.0,
                        "alpha_active_sm_mw": 20.0,
                        "beta_workload_mw": {
                            "alu": 2000.0,
                            "sfu": 2100.0,
                            "ldst": 2200.0,
                            "shared": 2300.0,
                            "tensor": 2400.0,
                            "mixed": 2500.0,
                        },
                    },
                    "fit_rows": 8,
                },
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        power = {item["id"]: item for item in audit["items"]}["power_thermal_model"]
        self.assertEqual(power["status"], "partial")
        self.assertTrue(any("3 power phase rows" in evidence for evidence in power["evidence"]))
        self.assertTrue(any("thermal guard" in evidence.lower() for evidence in power["evidence"]))
        self.assertTrue(any("power_model.csv" in evidence for evidence in power["evidence"]))
        self.assertTrue(any("active-SM scaling" in evidence for evidence in power["evidence"]))
        self.assertTrue(any("workload-class power rows" in evidence for evidence in power["evidence"]))
        self.assertTrue(any("rail aggregation" in evidence for evidence in power["evidence"]))
        self.assertTrue(any("empirical power model" in evidence for evidence in power["evidence"]))
        self.assertFalse(any("Idle/load/cooldown" in gap for gap in power["gaps"]))
        self.assertFalse(any("Active-SM scaling" in gap for gap in power["gaps"]))
        self.assertFalse(any("Broader ALU/SFU/LDST" in gap for gap in power["gaps"]))
        self.assertFalse(any("Full rail aggregation" in gap for gap in power["gaps"]))
        self.assertFalse(any("Empirical model fitting" in gap for gap in power["gaps"]))
        timing = {item["id"]: item for item in audit["items"]}["timing_statistics"]
        self.assertFalse(any("Thermal throttling invalidation" in gap for gap in timing["gaps"]))

    def test_audit_recognizes_workload_artifacts(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_workload")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/workload_20260702_060000"
            run.mkdir(parents=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [],
                "suite_scaffold": [
                    {"suite": "workload_gemm_attention", "status": "implemented_slice"}
                ],
                "workload_gemm_attention": {
                    "gemm_baselines": "gemm_baselines.csv",
                    "attention_component_breakdown": "attention_component_breakdown.csv",
                    "attention_full_kernels": "attention_full_kernels.csv",
                    "raw": "workload_gemm_attention.jsonl",
                },
                "workload_gemm_attention_rows": [
                    {
                        "case": "gemm_cublas_sgemm_fp32_128",
                        "method": "cublas_gemm",
                        "component": "gemm",
                        "precision": "fp32",
                        "m": 128,
                        "n": 128,
                        "k": 128,
                    },
                    {
                        "case": "gemm_cublas_sgemm_tf32_128",
                        "method": "cublas_gemm",
                        "component": "gemm",
                        "precision": "tf32",
                        "m": 128,
                        "n": 128,
                        "k": 128,
                    },
                    {
                        "case": "gemm_cublas_sgemm_fp32_256",
                        "method": "cublas_gemm",
                        "component": "gemm",
                        "precision": "fp32",
                        "m": 256,
                        "n": 256,
                        "k": 256,
                    },
                    {
                        "case": "attention_qk_component",
                        "method": "attention_component",
                        "component": "qk",
                    },
                    {
                        "case": "attention_full_fp32_s32_d32",
                        "method": "attention_full",
                        "component": "full_attention",
                        "sequence_length": 32,
                        "head_dim": 32,
                    },
                    {
                        "case": "attention_full_fp32_s64_d64",
                        "method": "attention_full",
                        "component": "full_attention",
                        "sequence_length": 64,
                        "head_dim": 64,
                    },
                ],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        by_id = {item["id"]: item for item in audit["items"]}
        workload = by_id["workload_gemm_attention"]
        self.assertEqual(workload["status"], "partial")
        self.assertTrue(any("6 workload rows" in item for item in workload["evidence"]))
        self.assertTrue(any("cuBLAS GEMM baseline" in item for item in workload["evidence"]))
        self.assertTrue(any("attention component" in item for item in workload["evidence"]))
        self.assertTrue(any("GEMM precision/shape sweep" in item for item in workload["evidence"]))
        self.assertTrue(any("full attention kernel" in item for item in workload["evidence"]))
        self.assertFalse(any("No cuBLAS/CUTLASS GEMM baseline" in gap for gap in workload["gaps"]))
        self.assertFalse(any("broader GEMM precision/shape" in gap for gap in workload["gaps"]))
        self.assertFalse(any("Full attention kernels" in gap for gap in workload["gaps"]))

    def test_audit_recognizes_compute_probe_and_ldd_evidence(self):
        mod = load_module("tools/audit_requirements.py", "audit_requirements_probe_ldd")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            run = root / "data/raw/probe_ldd_20260702_040000"
            run.mkdir(parents=True)
            for required in [
                "README.md",
                "REFERENCES.md",
                "Dockerfile",
                "docker/run_dev.sh",
                "docker/run_bench.sh",
                "scripts/host_setup_docker.sh",
                "scripts/host_prepare_perf_mode.sh",
                "scripts/host_restore_perf_mode.sh",
                "scripts/host_tegrastats_logger.sh",
                "scripts/detect_environment.sh",
                "scripts/run_all.py",
                "scripts/summarize_results.py",
                "cmake/DetectCudaArch.cmake",
                "CMakeLists.txt",
                "include/cuda_check.cuh",
                "include/clock_timer.cuh",
                "include/ptx_sreg.cuh",
                "include/anti_dce.cuh",
                "include/bench_config.hpp",
                "include/result_record.hpp",
                "tools/parse_device_query.py",
                "tools/parse_sass.py",
                "tools/parse_tegrastats.py",
                "tools/plot_results.py",
                "tools/make_report.py",
                "reports/thor_sm110_report.md",
                "reports/thor_sm110_params.json",
            ]:
                path = root / required
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("placeholder\n")
            for required_dir in [
                "src/00_device_query",
                "src/01_timer_calibration",
                "src/02_sass_validation",
                "src/03_instruction_latency",
                "src/04_instruction_throughput",
                "src/05_issue_pipeline",
                "src/06_scheduler_warp",
                "src/07_memory_global_l2_dram",
                "src/08_memory_shared_l1",
                "src/09_async_copy_tma_cluster",
                "src/10_tensorcore",
                "src/11_launch_occupancy",
                "src/12_power_model",
                "src/13_workload_gemm_attention",
                "third_party",
                "data/raw",
                "data/processed",
                "reports/figures",
            ]:
                (root / required_dir).mkdir(parents=True, exist_ok=True)
            manifest = {
                "device": {"name": "NVIDIA Thor"},
                "benchmarks": [
                    {
                        "case": "iadd3_dep_chain",
                        "method": "dependent_chain",
                        "sass_opcode_present": True,
                        "sass_control_word_count": 4,
                        "sass_encoded_instruction_count": 4,
                        "sass_helper_opcode_counts": {"CS2R": 2},
                        "sass_helper_instruction_count": 2,
                    }
                ],
                "arch_probes": {
                    "sm_110": {"supported": True},
                    "sm_110a": {"supported": True},
                    "compute_110": {"supported": True},
                    "compute_110a": {"supported": True},
                },
                "toolchain_ldd": {
                    "nvcc": {"available": True, "binary": "/usr/local/cuda/bin/nvcc", "returncode": 0}
                },
                "compile_artifacts": {
                    "raw": "compile_artifacts.json",
                    "targets": 1,
                    "complete_targets": 1,
                },
                "compile_artifact_rows": [
                    {
                        "target": "instruction_latency",
                        "complete": True,
                        "source_exists": True,
                        "executable_exists": True,
                        "ptx_count": 1,
                        "cubin_count": 1,
                        "cuobjdump_exists": True,
                        "nvdisasm_exists": True,
                    }
                ],
                "cuda_samples_device_query": {
                    "available": True,
                    "stdout_artifact": "cuda_samples_deviceQuery_stdout.txt",
                    "returncode": 0,
                },
                "suite_scaffold": [{"suite": "latency", "status": "implemented_slice"}],
            }
            (run / "manifest.json").write_text(json.dumps(manifest))

            audit = mod.audit_repository(root)

        by_id = {item["id"]: item for item in audit["items"]}
        device = by_id["device_query_environment"]
        cmake = by_id["cmake_codegen"]
        self.assertFalse(any("ldd output" in gap for gap in device["gaps"]))
        self.assertTrue(any("ldd captured" in evidence for evidence in device["evidence"]))
        self.assertFalse(any("CUDA samples deviceQuery" in gap for gap in device["gaps"]))
        self.assertTrue(any("CUDA samples deviceQuery" in evidence for evidence in device["evidence"]))
        self.assertFalse(any("compute_110 and compute_110a" in gap for gap in cmake["gaps"]))
        self.assertTrue(any("compile-only probes" in evidence for evidence in cmake["evidence"]))
        self.assertFalse(any("compile artifact retention" in gap for gap in cmake["gaps"]))
        self.assertTrue(any("complete compile artifact targets" in evidence for evidence in cmake["evidence"]))
        sass = by_id["sass_validation"]
        self.assertFalse(any("Control-code/scheduling fields are not parsed" in gap for gap in sass["gaps"]))
        self.assertFalse(any("Unexpected helper instruction filtering is limited" in gap for gap in sass["gaps"]))
        self.assertTrue(any("control/scheduling raw words" in evidence for evidence in sass["evidence"]))
        self.assertTrue(any("helper opcode summaries" in evidence for evidence in sass["evidence"]))

    def test_audit_cli_writes_json_and_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            output_json = pathlib.Path(tmp) / "audit.json"
            output_md = pathlib.Path(tmp) / "audit.md"

            result = subprocess.run(
                [
                    sys.executable,
                    "tools/audit_requirements.py",
                    "--json",
                    str(output_json),
                    "--markdown",
                    str(output_md),
                ],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            data = json.loads(output_json.read_text())
            markdown = output_md.read_text()
            markdown_bytes = output_md.read_bytes()

        self.assertIn("Requirement Audit", markdown)
        self.assertIn("full_latency_throughput", markdown)
        self.assertIn("next measured suite", markdown.lower())
        self.assertFalse(markdown_bytes.endswith(b"\n\n"))
        self.assertIn("next_measured_suite", data)


if __name__ == "__main__":
    unittest.main()
