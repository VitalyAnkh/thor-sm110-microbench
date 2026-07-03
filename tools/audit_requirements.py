#!/usr/bin/env python3
import argparse
import datetime as dt
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OBJECTIVE = "/home/vitalyr/.codex/attachments/046505e2-845f-4fd2-8fcf-16fdd6ab9963/pasted-text-1.txt"


def rel(root, path):
    return str(Path(path).relative_to(root))


def exists(root, path):
    return (root / path).exists()


def text_contains(root, path, *needles):
    file_path = root / path
    if not file_path.exists():
        return False
    text = file_path.read_text(errors="replace")
    return all(needle in text for needle in needles)


def load_json(path, default):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(errors="replace"))
    except json.JSONDecodeError:
        return default


def latest_manifest(root):
    manifests = sorted((root / "data/raw").glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    return manifests[-1] if manifests else None


def latest_manifest_data(root):
    manifest_path = latest_manifest(root)
    return manifest_path, load_json(manifest_path, {}) if manifest_path else {}


def status_from(has_core, has_full=False, missing_required=False):
    if has_full:
        return "complete"
    if has_core:
        return "partial"
    if missing_required:
        return "missing"
    return "missing"


def item(item_id, title, status, evidence=None, gaps=None, next_steps=None):
    return {
        "id": item_id,
        "title": title,
        "status": status,
        "evidence": evidence or [],
        "gaps": gaps or [],
        "next_steps": next_steps or [],
    }


def instruction_names(rows):
    return ", ".join(str(row.get("instruction", "unknown")) for row in rows)


def has_actionable_opcode_evidence(row):
    if row.get("sass_opcode_present") is True:
        return True
    try:
        return int(row.get("valid_sass_rows") or 0) > 0
    except (TypeError, ValueError):
        return False


def count_label(count, singular):
    word = singular if count == 1 else f"{singular}s"
    return f"{count} {word}"


def cutlass_blackwell_feature_label(row):
    source = row.get("source", "")
    if source == "cutlass_example_70_blackwell_fp8_gemm":
        return "FP8 CUTLASS Blackwell"
    if source == "cutlass_example_72a_blackwell_nvfp4_bf16_gemm":
        return "FP4 CUTLASS Blackwell"
    if source == "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm":
        return "MX CUTLASS Blackwell"
    if source.startswith("cutlass_example_") and "sparse" in source:
        return "sparse CUTLASS Blackwell"
    if source == "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm":
        return "FP6 CUTLASS-derived Blackwell"
    return ""


def cutlass_blackwell_precision(row):
    precision = str(row.get("precision", "")).lower()
    source = str(row.get("source", "")).lower()
    if "sparse" in source:
        return "sparse"
    return precision


def required_scaffold_paths():
    return [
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
        "tools/parse_device_query.py",
        "tools/parse_sass.py",
        "tools/parse_tegrastats.py",
        "tools/plot_results.py",
        "tools/make_report.py",
        "third_party",
        "data/raw",
        "data/processed",
        "reports/figures",
        "reports/thor_sm110_report.md",
        "reports/thor_sm110_params.json",
    ]


def audit_repository(root=ROOT):
    root = Path(root)
    manifest_path, manifest = latest_manifest_data(root)
    benchmarks = manifest.get("benchmarks", [])
    instruction_compile_probes = manifest.get("instruction_compile_probes", [])
    instruction_matrix_status = manifest.get("instruction_matrix_status", [])
    suite_scaffold = manifest.get("suite_scaffold", [])
    suite_status = {row.get("suite"): row.get("status") for row in suite_scaffold}
    issue_artifacts = manifest.get("issue_pipeline", {})
    toolchain_ldd = manifest.get("toolchain_ldd", {})
    ldd_available = [name for name, row in toolchain_ldd.items() if row.get("available")]
    cuda_samples_device_query = manifest.get("cuda_samples_device_query", {})
    unsupported = manifest.get("unsupported_features", [])
    arch_probes = manifest.get("arch_probes", {})
    compile_artifacts = manifest.get("compile_artifacts", {})
    compile_artifact_rows = manifest.get("compile_artifact_rows", [])
    async_artifacts = manifest.get("async_tma_cluster", {})
    async_feature_probes = manifest.get("async_tma_cluster_probes", [])
    async_mbarrier_cluster_raw_rows = manifest.get("async_mbarrier_cluster_rows", [])
    async_dsmem_raw_rows = manifest.get("async_dsmem_rows", [])
    async_tma_raw_rows = manifest.get("async_tma_rows", [])
    workload_artifacts = manifest.get("workload_gemm_attention", {})
    workload_rows = manifest.get("workload_gemm_attention_rows", [])
    memory_artifacts = manifest.get("memory", {})
    memory_rows = manifest.get("memory_rows", [])
    tensorcore_artifacts = manifest.get("tensorcore", {})
    tensorcore_feature_rows = manifest.get("tensorcore_feature_rows", [])
    tensorcore_cutlass_rows = manifest.get("tensorcore_cutlass_rows", [])
    power_artifacts = manifest.get("power_model", {})
    power_rows = manifest.get("power_model_rows", [])
    power_active_sm_rows = manifest.get("power_active_sm_rows", [])
    power_rail_rows = manifest.get("power_rail_rows", [])
    power_empirical_model = manifest.get("power_empirical_model", {})
    thermal_guard_events = manifest.get("thermal_guard_events", [])
    thermal_guard_summary = manifest.get("thermal_guard_summary", {})
    strict_sass = [row for row in benchmarks if row.get("valid_sass") is True]
    opcode_present = [row for row in benchmarks if row.get("sass_opcode_present") is True]
    sass_control_rows = [
        row
        for row in benchmarks
        if row.get("sass_control_word_count") is not None and row.get("sass_encoded_instruction_count") is not None
    ]
    sass_helper_rows = [row for row in benchmarks if row.get("sass_helper_opcode_counts") is not None]
    latency_rows = [row for row in benchmarks if row.get("method") == "dependent_chain" or "latency" in row.get("case", "")]
    throughput_rows = [
        row
        for row in benchmarks
        if row.get("method") == "ilp_throughput" or "throughput" in row.get("case", "")
    ]
    throughput_opcodes = sorted(
        {
            row.get("sass_expected_opcode") or row.get("sass_opcode")
            for row in throughput_rows
            if row.get("sass_expected_opcode") or row.get("sass_opcode")
        }
    )
    throughput_opcode_label = "/".join(throughput_opcodes) if throughput_opcodes else "no"
    issue_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "issue_pipeline"
        or row.get("method") in {"single_pipeline_saturation", "coissue_matrix", "active_warp_sweep"}
    ]
    issue_single_rows = [row for row in issue_rows if row.get("method") == "single_pipeline_saturation"]
    issue_coissue_rows = [row for row in issue_rows if row.get("method") == "coissue_matrix"]
    issue_warp_rows = [row for row in issue_rows if row.get("method") == "active_warp_sweep"]
    issue_has_core = bool(
        issue_rows or issue_artifacts or suite_status.get("issue_pipeline") == "implemented_slice"
    )
    complete_compile_artifact_rows = [row for row in compile_artifact_rows if row.get("complete")]
    compile_artifact_targets = int(compile_artifacts.get("targets") or len(compile_artifact_rows) or 0)
    complete_compile_artifact_targets = int(
        compile_artifacts.get("complete_targets") or len(complete_compile_artifact_rows) or 0
    )
    compile_artifacts_complete = (
        compile_artifact_targets > 0 and complete_compile_artifact_targets == compile_artifact_targets
    )
    issue_evidence = []
    if issue_rows:
        issue_evidence.append(f"{len(issue_rows)} issue-pipeline summary rows recorded")
    if issue_single_rows:
        issue_evidence.append(f"{len(issue_single_rows)} single-pipeline saturation rows recorded")
    if issue_coissue_rows:
        issue_evidence.append(f"{len(issue_coissue_rows)} co-issue matrix rows recorded")
    if issue_warp_rows:
        issue_evidence.append(f"{len(issue_warp_rows)} active-warp sweep rows recorded")
    for key, label in [
        ("pipeline_coissue_matrix", "pipeline_coissue_matrix.csv generated"),
        ("warp_scheduler_sweep", "warp_scheduler_sweep.csv generated"),
        ("subcore_model", "subcore_model.md generated"),
    ]:
        if issue_artifacts.get(key):
            issue_evidence.append(label)
    if not issue_evidence:
        issue_evidence = ["Suite scaffold declares planned outputs"]
    issue_gaps = []
    if not issue_coissue_rows and not issue_artifacts.get("pipeline_coissue_matrix"):
        issue_gaps.append("Co-issue matrix rows or artifact are still pending")
    if not issue_warp_rows and not issue_artifacts.get("warp_scheduler_sweep"):
        issue_gaps.append("Active-warp sweep rows or artifact are still pending")
    if not issue_artifacts.get("subcore_model"):
        issue_gaps.append("subcore_model.md is still pending")

    memory_pointer_rows = [row for row in benchmarks if row.get("method") == "pointer_chase"]
    memory_shared_rows = [row for row in benchmarks if row.get("method") == "shared_pointer_chase"]
    memory_bandwidth_rows = [row for row in memory_rows if row.get("method") == "global_bandwidth"]
    memory_cache_operator_rows = [row for row in memory_rows if row.get("method") == "cache_operator"]
    memory_uvm_rows = [row for row in memory_rows if row.get("method") == "uvm_coherence"]
    memory_pmu_rows = [row for row in memory_rows if row.get("method") == "pmu_perf"]
    memory_capacity_rows = [row for row in memory_rows if row.get("method") == "capacity_sweep"]
    memory_evidence = []
    if memory_pointer_rows:
        memory_evidence.append(f"{len(memory_pointer_rows)} global pointer-chase sweep rows")
    if memory_shared_rows:
        memory_evidence.append(f"{len(memory_shared_rows)} shared bank-conflict stride rows")
    if memory_bandwidth_rows:
        memory_evidence.append(f"{len(memory_bandwidth_rows)} global bandwidth raw rows")
    if memory_cache_operator_rows:
        memory_evidence.append(f"{len(memory_cache_operator_rows)} cache-operator raw rows")
    if memory_uvm_rows:
        memory_evidence.append(f"{len(memory_uvm_rows)} UVM/full-coherence access rows")
    if memory_pmu_rows:
        statuses = sorted({row.get("status", "unknown") for row in memory_pmu_rows})
        status_suffix = f" ({', '.join(statuses)})" if statuses else ""
        memory_evidence.append(f"{len(memory_pmu_rows)} PMU/perf probe rows{status_suffix}")
    if memory_capacity_rows:
        statuses = sorted({row.get("status", "unknown") for row in memory_capacity_rows})
        status_suffix = f" ({', '.join(statuses)})" if statuses else ""
        memory_evidence.append(f"{len(memory_capacity_rows)} safe-capacity probe rows{status_suffix}")
    if memory_artifacts.get("memory_hierarchy"):
        memory_evidence.append("memory_hierarchy.csv generated")
    if memory_artifacts.get("shared_bank_conflicts"):
        memory_evidence.append("shared_bank_conflicts.csv generated")
    if memory_artifacts.get("bandwidth_sweep"):
        memory_evidence.append("bandwidth_sweep.csv generated")
    if memory_artifacts.get("cache_operator_sweep"):
        memory_evidence.append("cache_operator_sweep.csv generated")
    if memory_artifacts.get("uvm_coherence_sweep"):
        memory_evidence.append("uvm_coherence_sweep.csv generated")
    if memory_artifacts.get("pmu_perf"):
        memory_evidence.append("memory_pmu_perf.csv generated")
    if memory_artifacts.get("capacity_sweep"):
        memory_evidence.append("memory_capacity_sweep.csv generated")
    if not memory_evidence:
        memory_evidence = ["No memory hierarchy evidence yet"]
    memory_gaps = []
    if not memory_pointer_rows and not memory_artifacts.get("memory_hierarchy"):
        memory_gaps.append("No global pointer-chase size/stride sweep artifact yet")
    if not memory_shared_rows and not memory_artifacts.get("shared_bank_conflicts"):
        memory_gaps.append("No shared-memory bank-conflict stride sweep artifact yet")
    if not memory_bandwidth_rows and not memory_artifacts.get("bandwidth_sweep"):
        memory_gaps.append("No bandwidth sweep artifact yet")
    if not memory_cache_operator_rows and not memory_artifacts.get("cache_operator_sweep"):
        memory_gaps.append("Cache-operator sweep is pending")
    if not memory_uvm_rows and not memory_artifacts.get("uvm_coherence_sweep"):
        memory_gaps.append("UVM/full-coherence access-cost sweep is pending")
    if not memory_pmu_rows and not memory_artifacts.get("pmu_perf"):
        memory_gaps.append("Perf/uncore PMU sampling is pending or unavailable")
    if not memory_capacity_rows and not memory_artifacts.get("capacity_sweep"):
        memory_gaps.append("Full capacity range up to safe physical-memory limits is pending")
    memory_has_core = bool(
        memory_pointer_rows
        or memory_shared_rows
        or memory_bandwidth_rows
        or memory_cache_operator_rows
        or memory_uvm_rows
        or memory_pmu_rows
        or memory_capacity_rows
        or memory_artifacts
        or suite_status.get("memory") == "implemented_slice"
    )

    tensorcore_rows = [
        row
        for row in benchmarks
        if "tensorcore" in row.get("case", "") or row.get("method") == "wmma_mma_sync"
    ]
    def tensorcore_precision(row):
        if row.get("precision"):
            return str(row["precision"]).lower()
        case = row.get("case", "").lower()
        for precision in ["fp16", "bf16", "tf32", "int8", "fp8", "fp6", "fp4"]:
            if precision in case:
                return precision
        if "mx" in case:
            return "mx"
        return "unknown"

    tensorcore_all_feature_rows = tensorcore_rows + tensorcore_feature_rows
    tensorcore_fp8_cutlass_rows = [
        row
        for row in tensorcore_cutlass_rows
        if tensorcore_precision(row) == "fp8"
        and row.get("status") == "measured"
        and row.get("source") == "cutlass_example_70_blackwell_fp8_gemm"
    ]
    tensorcore_blackwell_cutlass_rows = [
        row
        for row in tensorcore_cutlass_rows
        if row.get("status") == "measured" and cutlass_blackwell_feature_label(row)
    ]
    tensorcore_evidence = []
    for precision, label in [
        ("fp16", "FP16"),
        ("bf16", "BF16"),
        ("tf32", "TF32"),
        ("int8", "INT8"),
        ("fp8", "FP8"),
    ]:
        precision_rows = [
            row for row in tensorcore_all_feature_rows if tensorcore_precision(row) == precision
        ]
        measured_rows = [row for row in precision_rows if row in tensorcore_rows]
        status_rows = [row for row in precision_rows if row in tensorcore_feature_rows]
        if measured_rows:
            tensorcore_evidence.append(f"{len(measured_rows)} {label} WMMA tensorcore row recorded")
        elif status_rows:
            statuses = ", ".join(sorted({str(row.get("status", "unknown")) for row in status_rows}))
            tensorcore_evidence.append(f"{label} WMMA status row recorded ({statuses})")
            if any(row.get("official_platform_status") == "supported" for row in status_rows):
                tensorcore_evidence.append(
                    f"{label} official platform support noted; current status is scoped to the WMMA API path"
                )
    if any(row.get("sass_opcode_present") for row in tensorcore_rows):
        tensorcore_evidence.append("Tensorcore rows have expected SASS opcode evidence")
    if tensorcore_artifacts.get("feature_matrix"):
        tensorcore_evidence.append("tensorcore feature matrix generated")
    if tensorcore_artifacts.get("latency_throughput"):
        tensorcore_evidence.append("tensorcore latency/throughput artifact generated")
    if tensorcore_artifacts.get("cutlass_profiler_best"):
        tensorcore_evidence.append("cutlass_profiler_best.csv generated with bounded-slice status")
    if tensorcore_cutlass_rows:
        statuses = ", ".join(sorted({str(row.get("status", "unknown")) for row in tensorcore_cutlass_rows}))
        tensorcore_evidence.append(f"CUTLASS profiler status recorded ({statuses})")
    blackwell_rows_by_feature = {}
    for row in tensorcore_blackwell_cutlass_rows:
        label = cutlass_blackwell_feature_label(row)
        blackwell_rows_by_feature.setdefault(label, []).append(row)
    for label, rows in blackwell_rows_by_feature.items():
        tensorcore_evidence.append(
            f"{len(rows)} {label} TCGen05 tensorcore row recorded"
        )
        if any(row.get("sass_opcode_present") for row in rows):
            opcodes = ", ".join(
                sorted(
                    {
                        str(row.get("sass_expected_opcode", "UTCQMMA"))
                        for row in rows
                    }
                )
            )
            tensorcore_evidence.append(f"{label} SASS opcode evidence recorded ({opcodes})")
    if not tensorcore_evidence:
        tensorcore_evidence = ["No tensorcore evidence yet"]
    tensorcore_gaps = []
    if not tensorcore_rows and not tensorcore_artifacts.get("latency_throughput"):
        tensorcore_gaps.append("No tensorcore latency/throughput probe rows or artifact yet")
    if not tensorcore_artifacts.get("feature_matrix"):
        tensorcore_gaps.append("No tensorcore feature matrix artifact yet")
    first_slice_missing = []
    for precision, label in [("bf16", "BF16"), ("tf32", "TF32"), ("int8", "INT8"), ("fp8", "FP8")]:
        if not any(tensorcore_precision(row) == precision for row in tensorcore_all_feature_rows):
            first_slice_missing.append(label)
    if first_slice_missing:
        tensorcore_gaps.append(f"{'/'.join(first_slice_missing)} tensorcore compile/runtime/SASS status is pending")
    fp8_api_unavailable = any(
        tensorcore_precision(row) == "fp8" and row.get("status") == "api_unavailable"
        for row in tensorcore_feature_rows
    )
    if fp8_api_unavailable and not tensorcore_fp8_cutlass_rows:
        tensorcore_gaps.append(
            "FP8 WMMA API path is unavailable in this bounded probe; platform-level FP8 Tensor Core performance needs CUTLASS/native/Transformer Engine coverage"
        )
    if not tensorcore_cutlass_rows:
        tensorcore_gaps.append("CUTLASS profiler status coverage is pending")
    tensorcore_blackwell_precisions = {
        cutlass_blackwell_precision(row) for row in tensorcore_blackwell_cutlass_rows
    }
    tensorcore_narrow_missing = [
        label
        for precision, label in [
            ("fp6", "FP6"),
            ("fp4", "FP4"),
            ("mx", "MX"),
            ("sparse", "sparse"),
        ]
        if precision not in tensorcore_blackwell_precisions
    ]
    if tensorcore_narrow_missing:
        tensorcore_gaps.append(
            f"{'/'.join(tensorcore_narrow_missing)} tensorcore coverage is pending"
        )
    if tensorcore_cutlass_rows and not any(
        row.get("status") in {"supported", "measured", "available_probe"} for row in tensorcore_cutlass_rows
    ):
        tensorcore_gaps.append("CUTLASS profiler performance sweep remains pending because profiler is unavailable or not run")
    tensorcore_has_core = bool(
        tensorcore_rows
        or tensorcore_feature_rows
        or tensorcore_cutlass_rows
        or tensorcore_artifacts
        or suite_status.get("tensorcore") == "implemented_slice"
    )

    power_phases = {row.get("phase") for row in power_rows}
    active_sm_rows = [
        row for row in power_active_sm_rows if row.get("method") == "active_sm_scaling"
    ]
    workload_power_rows = [
        row for row in power_active_sm_rows if row.get("method") == "workload_class_probe"
    ]
    active_sm_points = {
        str(row.get("active_sm_count"))
        for row in active_sm_rows
        if row.get("active_sm_count") not in (None, "")
    }
    workload_power_classes = {
        str(row.get("workload_class"))
        for row in workload_power_rows
        if row.get("workload_class")
    }
    required_power_workloads = {"alu", "sfu", "ldst", "shared", "tensor", "mixed"}
    has_active_sm_scaling = len(active_sm_rows) >= 2 and len(active_sm_points) >= 2
    has_workload_class_power = required_power_workloads.issubset(workload_power_classes)
    measured_rail_rows = [row for row in power_rail_rows if row.get("status") == "measured"]
    unavailable_rail_rows = [row for row in power_rail_rows if row.get("status") == "unavailable"]
    has_rail_aggregation = bool(power_artifacts.get("rail_aggregation")) and bool(power_rail_rows)
    has_empirical_model = (
        bool(power_artifacts.get("empirical_model"))
        and power_empirical_model.get("status") == "fit"
    )
    power_evidence = []
    if power_rows:
        power_evidence.append(f"{len(power_rows)} power phase rows recorded")
    for phase in ["idle_baseline", "load_probe", "cooldown"]:
        if phase in power_phases:
            power_evidence.append(f"{phase} window recorded")
    if power_artifacts.get("power_model"):
        power_evidence.append("power_model.csv generated")
    if power_artifacts.get("thermal_guard_log"):
        power_evidence.append("thermal guard log generated")
    if thermal_guard_events:
        invalid = sum(1 for event in thermal_guard_events if event.get("valid") is False)
        power_evidence.append(f"{len(thermal_guard_events)} thermal guard events recorded, {invalid} invalid")
    if thermal_guard_summary:
        power_evidence.append(
            "thermal guard summary recorded "
            f"(enforced={thermal_guard_summary.get('enforced')}, "
            f"valid={thermal_guard_summary.get('valid')}, "
            f"stopped_early={thermal_guard_summary.get('stopped_early')})"
        )
    if active_sm_rows:
        power_evidence.append(
            f"{len(active_sm_rows)} active-SM scaling rows recorded across {len(active_sm_points)} active-SM counts"
        )
    if workload_power_rows:
        power_evidence.append(
            f"{len(workload_power_rows)} workload-class power rows recorded across {len(workload_power_classes)} classes"
        )
    if power_artifacts.get("active_sm_scaling"):
        power_evidence.append("power_active_sm_scaling.csv generated")
    if power_artifacts.get("workload_classes"):
        power_evidence.append("power_workload_classes.csv generated")
    if power_artifacts.get("rail_aggregation"):
        power_evidence.append("power_rail_aggregation.csv generated")
    if power_rail_rows:
        if measured_rail_rows:
            power_evidence.append(
                f"{len(power_rail_rows)} rail aggregation rows recorded, {len(measured_rail_rows)} measured"
            )
        elif unavailable_rail_rows:
            power_evidence.append("rail aggregation recorded explicit hwmon unavailable rows")
    if power_artifacts.get("empirical_model"):
        power_evidence.append("power_empirical_model.json generated")
    if has_empirical_model:
        power_evidence.append(
            f"empirical power model fit from {power_empirical_model.get('fit_rows', 0)} rows"
        )
    if not power_evidence:
        power_evidence = ["tegrastats sample captured in smoke manifests"]
    power_gaps = []
    if not {"idle_baseline", "load_probe", "cooldown"}.issubset(power_phases):
        power_gaps.append("Idle/load/cooldown windows are pending")
    if not power_artifacts.get("power_model"):
        power_gaps.append("power_model.csv artifact is pending")
    if not power_artifacts.get("thermal_guard_log"):
        power_gaps.append("thermal_guard_log.jsonl artifact is pending")
    if not power_artifacts.get("active_sm_scaling"):
        power_gaps.append("power_active_sm_scaling.csv artifact is pending")
    if not power_artifacts.get("workload_classes"):
        power_gaps.append("power_workload_classes.csv artifact is pending")
    if not has_rail_aggregation:
        power_gaps.append("Full rail aggregation is pending")
    if not has_active_sm_scaling:
        power_gaps.append("Active-SM scaling and empirical model fitting are pending")
    elif not has_empirical_model:
        power_gaps.append("Empirical model fitting remains pending after active-SM scaling rows")
    if not has_workload_class_power:
        power_gaps.append("Broader ALU/SFU/LDST/shared/tensor/mixed workload power rows are pending")
    power_has_core = bool(
        power_rows
        or power_artifacts
        or power_active_sm_rows
        or power_rail_rows
        or power_empirical_model
        or thermal_guard_events
        or suite_status.get("power") == "implemented_probe_slice"
    )

    measured_instruction_rows = [
        row for row in instruction_matrix_status if row.get("status") == "measured"
    ]
    compile_supported_instruction_rows = [
        row for row in instruction_matrix_status if row.get("status") == "compile_supported"
    ]
    runtime_supported_instruction_rows = [
        row for row in instruction_matrix_status if row.get("status") == "runtime_supported"
    ]
    unsupported_instruction_rows = [
        row for row in instruction_matrix_status if row.get("status") == "unsupported"
    ]
    pending_instruction_rows = [
        row
        for row in instruction_matrix_status
        if row.get("status") not in {"measured", "compile_supported", "runtime_supported", "unsupported"}
    ]
    actionable_runtime_instruction_rows = [
        row for row in runtime_supported_instruction_rows if has_actionable_opcode_evidence(row)
    ]
    residual_runtime_instruction_rows = [
        row for row in runtime_supported_instruction_rows if not has_actionable_opcode_evidence(row)
    ]
    latency_has_actionable_next_step = True
    if instruction_matrix_status and not pending_instruction_rows:
        if actionable_runtime_instruction_rows:
            full_latency_gaps = [
                "Compile/runtime probe coverage now exists for every instruction status row",
                f"{len(actionable_runtime_instruction_rows)} runtime-supported instruction forms have opcode evidence but lack measured latency/throughput kernels",
            ]
            full_latency_next_steps = [
                "Promote selected runtime-supported instruction forms into measured latency/throughput benchmarks where SASS is controllable"
            ]
            next_latency_reason = (
                "All instruction status rows now have measured or runtime probe evidence; the latency suite "
                "should next convert runtime-supported forms with opcode evidence into measured latency/throughput cases."
            )
            next_latency_first_slice = (
                "Add measured latency/throughput kernels for selected runtime-supported integer, FP, SFU, "
                "control, warp, conversion, and pack forms."
            )
        elif residual_runtime_instruction_rows:
            full_latency_gaps = [
                "Compile/runtime probe coverage now exists for every instruction status row",
                "Residual runtime-supported-only forms currently lack observed native SASS opcode evidence "
                f"or lower through helper/software paths: {instruction_names(residual_runtime_instruction_rows)}",
            ]
            full_latency_next_steps = [
                "Keep residual latency rows as support evidence until a native opcode or architecture-specific measurement method is available",
                "Avoid promoting software-lowered helper sequences as measured latency/throughput kernels",
            ]
            next_latency_reason = (
                "latency residual rows have runtime probe evidence but no observed native opcode evidence; "
                "revisit them only when a native opcode or architecture-specific timing method is found."
            )
            residual_label = instruction_names(residual_runtime_instruction_rows)
            next_latency_first_slice = (
                f"Revisit residual rows ({residual_label}) only if a native opcode or "
                "architecture-specific timing method is found."
            )
            latency_has_actionable_next_step = False
        else:
            full_latency_gaps = []
            full_latency_next_steps = [
                "Keep instruction status rows synchronized when new architecture-specific forms are added"
            ]
            next_latency_reason = "The latency matrix has no pending or residual runtime-supported rows."
            next_latency_first_slice = "Maintain latency coverage while expanding other measured suites."
            latency_has_actionable_next_step = False
    else:
        full_latency_gaps = [
            "Compile/runtime probes are still pending for "
            f"{len(pending_instruction_rows)} instruction status rows",
            "Many integer, FP, SFU, control, warp, conversion, and pack instructions remain unmeasured",
        ]
        full_latency_next_steps = [
            "Expand compile/runtime probes for pending instruction forms and convert failed probes to explicit unsupported rows"
        ]
        next_latency_reason = (
            "The instruction status matrix records the full checklist, but most rows still need "
            "compile/runtime probes before conclusions."
        )
        next_latency_first_slice = (
            "Turn pending instruction status rows into measured or unsupported rows for additional integer, "
            "FP, SFU, control, warp, conversion, and pack forms."
        )
    evidence_run = rel(root, manifest_path) if manifest_path else "no manifest"
    async_supported_rows = [
        row
        for row in async_feature_probes
        if row.get("status") in {"compile_supported", "runtime_supported"}
    ]
    async_runtime_rows = [
        row for row in async_feature_probes if row.get("runtime_status") == "runtime_supported"
    ]
    async_copy_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster"
        and row.get("method") in {"cp_async_latency", "cp_async_throughput", "cp_async_inflight_depth"}
    ]
    async_mbarrier_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "mbarrier_latency"
    ]
    if not async_mbarrier_rows:
        async_mbarrier_rows = [
            row for row in async_mbarrier_cluster_raw_rows if row.get("method") == "mbarrier_latency"
        ]
    async_cluster_rows = [
        row
        for row in async_mbarrier_cluster_raw_rows
        if row.get("method") == "cluster_launch_overhead"
    ]
    if not async_cluster_rows:
        async_cluster_rows = [
            row
            for row in benchmarks
            if row.get("suite") == "async_copy_tma_cluster"
            and row.get("method") == "cluster_launch_overhead"
        ]
    async_dsmem_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "dsmem_remote_access"
    ]
    if not async_dsmem_rows:
        async_dsmem_rows = async_dsmem_raw_rows
    async_dsmem_supported_rows = [
        row for row in async_dsmem_rows if row.get("status", "supported") != "unavailable"
    ]
    async_tma_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "tma_bandwidth"
    ]
    if not async_tma_rows:
        async_tma_rows = async_tma_raw_rows
    async_tma_supported_rows = [
        row for row in async_tma_rows if row.get("status", "supported") != "unavailable"
    ]
    has_mbarrier_cluster_artifact = bool(async_artifacts.get("mbarrier_cluster"))
    async_unsupported_rows = [
        row
        for row in async_feature_probes
        if row.get("status") in {"unsupported", "compile_probe_unavailable"}
    ]
    async_has_core = bool(
        async_feature_probes
        or async_copy_rows
        or async_mbarrier_rows
        or async_cluster_rows
        or async_dsmem_rows
        or async_tma_rows
        or async_artifacts
        or suite_status.get("async_copy_tma_cluster") == "implemented_probe_slice"
        or suite_status.get("async_copy_tma_cluster") == "implemented_slice"
    )
    async_evidence = []
    if async_feature_probes:
        async_evidence.append(f"{len(async_feature_probes)} async feature compile/runtime probe rows recorded")
        async_evidence.append(f"{len(async_supported_rows)} async features compile/runtime-supported")
        async_evidence.append(f"{len(async_runtime_rows)} async features runtime-supported")
        async_evidence.append(f"{len(async_unsupported_rows)} async features unsupported or unavailable")
    if async_copy_rows:
        async_evidence.append(f"{len(async_copy_rows)} async copy measured rows recorded")
    if async_mbarrier_rows:
        async_evidence.append(f"{count_label(len(async_mbarrier_rows), 'mbarrier measured row')} recorded")
    if async_cluster_rows:
        async_evidence.append(
            f"{count_label(len(async_cluster_rows), 'cluster launch overhead row')} recorded"
        )
    if async_dsmem_supported_rows:
        async_evidence.append(
            f"{count_label(len(async_dsmem_supported_rows), 'DSMEM remote access row')} recorded"
        )
    if async_tma_supported_rows:
        async_evidence.append(
            f"{count_label(len(async_tma_supported_rows), 'TMA bandwidth row')} recorded"
        )
    if async_artifacts.get("feature_matrix"):
        async_evidence.append("async_tma_cluster feature matrix generated")
    if async_artifacts.get("raw"):
        async_evidence.append("async_tma_cluster raw probe JSON generated")
    if async_artifacts.get("copy_sweep"):
        async_evidence.append("async_copy_sweep.csv generated")
    if has_mbarrier_cluster_artifact:
        async_evidence.append("async_mbarrier_cluster.csv generated")
    if async_artifacts.get("dsmem_remote"):
        async_evidence.append("async_dsmem_remote.csv generated")
    if async_artifacts.get("tma_bandwidth"):
        async_evidence.append("async_tma_bandwidth.csv generated")
    if not async_evidence:
        async_evidence = ["Suite scaffold declares planned outputs"]
    async_gaps = []
    if not async_has_core:
        async_gaps.append("No compile-only or runtime probes yet")
    else:
        if not async_copy_rows and not async_artifacts.get("copy_sweep"):
            async_gaps.append("Async-copy latency/throughput and in-flight depth sweeps are pending")
        if not (async_mbarrier_rows and async_cluster_rows) and not has_mbarrier_cluster_artifact:
            async_gaps.append(
                "mbarrier latency, cluster launch overhead, DSMEM remote access, and TMA bandwidth measurements are pending"
            )
        elif not async_dsmem_supported_rows:
            async_gaps.append("DSMEM remote access and TMA bandwidth measurements are pending")
        elif not async_tma_supported_rows:
            async_gaps.append("TMA bandwidth measurements are pending")

    workload_gemm_rows = [row for row in workload_rows if row.get("method") == "cublas_gemm"]
    workload_attention_rows = [
        row for row in workload_rows if row.get("method") == "attention_component"
    ]
    workload_full_attention_rows = [
        row for row in workload_rows if row.get("method") == "attention_full"
    ]
    workload_gemm_precisions = {
        str(row.get("precision"))
        for row in workload_gemm_rows
        if row.get("precision")
    }
    workload_gemm_shapes = {
        (row.get("m"), row.get("n"), row.get("k"))
        for row in workload_gemm_rows
        if row.get("m") and row.get("n") and row.get("k")
    }
    workload_full_attention_shapes = {
        (row.get("sequence_length"), row.get("head_dim"))
        for row in workload_full_attention_rows
        if row.get("sequence_length") and row.get("head_dim")
    }
    workload_has_gemm_sweep = len(workload_gemm_precisions) > 1 and len(workload_gemm_shapes) > 1
    workload_has_full_attention_sweep = (
        bool(workload_full_attention_rows) and len(workload_full_attention_shapes) > 1
    )
    workload_has_core = bool(
        workload_rows
        or workload_artifacts
        or suite_status.get("workload_gemm_attention") == "implemented_slice"
    )
    workload_evidence = []
    if workload_rows:
        workload_evidence.append(f"{len(workload_rows)} workload rows recorded")
    if workload_gemm_rows:
        workload_evidence.append(f"{len(workload_gemm_rows)} cuBLAS GEMM baseline rows recorded")
    if workload_attention_rows:
        workload_evidence.append(f"{len(workload_attention_rows)} attention component rows recorded")
    if workload_has_gemm_sweep:
        workload_evidence.append(
            f"GEMM precision/shape sweep covers {len(workload_gemm_precisions)} precisions and {len(workload_gemm_shapes)} shapes"
        )
    if workload_full_attention_rows:
        workload_evidence.append(f"{len(workload_full_attention_rows)} full attention kernel rows recorded")
    if workload_has_full_attention_sweep:
        workload_evidence.append(
            f"Full attention kernel sweep covers {len(workload_full_attention_shapes)} sequence/head shapes"
        )
    if workload_artifacts.get("gemm_baselines"):
        workload_evidence.append("cuBLAS GEMM baseline artifact generated")
    if workload_artifacts.get("attention_component_breakdown"):
        workload_evidence.append("attention component breakdown artifact generated")
    if workload_artifacts.get("attention_full_kernels"):
        workload_evidence.append("full attention kernel artifact generated")
    if workload_artifacts.get("raw"):
        workload_evidence.append("workload raw JSONL artifact declared")
    if not workload_evidence:
        workload_evidence = ["Suite scaffold declares planned outputs"]
    workload_gaps = []
    if not workload_gemm_rows and not workload_artifacts.get("gemm_baselines"):
        workload_gaps.append("No cuBLAS/CUTLASS GEMM baseline or artifact yet")
    elif not workload_has_gemm_sweep:
        workload_gaps.append("CUTLASS profiler and broader GEMM precision/shape sweeps are pending")
    if not workload_attention_rows and not workload_artifacts.get("attention_component_breakdown"):
        workload_gaps.append("No attention component timings or artifact yet")
    if not workload_full_attention_rows and not workload_artifacts.get("attention_full_kernels"):
        workload_gaps.append("Full attention kernels and broader sequence/head-size sweeps are pending")
    elif not workload_has_full_attention_sweep:
        workload_gaps.append("Broader sequence/head-size sweeps are pending")

    next_measured_suite = {
        "suite": "latency",
        "reason": next_latency_reason,
        "first_slice": next_latency_first_slice,
    }
    if not latency_has_actionable_next_step:
        if async_has_core and async_gaps:
            async_first_slice = (
                "Add bounded cp.async latency/throughput and in-flight-depth sweeps, then mbarrier "
                "latency and DSMEM/TMA measurements."
            )
            if async_copy_rows or async_artifacts.get("copy_sweep"):
                async_first_slice = (
                    "Add bounded mbarrier latency, cluster launch overhead, DSMEM remote-access, "
                    "and valid TMA bandwidth measurements."
                )
            if (
                (async_mbarrier_rows and async_cluster_rows)
                or has_mbarrier_cluster_artifact
            ):
                async_first_slice = (
                    "Add bounded DSMEM remote-access and valid TMA bandwidth measurements."
                )
            if async_dsmem_supported_rows:
                async_first_slice = "Add valid TMA bandwidth measurements."
            if async_tma_supported_rows:
                async_first_slice = "Add broader async/TMA shape and multicast coverage."
            next_measured_suite = {
                "suite": "async_copy_tma_cluster",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, async/TMA/cluster "
                    "has feature-probe evidence but measured sweeps are still pending."
                ),
                "first_slice": async_first_slice,
            }
        elif tensorcore_has_core and tensorcore_gaps:
            tensorcore_narrow_slice = "/".join(tensorcore_narrow_missing)
            tensorcore_first_slice = (
                "Add BF16/TF32/INT8/FP8 compile/runtime/SASS rows and bounded CUTLASS profiler coverage."
                if first_slice_missing or not tensorcore_cutlass_rows
                else (
                    "Add FP8 CUTLASS/native/Transformer Engine performance coverage plus FP6/FP4/MX/sparse tensorcore probes."
                    if fp8_api_unavailable and not tensorcore_fp8_cutlass_rows
                    else (
                        f"Add {tensorcore_narrow_slice} tensorcore probes and actual CUTLASS profiler performance sweeps when available."
                        if tensorcore_narrow_slice
                        else "Add broader tensorcore/CUTLASS shape and workload sweeps."
                    )
                )
            )
            next_measured_suite = {
                "suite": "tensorcore",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, low-precision "
                    "tensorcore and CUTLASS coverage remains a broad measured gap."
                ),
                "first_slice": tensorcore_first_slice,
            }
        elif workload_has_core and workload_gaps:
            next_measured_suite = {
                "suite": "workload_gemm_attention",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, workload GEMM and "
                    "attention coverage remains bounded to the first slice."
                ),
                "first_slice": "Add broader GEMM precision/shape sweeps and full attention kernel rows.",
            }
        elif power_has_core and power_gaps:
            power_first_slice = (
                "Add active-SM scaling and workload-class power rows with thermal guard evidence."
            )
            if has_active_sm_scaling and has_workload_class_power:
                power_first_slice = (
                    "Add full rail aggregation and fit an empirical power model from measured "
                    "active-SM and workload-class rows."
                )
            next_measured_suite = {
                "suite": "power",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, the power model "
                    "still needs broader measured rail and empirical-model coverage."
                ),
                "first_slice": power_first_slice,
            }
        elif issue_has_core and issue_gaps:
            next_measured_suite = {
                "suite": "issue_pipeline",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, issue-pipeline "
                    "scheduler artifacts still have pending measured gaps."
                ),
                "first_slice": "Fill missing co-issue, active-warp, and subcore-model artifacts.",
            }
        elif memory_has_core and memory_gaps:
            next_measured_suite = {
                "suite": "memory",
                "reason": (
                    "Because latency residual rows lack observed native opcode evidence, memory hierarchy "
                    "artifacts still have pending measured gaps."
                ),
                "first_slice": "Fill the remaining memory hierarchy artifact gaps with bounded safe sweeps.",
            }

    scaffold_missing = [path for path in required_scaffold_paths() if not exists(root, path)]
    timing_gaps = [
        "Only smoke cases are measured; full generated case matrix is pending",
    ]
    if not thermal_guard_summary.get("enforced"):
        timing_gaps.append(
            "Thermal throttling invalidation is documented but not enforced in runner logic"
        )
    sass_validation_evidence = [
        f"{len(opcode_present)} rows have opcode evidence",
        f"{len(strict_sass)} rows have strict SASS count matches",
        "data/processed/sass_manifest.json exists",
    ]
    if sass_control_rows:
        sass_validation_evidence.append(
            f"{len(sass_control_rows)} rows include SASS control/scheduling raw words"
        )
    if sass_helper_rows:
        sass_validation_evidence.append(f"{len(sass_helper_rows)} rows include helper opcode summaries")
    sass_validation_gaps = ["Looped smoke payloads do not strict-match most expected instruction counts"]
    if not sass_control_rows:
        sass_validation_gaps.append("Control-code/scheduling fields are not parsed from disassembler output")
    if not sass_helper_rows:
        sass_validation_gaps.append("Unexpected helper instruction filtering is limited")
    items = [
        item(
            "repo_scaffold",
            "Requested repository structure exists",
            "complete" if not scaffold_missing else "partial",
            evidence=[f"{len(required_scaffold_paths()) - len(scaffold_missing)} scaffold paths present"],
            gaps=scaffold_missing,
        ),
        item(
            "docker_environment",
            "Docker and NVIDIA runtime organization",
            "complete"
            if text_contains(root, "Dockerfile", "nvcr.io/nvidia/cuda:13.0.0-devel-ubuntu24.04")
            and text_contains(root, "scripts/host_setup_docker.sh", "nvidia-ctk runtime configure")
            and text_contains(root, "docker/run_bench.sh", "--runtime nvidia")
            else "partial",
            evidence=["Dockerfile and Jetson runtime runner scripts are present"],
            gaps=[],
        ),
        item(
            "host_perf_safety",
            "Host performance-mode scripts and safety gates",
            "complete"
            if text_contains(root, "scripts/host_prepare_perf_mode.sh", "jetson_clocks --store", "reboot")
            and text_contains(root, "README.md", "MAXN", "SASS patching")
            else "partial",
            evidence=["host_prepare_perf_mode.sh records state and avoids automatic reboot"],
            gaps=[],
        ),
        item(
            "device_query_environment",
            "Device query and environment capture",
            "partial"
            if benchmarks or exists(root, "src/00_device_query/device_query.cu")
            else "missing",
            evidence=[
                f"{evidence_run} reports device {manifest.get('device', {}).get('name', 'unknown')}",
                "toolchain.json captured nvcc/ptxas/cuobjdump/nvdisasm/nvidia-smi",
            ]
            + ([f"ldd captured for {len(ldd_available)} key binaries"] if ldd_available else [])
            + (
                [
                    "CUDA samples deviceQuery raw stdout captured "
                    f"({cuda_samples_device_query.get('stdout_artifact', 'artifact path missing')})"
                ]
                if cuda_samples_device_query.get("available")
                else []
            ),
            gaps=(
                []
                if cuda_samples_device_query.get("available")
                else ["CUDA samples deviceQuery raw stdout was not found on this host"]
            )
            + ([] if ldd_available else ["ldd output for key binaries is not yet captured in manifests"]),
        ),
        item(
            "cmake_codegen",
            "Explicit CUDA architecture probing and build artifact retention",
            (
                "complete"
                if arch_probes.get("sm_110", {}).get("supported")
                and arch_probes.get("sm_110a", {}).get("supported")
                and "compute_110" in arch_probes
                and "compute_110a" in arch_probes
                and compile_artifacts_complete
                else "partial"
                if arch_probes.get("sm_110", {}).get("supported")
                and arch_probes.get("sm_110a", {}).get("supported")
                else "missing"
            ),
            evidence=[
                "sm_110 and sm_110a probes are recorded in manifests",
            ]
            + (
                ["compute_110 and compute_110a compile-only probes are recorded in manifests"]
                if "compute_110" in arch_probes and "compute_110a" in arch_probes
                else []
            )
            + ["CMake uses --keep-dir build/keep/<target>"]
            + (
                [
                    f"{complete_compile_artifact_targets}/{compile_artifact_targets} complete compile artifact targets recorded"
                ]
                if compile_artifact_targets
                else []
            ),
            gaps=(
                []
                if "compute_110" in arch_probes and "compute_110a" in arch_probes
                else ["compute_110 and compute_110a compile-only probes are not separately recorded"]
            )
            + (
                []
                if compile_artifacts_complete
                else ["compile artifact retention is smoke-target scoped, not every planned case"]
            ),
        ),
        item(
            "timing_statistics",
            "clock64 timing, raw cycles, and non-mean summaries",
            "partial" if benchmarks else "missing",
            evidence=[
                f"{len(benchmarks)} benchmark summary rows in {evidence_run}",
                "summaries include min, median, p05/p95, stdev, and outlier_count",
            ],
            gaps=timing_gaps,
        ),
        item(
            "sass_validation",
            "SASS extraction and strict validation linkage",
            "partial" if opcode_present else "missing",
            evidence=sass_validation_evidence,
            gaps=sass_validation_gaps,
        ),
        item(
            "full_latency_throughput",
            "Instruction latency and throughput matrix",
            "partial" if latency_rows or throughput_rows or suite_status.get("latency") == "implemented_slice" else "missing",
            evidence=[
                f"{len(latency_rows)} dependent-chain latency rows exist",
                f"{len(throughput_rows)} {throughput_opcode_label} ILP throughput rows exist",
                f"{len(instruction_compile_probes)} instruction compile probe rows recorded",
                f"{len(instruction_matrix_status)} instruction matrix status rows recorded",
                f"{len(measured_instruction_rows)} instruction status rows are measured",
                f"{len(compile_supported_instruction_rows)} instruction status rows are compile-supported only",
                f"{len(runtime_supported_instruction_rows)} instruction status rows are runtime-supported only",
                f"{len(unsupported_instruction_rows)} instruction status rows are unsupported by compile probe",
            ],
            gaps=full_latency_gaps,
            next_steps=full_latency_next_steps,
        ),
        item(
            "issue_pipeline_scheduler",
            "Issue pipeline, co-issue, and scheduler/subcore model",
            "partial" if issue_has_core else "missing",
            evidence=issue_evidence,
            gaps=issue_gaps,
        ),
        item(
            "memory_hierarchy",
            "Global/L2/DRAM and shared/L1 hierarchy sweeps",
            "partial" if memory_has_core else "missing",
            evidence=memory_evidence,
            gaps=memory_gaps,
        ),
        item(
            "async_tma_cluster",
            "Async copy, TMA, cluster, and DSMEM probes",
            "partial" if async_has_core else "missing",
            evidence=async_evidence,
            gaps=async_gaps,
        ),
        item(
            "tensorcore_low_precision",
            "Tensor core and low-precision coverage",
            "partial" if tensorcore_has_core else "missing",
            evidence=tensorcore_evidence,
            gaps=tensorcore_gaps,
        ),
        item(
            "power_thermal_model",
            "Power, thermal, and frequency model",
            "partial" if power_has_core or exists(root, "scripts/host_tegrastats_logger.sh") else "missing",
            evidence=power_evidence,
            gaps=power_gaps,
        ),
        item(
            "workload_gemm_attention",
            "Application-level GEMM and attention component microbenchmarks",
            "partial" if workload_has_core else "missing",
            evidence=workload_evidence,
            gaps=workload_gaps,
        ),
        item(
            "report_generation",
            "Markdown, JSON parameter, and static web reports",
            "complete"
            if exists(root, "reports/thor_sm110_report.md")
            and exists(root, "reports/thor_sm110_params.json")
            and exists(root, "docs/index.html")
            else "partial",
            evidence=["reports/ and docs/ artifacts are generated from the latest scaffold manifest"],
            gaps=[],
        ),
        item(
            "run_entrypoints",
            "run_all entrypoints for requested suites and options",
            "partial" if suite_scaffold else "missing",
            evidence=["run_all supports quick, latency, issue_pipeline, async_copy_tma_cluster, workload_gemm_attention, memory, tensorcore, power, all, sm_110, sm_110a, reps, output"],
            gaps=["Full power modeling, broader tensorcore/CUTLASS, memory, async, and workload sweeps remain partial beyond bounded slices"],
        ),
        item(
            "readme_quality_gates",
            "README usage, risks, and data-interpretation gates",
            "complete"
            if text_contains(
                root,
                "README.md",
                "Install Docker Runtime",
                "Run Quick Suite",
                "Run Larger Suites",
                "Restore Clocks",
                "Known Risks",
                "Data Interpretation Principles",
            )
            else "partial",
            evidence=["README covers Docker, performance mode, quick/full suites, restore, report, risks, and interpretation"],
            gaps=[],
        ),
        item(
            "unsafe_experiment_quarantine",
            "Unsafe SASS/control-code experiment quarantine",
            "complete"
            if text_contains(root, "README.md", "SASS patching") and not list((root / "unsafe").glob("*"))
            else "partial",
            evidence=["No unsafe SASS patching experiments are present or enabled"],
            gaps=["If unsafe experiments are added later, require explicit opt-in, timeout, small inputs, and correctness checks"],
        ),
    ]

    summary = {name: 0 for name in ["complete", "partial", "missing", "deferred"]}
    for row in items:
        summary[row["status"]] = summary.get(row["status"], 0) + 1
    summary["total"] = len(items)

    return {
        "created_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "objective": OBJECTIVE,
        "latest_manifest": evidence_run,
        "summary": summary,
        "items": items,
        "safety_gates": [
            "no_power_ocp_thermal_bypass",
            "no_automatic_reboot",
            "maxn_requires_explicit_user_request",
            "unsafe_sass_requires_quarantine_and_explicit_opt_in",
            "no_publish_without_confirmation",
        ],
        "next_measured_suite": {
            "suite": next_measured_suite["suite"],
            "reason": next_measured_suite["reason"],
            "first_slice": next_measured_suite["first_slice"],
        },
        "completion": {
            "achieved": False,
            "reason": "Scaffold, smoke evidence, SASS/web reports, latency/issue/async slices, and workload GEMM/attention slice are present, but most full research suites remain partial.",
        },
    }


def markdown_report(audit):
    lines = [
        "# Requirement Audit",
        "",
        f"- Created: `{audit['created_at']}`",
        f"- Objective: `{audit['objective']}`",
        f"- Latest manifest: `{audit['latest_manifest']}`",
        f"- Completion achieved: `{audit['completion']['achieved']}`",
        f"- Completion note: {audit['completion']['reason']}",
        "",
        "## Summary",
        "",
        "| Status | Count |",
        "|---|---:|",
    ]
    for status in ["complete", "partial", "missing", "deferred", "total"]:
        lines.append(f"| {status} | {audit['summary'].get(status, 0)} |")

    lines.extend(
        [
            "",
            "## Next Measured Suite",
            "",
            f"- next measured suite: `{audit['next_measured_suite']['suite']}`",
            f"- reason: {audit['next_measured_suite']['reason']}",
            f"- first slice: {audit['next_measured_suite']['first_slice']}",
            "",
            "## Safety Gates",
            "",
        ]
    )
    lines.extend(f"- `{gate}`" for gate in audit["safety_gates"])
    lines.extend(
        [
            "",
            "## Requirement Items",
            "",
            "| ID | Status | Evidence | Gaps | Next Steps |",
            "|---|---|---|---|---|",
        ]
    )
    for row in audit["items"]:
        evidence = "<br>".join(row["evidence"]) if row["evidence"] else "none"
        gaps = "<br>".join(row["gaps"]) if row["gaps"] else "none"
        next_steps = "<br>".join(row["next_steps"]) if row["next_steps"] else "none"
        lines.append(f"| {row['id']} | {row['status']} | {evidence} | {gaps} | {next_steps} |")
    lines.append("")
    return "\n".join(lines)


def write_audit(root, json_path, markdown_path):
    audit = audit_repository(root)
    json_path = Path(json_path)
    markdown_path = Path(markdown_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(markdown_report(audit).rstrip() + "\n")
    return audit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--json", default="reports/requirement_audit.json")
    parser.add_argument("--markdown", default="reports/requirement_audit.md")
    args = parser.parse_args()

    audit = write_audit(Path(args.root), args.json, args.markdown)
    print(f"Wrote {args.json}")
    print(f"Wrote {args.markdown}")
    print(f"next_measured_suite={audit['next_measured_suite']['suite']}")


if __name__ == "__main__":
    main()
