#!/usr/bin/env python3
import argparse
import csv
import datetime as dt
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tools"))

from instruction_matrix_status import (  # noqa: E402
    STATUS_RAW_NAME,
    build_instruction_matrix_status,
    write_instruction_matrix_status,
)
from instruction_compile_probes import (  # noqa: E402
    RAW_NAME as COMPILE_PROBES_RAW_NAME,
    run_instruction_compile_probes,
    write_instruction_compile_probes,
)
from async_feature_probes import (  # noqa: E402
    FEATURE_MATRIX_NAME as ASYNC_FEATURE_MATRIX_NAME,
    RAW_NAME as ASYNC_PROBES_RAW_NAME,
    run_async_feature_probes,
    write_async_feature_matrix,
    write_async_feature_probes,
)
from parse_tegrastats import parse_line as parse_tegrastats_line  # noqa: E402
from make_report import build_report, write_web_report  # noqa: E402
from parse_sass import extract_kernel_entries, validate_payload  # noqa: E402
from summarize_results import percentile, summarize_records  # noqa: E402


WORKLOAD_RAW_NAME = "workload_gemm_attention.jsonl"
CUDA_SAMPLES_DEVICE_QUERY_STDOUT = "cuda_samples_deviceQuery_stdout.txt"
CUDA_SAMPLES_DEVICE_QUERY_LOG = "cuda_samples_deviceQuery.log"
POWER_MODEL_NAME = "power_model.csv"
THERMAL_GUARD_NAME = "thermal_guard_log.jsonl"
POWER_ACTIVE_SM_NAME = "power_active_sm_scaling.csv"
POWER_WORKLOAD_CLASSES_NAME = "power_workload_classes.csv"
POWER_RAIL_AGGREGATION_NAME = "power_rail_aggregation.csv"
POWER_EMPIRICAL_MODEL_NAME = "power_empirical_model.json"
MEMORY_PMU_CSV_NAME = "memory_pmu_perf.csv"
MEMORY_PMU_RAW_NAME = "memory_pmu_probe.json"
ASYNC_COPY_SWEEP_NAME = "async_copy_sweep.csv"
ASYNC_MBARRIER_CLUSTER_NAME = "async_mbarrier_cluster.csv"
ASYNC_DSMEM_REMOTE_NAME = "async_dsmem_remote.csv"
ASYNC_TMA_BANDWIDTH_NAME = "async_tma_bandwidth.csv"
TENSORCORE_FEATURE_MATRIX_NAME = "tensorcore_feature_matrix.md"
TENSORCORE_LATENCY_NAME = "tensorcore_latency_throughput.csv"
TENSORCORE_CUTLASS_NAME = "cutlass_profiler_best.csv"
COMPILE_ARTIFACTS_NAME = "compile_artifacts.json"
CUTLASS_PROFILER_KERNELS = [
    "cutlass_tensorop_s16816gemm_f16_256x128_32x3_nn_align8",
    "cutlass_tensorop_s16816gemm_bf16_256x128_32x3_nn_align8",
    "cutlass_tensorop_s1688gemm_tf32_256x128_16x3_nn_align4",
    "cutlass_tensorop_i16832gemm_s8_256x128_64x3_tn_align16",
]
CUTLASS_PROFILER_SHAPE = {"m": 256, "n": 128, "k": 64}
CUTLASS_BLACKWELL_EXAMPLES = {
    "fp8": {
        "env_var": "THOR_CUTLASS_FP8_EXAMPLE",
        "build_dirs": ["build-sm110a-ex70"],
        "example_dir": "70_blackwell_gemm",
        "binary": "70_blackwell_fp8_gemm",
        "source": "cutlass_example_70_blackwell_fp8_gemm",
        "precision": "fp8",
        "feature": "CUTLASS Blackwell FP8",
        "arch": "sm_110a",
        "log_stem": "blackwell_fp8_example",
        "sass_opcode": "UTCQMMA",
        "args": [
            "--m=512",
            "--n=512",
            "--k=512",
            "--iterations=10",
            "--save_aux=false",
            "--save_amax=false",
        ],
        "notes": "CUTLASS example 70 Blackwell FP8 E4M3 GEMM",
    },
    "nvfp4": {
        "env_var": "THOR_CUTLASS_NVFP4_EXAMPLE",
        "build_dirs": ["build-sm110a-ex72"],
        "example_dir": "72_blackwell_narrow_precision_gemm",
        "binary": "72a_blackwell_nvfp4_bf16_gemm",
        "source": "cutlass_example_72a_blackwell_nvfp4_bf16_gemm",
        "precision": "fp4",
        "feature": "CUTLASS Blackwell NVFP4",
        "arch": "sm_110a",
        "log_stem": "blackwell_nvfp4_example",
        "sass_opcode": "UTCOMMA",
        "args": ["--m=512", "--n=512", "--k=512", "--iterations=10"],
        "notes": "CUTLASS example 72a Blackwell NVFP4/BF16 block-scaled GEMM",
    },
    "mxfp8_mxfp4": {
        "env_var": "THOR_CUTLASS_MXFP8_MXFP4_EXAMPLE",
        "build_dirs": ["build-sm110a-ex72"],
        "example_dir": "72_blackwell_narrow_precision_gemm",
        "binary": "72c_blackwell_mixed_mxfp8_bf16_gemm",
        "source": "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm",
        "precision": "mx",
        "feature": "CUTLASS Blackwell MXFP8/MXFP4",
        "arch": "sm_110a",
        "log_stem": "blackwell_mxfp8_mxfp4_example",
        "sass_opcode": "UTCQMMA",
        "args": ["--m=512", "--n=512", "--k=512", "--iterations=10"],
        "notes": "CUTLASS example 72c Blackwell mixed MXFP8/MXFP4 block-scaled GEMM",
    },
    "nvfp4_sparse": {
        "env_var": "THOR_CUTLASS_NVFP4_SPARSE_EXAMPLE",
        "build_dirs": ["build-sm110a-ex84"],
        "example_dir": "84_blackwell_narrow_precision_sparse_gemm",
        "binary": "84a_blackwell_nvfp4_bf16_sparse_gemm",
        "source": "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm",
        "precision": "fp4",
        "feature": "CUTLASS Blackwell NVFP4 Sparse",
        "arch": "sm_110a",
        "log_stem": "blackwell_nvfp4_sparse_example",
        "sass_opcode": "UTCOMMA",
        "args": ["--m=512", "--n=512", "--k=512", "--iterations=10"],
        "notes": "CUTLASS example 84a Blackwell NVFP4/BF16 sparse block-scaled GEMM",
    },
    "mxfp8_mxfp6": {
        "env_var": "THOR_CUTLASS_MXFP8_MXFP6_EXAMPLE",
        "build_dirs": ["build-sm110a-ex72"],
        "example_dir": "72_blackwell_narrow_precision_gemm",
        "binary": "72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
        "source": "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm",
        "precision": "fp6",
        "feature": "CUTLASS-derived Blackwell MXFP8/MXFP6",
        "arch": "sm_110a",
        "log_stem": "blackwell_mxfp8_mxfp6_example",
        "sass_opcode": "UTCQMMA",
        "args": ["--m=512", "--n=512", "--k=512", "--iterations=10"],
        "notes": "CUTLASS-derived 72d Blackwell mixed MXFP8/MXFP6 block-scaled GEMM",
    },
}


QUICK_TARGETS = [
    "device_query",
    "timer_calibration",
    "instruction_latency",
    "shared_latency",
    "pointer_chase",
    "tensorcore_probe",
]

SUITE_REGISTRY = {
    "quick": {
        "status": "implemented_smoke",
        "source_dirs": [
            "src/00_device_query",
            "src/01_timer_calibration",
            "src/03_instruction_latency",
            "src/07_memory_global_l2_dram",
            "src/08_memory_shared_l1",
            "src/10_tensorcore",
        ],
        "targets": QUICK_TARGETS,
        "planned_outputs": ["manifest.json", "summary.json", "sass_manifest.json"],
        "notes": ["Runs the bounded smoke suite required to finish in minutes."],
    },
    "latency": {
        "status": "implemented_slice",
        "source_dirs": ["src/03_instruction_latency", "src/04_instruction_throughput"],
        "targets": ["device_query", "instruction_latency", "instruction_throughput"],
        "planned_outputs": [
            "instruction_latency_matrix.csv",
            "instruction_throughput_matrix.csv",
            COMPILE_PROBES_RAW_NAME,
            STATUS_RAW_NAME,
        ],
        "notes": [
            "Runs dependent-chain smoke latency plus generated IADD3/LOP3/FFMA/FADD/FMUL ILP throughput sweeps.",
            "Records compile-probe and status rows for required instruction forms that have no benchmark yet.",
        ],
    },
    "issue_pipeline": {
        "status": "implemented_slice",
        "source_dirs": ["src/05_issue_pipeline", "src/06_scheduler_warp"],
        "targets": ["device_query", "issue_pipeline"],
        "planned_outputs": [
            "pipeline_coissue_matrix.csv",
            "warp_scheduler_sweep.csv",
            "subcore_model.md",
        ],
        "notes": [
            "Runs a bounded issue-pipeline slice: single-op saturation, two co-issue pairs, and active-warp sweep."
        ],
    },
    "memory": {
        "status": "implemented_slice",
        "source_dirs": ["src/07_memory_global_l2_dram", "src/08_memory_shared_l1"],
        "targets": [
            "device_query",
            "pointer_chase",
            "shared_latency",
            "memory_bandwidth",
            "memory_cache_ops",
            "memory_uvm_coherence",
            "memory_capacity_probe",
        ],
        "planned_outputs": [
            "memory_hierarchy.csv",
            "shared_bank_conflicts.csv",
            "bandwidth_sweep.csv",
            "cache_operator_sweep.csv",
            "uvm_coherence_sweep.csv",
            MEMORY_PMU_CSV_NAME,
            MEMORY_PMU_RAW_NAME,
            "memory_capacity_sweep.csv",
        ],
        "notes": [
            "Runs a bounded memory slice: global pointer-chase size/stride sweep, shared-memory stride sweep, coalesced bandwidth rows, supported PTX cache-operator load hints, UVM/full-coherence access probes, host PMU/perf availability sampling, and conservative safe-capacity touch probes."
        ],
    },
    "async_copy_tma_cluster": {
        "status": "implemented_slice",
        "source_dirs": ["src/09_async_copy_tma_cluster"],
        "targets": [
            "device_query",
            "async_copy_sweep",
            "async_mbarrier_cluster",
            "async_dsmem_remote",
            "async_tma_bandwidth",
        ],
        "planned_outputs": [
            ASYNC_FEATURE_MATRIX_NAME,
            ASYNC_PROBES_RAW_NAME,
            ASYNC_COPY_SWEEP_NAME,
            ASYNC_MBARRIER_CLUSTER_NAME,
            ASYNC_DSMEM_REMOTE_NAME,
            ASYNC_TMA_BANDWIDTH_NAME,
        ],
        "notes": [
            "Runs generated compile/runtime feature probes plus bounded cp.async, mbarrier, cluster launch, DSMEM remote-access, and TMA bandwidth slices."
        ],
    },
    "tensorcore": {
        "status": "implemented_slice",
        "source_dirs": ["src/10_tensorcore"],
        "targets": ["device_query", "tensorcore_probe"],
        "planned_outputs": [
            "tensorcore_feature_matrix.md",
            "tensorcore_latency_throughput.csv",
            "cutlass_profiler_best.csv",
        ],
        "notes": [
            "Runs bounded WMMA compatibility probes plus CUTLASS profiler rows and a Blackwell TCGen05 FP8 GEMM path when available."
        ],
    },
    "power": {
        "status": "implemented_probe_slice",
        "source_dirs": ["src/12_power_model"],
        "targets": ["device_query", "power_active_sm"],
        "planned_outputs": [
            "power_model.csv",
            "thermal_guard_log.jsonl",
            "power_active_sm_scaling.csv",
            "power_workload_classes.csv",
            POWER_RAIL_AGGREGATION_NAME,
            POWER_EMPIRICAL_MODEL_NAME,
        ],
        "notes": [
            "Runs a bounded host-side power probe with tegrastats idle/load/cooldown windows, active-SM/workload-class rows, rail aggregation when exposed by sysfs, and an empirical power-model fit."
        ],
    },
    "workload_gemm_attention": {
        "status": "implemented_slice",
        "source_dirs": ["src/13_workload_gemm_attention"],
        "targets": ["device_query", "workload_gemm_attention"],
        "planned_outputs": [
            "gemm_baselines.csv",
            "attention_component_breakdown.csv",
            "attention_full_kernels.csv",
        ],
        "notes": [
            "Runs a bounded workload slice: cuBLAS GEMM precision/shape rows plus self-contained attention component and full-kernel timings."
        ],
    },
}

SUITE_CHOICES = list(SUITE_REGISTRY) + ["all"]

SASS_VALIDATION_RULES = {
    "timer_barrier_overhead": {
        "target": "timer_calibration",
        "kernel_fragment": "timer_calibration_kernel",
        "opcode": "S2R",
        "expected_count_field": "payload_instructions",
    },
    "iadd3_dep_chain": {
        "target": "instruction_latency",
        "kernel_fragment": "iadd3_latency_kernel",
        "opcode": "IADD3",
        "expected_count_field": "payload_instructions",
    },
    "ffma_dep_chain": {
        "target": "instruction_latency",
        "kernel_fragment": "ffma_latency_kernel",
        "opcode": "FFMA",
        "expected_count_field": "payload_instructions",
    },
    "mufu_ex2_dep_chain": {
        "target": "instruction_latency",
        "kernel_fragment": "mufu_ex2_latency_kernel",
        "opcode": "MUFU",
        "expected_count_field": "payload_instructions",
    },
    "shared_pointer_chase_stride4b": {
        "target": "shared_latency",
        "kernel_fragment": "shared_latency_kernel",
        "opcode": "LDS",
        "expected_count_field": "payload_instructions",
    },
    "global_pointer_chase_16kb_stride256b": {
        "target": "pointer_chase",
        "kernel_fragment": "pointer_chase_kernel",
        "opcode": "LDG",
        "expected_count_field": "payload_instructions",
    },
    "tensorcore_wmma_fp16_probe": {
        "target": "tensorcore_probe",
        "kernel_fragment": "wmma_fp16_probe_kernel",
        "opcode": "HMMA",
        "expected_count_field": "payload_instructions",
    },
    "tensorcore_wmma_bf16_probe": {
        "target": "tensorcore_probe",
        "kernel_fragment": "wmma_bf16_probe_kernel",
        "opcode": "HMMA",
        "expected_count_field": "payload_instructions",
    },
    "tensorcore_wmma_tf32_probe": {
        "target": "tensorcore_probe",
        "kernel_fragment": "wmma_tf32_probe_kernel",
        "opcode": "HMMA",
        "expected_count_field": "payload_instructions",
    },
    "tensorcore_wmma_int8_probe": {
        "target": "tensorcore_probe",
        "kernel_fragment": "wmma_int8_probe_kernel",
        "opcode": "IMMA",
        "expected_count_field": "payload_instructions",
    },
}

for _size_kb in [4, 16, 256, 4096]:
    for _stride_bytes in [32, 64, 128, 256, 512, 1024, 4096]:
        if _stride_bytes // 4 >= (_size_kb * 1024) // 4:
            continue
        SASS_VALIDATION_RULES[f"global_pointer_chase_{_size_kb}kb_stride{_stride_bytes}b"] = {
            "target": "pointer_chase",
            "kernel_fragment": "pointer_chase_kernel",
            "opcode": "LDG",
            "expected_count_field": "payload_instructions",
        }

for _stride_bytes in [4, 8, 16, 32, 64, 128]:
    SASS_VALIDATION_RULES[f"shared_pointer_chase_stride{_stride_bytes}b"] = {
        "target": "shared_latency",
        "kernel_fragment": "shared_latency_kernel",
        "opcode": "LDS",
        "expected_count_field": "payload_instructions",
    }

for _prefix, _opcode in [
    ("imad", "IMAD"),
    ("imad_hi", "IMAD"),
    ("int32_add", "IADD3"),
    ("int32_mul", "IMAD"),
    ("int64_add", "IADD3"),
    ("int64_mul", "IMAD"),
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
    ("shfl", "SHFL"),
    ("vote", "VOTE"),
    ("match", "MATCH"),
    ("redux", "REDUX"),
    ("s2r", "S2UR"),
    ("bra", "BRA"),
]:
    SASS_VALIDATION_RULES[f"{_prefix}_dep_chain"] = {
        "target": "instruction_latency",
        "kernel_fragment": f"{_prefix}_latency_kernel",
        "opcode": _opcode,
        "expected_count_field": "payload_instructions",
    }

for _ilp in [1, 2, 4, 8, 16, 32]:
    for _prefix, _opcode in [
        ("iadd3", "IADD3"),
        ("lop3", "LOP3"),
        ("imad", "IMAD"),
        ("imad_hi", "IMAD"),
        ("int32_add", "IADD3"),
        ("int32_mul", "IMAD"),
        ("int64_add", "IADD3"),
        ("int64_mul", "IMAD"),
        ("shf", "SHF"),
        ("prmt", "PRMT"),
        ("popc", "POPC"),
        ("flo", "FLO"),
        ("isetp", "ISETP"),
        ("sel", "SEL"),
        ("dp4a", "IDP"),
        ("byte_halfword_simd", "IDP"),
        ("ffma", "FFMA"),
        ("fadd", "FADD"),
        ("fmul", "FMUL"),
        ("dadd", "DADD"),
        ("dmul", "DMUL"),
        ("dfma", "DFMA"),
        ("mufu_ex2", "MUFU"),
        ("mufu_lg2", "MUFU"),
        ("mufu_sin", "MUFU"),
        ("mufu_cos", "MUFU"),
        ("rcp", "MUFU"),
        ("rsq", "MUFU"),
        ("sqrt", "MUFU"),
        ("shfl", "SHFL"),
        ("vote", "VOTE"),
        ("match", "MATCH"),
        ("redux", "REDUX"),
        ("fp32_fp16", "F2FP"),
        ("fp32_bf16", "F2FP"),
        ("fp8_pack", "F2FP"),
        ("fp8_unpack", "F2FP"),
        ("fp4_convert", "F2FP"),
        ("fp6_convert", "F2FP"),
        ("mx_convert", "F2FP"),
        ("s2r", "S2UR"),
        ("bra", "BRA"),
    ]:
        SASS_VALIDATION_RULES[f"{_prefix}_ilp{_ilp}_throughput"] = {
            "target": "instruction_throughput",
            "kernel_fragment": f"{_prefix}_throughput_kernelILi{_ilp}E",
            "opcode": _opcode,
            "expected_count_field": "payload_instructions",
        }

SASS_VALIDATION_RULES.update(
    {
        "issue_iadd3_ilp8_saturation": {
            "target": "issue_pipeline",
            "kernel_fragment": "issue_iadd3_ilp8_saturation_kernel",
            "opcode": "IADD3",
            "expected_count_field": "payload_instructions",
        },
        "issue_ffma_ilp8_saturation": {
            "target": "issue_pipeline",
            "kernel_fragment": "issue_ffma_ilp8_saturation_kernel",
            "opcode": "FFMA",
            "expected_count_field": "payload_instructions",
        },
        "issue_mufu_ex2_saturation": {
            "target": "issue_pipeline",
            "kernel_fragment": "issue_mufu_ex2_saturation_kernel",
            "opcode": "MUFU",
            "expected_count_field": "payload_instructions",
        },
        "coissue_iadd3_ffma_ilp8": {
            "target": "issue_pipeline",
            "kernel_fragment": "coissue_iadd3_ffma_kernel",
            "opcode": "IADD3",
            "secondary_opcode": "FFMA",
            "expected_count_field": "payload_instructions",
        },
        "coissue_iadd3_mufu_ilp8": {
            "target": "issue_pipeline",
            "kernel_fragment": "coissue_iadd3_mufu_kernel",
            "opcode": "IADD3",
            "secondary_opcode": "MUFU",
            "expected_count_field": "payload_instructions",
        },
    }
)

for _warps in [1, 2, 4, 8, 16, 24, 32, 48, 64]:
    SASS_VALIDATION_RULES[f"active_warp_iadd3_w{_warps}"] = {
        "target": "issue_pipeline",
        "kernel_fragment": "issue_iadd3_ilp8_saturation_kernel",
        "opcode": "IADD3",
        "expected_count_field": "payload_instructions",
    }

for _case, _copy_count in [
    ("cp_async_latency_16b", 1),
    ("cp_async_throughput_16b_x16", 16),
    ("cp_async_inflight_depth_1", 1),
    ("cp_async_inflight_depth_2", 2),
    ("cp_async_inflight_depth_4", 4),
    ("cp_async_inflight_depth_8", 8),
    ("cp_async_inflight_depth_16", 16),
]:
    SASS_VALIDATION_RULES[_case] = {
        "target": "async_copy_sweep",
        "kernel_fragment": f"cp_async_sweep_kernelILi{_copy_count}E",
        "opcode": "LDGSTS",
        "expected_count_field": "payload_instructions",
    }

SASS_VALIDATION_RULES["mbarrier_init_arrive_latency"] = {
    "target": "async_mbarrier_cluster",
    "kernel_fragment": "mbarrier_latency_kernel",
    "opcode": "SYNCS",
    "expected_count_field": "payload_instructions",
}

SASS_VALIDATION_RULES["dsmem_remote_shared_load_latency"] = {
    "target": "async_dsmem_remote",
    "kernel_fragment": "dsmem_remote_load_kernel",
    "opcode": "LD",
    "expected_count_field": "payload_instructions",
}

SASS_VALIDATION_RULES["tma_1d_global_to_shared_bandwidth"] = {
    "target": "async_tma_bandwidth",
    "kernel_fragment": "tma_bandwidth_kernel",
    "opcode": "UTMALDG",
    "expected_count_field": "payload_instructions",
}


def utc_stamp():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()


def arch_to_gencode(arch):
    if arch == "compute_110a":
        return "compute_110a", "compute_110a"
    if arch == "compute_110":
        return "compute_110", "compute_110"
    if arch == "sm_110a":
        return "compute_110a", "sm_110a"
    return "compute_110", "sm_110"


def run_command(cmd, cwd=ROOT, timeout=None, env=None):
    started = utc_stamp()
    try:
      result = subprocess.run(
          cmd,
          cwd=cwd,
          text=True,
          stdout=subprocess.PIPE,
          stderr=subprocess.PIPE,
          timeout=timeout,
          env=env,
          check=False,
      )
      return {
          "cmd": cmd,
          "cwd": str(cwd),
          "started": started,
          "finished": utc_stamp(),
          "returncode": result.returncode,
          "stdout": result.stdout,
          "stderr": result.stderr,
      }
    except subprocess.TimeoutExpired as exc:
      return {
          "cmd": cmd,
          "cwd": str(cwd),
          "started": started,
          "finished": utc_stamp(),
          "returncode": 124,
          "stdout": exc.stdout or "",
          "stderr": (exc.stderr or "") + f"\nTimed out after {timeout}s\n",
      }


def write_command_log(path, result):
    Path(path).write_text(
        "$ " + " ".join(result["cmd"]) + "\n"
        + f"cwd={result['cwd']}\n"
        + f"started={result['started']}\n"
        + f"finished={result['finished']}\n"
        + f"returncode={result['returncode']}\n"
        + "--- stdout ---\n"
        + result["stdout"]
        + "\n--- stderr ---\n"
        + result["stderr"]
    )


def command_version(command):
    path = shutil.which(command[0])
    if not path:
        return {"available": False, "cmd": command}
    result = run_command(command)
    return {
        "available": result["returncode"] == 0,
        "cmd": command,
        "returncode": result["returncode"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
    }


def command_ldd(name, command):
    binary = shutil.which(command)
    if not binary:
        return {"available": False, "binary": None, "cmd": ["ldd", command], "reason": f"{command} unavailable"}
    if not shutil.which("ldd"):
        return {"available": False, "binary": binary, "cmd": ["ldd", binary], "reason": "ldd unavailable"}
    result = run_command(["ldd", binary])
    return {
        "available": result["returncode"] == 0,
        "name": name,
        "binary": binary,
        "cmd": ["ldd", binary],
        "returncode": result["returncode"],
        "stdout": result["stdout"],
        "stderr": result["stderr"],
    }


def _cuda_samples_roots():
    roots = []
    env_root = os.environ.get("THOR_CUDA_SAMPLES_DIR")
    if env_root:
        roots.append(Path(env_root))
    roots.extend(
        [
            Path("/home/vitalyr/dev/ai/cuda-samples"),
            Path("/usr/local/cuda/samples"),
            Path("/usr/local/cuda/Samples"),
        ]
    )
    seen = set()
    unique_roots = []
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique_roots.append(root)
    return unique_roots


def _cuda_samples_device_query_paths(root):
    return [
        root / "Samples/1_Utilities/deviceQuery/deviceQuery",
        root / "1_Utilities/deviceQuery/deviceQuery",
        root / "cpp/1_Utilities/deviceQuery/build/deviceQuery",
        root / "bin/aarch64/linux/release/deviceQuery",
        root / "bin/sbsa/linux/release/deviceQuery",
        root / "bin/x86_64/linux/release/deviceQuery",
    ]


def _cuda_samples_device_query_source_dirs(root):
    return [
        root / "Samples/1_Utilities/deviceQuery",
        root / "1_Utilities/deviceQuery",
        root / "cpp/1_Utilities/deviceQuery",
    ]


def _build_cuda_samples_device_query(source_dir, output_dir):
    makefile = source_dir / "Makefile"
    cmakelists = source_dir / "CMakeLists.txt"
    if makefile.exists():
        if not shutil.which("make"):
            return {
                "available": False,
                "cmd": ["make", "-C", str(source_dir), "-j2"],
                "reason": "make unavailable",
            }
        build = run_command(["make", "-C", str(source_dir), "-j2"], cwd=ROOT, timeout=180)
        write_command_log(output_dir / "cuda_samples_deviceQuery_build.log", build)
        return {
            "available": build["returncode"] == 0,
            "cmd": build["cmd"],
            "returncode": build["returncode"],
            "log": "cuda_samples_deviceQuery_build.log",
        }
    if cmakelists.exists():
        if not shutil.which("cmake"):
            return {
                "available": False,
                "cmd": ["cmake", "-S", str(source_dir), "-B", str(source_dir / "build")],
                "reason": "cmake unavailable",
            }
        build_dir = source_dir / "build"
        build_dir.mkdir(parents=True, exist_ok=True)
        configure = run_command(
            ["cmake", "-S", str(source_dir), "-B", str(build_dir), "-DCMAKE_CUDA_ARCHITECTURES=110"],
            cwd=ROOT,
            timeout=180,
        )
        write_command_log(output_dir / "cuda_samples_deviceQuery_configure.log", configure)
        if configure["returncode"] != 0:
            return {
                "available": False,
                "cmd": configure["cmd"],
                "returncode": configure["returncode"],
                "log": "cuda_samples_deviceQuery_configure.log",
            }
        build = run_command(["cmake", "--build", str(build_dir), "--target", "deviceQuery", "-j2"], cwd=ROOT, timeout=180)
        write_command_log(output_dir / "cuda_samples_deviceQuery_build.log", build)
        return {
            "available": build["returncode"] == 0,
            "cmd": build["cmd"],
            "returncode": build["returncode"],
            "configure_log": "cuda_samples_deviceQuery_configure.log",
            "log": "cuda_samples_deviceQuery_build.log",
        }
    return {
        "available": False,
        "cmd": [],
        "reason": "deviceQuery build file not found",
    }


def _run_cuda_samples_device_query(output_dir):
    direct = os.environ.get("THOR_CUDA_SAMPLES_DEVICE_QUERY")
    searched = []
    build_attempt = None
    executable = Path(direct) if direct else None
    if executable is None or not executable.exists():
        executable = None
        for root in _cuda_samples_roots():
            searched.append(str(root))
            for candidate in _cuda_samples_device_query_paths(root):
                if candidate.exists():
                    executable = candidate
                    break
            if executable is not None:
                break
            for source_dir in _cuda_samples_device_query_source_dirs(root):
                if not (source_dir / "Makefile").exists() and not (source_dir / "CMakeLists.txt").exists():
                    continue
                build_attempt = _build_cuda_samples_device_query(source_dir, output_dir)
                if build_attempt.get("available"):
                    for candidate in _cuda_samples_device_query_paths(root):
                        if candidate.exists():
                            executable = candidate
                            break
                break
            if executable is not None or build_attempt is not None:
                break
    if executable is None or not executable.exists():
        return {
            "available": False,
            "cmd": [],
            "searched": searched,
            "build": build_attempt,
            "reason": "CUDA samples deviceQuery executable not found",
        }
    run = run_command([str(executable)], cwd=ROOT, timeout=60)
    write_command_log(output_dir / CUDA_SAMPLES_DEVICE_QUERY_LOG, run)
    (output_dir / CUDA_SAMPLES_DEVICE_QUERY_STDOUT).write_text(run["stdout"])
    return {
        "available": run["returncode"] == 0,
        "cmd": run["cmd"],
        "returncode": run["returncode"],
        "executable": str(executable),
        "stdout": run["stdout"],
        "stderr": run["stderr"],
        "stdout_artifact": CUDA_SAMPLES_DEVICE_QUERY_STDOUT,
        "log": CUDA_SAMPLES_DEVICE_QUERY_LOG,
        "build": build_attempt,
    }


def capture_toolchain(output_dir):
    toolchain = {
        "captured_at": utc_stamp(),
        "nvcc": command_version(["nvcc", "--version"]),
        "ptxas": command_version(["ptxas", "--version"]),
        "cuobjdump": command_version(["cuobjdump", "--version"]),
        "nvdisasm": command_version(["nvdisasm", "--version"]),
        "nvidia_smi": command_version(["nvidia-smi", "-q"]),
        "ldd": {
            "nvcc": command_ldd("nvcc", "nvcc"),
            "ptxas": command_ldd("ptxas", "ptxas"),
            "cuobjdump": command_ldd("cuobjdump", "cuobjdump"),
            "nvdisasm": command_ldd("nvdisasm", "nvdisasm"),
            "nvidia_smi": command_ldd("nvidia_smi", "nvidia-smi"),
        },
    }
    toolchain["cuda_samples_device_query"] = _run_cuda_samples_device_query(output_dir)

    driver_path = Path("/proc/driver/nvidia/version")
    if driver_path.exists():
        toolchain["proc_driver_nvidia_version"] = driver_path.read_text(errors="replace")
    else:
        toolchain["proc_driver_nvidia_version"] = "unavailable"

    (output_dir / "toolchain.json").write_text(json.dumps(toolchain, indent=2, sort_keys=True) + "\n")
    return toolchain


def short_toolchain(toolchain):
    def first_line(name):
        data = toolchain.get(name, {})
        text = (data.get("stdout") or data.get("stderr") or "").strip()
        return text.splitlines()[0] if text else "unavailable"

    return {
        "nvcc": first_line("nvcc"),
        "ptxas": first_line("ptxas"),
        "cuobjdump": first_line("cuobjdump"),
        "nvdisasm": first_line("nvdisasm"),
    }


def summarize_ldd(toolchain):
    return {
        name: {
            "available": bool(row.get("available")),
            "binary": row.get("binary"),
            "returncode": row.get("returncode"),
            "cmd": row.get("cmd"),
        }
        for name, row in toolchain.get("ldd", {}).items()
    }


def summarize_cuda_samples_device_query(toolchain):
    row = toolchain.get("cuda_samples_device_query", {})
    return {
        "available": bool(row.get("available")),
        "executable": row.get("executable"),
        "returncode": row.get("returncode"),
        "stdout_artifact": row.get("stdout_artifact"),
        "log": row.get("log"),
        "reason": row.get("reason"),
        "build": row.get("build"),
    }


def probe_arch(arch, output_dir):
    compute_arch, code_arch = arch_to_gencode(arch)
    result_path = output_dir / f"probe_{arch}.json"
    nvcc = shutil.which("nvcc")
    if not nvcc:
        result = {
            "arch": arch,
            "compute_arch": compute_arch,
            "code_arch": code_arch,
            "supported": False,
            "reason": "nvcc unavailable",
        }
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return result

    with tempfile.TemporaryDirectory(dir=output_dir) as tmp:
        tmp_path = Path(tmp)
        src = tmp_path / "probe.cu"
        obj = tmp_path / "probe.o"
        src.write_text('extern "C" __global__ void probe_kernel(int *x) { if (threadIdx.x == 0) *x = 1; }\n')
        cmd = [nvcc, "-c", str(src), "-o", str(obj), f"-gencode=arch={compute_arch},code={code_arch}"]
        run = run_command(cmd, cwd=ROOT, timeout=60)
        write_command_log(output_dir / f"probe_{arch}.log", run)
        result = {
            "arch": arch,
            "compute_arch": compute_arch,
            "code_arch": code_arch,
            "supported": run["returncode"] == 0,
            "returncode": run["returncode"],
            "compile_flag": f"-gencode=arch={compute_arch},code={code_arch}",
            "log": f"probe_{arch}.log",
        }
        result_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return result


def choose_arch(requested_arch, output_dir):
    probes = {
        "sm_110": probe_arch("sm_110", output_dir),
        "sm_110a": probe_arch("sm_110a", output_dir),
        "compute_110": probe_arch("compute_110", output_dir),
        "compute_110a": probe_arch("compute_110a", output_dir),
    }
    selected = requested_arch
    fallback = False
    if requested_arch == "sm_110a" and not probes["sm_110a"]["supported"]:
        selected = "sm_110"
        fallback = True
    if not probes[selected]["supported"]:
        selected = requested_arch
    return selected, fallback, probes


def clear_stale_cmake_cache(build_dir):
    cache = build_dir / "CMakeCache.txt"
    status = {
        "build_dir": str(build_dir),
        "stale": False,
        "cleared": False,
        "cached_home": None,
        "reason": "no cache",
    }
    if not cache.exists():
        return status
    cached_home = None
    for line in cache.read_text(errors="replace").splitlines():
        if line.startswith("CMAKE_HOME_DIRECTORY:INTERNAL="):
            cached_home = Path(line.split("=", 1)[1])
            break
    status["cached_home"] = str(cached_home) if cached_home is not None else None
    if cached_home is not None and cached_home != ROOT:
        status["stale"] = True
        try:
            shutil.rmtree(build_dir)
            status["cleared"] = True
            status["reason"] = "removed stale CMake cache"
        except OSError as exc:
            status["reason"] = f"{type(exc).__name__}: {exc}"
        return status
    status["reason"] = "cache matches current source tree"
    return status


def prepare_build_dir(arch, output_dir):
    candidates = [
        ROOT / "build" / arch,
        ROOT / "build" / "host" / arch,
        Path(output_dir) / "build" / arch,
    ]
    statuses = []
    for build_dir in candidates:
        status = clear_stale_cmake_cache(build_dir)
        statuses.append(status)
        if not status["stale"] or status["cleared"]:
            build_dir.mkdir(parents=True, exist_ok=True)
            return build_dir, statuses
    raise RuntimeError(
        "all candidate build directories contain stale CMake caches that could not be removed: "
        + ", ".join(status["build_dir"] for status in statuses)
    )


def configure_and_build(arch, output_dir):
    if not shutil.which("nvcc"):
        return {
            "available": False,
            "reason": "nvcc unavailable",
            "build_dir": None,
            "commands": [],
        }
    if not shutil.which("cmake"):
        return {
            "available": False,
            "reason": "cmake unavailable",
            "build_dir": None,
            "commands": [],
        }

    build_dir, cache_statuses = prepare_build_dir(arch, output_dir)
    generator = ["-G", "Ninja"] if shutil.which("ninja") else []
    configure_cmd = ["cmake", "-S", str(ROOT), "-B", str(build_dir), *generator, f"-DTHOR_ARCH={arch}"]
    build_cmd = ["cmake", "--build", str(build_dir), "--parallel"]
    configure = run_command(configure_cmd, timeout=180)
    write_command_log(output_dir / "cmake_configure.log", configure)
    if configure["returncode"] != 0:
        return {
            "available": False,
            "reason": "cmake configure failed",
            "build_dir": str(build_dir),
            "cmake_cache_status": cache_statuses,
            "commands": [configure],
        }

    build = run_command(build_cmd, timeout=600)
    write_command_log(output_dir / "cmake_build.log", build)
    return {
        "available": build["returncode"] == 0,
        "reason": "ok" if build["returncode"] == 0 else "cmake build failed",
        "build_dir": str(build_dir),
        "cleared_stale_cmake_cache": any(status["cleared"] for status in cache_statuses),
        "cmake_cache_status": cache_statuses,
        "commands": [configure, build],
    }


def executable_path(build_dir, target):
    path = Path(build_dir) / target
    return path if path.exists() else None


def kept_artifact_dir(target):
    return ROOT / "build" / "keep" / target


def kept_cubin_for_target(target):
    keep_dir = kept_artifact_dir(target)
    cubins = sorted(keep_dir.glob("*.cubin")) if keep_dir.exists() else []
    return cubins[0] if cubins else None


def nvdisasm_input_path(build_dir, target):
    return kept_cubin_for_target(target) or executable_path(build_dir, target)


def run_target(build_dir, target, arch, reps, output_dir):
    exe = executable_path(build_dir, target)
    result_path = output_dir / f"{target}.jsonl"
    if exe is None:
        result_path.write_text(
            json.dumps({"case": target, "status": "unavailable", "notes": ["binary not found"]}) + "\n"
        )
        return {"target": target, "available": False, "output": str(result_path)}

    cmd = [str(exe), "--arch", arch, "--reps", str(reps), "--output", str(result_path)]
    if target in {
        "instruction_latency",
        "instruction_throughput",
        "shared_latency",
        "pointer_chase",
        "issue_pipeline",
        "power_active_sm",
    }:
        cmd.extend(["--payload", "1024"])
    run = run_command(cmd, cwd=ROOT, timeout=180)
    write_command_log(output_dir / f"{target}.run.log", run)
    return {
        "target": target,
        "available": run["returncode"] == 0,
        "returncode": run["returncode"],
        "output": str(result_path),
        "log": f"{target}.run.log",
    }


def dump_sass(build_dir, target, output_dir):
    exe = executable_path(build_dir, target)
    if exe is None:
        return {"target": target, "available": False, "reason": "binary not found"}
    sass_dir = output_dir / "sass"
    sass_dir.mkdir(exist_ok=True)
    entries = []
    result = {"target": target, "available": False}

    if shutil.which("cuobjdump"):
        sass_path = sass_dir / f"{target}.cuobjdump.sass"
        run = run_command(["cuobjdump", "--dump-sass", str(exe)], timeout=120)
        write_command_log(sass_dir / f"{target}.cuobjdump.log", run)
        if run["returncode"] == 0:
            sass_path.write_text(run["stdout"])
            entries.extend(extract_kernel_entries(run["stdout"]))
            result["cuobjdump"] = str(sass_path)
            result["available"] = True

    if shutil.which("nvdisasm"):
        disasm_path = sass_dir / f"{target}.nvdisasm.sass"
        disasm_input = nvdisasm_input_path(build_dir, target)
        run = run_command(["nvdisasm", str(disasm_input)], timeout=120)
        write_command_log(sass_dir / f"{target}.nvdisasm.log", run)
        if run["returncode"] == 0:
            disasm_path.write_text(run["stdout"])
            result["nvdisasm"] = str(disasm_path)
            result["nvdisasm_input"] = str(disasm_input)
            result["available"] = True

    result["entries"] = entries
    return result


def target_sources_from_cmake(cmake_path=None):
    cmake_path = Path(cmake_path or ROOT / "CMakeLists.txt")
    if not cmake_path.exists():
        return {}
    text = cmake_path.read_text(errors="replace")
    return {
        match.group(1): match.group(2)
        for match in re.finditer(r"add_cuda_benchmark\(\s*(\S+)\s+([^) \t\r\n]+\.cu)\s*\)", text)
    }


def _unique_suite_targets(suite_scaffold):
    targets = []
    seen = set()
    for row in suite_scaffold:
        for target in row.get("targets", []):
            if target == "device_query":
                continue
            if target not in seen:
                seen.add(target)
                targets.append(target)
    return targets


def collect_compile_artifacts(build_dir, output_dir, suite_scaffold, sass_results):
    build_dir = Path(build_dir) if build_dir else None
    output_dir = Path(output_dir)
    source_map = target_sources_from_cmake()
    sass_by_target = {row.get("target"): row for row in sass_results}
    rows = []
    for target in _unique_suite_targets(suite_scaffold):
        source = source_map.get(target)
        source_path = ROOT / source if source else None
        keep_dir = kept_artifact_dir(target)
        ptx_files = sorted(str(path) for path in keep_dir.glob("*.ptx")) if keep_dir.exists() else []
        cubin_files = sorted(str(path) for path in keep_dir.glob("*.cubin")) if keep_dir.exists() else []
        exe = executable_path(build_dir, target) if build_dir else None
        sass = sass_by_target.get(target, {})
        cuobjdump_path = Path(sass.get("cuobjdump", "")) if sass.get("cuobjdump") else None
        nvdisasm_path = Path(sass.get("nvdisasm", "")) if sass.get("nvdisasm") else None
        cuobjdump_log = output_dir / "sass" / f"{target}.cuobjdump.log"
        nvdisasm_log = output_dir / "sass" / f"{target}.nvdisasm.log"
        row = {
            "target": target,
            "source": source,
            "source_exists": bool(source_path and source_path.exists()),
            "executable": str(exe) if exe else None,
            "executable_exists": bool(exe and exe.exists()),
            "keep_dir": str(keep_dir),
            "keep_dir_exists": keep_dir.exists(),
            "ptx_files": ptx_files,
            "ptx_count": len(ptx_files),
            "cubin_files": cubin_files,
            "cubin_count": len(cubin_files),
            "cuobjdump": str(cuobjdump_path) if cuobjdump_path else None,
            "cuobjdump_exists": bool(cuobjdump_path and cuobjdump_path.exists()),
            "cuobjdump_log": str(cuobjdump_log),
            "cuobjdump_log_exists": cuobjdump_log.exists(),
            "nvdisasm": str(nvdisasm_path) if nvdisasm_path else None,
            "nvdisasm_exists": bool(nvdisasm_path and nvdisasm_path.exists()),
            "nvdisasm_log": str(nvdisasm_log),
            "nvdisasm_log_exists": nvdisasm_log.exists(),
            "nvdisasm_input": sass.get("nvdisasm_input"),
            "cmake_configure_log": str(output_dir / "cmake_configure.log"),
            "cmake_configure_log_exists": (output_dir / "cmake_configure.log").exists(),
            "cmake_build_log": str(output_dir / "cmake_build.log"),
            "cmake_build_log_exists": (output_dir / "cmake_build.log").exists(),
        }
        row["complete"] = all(
            [
                row["source_exists"],
                row["executable_exists"],
                row["keep_dir_exists"],
                row["ptx_count"] > 0,
                row["cubin_count"] > 0,
                row["cuobjdump_exists"],
                row["cuobjdump_log_exists"],
                row["nvdisasm_exists"],
                row["nvdisasm_log_exists"],
                row["cmake_configure_log_exists"],
                row["cmake_build_log_exists"],
            ]
        )
        rows.append(row)
    return rows


def write_compile_artifacts(output_dir, rows):
    (Path(output_dir) / COMPILE_ARTIFACTS_NAME).write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return {
        "raw": COMPILE_ARTIFACTS_NAME,
        "targets": len(rows),
        "complete_targets": sum(1 for row in rows if row.get("complete")),
    }


def compact_sass_results(sass_results, sample_limit=8):
    compact_results = []
    for result in sass_results:
        compact = {key: value for key, value in result.items() if key != "entries"}
        compact_entries = []
        for entry in result.get("entries", []):
            instructions = entry.get("instructions", [])
            compact_entry = {
                key: value
                for key, value in entry.items()
                if key not in {"instructions"}
            }
            compact_entry["sample_instructions"] = [
                {
                    key: instruction.get(key)
                    for key in [
                        "address",
                        "opcode",
                        "raw_opcode",
                        "instruction_encoding",
                        "control_word",
                        "reuse_present",
                    ]
                    if instruction.get(key) is not None
                }
                for instruction in instructions[:sample_limit]
            ]
            compact_entry["instructions_omitted"] = max(0, len(instructions) - sample_limit)
            compact_entries.append(compact_entry)
        compact["entries"] = compact_entries
        compact_results.append(compact)
    return compact_results


def load_json_records(path):
    records = []
    path = Path(path)
    if not path.exists():
        return records
    for line in path.read_text(errors="replace").splitlines():
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                records.append({"case": path.stem, "status": "invalid_json", "raw": line})
    return records


def collect_tegrastats_sample(output_dir):
    sample = output_dir / "tegrastats_sample.txt"
    if shutil.which("tegrastats"):
        run = run_command(["timeout", "2s", "tegrastats", "--interval", "200"], timeout=5)
        sample.write_text(run["stdout"] + run["stderr"])
        return {"available": True, "path": str(sample), "returncode": run["returncode"]}
    sample.write_text("tegrastats unavailable\n")
    return {"available": False, "path": str(sample), "reason": "tegrastats unavailable"}


def _short_output(text, limit=2000):
    text = text or ""
    return text[:limit]


def _pmu_row(case, pmu_scope, status, **kwargs):
    row = {
        "suite": "memory",
        "case": case,
        "method": "pmu_perf",
        "pmu_scope": pmu_scope,
        "status": status,
    }
    row.update(kwargs)
    notes = row.get("notes", [])
    if isinstance(notes, str):
        notes = [notes]
    row["notes"] = notes
    return row


def _discover_perf_events(perf_list_output):
    events = []
    for line in perf_list_output.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if not stripped or not any(token in lower for token in ["ucf", "cspmu", "gpu", "dram", "l2"]):
            continue
        event = stripped.split()[0].rstrip(":")
        if event and "/" in event and event not in events:
            events.append(event)
    return events


def collect_memory_pmu_rows(output_dir, build_result, selected_arch, reps):
    rows = []
    raw_commands = []

    lsmod_run = run_command(["lsmod"], timeout=10)
    raw_commands.append({"name": "lsmod", **lsmod_run})
    module_names = []
    if lsmod_run["returncode"] == 0:
        for line in lsmod_run["stdout"].splitlines():
            fields = line.split()
            if fields and any(token in fields[0].lower() for token in ["cspmu", "ucf"]):
                module_names.append(fields[0])
    rows.append(
        _pmu_row(
            "pmu_kernel_modules",
            "kernel_module",
            "supported" if module_names else "unavailable",
            perf_available=bool(shutil.which("perf")),
            module_names=module_names,
            event_count=0,
            reason="" if module_names else "no arm/nvidia CSPMU or UCF module visible in lsmod",
            command=["lsmod"],
            returncode=lsmod_run["returncode"],
            notes=[] if module_names else ["kernel PMU module not visible"],
        )
    )

    perf_path = shutil.which("perf")
    if not perf_path:
        rows.append(
            _pmu_row(
                "perf_tool_availability",
                "tool",
                "unavailable",
                perf_available=False,
                module_names=module_names,
                event_count=0,
                selected_events=[],
                reason="perf command not found",
                command=["perf", "list", "pmu"],
                returncode="",
                notes=["Install or expose perf/linux-tools to collect UCF/GPU PMU counters."],
            )
        )
        (output_dir / MEMORY_PMU_RAW_NAME).write_text(
            json.dumps({"rows": rows, "commands": raw_commands}, indent=2, sort_keys=True) + "\n"
        )
        return rows

    perf_list_cmd = [perf_path, "list", "pmu"]
    perf_list_run = run_command(perf_list_cmd, timeout=20)
    raw_commands.append({"name": "perf_list_pmu", **perf_list_run})
    perf_list_text = perf_list_run["stdout"] + "\n" + perf_list_run["stderr"]
    events = _discover_perf_events(perf_list_text)
    list_status = "supported" if perf_list_run["returncode"] == 0 and events else "unavailable"
    rows.append(
        _pmu_row(
            "perf_event_discovery",
            "event_discovery",
            list_status,
            perf_available=True,
            module_names=module_names,
            event_count=len(events),
            selected_events=events[:8],
            reason="" if events else "no UCF/GPU/DRAM/L2 PMU events discovered by perf list pmu",
            command=perf_list_cmd,
            returncode=perf_list_run["returncode"],
            notes=[] if events else ["perf is present but no matching uncore/GPU PMU events were discovered"],
        )
    )

    memory_bandwidth = None
    if build_result.get("available"):
        memory_bandwidth = executable_path(build_result.get("build_dir"), "memory_bandwidth")
    if not events:
        rows.append(
            _pmu_row(
                "perf_stat_memory_bandwidth",
                "perf_stat",
                "unavailable",
                perf_available=True,
                module_names=module_names,
                event_count=0,
                selected_events=[],
                reason="no UCF/GPU PMU events available for perf stat",
                command=[],
                returncode="",
                notes=["Skipped perf stat because no matching PMU events were discovered."],
            )
        )
    elif memory_bandwidth is None:
        rows.append(
            _pmu_row(
                "perf_stat_memory_bandwidth",
                "perf_stat",
                "unavailable",
                perf_available=True,
                module_names=module_names,
                event_count=len(events),
                selected_events=events[:4],
                reason="memory_bandwidth binary unavailable",
                command=[],
                returncode="",
                notes=["Skipped perf stat because the memory bandwidth binary was not built."],
            )
        )
    else:
        perf_output = output_dir / "memory_pmu_perf_stat_memory_bandwidth.jsonl"
        stat_events = events[:4]
        perf_stat_cmd = [
            perf_path,
            "stat",
            "-x,",
            "-e",
            ",".join(stat_events),
            "--",
            str(memory_bandwidth),
            "--arch",
            selected_arch,
            "--reps",
            str(min(int(reps), 3)),
            "--output",
            str(perf_output),
        ]
        perf_stat_run = run_command(perf_stat_cmd, timeout=180)
        raw_commands.append({"name": "perf_stat_memory_bandwidth", **perf_stat_run})
        stat_text = (perf_stat_run["stdout"] + "\n" + perf_stat_run["stderr"]).lower()
        if perf_stat_run["returncode"] == 0:
            stat_status = "supported"
            reason = ""
            notes = ["perf stat completed for bounded memory_bandwidth probe"]
        elif any(token in stat_text for token in ["permission", "not permitted", "access"]):
            stat_status = "permission_denied"
            reason = "perf stat lacks permission for selected PMU events"
            notes = ["PMU event sampling requires additional perf permissions or privileges."]
        else:
            stat_status = "unavailable"
            reason = "perf stat failed for selected PMU events"
            notes = [_short_output(perf_stat_run["stderr"], 400)]
        rows.append(
            _pmu_row(
                "perf_stat_memory_bandwidth",
                "perf_stat",
                stat_status,
                perf_available=True,
                module_names=module_names,
                event_count=len(stat_events),
                selected_events=stat_events,
                reason=reason,
                command=perf_stat_cmd,
                returncode=perf_stat_run["returncode"],
                notes=notes,
            )
        )

    (output_dir / MEMORY_PMU_RAW_NAME).write_text(
        json.dumps({"rows": rows, "commands": raw_commands}, indent=2, sort_keys=True) + "\n"
    )
    return rows


def selected_suite_names(suite):
    if suite == "all":
        return list(SUITE_REGISTRY)
    return [suite]


def suite_scaffold_for(suite):
    scaffold = []
    for name in selected_suite_names(suite):
        config = SUITE_REGISTRY[name]
        row = {
            "suite": name,
            "status": config["status"],
            "source_dirs": config["source_dirs"],
            "targets": config["targets"],
            "planned_outputs": config["planned_outputs"],
            "notes": config["notes"],
        }
        scaffold.append(row)
    return scaffold


def write_suite_scaffold(output_dir, scaffold):
    path = output_dir / "suite_scaffold.json"
    path.write_text(json.dumps(scaffold, indent=2, sort_keys=True) + "\n")
    return path


def suite_has_runnable_targets(scaffold):
    return any(row["targets"] for row in scaffold)


def suite_has_latency_status_matrix(scaffold):
    return any(row["suite"] == "latency" for row in scaffold)


def suite_has_async_feature_probes(scaffold):
    return any(row["suite"] == "async_copy_tma_cluster" for row in scaffold)


def suite_has_workload_artifacts(scaffold):
    return any(row["suite"] == "workload_gemm_attention" for row in scaffold)


def suite_has_memory_artifacts(scaffold):
    return any(row["suite"] == "memory" for row in scaffold)


def suite_has_tensorcore_artifacts(scaffold):
    return any(row["suite"] == "tensorcore" for row in scaffold)


def suite_has_power_artifacts(scaffold):
    return any(row["suite"] == "power" for row in scaffold)


def planned_not_implemented_features(scaffold):
    return [
        f"suite:{row['suite']}:planned_not_implemented"
        for row in scaffold
        if row["status"] == "planned_not_implemented"
    ]


def _sass_results_by_target(sass_results):
    return {result.get("target"): result.get("entries", []) for result in sass_results}


def _find_sass_entry(entries, kernel_fragment):
    for entry in entries:
        if kernel_fragment in entry.get("kernel", ""):
            return entry
    return None


def _expected_sass_count(row, rule):
    if "expected_count" in rule:
        return rule["expected_count"]
    field = rule.get("expected_count_field")
    return row.get(field) if field else None


def annotate_sass_validation(benchmarks, sass_results):
    by_target = _sass_results_by_target(sass_results)
    for row in benchmarks:
        case = row.get("case", "unknown")
        row.setdefault("sass_manifest", "sass_manifest.json")
        rule = SASS_VALIDATION_RULES.get(case)
        if rule is None:
            row["sass_validation_level"] = "unmapped"
            row["sass_validation_errors"] = [f"no SASS validation rule for case {case}"]
            row["valid_sass"] = False
            continue

        entry = _find_sass_entry(by_target.get(rule["target"], []), rule["kernel_fragment"])
        row["sass_manifest"] = f"sass_manifest.json#{case}"
        row["sass_expected_opcode"] = rule["opcode"]
        if entry is None:
            row["sass_kernel"] = None
            row["sass_opcode_present"] = False
            row["sass_opcode_count"] = 0
            row["sass_static_opcode_count"] = 0
            row["sass_dynamic_expected_opcode_count"] = None
            row["sass_static_matches_dynamic_payload"] = False
            row["sass_control_word_count"] = 0
            row["sass_encoded_instruction_count"] = 0
            row["sass_reuse_flags_present"] = False
            row["sass_helper_opcode_count"] = 0
            row["sass_helper_instruction_count"] = 0
            row["sass_helper_opcode_counts"] = {}
            if rule.get("secondary_opcode"):
                row["sass_secondary_expected_opcode"] = rule["secondary_opcode"]
                row["sass_secondary_opcode_present"] = False
                row["sass_secondary_opcode_count"] = 0
            row["sass_strict_count_match"] = False
            row["sass_validation_level"] = "missing_entry"
            row["sass_validation_errors"] = [
                f"no SASS entry matching {rule['kernel_fragment']} in target {rule['target']}"
            ]
            row["valid_sass"] = False
            continue

        expected_count = _expected_sass_count(row, rule)
        validation = validate_payload(
            entry,
            rule["opcode"],
            expected_count=expected_count,
            forbidden_opcodes=rule.get("forbidden_opcodes"),
        )
        row["sass_kernel"] = entry.get("kernel")
        row["sass_expected_count"] = expected_count
        row["sass_opcode_present"] = validation["opcode_present"]
        row["sass_opcode_count"] = validation["actual_opcode_count"]
        row["sass_static_opcode_count"] = validation["static_opcode_count"]
        row["sass_dynamic_expected_opcode_count"] = validation["dynamic_expected_opcode_count"]
        row["sass_static_matches_dynamic_payload"] = validation["static_matches_dynamic_payload"]
        row["sass_strict_count_match"] = validation["strict_count_match"]
        row["sass_validation_level"] = validation["validation_level"]
        row["sass_validation_errors"] = validation["errors"]
        row["sass_control_word_count"] = entry.get("control_word_count", 0)
        row["sass_encoded_instruction_count"] = entry.get("encoded_instruction_count", 0)
        row["sass_reuse_flags_present"] = bool(entry.get("has_reuse_flags"))
        row["sass_helper_opcode_count"] = validation["helper_opcode_count"]
        row["sass_helper_instruction_count"] = validation["helper_instruction_count"]
        row["sass_helper_opcode_counts"] = validation["helper_opcode_counts"]
        valid_sass = validation["valid_sass"]
        if rule.get("secondary_opcode"):
            secondary = rule["secondary_opcode"]
            secondary_count = entry.get("opcode_counts", {}).get(secondary, 0)
            row["sass_secondary_expected_opcode"] = secondary
            row["sass_secondary_opcode_present"] = secondary_count > 0
            row["sass_secondary_opcode_count"] = secondary_count
            if secondary_count <= 0:
                row["sass_validation_errors"].append(f"expected secondary opcode {secondary} was not observed")
                valid_sass = False
        row["sass_spill_or_local_access"] = validation["spill_or_local_access"]
        row["valid_sass"] = valid_sass


def _issue_rows(benchmarks, method):
    return [row for row in benchmarks if row.get("method") == method]


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_issue_pipeline_artifacts(output_dir, benchmarks):
    coissue_fields = [
        "case",
        "instruction_a",
        "instruction_b",
        "cycles_median",
        "cycles_per_instruction_median",
        "sass_opcode_present",
        "sass_secondary_opcode_present",
        "sass_secondary_expected_opcode",
        "sass_secondary_opcode_count",
        "samples",
    ]
    warp_fields = [
        "case",
        "active_warps",
        "blocks",
        "threads_per_block",
        "observed_sm_count",
        "cycles_median",
        "cycles_per_instruction_median",
        "sass_opcode_present",
        "samples",
    ]
    coissue_rows = _issue_rows(benchmarks, "coissue_matrix")
    warp_rows = _issue_rows(benchmarks, "active_warp_sweep")
    single_rows = _issue_rows(benchmarks, "single_pipeline_saturation")

    _write_csv(output_dir / "pipeline_coissue_matrix.csv", coissue_fields, coissue_rows)
    _write_csv(output_dir / "warp_scheduler_sweep.csv", warp_fields, warp_rows)

    model_lines = [
        "# Issue Pipeline and Scheduler Model",
        "",
        "## Observed",
        f"- Single-pipeline saturation rows: {len(single_rows)}.",
        f"- Co-issue matrix rows: {len(coissue_rows)}.",
        f"- Active-warp sweep rows: {len(warp_rows)}.",
    ]
    if coissue_rows:
        pairs = ", ".join(
            f"{row.get('instruction_a', 'unknown')}+{row.get('instruction_b', 'unknown')}"
            for row in coissue_rows
        )
        model_lines.append(f"- Observed co-issue pairs: {pairs}.")
    if warp_rows:
        max_warps = max(row.get("active_warps", 0) for row in warp_rows)
        model_lines.append(f"- Largest requested active-warp point: {max_warps}.")
    model_lines.extend(
        [
            "",
            "## Inferred",
            "- No fixed subcore mapping is inferred from this bounded slice.",
            "- Treat this as scheduler evidence only after SASS validation and repeated runs agree.",
            "",
        ]
    )
    (output_dir / "subcore_model.md").write_text("\n".join(model_lines))

    return {
        "pipeline_coissue_matrix": "pipeline_coissue_matrix.csv",
        "warp_scheduler_sweep": "warp_scheduler_sweep.csv",
        "subcore_model": "subcore_model.md",
    }


def _async_copy_rows(benchmarks):
    return [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster"
        and row.get("method") in {"cp_async_latency", "cp_async_throughput", "cp_async_inflight_depth"}
    ]


def _async_mbarrier_rows(records):
    return [
        row
        for row in records
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "mbarrier_latency"
    ]


def _async_cluster_rows(records):
    return [
        row
        for row in records
        if row.get("suite") == "async_copy_tma_cluster"
        and row.get("method") == "cluster_launch_overhead"
    ]


def _async_dsmem_rows(records):
    return [
        row
        for row in records
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "dsmem_remote_access"
    ]


def _async_tma_rows(records):
    return [
        row
        for row in records
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "tma_bandwidth"
    ]


def _async_copy_artifact_row(row):
    payload = row.get("payload_instructions") or 0
    bytes_per_operation = row.get("bytes_per_operation") or 0
    total_bytes = row.get("total_bytes") or (
        payload * bytes_per_operation if payload and bytes_per_operation else ""
    )
    cycles_median = row.get("cycles_median")
    cycles_per_operation = row.get("cycles_per_operation_median")
    if cycles_per_operation is None and cycles_median is not None and payload:
        cycles_per_operation = cycles_median / payload
    bytes_per_cycle = row.get("bytes_per_cycle_median")
    if bytes_per_cycle is None and cycles_median:
        try:
            bytes_per_cycle = float(total_bytes) / float(cycles_median)
        except (TypeError, ValueError, ZeroDivisionError):
            bytes_per_cycle = ""
    return {
        **row,
        "total_bytes": total_bytes,
        "cycles_per_operation_median": cycles_per_operation,
        "bytes_per_cycle_median": bytes_per_cycle,
    }


def _async_mbarrier_artifact_row(row):
    payload = row.get("payload_instructions") or row.get("operation_count") or 0
    cycles_median = row.get("cycles_median")
    cycles_per_operation = row.get("cycles_per_operation_median")
    if cycles_per_operation is None and cycles_median is not None and payload:
        cycles_per_operation = cycles_median / payload
    return {
        **row,
        "cycles_per_operation_median": cycles_per_operation,
    }


def _async_dsmem_artifact_row(row):
    payload = row.get("payload_instructions") or row.get("operation_count") or 0
    cycles_median = row.get("cycles_median")
    cycles_per_operation = row.get("cycles_per_operation_median")
    if cycles_per_operation is None and cycles_median is not None and payload:
        cycles_per_operation = cycles_median / payload
    return {
        **row,
        "cycles_per_operation_median": cycles_per_operation,
    }


def _async_tma_artifact_row(row):
    payload = row.get("payload_instructions") or row.get("operation_count") or 0
    bytes_per_operation = row.get("bytes_per_operation") or 0
    total_bytes = row.get("total_bytes") or (
        payload * bytes_per_operation if payload and bytes_per_operation else ""
    )
    cycles_median = row.get("cycles_median")
    cycles_per_operation = row.get("cycles_per_operation_median")
    if cycles_per_operation is None and cycles_median is not None and payload:
        cycles_per_operation = cycles_median / payload
    bytes_per_cycle = row.get("bytes_per_cycle_median")
    if bytes_per_cycle is None and cycles_median:
        try:
            bytes_per_cycle = float(total_bytes) / float(cycles_median)
        except (TypeError, ValueError, ZeroDivisionError):
            bytes_per_cycle = ""
    return {
        **row,
        "total_bytes": total_bytes,
        "cycles_per_operation_median": cycles_per_operation,
        "bytes_per_cycle_median": bytes_per_cycle,
    }


def _finite_values(rows, field):
    values = []
    for row in rows:
        value = row.get(field)
        if value is None:
            continue
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            continue
    return values


def _cluster_summary_from_raw(rows):
    if not rows:
        return None
    first = rows[0]
    summary = {
        "case": first.get("case", "cluster_launch_overhead"),
        "suite": "async_copy_tma_cluster",
        "method": "cluster_launch_overhead",
        "status": first.get("status", "unknown"),
        "samples": len(rows),
        "grid_blocks": first.get("grid_blocks", ""),
        "block_threads": first.get("block_threads", ""),
        "cluster_dim_x": first.get("cluster_dim_x", ""),
        "cluster_dim_y": first.get("cluster_dim_y", ""),
        "cluster_dim_z": first.get("cluster_dim_z", ""),
    }
    for field in ["elapsed_us", "baseline_elapsed_us", "overhead_us"]:
        values = _finite_values(rows, field)
        if values:
            summary[f"{field}_min"] = min(values)
            summary[f"{field}_median"] = statistics.median(sorted(values))
            summary[f"{field}_p05"] = percentile(values, 0.05)
            summary[f"{field}_p95"] = percentile(values, 0.95)
    return summary


def _async_mbarrier_cluster_artifact_rows(benchmarks, records=None):
    records = records or []
    rows = [_async_mbarrier_artifact_row(row) for row in _async_mbarrier_rows(benchmarks)]
    raw_cluster = _async_cluster_rows(records)
    raw_summary = _cluster_summary_from_raw(raw_cluster)
    if raw_summary:
        rows.append(raw_summary)
    else:
        rows.extend(_async_cluster_rows(benchmarks))
    return rows


def write_async_copy_artifacts(output_dir, benchmarks, records=None):
    copy_fields = [
        "case",
        "method",
        "bytes_per_operation",
        "copy_count",
        "iterations",
        "inflight_groups",
        "total_bytes",
        "cycles_min",
        "cycles_median",
        "cycles_p05",
        "cycles_p95",
        "cycles_per_operation_median",
        "bytes_per_cycle_median",
        "payload_instructions",
        "sass_expected_opcode",
        "sass_opcode_present",
        "sass_opcode_count",
        "samples",
    ]
    rows = [_async_copy_artifact_row(row) for row in _async_copy_rows(benchmarks)]
    _write_csv(output_dir / ASYNC_COPY_SWEEP_NAME, copy_fields, rows)

    mbarrier_cluster_fields = [
        "case",
        "method",
        "status",
        "cycles_min",
        "cycles_median",
        "cycles_p05",
        "cycles_p95",
        "cycles_per_operation_median",
        "elapsed_us_min",
        "elapsed_us_median",
        "elapsed_us_p05",
        "elapsed_us_p95",
        "baseline_elapsed_us_min",
        "baseline_elapsed_us_median",
        "baseline_elapsed_us_p05",
        "baseline_elapsed_us_p95",
        "overhead_us_min",
        "overhead_us_median",
        "overhead_us_p05",
        "overhead_us_p95",
        "payload_instructions",
        "operation_count",
        "iterations",
        "includes_init",
        "grid_blocks",
        "block_threads",
        "cluster_dim_x",
        "cluster_dim_y",
        "cluster_dim_z",
        "sass_expected_opcode",
        "sass_opcode_present",
        "sass_opcode_count",
        "samples",
    ]
    mbarrier_cluster_rows = _async_mbarrier_cluster_artifact_rows(benchmarks, records)
    _write_csv(output_dir / ASYNC_MBARRIER_CLUSTER_NAME, mbarrier_cluster_fields, mbarrier_cluster_rows)

    dsmem_fields = [
        "case",
        "method",
        "status",
        "cycles_min",
        "cycles_median",
        "cycles_p05",
        "cycles_p95",
        "cycles_per_operation_median",
        "payload_instructions",
        "operation_count",
        "iterations",
        "cluster_dim_x",
        "grid_blocks",
        "block_threads",
        "peer_rank",
        "sass_expected_opcode",
        "sass_opcode_present",
        "sass_opcode_count",
        "samples",
    ]
    dsmem_rows = [_async_dsmem_artifact_row(row) for row in _async_dsmem_rows(benchmarks)]
    _write_csv(output_dir / ASYNC_DSMEM_REMOTE_NAME, dsmem_fields, dsmem_rows)

    tma_fields = [
        "case",
        "method",
        "status",
        "cycles_min",
        "cycles_median",
        "cycles_p05",
        "cycles_p95",
        "cycles_per_operation_median",
        "bytes_per_cycle_median",
        "payload_instructions",
        "operation_count",
        "iterations",
        "bytes_per_operation",
        "total_bytes",
        "tensor_rank",
        "global_dim_elements",
        "box_dim_elements",
        "block_threads",
        "sass_expected_opcode",
        "sass_opcode_present",
        "sass_opcode_count",
        "samples",
    ]
    tma_rows = [_async_tma_artifact_row(row) for row in _async_tma_rows(benchmarks)]
    _write_csv(output_dir / ASYNC_TMA_BANDWIDTH_NAME, tma_fields, tma_rows)
    return {
        "copy_sweep": ASYNC_COPY_SWEEP_NAME,
        "mbarrier_cluster": ASYNC_MBARRIER_CLUSTER_NAME,
        "dsmem_remote": ASYNC_DSMEM_REMOTE_NAME,
        "tma_bandwidth": ASYNC_TMA_BANDWIDTH_NAME,
    }


def _memory_rows(records):
    return [row for row in records if row.get("suite") == "memory"]


def _parse_global_pointer_case(case):
    prefix = "global_pointer_chase_"
    if not case.startswith(prefix) or "_stride" not in case:
        return "", ""
    rest = case[len(prefix):]
    size_part, stride_part = rest.split("_stride", 1)
    return size_part.removesuffix("kb"), stride_part.removesuffix("b")


def _parse_shared_pointer_case(case):
    prefix = "shared_pointer_chase_stride"
    if not case.startswith(prefix):
        return ""
    return case[len(prefix):].removesuffix("b")


def _float_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                pass
    return values


def _memory_bandwidth_summary_rows(records):
    grouped = {}
    for row in _memory_rows(records):
        if row.get("method") == "global_bandwidth":
            grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        elapsed = _float_values(rows, "elapsed_ms")
        gbps = _float_values(rows, "gbps")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "operation": first.get("operation", ""),
                "access_pattern": first.get("access_pattern", ""),
                "size_bytes": first.get("size_bytes", ""),
                "bytes": first.get("bytes", ""),
                "iterations": first.get("iterations", ""),
                "blocks": first.get("blocks", ""),
                "threads_per_block": first.get("threads_per_block", ""),
                "samples": len(elapsed),
                "elapsed_ms_min": min(elapsed) if elapsed else "",
                "elapsed_ms_median": statistics.median(elapsed) if elapsed else "",
                "elapsed_ms_p05": percentile(elapsed, 0.05) if elapsed else "",
                "elapsed_ms_p95": percentile(elapsed, 0.95) if elapsed else "",
                "gbps_max": max(gbps) if gbps else "",
                "gbps_median": statistics.median(gbps) if gbps else "",
            }
        )
    return summaries


def _memory_cache_operator_summary_rows(records):
    grouped = {}
    for row in _memory_rows(records):
        if row.get("method") == "cache_operator":
            grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        elapsed = _float_values(rows, "elapsed_ms")
        gbps = _float_values(rows, "gbps")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "cache_operator": first.get("cache_operator", ""),
                "ptx_load_hint": first.get("ptx_load_hint", ""),
                "access_pattern": first.get("access_pattern", ""),
                "size_bytes": first.get("size_bytes", ""),
                "bytes": first.get("bytes", ""),
                "iterations": first.get("iterations", ""),
                "blocks": first.get("blocks", ""),
                "threads_per_block": first.get("threads_per_block", ""),
                "samples": len(elapsed),
                "elapsed_ms_min": min(elapsed) if elapsed else "",
                "elapsed_ms_median": statistics.median(elapsed) if elapsed else "",
                "elapsed_ms_p05": percentile(elapsed, 0.05) if elapsed else "",
                "elapsed_ms_p95": percentile(elapsed, 0.95) if elapsed else "",
                "gbps_max": max(gbps) if gbps else "",
                "gbps_median": statistics.median(gbps) if gbps else "",
                "sass_opcode": first.get("sass_opcode", ""),
            }
        )
    return summaries


def _memory_uvm_summary_rows(records):
    grouped = {}
    for row in _memory_rows(records):
        if row.get("method") == "uvm_coherence":
            grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        cpu_write = _float_values(rows, "cpu_write_ms")
        gpu_elapsed = _float_values(rows, "gpu_elapsed_ms")
        roundtrip = _float_values(rows, "roundtrip_ms")
        gbps = _float_values(rows, "gbps")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "allocation_type": first.get("allocation_type", ""),
                "access_pattern": first.get("access_pattern", ""),
                "support_status": first.get("support_status", ""),
                "size_bytes": first.get("size_bytes", ""),
                "iterations": first.get("iterations", ""),
                "concurrent_managed_access": first.get("concurrent_managed_access", ""),
                "pageable_memory_access_uses_host_page_tables": first.get(
                    "pageable_memory_access_uses_host_page_tables", ""
                ),
                "samples": len(rows),
                "cpu_write_ms_median": statistics.median(cpu_write) if cpu_write else "",
                "gpu_elapsed_ms_median": statistics.median(gpu_elapsed) if gpu_elapsed else "",
                "roundtrip_ms_median": statistics.median(roundtrip) if roundtrip else "",
                "gbps_median": statistics.median(gbps) if gbps else "",
                "notes": "; ".join(
                    sorted(
                        {
                            note
                            for row in rows
                            for note in row.get("notes", [])
                            if isinstance(note, str)
                        }
                    )
                ),
            }
        )
    return summaries


def _csv_cell(value):
    if isinstance(value, (list, tuple)):
        return "; ".join(str(item) for item in value)
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return value


def _memory_pmu_summary_rows(records):
    rows = []
    for row in _memory_rows(records):
        if row.get("method") != "pmu_perf":
            continue
        rows.append(
            {
                "case": row.get("case", ""),
                "method": row.get("method", ""),
                "pmu_scope": row.get("pmu_scope", ""),
                "status": row.get("status", ""),
                "perf_available": row.get("perf_available", ""),
                "module_names": _csv_cell(row.get("module_names", "")),
                "event_count": row.get("event_count", ""),
                "selected_events": _csv_cell(row.get("selected_events", "")),
                "command": _csv_cell(row.get("command", "")),
                "returncode": row.get("returncode", ""),
                "reason": row.get("reason", ""),
                "notes": _csv_cell(row.get("notes", "")),
            }
        )
    return rows


def _memory_capacity_summary_rows(records):
    grouped = {}
    for row in _memory_rows(records):
        if row.get("method") == "capacity_sweep":
            grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        elapsed = _float_values(rows, "elapsed_ms")
        gbps = _float_values(rows, "gbps")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "status": first.get("status", ""),
                "size_bytes": first.get("size_bytes", ""),
                "safe_limit_bytes": first.get("safe_limit_bytes", ""),
                "gpu_free_bytes": first.get("gpu_free_bytes", ""),
                "gpu_total_bytes": first.get("gpu_total_bytes", ""),
                "host_available_bytes": first.get("host_available_bytes", ""),
                "safety_cap_source": first.get("safety_cap_source", ""),
                "samples": len(rows),
                "elapsed_ms_median": statistics.median(elapsed) if elapsed else "",
                "gbps_median": statistics.median(gbps) if gbps else "",
                "reason": first.get("reason", ""),
                "notes": _csv_cell(
                    sorted(
                        {
                            note
                            for row in rows
                            for note in row.get("notes", [])
                            if isinstance(note, str)
                        }
                    )
                ),
            }
        )
    return summaries


def write_memory_artifacts(output_dir, benchmarks, records):
    global_fields = [
        "case",
        "method",
        "size_kb",
        "stride_bytes",
        "cycles_median",
        "cycles_per_instruction_median",
        "sass_opcode_present",
        "samples",
    ]
    shared_fields = [
        "case",
        "method",
        "stride_bytes",
        "cycles_median",
        "cycles_per_instruction_median",
        "sass_opcode_present",
        "samples",
    ]
    bandwidth_fields = [
        "case",
        "method",
        "operation",
        "access_pattern",
        "size_bytes",
        "bytes",
        "iterations",
        "blocks",
        "threads_per_block",
        "samples",
        "elapsed_ms_min",
        "elapsed_ms_median",
        "elapsed_ms_p05",
        "elapsed_ms_p95",
        "gbps_max",
        "gbps_median",
    ]
    cache_operator_fields = [
        "case",
        "method",
        "cache_operator",
        "ptx_load_hint",
        "access_pattern",
        "size_bytes",
        "bytes",
        "iterations",
        "blocks",
        "threads_per_block",
        "samples",
        "elapsed_ms_min",
        "elapsed_ms_median",
        "elapsed_ms_p05",
        "elapsed_ms_p95",
        "gbps_max",
        "gbps_median",
        "sass_opcode",
    ]
    uvm_fields = [
        "case",
        "method",
        "allocation_type",
        "access_pattern",
        "support_status",
        "size_bytes",
        "iterations",
        "concurrent_managed_access",
        "pageable_memory_access_uses_host_page_tables",
        "samples",
        "cpu_write_ms_median",
        "gpu_elapsed_ms_median",
        "roundtrip_ms_median",
        "gbps_median",
        "notes",
    ]
    pmu_fields = [
        "case",
        "method",
        "pmu_scope",
        "status",
        "perf_available",
        "module_names",
        "event_count",
        "selected_events",
        "command",
        "returncode",
        "reason",
        "notes",
    ]
    capacity_fields = [
        "case",
        "method",
        "status",
        "size_bytes",
        "safe_limit_bytes",
        "gpu_free_bytes",
        "gpu_total_bytes",
        "host_available_bytes",
        "safety_cap_source",
        "samples",
        "elapsed_ms_median",
        "gbps_median",
        "reason",
        "notes",
    ]

    global_rows = []
    shared_rows = []
    for row in benchmarks:
        case = row.get("case", "")
        if row.get("method") == "pointer_chase":
            size_kb, stride_bytes = _parse_global_pointer_case(case)
            global_rows.append({**row, "size_kb": size_kb, "stride_bytes": stride_bytes})
        elif row.get("method") == "shared_pointer_chase":
            shared_rows.append({**row, "stride_bytes": _parse_shared_pointer_case(case)})

    _write_csv(output_dir / "memory_hierarchy.csv", global_fields, global_rows)
    _write_csv(output_dir / "shared_bank_conflicts.csv", shared_fields, shared_rows)
    _write_csv(output_dir / "bandwidth_sweep.csv", bandwidth_fields, _memory_bandwidth_summary_rows(records))
    _write_csv(
        output_dir / "cache_operator_sweep.csv",
        cache_operator_fields,
        _memory_cache_operator_summary_rows(records),
    )
    _write_csv(output_dir / "uvm_coherence_sweep.csv", uvm_fields, _memory_uvm_summary_rows(records))
    pmu_rows = _memory_pmu_summary_rows(records)
    _write_csv(output_dir / MEMORY_PMU_CSV_NAME, pmu_fields, pmu_rows)
    pmu_raw_path = output_dir / MEMORY_PMU_RAW_NAME
    if not pmu_raw_path.exists():
        pmu_raw_path.write_text(
            json.dumps({"rows": pmu_rows, "commands": []}, indent=2, sort_keys=True) + "\n"
        )
    _write_csv(
        output_dir / "memory_capacity_sweep.csv",
        capacity_fields,
        _memory_capacity_summary_rows(records),
    )

    return {
        "memory_hierarchy": "memory_hierarchy.csv",
        "shared_bank_conflicts": "shared_bank_conflicts.csv",
        "bandwidth_sweep": "bandwidth_sweep.csv",
        "cache_operator_sweep": "cache_operator_sweep.csv",
        "uvm_coherence_sweep": "uvm_coherence_sweep.csv",
        "pmu_perf": MEMORY_PMU_CSV_NAME,
        "pmu_perf_raw": MEMORY_PMU_RAW_NAME,
        "capacity_sweep": "memory_capacity_sweep.csv",
    }


def _find_cutlass_profiler():
    env_path = os.environ.get("THOR_CUTLASS_PROFILER")
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.exists():
            return candidate

    path = shutil.which("cutlass_profiler")
    if path:
        return Path(path)

    ai_root = Path.home() / "dev" / "ai" / "cutlass"
    for candidate in [
        ROOT / "third_party" / "cutlass" / "build" / "tools" / "profiler" / "cutlass_profiler",
        ROOT / "third_party" / "cutlass" / "build" / "tools" / "profiler" / "cutlass_profiler.exe",
        ai_root / "build-sm110-profiler-small-noref" / "tools" / "profiler" / "cutlass_profiler",
        ai_root / "build-sm110-profiler-small" / "tools" / "profiler" / "cutlass_profiler",
        ai_root / "build-sm110-profiler" / "tools" / "profiler" / "cutlass_profiler",
    ]:
        if candidate.exists():
            return candidate
    return None


def _cutlass_precision(row):
    operation = row.get("Operation", "").lower()
    data_types = " ".join(str(row.get(name, "")).lower() for name in ["A", "B", "C", "D"])
    if "bf16" in operation or "bf16" in data_types:
        return "bf16"
    if "tf32" in operation or "tf32" in data_types:
        return "tf32"
    if "s8" in operation or "s8" in data_types or "int8" in operation:
        return "int8"
    if "f16" in operation or "f16" in data_types:
        return "fp16"
    return "unknown"


def _float_value(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _format_float(value):
    number = _float_value(value)
    if number is None:
        return ""
    return f"{number:.6g}"


def _parse_cutlass_profiler_csv(csv_path, arch):
    rows = []
    with Path(csv_path).open(newline="") as stream:
        for source in csv.DictReader(stream):
            runtime_ms = _float_value(source.get("Runtime"))
            gflops = _float_value(source.get("GFLOPs"))
            status = source.get("Status", "unknown").lower()
            measured = status == "success" and runtime_ms and runtime_ms > 0 and gflops and gflops > 0
            row_status = "measured" if measured else ("available_probe" if status == "success" else status)
            throughput_tflops = _format_float(gflops / 1000.0) if gflops is not None else ""
            shape = ",".join(
                f"{dim}={source.get(dim, '')}" for dim in ["m", "n", "k"] if source.get(dim, "") != ""
            )
            disposition = source.get("Disposition", "")
            notes = "bounded CUTLASS profiler GEMM run"
            if disposition:
                notes += f"; disposition={disposition}"
            rows.append(
                {
                    "status": row_status,
                    "arch": arch,
                    "kernel": source.get("Operation", ""),
                    "precision": _cutlass_precision(source),
                    "shape": shape,
                    "throughput_tflops": throughput_tflops,
                    "runtime_ms": _format_float(runtime_ms),
                    "gflops": _format_float(gflops),
                    "bytes": source.get("Bytes", ""),
                    "flops": source.get("Flops", ""),
                    "disposition": disposition,
                    "sass_expected_opcode": "",
                    "sass_opcode_present": "",
                    "sass_opcode_count": "",
                    "source": "cutlass_profiler",
                    "notes": notes,
                }
            )
    return rows


def _find_cutlass_blackwell_example(config):
    env_path = os.environ.get(config["env_var"])
    if env_path:
        candidate = Path(env_path).expanduser()
        if candidate.exists():
            return candidate

    ai_root = Path.home() / "dev" / "ai" / "cutlass"
    for build_dir in config["build_dirs"]:
        for root in [ai_root, ROOT / "third_party" / "cutlass"]:
            base = root / build_dir / "examples" / config["example_dir"]
            for suffix in ["", ".exe"]:
                candidate = base / f"{config['binary']}{suffix}"
                if candidate.exists():
                    return candidate
    return None


def _find_cutlass_blackwell_fp8_example():
    return _find_cutlass_blackwell_example(CUTLASS_BLACKWELL_EXAMPLES["fp8"])


def _parse_problem_shape(text):
    match = re.search(r"Problem Size:\s*(\d+)x(\d+)x(\d+)(?:x(\d+))?", text)
    if not match:
        return ("", "", "", "")
    m, n, k, batch = match.groups()
    return (m, n, k, batch or "")


def _parse_blackwell_example_output(text, arch, binary, config, sass_opcode_count=0):
    m, n, k, batch = _parse_problem_shape(text)
    runtime_match = re.search(r"Avg runtime:\s*([0-9.eE+-]+)\s*ms", text)
    gflops_match = re.search(r"GFLOPS:\s*([0-9.eE+-]+)", text)
    passed = "Disposition: Passed" in text
    runtime_ms = _float_value(runtime_match.group(1) if runtime_match else None)
    gflops = _float_value(gflops_match.group(1) if gflops_match else None)
    measured = passed and runtime_ms and runtime_ms > 0 and gflops and gflops > 0
    shape = ",".join(f"{label}={value}" for label, value in [("m", m), ("n", n), ("k", k)] if value)
    notes = config["notes"]
    if batch:
        notes += f"; batch={batch}"
    if sass_opcode_count:
        notes += f"; SASS {config['sass_opcode']} present"
    return {
        "status": "measured" if measured else "error",
        "arch": arch,
        "kernel": str(binary),
        "precision": config["precision"],
        "shape": shape,
        "throughput_tflops": _format_float(gflops / 1000.0) if gflops is not None else "",
        "runtime_ms": _format_float(runtime_ms),
        "gflops": _format_float(gflops),
        "bytes": "",
        "flops": str(int(2 * int(m) * int(n) * int(k))) if m and n and k else "",
        "disposition": "passed" if passed else "failed",
        "sass_expected_opcode": config["sass_opcode"],
        "sass_opcode_present": bool(sass_opcode_count),
        "sass_opcode_count": sass_opcode_count,
        "source": config["source"],
        "notes": notes,
    }


def _parse_blackwell_fp8_example_output(text, arch, binary, sass_opcode_count=0):
    return _parse_blackwell_example_output(
        text,
        arch,
        binary,
        CUTLASS_BLACKWELL_EXAMPLES["fp8"],
        sass_opcode_count,
    )


def _collect_binary_sass_opcode_count(binary, opcode, output_path):
    if not shutil.which("cuobjdump"):
        return 0
    run = run_command(["cuobjdump", "--dump-sass", str(binary)], cwd=ROOT, timeout=120)
    Path(output_path).write_text(run["stdout"] + run["stderr"])
    if run["returncode"] != 0:
        return 0
    return run["stdout"].count(opcode)


def _run_cutlass_blackwell_example(output_dir, arch, binary, config):
    run = run_command(
        [str(binary)] + config["args"],
        cwd=ROOT,
        timeout=120,
    )
    write_command_log(output_dir / f"{config['log_stem']}.log", run)
    opcode_count = _collect_binary_sass_opcode_count(
        binary,
        config["sass_opcode"],
        output_dir / f"{config['log_stem']}.sass",
    )
    return [_parse_blackwell_example_output(run["stdout"], arch, binary, config, opcode_count)]


def collect_blackwell_fp8_example_row(output_dir, arch, dry_run=False):
    if dry_run:
        return []
    config = CUTLASS_BLACKWELL_EXAMPLES["fp8"]
    binary = _find_cutlass_blackwell_fp8_example()
    if binary is None:
        return []
    return _run_cutlass_blackwell_example(output_dir, arch, binary, config)


def collect_blackwell_narrow_example_rows(output_dir, dry_run=False):
    if dry_run:
        return []
    rows = []
    for key in ["nvfp4", "mxfp8_mxfp4", "nvfp4_sparse", "mxfp8_mxfp6"]:
        config = CUTLASS_BLACKWELL_EXAMPLES[key]
        binary = _find_cutlass_blackwell_example(config)
        if binary is None:
            continue
        rows.extend(_run_cutlass_blackwell_example(output_dir, config["arch"], binary, config))
    return rows


def collect_tensorcore_cutlass_rows(output_dir, arch, dry_run=False):
    if dry_run:
        return [
            {
                "status": "not_run",
                "arch": arch,
                "kernel": "",
                "precision": "",
                "shape": "",
                "throughput_tflops": "",
                "runtime_ms": "",
                "gflops": "",
                "bytes": "",
                "flops": "",
                "disposition": "",
                "sass_expected_opcode": "",
                "sass_opcode_present": "",
                "sass_opcode_count": "",
                "source": "",
                "notes": "dry-run; CUTLASS profiler was not executed",
            }
        ]

    profiler = _find_cutlass_profiler()
    blackwell_rows = collect_blackwell_fp8_example_row(output_dir, "sm_110a", dry_run)
    blackwell_rows.extend(collect_blackwell_narrow_example_rows(output_dir, dry_run))
    if profiler is None:
        rows = [
            {
                "status": "unavailable",
                "arch": arch,
                "kernel": "",
                "precision": "",
                "shape": "",
                "throughput_tflops": "",
                "runtime_ms": "",
                "gflops": "",
                "bytes": "",
                "flops": "",
                "disposition": "",
                "sass_expected_opcode": "",
                "sass_opcode_present": "",
                "sass_opcode_count": "",
                "source": "",
                "notes": "cutlass_profiler command not found",
            }
        ]
        return rows + blackwell_rows

    output_prefix = output_dir / "cutlass_profiler_probe"
    csv_path = output_prefix.with_suffix(".gemm.csv")
    if csv_path.exists():
        csv_path.unlink()
    run = run_command(
        [
            str(profiler),
            "--mode=profile",
            "--operation=Gemm",
            f"--kernels={','.join(CUTLASS_PROFILER_KERNELS)}",
            f"--m={CUTLASS_PROFILER_SHAPE['m']}",
            f"--n={CUTLASS_PROFILER_SHAPE['n']}",
            f"--k={CUTLASS_PROFILER_SHAPE['k']}",
            "--profiling-iterations=3",
            "--warmup-iterations=1",
            "--verification-enabled=false",
            "--providers=cutlass",
            f"--output={output_prefix}",
        ],
        cwd=ROOT,
        timeout=180,
    )
    write_command_log(output_dir / "cutlass_profiler_probe.log", run)
    if csv_path.exists():
        rows = _parse_cutlass_profiler_csv(csv_path, arch)
        if rows:
            return rows + blackwell_rows

    status = "available_probe" if run["returncode"] == 0 else "error"
    notes = (
        "CUTLASS profiler ran but no measured CSV rows were parsed"
        if status == "available_probe"
        else "CUTLASS profiler profile command failed"
    )
    return [
        {
            "status": status,
            "arch": arch,
            "kernel": str(profiler),
            "precision": "",
            "shape": "",
            "throughput_tflops": "",
            "runtime_ms": "",
            "gflops": "",
            "bytes": "",
            "flops": "",
            "disposition": "",
            "sass_expected_opcode": "",
            "sass_opcode_present": "",
            "sass_opcode_count": "",
            "source": "",
            "notes": notes,
        }
    ] + blackwell_rows


def _tensorcore_rows(benchmarks):
    return [
        row
        for row in benchmarks
        if "tensorcore" in row.get("case", "") or row.get("method") == "wmma_mma_sync"
    ]


def _tensorcore_status_rows(records):
    return [
        row
        for row in records
        if "tensorcore" in row.get("case", "")
        and "cycles" not in row
        and row.get("status")
    ]


def _tensorcore_precision(row):
    if row.get("precision"):
        return str(row["precision"]).lower()
    case = row.get("case", "").lower()
    if "fp16" in case:
        return "fp16"
    if "bf16" in case:
        return "bf16"
    if "tf32" in case:
        return "tf32"
    if "int8" in case:
        return "int8"
    if "fp8" in case:
        return "fp8"
    return "unknown"


def _tensorcore_api(row):
    if "wmma" in row.get("case", "").lower() or row.get("method") == "wmma_mma_sync":
        return "wmma"
    return "unknown"


def _tensorcore_shape(row, dim):
    value = row.get(f"shape_{dim}")
    if value not in {None, ""}:
        return value
    case = row.get("case", "")
    if "wmma_tf32" in case:
        return {"m": 16, "n": 16, "k": 8}[dim]
    if "wmma_fp16" in case or "wmma_bf16" in case or "wmma_int8" in case:
        return 16
    return ""


def _feature_label(precision):
    return {
        "fp16": "FP16 WMMA",
        "bf16": "BF16 WMMA",
        "tf32": "TF32 WMMA",
        "int8": "INT8 WMMA",
        "fp8": "FP8 WMMA",
    }.get(precision, precision.upper())


def _cutlass_blackwell_feature_label(row):
    source = row.get("source", "")
    if source == "cutlass_example_70_blackwell_fp8_gemm":
        return "CUTLASS Blackwell FP8"
    if source == "cutlass_example_72a_blackwell_nvfp4_bf16_gemm":
        return "CUTLASS Blackwell NVFP4"
    if source == "cutlass_example_72c_blackwell_mixed_mxfp8_mxfp4_bf16_gemm":
        return "CUTLASS Blackwell MXFP8/MXFP4"
    if source == "cutlass_example_84a_blackwell_nvfp4_bf16_sparse_gemm":
        return "CUTLASS Blackwell NVFP4 Sparse"
    if source == "cutlass_derived_72d_blackwell_mixed_mxfp8_mxfp6_bf16_gemm":
        return "CUTLASS-derived Blackwell MXFP8/MXFP6"
    if source.startswith("cutlass_example_") and "sparse" in source:
        return "CUTLASS Blackwell Sparse"
    return ""


def _cutlass_feature_present(cutlass_rows, feature):
    active_statuses = {"supported", "measured", "available_probe"}
    for row in cutlass_rows:
        if row.get("status") not in active_statuses:
            continue
        precision = str(row.get("precision", "")).lower()
        source = str(row.get("source", "")).lower()
        notes = str(row.get("notes", "")).lower()
        haystack = " ".join([precision, source, notes])
        if feature == "mx" and "mx" in haystack:
            return True
        if feature == "sparse" and "sparse" in haystack:
            return True
        if precision == feature or feature in source:
            return True
    return False


def _feature_status_for_precision(precision, rows):
    matching = [row for row in rows if _tensorcore_precision(row) == precision]
    if not matching:
        return ("pending", "No probe rows recorded", "Requires compile/runtime/SASS/correctness coverage before conclusions.")
    supported = [row for row in matching if row.get("status", "supported") == "supported"]
    if supported:
        opcode = "SASS evidence" if any(row.get("sass_opcode_present") for row in supported) else "row recorded"
        correct = "correct" if all(row.get("correct", True) for row in supported) else "correctness failed"
        return (
            "measured_probe",
            f"{len(supported)} row(s), {opcode}, {correct}",
            "Bounded single WMMA probe only.",
        )
    status = matching[0].get("status", "unknown")
    reason = matching[0].get("reason") or "; ".join(matching[0].get("notes", []))
    notes = "Explicit status row; no performance conclusion."
    if matching[0].get("official_platform_status") == "supported":
        notes = (
            "Official Jetson Thor material lists platform support; this row only covers "
            f"{matching[0].get('support_scope', 'this API path')}."
        )
    return (status, reason or "status row recorded", notes)


def write_tensorcore_artifacts(output_dir, benchmarks, raw_records=None, cutlass_rows=None):
    rows = _tensorcore_rows(benchmarks)
    status_rows = _tensorcore_status_rows(raw_records or [])
    feature_rows = rows + status_rows
    latency_fields = [
        "case",
        "method",
        "api",
        "precision",
        "shape_m",
        "shape_n",
        "shape_k",
        "status",
        "support_stage",
        "support_scope",
        "official_platform_status",
        "official_reference_url",
        "reason",
        "cycles_median",
        "cycles_per_instruction_median",
        "payload_instructions",
        "sass_expected_opcode",
        "sass_opcode_present",
        "sass_opcode_count",
        "samples",
        "correct",
    ]
    latency_rows = []
    for row in rows:
        latency_rows.append(
            {
                **row,
                "api": _tensorcore_api(row),
                "precision": _tensorcore_precision(row),
                "shape_m": _tensorcore_shape(row, "m"),
                "shape_n": _tensorcore_shape(row, "n"),
                "shape_k": _tensorcore_shape(row, "k"),
                "status": row.get("status", "supported"),
            }
        )
    for row in status_rows:
        latency_rows.append(
            {
                **row,
                "api": _tensorcore_api(row),
                "precision": _tensorcore_precision(row),
                "shape_m": _tensorcore_shape(row, "m"),
                "shape_n": _tensorcore_shape(row, "n"),
                "shape_k": _tensorcore_shape(row, "k"),
            }
        )

    _write_csv(output_dir / TENSORCORE_LATENCY_NAME, latency_fields, latency_rows)
    if cutlass_rows is None:
        cutlass_rows = [
            {
                "status": "not_run",
                "arch": "",
                "kernel": "",
                "precision": "",
                "shape": "",
                "throughput_tflops": "",
                "runtime_ms": "",
                "gflops": "",
                "bytes": "",
                "flops": "",
                "disposition": "",
                "sass_expected_opcode": "",
                "sass_opcode_present": "",
                "sass_opcode_count": "",
                "source": "",
                "notes": "CUTLASS profiler is not integrated in this bounded tensorcore slice.",
            }
        ]
    _write_csv(
        output_dir / TENSORCORE_CUTLASS_NAME,
        [
            "status",
            "arch",
            "kernel",
            "precision",
            "shape",
            "throughput_tflops",
            "runtime_ms",
            "gflops",
            "bytes",
            "flops",
            "disposition",
            "sass_expected_opcode",
            "sass_opcode_present",
            "sass_opcode_count",
            "source",
            "notes",
        ],
        cutlass_rows,
    )

    matrix_lines = [
        "# TensorCore Feature Matrix",
        "",
        "| Feature | Status | Evidence | Notes |",
        "|---|---|---|---|",
    ]
    for precision in ["fp16", "bf16", "tf32", "int8", "fp8"]:
        status, evidence, notes = _feature_status_for_precision(precision, feature_rows)
        matrix_lines.append(
            f"| {_feature_label(precision)} | {status} | {evidence} | {notes} |"
        )
    for feature_key, feature in [
        ("fp6", "FP6"),
        ("fp4", "FP4"),
        ("mx", "MX/block-scale"),
        ("sparse", "Sparse"),
    ]:
        if not _cutlass_feature_present(cutlass_rows, feature_key):
            matrix_lines.append(
                f"| {feature} | pending | Not measured in this bounded slice | Requires compile/runtime/SASS/correctness coverage before conclusions. |"
            )
    for cutlass_row in cutlass_rows:
        status = cutlass_row.get("status", "unknown")
        notes = cutlass_row.get("notes", "")
        precision = cutlass_row.get("precision", "")
        throughput = cutlass_row.get("throughput_tflops", "")
        source = cutlass_row.get("source", "")
        opcode = cutlass_row.get("sass_expected_opcode", "")
        opcode_count = cutlass_row.get("sass_opcode_count", "")
        blackwell_feature = _cutlass_blackwell_feature_label(cutlass_row)
        if blackwell_feature:
            evidence_parts = ["precision=fp8"]
            if precision:
                evidence_parts = [f"precision={precision}"]
            if throughput:
                evidence_parts.append(f"throughput_tflops={throughput}")
            if opcode:
                evidence_parts.append(f"{opcode} count={opcode_count}")
            evidence = ", ".join(evidence_parts)
            matrix_lines.append(
                f"| {blackwell_feature} | {status} | {evidence} | Blackwell TCGen05 Tensor Core path; complements WMMA API status. |"
            )
            continue
        evidence = f"precision={precision}, throughput_tflops={throughput}" if throughput else notes
        matrix_lines.append(
            f"| CUTLASS profiler | {status} | {evidence or 'status row recorded'} | Bounded profiler availability/performance status. |"
        )
    matrix_lines.append("")
    (output_dir / TENSORCORE_FEATURE_MATRIX_NAME).write_text("\n".join(matrix_lines))

    return {
        "feature_matrix": TENSORCORE_FEATURE_MATRIX_NAME,
        "latency_throughput": TENSORCORE_LATENCY_NAME,
        "cutlass_profiler_best": TENSORCORE_CUTLASS_NAME,
    }


def _power_probe_rows(records):
    return [row for row in records if row.get("suite") == "power"]


def _power_probe_summary_rows(records):
    grouped = {}
    for row in records:
        if row.get("suite", "power") != "power":
            continue
        grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        elapsed = _power_float_values(rows, "elapsed_ms")
        active_sms = _power_float_values(rows, "active_sm_count")
        launches = _power_float_values(rows, "kernel_launches")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "workload_class": first.get("workload_class", ""),
                "blocks": first.get("blocks", ""),
                "threads_per_block": first.get("threads_per_block", ""),
                "payload_iterations": first.get("payload_iterations", ""),
                "samples": len(rows),
                "elapsed_ms_min": min(elapsed) if elapsed else first.get("elapsed_ms_min", ""),
                "elapsed_ms_median": statistics.median(elapsed)
                if elapsed
                else first.get("elapsed_ms_median", ""),
                "elapsed_ms_p05": percentile(elapsed, 0.05) if elapsed else first.get("elapsed_ms_p05", ""),
                "elapsed_ms_p95": percentile(elapsed, 0.95) if elapsed else first.get("elapsed_ms_p95", ""),
                "active_sm_count": max(active_sms) if active_sms else first.get("active_sm_count", ""),
                "device_sm_count": first.get("device_sm_count", ""),
                "kernel_launches": sum(launches) if launches else first.get("kernel_launches", ""),
                "valid": all(bool(row.get("valid", True)) for row in rows),
                "notes": _workload_notes(rows),
            }
        )
    return summaries


def write_power_artifacts(output_dir, rows, guard_events, active_sm_rows=None, rail_rows=None, empirical_model=None):
    active_sm_rows = active_sm_rows or []
    rail_rows = rail_rows or []
    empirical_model = empirical_model or fit_power_empirical_model(rows)
    fields = [
        "phase",
        "source",
        "sample_count",
        "workload_class",
        "active_sm_count",
        "device_sm_count",
        "kernel_launches",
        "vdd_gpu_mw_min",
        "vdd_gpu_mw_median",
        "vdd_gpu_mw_max",
        "gr3d_util_pct_median",
        "gr3d_freq_mhz_median",
        "emc_util_pct_median",
        "emc_freq_mhz_median",
        "gpu_temp_c_max",
        "cpu_temp_c_max",
        "soc_temp_c_max",
        "hwmon_rail_count",
        "hwmon_rail_names",
        "rail_total_mw_min",
        "rail_total_mw_median",
        "rail_total_mw_max",
        "load_command",
        "load_returncode",
        "valid",
        "notes",
    ]
    _write_csv(output_dir / POWER_MODEL_NAME, fields, rows)
    power_probe_fields = [
        "case",
        "method",
        "workload_class",
        "blocks",
        "threads_per_block",
        "payload_iterations",
        "samples",
        "elapsed_ms_min",
        "elapsed_ms_median",
        "elapsed_ms_p05",
        "elapsed_ms_p95",
        "active_sm_count",
        "device_sm_count",
        "kernel_launches",
        "valid",
        "notes",
    ]
    summaries = _power_probe_summary_rows(active_sm_rows)
    active_sm_summaries = [
        row for row in summaries if row.get("method") == "active_sm_scaling"
    ]
    workload_summaries = [
        row for row in summaries if row.get("method") == "workload_class_probe"
    ]
    _write_csv(output_dir / POWER_ACTIVE_SM_NAME, power_probe_fields, active_sm_summaries)
    _write_csv(output_dir / POWER_WORKLOAD_CLASSES_NAME, power_probe_fields, workload_summaries)
    rail_fields = [
        "phase",
        "sample_point",
        "status",
        "rail_count",
        "rail_total_mw",
        "hwmon",
        "hwmon_name",
        "rail_label",
        "input",
        "power_mw",
        "notes",
    ]
    _write_csv(output_dir / POWER_RAIL_AGGREGATION_NAME, rail_fields, rail_rows)
    (output_dir / POWER_EMPIRICAL_MODEL_NAME).write_text(
        json.dumps(empirical_model, indent=2, sort_keys=True) + "\n"
    )
    with (output_dir / THERMAL_GUARD_NAME).open("w") as stream:
        for event in guard_events:
            stream.write(json.dumps(event, sort_keys=True) + "\n")
    return {
        "power_model": POWER_MODEL_NAME,
        "thermal_guard_log": THERMAL_GUARD_NAME,
        "active_sm_scaling": POWER_ACTIVE_SM_NAME,
        "workload_classes": POWER_WORKLOAD_CLASSES_NAME,
        "rail_aggregation": POWER_RAIL_AGGREGATION_NAME,
        "empirical_model": POWER_EMPIRICAL_MODEL_NAME,
    }


def _power_float_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                pass
    return values


def _power_max(rows, key):
    values = _power_float_values(rows, key)
    return max(values) if values else ""


def _power_number(row, key):
    value = row.get(key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _median_or_empty(values):
    return statistics.median(values) if values else ""


def _power_value_for_model(row, preferred_key=None):
    keys = [preferred_key] if preferred_key else []
    keys.extend(["rail_total_mw_median", "vdd_gpu_mw_median"])
    for key in keys:
        if not key:
            continue
        value = _power_number(row, key)
        if value is not None:
            return value, key
    return None, ""


def fit_power_empirical_model(rows):
    model_name = "P = P_idle + alpha_active_sm * active_sm + beta_workload_class"
    rows = rows or []
    power_source = "vdd_gpu_mw_median" if any(
        _power_number(row, "vdd_gpu_mw_median") is not None for row in rows
    ) else "rail_total_mw_median"
    idle_values = []
    fit_rows = []
    for row in rows:
        if row.get("valid") is False:
            continue
        value, source = _power_value_for_model(row, power_source)
        if value is None:
            continue
        phase = str(row.get("phase", ""))
        if phase == "idle_baseline":
            idle_values.append(value)
        active_sm = _power_number(row, "active_sm_count")
        workload_class = row.get("workload_class")
        if active_sm is not None and workload_class:
            fit_rows.append(
                {
                    "phase": phase,
                    "power_mw": value,
                    "active_sm_count": active_sm,
                    "workload_class": str(workload_class),
                    "source": source,
                }
            )
    active_points = [row for row in fit_rows if row["workload_class"] == "alu"]
    distinct_active = {row["active_sm_count"] for row in active_points}
    if not idle_values or len(distinct_active) < 2 or not fit_rows:
        return {
            "status": "insufficient_data",
            "model": model_name,
            "power_source": power_source,
            "coefficients": {},
            "fit_rows": len(fit_rows),
            "reason": "need idle baseline, at least two ALU active-SM points, and workload-class rows",
            "notes": [
                "Empirical power model is not fitted; missing bounded phase-row evidence.",
                "This model is empirical and not a hardware truth.",
            ],
        }

    p_idle = statistics.median(idle_values)
    xs = [row["active_sm_count"] for row in active_points]
    ys = [row["power_mw"] - p_idle for row in active_points]
    x_mean = statistics.mean(xs)
    y_mean = statistics.mean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    alpha = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denom if denom else 0.0
    beta_workload = {}
    for workload_class in sorted({row["workload_class"] for row in fit_rows}):
        residuals = [
            row["power_mw"] - p_idle - alpha * row["active_sm_count"]
            for row in fit_rows
            if row["workload_class"] == workload_class
        ]
        beta_workload[workload_class] = statistics.median(residuals)
    return {
        "status": "fit",
        "model": model_name,
        "power_source": power_source,
        "coefficients": {
            "p_idle_mw": p_idle,
            "alpha_active_sm_mw": alpha,
            "beta_workload_mw": beta_workload,
        },
        "fit_rows": len(fit_rows),
        "active_sm_points": sorted(distinct_active),
        "workload_classes": sorted(beta_workload),
        "notes": [
            "Fit uses bounded tegrastats/hwmon phase medians and active-SM/workload metadata.",
            "This is an empirical model, not hardware truth.",
        ],
    }


def _read_text_file(path):
    try:
        return path.read_text(errors="replace").strip()
    except OSError:
        return ""


def _hwmon_candidate_paths():
    patterns = [
        Path("/sys/bus/i2c/devices").glob("*/hwmon/hwmon*"),
        Path("/sys/bus/i2c/devices").glob("*/hwmon*"),
        Path("/sys/class/hwmon").glob("hwmon*"),
    ]
    seen = set()
    paths = []
    for pattern in patterns:
        for path in pattern:
            try:
                key = str(path.resolve())
            except OSError:
                key = str(path)
            if key in seen:
                continue
            seen.add(key)
            paths.append(path)
    return paths


def _read_hwmon_power_rails():
    rails = []
    for hwmon in _hwmon_candidate_paths():
        name = _read_text_file(hwmon / "name") or hwmon.name
        for input_path in sorted(hwmon.glob("power*_input")):
            try:
                value_uw = float(input_path.read_text(errors="replace").strip())
            except (OSError, ValueError):
                continue
            label_path = input_path.with_name(input_path.name.replace("_input", "_label"))
            label = _read_text_file(label_path) or input_path.name
            rails.append(
                {
                    "hwmon": str(hwmon),
                    "hwmon_name": name,
                    "rail_label": label,
                    "input": input_path.name,
                    "power_mw": value_uw / 1000.0,
                }
            )
    return rails


def _power_rail_snapshot_rows(phase, sample_point, rails):
    if not rails:
        return [
            {
                "phase": phase,
                "sample_point": sample_point,
                "status": "unavailable",
                "rail_count": 0,
                "rail_total_mw": "",
                "hwmon": "",
                "hwmon_name": "",
                "rail_label": "",
                "input": "",
                "power_mw": "",
                "notes": "no readable hwmon power*_input rails found under /sys/bus/i2c/devices or /sys/class/hwmon",
            }
        ]
    total_mw = sum(float(rail.get("power_mw", 0.0)) for rail in rails)
    rows = []
    for rail in rails:
        rows.append(
            {
                "phase": phase,
                "sample_point": sample_point,
                "status": "measured",
                "rail_count": len(rails),
                "rail_total_mw": total_mw,
                "hwmon": rail.get("hwmon", ""),
                "hwmon_name": rail.get("hwmon_name", ""),
                "rail_label": rail.get("rail_label", ""),
                "input": rail.get("input", ""),
                "power_mw": rail.get("power_mw", ""),
                "notes": "",
            }
        )
    return rows


def _power_rail_summary(rail_rows):
    totals = []
    seen_totals = set()
    rail_count = 0
    rail_names = set()
    for row in rail_rows or []:
        try:
            rail_count = max(rail_count, int(float(row.get("rail_count") or 0)))
        except (TypeError, ValueError):
            pass
        label = row.get("rail_label")
        if label:
            rail_names.add(str(label))
        if row.get("status") != "measured":
            continue
        value = _power_number(row, "rail_total_mw")
        if value is None:
            continue
        key = (row.get("sample_point"), value)
        if key in seen_totals:
            continue
        seen_totals.add(key)
        totals.append(value)
    return {
        "rail_count": rail_count,
        "rail_names": ";".join(sorted(rail_names)),
        "total_min": min(totals) if totals else "",
        "total_median": statistics.median(totals) if totals else "",
        "total_max": max(totals) if totals else "",
    }


def _summarize_power_phase(phase, records, rail_rows, load_result, available, notes):
    vdd_gpu = _power_float_values(records, "vdd_gpu_mw")
    gr3d_util = _power_float_values(records, "gr3d_util_pct")
    gr3d_freq = _power_float_values(records, "gr3d_freq_mhz")
    emc_util = _power_float_values(records, "emc_util_pct")
    emc_freq = _power_float_values(records, "emc_freq_mhz")
    rail_summary = _power_rail_summary(rail_rows)
    row = {
        "phase": phase,
        "source": "tegrastats" if available else "unavailable",
        "sample_count": len(records),
        "vdd_gpu_mw_min": min(vdd_gpu) if vdd_gpu else "",
        "vdd_gpu_mw_median": statistics.median(vdd_gpu) if vdd_gpu else "",
        "vdd_gpu_mw_max": max(vdd_gpu) if vdd_gpu else "",
        "gr3d_util_pct_median": statistics.median(gr3d_util) if gr3d_util else "",
        "gr3d_freq_mhz_median": statistics.median(gr3d_freq) if gr3d_freq else "",
        "emc_util_pct_median": statistics.median(emc_util) if emc_util else "",
        "emc_freq_mhz_median": statistics.median(emc_freq) if emc_freq else "",
        "gpu_temp_c_max": _power_max(records, "gpu_temp_c"),
        "cpu_temp_c_max": _power_max(records, "cpu_temp_c"),
        "soc_temp_c_max": _power_max(records, "soc_temp_c"),
        "hwmon_rail_count": rail_summary["rail_count"],
        "hwmon_rail_names": rail_summary["rail_names"],
        "rail_total_mw_min": rail_summary["total_min"],
        "rail_total_mw_median": rail_summary["total_median"],
        "rail_total_mw_max": rail_summary["total_max"],
        "load_command": " ".join(load_result.get("cmd", [])) if load_result else "",
        "load_returncode": load_result.get("returncode", "") if load_result else "",
        "notes": "; ".join(note for note in notes if note),
    }
    throttling = any("throt" in record.get("raw", "").lower() for record in records)
    threshold_c = float(os.environ.get("THOR_POWER_MAX_GPU_TEMP_C", "85"))
    gpu_temp = row["gpu_temp_c_max"]
    over_temp = isinstance(gpu_temp, (int, float)) and gpu_temp >= threshold_c
    row["valid"] = not throttling and not over_temp
    event = {
        "event": "thermal_guard",
        "phase": phase,
        "valid": row["valid"],
        "gpu_temp_c_max": gpu_temp,
        "threshold_c": threshold_c,
        "throttling_observed": throttling,
        "over_temp_observed": over_temp,
        "notes": row["notes"],
    }
    return row, event


def _thermal_guard_invalid(event):
    return event.get("event") == "thermal_guard" and event.get("valid") is False


def _thermal_guard_stop_reason(event):
    phase = event.get("phase", "unknown")
    reasons = []
    if event.get("throttling_observed"):
        reasons.append("throttling observed")
    threshold = event.get("threshold_c")
    temp = event.get("gpu_temp_c_max")
    if isinstance(temp, (int, float)) and isinstance(threshold, (int, float)) and temp >= threshold:
        reasons.append(f"gpu_temp_c_max {temp} >= threshold_c {threshold}")
    if not reasons:
        reasons.append("thermal guard event marked invalid")
    return f"thermal guard invalidated {phase}: {'; '.join(reasons)}"


def _thermal_guard_stop_event(event):
    return {
        "event": "thermal_guard_stop",
        "phase": event.get("phase", "unknown"),
        "valid": False,
        "stopped_early": True,
        "reason": _thermal_guard_stop_reason(event),
        "gpu_temp_c_max": event.get("gpu_temp_c_max", ""),
        "threshold_c": event.get("threshold_c", ""),
        "throttling_observed": bool(event.get("throttling_observed")),
        "over_temp_observed": bool(event.get("over_temp_observed")),
    }


def summarize_thermal_guard_events(events):
    guard_events = [event for event in events if event.get("event") == "thermal_guard"]
    invalid_events = [event for event in guard_events if event.get("valid") is False]
    stop_events = [event for event in events if event.get("event") == "thermal_guard_stop"]
    temps = [
        event.get("gpu_temp_c_max")
        for event in guard_events
        if isinstance(event.get("gpu_temp_c_max"), (int, float))
    ]
    thresholds = [
        event.get("threshold_c")
        for event in guard_events
        if isinstance(event.get("threshold_c"), (int, float))
    ]
    invalid_phases = []
    for event in invalid_events:
        phase = event.get("phase")
        if phase and phase not in invalid_phases:
            invalid_phases.append(phase)
    over_temp = any(bool(event.get("over_temp_observed")) for event in invalid_events)
    if not over_temp:
        over_temp = any(
            isinstance(event.get("gpu_temp_c_max"), (int, float))
            and isinstance(event.get("threshold_c"), (int, float))
            and event.get("gpu_temp_c_max") >= event.get("threshold_c")
            for event in invalid_events
        )
    return {
        "enforced": True,
        "valid": not invalid_events,
        "event_count": len(guard_events),
        "total_event_count": len(events),
        "invalid_event_count": len(invalid_events),
        "invalid_phases": invalid_phases,
        "gpu_temp_c_max": max(temps) if temps else "",
        "threshold_c": max(thresholds) if thresholds else "",
        "throttling_observed": any(bool(event.get("throttling_observed")) for event in invalid_events),
        "over_temp_observed": over_temp,
        "stopped_early": bool(stop_events),
        "stop_reason": stop_events[-1].get("reason", "") if stop_events else "",
    }


def _power_probe_metadata(path):
    if not path:
        return {}
    records = load_json_records(path)
    if not records:
        return {}
    metadata = {}
    workload_classes = sorted(
        {str(row.get("workload_class")) for row in records if row.get("workload_class")}
    )
    if workload_classes:
        metadata["workload_class"] = "+".join(workload_classes)
    active_sms = _power_float_values(records, "active_sm_count")
    device_sms = _power_float_values(records, "device_sm_count")
    launches = _power_float_values(records, "kernel_launches")
    if active_sms:
        metadata["active_sm_count"] = max(active_sms)
    if device_sms:
        metadata["device_sm_count"] = max(device_sms)
    if launches:
        metadata["kernel_launches"] = sum(launches)
    return metadata


def _collect_tegrastats_phase(
    output_dir,
    phase,
    duration_sec,
    load_command=None,
    phase_metadata=None,
):
    log_path = output_dir / f"power_{phase}_tegrastats.log"
    notes = []
    load_result = None
    phase_metadata = dict(phase_metadata or {})
    load_output = phase_metadata.pop("load_output", None)
    rail_rows = _power_rail_snapshot_rows(phase, "start", _read_hwmon_power_rails())
    if not shutil.which("tegrastats"):
        log_path.write_text("tegrastats unavailable\n")
        if load_command:
            load_result = run_command(load_command, cwd=ROOT, timeout=max(duration_sec + 15, 30))
            write_command_log(output_dir / f"power_{phase}.load.log", load_result)
        rail_rows.extend(_power_rail_snapshot_rows(phase, "end", _read_hwmon_power_rails()))
        row, event = _summarize_power_phase(
            phase,
            [],
            rail_rows,
            load_result,
            False,
            ["tegrastats unavailable"],
        )
        row.update(phase_metadata)
        row.update(_power_probe_metadata(load_output))
        event.update({key: row.get(key) for key in ["workload_class", "active_sm_count", "device_sm_count", "kernel_launches"] if row.get(key) != ""})
        return row, event, rail_rows

    proc = subprocess.Popen(
        ["tegrastats", "--interval", "200"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    start = time.monotonic()
    if load_command:
        load_result = run_command(load_command, cwd=ROOT, timeout=max(duration_sec + 15, 30))
        write_command_log(output_dir / f"power_{phase}.load.log", load_result)
    remaining = duration_sec - (time.monotonic() - start)
    if remaining > 0:
        time.sleep(remaining)
    rail_rows.extend(_power_rail_snapshot_rows(phase, "end", _read_hwmon_power_rails()))
    proc.terminate()
    try:
        stdout, _ = proc.communicate(timeout=3)
    except subprocess.TimeoutExpired:
        proc.kill()
        stdout, _ = proc.communicate(timeout=3)
        notes.append("tegrastats process required kill after timeout")
    log_path.write_text(stdout)
    records = []
    for line in stdout.splitlines():
        if line.strip() and not line.startswith("#"):
            record = parse_tegrastats_line(line)
            record["phase"] = phase
            records.append(record)
    row, event = _summarize_power_phase(phase, records, rail_rows, load_result, True, notes)
    row.update(phase_metadata)
    row.update(_power_probe_metadata(load_output))
    event.update({key: row.get(key) for key in ["workload_class", "active_sm_count", "device_sm_count", "kernel_launches"] if row.get(key) != ""})
    return row, event, rail_rows


def _power_active_sm_command(
    build_dir,
    selected_arch,
    output_dir,
    phase,
    workload_class,
    method,
    case_name,
    blocks,
    duration_sec,
):
    exe = executable_path(build_dir, "power_active_sm") if build_dir else None
    if exe is None:
        return None, None
    output_path = output_dir / f"{phase}.power_active_sm.jsonl"
    duration_ms = max(1, int(duration_sec * 1000))
    cmd = [
        str(exe),
        "--arch",
        selected_arch,
        "--reps",
        "1",
        "--payload",
        "1024",
        "--duration-ms",
        str(duration_ms),
        "--workload-class",
        workload_class,
        "--method",
        method,
        "--case-name",
        case_name,
        "--output",
        str(output_path),
    ]
    if blocks:
        cmd.extend(["--blocks", str(blocks)])
    return cmd, output_path


def collect_power_model_rows(output_dir, build_result, selected_arch, reps):
    duration_sec = max(1, int(os.environ.get("THOR_POWER_WINDOW_SECONDS", "10")))
    build_dir = build_result.get("build_dir")
    load_command = None
    load_output = None
    if build_dir:
        load_command, load_output = _power_active_sm_command(
            build_dir,
            selected_arch,
            output_dir,
            "load_probe",
            "alu",
            "workload_class_probe",
            "power_workload_class_alu",
            "all",
            duration_sec,
        )
    if build_dir and load_command is None:
        load_exe = executable_path(build_dir, "instruction_throughput")
        if load_exe is not None:
            load_output = output_dir / "power_load_instruction_throughput.jsonl"
            load_command = [
                str(load_exe),
                "--arch",
                selected_arch,
                "--reps",
                str(max(1, reps)),
                "--payload",
                "1024",
                "--output",
                str(load_output),
            ]

    rows = []
    events = []
    rail_rows = []
    phases = [
        ("idle_baseline", None, {}),
        (
            "load_probe",
            load_command,
            {
                "load_output": str(load_output) if load_output else "",
                "workload_class": "alu" if load_command else "",
            },
        ),
    ]
    if build_dir and executable_path(build_dir, "power_active_sm") is not None:
        active_specs = [
            ("active_sm_alu_blocks_1", "1", "power_active_sm_alu_blocks_1"),
            ("active_sm_alu_blocks_half", "half", "power_active_sm_alu_blocks_half"),
            ("active_sm_alu_blocks_all", "all", "power_active_sm_alu_blocks_all"),
        ]
        for phase, blocks, case_name in active_specs:
            command, output_path = _power_active_sm_command(
                build_dir,
                selected_arch,
                output_dir,
                phase,
                "alu",
                "active_sm_scaling",
                case_name,
                blocks,
                duration_sec,
            )
            phases.append(
                (
                    phase,
                    command,
                    {
                        "load_output": str(output_path) if output_path else "",
                        "workload_class": "alu",
                    },
                )
            )
        for workload_class in ["alu", "sfu", "ldst", "shared", "tensor", "mixed"]:
            phase = f"workload_{workload_class}"
            command, output_path = _power_active_sm_command(
                build_dir,
                selected_arch,
                output_dir,
                phase,
                workload_class,
                "workload_class_probe",
                f"power_workload_class_{workload_class}",
                "all",
                duration_sec,
            )
            phases.append(
                (
                    phase,
                    command,
                    {
                        "load_output": str(output_path) if output_path else "",
                        "workload_class": workload_class,
                    },
                )
            )
    phases.append(("cooldown", None, {}))

    for phase, command, metadata in phases:
        row, event, phase_rail_rows = _collect_tegrastats_phase(
            output_dir, phase, duration_sec, command, metadata
        )
        if phase == "load_probe" and load_command is None:
            row["notes"] = "; ".join(filter(None, [row.get("notes", ""), "load command unavailable"]))
            event["notes"] = row["notes"]
        rows.append(row)
        events.append(event)
        rail_rows.extend(phase_rail_rows)
        if _thermal_guard_invalid(event):
            events.append(_thermal_guard_stop_event(event))
            break
    return rows, events, rail_rows


def _workload_rows(records):
    return [row for row in records if row.get("suite") == "workload_gemm_attention"]


def _workload_float_values(rows, key):
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None:
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                pass
    return values


def _workload_notes(rows):
    notes = []
    for row in rows:
        row_notes = row.get("notes", [])
        if isinstance(row_notes, list):
            notes.extend(str(note) for note in row_notes if note)
        elif row_notes:
            notes.append(str(row_notes))
    return " ".join(dict.fromkeys(notes))


def _workload_correct(rows):
    flags = [row.get("correct") for row in rows if row.get("correct") is not None]
    if not flags:
        return ""
    return all(bool(flag) for flag in flags)


def _workload_summary_rows(records):
    grouped = {}
    for row in _workload_rows(records):
        grouped.setdefault(row.get("case", "unknown"), []).append(row)

    summaries = []
    for case, rows in sorted(grouped.items()):
        first = rows[-1]
        elapsed = _workload_float_values(rows, "elapsed_ms")
        gflops = _workload_float_values(rows, "gflops")
        gbps = _workload_float_values(rows, "gbps")
        summaries.append(
            {
                "case": case,
                "method": first.get("method", ""),
                "component": first.get("component", ""),
                "precision": first.get("precision", ""),
                "m": first.get("m", ""),
                "n": first.get("n", ""),
                "k": first.get("k", ""),
                "sequence_length": first.get("sequence_length", ""),
                "head_dim": first.get("head_dim", ""),
                "samples": len(elapsed),
                "elapsed_ms_min": min(elapsed) if elapsed else "",
                "elapsed_ms_median": statistics.median(elapsed) if elapsed else "",
                "elapsed_ms_p05": percentile(elapsed, 0.05) if elapsed else "",
                "elapsed_ms_p95": percentile(elapsed, 0.95) if elapsed else "",
                "gflops_max": max(gflops) if gflops else "",
                "gflops_median": statistics.median(gflops) if gflops else "",
                "gbps_max": max(gbps) if gbps else "",
                "gbps_median": statistics.median(gbps) if gbps else "",
                "correct": _workload_correct(rows),
                "notes": _workload_notes(rows),
            }
        )
    return summaries


def write_workload_artifacts(output_dir, records):
    fields = [
        "case",
        "method",
        "component",
        "precision",
        "m",
        "n",
        "k",
        "sequence_length",
        "head_dim",
        "samples",
        "elapsed_ms_min",
        "elapsed_ms_median",
        "elapsed_ms_p05",
        "elapsed_ms_p95",
        "gflops_max",
        "gflops_median",
        "gbps_max",
        "gbps_median",
        "correct",
        "notes",
    ]
    summaries = _workload_summary_rows(records)
    gemm_rows = [row for row in summaries if row.get("method") == "cublas_gemm"]
    attention_rows = [row for row in summaries if row.get("method") == "attention_component"]
    full_attention_rows = [row for row in summaries if row.get("method") == "attention_full"]

    _write_csv(output_dir / "gemm_baselines.csv", fields, gemm_rows)
    _write_csv(output_dir / "attention_component_breakdown.csv", fields, attention_rows)
    _write_csv(output_dir / "attention_full_kernels.csv", fields, full_attention_rows)

    return {
        "gemm_baselines": "gemm_baselines.csv",
        "attention_component_breakdown": "attention_component_breakdown.csv",
        "attention_full_kernels": "attention_full_kernels.csv",
        "raw": WORKLOAD_RAW_NAME,
    }


def create_manifest(args, output_dir, toolchain, selected_arch, fallback, probes, build_result, run_results,
                    sass_results, suite_scaffold, dry_run, instruction_compile_probes, async_feature_probes=None,
                    power_model_rows=None, thermal_guard_events=None, power_rail_rows=None,
                    memory_pmu_rows=None, tensorcore_cutlass_rows=None):
    async_feature_probes = async_feature_probes or []
    power_model_rows = power_model_rows or []
    thermal_guard_events = thermal_guard_events or []
    power_rail_rows = power_rail_rows or []
    memory_pmu_rows = memory_pmu_rows or []
    tensorcore_cutlass_rows = tensorcore_cutlass_rows or []
    all_records = []
    device = {}
    for run in run_results:
        records = load_json_records(run["output"])
        if run["target"] == "device_query" and records:
            first = records[0]
            if first.get("devices"):
                device = first["devices"][0]
                device["device_count"] = first.get("device_count")
                device["driver_version"] = first.get("driver_version")
                device["runtime_version"] = first.get("runtime_version")
        else:
            all_records.extend(records)
    all_records.extend(memory_pmu_rows)

    summary = summarize_records(all_records)
    benchmarks = list(summary.values())
    annotate_sass_validation(benchmarks, sass_results)
    issue_pipeline_artifacts = {}
    if any(row.get("suite") == "issue_pipeline" for row in suite_scaffold):
        issue_pipeline_artifacts = write_issue_pipeline_artifacts(output_dir, benchmarks)
    workload_rows = _workload_rows(all_records)
    workload_artifacts = {}
    if suite_has_workload_artifacts(suite_scaffold):
        workload_artifacts = write_workload_artifacts(output_dir, workload_rows)
    memory_rows = _memory_rows(all_records)
    memory_artifacts = {}
    if suite_has_memory_artifacts(suite_scaffold):
        memory_artifacts = write_memory_artifacts(output_dir, benchmarks, all_records)
    async_copy_artifacts = {}
    if suite_has_async_feature_probes(suite_scaffold):
        async_copy_artifacts = write_async_copy_artifacts(output_dir, benchmarks, all_records)
    async_mbarrier_cluster_rows = (
        _async_mbarrier_rows(all_records) + _async_cluster_rows(all_records)
        if suite_has_async_feature_probes(suite_scaffold)
        else []
    )
    async_dsmem_rows = (
        _async_dsmem_rows(all_records) if suite_has_async_feature_probes(suite_scaffold) else []
    )
    async_tma_rows = (
        _async_tma_rows(all_records) if suite_has_async_feature_probes(suite_scaffold) else []
    )
    tensorcore_feature_rows = (
        _tensorcore_status_rows(all_records) if suite_has_tensorcore_artifacts(suite_scaffold) else []
    )
    tensorcore_artifacts = {}
    if suite_has_tensorcore_artifacts(suite_scaffold):
        tensorcore_artifacts = write_tensorcore_artifacts(
            output_dir,
            benchmarks,
            all_records,
            tensorcore_cutlass_rows,
        )
    power_active_sm_rows = _power_probe_rows(all_records)
    power_artifacts = {}
    power_empirical_model = fit_power_empirical_model(power_model_rows)
    thermal_guard_summary = summarize_thermal_guard_events(thermal_guard_events)
    if suite_has_power_artifacts(suite_scaffold):
        power_artifacts = write_power_artifacts(
            output_dir,
            power_model_rows,
            thermal_guard_events,
            power_active_sm_rows,
            power_rail_rows,
            power_empirical_model,
        )
    instruction_matrix_status = build_instruction_matrix_status(benchmarks, instruction_compile_probes)
    write_instruction_matrix_status(output_dir, benchmarks, instruction_compile_probes)
    compile_artifact_rows = []
    compile_artifacts = {}
    if build_result.get("available") and not dry_run:
        compile_artifact_rows = collect_compile_artifacts(
            build_result.get("build_dir"),
            output_dir,
            suite_scaffold,
            sass_results,
        )
        compile_artifacts = write_compile_artifacts(output_dir, compile_artifact_rows)

    unsupported = []
    for name, probe in probes.items():
        if not probe.get("supported"):
            unsupported.append(name)
    if dry_run:
        unsupported.append("hardware_run")
    if build_result.get("build_required", True) and not build_result.get("available"):
        unsupported.append("cuda_build")
    unsupported.extend(planned_not_implemented_features(suite_scaffold))
    unsupported.extend(
        f"instruction:{row['instruction']}:unsupported"
        for row in instruction_matrix_status
        if row.get("status") == "unsupported"
    )
    unsupported.extend(
        f"async_feature:{row['feature']}:unsupported"
        for row in async_feature_probes
        if row.get("status") in {"unsupported", "compile_probe_unavailable"}
    )
    unsupported.extend(
        f"tensorcore_feature:{row.get('case')}:unsupported"
        for row in tensorcore_feature_rows
        if row.get("status") == "unsupported"
    )

    async_tma_cluster = {}
    if suite_has_async_feature_probes(suite_scaffold):
        async_tma_cluster = {
            "feature_matrix": ASYNC_FEATURE_MATRIX_NAME,
            "raw": ASYNC_PROBES_RAW_NAME,
            **async_copy_artifacts,
        }

    manifest = {
        "created_at": utc_stamp(),
        "suite": args.suite,
        "requested_arch": args.arch,
        "selected_arch": selected_arch,
        "arch_fallback": fallback,
        "reps": args.reps,
        "dry_run": dry_run,
        "device": device,
        "toolchain": short_toolchain(toolchain),
        "toolchain_raw": "toolchain.json",
        "toolchain_ldd": summarize_ldd(toolchain),
        "toolchain_ldd_raw": "toolchain.json#ldd",
        "cuda_samples_device_query": summarize_cuda_samples_device_query(toolchain),
        "cuda_samples_device_query_raw": "toolchain.json#cuda_samples_device_query",
        "power_mode": {"mode": os.environ.get("THOR_POWER_MODE", "unknown")},
        "arch_probes": probes,
        "build": build_result,
        "compile_artifacts": compile_artifacts,
        "compile_artifact_rows": compile_artifact_rows,
        "runs": run_results,
        "sass": sass_results,
        "suite_scaffold": suite_scaffold,
        "suite_scaffold_raw": "suite_scaffold.json",
        "benchmarks": benchmarks,
        "issue_pipeline": issue_pipeline_artifacts,
        "memory": memory_artifacts,
        "memory_rows": memory_rows,
        "tensorcore": tensorcore_artifacts,
        "tensorcore_feature_rows": tensorcore_feature_rows,
        "tensorcore_cutlass_rows": tensorcore_cutlass_rows,
        "power_model": power_artifacts,
        "power_model_rows": power_model_rows,
        "power_active_sm_rows": power_active_sm_rows,
        "power_rail_rows": power_rail_rows,
        "power_empirical_model": power_empirical_model,
        "thermal_guard_events": thermal_guard_events,
        "thermal_guard_summary": thermal_guard_summary,
        "workload_gemm_attention": workload_artifacts,
        "workload_gemm_attention_rows": workload_rows,
        "instruction_compile_probes": instruction_compile_probes,
        "instruction_compile_probes_raw": COMPILE_PROBES_RAW_NAME,
        "instruction_matrix_status": instruction_matrix_status,
        "instruction_matrix_status_raw": STATUS_RAW_NAME,
        "async_tma_cluster": async_tma_cluster,
        "async_tma_cluster_probes": async_feature_probes,
        "async_tma_cluster_probes_raw": ASYNC_PROBES_RAW_NAME,
        "async_mbarrier_cluster_rows": async_mbarrier_cluster_rows,
        "async_dsmem_rows": async_dsmem_rows,
        "async_tma_rows": async_tma_rows,
        "unsupported_features": sorted(set(unsupported)),
        "notes": [
            "SASS validation is required before benchmark rows can be used as architectural conclusions.",
            "This manifest may contain smoke-test data only.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return manifest


def write_reports(output_dir):
    report, params = build_report(output_dir)
    report_path = ROOT / "reports" / "thor_sm110_report.md"
    params_path = ROOT / "reports" / "thor_sm110_params.json"
    web_dir = ROOT / "docs"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report.rstrip() + "\n")
    params_path.write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    write_web_report(output_dir, web_dir, report, params)
    return report_path, params_path, web_dir


def run_suite(args):
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    toolchain = capture_toolchain(output_dir)
    selected_arch, fallback, probes = choose_arch(args.arch, output_dir)
    suite_scaffold = suite_scaffold_for(args.suite)
    write_suite_scaffold(output_dir, suite_scaffold)

    run_results = []
    sass_results = []
    instruction_compile_probes = []
    async_feature_probes = []
    power_model_rows = []
    thermal_guard_events = []
    power_rail_rows = []
    memory_pmu_rows = []
    tensorcore_cutlass_rows = []
    if args.dry_run:
        build_result = {
            "available": False,
            "reason": "dry-run",
            "build_dir": None,
            "build_required": False,
            "commands": [],
        }
        write_instruction_compile_probes(output_dir, instruction_compile_probes)
        if suite_has_async_feature_probes(suite_scaffold):
            write_async_feature_probes(output_dir, async_feature_probes)
            write_async_feature_matrix(output_dir, async_feature_probes)
    elif not suite_has_runnable_targets(suite_scaffold) and not suite_has_async_feature_probes(suite_scaffold):
        build_result = {
            "available": False,
            "reason": "selected suite has no implemented targets yet",
            "build_dir": None,
            "build_required": False,
            "commands": [],
        }
        write_instruction_compile_probes(output_dir, instruction_compile_probes)
        write_async_feature_probes(output_dir, async_feature_probes)
    else:
        if suite_has_runnable_targets(suite_scaffold):
            build_result = configure_and_build(selected_arch, output_dir)
            build_result["build_required"] = True
        else:
            build_result = {
                "available": False,
                "reason": "generated async feature probes only; no CMake benchmark targets",
                "build_dir": None,
                "build_required": False,
                "commands": [],
            }
        if suite_has_latency_status_matrix(suite_scaffold):
            instruction_compile_probes = run_instruction_compile_probes(output_dir, selected_arch)
        else:
            write_instruction_compile_probes(output_dir, instruction_compile_probes)
        if suite_has_async_feature_probes(suite_scaffold):
            async_feature_probes = run_async_feature_probes(output_dir, selected_arch)
        else:
            write_async_feature_probes(output_dir, async_feature_probes)
        if build_result.get("available"):
            runnable_targets = []
            for row in suite_scaffold:
                runnable_targets.extend(row["targets"])
            for target in dict.fromkeys(runnable_targets):
                run_results.append(run_target(build_result["build_dir"], target, selected_arch, args.reps, output_dir))
            for target in dict.fromkeys(runnable_targets):
                if target != "device_query":
                    sass_results.append(dump_sass(build_result["build_dir"], target, output_dir))
            (output_dir / "sass_manifest.json").write_text(
                json.dumps(sass_results, indent=2, sort_keys=True) + "\n"
            )
            processed_dir = ROOT / "data" / "processed"
            processed_dir.mkdir(parents=True, exist_ok=True)
            (processed_dir / "sass_manifest.json").write_text(
                json.dumps(compact_sass_results(sass_results), indent=2, sort_keys=True) + "\n"
            )
        elif suite_has_runnable_targets(suite_scaffold):
            run_results.append(
                {
                    "target": "quick",
                    "available": False,
                    "output": str(output_dir / "quick.unavailable.jsonl"),
                    "reason": build_result.get("reason"),
                }
            )
            Path(run_results[-1]["output"]).write_text(
                json.dumps(
                    {
                        "case": "quick",
                        "status": "unavailable",
                        "notes": [build_result.get("reason", "build unavailable")],
                    }
                )
                + "\n"
            )

    tegrastats = collect_tegrastats_sample(output_dir)
    build_result["tegrastats_sample"] = tegrastats
    if suite_has_power_artifacts(suite_scaffold) and not args.dry_run:
        power_model_rows, thermal_guard_events, power_rail_rows = collect_power_model_rows(
            output_dir,
            build_result,
            selected_arch,
            args.reps,
        )
    if suite_has_memory_artifacts(suite_scaffold) and not args.dry_run:
        memory_pmu_rows = collect_memory_pmu_rows(output_dir, build_result, selected_arch, args.reps)
    if suite_has_tensorcore_artifacts(suite_scaffold):
        tensorcore_cutlass_rows = collect_tensorcore_cutlass_rows(output_dir, selected_arch, args.dry_run)

    manifest = create_manifest(
        args,
        output_dir,
        toolchain,
        selected_arch,
        fallback,
        probes,
        build_result,
        run_results,
        sass_results,
        suite_scaffold,
        args.dry_run,
        instruction_compile_probes,
        async_feature_probes,
        power_model_rows,
        thermal_guard_events,
        power_rail_rows,
        memory_pmu_rows,
        tensorcore_cutlass_rows,
    )
    report_path, params_path, web_dir = write_reports(output_dir)
    print(f"suite={args.suite} requested_arch={args.arch} selected_arch={selected_arch} output={output_dir}")
    print(f"manifest={output_dir / 'manifest.json'}")
    print(f"report={report_path}")
    print(f"params={params_path}")
    print(f"web_report={web_dir / 'index.html'}")
    planned_only = [row["suite"] for row in suite_scaffold if row.get("status") == "planned_not_implemented"]
    if planned_only:
        print(f"note=planned_only_suites={','.join(planned_only)}")
    elif suite_has_async_feature_probes(suite_scaffold) and not suite_has_runnable_targets(suite_scaffold):
        print(f"note=suite '{args.suite}' has implemented generated probe slice")
    elif args.suite != "quick":
        print(f"note=suite '{args.suite}' has implemented runnable target slice")
    return manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=SUITE_CHOICES, default="quick")
    parser.add_argument("--arch", choices=["sm_110", "sm_110a"], default="sm_110")
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--output", default=f"data/raw/{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.reps < 1:
        raise SystemExit("--reps must be >= 1")
    run_suite(args)


if __name__ == "__main__":
    main()
