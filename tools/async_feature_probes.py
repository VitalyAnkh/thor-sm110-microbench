#!/usr/bin/env python3
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from parse_sass import extract_kernel_entries  # noqa: E402


RAW_NAME = "async_tma_cluster_probes.json"
FEATURE_MATRIX_NAME = "async_tma_cluster_feature_matrix.md"


def _feature(name, area, summary, body, expected_opcodes=None, headers=None, cluster_launch=False):
    return {
        "name": name,
        "area": area,
        "case": f"{name}_async_feature_probe",
        "kernel": f"{name}_async_feature_probe_kernel",
        "summary": summary,
        "body": body.strip(),
        "expected_opcodes": list(expected_opcodes or []),
        "headers": list(headers or []),
        "cluster_launch": cluster_launch,
    }


DEFAULT_ASYNC_FEATURES = [
    _feature(
        "cp_async_cg",
        "async_copy",
        "Warp-level cp.async shared-memory copy from global memory.",
        """
if (threadIdx.x == 0) {
  unsigned int smem_addr = smem_u32(shared);
  const void* gmem_addr = static_cast<const void*>(in);
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\\n"
      "cp.async.commit_group;\\n"
      "cp.async.wait_group 0;\\n"
      :: "r"(smem_addr), "l"(gmem_addr) : "memory");
}
__syncthreads();
result = shared[0];
""",
        expected_opcodes=["LDGSTS", "CPASYNC"],
    ),
    _feature(
        "cp_async_bulk",
        "async_copy",
        "Bulk async-copy syntax/toolchain probe.",
        """
__shared__ unsigned long long barrier_storage;
unsigned int barrier_addr = smem_u32(&barrier_storage);
if (threadIdx.x == 0) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(barrier_addr), "r"(1) : "memory");
}
__syncthreads();
if (threadIdx.x == 0) {
  unsigned int smem_addr = smem_u32(shared);
  const void* gmem_addr = static_cast<const void*>(in);
  asm volatile(
      "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"
      :: "r"(smem_addr), "l"(gmem_addr), "r"(16), "r"(barrier_addr) : "memory");
}
__syncthreads();
result = shared[0];
""",
        expected_opcodes=["UBLKCP", "SYNCS", "LDGSTS", "CPASYNC"],
    ),
    _feature(
        "mbarrier",
        "barrier",
        "Shared-memory mbarrier PTX probe.",
        """
__shared__ unsigned long long barrier_storage;
unsigned int barrier_addr = smem_u32(&barrier_storage);
if (threadIdx.x == 0) {
  asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(barrier_addr), "r"(32) : "memory");
}
__syncthreads();
asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(barrier_addr) : "memory");
result = threadIdx.x;
""",
        expected_opcodes=["SYNCS", "BAR", "MBARRIER"],
    ),
    _feature(
        "cluster_launch",
        "cluster",
        "CUDA runtime cluster-launch API probe.",
        """
result = threadIdx.x + blockIdx.x;
""",
        cluster_launch=True,
    ),
    _feature(
        "dsmem",
        "cluster_memory",
        "Distributed shared-memory address mapping PTX probe.",
        """
unsigned int local_addr = smem_u32(shared);
unsigned int remote_addr = 0;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote_addr) : "r"(local_addr), "r"(0));
result = remote_addr;
""",
        expected_opcodes=["MAPA", "LDSM"],
    ),
    _feature(
        "tma_tensormap",
        "tma",
        "TMA/tensormap PTX syntax probe.",
        """
if (threadIdx.x == 0) {
  unsigned int smem_addr = smem_u32(shared);
  const void* gmem_addr = static_cast<const void*>(in);
  unsigned long long barrier_addr = static_cast<unsigned long long>(smem_addr);
  asm volatile(
      "cp.async.bulk.tensor.1d.shared::cluster.global.mbarrier::complete_tx::bytes "
      "[%0], [%1, {%2}], [%3];\\n"
      :: "r"(smem_addr), "l"(gmem_addr), "r"(0), "l"(barrier_addr) : "memory");
}
__syncthreads();
result = shared[0];
""",
        expected_opcodes=["UTMALDG", "TMA", "UTMA", "LDGSTS"],
    ),
]


def feature_by_name(name):
    for feature in DEFAULT_ASYNC_FEATURES:
        if feature["name"] == name:
            return feature
    raise KeyError(f"no async feature probe registered for {name}")


def arch_to_gencode(arch):
    if arch == "sm_110a":
        return "compute_110a", "sm_110a"
    return "compute_110", "sm_110"


def probe_source(feature):
    headers = ["<cuda_runtime.h>", "<cstdio>", "<cstdint>"] + feature.get("headers", [])
    header_text = "\n".join(f"#include {header}" for header in headers)
    launch = _cluster_launch_text(feature) if feature.get("cluster_launch") else _normal_launch_text(feature)
    return f"""{header_text}

static __device__ __forceinline__ unsigned int smem_u32(const void* ptr) {{
  unsigned int addr;
  asm volatile(
      "{{ .reg .u64 uaddr; cvta.to.shared.u64 uaddr, %1; cvt.u32.u64 %0, uaddr; }}"
      : "=r"(addr) : "l"(ptr));
  return addr;
}}

extern "C" __global__ __launch_bounds__(32, 1)
void {feature['kernel']}(unsigned int* out, const unsigned int* in) {{
  __shared__ unsigned int shared[64];
  unsigned int result = threadIdx.x;
  if (threadIdx.x < 64) {{
    shared[threadIdx.x] = 0;
  }}
  __syncthreads();
{_indent(feature['body'], 2)}
  if (threadIdx.x == 0) {{
    out[0] = result;
  }}
}}

static int report_cuda_error(cudaError_t status, const char* step) {{
  if (status == cudaSuccess) {{
    return 0;
  }}
  std::fprintf(stderr, "{{\\"runtime_status\\":\\"runtime_failed\\",\\"step\\":\\"%s\\",\\"cuda_error\\":\\"%s\\"}}\\n",
               step, cudaGetErrorString(status));
  return 1;
}}

int main() {{
  unsigned int* device_out = nullptr;
  unsigned int* device_in = nullptr;
  unsigned int host_in[4] = {{7, 11, 13, 17}};
  unsigned int host_out = 0;
  if (report_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_out), sizeof(unsigned int)), "cudaMalloc_out")) {{
    return 1;
  }}
  if (report_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_in), sizeof(host_in)), "cudaMalloc_in")) {{
    cudaFree(device_out);
    return 1;
  }}
  if (report_cuda_error(cudaMemcpy(device_in, host_in, sizeof(host_in), cudaMemcpyHostToDevice), "cudaMemcpy_h2d")) {{
    cudaFree(device_in);
    cudaFree(device_out);
    return 1;
  }}
{_indent(launch, 2)}
  if (report_cuda_error(cudaGetLastError(), "kernel_launch")) {{
    cudaFree(device_in);
    cudaFree(device_out);
    return 1;
  }}
  if (report_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {{
    cudaFree(device_in);
    cudaFree(device_out);
    return 1;
  }}
  if (report_cuda_error(cudaMemcpy(&host_out, device_out, sizeof(unsigned int), cudaMemcpyDeviceToHost), "cudaMemcpy_d2h")) {{
    cudaFree(device_in);
    cudaFree(device_out);
    return 1;
  }}
  cudaFree(device_in);
  cudaFree(device_out);
  std::printf("{{\\"runtime_status\\":\\"runtime_supported\\",\\"result\\":%u}}\\n", host_out);
  return 0;
}}
"""


def _normal_launch_text(feature):
    return f"{feature['kernel']}<<<1, 32>>>(device_out, device_in);"


def _cluster_launch_text(feature):
    return f"""cudaLaunchConfig_t config = {{0}};
config.gridDim = dim3(1, 1, 1);
config.blockDim = dim3(32, 1, 1);
config.dynamicSmemBytes = 0;
cudaLaunchAttribute attrs[1];
attrs[0].id = cudaLaunchAttributeClusterDimension;
attrs[0].val.clusterDim.x = 1;
attrs[0].val.clusterDim.y = 1;
attrs[0].val.clusterDim.z = 1;
config.attrs = attrs;
config.numAttrs = 1;
cudaLaunchKernelEx(&config, {feature['kernel']}, device_out, device_in);"""


def _indent(text, spaces):
    prefix = " " * spaces
    return "\n".join(prefix + line if line else line for line in text.splitlines())


def _default_run_command(cmd, cwd=None, timeout=None):
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else None,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "cmd": cmd,
            "cwd": str(cwd) if cwd else None,
            "returncode": 124,
            "stdout": exc.stdout or "",
            "stderr": (exc.stderr or "") + f"\nTimed out after {timeout}s\n",
        }


def _write_command_log(path, result):
    path.write_text(
        "$ " + " ".join(result.get("cmd", [])) + "\n"
        + f"cwd={result.get('cwd')}\n"
        + f"returncode={result.get('returncode')}\n"
        + "--- stdout ---\n"
        + (result.get("stdout") or "")
        + "\n--- stderr ---\n"
        + (result.get("stderr") or "")
    )


def _empty_unavailable_row(feature, arch, reason):
    return {
        "case": feature["case"],
        "feature": feature["name"],
        "area": feature["area"],
        "summary": feature["summary"],
        "arch": arch,
        "status": "compile_probe_unavailable",
        "compile_supported": False,
        "runtime_status": "not_run",
        "sass_expected_opcodes": feature["expected_opcodes"],
        "sass_opcode_present": False,
        "sass_opcode_counts": {},
        "notes": [reason],
    }


def _find_entry(entries, kernel):
    for entry in entries:
        if kernel in entry.get("kernel", ""):
            return entry
    return entries[0] if entries else None


def _record_sass(row, feature, sass_text, sass_path):
    entries = extract_kernel_entries(sass_text)
    entry = _find_entry(entries, feature["kernel"])
    row["sass_manifest"] = str(sass_path)
    if not entry:
        row["notes"].append("cuobjdump succeeded but no kernel entry was parsed")
        return
    counts = entry.get("opcode_counts", {})
    expected = feature.get("expected_opcodes", [])
    observed = {opcode: counts.get(opcode, 0) for opcode in expected}
    row["sass_opcode_counts"] = observed
    row["sass_opcode_present"] = any(count > 0 for count in observed.values())
    if expected and not row["sass_opcode_present"]:
        row["notes"].append(f"none of expected SASS opcodes were observed: {', '.join(expected)}")


def run_async_feature_probes(
    output_dir,
    arch,
    selected_features=None,
    run_command=None,
    timeout=90,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = output_dir / "async_tma_cluster_probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    selected = selected_features or [feature["name"] for feature in DEFAULT_ASYNC_FEATURES]
    features = [feature_by_name(name) for name in selected]
    run_command = run_command or _default_run_command

    if run_command is _default_run_command and not shutil.which("nvcc"):
        rows = [_empty_unavailable_row(feature, arch, "nvcc unavailable") for feature in features]
        write_async_feature_probes(output_dir, rows)
        write_async_feature_matrix(output_dir, rows)
        return rows

    compute_arch, code_arch = arch_to_gencode(arch)
    rows = []
    for feature in features:
        source = probes_dir / f"{feature['case']}.cu"
        cubin = probes_dir / f"{feature['case']}.cubin"
        keep_dir = probes_dir / f"{feature['case']}.keep"
        keep_dir.mkdir(parents=True, exist_ok=True)
        source.write_text(probe_source(feature))
        compile_cmd = [
            "nvcc",
            "-O3",
            "-cubin",
            str(source),
            "-o",
            str(cubin),
            f"-gencode=arch={compute_arch},code={code_arch}",
            "--keep",
            "--keep-dir",
            str(keep_dir),
            "-Xptxas",
            "-v",
        ]
        compile_result = run_command(compile_cmd, cwd=ROOT, timeout=timeout)
        compile_log = probes_dir / f"{feature['case']}.compile.log"
        _write_command_log(compile_log, compile_result)
        row = {
            "case": feature["case"],
            "feature": feature["name"],
            "area": feature["area"],
            "summary": feature["summary"],
            "arch": arch,
            "compute_arch": compute_arch,
            "code_arch": code_arch,
            "source": str(source),
            "cubin": str(cubin),
            "compile_log": str(compile_log),
            "compile_returncode": compile_result["returncode"],
            "compile_supported": compile_result["returncode"] == 0,
            "runtime_status": "not_run",
            "sass_expected_opcodes": feature["expected_opcodes"],
            "sass_opcode_present": False,
            "sass_opcode_counts": {},
            "sass_manifest": None,
            "notes": [],
        }
        if compile_result["returncode"] != 0:
            row["status"] = "unsupported"
            row["notes"].append("compile probe failed; inspect compile_log for ptxas/nvcc diagnostics")
            rows.append(row)
            continue

        row["status"] = "compile_supported"
        row["notes"].append("compile probe succeeded; no latency/throughput is measured by this probe")
        if run_command is not _default_run_command or shutil.which("cuobjdump"):
            sass_result = run_command(["cuobjdump", "--dump-sass", str(cubin)], cwd=ROOT, timeout=timeout)
            sass_log = probes_dir / f"{feature['case']}.cuobjdump.log"
            sass_path = probes_dir / f"{feature['case']}.cuobjdump.sass"
            _write_command_log(sass_log, sass_result)
            row["sass_log"] = str(sass_log)
            if sass_result["returncode"] == 0:
                sass_text = sass_result.get("stdout") or ""
                sass_path.write_text(sass_text)
                _record_sass(row, feature, sass_text, sass_path)

        runtime_exe = probes_dir / f"{feature['case']}.runtime"
        runtime_compile_cmd = [
            "nvcc",
            "-O3",
            str(source),
            "-o",
            str(runtime_exe),
            f"-gencode=arch={compute_arch},code={code_arch}",
            "--keep",
            "--keep-dir",
            str(keep_dir),
            "-Xptxas",
            "-v",
        ]
        runtime_compile_result = run_command(runtime_compile_cmd, cwd=ROOT, timeout=timeout)
        runtime_compile_log = probes_dir / f"{feature['case']}.runtime_compile.log"
        _write_command_log(runtime_compile_log, runtime_compile_result)
        row["runtime_executable"] = str(runtime_exe)
        row["runtime_compile_log"] = str(runtime_compile_log)
        row["runtime_compile_returncode"] = runtime_compile_result["returncode"]
        if runtime_compile_result["returncode"] != 0:
            row["runtime_status"] = "runtime_compile_failed"
            row["notes"].append("runtime probe executable failed to compile")
            rows.append(row)
            continue

        runtime_result = run_command([str(runtime_exe)], cwd=ROOT, timeout=timeout)
        runtime_log = probes_dir / f"{feature['case']}.runtime.log"
        _write_command_log(runtime_log, runtime_result)
        row["runtime_log"] = str(runtime_log)
        row["runtime_returncode"] = runtime_result["returncode"]
        row["runtime_stdout"] = (runtime_result.get("stdout") or "").strip()
        if runtime_result["returncode"] == 0:
            row["runtime_status"] = "runtime_supported"
            row["status"] = "runtime_supported"
            row["notes"].append("runtime probe launched successfully; no latency/throughput is measured by this probe")
        else:
            row["runtime_status"] = "runtime_failed"
            row["notes"].append("runtime probe launch failed; inspect runtime_log for CUDA diagnostics")
        rows.append(row)

    write_async_feature_probes(output_dir, rows)
    write_async_feature_matrix(output_dir, rows)
    return rows


def write_async_feature_probes(output_dir, rows):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RAW_NAME
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return path


def write_async_feature_matrix(output_dir, rows):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    observed = [row for row in rows if row.get("compile_supported") or row.get("runtime_status") == "runtime_supported"]
    unsupported = [row for row in rows if row not in observed]
    lines = [
        "# Async Copy, TMA, Cluster, And DSMEM Feature Matrix",
        "",
        "This file records compile/runtime feature probes only. It does not report async-copy latency, throughput, in-flight depth, barrier latency, or DSMEM bandwidth.",
        "",
        "## Observed",
        "",
    ]
    lines.extend(_matrix_rows(observed))
    lines.extend(["", "## Unsupported Or Unavailable", ""])
    lines.extend(_matrix_rows(unsupported))
    lines.append("")
    path = output_dir / FEATURE_MATRIX_NAME
    path.write_text("\n".join(lines))
    return path


def _matrix_rows(rows):
    if not rows:
        return ["- None recorded."]
    lines = []
    for row in rows:
        opcodes = ", ".join(row.get("sass_expected_opcodes", [])) or "none"
        notes = "; ".join(row.get("notes", [])) or "no notes"
        lines.append(
            "- `{feature}` ({area}): status={status}, runtime={runtime}, expected_sass={opcodes}. {notes}".format(
                feature=row.get("feature", "unknown"),
                area=row.get("area", "unknown"),
                status=row.get("status", "unknown"),
                runtime=row.get("runtime_status", "unknown"),
                opcodes=opcodes,
                notes=notes,
            )
        )
    return lines
