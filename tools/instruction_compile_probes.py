#!/usr/bin/env python3
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from parse_sass import extract_kernel_entries  # noqa: E402


RAW_NAME = "instruction_compile_probes.json"

DEFAULT_COMPILE_PROBE_INSTRUCTIONS = [
    "IMAD",
    "IMAD.HI",
    "SHF",
    "PRMT",
    "POPC",
    "FLO",
    "ISETP",
    "SEL",
    "DADD",
    "DMUL",
    "DFMA",
    "MUFU.LG2",
    "SHFL",
    "VOTE",
    "INT32_ADD",
    "INT32_MUL",
    "INT32_DIV",
    "INT64_ADD",
    "INT64_MUL",
    "INT64_DIV",
    "DP4A",
    "BYTE_HALFWORD_SIMD",
    "RCP",
    "RSQ",
    "SQRT",
    "MUFU.SIN",
    "MUFU.COS",
    "BRA",
    "P2R",
    "S2R",
    "BAR.SYNC",
    "MATCH",
    "REDUX",
    "FP32_FP16_CONVERT",
    "FP32_BF16_CONVERT",
    "FP8_PACK",
    "FP8_UNPACK",
    "FP4_CONVERT",
    "FP6_CONVERT",
    "MX_CONVERT",
]


def _case_name(instruction):
    return instruction.lower().replace(".", "_") + "_compile_probe"


def _probe(instruction, category, sass_opcode, body, headers=None):
    case = _case_name(instruction)
    return {
        "instruction": instruction,
        "category": category,
        "case": case,
        "kernel": case + "_kernel",
        "sass_opcode": sass_opcode,
        "body": body.strip(),
        "headers": list(headers or []),
    }


INSTRUCTION_COMPILE_PROBES = [
    _probe(
        "IMAD",
        "integer_logic",
        "IMAD",
        """
unsigned int a = threadIdx.x + 3;
unsigned int b = threadIdx.x + 5;
unsigned int c = 7;
unsigned int r;
asm volatile("mad.lo.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "IMAD.HI",
        "integer_logic",
        "IMAD",
        """
unsigned int a = threadIdx.x + 3;
unsigned int b = threadIdx.x + 5;
unsigned int c = 7;
unsigned int r;
asm volatile("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "SHF",
        "integer_logic",
        "SHF",
        """
unsigned int a = threadIdx.x + 1;
unsigned int b = 0x5a5a5a5aU;
unsigned int shift = threadIdx.x & 31U;
unsigned int r;
asm volatile("shf.l.wrap.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(shift));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "PRMT",
        "integer_logic",
        "PRMT",
        """
unsigned int a = threadIdx.x + 1;
unsigned int b = 0x76543210U;
unsigned int selector = 0x5410U;
unsigned int r;
asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(selector));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "POPC",
        "integer_logic",
        "POPC",
        """
unsigned int a = 0xf0f00000U ^ threadIdx.x;
unsigned int r;
asm volatile("popc.b32 %0, %1;" : "=r"(r) : "r"(a));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "FLO",
        "integer_logic",
        "FLO",
        """
unsigned int a = 0x80000000U >> (threadIdx.x & 15U);
unsigned int r;
asm volatile("bfind.u32 %0, %1;" : "=r"(r) : "r"(a));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "ISETP",
        "integer_logic",
        "ISETP",
        """
unsigned int a = threadIdx.x;
unsigned int b = blockDim.x;
unsigned int r;
asm volatile("{ .reg .pred p; setp.lt.u32 p, %1, %2; selp.u32 %0, 1, 0, p; }"
             : "=r"(r) : "r"(a), "r"(b));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "SEL",
        "integer_logic",
        "SEL",
        """
unsigned int a = threadIdx.x;
unsigned int r;
asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; selp.u32 %0, %1, 7, p; }"
             : "=r"(r) : "r"(a));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "DADD",
        "fp32_fp64",
        "DADD",
        """
double a = static_cast<double>(threadIdx.x) + 1.25;
double b = 0.5;
double r;
asm volatile("add.rn.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
result = static_cast<unsigned long long>(__double_as_longlong(r));
""",
    ),
    _probe(
        "DMUL",
        "fp32_fp64",
        "DMUL",
        """
double a = static_cast<double>(threadIdx.x) + 1.25;
double b = 1.5;
double r;
asm volatile("mul.rn.f64 %0, %1, %2;" : "=d"(r) : "d"(a), "d"(b));
result = static_cast<unsigned long long>(__double_as_longlong(r));
""",
    ),
    _probe(
        "DFMA",
        "fp32_fp64",
        "DFMA",
        """
double a = static_cast<double>(threadIdx.x) + 1.25;
double b = 1.5;
double c = 0.25;
double r;
asm volatile("fma.rn.f64 %0, %1, %2, %3;" : "=d"(r) : "d"(a), "d"(b), "d"(c));
result = static_cast<unsigned long long>(__double_as_longlong(r));
""",
    ),
    _probe(
        "MUFU.LG2",
        "sfu_mufu",
        "MUFU",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "SHFL",
        "control_warp",
        "SHFL",
        """
unsigned int a = threadIdx.x;
unsigned int r = __shfl_sync(0xffffffffU, a, 0);
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "VOTE",
        "control_warp",
        "VOTE",
        """
unsigned int predicate = threadIdx.x & 1U;
unsigned int r = __any_sync(0xffffffffU, predicate);
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "INT32_ADD",
        "integer_logic",
        "IADD3",
        """
unsigned int a = threadIdx.x + 1U;
unsigned int b = 17U;
unsigned int r;
asm volatile("add.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "INT32_MUL",
        "integer_logic",
        "IMAD",
        """
unsigned int a = threadIdx.x + 3U;
unsigned int b = 11U;
unsigned int r;
asm volatile("mul.lo.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "INT32_DIV",
        "integer_logic",
        None,
        """
unsigned int a = (threadIdx.x + 1U) * 97U;
unsigned int b = (threadIdx.x & 7U) + 1U;
unsigned int r = a / b;
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "INT64_ADD",
        "integer_logic",
        "IADD3",
        """
unsigned long long a = static_cast<unsigned long long>(threadIdx.x) + 0x100000000ULL;
unsigned long long b = 0x12345ULL;
unsigned long long r;
asm volatile("add.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
result = r;
""",
    ),
    _probe(
        "INT64_MUL",
        "integer_logic",
        "IMAD",
        """
unsigned long long seed = reinterpret_cast<unsigned long long>(out);
unsigned long long a = seed + static_cast<unsigned long long>(threadIdx.x + 3U);
unsigned long long b = 0x100000001ULL;
unsigned long long r;
asm volatile("mul.lo.u64 %0, %1, %2;" : "=l"(r) : "l"(a), "l"(b));
result = r;
""",
    ),
    _probe(
        "INT64_DIV",
        "integer_logic",
        None,
        """
unsigned long long a = (static_cast<unsigned long long>(threadIdx.x) + 33ULL) * 0x100001ULL;
unsigned long long b = static_cast<unsigned long long>((threadIdx.x & 7U) + 1U);
unsigned long long r = a / b;
result = r;
""",
    ),
    _probe(
        "DP4A",
        "integer_logic",
        "IDP",
        """
int a = static_cast<int>(0x01020304U + threadIdx.x);
int b = static_cast<int>(0x01010101U);
int c = 5;
int r = __dp4a(a, b, c);
result = static_cast<unsigned long long>(static_cast<unsigned int>(r));
""",
    ),
    _probe(
        "BYTE_HALFWORD_SIMD",
        "integer_logic",
        "IDP",
        """
unsigned int a = 0x01020304U + threadIdx.x;
unsigned int b = 0x11111111U;
unsigned int c = 0U;
unsigned int r;
asm volatile("vadd4.u32.u32.u32.add %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "RCP",
        "fp32_fp64",
        "MUFU",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "RSQ",
        "fp32_fp64",
        "MUFU",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "SQRT",
        "fp32_fp64",
        "MUFU",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "MUFU.SIN",
        "sfu_mufu",
        "MUFU",
        """
float a = 0.125f * static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("sin.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "MUFU.COS",
        "sfu_mufu",
        "MUFU",
        """
float a = 0.125f * static_cast<float>(threadIdx.x & 7);
float r;
asm volatile("cos.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
    ),
    _probe(
        "BRA",
        "control_warp",
        "BRA",
        """
unsigned int a = threadIdx.x;
unsigned int r;
asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; @p bra L_bra_taken; add.u32 %0, %1, 1; bra L_bra_done; L_bra_taken: add.u32 %0, %1, 2; L_bra_done: }"
             : "=r"(r) : "r"(a));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "P2R",
        "control_warp",
        "P2R",
        """
unsigned int a = threadIdx.x;
unsigned int r;
asm volatile("{ .reg .pred p; setp.ne.u32 p, %1, 0; selp.u32 %0, 1, 0, p; }"
             : "=r"(r) : "r"(a));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "S2R",
        "control_warp",
        "S2R",
        """
unsigned int r;
asm volatile("mov.u32 %0, %%laneid;" : "=r"(r));
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "BAR.SYNC",
        "control_warp",
        "BAR",
        """
asm volatile("bar.sync 0;" ::: "memory");
result = static_cast<unsigned long long>(threadIdx.x);
""",
    ),
    _probe(
        "MATCH",
        "control_warp",
        "MATCH",
        """
unsigned int a = threadIdx.x & 3U;
unsigned int r = __match_any_sync(0xffffffffU, a);
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "REDUX",
        "control_warp",
        "REDUX",
        """
unsigned int a = threadIdx.x & 7U;
unsigned int r = __reduce_add_sync(0xffffffffU, a);
result = static_cast<unsigned long long>(r);
""",
    ),
    _probe(
        "FP32_FP16_CONVERT",
        "conversion_pack",
        "F2F",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
unsigned short r;
asm volatile("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(a));
result = static_cast<unsigned long long>(r);
""",
        headers=["<cuda_fp16.h>"],
    ),
    _probe(
        "FP32_BF16_CONVERT",
        "conversion_pack",
        "F2F",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 7);
unsigned short r;
asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(a));
result = static_cast<unsigned long long>(r);
""",
        headers=["<cuda_bf16.h>"],
    ),
    _probe(
        "FP8_PACK",
        "conversion_pack",
        "F2FP",
        """
float2 values = make_float2(1.0f + static_cast<float>(threadIdx.x & 3),
                            2.0f + static_cast<float>(threadIdx.x & 3));
__nv_fp8x2_e4m3 packed(values);
result = static_cast<unsigned long long>(packed.__x);
""",
        headers=["<cuda_fp8.h>"],
    ),
    _probe(
        "FP8_UNPACK",
        "conversion_pack",
        "F2FP",
        """
__nv_fp8_e4m3 packed;
packed.__x = static_cast<__nv_fp8_storage_t>(0x38U + (threadIdx.x & 1U));
float r = static_cast<float>(packed);
result = static_cast<unsigned long long>(__float_as_uint(r));
""",
        headers=["<cuda_fp8.h>"],
    ),
    _probe(
        "FP4_CONVERT",
        "conversion_pack",
        "F2FP",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 3);
__nv_fp4_e2m1 packed(a);
result = static_cast<unsigned long long>(packed.__x);
""",
        headers=["<cuda_fp4.h>"],
    ),
    _probe(
        "FP6_CONVERT",
        "conversion_pack",
        "F2FP",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 3);
__nv_fp6_e3m2 packed(a);
result = static_cast<unsigned long long>(packed.__x);
""",
        headers=["<cuda_fp6.h>"],
    ),
    _probe(
        "MX_CONVERT",
        "conversion_pack",
        "F2FP",
        """
float a = 1.0f + static_cast<float>(threadIdx.x & 3);
__nv_fp8_e8m0 scale(a);
result = static_cast<unsigned long long>(scale.__x);
""",
        headers=["<cuda_fp8.h>"],
    ),
]


def probe_by_instruction(instruction):
    for probe in INSTRUCTION_COMPILE_PROBES:
        if probe["instruction"] == instruction:
            return probe
    raise KeyError(f"no compile probe registered for {instruction}")


def arch_to_gencode(arch):
    if arch == "sm_110a":
        return "compute_110a", "sm_110a"
    return "compute_110", "sm_110"


def probe_source(probe):
    headers = ["<cuda_runtime.h>", "<cstdio>"] + probe.get("headers", [])
    header_text = "\n".join(f"#include {header}" for header in headers)
    return f"""{header_text}

extern "C" __global__ __launch_bounds__(32, 1)
void {probe['kernel']}(unsigned long long* out) {{
  unsigned long long result = 0;
{_indent(probe['body'], 2)}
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
  unsigned long long* device_out = nullptr;
  unsigned long long host_out = 0;
  if (report_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_out), sizeof(unsigned long long)),
                        "cudaMalloc")) {{
    return 1;
  }}
  {probe['kernel']}<<<1, 32>>>(device_out);
  if (report_cuda_error(cudaGetLastError(), "kernel_launch")) {{
    cudaFree(device_out);
    return 1;
  }}
  if (report_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize")) {{
    cudaFree(device_out);
    return 1;
  }}
  if (report_cuda_error(cudaMemcpy(&host_out, device_out, sizeof(unsigned long long),
                                   cudaMemcpyDeviceToHost), "cudaMemcpy")) {{
    cudaFree(device_out);
    return 1;
  }}
  cudaFree(device_out);
  std::printf("{{\\"runtime_status\\":\\"runtime_supported\\",\\"result\\":%llu}}\\n", host_out);
  return 0;
}}
"""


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


def _find_entry(entries, kernel):
    for entry in entries:
        if kernel in entry.get("kernel", ""):
            return entry
    return entries[0] if entries else None


def _empty_unavailable_row(probe, arch, reason):
    return {
        "case": probe["case"],
        "instruction": probe["instruction"],
        "category": probe["category"],
        "arch": arch,
        "status": "compile_probe_unavailable",
        "compile_supported": False,
        "runtime_status": "not_run",
        "sass_expected_opcode": probe["sass_opcode"],
        "sass_opcode_present": False,
        "notes": [reason],
    }


def run_instruction_compile_probes(
    output_dir,
    arch,
    selected_instructions=None,
    run_command=None,
    timeout=90,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    probes_dir = output_dir / "instruction_compile_probes"
    probes_dir.mkdir(parents=True, exist_ok=True)
    selected = selected_instructions or DEFAULT_COMPILE_PROBE_INSTRUCTIONS
    probes = [probe_by_instruction(name) for name in selected]
    run_command = run_command or _default_run_command

    if run_command is _default_run_command and not shutil.which("nvcc"):
        rows = [_empty_unavailable_row(probe, arch, "nvcc unavailable") for probe in probes]
        write_instruction_compile_probes(output_dir, rows)
        return rows

    compute_arch, code_arch = arch_to_gencode(arch)
    rows = []
    for probe in probes:
        source = probes_dir / f"{probe['case']}.cu"
        cubin = probes_dir / f"{probe['case']}.cubin"
        keep_dir = probes_dir / f"{probe['case']}.keep"
        keep_dir.mkdir(parents=True, exist_ok=True)
        source.write_text(probe_source(probe))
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
        compile_log = probes_dir / f"{probe['case']}.compile.log"
        _write_command_log(compile_log, compile_result)

        row = {
            "case": probe["case"],
            "instruction": probe["instruction"],
            "category": probe["category"],
            "arch": arch,
            "compute_arch": compute_arch,
            "code_arch": code_arch,
            "source": str(source),
            "cubin": str(cubin),
            "compile_log": str(compile_log),
            "compile_returncode": compile_result["returncode"],
            "compile_supported": compile_result["returncode"] == 0,
            "runtime_status": "not_run",
            "sass_expected_opcode": probe["sass_opcode"],
            "sass_opcode_present": False,
            "sass_opcode_count": 0,
            "sass_manifest": None,
            "notes": [],
        }
        if compile_result["returncode"] != 0:
            row["status"] = "unsupported"
            row["notes"].append("compile probe failed; inspect compile_log for ptxas/nvcc diagnostics")
            rows.append(row)
            continue

        row["status"] = "compile_supported"
        row["notes"].append("compile probe succeeded; latency/throughput benchmark is not measured by this probe")
        if run_command is not _default_run_command or shutil.which("cuobjdump"):
            sass_result = run_command(["cuobjdump", "--dump-sass", str(cubin)], cwd=ROOT, timeout=timeout)
            sass_log = probes_dir / f"{probe['case']}.cuobjdump.log"
            sass_path = probes_dir / f"{probe['case']}.cuobjdump.sass"
            _write_command_log(sass_log, sass_result)
            row["sass_log"] = str(sass_log)
            if sass_result["returncode"] == 0:
                sass_path.write_text(sass_result.get("stdout") or "")
                entries = extract_kernel_entries(sass_result.get("stdout") or "")
                entry = _find_entry(entries, probe["kernel"])
                row["sass_manifest"] = str(sass_path)
                if entry and probe["sass_opcode"]:
                    count = entry.get("opcode_counts", {}).get(probe["sass_opcode"], 0)
                    row["sass_opcode_present"] = count > 0
                    row["sass_opcode_count"] = count
                    if count == 0:
                        row["notes"].append(
                            f"expected SASS opcode {probe['sass_opcode']} was not observed"
                        )
                elif entry:
                    row["sass_opcode_present"] = None

        runtime_exe = probes_dir / f"{probe['case']}.runtime"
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
        runtime_compile_log = probes_dir / f"{probe['case']}.runtime_compile.log"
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
        runtime_log = probes_dir / f"{probe['case']}.runtime.log"
        _write_command_log(runtime_log, runtime_result)
        row["runtime_log"] = str(runtime_log)
        row["runtime_returncode"] = runtime_result["returncode"]
        row["runtime_stdout"] = (runtime_result.get("stdout") or "").strip()
        if runtime_result["returncode"] == 0:
            row["runtime_status"] = "runtime_supported"
            row["status"] = "runtime_supported"
            row["notes"].append("runtime probe launched successfully; latency/throughput benchmark is not measured by this probe")
        else:
            row["runtime_status"] = "runtime_failed"
            row["notes"].append("runtime probe launch failed; inspect runtime_log for CUDA diagnostics")
        rows.append(row)

    write_instruction_compile_probes(output_dir, rows)
    return rows


def write_instruction_compile_probes(output_dir, rows):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / RAW_NAME
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return path
