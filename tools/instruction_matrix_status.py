#!/usr/bin/env python3
import json
from pathlib import Path


STATUS_RAW_NAME = "instruction_matrix_status.json"

REQUIRED_INSTRUCTION_FORMS = [
    {
        "category": "integer_logic",
        "instruction": "IADD3",
        "case_fragments": ["iadd3"],
        "sass_opcodes": ["IADD3"],
    },
    {
        "category": "integer_logic",
        "instruction": "IMAD",
        "case_fragments": ["imad"],
        "exclude_case_fragments": ["imad_hi"],
        "sass_opcodes": ["IMAD"],
    },
    {
        "category": "integer_logic",
        "instruction": "IMAD.HI",
        "case_fragments": ["imad_hi"],
        "sass_opcodes": ["IMAD"],
    },
    {
        "category": "integer_logic",
        "instruction": "LOP3",
        "case_fragments": ["lop3"],
        "sass_opcodes": ["LOP3"],
    },
    {
        "category": "integer_logic",
        "instruction": "SHF",
        "case_fragments": ["shf"],
        "exclude_case_fragments": ["shfl"],
        "sass_opcodes": ["SHF"],
    },
    {
        "category": "integer_logic",
        "instruction": "PRMT",
        "case_fragments": ["prmt"],
        "sass_opcodes": ["PRMT"],
    },
    {
        "category": "integer_logic",
        "instruction": "POPC",
        "case_fragments": ["popc"],
        "sass_opcodes": ["POPC"],
    },
    {
        "category": "integer_logic",
        "instruction": "FLO",
        "case_fragments": ["flo"],
        "sass_opcodes": ["FLO"],
    },
    {
        "category": "integer_logic",
        "instruction": "ISETP",
        "case_fragments": ["isetp"],
        "sass_opcodes": ["ISETP"],
    },
    {
        "category": "integer_logic",
        "instruction": "SEL",
        "case_fragments": ["sel"],
        "sass_opcodes": ["SEL"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT32_ADD",
        "case_fragments": ["int32_add"],
        "sass_opcodes": ["IADD3"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT32_MUL",
        "case_fragments": ["int32_mul"],
        "sass_opcodes": ["IMAD"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT32_DIV",
        "case_fragments": ["int32_div"],
        "sass_opcodes": ["IDIV"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT64_ADD",
        "case_fragments": ["int64_add"],
        "sass_opcodes": ["IADD3"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT64_MUL",
        "case_fragments": ["int64_mul"],
        "sass_opcodes": ["IMAD"],
    },
    {
        "category": "integer_logic",
        "instruction": "INT64_DIV",
        "case_fragments": ["int64_div"],
        "sass_opcodes": ["IDIV"],
    },
    {
        "category": "integer_logic",
        "instruction": "DP4A",
        "case_fragments": ["dp4a"],
        "sass_opcodes": ["IDP"],
    },
    {
        "category": "integer_logic",
        "instruction": "BYTE_HALFWORD_SIMD",
        "case_fragments": ["byte_simd", "halfword_simd"],
        "sass_opcodes": ["IDP"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "FADD",
        "case_fragments": ["fadd"],
        "sass_opcodes": ["FADD"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "FMUL",
        "case_fragments": ["fmul"],
        "sass_opcodes": ["FMUL"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "FFMA",
        "case_fragments": ["ffma"],
        "sass_opcodes": ["FFMA"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "RCP",
        "case_fragments": ["rcp"],
        "sass_opcodes": ["RCP", "MUFU"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "RSQ",
        "case_fragments": ["rsq"],
        "sass_opcodes": ["RSQ", "MUFU"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "SQRT",
        "case_fragments": ["sqrt"],
        "sass_opcodes": ["SQRT", "MUFU"],
        "notes": [
            "sqrt.rn.f32 PTX mapping lowers through MUFU.RSQ plus helper FP instructions on sm_110; treat benchmark rows as mapping evidence, not a standalone SQRT SASS opcode claim."
        ],
    },
    {
        "category": "fp32_fp64",
        "instruction": "DADD",
        "case_fragments": ["dadd"],
        "sass_opcodes": ["DADD"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "DMUL",
        "case_fragments": ["dmul"],
        "sass_opcodes": ["DMUL"],
    },
    {
        "category": "fp32_fp64",
        "instruction": "DFMA",
        "case_fragments": ["dfma"],
        "sass_opcodes": ["DFMA"],
    },
    {
        "category": "sfu_mufu",
        "instruction": "MUFU.EX2",
        "case_fragments": ["mufu_ex2"],
        "sass_opcodes": ["MUFU"],
    },
    {
        "category": "sfu_mufu",
        "instruction": "MUFU.LG2",
        "case_fragments": ["mufu_lg2"],
        "sass_opcodes": ["MUFU"],
    },
    {
        "category": "sfu_mufu",
        "instruction": "MUFU.SIN",
        "case_fragments": ["mufu_sin"],
        "sass_opcodes": ["MUFU"],
    },
    {
        "category": "sfu_mufu",
        "instruction": "MUFU.COS",
        "case_fragments": ["mufu_cos"],
        "sass_opcodes": ["MUFU"],
    },
    {
        "category": "control_warp",
        "instruction": "BRA",
        "case_fragments": ["bra"],
        "sass_opcodes": ["BRA"],
        "notes": [
            "BRA benchmark rows use a warp-uniform taken branch payload; treat them as control-flow mapping evidence, not an arithmetic dependency-chain latency."
        ],
    },
    {
        "category": "control_warp",
        "instruction": "P2R",
        "case_fragments": ["p2r"],
        "sass_opcodes": ["P2R"],
    },
    {
        "category": "control_warp",
        "instruction": "S2R",
        "case_fragments": ["s2r"],
        "sass_opcodes": ["S2R", "CS2R", "S2UR"],
    },
    {
        "category": "control_warp",
        "instruction": "BAR.SYNC",
        "case_fragments": ["bar_sync", "barrier"],
        "sass_opcodes": ["BAR"],
    },
    {
        "category": "control_warp",
        "instruction": "SHFL",
        "case_fragments": ["shfl"],
        "sass_opcodes": ["SHFL"],
    },
    {
        "category": "control_warp",
        "instruction": "VOTE",
        "case_fragments": ["vote"],
        "sass_opcodes": ["VOTE"],
    },
    {
        "category": "control_warp",
        "instruction": "MATCH",
        "case_fragments": ["match"],
        "sass_opcodes": ["MATCH"],
    },
    {
        "category": "control_warp",
        "instruction": "REDUX",
        "case_fragments": ["redux"],
        "sass_opcodes": ["REDUX"],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP32_FP16_CONVERT",
        "case_fragments": ["fp32_fp16", "fp16_convert"],
        "sass_opcodes": ["F2F", "F2FP"],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP32_BF16_CONVERT",
        "case_fragments": ["fp32_bf16", "bf16_convert"],
        "sass_opcodes": ["F2F", "F2FP"],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP8_PACK",
        "case_fragments": ["fp8_pack"],
        "sass_opcodes": ["F2FP"],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP8_UNPACK",
        "case_fragments": ["fp8_unpack"],
        "sass_opcodes": ["F2FP"],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP4_CONVERT",
        "case_fragments": ["fp4_convert"],
        "sass_opcodes": ["F2FP"],
        "notes": [
            "sm_110a native narrow-conversion probes lower FP4 e2m1 packing to F2FP; sm_110 baseline probes may still compile without an observed F2FP opcode."
        ],
    },
    {
        "category": "conversion_pack",
        "instruction": "FP6_CONVERT",
        "case_fragments": ["fp6_convert"],
        "sass_opcodes": ["F2FP"],
        "notes": [
            "sm_110a native narrow-conversion probes lower FP6 e3m2 packing to F2FP; sm_110 baseline probes may still compile without an observed F2FP opcode."
        ],
    },
    {
        "category": "conversion_pack",
        "instruction": "MX_CONVERT",
        "case_fragments": ["mx_convert", "mxfp4"],
        "sass_opcodes": ["F2FP"],
    },
]


def _case_matches(row, form):
    case = str(row.get("case", "")).lower()
    if any(fragment in case for fragment in form.get("exclude_case_fragments", [])):
        return False
    fragments = form.get("case_fragments", [])
    if fragments:
        return any(fragment in case for fragment in fragments)
    opcode = row.get("sass_expected_opcode") or row.get("sass_opcode")
    return bool(opcode and opcode in set(form.get("sass_opcodes", [])))


def _method_status(rows, method, compile_status="compile_probe_pending"):
    if method == "latency":
        matched = [
            row
            for row in rows
            if row.get("method") == "dependent_chain" or "latency" in str(row.get("case", ""))
        ]
    else:
        matched = [
            row
            for row in rows
            if row.get("method") == "ilp_throughput" or "throughput" in str(row.get("case", ""))
        ]
    if matched:
        return "measured"
    if compile_status == "unsupported":
        return "unsupported"
    if compile_status in {"compile_supported", "runtime_supported"}:
        return "not_measured"
    if compile_status == "compile_probe_unavailable":
        return "compile_probe_unavailable"
    return "compile_probe_pending"


def _compile_probe_matches(row, form):
    if row.get("instruction") == form["instruction"]:
        return True
    return _case_matches(row, form)


def _compile_status(rows):
    statuses = {row.get("status") for row in rows}
    if "runtime_supported" in statuses:
        return "runtime_supported"
    if "compile_supported" in statuses:
        return "compile_supported"
    if "unsupported" in statuses:
        return "unsupported"
    if "compile_probe_unavailable" in statuses:
        return "compile_probe_unavailable"
    return "compile_probe_pending"


def _notable_compile_notes(compile_rows):
    notes = []
    for row in compile_rows:
        for note in row.get("notes", []):
            if (
                note.startswith("expected SASS opcode")
                or "failed" in note
                or "unavailable" in note
            ):
                notes.append(note)
    return sorted(set(notes))


def _status_notes(rows, compile_rows, compile_status, form=None):
    if not rows and not compile_rows:
        return ["No compile/runtime probe has been implemented for this instruction form yet."]
    form_notes = list((form or {}).get("notes", []))
    compile_notes = _notable_compile_notes(compile_rows)
    if not rows and compile_status == "runtime_supported":
        return ["Runtime probe launched successfully; latency/throughput benchmark is not measured yet."] + form_notes + compile_notes
    if not rows and compile_status == "compile_supported":
        return ["Compile probe succeeded; latency/throughput benchmark is not measured yet."] + form_notes + compile_notes
    if not rows and compile_status == "unsupported":
        return [
            "Compile probe failed; instruction form is recorded as unsupported for this toolchain/arch until a better probe proves otherwise."
        ] + form_notes + compile_notes
    if not rows and compile_status == "compile_probe_unavailable":
        return ["Compile probe could not run because the required toolchain was unavailable."] + form_notes + compile_notes
    if any(row.get("valid_sass") is True for row in rows):
        return ["Benchmark rows exist with at least one strict SASS-valid row."] + form_notes + compile_notes
    if any(row.get("sass_opcode_present") is True for row in rows):
        return [
            "Benchmark rows exist with opcode evidence, but strict dynamic SASS count validation is not complete."
        ] + form_notes + compile_notes
    return ["Benchmark rows exist, but opcode evidence is missing or unmapped."] + form_notes + compile_notes


def build_instruction_matrix_status(benchmarks=None, compile_probes=None):
    benchmarks = list(benchmarks or [])
    compile_probes = list(compile_probes or [])
    rows = []
    for form in REQUIRED_INSTRUCTION_FORMS:
        matched = [row for row in benchmarks if _case_matches(row, form)]
        compile_rows = [row for row in compile_probes if _compile_probe_matches(row, form)]
        compile_status = _compile_status(compile_rows)
        status = "measured" if matched else compile_status
        rows.append(
            {
                "category": form["category"],
                "instruction": form["instruction"],
                "status": status,
                "compile_status": compile_status,
                "runtime_status": compile_status if compile_status == "runtime_supported" else (
                    "not_run" if compile_status == "compile_supported" else compile_status
                ),
                "latency_status": _method_status(matched, "latency", compile_status),
                "throughput_status": _method_status(matched, "throughput", compile_status),
                "measured_cases": sorted({row.get("case", "unknown") for row in matched}),
                "compile_probe_cases": sorted({row.get("case", "unknown") for row in compile_rows}),
                "sass_opcodes": form.get("sass_opcodes", []),
                "sass_opcode_present": any(
                    row.get("sass_opcode_present") is True for row in matched + compile_rows
                ),
                "valid_sass_rows": sum(1 for row in matched if row.get("valid_sass") is True),
                "strict_sass_rows": sum(1 for row in matched if row.get("sass_strict_count_match") is True),
                "notes": _status_notes(matched, compile_rows, compile_status, form),
            }
        )
    return rows


def write_instruction_matrix_status(output_dir, benchmarks=None, compile_probes=None):
    output_dir = Path(output_dir)
    rows = build_instruction_matrix_status(benchmarks, compile_probes)
    path = output_dir / STATUS_RAW_NAME
    path.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    return path
