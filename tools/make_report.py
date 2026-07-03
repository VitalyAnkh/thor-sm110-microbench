#!/usr/bin/env python3
import argparse
import copy
import html
import json
from pathlib import Path


REPORT_SECTIONS = [
    "0. Executive Summary",
    "1. Platform",
    "2. Methodology",
    "3. Instruction Latency and Throughput",
    "4. Pipeline / Issue / Scheduler",
    "5. Memory Hierarchy",
    "6. Async Copy / TMA / Cluster",
    "7. TensorCore",
    "8. Workload Implications",
    "9. Power / Thermal / Efficiency",
    "10. Comparison with SM_120 Methodology",
    "11. Open Questions",
    "Appendix A. Raw Case Manifest",
    "Appendix B. SASS Snippets",
    "Appendix C. Reproduction Commands",
]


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


def _tensorcore_cutlass_precision(row):
    return str(row.get("precision", "")).lower()


def load_manifest(input_dir):
    path = Path(input_dir) / "manifest.json"
    if path.exists():
        return json.loads(path.read_text())
    return {
        "device": {},
        "toolchain": {},
        "benchmarks": [],
        "unsupported_features": [],
        "notes": [f"No manifest found at {path}"],
    }


def build_params(manifest):
    return {
        "device": manifest.get("device", {}),
        "toolchain": manifest.get("toolchain", {}),
        "toolchain_ldd": manifest.get("toolchain_ldd", {}),
        "cuda_samples_device_query": manifest.get("cuda_samples_device_query", {}),
        "arch_probes": manifest.get("arch_probes", {}),
        "compile_artifacts": manifest.get("compile_artifacts", {}),
        "compile_artifact_rows": manifest.get("compile_artifact_rows", []),
        "power_mode": manifest.get("power_mode", {}),
        "suite_scaffold": manifest.get("suite_scaffold", []),
        "instruction_latency": {
            row.get("case", f"case_{idx}"): row
            for idx, row in enumerate(manifest.get("benchmarks", []))
            if "latency" in row.get("case", "")
            or "throughput" in row.get("case", "")
            or row.get("method") in {"dependent_chain", "ilp_throughput"}
        },
        "issue_pipeline": manifest.get("issue_pipeline", {}),
        "async_tma_cluster": manifest.get("async_tma_cluster", {}),
        "async_tma_cluster_probes": manifest.get("async_tma_cluster_probes", []),
        "async_mbarrier_cluster_rows": manifest.get("async_mbarrier_cluster_rows", []),
        "async_dsmem_rows": manifest.get("async_dsmem_rows", []),
        "async_tma_rows": manifest.get("async_tma_rows", []),
        "workload_gemm_attention": manifest.get("workload_gemm_attention", {}),
        "workload_gemm_attention_rows": manifest.get("workload_gemm_attention_rows", []),
        "memory": manifest.get("memory", {}),
        "memory_rows": manifest.get("memory_rows", []),
        "tensorcore": manifest.get("tensorcore", {}),
        "tensorcore_feature_rows": manifest.get("tensorcore_feature_rows", []),
        "tensorcore_cutlass_rows": manifest.get("tensorcore_cutlass_rows", []),
        "power_model": manifest.get("power_model", {}),
        "power_model_rows": manifest.get("power_model_rows", []),
        "power_active_sm_rows": manifest.get("power_active_sm_rows", []),
        "power_rail_rows": manifest.get("power_rail_rows", []),
        "power_empirical_model": manifest.get("power_empirical_model", {}),
        "thermal_guard_events": manifest.get("thermal_guard_events", []),
        "thermal_guard_summary": manifest.get("thermal_guard_summary", {}),
        "instruction_compile_probes": manifest.get("instruction_compile_probes", []),
        "instruction_matrix_status": manifest.get("instruction_matrix_status", []),
        "unsupported_features": manifest.get("unsupported_features", []),
    }


def _table(rows):
    if not rows:
        return "No verified rows yet.\n"
    header = (
        "| Case | Min cycles | Median cycles | Strict SASS | SASS evidence | SASS manifest |\n"
        "|---|---:|---:|---|---|---|\n"
    )
    body = []
    for row in rows:
        body.append(
            "| {case} | {min_cycles} | {median_cycles} | {valid} | {evidence} | {sass} |".format(
                case=row.get("case", "unknown"),
                min_cycles=row.get("cycles_min", "n/a"),
                median_cycles=row.get("cycles_median", "n/a"),
                valid=row.get("valid_sass", "unknown"),
                evidence=_sass_evidence(row),
                sass=row.get("sass_manifest", "n/a"),
            )
        )
    return header + "\n".join(body) + "\n"


def _sass_evidence(row):
    opcode = row.get("sass_expected_opcode")
    if not opcode:
        return "not checked"
    count = row.get("sass_static_opcode_count", row.get("sass_opcode_count", 0))
    if row.get("sass_opcode_present") is True:
        evidence = f"{opcode} present ({count}); static {count}"
    elif row.get("sass_opcode_present") is False:
        evidence = f"{opcode} missing"
    else:
        evidence = "not checked"
    dynamic = row.get("sass_dynamic_expected_opcode_count")
    if dynamic is not None:
        evidence += f"; dynamic payload {dynamic}"
    strict = row.get("sass_strict_count_match")
    if strict is not None:
        evidence += "; strict count match" if strict else "; strict count mismatch"
    control_words = row.get("sass_control_word_count")
    encoded = row.get("sass_encoded_instruction_count")
    if control_words is not None and encoded is not None:
        evidence += f"; control words {control_words}/{encoded}"
    helper_instruction_count = row.get("sass_helper_instruction_count")
    helper_opcode_count = row.get("sass_helper_opcode_count")
    if helper_instruction_count is not None and helper_opcode_count is not None:
        evidence += f"; helpers {helper_instruction_count} inst / {helper_opcode_count} opcodes"
    if row.get("sass_reuse_flags_present"):
        evidence += "; reuse flags present"
    return evidence


def _instruction_status_table(rows):
    if not rows:
        return "No instruction status rows recorded.\n"
    header = (
        "| Instruction | Category | Status | Compile | Latency | Throughput | Measured cases | Compile probes | Notes |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
    )
    body = []
    for row in rows:
        cases = ", ".join(row.get("measured_cases", [])) or "none"
        compile_cases = ", ".join(row.get("compile_probe_cases", [])) or "none"
        notes = " ".join(row.get("notes", []))
        body.append(
            "| {instruction} | {category} | {status} | {compile_status} | {latency} | {throughput} | {cases} | {compile_cases} | {notes} |".format(
                instruction=row.get("instruction", "unknown"),
                category=row.get("category", "unknown"),
                status=row.get("status", "unknown"),
                compile_status=row.get("compile_status", "unknown"),
                latency=row.get("latency_status", "unknown"),
                throughput=row.get("throughput_status", "unknown"),
                cases=cases,
                compile_cases=compile_cases,
                notes=notes,
            )
        )
    return header + "\n".join(body) + "\n"


def _suite_scaffold(scaffold):
    if not scaffold:
        return "No suite scaffold recorded.\n"
    lines = []
    for row in scaffold:
        outputs = ", ".join(row.get("planned_outputs", [])) or "no outputs declared"
        lines.append(f"- {row.get('suite', 'unknown')}: {row.get('status', 'unknown')} ({outputs})")
    return "\n".join(lines) + "\n"


def _web_status_class(status):
    if status in {"implemented_smoke", "supported", "measured", "compile_supported", "runtime_supported"}:
        return "ok"
    if status in {"implemented_slice", "implemented_probe_slice", "not_measured"}:
        return "partial"
    if status in {"planned_not_implemented", "unsupported", "compile_probe_pending", "compile_probe_unavailable"}:
        return "pending"
    return "unknown"


def _suite_status_svg(scaffold):
    width = 760
    row_h = 34
    height = max(120, 38 + row_h * max(1, len(scaffold)))
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" role="img" '
        'aria-label="Suite implementation status">'.format(w=width, h=height),
        '<rect width="100%" height="100%" fill="#f8fafc"/>',
        '<text x="20" y="26" font-family="Arial, sans-serif" font-size="16" font-weight="700" fill="#17202a">'
        'Suite implementation status</text>',
    ]
    colors = {
        "implemented_smoke": "#1f9d55",
        "implemented_slice": "#0f7490",
        "implemented_probe_slice": "#0f7490",
        "planned_not_implemented": "#c58a00",
    }
    for idx, row in enumerate(scaffold or [{"suite": "none", "status": "unknown"}]):
        y = 48 + idx * row_h
        status = row.get("status", "unknown")
        color = colors.get(status, "#6b7280")
        rows.append(f'<circle cx="28" cy="{y - 5}" r="7" fill="{color}"/>')
        rows.append(
            '<text x="46" y="{y}" font-family="Arial, sans-serif" font-size="13" fill="#17202a">{suite}</text>'.format(
                y=y,
                suite=html.escape(row.get("suite", "unknown")),
            )
        )
        rows.append(
            '<text x="290" y="{y}" font-family="Arial, sans-serif" font-size="13" fill="#4b5563">{status}</text>'.format(
                y=y,
                status=html.escape(status),
            )
        )
    rows.append("</svg>")
    return "\n".join(rows) + "\n"


def _web_benchmark_rows(benchmarks):
    if not benchmarks:
        return '<tr><td colspan="6">No benchmark rows recorded.</td></tr>'
    rows = []
    for row in benchmarks:
        valid = row.get("valid_sass", "unknown")
        cls = "ok" if valid is True else "pending" if valid is False else "unknown"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('case', 'unknown')))}</td>"
            f"<td>{html.escape(str(row.get('cycles_min', 'n/a')))}</td>"
            f"<td>{html.escape(str(row.get('cycles_median', 'n/a')))}</td>"
            f'<td><span class="pill {cls}">{html.escape(str(valid))}</span></td>'
            f"<td>{html.escape(_sass_evidence(row))}</td>"
            f"<td>{html.escape(str(row.get('sass_manifest', 'n/a')))}</td>"
            "</tr>"
        )
    return "\n".join(rows)


def _web_instruction_status_rows(rows):
    if not rows:
        return '<tr><td colspan="6">No instruction status rows recorded.</td></tr>'
    body = []
    for row in rows:
        status = row.get("status", "unknown")
        cls = _web_status_class(status)
        cases = ", ".join(row.get("measured_cases", [])) or "none"
        compile_status = row.get("compile_status", "unknown")
        body.append(
            "<tr>"
            f"<td>{html.escape(str(row.get('instruction', 'unknown')))}</td>"
            f"<td>{html.escape(str(row.get('category', 'unknown')))}</td>"
            f'<td><span class="pill {cls}">{html.escape(str(status))}</span></td>'
            f"<td>{html.escape(str(compile_status))}</td>"
            f"<td>{html.escape(str(row.get('latency_status', 'unknown')))}</td>"
            f"<td>{html.escape(cases)}</td>"
            "</tr>"
        )
    return "\n".join(body)


def _fmt(value, default="未记录"):
    if value is None or value == "":
        return default
    return str(value)


def _fmt_int(value, default="未记录"):
    try:
        return f"{int(float(value)):,}"
    except (TypeError, ValueError):
        return default


def _fmt_float(value, digits=2, default="未记录"):
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return default


def _fmt_bytes(value):
    try:
        size = float(value)
    except (TypeError, ValueError):
        return "未记录"
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return "未记录"


def _median(values):
    numeric = []
    for value in values:
        try:
            numeric.append(float(value))
        except (TypeError, ValueError):
            pass
    if not numeric:
        return None
    numeric.sort()
    mid = len(numeric) // 2
    if len(numeric) % 2:
        return numeric[mid]
    return (numeric[mid - 1] + numeric[mid]) / 2.0


def _sum_int_field(rows, field):
    total = 0
    for row in rows:
        try:
            total += int(float(row.get(field) or 0))
        except (TypeError, ValueError):
            pass
    return total


def _unique_values(rows, key):
    values = []
    seen = set()
    for row in rows:
        value = row.get(key)
        if value in (None, "") or value in seen:
            continue
        seen.add(value)
        values.append(value)
    return values


def _paper_metric(label, value, note):
    return (
        '<article class="metric-card">'
        f"<strong>{html.escape(str(value))}</strong>"
        f"<span>{html.escape(label)}</span>"
        f"<p>{html.escape(note)}</p>"
        "</article>"
    )


def _paper_status_list(rows, limit=14):
    if not rows:
        return "<li>未记录 instruction status matrix。</li>"
    items = []
    for row in rows[:limit]:
        items.append(
            "<li><strong>{}</strong>：{}，latency={}，throughput={}。</li>".format(
                html.escape(str(row.get("instruction", "unknown"))),
                html.escape(str(row.get("status", "unknown"))),
                html.escape(str(row.get("latency_status", "unknown"))),
                html.escape(str(row.get("throughput_status", "unknown"))),
            )
        )
    if len(rows) > limit:
        items.append(f"<li>其余 {len(rows) - limit} 个指令族见 manifest 和参数 JSON。</li>")
    return "\n".join(items)


def _paper_cutlass_rows(rows):
    if not rows:
        return "<li>未记录 CUTLASS / TCGen05 行。</li>"
    items = []
    for row in rows:
        label = _cutlass_blackwell_feature_label(row) or row.get("precision") or row.get("source", "cutlass")
        throughput = row.get("throughput_tflops") or row.get("tflops") or row.get("gflops")
        unit = "TFLOP/s" if row.get("throughput_tflops") else "GFLOP/s"
        sass = row.get("sass_expected_opcode") or "未记录"
        items.append(
            "<li><strong>{}</strong>：arch={}，shape={}，throughput={} {}，SASS={}，source={}。</li>".format(
                html.escape(str(label)),
                html.escape(str(row.get("arch", "unknown"))),
                html.escape(str(row.get("shape", "unknown"))),
                html.escape(_fmt(throughput)),
                unit,
                html.escape(str(sass)),
                html.escape(str(row.get("source", "unknown"))),
            )
        )
    return "\n".join(items)


def build_paper_html(input_dir, params):
    manifest = load_manifest(input_dir)
    device = manifest.get("device", {})
    benchmarks = manifest.get("benchmarks", [])
    status_rows = manifest.get("instruction_matrix_status", [])
    memory_rows = manifest.get("memory_rows", [])
    workload_rows = manifest.get("workload_gemm_attention_rows", [])
    tensor_rows = manifest.get("tensorcore_feature_rows", [])
    cutlass_rows = manifest.get("tensorcore_cutlass_rows", [])
    async_rows = manifest.get("async_tma_rows", [])
    dsmem_rows = manifest.get("async_dsmem_rows", [])
    power_rows = manifest.get("power_model_rows", [])
    power_model = manifest.get("power_empirical_model", {})
    cuda_samples = manifest.get("cuda_samples_device_query", {})
    scaffold = manifest.get("suite_scaffold", [])
    compile_artifacts = manifest.get("compile_artifacts", {})
    compile_artifact_rows = manifest.get("compile_artifact_rows", [])
    measured_instr = [row for row in status_rows if row.get("status") == "measured"]
    residual_instr = [
        row
        for row in status_rows
        if row.get("status") == "runtime_supported"
        and row.get("latency_status") != "measured"
        and row.get("throughput_status") != "measured"
    ]
    opcode_present = sum(1 for row in benchmarks if row.get("sass_opcode_present") is True)
    strict_count = sum(1 for row in benchmarks if row.get("valid_sass") is True)
    sass_control_rows = [
        row
        for row in benchmarks
        if row.get("sass_control_word_count") is not None and row.get("sass_encoded_instruction_count") is not None
    ]
    sass_helper_rows = [row for row in benchmarks if row.get("sass_helper_opcode_counts") is not None]
    sass_control_word_total = _sum_int_field(sass_control_rows, "sass_control_word_count")
    sass_encoded_total = _sum_int_field(sass_control_rows, "sass_encoded_instruction_count")
    sass_helper_instruction_total = _sum_int_field(sass_helper_rows, "sass_helper_instruction_count")
    mem_methods = _unique_values(memory_rows, "method")
    workload_precisions = _unique_values(workload_rows, "precision")
    tma_cycles = _median(row.get("cycles_per_operation") for row in async_rows)
    dsmem_cycles = _median(row.get("cycles_per_operation") for row in dsmem_rows)
    power_coeffs = power_model.get("coefficients", {})
    title = "Jetson Thor SM_110 微架构综述"
    subtitle = "基于本机 microbenchmark、SASS 和功耗日志的可审计长文版解读"
    repo_url = "https://github.com/VitalyAnkh/thor-sm110-microbench"
    pages_url = "https://vitalyankh.github.io/thor-sm110-microbench/"
    run_label = Path(input_dir).name or "当前 manifest"
    residual_names = [str(row.get("instruction", "unknown")) for row in residual_instr]
    residual_label = "、".join(residual_names) if residual_names else "无"
    residual_next_item = (
        f"继续寻找 {residual_label} residual latency/throughput 的 native opcode 或 architecture-specific timing 方法。"
        if residual_names
        else "当前没有 residual runtime-supported-only 指令行；后续新增指令时继续保持 SASS 和计时证据同步。"
    )
    narrow_convert_instr = [
        row
        for row in status_rows
        if row.get("instruction") in {"FP4_CONVERT", "FP6_CONVERT", "MX_CONVERT"}
    ]
    narrow_convert_measured = [
        row
        for row in narrow_convert_instr
        if row.get("throughput_status") == "measured" and row.get("sass_opcode_present") is True
    ]
    narrow_convert_note = (
        f"本轮 sm_110a narrow-conversion slice 已把 {len(narrow_convert_measured)}/3 个 FP4/FP6/MX 状态行推进到 throughput measured，且均有 F2FP opcode evidence。"
        if narrow_convert_instr
        else "当前 manifest 未包含 FP4/FP6/MX narrow-conversion 状态行。"
    )

    metrics = "\n".join(
        [
            _paper_metric("设备", device.get("name", "unknown"), "来自本机 CUDA device query。"),
            _paper_metric("Compute Capability", device.get("compute_capability", "unknown"), "以本机 deviceQuery 为准。"),
            _paper_metric("SM 数", _fmt_int(device.get("multiProcessorCount")), "用于 active-SM 与吞吐归一化。"),
            _paper_metric("L2 Cache", _fmt_bytes(device.get("l2CacheSize")), "CUDA runtime 属性。"),
            _paper_metric("全局内存", _fmt_bytes(device.get("totalGlobalMem")), "CUDA runtime 属性。"),
            _paper_metric("benchmark 行", _fmt_int(len(benchmarks)), f"{run_label} summary rows。"),
            _paper_metric("opcode evidence", f"{opcode_present}/{len(benchmarks)}", "SASS 中出现预期 opcode 的行数。"),
            _paper_metric("strict SASS", f"{strict_count}/{len(benchmarks)}", "静态指令数严格匹配动态 payload 的行数。"),
            _paper_metric(
                "control words",
                f"{sass_control_word_total}/{sass_encoded_total}",
                f"{len(sass_control_rows)} 行记录了 raw scheduling/control word。",
            ),
            _paper_metric(
                "helper opcodes",
                _fmt_int(sass_helper_instruction_total),
                f"{len(sass_helper_rows)} 行记录了非 payload helper opcode 摘要。",
            ),
        ]
    )
    suite_items = "\n".join(
        f"<li><strong>{html.escape(str(row.get('suite', 'unknown')))}</strong>：{html.escape(str(row.get('status', 'unknown')))}</li>"
        for row in scaffold
    )
    residual_items = (
        "\n".join(
            "<li><strong>{}</strong>：runtime probe 有证据，但当前没有可防御的 native opcode/计时路径。</li>".format(
                html.escape(str(row.get("instruction", "unknown")))
            )
            for row in residual_instr
        )
        or "<li>当前 manifest 中没有残余 runtime-supported-only 指令行。</li>"
    )
    official_fp_note = (
        "NVIDIA 官方 Jetson Thor 介绍把 Thor/T5000 放在 Blackwell GPU 平台语境下，列出 96 个第五代 Tensor Core、"
        "最高 sparse FP4 AI compute，并说明 Transformer Engine 可在 FP4/FP8 精度间动态切换；本文只把这些作为"
        "平台能力背景，微基准结论仍以本仓库实测为准。"
    )
    tcgen05_note = (
        "NVIDIA CUTLASS 的 Blackwell GEMM 文档把高性能低精度路径描述为 tcgen05.mma，而不是传统 WMMA C++ API。"
        "因此本文把 WMMA 视为兼容性探针，把 CUTLASS Blackwell/TCGen05 结果和 SASS 中的 UTCQMMA、UTCOMMA 作为"
        " Thor 上 FP8、FP4、MX、FP6 Tensor Core 能力的主要本机证据。"
    )
    sass_control_note = (
        f"本轮 manifest 有 {len(sass_control_rows)} 行 benchmark 携带 raw control/scheduling word 计数，"
        f"累计 {sass_control_word_total}/{sass_encoded_total} 条 encoded instruction 匹配到 cuobjdump 后续 control word。"
        if sass_control_rows
        else "当前 manifest 尚未携带 raw control/scheduling word 计数。"
    )
    sass_helper_note = (
        f"helper opcode summary 覆盖 {len(sass_helper_rows)} 行，累计记录 {sass_helper_instruction_total} 条非 payload helper 指令；"
        "这些 helper 被当作污染/上下文证据，而不是吞吐 payload。"
        if sass_helper_rows
        else "当前 manifest 尚未携带 helper opcode summary。"
    )
    complete_compile_artifact_targets = int(
        compile_artifacts.get(
            "complete_targets",
            sum(1 for row in compile_artifact_rows if row.get("complete")),
        )
        or 0
    )
    total_compile_artifact_targets = int(
        compile_artifacts.get("targets", len(compile_artifact_rows)) or 0
    )
    compile_artifact_note = (
        f"complete compile artifact targets: {complete_compile_artifact_targets}/{total_compile_artifact_targets}。"
        if total_compile_artifact_targets
        else "当前 manifest 尚未记录 compile artifact retention rows。"
    )
    complete_compile_rows = [row for row in compile_artifact_rows if row.get("complete")]
    incomplete_compile_rows = [row for row in compile_artifact_rows if not row.get("complete")]
    compile_target_examples = ", ".join(
        str(row.get("target", "unknown")) for row in complete_compile_rows[:6]
    )
    if not compile_target_examples:
        compile_target_examples = "未记录"

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="assets/style.css">
</head>
<body class="paper-body">
  <header class="paper-hero">
    <nav class="paper-links" aria-label="页面导航">
      <a href="index.html">数据报告</a>
      <a href="manifest.json">Manifest</a>
      <a href="thor_sm110_params.json">参数 JSON</a>
      <a href="{repo_url}">GitHub</a>
    </nav>
    <p class="eyebrow">Jetson Thor / T5000 Blackwell GPU</p>
    <h1>{html.escape(title)}</h1>
    <p class="paper-subtitle">{html.escape(subtitle)}</p>
  </header>

  <main class="paper-main">
    <section id="abstract" class="paper-section">
      <h2>摘要</h2>
      <p>本文是 <code>thor-sm110-microbench</code> 的中文论文式综述页，目标不是复述所有原始表格，而是把本机 Jetson Thor 上已经跑通的 microbenchmark、SASS 反汇编、CUDA API 返回值、CUTLASS/TCGen05 证据、功耗日志和发布工件组织成一篇可以连续阅读的微架构解读。</p>
      <p>当前公开页面基于 <code>{html.escape(run_label)}</code>：官方 CUDA samples <code>deviceQuery</code> 返回 <code>{html.escape(str(cuda_samples.get('stdout_artifact', 'unavailable')))}</code>，设备为 <strong>{html.escape(str(device.get('name', 'unknown')))}</strong>，compute capability 为 <strong>{html.escape(str(device.get('compute_capability', 'unknown')))}</strong>。所有“结论”都被分成实测、推测模型和待证三类，避免把 SM_120 或桌面 Blackwell 的结论直接迁移到 Thor。</p>
      <p>本文的写法刻意接近论文：先说明研究问题与证据等级，再分别讨论指令、发射、存储、异步通路、Tensor Core、工作负载和功耗。每个小节都先给解释，再给数据入口；读者不需要先读完整 CSV 才能理解结论边界。</p>
      <div class="metric-grid">{metrics}</div>
    </section>

    <section id="toc" class="paper-section">
      <h2>目录</h2>
      <ol class="toc-list">
        <li><a href="#core-findings">核心结论</a></li>
        <li><a href="#contributions">本文贡献</a></li>
        <li><a href="#reading-guide">读法建议</a></li>
        <li><a href="#evidence">证据边界与方法</a></li>
        <li><a href="#official-alignment">官方规格与本机证据的对齐</a></li>
        <li><a href="#methodology">微基准设计</a></li>
        <li><a href="#compile-artifacts">编译产物留档与复现性</a></li>
        <li><a href="#platform">平台与 SM_110 基线</a></li>
        <li><a href="#instructions">指令延迟与吞吐</a></li>
        <li><a href="#pipeline">issue pipeline 与 warp scheduler</a></li>
        <li><a href="#memory">存储层级</a></li>
        <li><a href="#async">Async copy、TMA、Cluster 与 DSMEM</a></li>
        <li><a href="#tensorcore">Tensor Core 与 TCGen05</a></li>
        <li><a href="#workload">GEMM / Attention 工作负载含义</a></li>
        <li><a href="#power">功耗、温度与经验模型</a></li>
        <li><a href="#artifact-map">可复现工件地图</a></li>
        <li><a href="#sm120">与 SM_120 方法学的关系</a></li>
        <li><a href="#limits">局限与下一步</a></li>
      </ol>
    </section>

    <section id="core-findings" class="paper-section">
      <h2>核心结论</h2>
      <p>第一，Thor 不能只按 <code>sm_110</code> baseline 判断。<code>sm_110</code> 对某些 narrow conversion 会走 fallback 或 helper 序列，而本轮 <code>sm_110a</code> 证据已经显示 FP4、FP6、MX narrow conversion 可落到 <code>F2FP</code> 家族，并且相应状态行已推进到 throughput measured。</p>
      <p>第二，FP8 不应再被判为 Thor 不支持。更准确的说法是：CUDA WMMA C++ API 路径没有暴露 FP8 fragment specialization，但 Thor/T5000 的官方 Blackwell 平台定位、CUTLASS Blackwell TCGen05 GEMM、以及本机 <code>UTCQMMA</code> SASS 证据共同支持 FP8 Tensor Core 路径存在。</p>
      <p>第三，当前 instruction matrix 已经覆盖大多数可防御的单指令或可控 PTX 映射；剩余 <code>INT32_DIV</code>、<code>INT64_DIV</code>、<code>P2R</code> 不是“没有运行”，而是没有找到能把 native opcode、计时语义和 SASS 证据同时闭合的方法。</p>
      <p>第四，memory、async/TMA/cluster、workload 和 power 章节目前是 bounded slices。它们已经提供方向正确的实测入口，但不能被读成完整数据中心级 profiling 报告。</p>
      <p>第五，本仓库的价值在于证据链：每个结论都要能回到 manifest、raw JSONL、SASS dump、生成脚本或官方资料。读者若不同意某个解释，应能定位到对应 artifact 重新计算。</p>
    </section>

    <section id="contributions" class="paper-section">
      <h2>本文贡献</h2>
      <p>本文的第一项贡献是把 Jetson Thor 的微架构研究拆成可审计层级：平台规格、编译入口、SASS lowering、单指令 microbenchmark、memory/async slice、Tensor Core 路径、workload proxy 和功耗观测分别给出证据，不把任一层级当作全部真相。</p>
      <p>第二项贡献是修正 FP8/FP4/MX 判断方法：Thor 的 Blackwell Tensor Core 能力需要结合官方 Thor/T5000 资料、CUTLASS Blackwell TCGen05 路径和本机 SASS opcode，而不能只用传统 WMMA fragment probe 得出否定结论。</p>
      <p>第三项贡献是把 SASS validation 从“是否出现目标 opcode”推进到更细的证据摘要：{html.escape(sass_control_note)} {html.escape(sass_helper_note)}</p>
      <p>第四项贡献是给出可复现发布路径：GitHub Pages 保留轻量 manifest、params、HTML 和 Markdown，完整 raw run 留在本机；这样页面可公开阅读，研究者仍能从脚本和 run label 复现实验。</p>
    </section>

    <section id="reading-guide" class="paper-section">
      <h2>读法建议</h2>
      <p>微基准不是结论本身。微基准只是把复杂 GPU 行为拆成可观察信号；真正的结论来自三个问题：这个信号是否可重复、SASS 是否确认了被测路径、以及该路径是否代表目标工作负载。</p>
      <p>因此，阅读本文时不要只看一行 latency 或 TFLOP/s。先看该行的 <code>method</code>、<code>selected_arch</code>、opcode evidence、strict SASS 状态和 source，再判断它适合回答哪个问题。</p>
      <p>本文使用“实测、推测模型、待证”三类标签来降低误读风险。实测不等于全覆盖，推测模型不等于硬件结构，待证也不等于不支持。</p>
      <p>如果你要优化 kernel，优先使用 instruction、memory、Tensor Core 和 workload 章节的交集：单项 microbenchmark 可以解释瓶颈来源，但最终 kernel 仍需要端到端 correctness 与吞吐验证。</p>
    </section>

    <section id="evidence" class="paper-section">
      <h2>证据边界与方法</h2>
      <p>本研究采用和公开 SM_120 microbenchmark 工作相近的方法：构造小内核、用 <code>clock64()</code> 计时、保留 raw JSONL、dump SASS，并把每个 case 的编译 flag、工具版本、运行参数和 SASS 验证结果写进 manifest。不同之处是：Thor 的结论只从本机证据推出，SM_120 只作为方法参考。</p>
      <p>当前报告页不是“广告规格表”。例如 Tensor Core 的 FP8/FP4/MX 结论来自本地 CUTLASS Blackwell TCGen05 路径和 SASS opcode，而不是只因为官方材料提到平台支持 FP8。{html.escape(official_fp_note)}</p>
      <p>SASS 证据也分层处理：opcode presence 表示目标 opcode 在对应 kernel dump 中出现；strict count match 表示静态 opcode 数和动态 payload 计数完全一致。looped kernel 常常只有前者，不应被误读为无效，也不应被夸大成完整动态 trace。</p>
      <p>{html.escape(sass_control_note)} 这些 raw words 目前只作为“反汇编中存在调度/control 字段”的证据；本文不会在未完成 bit 语义反推前宣称 stall、yield 或 scoreboard 的具体编码。{html.escape(sass_helper_note)}</p>
      <p>本机 raw 数据大于适合直接发布的体量，所以公开页面保留摘要和机器可读参数，完整重跑入口保留在仓库脚本中。这个取舍让 GitHub Pages 可读，同时不牺牲本地可复现路径。</p>
      <ul class="claim-list">
        <li><span class="claim measured">实测</span>：CUDA API、deviceQuery、benchmark raw rows、SASS、CUTLASS 输出或 tegrastats/hwmon 直接支持。</li>
        <li><span class="claim inferred">推测模型</span>：例如功耗线性模型，只用于解释趋势，不当作硬件真相。</li>
        <li><span class="claim pending">待证</span>：runtime probe 存在但没有 clean native opcode 或可防御计时路径的项目。</li>
      </ul>
    </section>

    <section id="official-alignment" class="paper-section">
      <h2>官方规格与本机证据的对齐</h2>
      <p>NVIDIA 官方 Jetson Thor 博客把 Jetson AGX Thor 描述为 Blackwell GPU 平台，并给出 128 GB 内存、最高 2070 sparse FP4 TFLOPS、40-130 W 功耗包络等平台级信息。本文不把这些数字当作 microbenchmark 测量值，只用它们约束“Thor 应该具备什么能力”的先验。</p>
      <p>同一篇官方材料还说明 Thor 引入 native FP4 quantization，Transformer Engine 可在 FP4 和 FP8 之间动态切换；规格表中 T5000 GPU 行列出 96 个 Blackwell 第五代 Tensor Core。这个背景直接反驳“Thor 没有 FP8/FP4 方向能力”的粗略判断。</p>
      <p>与官方规格对齐后，本机证据进一步区分 API 层和硬件路径：WMMA 只是兼容性探针，不能作为 Thor FP8 能力的唯一判据；CUTLASS Blackwell 例程、<code>tcgen05.mma</code> 语义和 <code>UTCQMMA</code>/<code>UTCOMMA</code> SASS 才是本页低精度 Tensor Core 结论的主线。</p>
      <p>{html.escape(tcgen05_note)}</p>
    </section>

    <section id="methodology" class="paper-section">
      <h2>微基准设计</h2>
      <p>latency 用 dependent chain 降低 ILP 干扰；throughput 用 ILP sweep 逐步增加独立链数，观察同一 opcode 在更多可并行工作下的 issue 极限。两者回答的问题不同，不能混成一个“速度”指标。</p>
      <p>memory suite 用 pointer chase、coalesced bandwidth、cache operator、UVM/coherence、PMU/perf 和 capacity touch 分别探测不同层面。pointer chase 更接近访问延迟，bandwidth 更接近流式吞吐，cache operator 只说明特定 PTX hint 的 lowering 和性能趋势。</p>
      <p>Tensor Core suite 分两层：WMMA probe 测 CUDA C++ API 的传统入口，CUTLASS/TCGen05 行测 Blackwell 上更地道的 MMA 路径。若两者冲突，应优先按“它们测的不是同一个层级”解释。</p>
      <p>power suite 使用 host telemetry，不修改 OCP/TDP/thermal 保护，不自动 reboot，也不把 MAXN 当作默认行为。若温度或 throttling 事件触发，正确行为是停止测试并把 run 标为 invalid。</p>
    </section>

    <section id="compile-artifacts" class="paper-section">
      <h2>编译产物留档与复现性</h2>
      <p>Phase45 把“跑出 benchmark”推进到“能审计 benchmark 是怎么被编译出来的”。每个测量 target 都要能从 CMake target 回到源文件、可执行文件、<code>--keep</code> 目录、<code>.ptx</code>、<code>.cubin</code>、<code>cuobjdump</code> SASS、<code>nvdisasm</code> SASS、CMake configure log 和 build log。</p>
      <p>{html.escape(compile_artifact_note)} 这些行不是性能结果，而是复现性约束：如果某个结论需要核对 SASS lowering，读者应该能直接从 manifest 找到对应 target 的 cubin 和两个反汇编输出，而不是只能相信报告文字。</p>
      <p>当前完整测量 target 示例包括 <code>{html.escape(compile_target_examples)}</code>。<code>device_query</code> 这类平台探测程序用于环境识别，不作为 microbenchmark payload target 统计；测量 target 才要求完整的 PTX/cubin/SASS 留档闭环。</p>
      <p>这里尤其修正了一个工具层细节：<code>nvdisasm</code> 应针对 kept <code>.cubin</code> 运行，而不是直接作用在完整 host executable 上。这样生成的 <code>*.nvdisasm.sass</code> 与 <code>*.cuobjdump.sass</code> 可以并列进入证据链。</p>
      <p>若本节出现 incomplete 行，优先检查 <code>compile_artifacts.json</code>。常见原因包括 target 没有被当前 suite 构建、CMake keep 目录缺失、反汇编工具失败，或报告生成使用了测试临时 manifest。</p>
      <ul>
        <li>完整 target 数：{html.escape(str(complete_compile_artifact_targets))}/{html.escape(str(total_compile_artifact_targets))}。</li>
        <li>不完整 target 数：{html.escape(str(len(incomplete_compile_rows)))}。</li>
        <li>原始索引：<code>{html.escape(str(compile_artifacts.get("raw", "compile_artifacts.json")))}</code>。</li>
      </ul>
    </section>

    <section id="platform" class="paper-section">
      <h2>平台与 SM_110 基线</h2>
      <p>本机 CUDA runtime 报告 {html.escape(str(device.get('multiProcessorCount', 'unknown')))} 个 SM，warp size 为 {html.escape(str(device.get('warpSize', 'unknown')))}，L2 为 {html.escape(_fmt_bytes(device.get('l2CacheSize')))}，全局内存为 {html.escape(_fmt_bytes(device.get('totalGlobalMem')))}。<code>sm_110</code> 与 <code>sm_110a</code> 都通过显式 probe 管理，避免依赖 CMake 自动推断。</p>
      <p>官方 CUDA samples deviceQuery 已纳入工具链捕获，stdout 原文保存在本地 raw run 中，报告级摘要则随 <code>docs/manifest.json</code> 发布。这个步骤用来校验本仓库自己的 device query，不替代后续 microbenchmark。</p>
      <p>Thor 与桌面 Blackwell 的差异必须保守处理：相同的 Blackwell 品牌不保证相同 SM 子系统，相同的 PTX family 也不保证 ptxas 选择相同 SASS。因此本页在每个架构敏感结论中显式记录 <code>selected_arch</code> 和 probe 结果。</p>
      <ul>{suite_items or '<li>未记录 suite scaffold。</li>'}</ul>
    </section>

    <section id="instructions" class="paper-section">
      <h2>指令延迟与吞吐</h2>
      <p>指令矩阵覆盖整数、FP32/FP64、SFU/MUFU、warp collective、conversion/pack 等 {html.escape(str(len(status_rows)))} 个状态行，其中 {html.escape(str(len(measured_instr)))} 个已经有 measured 状态。多数 looped kernel 的静态 SASS opcode 数不会等于动态 payload 数，因此报告把“opcode evidence”和“strict count match”拆开呈现。</p>
      <p>{html.escape(narrow_convert_note)} 这修正了早期只看 <code>sm_110</code> baseline 时的过度保守判断：Thor 的官方 Blackwell/FP4/FP8 平台能力需要和本机 <code>sm_110a</code> SASS 路径对齐，而不是只用 baseline fallback 结果外推。</p>
      <p>对开发者最有用的读法是按类别看：整数和 FP32 决定通用 kernel 的主循环成本，SFU/MUFU 决定 transcendental-heavy 组件的瓶颈，conversion/pack 决定低精度数据搬运和 layout transform 的开销，warp collective 决定规约和同步模式的代价。</p>
      <p>本页没有把所有 46 行逐一展开，因为那会退化成表格复制；完整行在 <code>thor_sm110_params.json</code> 和 <code>manifest.json</code> 中。正文只解释哪些行已经形成结论，哪些行仍需要更好的计时方法。</p>
      <div class="split-list">
        <div>
          <h3>已测代表项</h3>
          <ul>{_paper_status_list(measured_instr)}</ul>
        </div>
        <div>
          <h3>残余待证项</h3>
          <ul>{residual_items}</ul>
        </div>
      </div>
    </section>

    <section id="pipeline" class="paper-section">
      <h2>issue pipeline 与 warp scheduler</h2>
      <p>issue suite 当前是 bounded slice：包含 single-op saturation、IADD3/FFMA 与 IADD3/MUFU 交错 co-issue，以及 active warp sweep。报告只把 <code>subcore_model.md</code> 中的解释写成 observed/inferred，不直接照搬 SM_120 的 sub-core 映射。</p>
      <p>这个章节的核心价值不是给出最终 scheduler 拆分，而是把可复现实验路径放进仓库：同一 loop 中比较 A、B、A+B 的 cycles，结合 active warp knee 观察资源冲突或 co-issue 迹象。</p>
      <p>目前的数据足以支撑“存在可观察的 issue/warp 形态差异”，但不足以支撑完整 sub-core 拓扑宣称。下一轮如果要把模型升级，需要控制位、scoreboard 或 profiler 证据与 microbenchmark 同步出现。</p>
    </section>

    <section id="memory" class="paper-section">
      <h2>存储层级</h2>
      <p>memory suite 记录了 {html.escape(str(len(memory_rows)))} 行 raw memory evidence，方法类型包括 {html.escape(', '.join(map(str, mem_methods)) or '未记录')}。覆盖 global pointer chase、shared stride、bandwidth、cache operator、UVM/coherence、PMU/perf 可用性和 conservative capacity touch。</p>
      <p>当前 published 页面保留 summary 级证据；完整 raw run 保留在本机 <code>data/raw/</code>。这避免把 16G 本地运行树推到 GitHub，同时仍能用 <code>scripts/run_all.py --suite memory</code> 重建。</p>
      <p>存储章节最容易被误读成单一带宽数字。实际优化时应先判断访问模式：随机访问受 latency 和 cache behavior 支配，连续访问受 coalescing、cache hint 和 DRAM/NoC 带宽支配，CPU/GPU coherent path 则还包括页表和一致性开销。</p>
    </section>

    <section id="async" class="paper-section">
      <h2>Async copy、TMA、Cluster 与 DSMEM</h2>
      <p>async/TMA/cluster suite 从 compile/runtime probe 扩展到 measured slice：<code>cp.async</code>、mbarrier、cluster launch、DSMEM remote access 和 TMA bandwidth 都有 bounded evidence。</p>
      <p>这些路径的意义在于把数据搬运与计算重叠，但微基准只测孤立部件。真实 kernel 还要考虑 shared memory layout、barrier placement、producer/consumer warp 分工和 occupancy。</p>
      <ul>
        <li>TMA 1D global-to-shared：中位 cycles/operation 约 {html.escape(_fmt_float(tma_cycles, 2))}，SASS 证据为 <code>UTMALDG</code>。</li>
        <li>DSMEM remote shared load：中位 cycles/operation 约 {html.escape(_fmt_float(dsmem_cycles, 2))}，当前 SASS 路径记录为 mapped remote load 的 <code>LD</code> evidence。</li>
      </ul>
    </section>

    <section id="tensorcore" class="paper-section">
      <h2>Tensor Core 与 TCGen05</h2>
      <p>Thor 的 Blackwell Tensor Core 路径不能只用 WMMA API 判断。WMMA probe 给出 FP16/BF16/TF32/INT8 兼容性；FP8、NVFP4、MX/block-scale、sparse 和 FP6 则通过 CUTLASS Blackwell / TCGen05 例程或本地派生 probe 记录。</p>
      <p>这里最关键的判断是 API 层级：WMMA 只是兼容性探针；Blackwell 上更地道的高性能 MMA API/实现路径是 CUTLASS 走 <code>tcgen05.mma</code> family。当前本机结果中，FP8 对应 <code>UTCQMMA</code>，NVFP4/sparse 对应 <code>UTCOMMA</code>，MX/FP6 派生路径也记录到相应 SASS opcode。</p>
      <p>因此，早先“FP8 不支持”的说法需要修正为：“WMMA FP8 fragment probe 不可用，但 Thor/Blackwell 的 FP8 Tensor Core 路径已通过 CUTLASS/TCGen05 和 SASS 证据证明可运行”。这也是本文与官方资料比对后的明确结论。</p>
      <p>TCGen05 相关行数：WMMA/feature rows {html.escape(str(len(tensor_rows)))}，CUTLASS rows {html.escape(str(len(cutlass_rows)))}。</p>
      <ul>{_paper_cutlass_rows(cutlass_rows)}</ul>
    </section>

    <section id="workload" class="paper-section">
      <h2>GEMM / Attention 工作负载含义</h2>
      <p>workload suite 记录 {html.escape(str(len(workload_rows)))} 行，precision 覆盖 {html.escape(', '.join(map(str, workload_precisions)) or '未记录')}。GEMM 行来自 cuBLAS/CUTLASS bounded runs；attention 行包括 QK、softmax max/reduce、exp2/sum、PV 组件和一个自包含 full attention kernel。</p>
      <p>这些行适合解释微架构现象如何影响 GEMM/attention 组件，但不是 FlashAttention、Triton 或 vLLM 的完整生态 benchmark。若上游库不支持 <code>sm_110</code>，应记录为 ecosystem limitation，而不是不可解释地 patch。</p>
      <p>对 LLM/VLM 推理而言，低精度 Tensor Core、conversion pack/unpack、memory bandwidth 和 SFU softmax 共同决定端到端表现。单独的 GEMM TFLOP/s 很重要，但 attention 组件和数据格式转换也可能成为瓶颈。</p>
    </section>

    <section id="power" class="paper-section">
      <h2>功耗、温度与经验模型</h2>
      <p>power suite 记录 {html.escape(str(len(power_rows)))} 个 host-side phase，包含 idle/load/cooldown、active-SM scaling、六类 workload class 和 hwmon rail aggregation。经验模型状态为 <strong>{html.escape(str(power_model.get('status', 'unknown')))}</strong>，模型形式是 <code>{html.escape(str(power_model.get('model', 'not fitted')))}</code>。</p>
      <p>当前拟合使用 <code>{html.escape(str(power_model.get('power_source', 'unknown')))}</code>，估计 <code>P_idle={html.escape(_fmt_float(power_coeffs.get('p_idle_mw'), 2))} mW</code>，<code>alpha_active_sm={html.escape(_fmt_float(power_coeffs.get('alpha_active_sm_mw'), 3))} mW/SM</code>。这是经验模型，不是硬件真相；如果 tegrastats 出现 throttling 或温度字段超过安全阈值，run 应标记 invalid。</p>
      <p>功耗章节的安全边界优先级高于数据完整性：宁可停止并留下 invalid event，也不能为了补齐曲线而绕过保护。后续 thermal guard 的 run-level invalidation 会把这个规则从文档要求变成 runner 行为。</p>
    </section>

    <section id="artifact-map" class="paper-section">
      <h2>可复现工件地图</h2>
      <p><code>docs/index.html</code> 是面向快速浏览的数据报告；<code>docs/paper.html</code> 是本文这样的中文综述；<code>docs/manifest.json</code> 是发布页使用的证据索引；<code>docs/thor_sm110_params.json</code> 是机器可读参数和摘要。</p>
      <p><code>reports/thor_sm110_report.md</code> 保留自动生成的 Markdown 报告，适合 diff；<code>reports/requirement_audit.json</code> 和 <code>reports/requirement_audit.md</code> 记录目标完成度和缺口；<code>data/raw/</code> 保存本地完整 run 输出。</p>
      <p><code>compile_artifacts.json</code> 是 Phase45 后新增的编译留档索引，用来把源文件、CMake target、<code>.ptx</code>/<code>.cubin</code>、<code>cuobjdump</code>/<code>nvdisasm</code> 输出和构建日志连在一起。它补的是“如何证明这个 SASS 来自这个 target”的链路。</p>
      <p>若要复现实验，优先从 <code>scripts/run_all.py --suite all --arch sm_110a</code> 开始，再按需要缩小到 latency、memory、tensorcore 或 power。若要验证某个结论，先从 params JSON 找 case，再回到 manifest 中对应的 raw artifact 和 SASS manifest。</p>
    </section>

    <section id="sm120" class="paper-section">
      <h2>与 SM_120 方法学的关系</h2>
      <p>参考页 <a href="https://zartbot.github.io/micro_arch/nvidia/sm_120/paper.html">Dissecting SM_120 through Microbenchmarking</a> 的价值在方法：用小内核分离 latency/throughput、SASS 验证、issue/co-issue、memory hierarchy 和 Tensor Core 路径。本文借鉴这种组织方式，但所有 Thor 章节只引用本机 evidence。</p>
      <p>因此，诸如 sub-core 划分、pipeline 数量、SM_120 的 cache/TC 行为，都不会被写成 Thor 事实。只有当 Thor benchmark 和 SASS 支持同一结论时，才会在本文提升为实测结论。</p>
      <p>参考页的优点是把“问题、方法、结果、讨论”连在一起，而不是只堆 CSV。本文采用这种叙事结构，但有意保守：Thor 页面不会复用 SM_120 的数值、pipeline 命名或控制位结论。</p>
    </section>

    <section id="limits" class="paper-section">
      <h2>局限与下一步</h2>
      <p>当前公开版本已经包含可访问网页、代码、报告和 <code>{html.escape(run_label)}</code> summary artifacts，但 requirement audit 仍为 partial：这反映的是研究范围很大，而不是页面发布失败。下一步应继续只推进能被证据支持的项目。</p>
      <ul>
        <li>{html.escape(residual_next_item)}</li>
        <li>扩大 CUTLASS / workload shape sweep，但保留 correctness、SASS 和 kernel-name evidence。</li>
        <li>把更多 raw run 摘要压缩成可发布的小表，而不是上传完整 16G raw tree。</li>
      </ul>
      <p>公开入口：<a href="{pages_url}">{pages_url}</a>，代码仓库：<a href="{repo_url}">{repo_url}</a>。</p>
    </section>

    <section id="references" class="paper-section">
      <h2>参考与可复现入口</h2>
      <ol>
        <li><a href="https://developer.nvidia.com/blog/introducing-nvidia-jetson-thor-the-ultimate-platform-for-physical-ai/">NVIDIA Jetson Thor 官方介绍</a></li>
        <li><a href="https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html">NVIDIA CUTLASS Blackwell SM100 GEMM / TCGen05 文档</a></li>
        <li><a href="https://docs.nvidia.com/cuda/parallel-thread-execution/contents.html">NVIDIA PTX ISA: TensorCore 5th Generation / tcgen05.mma 条目</a></li>
        <li><a href="https://zartbot.github.io/micro_arch/nvidia/sm_120/paper.html">Dissecting SM_120 through Microbenchmarking 方法参考</a></li>
        <li><a href="manifest.json">本页面使用的 manifest.json</a></li>
        <li><a href="thor_sm110_params.json">机器可读参数 JSON</a></li>
        <li><a href="thor_sm110_report.md">自动生成 Markdown 报告</a></li>
      </ol>
    </section>
  </main>
</body>
</html>
"""


def _web_suite_cards(scaffold):
    if not scaffold:
        return '<article class="suite-card unknown"><h3>No suite scaffold</h3><p>No suite metadata recorded.</p></article>'
    cards = []
    for row in scaffold:
        status = row.get("status", "unknown")
        outputs = ", ".join(row.get("planned_outputs", [])) or "no outputs declared"
        notes = " ".join(row.get("notes", []))
        cards.append(
            '<article class="suite-card {cls}">'.format(cls=_web_status_class(status))
            + f"<h3>{html.escape(row.get('suite', 'unknown'))}</h3>"
            + f'<p><span class="pill {_web_status_class(status)}">{html.escape(status)}</span></p>'
            + f"<p>{html.escape(notes)}</p>"
            + f"<p><strong>Outputs:</strong> {html.escape(outputs)}</p>"
            + "</article>"
        )
    return "\n".join(cards)


def build_web_report(input_dir, report_markdown, params):
    manifest = load_manifest(input_dir)
    device = manifest.get("device", {})
    benchmarks = manifest.get("benchmarks", [])
    instruction_matrix_status = manifest.get("instruction_matrix_status", [])
    issue_pipeline_artifacts = manifest.get("issue_pipeline", {})
    scaffold = manifest.get("suite_scaffold", [])
    unsupported = manifest.get("unsupported_features", [])
    title = "Dissecting Jetson Thor SM_110 through Microbenchmarking"
    strict_count = sum(1 for row in benchmarks if row.get("valid_sass") is True)
    opcode_present = sum(1 for row in benchmarks if row.get("sass_opcode_present") is True)
    suite_done = sum(
        1
        for row in scaffold
        if row.get("status") in {"implemented_smoke", "implemented_slice", "implemented_probe_slice"}
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)}</title>
  <link rel="stylesheet" href="assets/style.css">
</head>
<body>
  <header class="topbar">
    <div>
      <p class="eyebrow">Jetson Thor SM_110 evidence report</p>
      <h1>{html.escape(title)}</h1>
    </div>
    <nav aria-label="Report artifacts">
      <a href="paper.html">中文综述</a>
      <a href="thor_sm110_report.md">Markdown</a>
      <a href="thor_sm110_params.json">Params JSON</a>
      <a href="manifest.json">Manifest JSON</a>
    </nav>
  </header>

  <main>
    <section class="summary-grid" aria-label="Run summary">
      <article><span>{html.escape(str(device.get('name') or device.get('device_name', 'unknown')))}</span><strong>Device</strong></article>
      <article><span>{html.escape(str(device.get('compute_capability', 'unknown')))}</span><strong>Compute capability</strong></article>
      <article><span>{len(benchmarks)}</span><strong>Benchmark rows</strong></article>
      <article><span>{len(instruction_matrix_status)}</span><strong>Instruction status rows</strong></article>
      <article><span>{strict_count}/{len(benchmarks)}</span><strong>Strict SASS rows</strong></article>
      <article><span>{opcode_present}/{len(benchmarks)}</span><strong>Opcode evidence</strong></article>
      <article><span>{suite_done}/{len(scaffold)}</span><strong>Suites implemented</strong></article>
    </section>

    <section>
      <h2>Suite Status</h2>
      <img class="status-figure" src="assets/suite_status.svg" alt="Suite implementation status chart">
      <div class="suite-grid">
        {_web_suite_cards(scaffold)}
      </div>
    </section>

    <section>
      <h2>Benchmark Evidence</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Case</th>
              <th>Min cycles</th>
              <th>Median cycles</th>
              <th>Strict SASS</th>
              <th>SASS evidence</th>
              <th>Manifest link</th>
            </tr>
          </thead>
          <tbody>
            {_web_benchmark_rows(benchmarks)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Instruction Matrix Status</h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Instruction</th>
              <th>Category</th>
              <th>Status</th>
              <th>Compile</th>
              <th>Latency</th>
              <th>Measured cases</th>
            </tr>
          </thead>
          <tbody>
            {_web_instruction_status_rows(instruction_matrix_status)}
          </tbody>
        </table>
      </div>
    </section>

    <section>
      <h2>Unsupported Or Pending Features</h2>
      <ul class="unsupported">
        {''.join(f'<li>{html.escape(item)}</li>' for item in unsupported) or '<li>None recorded.</li>'}
      </ul>
    </section>

    <section>
      <h2>Report Source</h2>
      <p>This static page is generated from the local manifest and Markdown report. It is a GitHub Pages-ready artifact path, but generation does not publish, push, or create a deployment workflow.</p>
      <pre>{html.escape(report_markdown[:4000])}</pre>
    </section>
  </main>
</body>
</html>
"""


def _web_css():
    return """* { box-sizing: border-box; }
body {
  margin: 0;
  color: #17202a;
  background: #f8fafc;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  line-height: 1.5;
}
.topbar {
  display: flex;
  justify-content: space-between;
  gap: 24px;
  align-items: flex-end;
  padding: 32px clamp(18px, 4vw, 56px);
  background: #ffffff;
  border-bottom: 1px solid #d7dee8;
}
.eyebrow { margin: 0 0 6px; color: #506070; font-size: 13px; text-transform: uppercase; }
h1 { margin: 0; font-size: clamp(28px, 4vw, 44px); line-height: 1.08; letter-spacing: 0; }
h2 { margin: 0 0 16px; font-size: 24px; letter-spacing: 0; }
h3 { margin: 0 0 8px; font-size: 17px; letter-spacing: 0; }
code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
nav { display: flex; flex-wrap: wrap; gap: 10px; }
nav a {
  color: #0f5e9c;
  background: #e8f3fb;
  border: 1px solid #b9d9ef;
  border-radius: 6px;
  padding: 7px 10px;
  text-decoration: none;
  font-weight: 650;
}
main { width: min(1180px, calc(100% - 32px)); margin: 28px auto 56px; }
section { margin-top: 28px; }
.summary-grid, .suite-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
}
.summary-grid article, .suite-card {
  background: #ffffff;
  border: 1px solid #d7dee8;
  border-radius: 8px;
  padding: 16px;
}
.summary-grid span { display: block; font-size: 26px; font-weight: 760; color: #123; }
.summary-grid strong { color: #506070; font-size: 13px; }
.suite-card.ok { border-left: 5px solid #1f9d55; }
.suite-card.partial { border-left: 5px solid #0f7490; }
.suite-card.pending { border-left: 5px solid #c58a00; }
.suite-card.unknown { border-left: 5px solid #6b7280; }
.pill {
  display: inline-block;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 12px;
  font-weight: 700;
}
.pill.ok { color: #0f5132; background: #dff6e7; }
.pill.partial { color: #083344; background: #cffafe; }
.pill.pending { color: #694600; background: #fff1c7; }
.pill.unknown { color: #374151; background: #e5e7eb; }
.status-figure {
  width: min(760px, 100%);
  height: auto;
  display: block;
  border: 1px solid #d7dee8;
  background: #ffffff;
  border-radius: 8px;
  margin-bottom: 14px;
}
.table-wrap { overflow-x: auto; background: #ffffff; border: 1px solid #d7dee8; border-radius: 8px; }
table { width: 100%; border-collapse: collapse; min-width: 760px; }
th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid #e6ebf1; vertical-align: top; }
th { background: #edf5f2; color: #24313d; font-size: 13px; }
.unsupported { background: #ffffff; border: 1px solid #d7dee8; border-radius: 8px; padding: 14px 24px; }
.paper-body { background: #f5f7f8; color: #17202a; }
.paper-hero {
  padding: 36px clamp(18px, 5vw, 72px) 30px;
  background: #ffffff;
  border-bottom: 1px solid #d7dee8;
}
.paper-links {
  margin-bottom: 24px;
}
.paper-subtitle {
  max-width: 760px;
  margin: 14px 0 0;
  color: #506070;
  font-size: 18px;
}
.paper-main {
  width: min(980px, calc(100% - 32px));
  margin: 28px auto 72px;
}
.paper-section {
  background: #ffffff;
  border: 1px solid #d7dee8;
  border-radius: 8px;
  padding: clamp(18px, 3vw, 30px);
  margin-top: 18px;
}
.paper-section p {
  margin: 0 0 14px;
  font-size: 16px;
}
.paper-section li {
  margin: 7px 0;
}
.metric-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px;
  margin-top: 18px;
}
.metric-card {
  border: 1px solid #d7dee8;
  border-radius: 8px;
  padding: 14px;
  background: #fbfcfd;
}
.metric-card strong {
  display: block;
  font-size: 22px;
  color: #123;
}
.metric-card span {
  display: block;
  margin-top: 4px;
  font-weight: 700;
}
.metric-card p {
  color: #506070;
  font-size: 13px;
  margin: 6px 0 0;
}
.toc-list a, .paper-section a {
  color: #0f5e9c;
}
.claim-list {
  padding-left: 0;
  list-style: none;
}
.claim {
  display: inline-block;
  min-width: 68px;
  margin-right: 8px;
  border-radius: 999px;
  padding: 2px 8px;
  font-size: 12px;
  font-weight: 700;
  text-align: center;
}
.claim.measured { color: #0f5132; background: #dff6e7; }
.claim.inferred { color: #083344; background: #cffafe; }
.claim.pending { color: #694600; background: #fff1c7; }
.split-list {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 18px;
}
pre {
  overflow: auto;
  max-height: 420px;
  background: #17202a;
  color: #edf5f2;
  border-radius: 8px;
  padding: 16px;
}
@media (max-width: 720px) {
  .topbar { align-items: flex-start; flex-direction: column; }
  nav a { width: 100%; text-align: center; }
}
"""


def _compact_sass_results_for_web(sass_results, sample_limit=8):
    compact_results = []
    for result in sass_results:
        compact = {key: value for key, value in result.items() if key != "entries"}
        compact_entries = []
        for entry in result.get("entries", []):
            instructions = entry.get("instructions", [])
            compact_entry = {key: value for key, value in entry.items() if key != "instructions"}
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


def _compact_manifest_for_web(manifest):
    compact = copy.deepcopy(manifest)
    if isinstance(compact.get("sass"), list):
        compact["sass"] = _compact_sass_results_for_web(compact["sass"])
    return compact


def write_web_report(input_dir, web_dir, report_markdown, params):
    input_dir = Path(input_dir)
    web_dir = Path(web_dir)
    assets_dir = web_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(input_dir)

    (web_dir / ".nojekyll").write_text("")
    (web_dir / "index.html").write_text(build_web_report(input_dir, report_markdown, params))
    (web_dir / "paper.html").write_text(build_paper_html(input_dir, params))
    (web_dir / "thor_sm110_report.md").write_text(report_markdown.rstrip() + "\n")
    (web_dir / "thor_sm110_params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    (assets_dir / "style.css").write_text(_web_css())
    (assets_dir / "suite_status.svg").write_text(_suite_status_svg(manifest.get("suite_scaffold", [])))

    published_manifest = _compact_manifest_for_web(manifest)
    (web_dir / "manifest.json").write_text(
        json.dumps(published_manifest, separators=(",", ":"), sort_keys=True) + "\n"
    )

    (web_dir / "README.md").write_text(
        "# Thor SM_110 Web Report\n\n"
        "This directory is the GitHub Pages source path for the Thor SM_110 microbenchmark report.\n\n"
        "Published report:\n\n"
        "```text\n"
        "https://vitalyankh.github.io/thor-sm110-microbench/\n"
        "```\n\n"
        "The long-form Chinese microarchitecture overview is `paper.html`.\n"
    )
    return web_dir


def build_report(input_dir):
    manifest = load_manifest(input_dir)
    params = build_params(manifest)
    device = manifest.get("device", {})
    toolchain = manifest.get("toolchain", {})
    toolchain_ldd = manifest.get("toolchain_ldd", {})
    cuda_samples_device_query = manifest.get("cuda_samples_device_query", {})
    benchmarks = manifest.get("benchmarks", [])
    unsupported = manifest.get("unsupported_features", [])
    arch_probes = manifest.get("arch_probes", {})
    compile_artifacts = manifest.get("compile_artifacts", {})
    compile_artifact_rows = manifest.get("compile_artifact_rows", [])
    suite_scaffold = manifest.get("suite_scaffold", [])
    instruction_matrix_status = manifest.get("instruction_matrix_status", [])
    issue_pipeline_artifacts = manifest.get("issue_pipeline", {})
    async_artifacts = manifest.get("async_tma_cluster", {})
    async_probes = manifest.get("async_tma_cluster_probes", [])
    async_copy_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster"
        and row.get("method") in {"cp_async_latency", "cp_async_throughput", "cp_async_inflight_depth"}
    ]
    async_mbarrier_cluster_raw_rows = manifest.get("async_mbarrier_cluster_rows", [])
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
    async_dsmem_raw_rows = manifest.get("async_dsmem_rows", [])
    async_dsmem_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "dsmem_remote_access"
    ]
    if not async_dsmem_rows:
        async_dsmem_rows = async_dsmem_raw_rows
    async_tma_raw_rows = manifest.get("async_tma_rows", [])
    async_tma_rows = [
        row
        for row in benchmarks
        if row.get("suite") == "async_copy_tma_cluster" and row.get("method") == "tma_bandwidth"
    ]
    if not async_tma_rows:
        async_tma_rows = async_tma_raw_rows
    async_measured_rows = (
        async_copy_rows or async_mbarrier_rows or async_cluster_rows or async_dsmem_rows or async_tma_rows
    )
    workload_artifacts = manifest.get("workload_gemm_attention", {})
    workload_rows = manifest.get("workload_gemm_attention_rows", [])
    memory_artifacts = manifest.get("memory", {})
    memory_rows = manifest.get("memory_rows", [])
    memory_bandwidth_rows = [row for row in memory_rows if row.get("method") == "global_bandwidth"]
    memory_cache_operator_rows = [row for row in memory_rows if row.get("method") == "cache_operator"]
    memory_uvm_rows = [row for row in memory_rows if row.get("method") == "uvm_coherence"]
    memory_pmu_rows = [row for row in memory_rows if row.get("method") == "pmu_perf"]
    memory_capacity_rows = [row for row in memory_rows if row.get("method") == "capacity_sweep"]
    tensorcore_artifacts = manifest.get("tensorcore", {})
    tensorcore_feature_rows = manifest.get("tensorcore_feature_rows", [])
    tensorcore_cutlass_rows = manifest.get("tensorcore_cutlass_rows", [])
    tensorcore_rows = [
        row
        for row in benchmarks
        if "tensorcore" in row.get("case", "") or row.get("method") == "wmma_mma_sync"
    ]
    tensorcore_blackwell_rows = [
        row
        for row in tensorcore_cutlass_rows
        if row.get("status") == "measured"
        and _cutlass_blackwell_feature_label(row)
    ]
    tensorcore_fp8_blackwell_rows = [
        row for row in tensorcore_blackwell_rows if _tensorcore_cutlass_precision(row) == "fp8"
    ]
    power_artifacts = manifest.get("power_model", {})
    power_rows = manifest.get("power_model_rows", [])
    power_active_sm_rows = manifest.get("power_active_sm_rows", [])
    power_rail_rows = manifest.get("power_rail_rows", [])
    power_empirical_model = manifest.get("power_empirical_model", {})
    thermal_guard_events = manifest.get("thermal_guard_events", [])
    thermal_guard_summary = manifest.get("thermal_guard_summary", {})

    lines = ["# Dissecting Jetson Thor SM_110 through Microbenchmarking", ""]
    lines.append("## 0. Executive Summary")
    if benchmarks:
        lines.append("- This report contains smoke-test data only unless later suites have populated the manifest.")
    else:
        lines.append("- No verified benchmark data has been captured yet.")
    lines.append("- Architecture conclusions are limited to observed data; unmeasured features remain unknown.")
    if unsupported:
        lines.append(f"- Unsupported or unavailable features recorded so far: {', '.join(unsupported)}.")
    lines.append("")

    lines.append("## 1. Platform")
    lines.append(f"- Jetson model/device: {device.get('name') or device.get('device_name', 'unknown')}")
    lines.append(f"- Compute capability: {device.get('compute_capability', 'unknown')}")
    lines.append(f"- nvcc: {toolchain.get('nvcc', 'unknown')}")
    lines.append(f"- ptxas: {toolchain.get('ptxas', 'unknown')}")
    ldd_available = sum(1 for row in toolchain_ldd.values() if row.get("available"))
    if toolchain_ldd:
        lines.append(f"- ldd captured for key binaries: {ldd_available}/{len(toolchain_ldd)}")
    if cuda_samples_device_query.get("available"):
        lines.append(
            "- CUDA samples deviceQuery stdout: "
            f"{cuda_samples_device_query.get('stdout_artifact', 'unknown')}"
        )
    elif cuda_samples_device_query:
        lines.append(
            "- CUDA samples deviceQuery stdout: unavailable "
            f"({cuda_samples_device_query.get('reason', 'reason not recorded')})"
        )
    lines.append(f"- Power mode: {manifest.get('power_mode', {}).get('mode', 'unknown')}")
    for arch_name in ["sm_110", "sm_110a", "compute_110", "compute_110a"]:
        if arch_name in arch_probes:
            status = "supported" if arch_probes[arch_name].get("supported") else "unsupported"
            flag = arch_probes[arch_name].get("compile_flag", "probe flag unavailable")
            lines.append(f"- {arch_name}: {status} (`{flag}`)")
    lines.append("")

    lines.append("## 2. Methodology")
    lines.append("- Kernel timing uses `clock64()` records where CUDA benchmark binaries are available.")
    lines.append("- Payload results must be tied to SASS validation before being used as conclusions.")
    lines.append("- Summaries report min, median, p05, p95, stdev, and outlier count. Mean is not the primary latency metric.")
    lines.append("- Thermal throttling or SASS mismatch invalidates the affected run.")
    lines.append("")
    lines.append("### Suite Scaffold")
    lines.append(_suite_scaffold(suite_scaffold))

    if compile_artifacts or compile_artifact_rows:
        complete_targets = compile_artifacts.get(
            "complete_targets",
            sum(1 for row in compile_artifact_rows if row.get("complete")),
        )
        total_targets = compile_artifacts.get("targets", len(compile_artifact_rows))
        lines.append("### Compile Artifact Retention")
        lines.append(f"- complete compile artifact targets: {complete_targets}/{total_targets}")
        if compile_artifacts.get("raw"):
            lines.append(f"- raw artifact manifest: `{compile_artifacts['raw']}`")
        for row in compile_artifact_rows[:8]:
            lines.append(
                "- {target}: ptx={ptx}, cubin={cubin}, cuobjdump={cuobjdump}, nvdisasm={nvdisasm}".format(
                    target=row.get("target", "unknown"),
                    ptx=row.get("ptx_count", 0),
                    cubin=row.get("cubin_count", 0),
                    cuobjdump=bool(row.get("cuobjdump_exists")),
                    nvdisasm=bool(row.get("nvdisasm_exists")),
                )
            )
        if len(compile_artifact_rows) > 8:
            lines.append(f"- {len(compile_artifact_rows) - 8} additional target artifact rows are in params JSON.")
        lines.append("")

    lines.append("## 3. Instruction Latency and Throughput")
    lines.append(_table(benchmarks))
    lines.append("### Instruction Matrix Status")
    lines.append(_instruction_status_table(instruction_matrix_status))
    lines.append("## 4. Pipeline / Issue / Scheduler")
    if issue_pipeline_artifacts:
        lines.append("- Issue-pipeline artifact outputs generated from summary rows:")
        for key in ["pipeline_coissue_matrix", "warp_scheduler_sweep", "subcore_model"]:
            filename = issue_pipeline_artifacts.get(key)
            if filename:
                lines.append(f"  - `{filename}`")
        lines.append("- Future rows must continue to distinguish observed data from inferred models.\n")
    else:
        lines.append("Not measured yet. Future rows must distinguish observed data from inferred models.\n")
    lines.append("## 5. Memory Hierarchy")
    if memory_artifacts:
        lines.append("- Memory hierarchy artifact outputs generated from measured rows:")
        for key in [
            "memory_hierarchy",
            "shared_bank_conflicts",
            "bandwidth_sweep",
            "cache_operator_sweep",
            "uvm_coherence_sweep",
            "pmu_perf",
            "capacity_sweep",
        ]:
            filename = memory_artifacts.get(key)
            if filename:
                lines.append(f"  - `{filename}`")
        bandwidth_word = "row" if len(memory_bandwidth_rows) == 1 else "rows"
        cache_operator_word = "row" if len(memory_cache_operator_rows) == 1 else "rows"
        uvm_word = "row" if len(memory_uvm_rows) == 1 else "rows"
        pmu_word = "row" if len(memory_pmu_rows) == 1 else "rows"
        capacity_word = "row" if len(memory_capacity_rows) == 1 else "rows"
        lines.append(f"- {len(memory_bandwidth_rows)} memory bandwidth {bandwidth_word} recorded.")
        lines.append(
            f"- {len(memory_cache_operator_rows)} cache-operator {cache_operator_word} recorded."
        )
        lines.append(f"- {len(memory_uvm_rows)} UVM/coherence {uvm_word} recorded.")
        lines.append(f"- {len(memory_pmu_rows)} PMU/perf {pmu_word} recorded.")
        lines.append(f"- {len(memory_capacity_rows)} capacity {capacity_word} recorded.")
        if memory_capacity_rows or memory_artifacts.get("capacity_sweep"):
            lines.append("- Remaining memory gaps are outside the conservative safe-capacity probe scope.\n")
        elif memory_pmu_rows or memory_artifacts.get("pmu_perf"):
            lines.append("- Large-capacity sweeps remain pending.\n")
        else:
            lines.append("- PMU and large-capacity sweeps remain pending.\n")
    else:
        lines.append("Smoke memory probes may be present in the raw manifest; full hierarchy sweeps are pending.\n")
    lines.append("## 6. Async Copy / TMA / Cluster")
    if async_artifacts or async_probes or async_measured_rows:
        lines.append(f"- {len(async_probes)} async feature probe rows recorded.")
        copy_word = "row" if len(async_copy_rows) == 1 else "rows"
        lines.append(f"- {len(async_copy_rows)} async copy sweep {copy_word} recorded.")
        mbarrier_word = "row" if len(async_mbarrier_rows) == 1 else "rows"
        cluster_word = "row" if len(async_cluster_rows) == 1 else "rows"
        dsmem_word = "row" if len(async_dsmem_rows) == 1 else "rows"
        tma_word = "row" if len(async_tma_rows) == 1 else "rows"
        lines.append(f"- {len(async_mbarrier_rows)} mbarrier {mbarrier_word} recorded.")
        lines.append(f"- {len(async_cluster_rows)} cluster launch overhead {cluster_word} recorded.")
        lines.append(f"- {len(async_dsmem_rows)} DSMEM remote access {dsmem_word} recorded.")
        lines.append(f"- {len(async_tma_rows)} TMA bandwidth {tma_word} recorded.")
        if async_artifacts:
            lines.append("- Async/TMA/cluster artifact outputs generated from compile/runtime probes and bounded sweeps:")
            for key in [
                "feature_matrix",
                "raw",
                "copy_sweep",
                "mbarrier_cluster",
                "dsmem_remote",
                "tma_bandwidth",
            ]:
                filename = async_artifacts.get(key)
                if filename:
                    lines.append(f"  - `{filename}`")
        supported = sum(
            1
            for row in async_probes
            if row.get("status") in {"compile_supported", "runtime_supported"}
        )
        runtime_supported = sum(
            1 for row in async_probes if row.get("runtime_status") == "runtime_supported"
        )
        compile_only = supported - runtime_supported
        unsupported = sum(
            1
            for row in async_probes
            if row.get("status") in {"unsupported", "compile_probe_unavailable"}
        )
        lines.append(
            f"- Feature probe status: {runtime_supported} runtime-supported, {compile_only} compile-supported only, {unsupported} unsupported or unavailable."
        )
        if async_tma_rows:
            lines.append("- Async-copy, mbarrier/cluster, DSMEM, and TMA rows are bounded measurements; broader async/TMA coverage remains pending.\n")
        elif async_dsmem_rows:
            lines.append("- Async-copy, mbarrier/cluster, and DSMEM rows are bounded measurements; valid TMA bandwidth remains pending.\n")
        elif async_mbarrier_rows and async_cluster_rows:
            lines.append("- Async-copy and mbarrier/cluster rows are bounded measurements; DSMEM remote access and valid TMA bandwidth remain pending.\n")
        elif async_copy_rows:
            lines.append("- Async-copy latency/throughput/depth rows are bounded cp.async copy measurements; barrier latency, cluster launch overhead, and DSMEM/TMA bandwidth remain pending.\n")
        else:
            lines.append("- These rows are feature probes only; async-copy latency, throughput, in-flight depth, barrier latency, cluster launch overhead, and DSMEM/TMA bandwidth remain pending.\n")
    else:
        lines.append("Not measured yet. Compile-only and runtime probes are required before any claim.\n")
    lines.append("## 7. TensorCore")
    if tensorcore_artifacts or tensorcore_rows or tensorcore_feature_rows or tensorcore_cutlass_rows:
        row_word = "row" if len(tensorcore_rows) == 1 else "rows"
        lines.append(f"- {len(tensorcore_rows)} tensorcore {row_word} recorded.")
        if tensorcore_feature_rows:
            status_word = "row" if len(tensorcore_feature_rows) == 1 else "rows"
            lines.append(f"- {len(tensorcore_feature_rows)} tensorcore feature-status {status_word} recorded.")
            if any(row.get("official_platform_status") == "supported" for row in tensorcore_feature_rows):
                lines.append(
                    "- FP8 official platform support is noted separately from the bounded WMMA C++ API probe status."
                )
        if tensorcore_cutlass_rows:
            statuses = ", ".join(sorted({str(row.get("status", "unknown")) for row in tensorcore_cutlass_rows}))
            lines.append(f"- CUTLASS profiler status recorded: {statuses}.")
        for row in tensorcore_blackwell_rows:
            feature = _cutlass_blackwell_feature_label(row)
            opcode = row.get("sass_expected_opcode", "UTCQMMA")
            opcode_count = row.get("sass_opcode_count", "unknown")
            throughput = row.get("throughput_tflops", "unknown")
            shape = row.get("shape", "unknown shape")
            lines.append(
                f"- {feature} measured through the TCGen05 Tensor Core path: "
                f"{shape}, {throughput} TFLOP/s, SASS {opcode} count {opcode_count}."
            )
        if tensorcore_artifacts:
            lines.append("- Tensorcore artifact outputs generated from bounded probe rows:")
            for key in ["feature_matrix", "latency_throughput", "cutlass_profiler_best"]:
                filename = tensorcore_artifacts.get(key)
                if filename:
                    lines.append(f"  - `{filename}`")
        if tensorcore_fp8_blackwell_rows:
            measured_precisions = {
                _tensorcore_cutlass_precision(row) for row in tensorcore_blackwell_rows
            }
            if any("sparse" in str(row.get("source", "")).lower() for row in tensorcore_blackwell_rows):
                measured_precisions.add("sparse")
            remaining = []
            for precision, label in [("fp6", "FP6"), ("fp4", "FP4"), ("mx", "MX"), ("sparse", "sparse")]:
                if precision not in measured_precisions:
                    remaining.append(label)
            if remaining:
                remaining_text = "/".join(remaining)
                lines.append(
                    "- FP8 is covered in this slice by CUTLASS Blackwell/TCGen05; the WMMA FP8 row only records that the CUDA WMMA C++ API path is unavailable. "
                    f"{remaining_text} and broader shape sweeps remain pending.\n"
                )
            else:
                lines.append(
                    "- FP8 is covered in this slice by CUTLASS Blackwell/TCGen05; the WMMA FP8 row only records that the CUDA WMMA C++ API path is unavailable. Broader tensorcore shape sweeps remain pending.\n"
                )
        else:
            lines.append(
                "- This is a bounded WMMA/status slice; FP8 needs a non-WMMA Tensor Core path, and FP6/FP4/MX/sparse plus broader CUTLASS performance sweeps remain pending.\n"
            )
    else:
        lines.append("Tensorcore support is unknown until compile/runtime/SASS probes succeed on target hardware.\n")
    lines.append("## 8. Workload Implications")
    if workload_artifacts or workload_rows:
        gemm_rows = [row for row in workload_rows if row.get("method") == "cublas_gemm"]
        attention_rows = [row for row in workload_rows if row.get("method") == "attention_component"]
        full_attention_rows = [row for row in workload_rows if row.get("method") == "attention_full"]
        gemm_precisions = sorted({str(row.get("precision", "")) for row in gemm_rows if row.get("precision")})
        gemm_shapes = sorted({
            (row.get("m"), row.get("n"), row.get("k"))
            for row in gemm_rows
            if row.get("m") and row.get("n") and row.get("k")
        })
        full_attention_shapes = sorted({
            (row.get("sequence_length"), row.get("head_dim"))
            for row in full_attention_rows
            if row.get("sequence_length") and row.get("head_dim")
        })
        lines.append(f"- {len(workload_rows)} workload rows recorded.")
        if workload_artifacts:
            lines.append("- Workload artifact outputs generated from raw elapsed-time rows:")
            for key in ["gemm_baselines", "attention_component_breakdown", "attention_full_kernels", "raw"]:
                filename = workload_artifacts.get(key)
                if filename:
                    lines.append(f"  - `{filename}`")
        lines.append(f"- cuBLAS GEMM baseline rows: {len(gemm_rows)}.")
        if gemm_precisions or gemm_shapes:
            lines.append(
                f"- cuBLAS GEMM precision/shape coverage: {len(gemm_precisions)} precision(s), {len(gemm_shapes)} shape(s)."
            )
        lines.append(f"- Attention component rows: {len(attention_rows)}.")
        lines.append(f"- Full attention kernel rows: {len(full_attention_rows)}.")
        if full_attention_shapes:
            lines.append(f"- Full attention sequence/head shapes: {len(full_attention_shapes)}.")
        if not full_attention_rows:
            lines.append(
                "- CUTLASS profiler sweeps, low-precision GEMM variants, and full attention kernels remain pending.\n"
            )
        else:
            lines.append(
                "- CUTLASS workload profiler sweeps and ecosystem-library support checks remain pending.\n"
            )
    else:
        lines.append("Pending GEMM and attention component evidence.\n")
    lines.append("## 9. Power / Thermal / Efficiency")
    if power_artifacts or power_rows:
        row_word = "row" if len(power_rows) == 1 else "rows"
        lines.append(f"- {len(power_rows)} power phase {row_word} recorded.")
        if power_artifacts:
            lines.append("- Power/thermal artifact outputs generated from host-side samples:")
            for key in [
                "power_model",
                "thermal_guard_log",
                "active_sm_scaling",
                "workload_classes",
                "rail_aggregation",
                "empirical_model",
            ]:
                filename = power_artifacts.get(key)
                if filename:
                    lines.append(f"  - `{filename}`")
        power_probe_word = "row" if len(power_active_sm_rows) == 1 else "rows"
        lines.append(f"- {len(power_active_sm_rows)} power active-SM/workload {power_probe_word} recorded.")
        rail_word = "row" if len(power_rail_rows) == 1 else "rows"
        lines.append(f"- {len(power_rail_rows)} power rail aggregation {rail_word} recorded.")
        measured_rail_count = sum(1 for row in power_rail_rows if row.get("status") == "measured")
        if power_rail_rows and not measured_rail_count:
            lines.append("- hwmon rail aggregation is explicitly unavailable on this host.")
        workload_classes = sorted(
            {
                str(row.get("workload_class"))
                for row in power_active_sm_rows
                if row.get("workload_class")
            }
        )
        if workload_classes:
            lines.append(f"- power workload classes: {len(workload_classes)}.")
        if power_empirical_model:
            lines.append(f"- empirical power model status: {power_empirical_model.get('status', 'unknown')}.")
            coefficients = power_empirical_model.get("coefficients", {})
            if power_empirical_model.get("status") == "fit" and coefficients:
                lines.append(
                    "- empirical coefficients: "
                    f"P_idle={coefficients.get('p_idle_mw', 'unknown')} mW, "
                    f"alpha={coefficients.get('alpha_active_sm_mw', 'unknown')} mW/active-SM."
                )
        invalid = sum(1 for event in thermal_guard_events if event.get("valid") is False)
        lines.append(f"- thermal guard events: {len(thermal_guard_events)}; invalid phases: {invalid}.")
        if thermal_guard_summary:
            lines.append(
                "- thermal guard summary: "
                f"enforced={thermal_guard_summary.get('enforced')}, "
                f"run_valid={thermal_guard_summary.get('valid')}, "
                f"stopped_early={thermal_guard_summary.get('stopped_early')}."
            )
            if thermal_guard_summary.get("stop_reason"):
                lines.append(f"- thermal guard stop reason: {thermal_guard_summary.get('stop_reason')}.")
        if power_empirical_model.get("status") == "fit" and power_rail_rows:
            lines.append(
                "- This is a bounded empirical power-model slice; coefficients are empirical and not hardware truth.\n"
            )
        elif power_active_sm_rows:
            lines.append(
                "- This is a bounded tegrastats plus active-SM/workload-class slice; full rail aggregation and empirical model fitting remain pending.\n"
            )
        else:
            lines.append(
                "- This is a bounded tegrastats probe slice; full rail aggregation, active-SM scaling, and empirical model fitting remain pending.\n"
            )
    else:
        lines.append("Pending tegrastats and rail evidence. Do not infer power model parameters without logs.\n")
    lines.append("## 10. Comparison with SM_120 Methodology")
    lines.append("This repository follows the SM_120 methodology style but does not transfer SM_120 conclusions to Thor.\n")
    lines.append("## 11. Open Questions")
    if "sm_110a" not in arch_probes:
        lines.append("- Does this installed CUDA toolchain accept `sm_110a`?")
    lines.append("- Which TMA, cluster, DSMEM, and low-precision tensorcore forms compile and run on Thor?")
    lines.append("- What measured scheduler and pipeline model best fits Thor data?\n")
    lines.append("## Appendix A. Raw Case Manifest")
    lines.append("See the run directory manifest and JSONL records for raw evidence.\n")
    lines.append("## Appendix B. SASS Snippets")
    lines.append("See `data/processed/sass_manifest.json` or per-run SASS files when generated.\n")
    lines.append("## Appendix C. Reproduction Commands")
    lines.append("```bash")
    lines.append("python3 scripts/run_all.py --suite quick --arch sm_110 --reps 100 --output data/raw/$(date +%Y%m%d_%H%M%S)")
    lines.append("```")
    lines.append("")

    return "\n".join(lines), params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/latest")
    parser.add_argument("--report", default="reports/thor_sm110_report.md")
    parser.add_argument("--params", default="reports/thor_sm110_params.json")
    parser.add_argument("--web-dir", help="Optional local static web report directory, e.g. docs")
    args = parser.parse_args()

    report, params = build_report(Path(args.input))
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.params).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(report.rstrip() + "\n")
    Path(args.params).write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.report}")
    print(f"Wrote {args.params}")
    if args.web_dir:
        write_web_report(Path(args.input), Path(args.web_dir), report, params)
        print(f"Wrote {args.web_dir}/index.html")


if __name__ == "__main__":
    main()
