#!/usr/bin/env python3
import argparse
import html
import json
import shutil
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


def write_web_report(input_dir, web_dir, report_markdown, params):
    input_dir = Path(input_dir)
    web_dir = Path(web_dir)
    assets_dir = web_dir / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(input_dir)

    (web_dir / ".nojekyll").write_text("")
    (web_dir / "index.html").write_text(build_web_report(input_dir, report_markdown, params))
    (web_dir / "thor_sm110_report.md").write_text(report_markdown + "\n")
    (web_dir / "thor_sm110_params.json").write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    (assets_dir / "style.css").write_text(_web_css())
    (assets_dir / "suite_status.svg").write_text(_suite_status_svg(manifest.get("suite_scaffold", [])))

    manifest_path = input_dir / "manifest.json"
    if manifest_path.exists():
        shutil.copyfile(manifest_path, web_dir / "manifest.json")
    else:
        (web_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    (web_dir / "README.md").write_text(
        "# Thor SM_110 Web Report\n\n"
        "This directory is a local static preview and future GitHub Pages source path.\n\n"
        "Generating these files does not publish, push, configure credentials, or create a deployment workflow. "
        "Choose and confirm the target GitHub repository and Pages settings before publishing.\n"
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
    Path(args.report).write_text(report + "\n")
    Path(args.params).write_text(json.dumps(params, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {args.report}")
    print(f"Wrote {args.params}")
    if args.web_dir:
        write_web_report(Path(args.input), Path(args.web_dir), report, params)
        print(f"Wrote {args.web_dir}/index.html")


if __name__ == "__main__":
    main()
