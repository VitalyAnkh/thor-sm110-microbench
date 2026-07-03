# Instruction Throughput Suite

Status: implemented first measured slice.

The current target `instruction_throughput` runs IADD3, LOP3, FFMA, FADD, and
FMUL ILP sweeps with 1, 2, 4, 8, 16, and 32 independent chains. Each case
records raw cycles, dynamic payload instruction count, SASS opcode evidence,
compile logs, and per-instruction min/median timing through the shared report
path.

Current output:
- `instruction_throughput.jsonl`
- per-case SASS entries in `sass_manifest.json`
- report rows in `reports/thor_sm110_report.md`

The broader objective still requires additional integer, FP, SFU, control,
warp, conversion, and pack instruction families. Unsupported forms must be
recorded explicitly instead of deleted from the matrix.
