# SASS Validation Policy

`scripts/run_all.py` dumps SASS for every quick-suite CUDA target and writes the
raw disassembly summary to each run directory as `sass_manifest.json`.

Validation has two separate levels:

- `sass_opcode_present`: the expected opcode is present in the matched kernel.
- `valid_sass`: strict validation passed, including the expected opcode count
  and absence of spill/local-memory evidence.

The current smoke kernels use looped payloads, so most dependent-chain rows
should be treated as opcode evidence only. They are not architectural latency
conclusions until a strict SASS-count-matched payload is generated and measured.
