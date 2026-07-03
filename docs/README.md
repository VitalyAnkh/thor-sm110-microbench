# Thor SM_110 Web Report

This directory is the static GitHub Pages source path for the Thor SM_110 microbenchmark report.

Published report:

```text
https://vitalyankh.github.io/thor-sm110-microbench/
```

Regenerate it with:

```bash
python3 tools/make_report.py --input data/raw/<run_id> --report reports/thor_sm110_report.md --params reports/thor_sm110_params.json --web-dir docs
```
