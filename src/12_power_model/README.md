# Power, Thermal, And Frequency Suite

Status: planned, not implemented.

This suite will pair benchmarks with host-side tegrastats and rail logging,
including idle baseline, load interval, and cooldown windows. It must stop or
mark runs invalid when throttling or unsafe temperatures are observed.

Planned outputs:
- `power_model.csv`
- `thermal_guard_log.jsonl`
