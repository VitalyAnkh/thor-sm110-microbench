# Scheduler And Warp Suite

Status: planned, not implemented.

This suite will sweep active warps and record `%smid` / `%warpid` evidence to
study latency hiding and scheduler behavior. It must not assume SM_120 scheduler
topology; Thor-specific conclusions require local measurements.

Planned outputs:
- `warp_scheduler_sweep.csv`
- scheduler evidence linked from `subcore_model.md`
