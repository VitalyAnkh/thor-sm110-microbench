# Async Copy, TMA, Cluster, And DSMEM Suite

Status: implemented probe slice.

This suite runs generated compile-only and runtime probes for async copy, bulk
async copy, mbarrier, cluster launch, distributed shared memory, and
TMA/tensormap features when the local CUDA toolchain accepts them. These probes
record feature availability and SASS evidence only; latency, throughput,
in-flight depth, cluster overhead, DSMEM bandwidth, and TMA bandwidth sweeps are
still pending.

Outputs:
- `async_tma_cluster_feature_matrix.md`
- `async_tma_cluster_probes.json`
- `async_copy_sweep.csv`
