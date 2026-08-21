# Reproducibility

## Build record

Record the release tag or commit, compiler, CMake build type, value of
`TITAN_LLPS_NATIVE_AVX2`, thread count, and CPU model. The library writes
`llps_performance_report.dat` and `memory_report.dat` when the corresponding
host paths are active.

## Analysis record

Archive the TITAN argument file, topology, trajectory manifest, trajectory time
window, frame stride, chain mapping, sticker selection, contact cutoffs and
DBSCAN parameters. For replicated systems, aggregate trajectories only after
preserving per-replicate frame counts and overlapping time windows.

## Numeric expectations

Scalar and AVX2 kernels are expected to agree within floating-point tolerance,
not byte-for-byte. Stateful frame ordering and output schemas must remain
identical. Information metrics are sensitive to bin definitions; use the same
binning options across compared systems.

## Data policy

This repository contains source code and plotting workflows, not production MD
trajectories. Publication data should be archived separately with checksums and
an explicit mapping from system name to input and output files.
