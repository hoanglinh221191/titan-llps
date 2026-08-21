# Host integration

`TITAN::LLPS` is a static analysis library. A host trajectory reader is
responsible for decoding frames and initializing these shared objects:

- `MOL`: frame coordinates in angstrom and periodic-box metadata;
- `mol_info`: atom/bead, residue, chain and side-chain labels;
- `Multi_MOL_parameters`: charge and Lennard-Jones parameters;
- `Multi_MOL`: topology and parameter ownership for energy decomposition;
- `info`: stable output filenames.

The main host calls `TitanLLPS::process_frame` and
`TitanLLPSCluster::process_frame` in chronological order. Frame-level ordering
must not be parallelized because contact lifetimes, residence episodes,
lineage, rewiring and interface turnover are stateful. `TitanExecutor` is used
inside order-independent kernels and final reductions.

Input coordinates use angstrom in `MOL`; contact and energy interfaces document
their conversions to nm. The LLPS time-series API uses ns, while the cluster
entry point receives the host time in ps. Preserve these units when adapting a
new reader.
