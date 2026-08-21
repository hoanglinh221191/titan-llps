# TITAN-LLPS

TITAN-LLPS is the focused C++23 extraction of the liquid-liquid phase
separation analysis kernels used in TITAN. It provides a reusable static
library for trajectory frames prepared by a molecular-dynamics host program,
together with paper-oriented plotting and temperature-analysis scripts.

## Scope

The repository includes:

- contact networks, giant-condensate statistics, density and polymer scaling;
- DBSCAN cluster membership, lineage, fusion/fission and droplet morphology;
- residence, entry/exit, contact lifetime, rewiring, turnover, MSD and diffusion;
- RNA compaction, interaction-energy correlation and information proxies;
- RNA bridge/clamp topology and local protein-protein competition around RNA;
- low-memory streaming outputs, `TitanExecutor` reductions and scalar/AVX2
  runtime kernels;
- scripts used to aggregate replicates and generate manuscript figures.

This is a focused source distribution, not a standalone trajectory reader.
The host application supplies decoded coordinates, topology metadata, force
field parameters and periodic-box information through the TITAN host headers
in `src/`. Standard molecular-dynamics trajectory analysis remains in scope.
Compatibility declarations for VIBE/PBCTOPO may remain in shared headers, but
this repository contains no VIBE or HoloLift MD implementation source.

## Build and test

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

The portable build uses scalar code plus runtime-targeted AVX2 kernels where
the compiler supports function target attributes. For a dedicated AVX2/FMA
machine, add `-DTITAN_LLPS_NATIVE_AVX2=ON`; that binary must only run on a
compatible CPU.

## Integration

Link the `TITAN::LLPS` CMake target and map trajectory frames to `MOL`, atom
metadata to `mol_info`, and nonbonded parameters to `Multi_MOL_parameters`.
`examples/llps.arg.in` records the manuscript-facing TITAN options, while
`docs/INTEGRATION.md` describes the host boundary.

## Scientific interpretation

Energy outputs are interaction-energy decompositions, not binding free
energies. Entropy outputs are information-theoretic or configurational proxies,
not thermodynamic entropy changes. Bridge/clamp quantities operationalize
productive RNA-contact topology at the coarse-grained level and do not infer
RNA secondary structure.

## Reproducibility and citation

See `docs/REPRODUCIBILITY.md`, `CITATION.cff`, and `RELEASE_NOTES.md`. Large
trajectories are not stored in Git. The included scripts consume TITAN output
tables and do not modify simulation trajectories.

## License

MIT License. See `LICENSE`.
