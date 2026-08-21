# Repository scope

TITAN-LLPS publishes the LLPS analysis implementation and the smallest set of
shared TITAN host files required to compile it as a static C++23 library.

Included functionality covers standard molecular-dynamics trajectory frames,
periodic boxes, force-field parameter access, LLPS clustering, liquid-like
dynamics, RNA compaction, interaction-energy correlation, information proxies,
and bridge/clamp topology.

The shared host headers are retained close to their TITAN definitions to avoid
an unnecessary API rewrite. They can therefore contain declarations for other
TITAN capabilities. Declarations do not make those capabilities part of this
distribution.

Specifically:

- no `src/pbctopo` implementation is included;
- no `src/hololift` implementation is included;
- no VIBE or HoloLift MD tests, tools, fixtures, or manuscript assets are
  included;
- standard MD analysis infrastructure used by LLPS is included.

The CMake target enumerates every compiled implementation file explicitly, so
adding an unrelated source file to the directory does not silently add it to
the library.
