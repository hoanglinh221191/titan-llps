# Source provenance

This focused extraction was prepared from the TITAN development repository at
commit:

`e3a3fa6d7d13c18e3da841ca780e11a363c9c9cf`

Source date: 2026-08-21.

The CMake source list is intentionally explicit. Shared host headers are copied
to preserve their public declarations, while implementation directories for
VIBE/PBCTOPO and HoloLift MD are not present and are not linked.

The extraction adds only repository metadata, build/test wiring, documentation,
and examples around the retained LLPS implementation.
