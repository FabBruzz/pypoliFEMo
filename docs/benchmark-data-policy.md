# Benchmark data policy

Small, redistributable BDF/PCH fixtures required for claimed validation belong
in `TestLibrary/` with provenance recorded before addition. Generated caches,
plots, coverage reports, wheels, and analysis-result directories do not belong
in source distributions.

Large benchmark datasets should be archived outside Git with a versioned DOI or
stable archive URL. Commit only a manifest containing the archive identifier,
checksum, generator version and command, license, and retrieval instructions.
Tests must skip unavailable optional datasets with a clear message; publication
claims must not depend on inaccessible data.

Commercial-solver inputs or outputs require explicit redistribution permission.
When that permission is absent, commit a reproducible generator or a minimal
open substitute instead of the original artifact.
