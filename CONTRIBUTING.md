# Contributing

## Scope

Keep changes within the publication boundary: inspectable sparse solid-matrix
assembly. Solver expansion, unvalidated element paths, and benchmark-library
replacement need a separate proposal.

## Development setup

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python -m coverage run -m pytest -q
python -m coverage report
```

Core numerical changes require focused tests plus the structural benchmark
reproducer:

```powershell
python scripts\regenerate_public_benchmarks.py `
    --test-library ..\TestLibrary `
    --output-dir artifacts\public-structural-benchmarks
```

Do not modify `TestLibrary/` references unless the change explicitly regenerates
and documents their provenance.

## Pull requests

Describe numerical behavior, affected formulations, test commands, residual or
tolerance changes, and publication-scope impact. Preserve explicit DOF maps,
node-major ordering, and units in new APIs and examples.
