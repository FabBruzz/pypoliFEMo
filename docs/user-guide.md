# User guide

## Need and audience

pypoliFEMo serves researchers, students, and engineers who need inspectable,
sparse global finite-element matrices from 3D solid meshes. Its primary output
is matrix data—not a general-purpose solver interface. Analysis routines exist
to validate and demonstrate consequences of those matrices.

## Install

Run commands from `pythonport`.

| Use | Command |
| --- | --- |
| Minimal sparse assembly | `python -m pip install .` |
| Editable development | `python -m pip install -e ".[dev]"` |
| Gmsh input | `python -m pip install -e ".[io]"` |
| Visualization | `python -m pip install -e ".[viz]"` |

Python 3.10 or later is required. Verify the minimal install:

```powershell
python -c "import pypolifemo; print(pypolifemo.__version__)"
```

## Minimal matrix assembly

```python
import numpy as np
from pypolifemo import assemble

nodes = np.array([
    [1, 0, 0, 0], [2, 1, 0, 0], [3, 1, 1, 0], [4, 0, 1, 0],
    [5, 0, 0, 1], [6, 1, 0, 1], [7, 1, 1, 1], [8, 0, 1, 1],
], dtype=float)
elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]])
result = assemble(nodes, elements, E=np.array([210e9]),
                  nu=np.array([0.3]), rho=np.array([7800.0]))

print(result.K.shape, result.M.shape, result.volume)
```

Expected output: `(24, 24) (24, 24) 1.0`. `K`, `M`, and `M_lumped` are SciPy
sparse CSR arrays.

## Conventions

- Use one consistent unit system. The package does not convert units.
- Nodes are `[node_id, x, y, z]`; node IDs are sorted ascending before assembly.
- Ordinary solid vectors use node-major `(UX, UY, UZ)` DOF ordering.
- Elements are `[element_id, node_1, ...]`. First-order Penta6 uses the
  MATLAB-compatible repeated-node row convention; import readers perform their
  documented conversions.
- `E`, `nu`, and `rho` are per-material vectors. With multiple materials,
  provide `elem_material=[element_id, one_based_material_index]`.

Read [architecture](architecture.md) for ordering invariants and
[publication scope](publication-scope.md) before relying on an element path.

## Structural validation example

Regenerate the publication-facing structural summaries from the committed
reference library:

```powershell
python scripts\regenerate_public_benchmarks.py `
  --test-library ..\TestLibrary `
  --output-dir artifacts\public-structural-benchmarks
```

Expected files: `public-benchmark-summary.json`, `public-benchmark-table.md`,
`all-structural-summary.json`, and `all-structural-table.md`. The validated
claim is Hexa8 `K`, `M`, and `M_lumped`; remaining rows are diagnostics or
experimental evidence.

## Public API

Import stable interfaces from `pypolifemo`, not implementation modules. See
[API reference](api-reference.md): it covers assembly/recovery, connections,
analysis, post-processing, and visualization entry points.

## Limits

Hexa8 structural `K`, `M`, and `M_lumped` form the validated publication
claim. Penta6, Hexa20, Penta15, rotordynamic paths, stress recovery, shells,
connections, and solver workflows have narrower experimental or demonstration
status. See [publication scope](publication-scope.md) for exact boundaries and
[rotordynamic tutorials](rotordynamic-tutorials.md) for non-claim examples.
