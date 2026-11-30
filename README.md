# pypoliFEMo

**pypoliFEMo** is an open, sparse finite element matrix assembler for 3D solid
structural models.

It is a Python research code developed at Politecnico di Torino to
make solid-element matrix generation inspectable, reproducible, and easy to
compare against industrial finite element solvers. The goal is simple: assemble
the matrices that matter, keep the numerical path visible, and make validation a
first-class part of the project.

This repository starts from a focused, tested core for structural dynamics and
validation workflows. It is intended for researchers, students, and engineers who
need direct access to stiffness, mass, gyroscopic, and reference-comparison data
without treating the finite element model as a black box.

## Why pypoliFEMo?

Most finite element tools are excellent at producing results. Fewer make it easy
to inspect the exact matrices behind those results.

pypoliFEMo is built around that inspection layer:

- sparse global stiffness and mass assembly for 3D solid meshes;
- first- and second-order solid element support;
- direct access to consistent mass and lumped mass matrices;
- optional rotordynamic matrix assembly for supported element paths;
- Nastran BDF input support for solid validation decks;
- Nastran PCH/DMIG reference-matrix reading for solver-to-solver comparison;
- deterministic matrix ordering and explicit degree-of-freedom maps;
- validation tests designed around sparsity, symmetry, and numerical agreement.

The project does not try to hide the formulation behind a large framework. The
assembly steps are ordinary Python modules using NumPy and SciPy, so the path
from mesh data to sparse matrices can be read, tested, and challenged.

## Publication Scope

Primary contribution: **inspectable, sparse generation of structural matrices
for supported 3D solid elements**. Solver routines are validation and
demonstration tools, not the project's primary contribution.

| Area | Status | Publication claim |
| --- | --- | --- |
| Hexa8 stiffness, consistent mass, lumped mass | validated | Supported matrix-assembly path. |
| Penta6 stiffness, consistent mass, lumped mass | experimental | Some reference cases pass; distorted and mixed cases remain outside validated claims. |
| Hexa20 stiffness and mass | experimental | Available for comparison; excluded from validated claims pending residual review. |
| Penta15 stiffness and mass | experimental | Available for comparison; excluded from validated claims pending residual review. |
| First-order gyroscopic and Coriolis matrices | experimental | Validation/demo path; formulation-specific references required. |
| Second-order rotordynamics and spin-softening | experimental | Not a validated publication claim. |
| Stress recovery, shells, connections, Gmsh import | unsupported for publication claims | Development utilities; no publication validation claim. |
| Linear, modal, buckling, harmonic, and Campbell solvers | demonstration only | Used to expose consequences of assembled matrices. |

This scope is frozen for the publication release. New solver features, new
element families, and broader I/O support are deferred until after that release.
See [publication scope](docs/publication-scope.md) for matrix definitions and
claim boundaries, [API reference](docs/api-reference.md) for supported imports,
and [architecture](docs/architecture.md) for data flow and DOF ordering.

## Accuracy and Validation

pypoliFEMo is developed against reference decks and reference matrices rather
than only against visual or qualitative checks.

The validation workflow compares assembled matrices against committed solver
references using:

- matrix dimensions and degree-of-freedom ordering;
- sparse nonzero patterns;
- symmetry checks;
- stiffness and mass numerical residuals;
- element-family-specific regression cases;
- rotordynamic ring tests for supported gyroscopic paths.

This makes the project useful not only as an assembler, but also as a transparent
test bed for understanding where finite element implementations agree, where
they differ, and why.

## Install

From this folder:

```powershell
python -m pip install .             # minimal matrix assembly
python -m pip install -e ".[io]"    # optional Gmsh I/O
python -m pip install -e ".[viz]"   # optional visualization
python -m pip install -e ".[dev]"   # tests and development tools
```

Python 3.10 or later is required. Verify installation with
`python -c "import pypolifemo; print(pypolifemo.__version__)"`.

## Reproduce public structural benchmarks

From a clean checkout, install development dependencies, run tests, then
regenerate evidence from committed Nastran BDF/PCH references:

```powershell
python -m pip install -e ".[dev]"
python -m pytest -q
python scripts\regenerate_public_benchmarks.py `
    --test-library ..\TestLibrary `
    --output-dir artifacts\public-structural-benchmarks
```

Output contains JSON and Markdown for six public benchmarks, plus all 23
committed structural cases. Experimental rows remain separate from the
validated Hexa8 claim.

Minimal assembly example:

```python
import numpy as np

from pypolifemo import assemble

nodes = np.array(
    [
        [1, 0.0, 0.0, 0.0],
        [2, 1.0, 0.0, 0.0],
        [3, 1.0, 1.0, 0.0],
        [4, 0.0, 1.0, 0.0],
        [5, 0.0, 0.0, 1.0],
        [6, 1.0, 0.0, 1.0],
        [7, 1.0, 1.0, 1.0],
        [8, 0.0, 1.0, 1.0],
    ]
)

elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]])

result = assemble(
    nodes,
    elements,
    E=np.array([210e9]),
    nu=np.array([0.3]),
    rho=np.array([7800.0]),
)

print(result.K.shape)
print(result.M.shape)
print(result.volume)
```

Expected values: `K.shape == M.shape == (24, 24)` and `volume == 1.0`.

Recover strain and stress from a global displacement vector in the same
node-major XYZ ordering used by the assembled matrices:

```python
displacement = np.zeros(result.K.shape[0])
recovery = result.recover_strains_stresses(displacement)

print(recovery.nodal_strains)
print(recovery.nodal_stresses)
```

`nodal_strains` and `nodal_stresses` are arithmetic averages of incident
element-node values. The result also retains Gauss-point and per-element nodal
arrays; unused positions are `NaN` for mixed element families.

The public project name is **pypoliFEMo**. The Python import namespace is
`pypolifemo`.

Gmsh `.msh` import for supported solid elements is available as an optional
dependency. See [the Gmsh import guide](docs/gmsh-import.md) and the small
runnable meshes in `examples/gmsh/`.

## User documentation

Start with the [user guide](docs/user-guide.md) for units, coordinates, DOF
ordering, material indexing, connectivity, installation choices, a minimal
example, and structural-benchmark regeneration. Experimental Jeffcott and
thin-ring workflows are documented as [reproducibility tutorials]
(docs/rotordynamic-tutorials.md). Fixture ownership and commercial-solver
redistribution checks are tracked in [fixture provenance]
(docs/fixture-provenance.md).

## Design Principles

**Transparent by default.** Important assembly products are returned directly:
global matrices, lumped mass, element maps, sorted nodes, converted element
tables, distortion indicators, and optional gyroscopic matrices.

**Sparse from the start.** Global matrices are assembled into SciPy sparse
arrays, matching the scale and structure expected in structural dynamics and
model reduction workflows.

**Validation before expansion.** New element behavior is added only when it can
be tested against reliable references or carefully documented regression cases.

**Research-friendly, not opaque.** The code is intentionally compact and
module-oriented. It should be possible to open the implementation and understand
which assumptions are being made.

## Project Status

pypoliFEMo is an early public release. The foundation is in place, the core
matrix paths are tested, and the validation workflow is part of the repository.

Near-term work focuses on:

- expanding documented benchmark coverage;
- improving stress-recovery validation;
- publishing exact, formulation-specific validation residuals;
- adding examples for modal, rotordynamic, and solver-comparison workflows.

## Acknowledgement

pypoliFEMo builds on the MATLAB `poliFEMo` implementation and its validation
history. The Python port keeps that numerical lineage while making the tool
easier to test, share, and extend in open scientific Python workflows.

## Development and support

See [CONTRIBUTING.md](CONTRIBUTING.md) for development and release checks, and
[SUPPORT.md](SUPPORT.md) for reproducible issue reports. See the
[benchmark-data policy](docs/benchmark-data-policy.md) before adding fixtures.

## License

MIT
