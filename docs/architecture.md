# Architecture and matrix ordering

## Data flow

```text
BDF/Gmsh input or array tables
        -> normalized nodes, elements, materials
        -> element family kernels and quadrature
        -> sparse global K, M, M_lumped
        -> optional constraints/connections and analysis model
        -> recovery, validation comparison, or demonstration solver
```

`pypolifemo.io` parses supported input into deterministic tables.
`pypolifemo.assembly` sorts nodes by ID, dispatches by element family, builds
element matrices, and returns sparse global matrices through `AssemblyResult`.
`pypolifemo.validation` maps those matrices to reference DMIG DOFs before
comparison. `analysis`, `connections`, `recovery`, `postprocess`, and
`visualization` consume assembly output without redefining the assembly claim.

## Ordering and invariants

- Nodes are sorted ascending by node ID before assembly.
- Ordinary solid models use three node-major translational DOFs:
  `(UX, UY, UZ)`.
- Matrix-reference comparisons reorder candidates to committed DMIG labels;
  positional subtraction without matching labels is invalid.
- Material rows are selected through the element material index, not assumed to
  match input row order.
- `K` and `M` are sparse global matrices. `M_lumped` is a row-sum transform of
  `M`; it preserves total mass, not necessarily positive nodal masses or inertia.

## Validation boundary

Hexa8 `K`, `M`, and `M_lumped` have the validated publication claim. Other
families and solver paths remain experimental or demonstration-only. Matrix
differences must be classified as an implementation defect only after units,
DOF mapping, reference formulation, and documented sign conventions agree.
