# Public API reference

Import public symbols from `pypolifemo`; implementation modules are not stable
extension points.

## Assembly and recovery

- `assemble(nodes, elements, E, nu, rho, ...)` creates an `AssemblyResult` with
  sparse `K`, consistent `M`, row-sum `M_lumped`, sorted nodes, element maps,
  and optional rotational matrices.
- `AssemblyResult.recover_strains_stresses(displacement)` and
  `recover_strains_stresses(...)` return `StressRecoveryResult`.

Nodes use `[node_id, x, y, z]`; ordinary solid displacement vectors use
node-major `(UX, UY, UZ)` ordering. Read
[publication scope](publication-scope.md) before treating any element family as
validated.

## Connections and constraints

`BoundaryCondition`, `ImposedDisplacement`, `LumpedMass`, `Spring`, `Damper`,
`MPC`, `RBE2`, `RBE3`, `RigidJoint`, `ReducedComponent`, and
`ModelConnections` define supported connection and constraint records.

## Analysis

`AnalysisModel` combines matrices, loads, constraints, and connections.
`run_analysis` dispatches to `solve_static`, `solve_modal`, `solve_campbell`,
`solve_harmonic`, or `solve_buckling`. `StaticSpec`, `ModalSpec`,
`CampbellSpec`, `HarmonicSpec`, and `BucklingSpec` configure those operations.
These are validation and demonstration utilities, not the primary publication
claim. `export_result` writes supported result data.

## Post-processing and visualization

`von_mises`, `hydrostatic_stress`, `principal_stresses`,
`strain_energy_density`, and `total_strain_energy` derive scalar quantities.
`write_vtk_result` and `save_plot` export visualization output; install the
`viz` extra when using visualization backends.
