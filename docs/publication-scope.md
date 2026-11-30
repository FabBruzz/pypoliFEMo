# Publication Scope

## Primary Claim

pypoliFEMo provides inspectable sparse generation of structural matrices for
supported 3D solid elements.

The matrices in scope are global stiffness `K`, consistent mass `M`, lumped
mass `M_lumped`, gyroscopic `G`, Coriolis/damping `C`, spin-softening `Krot`,
and stress/geometric stiffness where an element path exposes them. Matrix
availability does not itself establish validation status.

## Capability Status

| Formulation or feature | Status | Scope |
| --- | --- | --- |
| Hexa8 structural assembly | validated | `K`, `M`, and `M_lumped`; supported publication claim. |
| Penta6 structural assembly | experimental | Some reference cases pass; distorted and mixed cases remain outside validated claims. |
| Hexa20 structural assembly | experimental | Compare and diagnose only until documented residual criteria pass. |
| Penta15 structural assembly | experimental | Compare and diagnose only until documented residual criteria pass. |
| First-order gyroscopic/Coriolis assembly | experimental | Validation/demo workflow; reference signs and DOF mapping required. |
| Second-order gyroscopic/Coriolis and spin-softening assembly | experimental | Not part of validated publication claim. |
| Stress recovery, shells, connections, and Gmsh import | unsupported for publication claims | May remain available as development utilities. |
| Linear and eigenvalue solvers, harmonic/buckling/Campbell analyses | validation and demonstration tools | Not primary contribution or generic solver novelty claim. |

Nastran and ANSYS comparisons may differ because each solver can select a
different element formulation, integration rule, mass treatment, coordinate
convention, or degree-of-freedom ordering. Such differences must be reported as
measured, formulation-dependent residuals; they must never be described as
small without the associated quantity, norm, scaling, and tolerance.

## Release Boundary

Publication scope is frozen at the capabilities above. Unrelated solver
expansion, new element families, and unvalidated I/O paths are deferred until a
post-publication release. A feature can move into the validated set only after
its formulation-specific validation criteria and reproducible evidence are
recorded.
