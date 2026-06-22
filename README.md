# pypoliFEMo

**pypoliFEMo** is an open-source Python package for the generation of high-accuracy finite element matrices for **3D solid rotordynamics**.

The project is designed for researchers, developers, and engineers who need transparent access to structural and rotordynamic finite element formulations, with a strong emphasis on reproducibility, verification, and numerical accuracy.

pypoliFEMo focuses on the generation of finite element matrices for axially symmetric solid models starting from a two-dimensional cross-sectional mesh. By revolving the 2D section, the software can reproduce full 3D solid finite element meshes suitable for advanced rotordynamic analyses.

---

## Key Features

- Generation of **3D solid finite element matrices** for rotordynamics
- Support for **first- and second-order finite elements**
- Hexahedral and pentahedral/wedge element formulations
- Structural matrices **high accuracy**
- Rotordynamic matrices based on formulations consistent with **solid rotordynamics**
- Computation of:
  - Mass matrices
  - Stiffness matrices
  - Gyroscopic matrices
  - Coriolis matrices
  - Spin-softening matrices
  - Stress-stiffening matrices
- Reconstruction of axially symmetric 3D finite element meshes from a 2D cross-sectional mesh
- Extensive matrix-level test suite for verification and regression testing
- Transparent implementation intended for scientific inspection and further development
- MIT licensed

---

## Motivation

Solid finite element rotordynamics is often implemented inside commercial solvers, where the underlying formulations are difficult to inspect, reproduce, or extend. This can be limiting for researchers who need to verify numerical methods, compare formulations, or develop new modelling strategies.

pypoliFEMo was created with two main goals:

1. **Accuracy**  
   The structural element formulations are designed to closely reproduce reference finite element matrix results from established commercial software. The rotordynamic contributions are formulated with high-fidelity terms commonly used in advanced solid rotordynamic modelling, including gyroscopic, Coriolis, spin-softening, and stress-stiffening effects.

2. **Transparency**  
   The implementation is intended to be readable, inspectable, and scientifically documented. The project aims to make the matrix-generation process clear enough for researchers to validate, modify, and extend the formulations.

---

## Scientific Scope

pypoliFEMo is intended for finite element matrix generation rather than as a complete black-box rotor solver. Its main purpose is to provide reliable, verifiable building blocks for research in 3D solid rotordynamics.

Typical use cases include:

- Development of solid-element rotordynamic models
- Verification of finite element formulations
- Comparison against commercial solvers
- Matrix-level benchmarking
- Research on gyroscopic and stress-stiffening effects
- Generation of reduced-order rotor models
- Educational use in advanced finite element and rotordynamics courses

---

## Supported Element Families

pypoliFEMo supports solid finite elements commonly required for the discretization of axisymmetric rotor geometries:

| Element family | Geometry | Order |
|---|---:|---:|
| Hexahedral elements | 3D brick elements | First and second order |
| Pentahedral elements | 3D wedge elements | First and second order |

These elements make it possible to reproduce complex axially symmetric geometries from a two-dimensional cross-sectional mesh.

---

## Rotordynamic Matrix Contributions

In addition to conventional structural mass and stiffness matrices, pypoliFEMo includes matrix terms required for high-accuracy solid rotordynamic analyses:

| Matrix contribution | Description |
|---|---|
| Mass matrix | Inertial contribution of the solid mesh |
| Stiffness matrix | Linear elastic structural stiffness |
| Gyroscopic matrix | Speed-dependent gyroscopic coupling |
| Coriolis matrix | Rotating-frame velocity-dependent contribution |
| Spin-softening matrix | Centrifugal softening effect due to rotation |
| Stress-stiffening matrix | Geometric stiffness contribution from rotational stress state |

The rotordynamic formulations are intended to reproduce high-fidelity solid rotordynamic behaviour and are implemented with a focus on traceability and verification.

---

## Axisymmetric Mesh Generation

A central feature of pypoliFEMo is the ability to generate 3D solid finite element models from a two-dimensional cross-sectional mesh.

This allows an axisymmetric rotor geometry to be represented efficiently while still producing full 3D solid finite element matrices. The workflow is particularly suitable for shafts, disks, rings, hubs, and other rotationally symmetric components.

Conceptually:


2D cross-section mesh  →  circumferential extrusion/revolution  →  3D solid FE mesh

This approach enables detailed solid modelling while keeping the mesh-generation process structured and reproducible.

## Verification and Testing

Accuracy is a primary design objective of pypoliFEMo.

The repository is intended to include a broad test suite comparing matrix outputs directly against reference results. These tests are designed to support further development of both the structural and rotordynamic formulations.

The test philosophy is based on matrix-level verification:

- Direct comparison of mass and stiffness matrices
- Verification of element-level and assembled matrices
- Regression tests for future formulation changes
- Structural benchmark comparisons
- Rotordynamic matrix comparisons
- Tests for first- and second-order hexahedral and wedge elements

This allows contributors to improve the code while preserving numerical consistency.

## Installation

Once published, pypoliFEMo will be installable from source using:

## Documentation

Extensive documentation is planned, including:

- Mathematical formulation of each element type
- Shape functions and numerical integration schemes
- Structural matrix derivations
- Rotordynamic matrix derivations
- Axisymmetric mesh generation workflow
- Verification cases
- Comparison methodology against reference solvers
- Developer notes for extending the element library

The documentation is intended to make the package useful not only as a software tool, but also as a scientific reference for solid finite element rotordynamics.

## Project Goals

pypoliFEMo is guided by the following principles:

- Numerical results should be suitable for rigorous comparison against established finite element solvers.
- Matrix-level transparency
- The user should be able to inspect how each matrix contribution is generated.
- Research reproducibility
- Formulations, tests, and examples should be clear enough to reproduce published or benchmark results.
- Extensibility
- The code should support future additions such as new element types, integration strategies, material models, or reduction methods.
- Open scientific development
- The project welcomes contributions that improve correctness, documentation, verification, and usability.

## Roadmap

Planned and ongoing development areas include:

- Complete documentation of all element formulations
- Extended benchmark suite against reference commercial solvers
- Additional examples for common rotor geometries
- Modal and reduced-order modelling utilities
- Improved mesh import/export tools
- Expanded support for post-processing and matrix inspection
- Continuous integration for automated matrix regression tests

## Contributing

Contributions are welcome, especially in the following areas:

- Verification against trusted benchmark solutions
- Documentation of finite element formulations
- Test cases for additional geometries and element types
- Code review of structural and rotordynamic matrix implementations
- Numerical integration improvements
- Mesh-generation utilities
- Examples and tutorials

Because the project is intended for scientific use, contributions should preferably include tests or references that demonstrate numerical correctness.

## Citation

If you use pypoliFEMo in academic work, please cite the repository and any associated publications.

A formal citation entry will be provided once the first release or related publication is available.

Example placeholder:

@software{pypoliFEMo,
  title  = {pypoliFEMo: Open-source finite element matrix generation for 3D solid rotordynamics},
  author = {pypoliFEMo contributors},
  year   = {2026},
  url    = {https://github.com/<your-username>/pypoliFEMo},
  license = {MIT}
}

## License

pypoliFEMo is released under the MIT License.

See the LICENSE file for details.

## Disclaimer

pypoliFEMo is research software. Although accuracy and verification are central goals of the project, users are responsible for validating results for their specific applications, especially in safety-critical engineering analyses.
