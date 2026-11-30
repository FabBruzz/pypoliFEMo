# Analysis sequences and results

`pypolifemo` assembles matrices and now provides a small explicit linear solver
layer. Input-file sequence hints are intentionally conservative; a Python
specification always replaces imported defaults and is the recommended
reproducible workflow.

```python
import numpy as np
from pypolifemo import AnalysisModel, StaticSpec, ModalSpec, run_analysis
from pypolifemo.io import read_analysis_specs, read_structural_bdf

deck = read_structural_bdf("model.bdf")
model = AnalysisModel.from_deck(deck)
imported_specs = read_analysis_specs("model.bdf", nodes=deck.nodes)
fixed = np.array([0, 1, 2])
load = np.zeros(deck.nodes.shape[0] * 3); load[-1] = -1_000
preload = run_analysis(model, StaticSpec("preload", load, fixed))
modes = run_analysis(model, ModalSpec("modes", 10, fixed, "preload"),
                     results={"preload": preload})
```

Available specs are `StaticSpec`, `ModalSpec`, `CampbellSpec`,
`HarmonicSpec`, and `BucklingSpec`. Prestressed modal and buckling analyses
reference a preceding named `StaticSpec`. Campbell solves complex modes at
each requested speed and tracks branches with mass-weighted MAC.

Static results expose displacement, loads, reactions, residual and generic
solid geometric stiffness. Call `result.recovery()` for Gauss, element-node,
and averaged nodal strain/stress. Modal results contain eigenpairs and
generalized masses plus explicit ``normalization`` (``"mass"``, ``"unit"``,
``"max"``, or ``"none"``), XYZ participation factors/effective modal masses,
and elastic strain energy by element and material. Campbell results include
complex eigenvalues, branches, MAC confidence, damping ratio, growth rate,
forward/backward/linear whirl, synchronous-order lines, and interpolated
critical-speed intersections. ``CampbellSpec(..., synchronous_orders=(1, 2))``
adds 1x and 2x lines; pass ``normalization="max"`` to either modal spec for
peak-component normalized shapes.

## Memory-safe sparse Campbell sweeps

For a non-prestressed Campbell sweep, `pypolifemo` assembles and constrains the
stiffness, mass, and rotating matrices once, then solves each speed in that
reduced space.  It releases sparse ARPACK/SuperLU work arrays between speeds.
This avoids repeatedly transforming full global matrices during a long sweep.

Use ``include_coriolis=False`` when the intended model contains only the
gyroscopic matrix `G`; the stationary-frame dynamic term is then `speed * G`.
With the default ``include_coriolis=True``, it is `speed * (G + C)`.

For complete high-DOF results without retaining all complex mode vectors in
RAM, set `mode_storage_path`.  The `.npy` file is written incrementally, one
full-space mode set per speed, and can be read with
`np.load(path, mmap_mode="r")` after the solve.

```python
campbell = run_analysis(
    model,
    CampbellSpec(
        "campbell", speeds_rad_s, modes=20, frame="stationary",
        include_coriolis=False,
        mode_storage_path="results/campbell_full_modes.npy",
    ),
)
```

Use `export_result(result, "results")` for NPZ arrays and JSON metadata.
With the optional visualization dependency, `write_vtk_result()` writes a
PyVista/ParaView `.vtu` dataset and a `.pvd` collection. Static data contains
displacement, strain, stress, von Mises stress, principal stresses, and
strain-energy density; modal, buckling, harmonic, and Campbell results write
one dataset per mode or sequence state.

```python
from pypolifemo import write_vtk_result

files, collection = write_vtk_result(
    preload,
    "results",
    screenshot="results/preload.png",
    html="results/preload.html",
)
```

`pypolifemo.visualization.to_pyvista()` converts supported solid result meshes to
PyVista grids, while `plot_modes`, `plot_campbell`, and `plot_frf` make 2D
Matplotlib figures. Install `pypolifemo[viz]` for those optional dependencies.

Gmsh files provide mesh/material/physical-group information only. Gmsh has no
portable structural analysis-sequence syntax, so sequences, loads, and solver
controls are declared in Python.

## Imported loads and arbitrary rotation axes

`read_analysis_specs(path, nodes=deck.nodes)` recognizes direct Nastran basic-
coordinate `FORCE`/`GRAV` cards and APDL `F`/`ACEL` commands. It also reads
`EIGRL`/`MODOPT` mode counts and `PSTRES=ON`/`PSTRES,ON` preload markers.
Unsupported coordinate systems and load-combination expansion remain explicit
Python work, rather than silently guessed.

For a body rotating about any global line, set the axis point and direction on
the model. The axis is transformed internally to the validated local-Z
formulation and all assembled matrices/forces are returned in global XYZ:

```python
model = AnalysisModel.from_deck(deck)
model = AnalysisModel(
    model.nodes, model.elements, model.E, model.nu, model.rho,
    order=model.order, elem_material=model.elem_material,
    rotation_axis_point=np.array([0.0, 0.0, 0.0]),
    rotation_axis_direction=np.array([1.0, 1.0, 0.0]),
)
```

Arbitrary-axis rotation currently applies to the 3-DOF solid assembly path;
the mixed 6-DOF shell/connection path remains global-Z only.
