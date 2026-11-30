"""Shared constrained Hexa8 model used by the analysis examples."""

import numpy as np
from pypolifemo import AnalysisModel
import warnings


def show_deformed(
    assembly, displacement, *, scalar=None, scalar_name="magnitude", title=""
):
    """Open a PyVista view with an automatically visible deformation scale."""
    try:
        from pypolifemo.visualization import to_pyvista
        import pyvista as pv
    except ImportError:
        warnings.warn(
            "PyVista is unavailable; install pypolifemo[viz] for the 3D view.",
            stacklevel=2,
        )
        return

    vector = np.real(np.asarray(displacement)).reshape(-1, assembly.dofs_per_node)[
        :, :3
    ]
    magnitude = np.linalg.norm(vector, axis=1)
    scale = 0.1 / max(float(magnitude.max()), np.finfo(float).eps)
    values = magnitude if scalar is None else np.asarray(scalar)
    grid = to_pyvista(
        assembly,
        displacement=vector.ravel(),
        scale=scale,
        point_data={scalar_name: values},
    )
    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars=scalar_name, show_edges=True)
    plotter.add_axes()
    plotter.add_text(title or scalar_name)
    plotter.show()


def export_vtk(result, *, directory="results", screenshot=None, html=None):
    """Write VTK/PVD outputs without making PyVista mandatory for the solver demo."""
    try:
        from pypolifemo import write_vtk_result

        return write_vtk_result(
            result, directory, screenshot=screenshot, html=html, deformation_scale=1.0
        )
    except ImportError:
        warnings.warn(
            "PyVista is unavailable; no VTK/plot export was written. "
            "Install pypolifemo[viz].",
            stacklevel=2,
        )
        return None


def model_and_load():
    nodes = np.array(
        [
            [1, 0, 0, 0],
            [2, 1, 0, 0],
            [3, 1, 1, 0],
            [4, 0, 1, 0],
            [5, 0, 0, 1],
            [6, 1, 0, 1],
            [7, 1, 1, 1],
            [8, 0, 1, 1],
        ],
        float,
    )
    model = AnalysisModel(
        nodes,
        np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]]),
        np.array([210e9]),
        np.array([0.3]),
        np.array([7800.0]),
    )
    fixed = np.arange(12)
    load = np.zeros(24)
    load[18] = -1e3
    return model, fixed, load
