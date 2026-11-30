"""Optional PyVista and Matplotlib presentation helpers for analysis results."""

from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .postprocess import principal_stresses, strain_energy_density, von_mises


_CELLS = {8: 12, 6: 13, 20: 25, 15: 26}  # VTK_HEXAHEDRON, WEDGE, QUADRATIC_*


def to_pyvista(assembly, *, displacement=None, scale: float = 1.0, point_data=None):
    """Return a PyVista ``UnstructuredGrid`` with optional deformed coordinates."""
    try:
        import pyvista as pv
    except ImportError as exc:  # pragma: no cover - dependency boundary
        raise ImportError(
            "Install pypolifemo[viz] to use PyVista visualization."
        ) from exc
    points = np.asarray(assembly.nodes[:, 1:4], float).copy()
    if displacement is not None:
        u = np.asarray(displacement).reshape(-1)
        points += scale * np.real(u.reshape(-1, assembly.dofs_per_node)[:, :3])
    cells = []
    kinds = []
    for row, family in zip(assembly.elemconv, assembly.element_families, strict=True):
        count = {"hexa8": 8, "penta6": 6, "cpenta6": 6, "hexa20": 20, "penta15": 15}[family]
        cells.extend([count, *row[:count]])
        kinds.append(_CELLS[count])
    grid = pv.UnstructuredGrid(np.asarray(cells), np.asarray(kinds), points)
    for name, values in (point_data or {}).items():
        grid.point_data[name] = np.asarray(values)
    return grid


def plot_field(
    assembly, values, *, displacement=None, scale=1.0, name="field", **kwargs
):
    """Create a PyVista plotter with a nodal scalar field on a deformed mesh."""
    grid = to_pyvista(
        assembly, displacement=displacement, scale=scale, point_data={name: values}
    )
    try:
        import pyvista as pv
    except ImportError as exc:
        raise ImportError("Install pypolifemo[viz] to plot fields.") from exc
    plotter = pv.Plotter()
    plotter.add_mesh(grid, scalars=name, **kwargs)
    plotter.add_axes()
    return plotter


def plot_modes(frequencies, *, ax=None):
    """Plot a modal spectrum with Matplotlib."""
    import matplotlib.pyplot as plt

    ax = plt.subplots()[1] if ax is None else ax
    f = np.asarray(frequencies)
    ax.stem(np.arange(1, f.size + 1), f)
    ax.set(xlabel="Mode", ylabel="Frequency [Hz]")
    return ax


def plot_campbell(result, *, ax=None, synchronous_orders=None):
    """Plot tracked Campbell branches with optional synchronous-order lines."""
    import matplotlib.pyplot as plt

    ax = plt.subplots()[1] if ax is None else ax
    for column in range(result.frequencies.shape[1]):
        ax.plot(result.speeds, result.frequencies[:, column])
    orders = (
        result.synchronous_orders
        if synchronous_orders is None
        else synchronous_orders
    )
    if orders is not None:
        for order in np.asarray(orders, dtype=float):
            ax.plot(
                result.speeds,
                result.speeds * order / (2 * np.pi),
                "--",
                linewidth=1,
                label=f"{order:g}x synchronous",
            )
        ax.legend()
    ax.set(xlabel="Spin speed [rad/s]", ylabel="Frequency [Hz]")
    return ax


def plot_frf(result, dof=0, *, ax=None):
    """Plot displacement magnitude for one harmonic-response DOF."""
    import matplotlib.pyplot as plt

    ax = plt.subplots()[1] if ax is None else ax
    ax.plot(result.frequencies, np.abs(result.displacement[dof]))
    ax.set(xlabel="Frequency [Hz]", ylabel="|displacement|")
    return ax


def save_plot(plotter, *, screenshot=None, html=None):
    """Write optional PyVista screenshot and standalone HTML outputs."""
    outputs = []
    if screenshot is not None:
        path = Path(screenshot)
        path.parent.mkdir(parents=True, exist_ok=True)
        plotter.screenshot(path)
        outputs.append(path)
    if html is not None:
        path = Path(html)
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            plotter.export_html(path)
        except ImportError as exc:
            raise ImportError(
                "HTML export requires the PyVista jupyter extra; install "
                'pypolifemo[viz] or "pyvista[jupyter]".'
            ) from exc
        outputs.append(path)
    return tuple(outputs)


def write_vtk_result(
    result,
    directory,
    *,
    mode_indices=None,
    screenshot=None,
    html=None,
    deformation_scale=1.0,
):
    """Export result fields as VTK XML datasets and a ParaView collection.

    Static results create one ``.vtu``. Modes, buckling modes, harmonic steps,
    and Campbell branch samples create one dataset per state plus a ``.pvd``
    collection. Point data always includes displacement and, where recovery is
    available, strain, stress, von Mises stress, principal stresses, and
    strain-energy density.
    """
    from .analysis import (
        BucklingResult,
        CampbellResult,
        HarmonicResult,
        ModalResult,
        StaticResult,
    )

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = result.name
    states = []
    if isinstance(result, StaticResult):
        states = [(0.0, result.assembly, result.displacement, "static")]
    elif isinstance(result, ModalResult):
        selected = _selected(mode_indices, result.modes.shape[1])
        states = [
            (
                result.frequencies[index],
                result.assembly,
                result.modes[:, index],
                f"mode_{index + 1:03d}",
            )
            for index in selected
        ]
    elif isinstance(result, BucklingResult):
        selected = _selected(mode_indices, result.modes.shape[1])
        states = [
            (
                result.load_factors[index],
                result.preload.assembly,
                result.modes[:, index],
                f"buckling_{index + 1:03d}",
            )
            for index in selected
        ]
    elif isinstance(result, HarmonicResult):
        states = [
            (
                frequency,
                result.assembly,
                result.displacement[:, index],
                f"harmonic_{index + 1:04d}",
            )
            for index, frequency in enumerate(result.frequencies)
        ]
    elif isinstance(result, CampbellResult):
        selected = _selected(mode_indices, result.modes[0].shape[1])
        states = [
            (
                speed,
                result.assembly,
                modes[:, index],
                f"campbell_mode_{index + 1:03d}_{step + 1:03d}",
            )
            for step, (speed, modes) in enumerate(
                zip(result.speeds, result.modes, strict=True)
            )
            for index in selected
        ]
    else:
        raise TypeError(f"Unsupported VTK result type {type(result).__name__}.")

    files = []
    for _, assembly, displacement, suffix in states:
        grid = to_pyvista(
            assembly,
            displacement=displacement,
            scale=deformation_scale,
            point_data=_result_fields(assembly, displacement),
        )
        path = directory / f"{name}_{suffix}.vtu"
        grid.save(path)
        files.append(path)
    collection = directory / f"{name}.pvd"
    _write_pvd(
        collection,
        [(time, path.name) for (time, *_), path in zip(states, files, strict=True)],
    )

    if screenshot is not None or html is not None:
        first_grid = to_pyvista(
            states[0][1],
            displacement=states[0][2],
            scale=deformation_scale,
            point_data=_result_fields(states[0][1], states[0][2]),
        )
        import pyvista as pv

        plotter = pv.Plotter(off_screen=screenshot is not None or html is not None)
        scalars = (
            "von_mises"
            if "von_mises" in first_grid.point_data
            else "displacement_magnitude"
        )
        plotter.add_mesh(first_grid, scalars=scalars, show_edges=True)
        plotter.add_axes()
        save_plot(plotter, screenshot=screenshot, html=html)
        plotter.close()
    return tuple(files), collection


def _result_fields(assembly, displacement):
    displacement = np.asarray(displacement).reshape(-1)
    vector = displacement.reshape(-1, assembly.dofs_per_node)[:, :3]
    fields = {
        "displacement": np.real(vector),
        "displacement_magnitude": np.linalg.norm(vector, axis=1),
    }
    if np.iscomplexobj(vector):
        fields["displacement_imaginary"] = np.imag(vector)
    for prefix, component in (
        ("real", np.real(displacement)),
        ("imaginary", np.imag(displacement)),
    ):
        if prefix == "imaginary" and not np.iscomplexobj(displacement):
            continue
        recovery = assembly.recover_strains_stresses(component)
        strain = recovery.nodal_strains
        stress = recovery.nodal_stresses
        suffix = "" if prefix == "real" else "_imaginary"
        fields[f"strain{suffix}"] = strain
        fields[f"stress{suffix}"] = stress
        fields[f"von_mises{suffix}"] = von_mises(stress)
        fields[f"principal_stress{suffix}"] = principal_stresses(stress)
        fields[f"strain_energy_density{suffix}"] = strain_energy_density(strain, stress)
    return fields


def _selected(indices, count):
    values = range(count) if indices is None else indices
    values = np.asarray(list(values), dtype=int)
    if np.any(values < 0) or np.any(values >= count):
        raise ValueError(f"mode_indices must be in 0..{count - 1}.")
    return values


def _write_pvd(path, entries):
    rows = [
        f'    <DataSet timestep="{time:.17g}" group="" part="0" file="{escape(file)}"/>'
        for time, file in entries
    ]
    header = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="Collection" version="0.1" byte_order="LittleEndian">\n'
    )
    path.write_text(
        header
        + "  <Collection>\n"
        + "\n".join(rows)
        + "\n  </Collection>\n</VTKFile>\n",
        encoding="utf-8",
    )
