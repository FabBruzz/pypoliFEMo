"""Run static, modal, prestressed-modal, and Campbell analyses of Nelson_rbe2.

The supplied BDF is intentionally a mesh/constraint deck: it has no MAT1 or
PSOLID cards.  This launcher therefore declares the engineering assumptions
used for every result: N-mm-s units and isotropic steel (E=210000 N/mm^2,
nu=0.30, rho=7.85e-9 tonne/mm^3).  The rotor axis is global Z, through the
origin.  Change these constants only when the intended material is known.

Run from ``pythonport``:
    $env:PYVISTA_OFF_SCREEN = "true"
    python examples/analysis/nelson_rbe2_analyses.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from pypolifemo import (
    AnalysisModel,
    CampbellSpec,
    ModalSpec,
    StaticSpec,
    export_result,
    run_analysis,
)
from pypolifemo.io import read_structural_bdf


E_STEEL = 210_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.85e-9
DEFAULT_RPM = 50_000.0


def rpm_to_rad_s(rpm: float | np.ndarray) -> float | np.ndarray:
    """Convert a scalar or array of revolutions/minute to radians/second."""
    value = np.asarray(rpm, dtype=float) * 2.0 * np.pi / 60.0
    return float(value) if value.ndim == 0 else value


def _save_grid(
    assembly, displacement, path: Path, title: str, html: Path | None, *, cmap="jet"
):
    """Write a lightweight VTU, PNG, and optional interactive HTML view."""
    from pypolifemo.visualization import to_pyvista
    import pyvista as pv

    vector = np.real(np.asarray(displacement)).reshape(-1, assembly.dofs_per_node)[:, :3]
    magnitude = np.linalg.norm(vector, axis=1)
    scale = 0.08 * np.ptp(assembly.nodes[:, 3]) / max(magnitude.max(), 1e-20)
    grid = to_pyvista(
        assembly, displacement=displacement, scale=scale,
        point_data={"displacement_magnitude": magnitude},
    )
    grid.save(path.with_suffix(".vtu"))
    plotter = pv.Plotter(off_screen=True, window_size=(1500, 1000))
    plotter.add_mesh(
        grid, scalars="displacement_magnitude", cmap=cmap, show_edges=False
    )
    plotter.add_axes()
    plotter.add_text(title)
    plotter.view_isometric()
    plotter.screenshot(path.with_suffix(".png"))
    if html is not None:
        plotter.export_html(html)
    plotter.close()


def _save_mode_animation(assembly, mode: np.ndarray, path: Path, title: str):
    """Make a self-contained browser animation of a mode (sampled node cloud)."""
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    xyz = assembly.nodes[:, 1:4]
    vector = np.real(mode).reshape(-1, assembly.dofs_per_node)[:, :3]
    step = max(1, len(xyz) // 3000)
    xyz, vector = xyz[::step], vector[::step]
    scale = 0.04 * np.ptp(xyz[:, 2]) / max(np.linalg.norm(vector, axis=1).max(), 1e-20)
    fig, ax = plt.subplots(figsize=(9, 7))
    points = ax.scatter(xyz[:, 2], xyz[:, 0], s=2, c=xyz[:, 1], cmap="jet")
    ax.set(xlabel="Z [mm]", ylabel="X [mm]", title=title, aspect="equal")
    fig.colorbar(points, ax=ax, label="Y [mm]")

    def update(frame):
        factor = scale * np.sin(2.0 * np.pi * frame / 40.0)
        points.set_offsets((xyz + factor * vector)[:, [2, 0]])
        return (points,)

    animation = FuncAnimation(fig, update, frames=40, interval=50, blit=True)
    path.write_text(animation.to_jshtml(), encoding="utf-8")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpm", type=float, default=DEFAULT_RPM)
    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--mode", type=int, default=4,
                        help="one-based modal/Campbell shape to export (default: 4)")
    parser.add_argument("--no-animation", action="store_true",
                        help="skip the optional self-contained HTML animation")
    parser.add_argument("--skip-campbell", action="store_true",
                        help="export static/modal results only (useful on limited RAM)")
    args = parser.parse_args()
    if args.rpm <= 0:
        parser.error("--rpm must be positive")
    if not 1 <= args.mode <= 20:
        parser.error("--mode must be in 1..20")
    mode_index = args.mode - 1

    here = Path(__file__).resolve().parent
    output = here / "results" / "Nelson_rbe2"
    output.mkdir(parents=True, exist_ok=True)
    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    model = AnalysisModel.from_deck(deck)
    omega = rpm_to_rad_s(args.rpm)

    # The BDF's SPC/RBE2 records live in the model connection transformation;
    # fixed_dofs remains empty to avoid duplicating constraints in the launcher.
    static = run_analysis(
        model, StaticSpec("static_centrifugal", spin_speed=omega, centrifugal=True)
    )
    modal = run_analysis(model, ModalSpec("modal", 20, normalization="max"))
    prestressed = run_analysis(
        model,
        ModalSpec("prestressed_modal", 20, preload="static_centrifugal", normalization="max"),
        results={"static_centrifugal": static},
    )
    speeds_rpm = np.arange(0.0, 100_000.0 + 1.0, 5_000.0)
    campbell = None if args.skip_campbell else run_analysis(
        model,
        CampbellSpec("campbell", rpm_to_rad_s(speeds_rpm), 20, "stationary", False,
                     normalization="max", synchronous_orders=(1.0, 2.0)),
    )

    for result in (static, modal, prestressed, campbell):
        if result is None:
            continue
        export_result(result, output)
    if campbell is not None:
        np.savetxt(output / "campbell_rpm.csv", np.column_stack((speeds_rpm, campbell.frequencies)),
                   delimiter=",", header="rpm," + ",".join(f"mode_{i:02d}_hz" for i in range(1, 21)), comments="")

    import matplotlib.pyplot as plt
    from pypolifemo.visualization import plot_campbell, plot_modes

    plot_modes(modal.frequencies); plt.savefig(output / "modal_spectrum.png", dpi=180, bbox_inches="tight"); plt.close()
    plot_modes(prestressed.frequencies); plt.savefig(output / "prestressed_modal_spectrum.png", dpi=180, bbox_inches="tight"); plt.close()
    if campbell is not None:
        plot_campbell(campbell)
        plt.gca().set_xlabel("Spin speed [rad/s]")
        plt.savefig(output / "campbell_diagram.png", dpi=180, bbox_inches="tight"); plt.close()

    if not args.no_viz:
        _save_grid(static.assembly, static.displacement, output / "static_centrifugal",
                   f"Centrifugal static response at {args.rpm:,.0f} rpm", output / "static_centrifugal.html")
        _save_grid(modal.assembly, modal.modes[:, 0], output / "modal_mode_01",
                   f"Mode 1: {modal.frequencies[0]:.3f} Hz", output / "modal_mode_01.html")
        _save_grid(prestressed.assembly, prestressed.modes[:, 0], output / "prestressed_mode_01",
                   f"Prestressed mode 1 at {args.rpm:,.0f} rpm", output / "prestressed_mode_01.html")
        _save_grid(modal.assembly, modal.modes[:, mode_index],
                   output / f"modal_mode_{args.mode:02d}",
                   f"Mode {args.mode}: {modal.frequencies[mode_index]:.3f} Hz",
                   output / f"modal_mode_{args.mode:02d}.html")
        if campbell is not None:
            _save_grid(campbell.assembly, campbell.modes[-1][:, mode_index],
                       output / f"campbell_mode_{args.mode:02d}_100000rpm",
                       f"Campbell mode {args.mode} at 100,000 rpm",
                       output / f"campbell_mode_{args.mode:02d}_100000rpm.html")
        if not args.no_animation:
            _save_mode_animation(modal.assembly, modal.modes[:, mode_index],
                                 output / f"modal_mode_{args.mode:02d}_animation.html",
                                 f"Mode {args.mode} animation ({modal.frequencies[mode_index]:.3f} Hz)")

    print(f"Wrote analysis results to {output}")
    print(f"Static residual: {static.residual_norm:.3e}")
    print("First five modal frequencies [Hz]:", np.array2string(modal.frequencies[:5], precision=4))
    print("First five prestressed frequencies [Hz]:", np.array2string(prestressed.frequencies[:5], precision=4))


if __name__ == "__main__":
    main()
