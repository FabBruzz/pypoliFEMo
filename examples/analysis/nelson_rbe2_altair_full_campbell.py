"""Compute the full 20-mode exact-eigs Campbell sweep for the Altair RBE2 deck."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pypolifemo import AnalysisModel, CampbellSpec, export_result, run_analysis
from pypolifemo.io import read_structural_bdf

from nelson_rbe2_full_campbell import _save_mode_shape
from nelson_rbe3_modal import _save_connection_mesh


E_STEEL = 208_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.806e-9
MODE_COUNT = 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prestress", action="store_true",
        help="include centrifugal stress stiffness and spin softening at every speed",
    )
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    sequence = "prestressed" if args.prestress else "baseline"
    output = here / "results" / (
        f"Nelson_rbe2_altair_campbell_{sequence}_exact-eigs_{stamp}"
    )
    figures = output / "figures"
    figures.mkdir(parents=True)
    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2_altair.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    speeds_rpm = np.arange(0.0, 100_000.0 + 1.0, 5_000.0)
    speeds = speeds_rpm * 2.0 * np.pi / 60.0
    campbell = run_analysis(
        AnalysisModel.from_deck(deck),
        CampbellSpec(
            "campbell", speeds, MODE_COUNT, "stationary", args.prestress,
            normalization="max", synchronous_orders=(1.0, 2.0),
            include_coriolis=False,
            mode_storage_path=output / "campbell_full_modes.npy",
        ),
    )
    export_result(campbell, output)
    np.savetxt(
        output / "campbell_rpm.csv",
        np.column_stack((speeds_rpm, campbell.frequencies)),
        delimiter=",",
        header="rpm," + ",".join(f"mode_{index:02d}_hz" for index in range(1, MODE_COUNT + 1)),
        comments="",
    )
    # A real state-space eigenvalue is a divergence mode, not a zero-Hz
    # vibration.  Preserve it explicitly so it cannot be disguised by the
    # frequency convention |imag(lambda)|/(2*pi).
    unstable = np.real(campbell.eigenvalues) > 1.0e-6 * np.maximum(
        1.0, np.abs(np.imag(campbell.eigenvalues))
    )
    unstable_rows = np.argwhere(unstable)
    np.savetxt(
        output / "divergence_modes.csv",
        np.column_stack((
            speeds_rpm[unstable_rows[:, 0]], unstable_rows[:, 1] + 1,
            np.real(campbell.eigenvalues)[unstable],
            np.imag(campbell.eigenvalues)[unstable],
        )) if unstable_rows.size else np.empty((0, 4)),
        delimiter=",",
        header="rpm,tracked_branch,growth_rate_per_s,imaginary_rate_per_s",
        comments="",
    )
    critical = campbell.critical_speeds
    critical_rows = np.column_stack((
        critical["order"],
        critical["branch"] + 1,
        critical["speed"] * 60.0 / (2.0 * np.pi),
        critical["frequency"],
    ))
    np.savetxt(
        output / "critical_speeds.csv",
        critical_rows,
        delimiter=",",
        header="synchronous_order,mode,rpm,frequency_hz",
        comments="",
    )

    figure, axis = plt.subplots(figsize=(12, 8))
    for mode in range(MODE_COUNT):
        stable_frequency = campbell.frequencies[:, mode].copy()
        stable_frequency[unstable[:, mode]] = np.nan
        axis.plot(speeds_rpm, stable_frequency)
    for order in campbell.synchronous_orders:
        axis.plot(speeds_rpm, speeds_rpm * order / 60.0, "--", linewidth=1,
                  label=f"{order:g}x synchronous")
    axis.set(xlabel="Spin speed [rpm]", ylabel="Frequency [Hz]", ylim=(0.0, 6000.0))
    axis.legend()
    title = "prestressed" if args.prestress else "baseline"
    axis.set_title(
        f"Nelson rotor Campbell diagram: first 30 modes (exact eigs, {title} Altair RBE2)"
    )
    figure.savefig(figures / "campbell_diagram_0_6000hz.png", dpi=200,
                   bbox_inches="tight")
    plt.close(figure)

    _save_connection_mesh(
        campbell.assembly, deck, figures / "fem_mesh_rbe2.png", "RBE2"
    )
    for speed_index, speed_rpm, tag in (
        (0, speeds_rpm[0], "000000"),
        (speeds.size - 1, speeds_rpm[-1], "100000"),
    ):
        for mode_index in range(MODE_COUNT):
            frequency = campbell.frequencies[speed_index, mode_index]
            _save_mode_shape(
                campbell.assembly,
                campbell.modes[speed_index][:, mode_index],
                figures / f"mode_{mode_index + 1:02d}_{tag}rpm.png",
                f"RBE2 mode {mode_index + 1} at {speed_rpm:,.0f} rpm ({frequency:.3f} Hz)",
            )
    print(f"Wrote exact-eigs Campbell result, critical speeds, and 62 figures to {output}")


if __name__ == "__main__":
    main()
