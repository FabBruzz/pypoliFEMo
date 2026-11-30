"""Create an overlay comparison of ANSYS and pyPoliFEMo Campbell results.

Defaults target the Jeffcott outputs in ``results/``.  Any compatible
long-format Campbell CSV can be compared by supplying both input paths::

    python examples/ansys/compare_campbell.py
    python examples/ansys/compare_campbell.py --ansys path/to/ansys.csv \
        --pypolifemo path/to/python.csv --output comparison.png --max-frequency 600

Recognized columns are ``spin_rpm`` and ``freq_hz`` (semicolon or comma
delimited).  The parser also accepts the legacy MAPDL export produced by
``Jeffcott_Campbell.inp``: it has no usable mode column, so mode order is
inferred within each spin-speed block and the final numeric field is used as
frequency.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np

_MATPLOTLIB_CACHE = Path(__file__).resolve().parent / "results" / ".matplotlib"
os.environ.setdefault("MPLCONFIGDIR", str(_MATPLOTLIB_CACHE))


@dataclass(frozen=True)
class CampbellData:
    """Long-format Campbell data with zero-based branch identifiers."""

    rpm: np.ndarray
    mode: np.ndarray
    frequency_hz: np.ndarray


def _delimiter(header: str) -> str:
    """Choose comma or semicolon delimiter from a CSV header."""
    return ";" if header.count(";") > header.count(",") else ","


def _normalise(value: str) -> str:
    """Return a lower-case CSV field name without surrounding quotes."""
    return value.strip().strip('"').lower()


def load_campbell_csv(path: Path) -> CampbellData:
    """Load standard or legacy ANSYS long-format Campbell frequency data."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path} has no Campbell data rows.")

    delimiter = _delimiter(lines[0])
    header_line = lines[0].strip().strip('"')
    header_values = next(csv.reader([header_line], delimiter=delimiter))
    header = [_normalise(value) for value in header_values]
    if "spin_rpm" in header and "freq_hz" in header:
        index = {name: column for column, name in enumerate(header)}
        mode_column = index.get("mode")
        rpm: list[float] = []
        mode: list[int] = []
        frequency: list[float] = []
        inferred_mode = 0
        previous_rpm: float | None = None
        for raw_row in lines[1:]:
            row = next(csv.reader([raw_row.strip().strip('"')], delimiter=delimiter))
            if not row:
                continue
            current_rpm = float(row[index["spin_rpm"]])
            if previous_rpm is None or not np.isclose(current_rpm, previous_rpm):
                inferred_mode = 0
                previous_rpm = current_rpm
            rpm.append(current_rpm)
            mode_value = (
                int(float(row[mode_column])) - 1
                if mode_column is not None
                else inferred_mode
            )
            mode.append(mode_value)
            frequency.append(float(row[index["freq_hz"]]))
            inferred_mode += 1
        return CampbellData(np.asarray(rpm), np.asarray(mode), np.asarray(frequency))

    # Legacy MAPDL output: ``rpm,spin_rad_s,****,freq_real,freq_imag``.
    # For QRDAMP, the final field contains the physical modal frequency.
    rpm = []
    mode = []
    frequency = []
    previous_rpm: float | None = None
    inferred_mode = 0
    for line in lines[1:]:
        fields = [field.strip() for field in line.split(",")]
        if len(fields) < 2:
            continue
        try:
            current_rpm = float(fields[0])
            current_frequency = float(fields[-1].replace("D", "E"))
        except ValueError:
            continue
        if previous_rpm is None or not np.isclose(current_rpm, previous_rpm):
            inferred_mode = 0
            previous_rpm = current_rpm
        rpm.append(current_rpm)
        mode.append(inferred_mode)
        frequency.append(current_frequency)
        inferred_mode += 1
    if not rpm:
        raise ValueError(f"Could not parse Campbell frequencies from {path}.")
    return CampbellData(np.asarray(rpm), np.asarray(mode), np.asarray(frequency))


def _plot_branches(
    axis, data: CampbellData, *, color: str, style: str, label: str
) -> None:
    """Plot every branch, showing one legend label per solver."""
    for branch in np.unique(data.mode):
        selected = data.mode == branch
        order = np.argsort(data.rpm[selected])
        axis.plot(
            data.rpm[selected][order],
            data.frequency_hz[selected][order],
            color=color,
            linestyle=style,
            linewidth=1.1,
            alpha=0.9,
            label=label if branch == 0 else None,
        )


def _matched_difference(ansys: CampbellData, python: CampbellData) -> np.ndarray:
    """Return frequency differences for common RPM/mode samples."""
    python_values = {
        (float(rpm), int(mode)): float(frequency)
        for rpm, mode, frequency in zip(
            python.rpm, python.mode, python.frequency_hz, strict=True
        )
    }
    differences = [
        frequency - python_values[(float(rpm), int(mode))]
        for rpm, mode, frequency in zip(
            ansys.rpm, ansys.mode, ansys.frequency_hz, strict=True
        )
        if (float(rpm), int(mode)) in python_values
    ]
    return np.asarray(differences)


def create_comparison(
    ansys_path: Path,
    python_path: Path,
    output_path: Path,
    max_frequency: float,
) -> tuple[int, float]:
    """Load two datasets, write one comparison figure, return match statistics."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ansys = load_campbell_csv(ansys_path)
    python = load_campbell_csv(python_path)
    figure, axis = plt.subplots(figsize=(11, 7))
    _plot_branches(axis, ansys, color="tab:orange", style="--", label="ANSYS")
    _plot_branches(axis, python, color="tab:blue", style="-", label="pyPoliFEMo")
    axis.set(
        xlim=(0.0, max(ansys.rpm.max(), python.rpm.max())),
        ylim=(0.0, max_frequency),
    )
    axis.set_xlabel("Spin speed [RPM]")
    axis.set_ylabel("Natural frequency [Hz]")
    axis.set_title("Jeffcott rotor Campbell diagram: ANSYS vs pyPoliFEMo")
    axis.grid(True, alpha=0.3)
    axis.legend(loc="upper left")
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220)
    plt.close(figure)

    differences = _matched_difference(ansys, python)
    maximum = float(np.max(np.abs(differences))) if differences.size else np.nan
    return differences.size, maximum


def main() -> None:
    """Parse CLI arguments and create the requested Campbell comparison."""
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ansys",
        type=Path,
        default=(
            here / "results" / "Jeffcott_ansys" / "Jeffcott_Campbell_frequencies.csv"
        ),
        help="ANSYS Campbell long-format CSV.",
    )
    parser.add_argument(
        "--pypolifemo",
        type=Path,
        default=(
            here
            / "results"
            / "Jeffcott_pypolifemo"
            / "Jeffcott_pypolifemo_frequencies.csv"
        ),
        help="pyPoliFEMo Campbell long-format CSV.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=here / "results" / "Jeffcott_campbell_comparison_0_600Hz.png",
        help="Destination PNG.",
    )
    parser.add_argument(
        "--max-frequency", type=float, default=600.0, help="Y-axis maximum [Hz]."
    )
    args = parser.parse_args()
    matches, maximum = create_comparison(
        args.ansys, args.pypolifemo, args.output, args.max_frequency
    )
    print(f"Wrote {args.output}")
    print(
        f"Matched samples: {matches}; "
        f"maximum raw mode-order difference: {maximum:.6g} Hz"
    )


if __name__ == "__main__":
    main()
