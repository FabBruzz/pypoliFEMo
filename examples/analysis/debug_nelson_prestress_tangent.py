"""Audit the constrained rotating-body tangent for the Nelson RBE2 model.

Reports the separate elastic, centrifugal stress-stiffness and spin-softening
terms.  A negative eigenvalue of ``K + Ksigma - Kspin`` is a static divergence
indicator; it must never be disguised as a zero-Hz vibration mode.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.sparse import linalg as spla

from pypolifemo import AnalysisModel
from pypolifemo.io import read_structural_bdf


E_STEEL = 208_000.0
NU_STEEL = 0.30
RHO_STEEL = 7.806e-9


def _reduced(matrix, transform):
    return matrix.tocsr() if transform is None else (transform.T @ matrix @ transform).tocsr()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rpm", type=float, default=20_000.0)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2_altair.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    omega = args.rpm * 2.0 * np.pi / 60.0
    model = AnalysisModel.from_deck(deck)
    assembled = model.assemble(
        rotating_body=True, spin_speed=omega, stress_stiffening=True,
    )
    T = assembled.T
    k = _reduced(assembled.K, T)
    ksigma = _reduced(assembled.Ksigma, T)
    kspin = _reduced(assembled.Kspin, T)
    tangent = (k + ksigma - kspin).tocsr()
    print(f"rpm={args.rpm:.1f}, omega={omega:.9g} rad/s")
    for name, matrix in (("K", k), ("Ksigma", ksigma), ("Kspin", kspin),
                         ("K+Ksigma-Kspin", tangent)):
        values = spla.eigsh(matrix, k=6, which="SA", return_eigenvectors=False)
        print(f"{name}: fro={spla.norm(matrix):.9e}; min_eigs="
              + ", ".join(f"{value:.9e}" for value in np.sort(values)))


if __name__ == "__main__":
    main()
