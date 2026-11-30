"""Export a complete Nelson RBE2 rotating-body matrix audit to MATLAB MAT files.

The full matrices retain all six DOFs per GRID.  The ``*_reduced`` matrices
are after RBE2/SPC transformation ``u = T*q + u0`` and are the matrices used
by the constrained modal solution.  ``G`` and ``C`` are per rad/s; all
centrifugal/prestress quantities are at the requested physical speed.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.io import savemat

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
    if args.rpm <= 0.0:
        raise ValueError("rpm must be positive.")
    here = Path(__file__).resolve().parent
    output = here / "results" / (
        "Nelson_rbe2_altair_matrix_audit_"
        + datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    output.mkdir(parents=True)
    deck = read_structural_bdf(
        here.parent / "nastran" / "Nelson_rbe2_altair.bdf",
        default_material=(E_STEEL, NU_STEEL, RHO_STEEL),
    )
    omega = args.rpm * 2.0 * np.pi / 60.0
    assembled = AnalysisModel.from_deck(deck).assemble(
        gyro=True, rotating_body=True, spin_speed=omega, stress_stiffening=True,
    )
    T = assembled.T
    zero = assembled.K * 0.0
    full = {
        "K": assembled.K,
        "M": assembled.M,
        "Kspin": assembled.Kspin,
        "Ksigma": assembled.Ksigma,
        "Krot": assembled.Krot,
        "Fcen": assembled.Fcen.reshape(-1, 1),
        "G_per_rad_s": assembled.G if assembled.G is not None else zero,
        "C_per_rad_s": assembled.C if assembled.C is not None else zero,
        "T": T if T is not None else np.eye(assembled.K.shape[0]),
        "u0": assembled.prescribed_displacements.reshape(-1, 1),
        "nodes": assembled.nodes,
        "omega_rad_s": np.array([[omega]]),
        "rpm": np.array([[args.rpm]]),
        "dofs_per_node": np.array([[assembled.dofs_per_node]]),
    }
    reduced = {
        "K_reduced": _reduced(assembled.K, T),
        "M_reduced": _reduced(assembled.M, T),
        "Kspin_reduced": _reduced(assembled.Kspin, T),
        "Ksigma_reduced": _reduced(assembled.Ksigma, T),
        "Krot_reduced": _reduced(assembled.Krot, T),
        "Fcen_reduced": np.asarray(T.T @ (assembled.Fcen - assembled.K @ assembled.prescribed_displacements)).reshape(-1, 1),
        "G_per_rad_s_reduced": _reduced(assembled.G, T),
        "C_per_rad_s_reduced": _reduced(assembled.C, T),
        "K_tangent_reduced": _reduced(assembled.K + assembled.Krot, T),
    }
    savemat(output / "nelson_rbe2_rotating_full.mat", full, do_compression=True)
    savemat(output / "nelson_rbe2_rotating_reduced.mat", reduced, do_compression=True)
    (output / "README.txt").write_text(
        "MATLAB matrix audit for the Nelson RBE2 rotor\n"
        f"rpm = {args.rpm:.12g}\nomega_rad_s = {omega:.12g}\n"
        "Krot = Ksigma - Kspin\n"
        "Campbell configuration: stationary frame; Coriolis disabled; gyro uses omega*G_per_rad_s.\n"
        "Use: S=load('nelson_rbe2_rotating_full.mat'); R=load('nelson_rbe2_rotating_reduced.mat');\n"
        "Full coordinates use six DOFs/GRID: [ux uy uz rx ry rz].\n"
        "Reduced matrices use u=T*q+u0. Fcen_reduced=T'*(Fcen-K*u0).\n",
        encoding="utf-8",
    )
    print(f"Wrote MATLAB matrix audit to {output}")


if __name__ == "__main__":
    main()
