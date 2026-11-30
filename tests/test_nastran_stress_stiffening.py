from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pypolifemo.elements.rotordynamics import (
    hexa20_stress_stiffness,
    hexa20_stress_stiffness_from_gauss_stresses,
    hexa8_stress_stiffness_from_gauss_stresses,
    penta15_stress_stiffness,
    penta15_stress_stiffness_from_gauss_stresses,
    penta6_stress_stiffness,
    penta6_stress_stiffness_from_gauss_stresses,
)
from pypolifemo.io import read_pch_dmig
from pypolifemo.elements.hexa8 import elasticity_matrix
from pypolifemo.shape_functions.hexa20 import HEXA20_SHAPE_FUNCTIONS
from pypolifemo.shape_functions.hexa import HEXA8_SHAPE_FUNCTIONS
from pypolifemo.shape_functions.penta15 import PENTA15_SHAPE_FUNCTIONS


REPO_ROOT = Path(__file__).resolve().parents[2]
SSRE_DIR = REPO_ROOT / "SStiffMaterial" / "NastranReverseEngineering"


@pytest.mark.parametrize(
    ("case_name", "stress"),
    [
        ("ssre_01_uniaxial_x", np.array([200.0, 0.0, 0.0, 0.0, 0.0, 0.0])),
        (
            "ssre_02_pure_shear_xy",
            np.array([0.0, 0.0, 0.0, 200000.0 / (2.0 * (1.0 + 0.3)) * 1.0e-3, 0.0, 0.0]),
        ),
        ("ssre_03_hydrostatic", np.array([250.0, 250.0, 250.0, 0.0, 0.0, 0.0])),
    ],
)
def test_hexa8_stress_stiffening_matches_nastran_differential_stiffness(
    case_name: str, stress: np.ndarray
) -> None:
    base = read_pch_dmig(
        SSRE_DIR / f"{case_name}_103_base.pch",
        ["KAAX"],
        allow_incomplete_dofs=True,
    )["KAAX"]
    restart = read_pch_dmig(
        SSRE_DIR / f"{case_name}_103_restart.pch",
        ["KAAX"],
        allow_incomplete_dofs=True,
    )["KAAX"]

    assert base.dofs.tolist() == restart.dofs.tolist()
    assert base.dofs.tolist() == [[grid, comp] for grid in range(1, 9) for comp in range(1, 4)]

    nastran_stress_stiffness = (
        restart.matrix.toarray() - base.matrix.toarray()
    )
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    python_stress_stiffness = hexa8_stress_stiffness_from_gauss_stresses(
        coords,
        HEXA8_SHAPE_FUNCTIONS,
        np.tile(stress, (8, 1)),
    )

    np.testing.assert_allclose(
        python_stress_stiffness,
        nastran_stress_stiffness,
        rtol=3.0e-6,
        atol=1.0e-5,
    )


def _stress_from_displacement(
    coords: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    jacobian_matrix,
    D: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    stresses = np.empty((dxi.shape[0], 6), dtype=float)
    for gp_index in range(dxi.shape[0]):
        jacobian = jacobian_matrix(
            coords[:, 0],
            coords[:, 1],
            coords[:, 2],
            dxi[gp_index],
            deta[gp_index],
            dzeta[gp_index],
        )
        derivatives = np.linalg.solve(
            jacobian, np.vstack([dxi[gp_index], deta[gp_index], dzeta[gp_index]])
        )
        B = np.zeros((6, displacement.size), dtype=float)
        for node_index in range(coords.shape[0]):
            dof = node_index * 3
            dx, dy, dz = derivatives[:, node_index]
            B[:, dof : dof + 3] = [
                [dx, 0.0, 0.0],
                [0.0, dy, 0.0],
                [0.0, 0.0, dz],
                [dy, dx, 0.0],
                [0.0, dz, dy],
                [dz, 0.0, dx],
            ]
        stresses[gp_index] = D @ B @ displacement
    return stresses


@pytest.mark.parametrize("family", ["hexa20", "penta6", "penta15"])
def test_other_element_stress_stiffening_matches_recovered_gauss_stresses(
    family: str,
) -> None:
    D = elasticity_matrix(200000.0, 0.3)
    if family == "hexa20":
        corners = np.array(
            [[0, 0, 0], [2, 0, 0], [2, 1, 0], [0, 1, 0],
             [0, 0, 1], [2, 0, 1], [2, 1, 1], [0, 1, 1]], dtype=float
        )
        edges = ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7),
                 (7, 4), (0, 4), (1, 5), (2, 6), (3, 7))
        midsides = [0.5 * (corners[i] + corners[j]) for i, j in edges]
        coords = np.vstack([corners, midsides])
        from pypolifemo.elements.hexa20 import _jacobian_matrix as jacobian_matrix

        dxi, deta, dzeta = (
            HEXA20_SHAPE_FUNCTIONS.Ns27,
            HEXA20_SHAPE_FUNCTIONS.Nt27,
            HEXA20_SHAPE_FUNCTIONS.Nu27,
        )
        element_matrix = hexa20_stress_stiffness(
            coords, HEXA20_SHAPE_FUNCTIONS, D, np.arange(60, dtype=float) * 1e-5
        )
        displacement = np.arange(60, dtype=float) * 1e-5
        gauss_matrix = hexa20_stress_stiffness_from_gauss_stresses
        gauss_args = (coords, HEXA20_SHAPE_FUNCTIONS)
    elif family == "penta6":
        coords = np.array(
            [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 1], [0, 1, 1]],
            dtype=float,
        )
        from pypolifemo.elements.rotordynamics import (
            _penta6_jacobian_matrix as jacobian_matrix,
        )
        from pypolifemo.elements.rotordynamics import _penta6_quadrature_tables

        _, dxi, deta, dzeta, _ = _penta6_quadrature_tables()
        displacement = np.arange(18, dtype=float) * 1e-5
        element_matrix = penta6_stress_stiffness(coords, D, displacement)
        gauss_matrix = penta6_stress_stiffness_from_gauss_stresses
        gauss_args = (coords,)
    else:
        corners = np.array(
            [[0, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 1], [0, 1, 1]],
            dtype=float,
        )
        edges = ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5))
        midsides = [0.5 * (corners[i] + corners[j]) for i, j in edges]
        coords = np.vstack([corners, midsides])
        from pypolifemo.elements.penta15 import _jacobian_matrix as jacobian_matrix

        dxi, deta, dzeta = (
            PENTA15_SHAPE_FUNCTIONS.Ns21,
            PENTA15_SHAPE_FUNCTIONS.Nt21,
            PENTA15_SHAPE_FUNCTIONS.Nu21,
        )
        displacement = np.arange(45, dtype=float) * 1e-5
        element_matrix = penta15_stress_stiffness(
            coords, PENTA15_SHAPE_FUNCTIONS, D, displacement
        )
        gauss_matrix = penta15_stress_stiffness_from_gauss_stresses
        gauss_args = (coords, PENTA15_SHAPE_FUNCTIONS)

    stresses = _stress_from_displacement(
        coords, dxi, deta, dzeta, jacobian_matrix, D, displacement
    )
    np.testing.assert_allclose(gauss_matrix(*gauss_args, stresses), element_matrix)
