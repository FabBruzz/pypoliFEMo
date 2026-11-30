from __future__ import annotations

import dataclasses

import numpy as np

from ..local_coords.penta import local_system15
from ..shape_functions.penta15 import Penta15ShapeFunctions
from .hexa8 import elasticity_matrix


@dataclasses.dataclass
class Penta15Result:
    """Element-level Penta15 matrix result."""

    K: np.ndarray
    M: np.ndarray
    volume: float
    distortion: float
    btotal: np.ndarray
    B: np.ndarray
    D: np.ndarray
    det_j: np.ndarray


def penta15_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Penta15ShapeFunctions,
) -> Penta15Result:
    """
    Compute second-order Penta15 stiffness and mass matrices.

    This mirrors the MATLAB `Penta15.m` path after the direct CPENTA15 mass
    update. Gyroscopic and Coriolis matrices are intentionally not included in
    the Python port yet.

    Parameters
    ----------
    young : float
        Young's modulus for the element material.
    poisson : float
        Poisson's ratio for the element material.
    density : float
        Density for the element material.
    coords : ndarray of shape (15, 3)
        Element node coordinates in the poliFEMo Penta15 convention.
    shape : Penta15ShapeFunctions
        Precomputed second-order pentahedral shape function tables.

    Returns
    -------
    Penta15Result
        Stiffness, mass, volume, distortion, and stress-recovery matrices.

    Raises
    ------
    ValueError
        If ``coords`` has the wrong shape.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.elements.penta15 import penta15_element
    >>> from pypolifemo.shape_functions.penta15 import PENTA15_SHAPE_FUNCTIONS
    >>> coords = np.zeros((15, 3))
    >>> coords[:6, :] = [[0, 0, 0], [1, 0, 0], [0, 1, 0],
    ...                  [0, 0, 1], [1, 0, 1], [0, 1, 1]]
    >>> result = penta15_element(200000.0, 0.3, 7.85e-9, coords,
    ...                          PENTA15_SHAPE_FUNCTIONS)
    >>> result.K.shape
    (45, 45)
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (15, 3):
        raise ValueError("coords must have shape (15, 3).")

    D = elasticity_matrix(young, poisson)
    M, volume, distortion = _mass_matrix(density, coords, shape)
    btotal, det_j, rotation, det_transform, B = _b_matrix(coords, shape)
    K_total = _stiffness_matrix(
        btotal, D, det_j, shape.weights21, det_transform
    )
    block_transform = _block_diag(rotation, 15)
    K = block_transform.T @ K_total @ block_transform

    return Penta15Result(
        K=K,
        M=M,
        volume=float(volume),
        distortion=float(distortion),
        btotal=btotal,
        B=B / volume,
        D=D,
        det_j=det_j,
    )


def _mass_matrix(
    density: float, coords: np.ndarray, shape: Penta15ShapeFunctions
) -> tuple[np.ndarray, float, float]:
    mass = np.zeros((45, 45), dtype=float)
    volume = 0.0
    min_det_j = np.inf

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index in range(21):
        values = shape.values21[gp_index]
        dxi = shape.Ns21[gp_index]
        deta = shape.Nt21[gp_index]
        dzeta = shape.Nu21[gp_index]
        det_j = _jacobian_det(x, y, z, dxi, deta, dzeta)
        n = _shape_matrix(values)
        weight = shape.weights21[gp_index]
        mass += n.T @ n * density * det_j * weight
        volume += det_j * weight
        min_det_j = min(min_det_j, det_j)

    return mass, volume, min_det_j / max(volume, np.finfo(float).tiny)


def _b_matrix(
    coords_original: np.ndarray, shape: Penta15ShapeFunctions
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    coords, rotation, strain_transform_inv, det_transform, displacement_transform = (
        local_system15(coords_original)
    )
    btotal = np.zeros((6, 45, 21), dtype=float)
    det_j_table = np.zeros(21, dtype=float)
    B_centroid = np.zeros((6, 45), dtype=float)

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    local_transform = _block_diag(displacement_transform, 15)
    index_dof = np.array(
        [component + node for node in range(15) for component in (0, 15, 30)],
        dtype=np.int64,
    )

    for gp_index in range(21):
        dxi = shape.Ns21[gp_index]
        deta = shape.Nt21[gp_index]
        dzeta = shape.Nu21[gp_index]
        jacobian = _jacobian_matrix(x, y, z, dxi, deta, dzeta)
        det_j = float(np.linalg.det(jacobian))
        derivatives_xyz = np.linalg.solve(jacobian, np.vstack([dxi, deta, dzeta]))
        dx = derivatives_xyz[0, :]
        dy = derivatives_xyz[1, :]
        dz = derivatives_xyz[2, :]

        b = np.vstack(
            [
                np.concatenate([dx, np.zeros(30)]),
                np.concatenate([np.zeros(15), dy, np.zeros(15)]),
                np.concatenate([np.zeros(30), dz]),
                np.concatenate([dy, dx, np.zeros(15)]),
                np.concatenate([np.zeros(15), dz, dy]),
                np.concatenate([dz, np.zeros(15), dx]),
            ]
        )
        b = b[:, index_dof]
        btotal[:, :, gp_index] = strain_transform_inv @ b @ local_transform
        det_j_table[gp_index] = det_j
        B_centroid += btotal[:, :, gp_index] * det_j

    return btotal, det_j_table, rotation, det_transform, B_centroid


def _stiffness_matrix(
    btotal: np.ndarray,
    D: np.ndarray,
    det_j_table: np.ndarray,
    weights: np.ndarray,
    det_transform: float,
) -> np.ndarray:
    stiffness = np.zeros((45, 45), dtype=float)
    for gp_index in range(21):
        b = btotal[:, :, gp_index]
        stiffness += b.T @ D @ b * det_j_table[gp_index] * weights[gp_index]
    return stiffness * det_transform


def _shape_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.zeros((3, 45), dtype=float)
    for node_index, value in enumerate(values):
        start = node_index * 3
        matrix[:, start : start + 3] = value * np.eye(3)
    return matrix


def _jacobian_matrix(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            [dxi @ x, dxi @ y, dxi @ z],
            [deta @ x, deta @ y, deta @ z],
            [dzeta @ x, dzeta @ y, dzeta @ z],
        ],
        dtype=float,
    )


def _jacobian_det(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
) -> float:
    return float(np.linalg.det(_jacobian_matrix(x, y, z, dxi, deta, dzeta)))


def _block_diag(block: np.ndarray, count: int) -> np.ndarray:
    rows, cols = block.shape
    out = np.zeros((rows * count, cols * count), dtype=float)
    for index in range(count):
        row_start = index * rows
        col_start = index * cols
        out[row_start : row_start + rows, col_start : col_start + cols] = block
    return out
