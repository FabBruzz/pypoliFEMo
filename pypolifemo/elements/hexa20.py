from __future__ import annotations

import dataclasses

import numpy as np

from ..local_coords.hexa import local_system20
from ..shape_functions.hexa20 import Hexa20ShapeFunctions
from .hexa8 import elasticity_matrix


@dataclasses.dataclass
class Hexa20Result:
    """Element-level Hexa20 matrix result."""

    K: np.ndarray
    M: np.ndarray
    volume: float
    distortion: float
    btotal: np.ndarray
    B: np.ndarray
    D: np.ndarray
    det_j: np.ndarray


def hexa20_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Hexa20ShapeFunctions,
    *,
    stiffness_rule: str = "reduced_shear",
) -> Hexa20Result:
    """
    Compute second-order Hexa20 stiffness and mass matrices.

    The node order follows the MATLAB `ShapeFunsH20.m` convention: corners,
    bottom-edge midsides, top-edge midsides, then vertical-edge midsides. This
    differs from Nastran CHEXA20 ordering, so Nastran input is converted by the
    BDF reader before assembly.

    Parameters
    ----------
    young : float
        Young's modulus for the element material.
    poisson : float
        Poisson's ratio for the element material.
    density : float
        Density for the element material.
    coords : ndarray of shape (20, 3)
        Element node coordinates in the poliFEMo Hexa20 convention.
    shape : Hexa20ShapeFunctions
        Precomputed second-order shape function tables.
    stiffness_rule : {"reduced_shear", "full", "matlab_reduced"}, optional
        Integration rule for stiffness. ``"reduced_shear"`` uses the Nastran
        default-style 3x3x3 projected reduced-shear formulation. ``"full"``
        uses standard 3x3x3 integration, while ``"matlab_reduced"`` and its
        alias ``"reduced"`` keep the legacy MATLAB 2x2x2 path.

    Returns
    -------
    Hexa20Result
        Stiffness, mass, volume, distortion, and stress-recovery matrices.

    Raises
    ------
    ValueError
        If ``coords`` has the wrong shape or ``stiffness_rule`` is invalid.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.elements import hexa20_element
    >>> from pypolifemo.shape_functions.hexa20 import HEXA20_SHAPE_FUNCTIONS
    >>> coords = np.zeros((20, 3))
    >>> coords[:8, :] = [
    ...     [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    ...     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ... ]
    >>> result = hexa20_element(200000.0, 0.3, 7.85e-9, coords,
    ...                         HEXA20_SHAPE_FUNCTIONS)
    >>> result.K.shape
    (60, 60)
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (20, 3):
        raise ValueError("coords must have shape (20, 3).")
    stiffness_rule = _normalize_stiffness_rule(stiffness_rule)

    D = elasticity_matrix(young, poisson)
    M, volume, distortion = _mass_matrix(density, coords, shape)
    btotal, det_j, weights, transform, det_transform, B = _b_matrix(
        coords, shape, stiffness_rule
    )
    K_total = _stiffness_matrix(btotal, D, det_j, weights, det_transform)
    block_transform = _block_diag(transform, 20)
    K = block_transform.T @ K_total @ block_transform
    M = _reorder_dof20(M)

    return Hexa20Result(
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
    density: float, coords: np.ndarray, shape: Hexa20ShapeFunctions
) -> tuple[np.ndarray, float, float]:
    mass = np.zeros((60, 60), dtype=float)
    volume = 0.0
    min_det_j = np.inf

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index in range(27):
        n = shape.n27[gp_index]
        dxi = shape.Ns27[gp_index]
        deta = shape.Nt27[gp_index]
        dzeta = shape.Nu27[gp_index]
        det_j = _jacobian_det(x, y, z, dxi, deta, dzeta)
        weight = shape.weights27[gp_index]
        mass += n.T @ n * density * det_j * weight
        volume += det_j * weight
        min_det_j = min(min_det_j, det_j)

    return mass, volume, min_det_j * 8.0 / volume


def _b_matrix(
    coords_original: np.ndarray,
    shape: Hexa20ShapeFunctions,
    stiffness_rule: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    coords, rotation, strain_transform_inv, det_transform, displacement_transform = (
        local_system20(coords_original)
    )
    if stiffness_rule in {"full", "reduced_shear"}:
        derivative_xi = shape.Ns27
        derivative_eta = shape.Nt27
        derivative_zeta = shape.Nu27
        weights = shape.weights27
    else:
        derivative_xi = shape.Ns8
        derivative_eta = shape.Nt8
        derivative_zeta = shape.Nu8
        weights = shape.weights8

    n_points = derivative_xi.shape[0]
    btotal = np.zeros((6, 60, n_points), dtype=float)
    det_j_table = np.zeros(n_points, dtype=float)
    B_centroid = np.zeros((6, 60), dtype=float)

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    local_transform = np.eye(60)
    for node_index in range(20):
        start = node_index * 3
        local_transform[start : start + 3, start : start + 3] = (
            displacement_transform
        )

    index_dof = np.array(
        [component + node for node in range(20) for component in (0, 20, 40)],
        dtype=np.int64,
    )

    for gp_index in range(n_points):
        dxi = derivative_xi[gp_index]
        deta = derivative_eta[gp_index]
        dzeta = derivative_zeta[gp_index]
        jacobian = _jacobian_matrix(x, y, z, dxi, deta, dzeta)
        det_j = float(np.linalg.det(jacobian))
        derivatives_xyz = np.linalg.solve(jacobian, np.vstack([dxi, deta, dzeta]))
        dx = derivatives_xyz[0, :]
        dy = derivatives_xyz[1, :]
        dz = derivatives_xyz[2, :]

        b = np.vstack(
            [
                np.concatenate([dx, np.zeros(40)]),
                np.concatenate([np.zeros(20), dy, np.zeros(20)]),
                np.concatenate([np.zeros(40), dz]),
                np.concatenate([dy, dx, np.zeros(20)]),
                np.concatenate([np.zeros(20), dz, dy]),
                np.concatenate([dz, np.zeros(20), dx]),
            ]
        )
        b = b[:, index_dof]
        btotal[:, :, gp_index] = strain_transform_inv @ b @ local_transform
        det_j_table[gp_index] = det_j
        B_centroid += btotal[:, :, gp_index] * det_j * weights[gp_index]

    if stiffness_rule == "reduced_shear":
        btotal = _project_reduced_shear_btotal(
            btotal, det_j_table, weights, shape.gauss_points27
        )
        B_centroid = _integrated_b_matrix(btotal, det_j_table, weights)

    return btotal, det_j_table, weights, rotation, det_transform, B_centroid


def _normalize_stiffness_rule(rule: str) -> str:
    aliases = {
        "default": "reduced_shear",
        "nastran": "reduced_shear",
        "reduced_shear": "reduced_shear",
        "selective_shear": "reduced_shear",
        "full": "full",
        "full_3x3x3": "full",
        "standard": "full",
        "matlab": "matlab_reduced",
        "matlab_reduced": "matlab_reduced",
        "reduced": "matlab_reduced",
        "reduced_2x2x2": "matlab_reduced",
        "2x2x2": "matlab_reduced",
    }
    try:
        return aliases[rule.lower()]
    except KeyError as exc:
        valid = '", "'.join(sorted(aliases))
        raise ValueError(f'stiffness_rule must be one of "{valid}".') from exc


def _project_reduced_shear_btotal(
    btotal: np.ndarray,
    det_j_table: np.ndarray,
    weights: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    bprojected = np.empty_like(btotal)
    weighted_jacobian = np.abs(det_j_table) * weights
    basis_degrees = (
        (1, 2, 2),
        (2, 1, 2),
        (2, 2, 1),
        (1, 1, 1),
        (1, 1, 1),
        (1, 1, 1),
    )
    for row_index, degrees in enumerate(basis_degrees):
        projection = _strain_projection_matrix(points, weighted_jacobian, degrees)
        component_values = btotal[row_index, :, :].T
        bprojected[row_index, :, :] = (projection @ component_values).T
    return bprojected


def _strain_projection_matrix(
    points: np.ndarray, weighted_jacobian: np.ndarray, degrees: tuple[int, int, int]
) -> np.ndarray:
    basis = _strain_basis(points, degrees)
    weighted_basis_t = basis.T * weighted_jacobian[np.newaxis, :]
    return basis @ np.linalg.solve(weighted_basis_t @ basis, weighted_basis_t)


def _strain_basis(points: np.ndarray, degrees: tuple[int, int, int]) -> np.ndarray:
    columns: list[np.ndarray] = []
    xi = points[:, 0]
    eta = points[:, 1]
    zeta = points[:, 2]
    for xi_degree in range(degrees[0] + 1):
        for eta_degree in range(degrees[1] + 1):
            for zeta_degree in range(degrees[2] + 1):
                columns.append(
                    (xi**xi_degree) * (eta**eta_degree) * (zeta**zeta_degree)
                )
    return np.column_stack(columns)


def _integrated_b_matrix(
    btotal: np.ndarray, det_j_table: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    integrated = np.zeros(btotal.shape[:2], dtype=float)
    for gp_index in range(btotal.shape[2]):
        integrated += btotal[:, :, gp_index] * det_j_table[gp_index] * weights[gp_index]
    return integrated


def _stiffness_matrix(
    btotal: np.ndarray,
    D: np.ndarray,
    det_j_table: np.ndarray,
    weights: np.ndarray,
    det_transform: float,
) -> np.ndarray:
    stiffness = np.zeros((60, 60), dtype=float)
    for gp_index in range(btotal.shape[2]):
        b = btotal[:, :, gp_index]
        stiffness += b.T @ D @ b * abs(det_j_table[gp_index]) * weights[gp_index]
    return stiffness * det_transform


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
    jacobian = _jacobian_matrix(x, y, z, dxi, deta, dzeta)
    return float(np.linalg.det(jacobian))


def _reorder_dof20(matrix: np.ndarray) -> np.ndarray:
    order = np.array(
        [component + node for node in range(20) for component in (0, 20, 40)],
        dtype=np.int64,
    )
    return matrix[np.ix_(order, order)]


def _block_diag(block: np.ndarray, count: int) -> np.ndarray:
    rows, cols = block.shape
    out = np.zeros((rows * count, cols * count), dtype=float)
    for index in range(count):
        row_start = index * rows
        col_start = index * cols
        out[row_start : row_start + rows, col_start : col_start + cols] = block
    return out
