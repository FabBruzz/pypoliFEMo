from __future__ import annotations

import dataclasses

import numpy as np

from ..local_coords.hexa import cart_local
from ..shape_functions.hexa import Hexa8ShapeFunctions
from .hexa8 import (
    _b_matrix,
    _block_diag,
    _kbrick,
    _mass_matrix,
    _reorder_dof,
    elasticity_matrix,
)


@dataclasses.dataclass
class Penta6Result:
    """Element-level Penta6 matrix result."""

    K: np.ndarray
    M: np.ndarray
    volume: float
    distortion: float
    btotal: np.ndarray
    T: np.ndarray
    B: np.ndarray
    D: np.ndarray
    det_j: np.ndarray


def penta6_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
) -> Penta6Result:
    """
    Compute first-order Penta6 stiffness and mass matrices.

    Stiffness is assembled as a native six-node wedge using a 2x3 reduced-shear
    rule with condensed MacNeal-style auxiliary normal-strain states. The mass
    and recovery matrices still come from the legacy degenerate-hexa
    formulation.

    Parameters
    ----------
    young : float
        Young's modulus for the element material.
    poisson : float
        Poisson's ratio for the element material.
    density : float
        Density for the element material.
    coords : ndarray of shape (6, 3)
        Element node coordinates in the poliFEMo Penta6 convention.
    shape : Hexa8ShapeFunctions
        Precomputed first-order hexahedral shape-function tables reused by the
        MATLAB wedge decomposition.

    Returns
    -------
    Penta6Result
        Stiffness, mass, volume, distortion, and stress-recovery matrices.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (6, 3):
        raise ValueError("coords must have shape (6, 3).")

    D = elasticity_matrix(young, poisson)
    K = _native_reduced_shear_bubble_stiffness(D, coords)

    degenerate_coords = np.vstack(
        [coords[0:3, :], coords[2, :], coords[3:6, :], coords[5, :]]
    )
    mass_hex, volume, distortion = _mass_matrix(density, degenerate_coords, shape)
    M = _condense_degenerate_matrix(_reorder_dof(mass_hex))

    btotal, det_j, _, det_transform, B, R, R_strain = _b_matrix(
        degenerate_coords, shape
    )
    _, T, _ = _kbrick(btotal, D, det_j, det_transform, R, R_strain)

    return Penta6Result(
        K=K,
        M=M,
        volume=float(volume),
        distortion=float(distortion),
        btotal=btotal,
        T=T,
        B=B / volume,
        D=D,
        det_j=det_j,
    )


def _native_reduced_shear_bubble_stiffness(
    D: np.ndarray, coords: np.ndarray
) -> np.ndarray:
    local_coords, rotation = _penta6_local_coordinates(coords)
    points = _penta6_integration_points(local_coords)
    _apply_tangential_transverse_shear_reconstruction(points, local_coords)

    stiffness = np.zeros((21, 21), dtype=float)
    for point in points:
        btotal = np.hstack([point.B, point.H])
        stiffness += btotal.T @ D @ btotal * point.det_j * point.weight

    physical = stiffness[:18, :18]
    coupling = stiffness[:18, 18:21]
    hidden = stiffness[18:21, 18:21]
    condensed = physical - coupling @ np.linalg.pinv(hidden) @ coupling.T
    displacement_rotation = _block_diag(rotation, 6)
    return displacement_rotation.T @ condensed @ displacement_rotation


def _penta6_local_coordinates(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rotation = cart_local(coords[0, :], coords[1, :], coords[2, :])
    return (rotation @ (coords - coords[0, :]).T).T, rotation


@dataclasses.dataclass
class _Penta6IntegrationPoint:
    xi: float
    eta: float
    zeta: float
    weight: float
    det_j: float
    B: np.ndarray
    H: np.ndarray


def _penta6_integration_points(coords: np.ndarray) -> list[_Penta6IntegrationPoint]:
    triangle_points = (
        (1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0),
    )
    zeta_points = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    points: list[_Penta6IntegrationPoint] = []

    for zeta in zeta_points:
        for xi, eta in triangle_points:
            _, dxi, deta, dzeta = _penta6_shape_values_derivatives(xi, eta, zeta)
            jacobian = _jacobian_matrix(coords, dxi, deta, dzeta)
            det_j = float(np.linalg.det(jacobian))
            derivatives = np.linalg.solve(jacobian, np.vstack([dxi, deta, dzeta]))
            hidden = _penta6_bubble_matrix(xi, eta, zeta, jacobian)
            points.append(
                _Penta6IntegrationPoint(
                    xi=xi,
                    eta=eta,
                    zeta=zeta,
                    weight=1.0 / 6.0,
                    det_j=det_j,
                    B=_penta6_b_matrix(
                        derivatives[0, :], derivatives[1, :], derivatives[2, :]
                    ),
                    H=hidden,
                )
            )
    return points


def _apply_tangential_transverse_shear_reconstruction(
    points: list[_Penta6IntegrationPoint], coords: np.ndarray
) -> None:
    edge_tangents, edge_weights = _triangle_edge_tangents(coords)
    inverse = _weighted_left_inverse(edge_tangents, edge_weights)
    edge_points = ((0.5, 0.0), (0.5, 0.5), (0.0, 0.5))

    for zeta in sorted({point.zeta for point in points}):
        tangential_samples = np.zeros((3, 18), dtype=float)
        for edge_index, (xi, eta) in enumerate(edge_points):
            _, dxi, deta, dzeta = _penta6_shape_values_derivatives(xi, eta, zeta)
            jacobian = _jacobian_matrix(coords, dxi, deta, dzeta)
            derivatives = np.linalg.solve(jacobian, np.vstack([dxi, deta, dzeta]))
            edge_b = _penta6_b_matrix(
                derivatives[0, :], derivatives[1, :], derivatives[2, :]
            )
            tx, ty = edge_tangents[edge_index, :]
            tangential_samples[edge_index, :] = tx * edge_b[5, :] + ty * edge_b[4, :]

        reconstructed = inverse @ tangential_samples
        for point in points:
            if point.zeta == zeta:
                point.B[5, :] = reconstructed[0, :]
                point.B[4, :] = reconstructed[1, :]


def _triangle_edge_tangents(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edge_nodes = ((0, 1), (1, 2), (2, 0))
    tangents = np.zeros((3, 2), dtype=float)
    weights = np.zeros(3, dtype=float)
    for index, (start, end) in enumerate(edge_nodes):
        edge = coords[end, 0:2] - coords[start, 0:2]
        length = float(np.linalg.norm(edge))
        if length == 0.0:
            raise ValueError("Penta6 triangle edge has zero length.")
        tangents[index, :] = edge / length
        weights[index] = length
    return tangents, weights


def _weighted_left_inverse(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weighted = matrix * weights[:, np.newaxis]
    normal = matrix.T @ weighted
    return np.linalg.solve(normal, weighted.T)


def _penta6_shape_values_derivatives(
    xi: float, eta: float, zeta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    area = np.array([1.0 - xi - eta, xi, eta], dtype=float)
    darea_dxi = np.array([-1.0, 1.0, 0.0], dtype=float)
    darea_deta = np.array([-1.0, 0.0, 1.0], dtype=float)
    lower = 0.5 * (1.0 - zeta)
    upper = 0.5 * (1.0 + zeta)

    values = np.concatenate([area * lower, area * upper])
    dxi_values = np.concatenate([darea_dxi * lower, darea_dxi * upper])
    deta_values = np.concatenate([darea_deta * lower, darea_deta * upper])
    dzeta_values = np.concatenate([-0.5 * area, 0.5 * area])
    return values, dxi_values, deta_values, dzeta_values


def _jacobian_matrix(
    coords: np.ndarray, dxi: np.ndarray, deta: np.ndarray, dzeta: np.ndarray
) -> np.ndarray:
    return np.array([dxi @ coords, deta @ coords, dzeta @ coords], dtype=float)


def _penta6_b_matrix(dx: np.ndarray, dy: np.ndarray, dz: np.ndarray) -> np.ndarray:
    b = np.zeros((6, 18), dtype=float)
    for node_index in range(6):
        start = node_index * 3
        b[0, start] = dx[node_index]
        b[1, start + 1] = dy[node_index]
        b[2, start + 2] = dz[node_index]
        b[3, start] = dy[node_index]
        b[3, start + 1] = dx[node_index]
        b[4, start + 1] = dz[node_index]
        b[4, start + 2] = dy[node_index]
        b[5, start] = dz[node_index]
        b[5, start + 2] = dx[node_index]
    return b


def _penta6_bubble_matrix(
    xi: float, eta: float, zeta: float, jacobian: np.ndarray
) -> np.ndarray:
    det_j = float(np.linalg.det(jacobian))
    hidden = np.zeros((6, 3), dtype=float)
    hidden[0, 0] = (xi - 1.0 / 3.0) / det_j
    hidden[1, 1] = (eta - 1.0 / 3.0) / det_j
    hidden[2, 2] = zeta / det_j
    return hidden


def _condense_degenerate_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.shape != (24, 24):
        raise ValueError("Expected a 24x24 degenerate-hexa matrix.")
    node_map = np.array([0, 1, 2, 2, 3, 4, 5, 5], dtype=np.int64)
    transform = np.zeros((24, 18), dtype=float)
    for source_node, target_node in enumerate(node_map):
        source_start = source_node * 3
        target_start = target_node * 3
        transform[source_start : source_start + 3, target_start : target_start + 3] = (
            np.eye(3)
        )
    return transform.T @ matrix @ transform


def _element_dofs(node_rows: np.ndarray) -> np.ndarray:
    return np.repeat(node_rows, 3) * 3 + np.tile(
        np.arange(3, dtype=np.int64), node_rows.size
    )
