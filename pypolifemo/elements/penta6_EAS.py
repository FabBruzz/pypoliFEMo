from __future__ import annotations

# ruff: noqa: N999

import dataclasses

import numpy as np

from ..shape_functions.hexa import Hexa8ShapeFunctions
from .hexa8 import (
    _b_matrix,
    _block_diag,
    _kbrick,
    _mass_matrix,
    _reorder_dof,
    elasticity_matrix,
)
from .penta6_plain import Penta6Result, _condense_degenerate_matrix


def penta6_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
) -> Penta6Result:
    """
    Compute first-order Penta6 stiffness and mass matrices.

    Stiffness uses the promoted rectangular-side-face axial reduced-shear
    projection with condensed direct-normal EAS modes. The side-face projection
    uses equal weights only; the prototype's fitted face-weight diagnostic is
    deliberately not part of the production element. Mass and recovery data
    remain on the legacy degenerate-hexa path used by the Python port.
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (6, 3):
        raise ValueError("coords must have shape (6, 3).")

    D = elasticity_matrix(young, poisson)
    K = _rect_face_sri_eas_stiffness(D, coords)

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


def _rect_face_sri_eas_stiffness(D: np.ndarray, coords: np.ndarray) -> np.ndarray:
    local_coords, axes = _local_axes_for_penta6(coords)
    points = _integration_points(local_coords)
    Bhat = _rectangular_face_project_axial_shear(local_coords, points)
    K_local = _assemble_condensed_eas_stiffness(Bhat, points, D)
    displacement_rotation = _block_diag(axes, 6)
    return displacement_rotation.T @ K_local @ displacement_rotation


def _normalize(vec: np.ndarray, what: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError(f"Degenerate vector while computing {what}.")
    return vec / norm


def _local_axes_for_penta6(coords_global: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bottom_centroid = coords_global[:3].mean(axis=0)
    top_centroid = coords_global[3:].mean(axis=0)
    e3 = _normalize(top_centroid - bottom_centroid, "penta axial direction")

    e1 = None
    trial_edges = (
        coords_global[1] - coords_global[0],
        coords_global[2] - coords_global[0],
    )
    for edge in trial_edges:
        projected = edge - np.dot(edge, e3) * e3
        if np.linalg.norm(projected) > 1.0e-14:
            e1 = _normalize(projected, "penta transverse e1")
            break
    if e1 is None:
        raise ValueError("Could not build transverse local axis e1.")

    e2 = _normalize(np.cross(e3, e1), "penta transverse e2")
    axes = np.vstack([e1, e2, e3])
    coords_local = (coords_global - bottom_centroid) @ axes.T
    return coords_local, axes


@dataclasses.dataclass
class _Penta6IntegrationPoint:
    xi: float
    eta: float
    zeta: float
    weight: float
    det_j: float
    B: np.ndarray


def _integration_points(coords: np.ndarray) -> list[_Penta6IntegrationPoint]:
    triangle_points = (
        (1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0),
    )
    zeta_points = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    points: list[_Penta6IntegrationPoint] = []

    for zeta in zeta_points:
        for xi, eta in triangle_points:
            B, det_j = _penta6_b_and_det(coords, xi, eta, zeta)
            points.append(
                _Penta6IntegrationPoint(
                    xi=xi,
                    eta=eta,
                    zeta=zeta,
                    weight=1.0 / 6.0,
                    det_j=det_j,
                    B=B,
                )
            )
    return points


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


def _penta6_b_and_det(
    coords: np.ndarray, xi: float, eta: float, zeta: float
) -> tuple[np.ndarray, float]:
    _, dxi, deta, dzeta = _penta6_shape_values_derivatives(xi, eta, zeta)
    jacobian = _jacobian_matrix(coords, dxi, deta, dzeta)
    det_j = float(np.linalg.det(jacobian))
    if det_j <= 0.0:
        raise ValueError(
            f"Non-positive detJ={det_j:g} at xi={xi:g}, eta={eta:g}, zeta={zeta:g}."
        )
    derivatives = np.linalg.solve(jacobian, np.vstack([dxi, deta, dzeta]))
    return (
        _penta6_b_matrix(derivatives[0, :], derivatives[1, :], derivatives[2, :]),
        det_j,
    )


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


def _rectangular_face_project_axial_shear(
    coords: np.ndarray, points: list[_Penta6IntegrationPoint]
) -> list[np.ndarray]:
    Bhat = [point.B.copy() for point in points]
    faces = (
        ((0.5, 0.5), (1, 2)),
        ((0.0, 0.5), (2, 0)),
        ((0.5, 0.0), (0, 1)),
    )

    normal_matrix = np.zeros((2, 2), dtype=float)
    rhs = np.zeros((2, 18), dtype=float)

    for face_index, ((xi_mid, eta_mid), (start, end)) in enumerate(faces):
        edge_xy = coords[end, :2] - coords[start, :2]
        q = _normalize(edge_xy, f"side-face {face_index + 1} in-plane edge tangent")

        projected_row = np.zeros(18, dtype=float)
        for zeta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
            B_face, _ = _penta6_b_and_det(coords, xi_mid, eta_mid, zeta)
            projected_row += 0.5 * (q[0] * B_face[5, :] + q[1] * B_face[4, :])

        normal_matrix += np.outer(q, q)
        rhs += q[:, np.newaxis] * projected_row[np.newaxis, :]

    Gbar = np.linalg.solve(normal_matrix, rhs)
    for B in Bhat:
        B[5, :] = Gbar[0, :]
        B[4, :] = Gbar[1, :]
    return Bhat


def _direct_normal_eas_matrix(point: _Penta6IntegrationPoint) -> np.ndarray:
    M = np.zeros((6, 3), dtype=float)
    inv_j = 1.0 / point.det_j
    M[0, 0] = (point.xi - 1.0 / 3.0) * inv_j
    M[1, 1] = (point.eta - 1.0 / 3.0) * inv_j
    M[2, 2] = point.zeta * inv_j
    return M


def _assemble_condensed_eas_stiffness(
    B_list: list[np.ndarray], points: list[_Penta6IntegrationPoint], D: np.ndarray
) -> np.ndarray:
    Kuu = np.zeros((18, 18), dtype=float)
    Kua = np.zeros((18, 3), dtype=float)
    Kaa = np.zeros((3, 3), dtype=float)

    for B, point in zip(B_list, points, strict=True):
        M = _direct_normal_eas_matrix(point)
        weight = point.weight * point.det_j
        Kuu += B.T @ D @ B * weight
        Kua += B.T @ D @ M * weight
        Kaa += M.T @ D @ M * weight

    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    return 0.5 * (K + K.T)
