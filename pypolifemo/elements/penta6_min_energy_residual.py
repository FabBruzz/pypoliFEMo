from __future__ import annotations

# ruff: noqa: N999

"""CPENTA6 minimum-energy residual rank-completion formulation.

This module keeps the promoted CPENTA6 formulation unchanged:

    standard 6-node wedge displacement interpolation
    + rectangular-side-face transverse/axial shear projection
    + condensed direct-normal EAS modes

and adds only the one side-face shear residual deliberately omitted by the
rectangular-face projection.  The default added stiffness is not controlled by a
fitted penalty coefficient.  Its metric is obtained from a minimum-energy
lifting of the omitted residual measurement into a D-orthogonal wedge
transverse-shear strain space.

This is the production PENTA6 stiffness path selected by ``penta6.py``.
"""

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
from .penta6_EAS import (
    _assemble_condensed_eas_stiffness,
    _integration_points,
    _local_axes_for_penta6,
    _normalize,
    _penta6_b_and_det,
    _penta6_shape_values_derivatives,
    _rectangular_face_project_axial_shear,
)
from .penta6_plain import Penta6Result, _condense_degenerate_matrix


_RCOND = 1.0e-12
_STABILIZATION_MODE = "min_energy_physical_linear"


def penta6_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
) -> Penta6Result:
    """Return mass and stiffness for the rank-complete CPENTA6."""
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (6, 3):
        raise ValueError("coords must have shape (6, 3).")

    D = elasticity_matrix(young, poisson)
    K = rect_face_sri_eas_rank_complete_stiffness(D, coords, _STABILIZATION_MODE)

    # Keep mass and recovery data identical to the existing implementation.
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


def rect_face_sri_eas_rank_complete_stiffness(
    D: np.ndarray, coords: np.ndarray, mode: str = "min_energy_physical_linear"
) -> np.ndarray:
    """Promoted rectangular-face SRI+EAS plus residual shear rank completion.

    Parameters
    ----------
    D
        6x6 material matrix in the local Cartesian strain ordering used by the
        existing penta6 implementation.
    coords
        6x3 global CPENTA6 nodal coordinates.
    mode
        ``"none"`` returns the promoted production candidate.  ``"simple_face"``
        is the previous physically scaled mean-square residual.  The default
        ``"min_energy_physical_linear"`` uses a minimum-energy D-orthogonal
        lifting of the omitted side-face residual into a local physical-linear
        transverse-shear strain space.  ``"min_energy_natural_linear"`` is the
        same construction using centered natural triangular coordinates.
    """
    local_coords, axes = _local_axes_for_penta6(np.asarray(coords, dtype=float))
    points = _integration_points(local_coords)
    Bhat = _rectangular_face_project_axial_shear(local_coords, points)
    K_base_local = _assemble_condensed_eas_stiffness(Bhat, points, D)

    if mode == "none":
        K_add_local = np.zeros_like(K_base_local)
    elif mode == "simple_face":
        K_add_local = _side_face_simple_residual_stiffness(D, local_coords, points)
    elif mode == "min_energy_natural_linear":
        K_add_local = _side_face_min_energy_residual_stiffness_natural_linear(
            D, local_coords, points
        )
    elif mode == "min_energy_physical_linear":
        K_add_local = _side_face_min_energy_residual_stiffness_physical_linear(
            D, local_coords, points
        )
    else:
        raise ValueError(f"Unknown CPENTA6 rank-completion mode {mode!r}.")

    K_local = _sym(K_base_local + K_add_local)
    displacement_rotation = _block_diag(axes, 6)
    return displacement_rotation.T @ K_local @ displacement_rotation


def added_residual_stiffness(D: np.ndarray, coords: np.ndarray, mode: str = "min_energy_physical_linear") -> np.ndarray:
    """Return only the scratch residual stiffness in global coordinates."""
    local_coords, axes = _local_axes_for_penta6(np.asarray(coords, dtype=float))
    points = _integration_points(local_coords)
    if mode == "none":
        K_local = np.zeros((18, 18), dtype=float)
    elif mode == "simple_face":
        K_local = _side_face_simple_residual_stiffness(D, local_coords, points)
    elif mode == "min_energy_natural_linear":
        K_local = _side_face_min_energy_residual_stiffness_natural_linear(
            D, local_coords, points
        )
    elif mode == "min_energy_physical_linear":
        K_local = _side_face_min_energy_residual_stiffness_physical_linear(
            D, local_coords, points
        )
    else:
        raise ValueError(f"Unknown residual stiffness mode {mode!r}.")
    displacement_rotation = _block_diag(axes, 6)
    return displacement_rotation.T @ K_local @ displacement_rotation


def _side_faces() -> tuple[tuple[tuple[float, float], tuple[int, int]], ...]:
    # Midpoints and in-plane triangle edge node pairs for the three rectangular
    # side faces.  This ordering is identical to the promoted projection.
    return (
        ((0.5, 0.5), (1, 2)),
        ((0.0, 0.5), (2, 0)),
        ((0.5, 0.0), (0, 1)),
    )


def _side_face_measurement_operators(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``P, Q, W`` for side-face shear measurements.

    ``P d`` are the three scalar side-face measurements of compatible shear,
    each defined as the two-point average through the axial coordinate of
    ``q_x gamma_xz + q_y gamma_yz`` at the side-face midpoint.

    ``Q g`` is the same measurement for a constant transverse-shear vector
    ``g = [gamma_xz, gamma_yz]``.
    """
    P = np.zeros((3, 18), dtype=float)
    Q = np.zeros((3, 2), dtype=float)

    for face_index, ((xi_mid, eta_mid), (start, end)) in enumerate(_side_faces()):
        edge_xy = coords[end, :2] - coords[start, :2]
        q = _normalize(edge_xy, f"side-face {face_index + 1} in-plane tangent")
        Q[face_index, :] = q

        row = np.zeros(18, dtype=float)
        for zeta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
            B_face, _ = _penta6_b_and_det(coords, xi_mid, eta_mid, zeta)
            # Existing strain row convention: B[4] = gamma_yz, B[5] = gamma_xz.
            row += 0.5 * (q[0] * B_face[5, :] + q[1] * B_face[4, :])
        P[face_index, :] = row

    W = np.eye(3, dtype=float) / 3.0
    return P, Q, W


def _side_face_residual_projector(Q: np.ndarray, W: np.ndarray) -> np.ndarray:
    """W-orthogonal residual projector relative to constant shear traces."""
    normal = Q.T @ W @ Q
    return np.eye(3) - Q @ np.linalg.solve(normal, Q.T @ W)


def _side_face_simple_residual_stiffness(
    D: np.ndarray, coords: np.ndarray, points: list
) -> np.ndarray:
    """Physically scaled mean-square side-face residual metric.

    This is retained as a diagnostic baseline.  It has no fitted coefficient, but
    the minimum-energy modes below are the preferred candidate because their
    residual metric is derived from a shear-strain lifting problem.
    """
    P, Q, W = _side_face_measurement_operators(coords)
    R = _side_face_residual_projector(Q, W)
    volume = sum(point.weight * point.det_j for point in points)
    D_s = D[np.ix_([5, 4], [5, 4])]  # [gamma_xz, gamma_yz]
    G_eff = float(np.trace(D_s) / 2.0)
    return _sym(volume * G_eff * (R @ P).T @ W @ (R @ P))


def _side_face_min_energy_residual_stiffness_natural_linear(
    D: np.ndarray, coords: np.ndarray, points: list
) -> np.ndarray:
    return _side_face_min_energy_residual_stiffness(
        D,
        coords,
        points,
        raw_basis=lambda _coords, xi, eta, zeta: _raw_natural_linear_shear_basis(
            xi, eta, zeta
        ),
        n_modes=4,
    )


def _side_face_min_energy_residual_stiffness_physical_linear(
    D: np.ndarray, coords: np.ndarray, points: list
) -> np.ndarray:
    return _side_face_min_energy_residual_stiffness(
        D,
        coords,
        points,
        raw_basis=_raw_physical_linear_shear_basis,
        n_modes=4,
    )


def _side_face_min_energy_residual_stiffness(
    D: np.ndarray,
    coords: np.ndarray,
    points: list,
    *,
    raw_basis,
    n_modes: int,
) -> np.ndarray:
    """Minimum-energy metric for the omitted side-face residual.

    Let H be the selected transverse-shear strain basis after D-orthogonal
    removal of constant shear, M = int H^T D_s H dV, and L the side-face
    measurement of H.  For a residual measurement p_res, the minimum energy is

        p_res^T (L M^+ L^T)^+ p_res.

    The returned element stiffness is therefore P^T R^T S R P, where
    S = (L M^+ L^T)^+ and R is the exact residual projector of the existing
    rectangular-face shear projection.
    """
    P, Q, W = _side_face_measurement_operators(coords)
    R = _side_face_residual_projector(Q, W)
    D_s = D[np.ix_([5, 4], [5, 4])]  # shear vector order: [gamma_xz, gamma_yz]

    const_coeff = _constant_shear_projection_coefficients(
        D_s, coords, points, raw_basis, n_modes
    )
    M = _shear_basis_energy_matrix(D_s, coords, points, raw_basis, const_coeff)
    L = _shear_basis_side_face_measurements(coords, raw_basis, const_coeff)

    compliance = _sym(L @ np.linalg.pinv(M, rcond=_RCOND) @ L.T)
    metric = _sym(np.linalg.pinv(compliance, rcond=_RCOND))
    return _sym((R @ P).T @ metric @ (R @ P))


def _raw_natural_linear_shear_basis(xi: float, eta: float, zeta: float) -> np.ndarray:
    """2 x 4 basis using centered natural triangular coordinates."""
    del zeta
    phi = np.array([xi - 1.0 / 3.0, eta - 1.0 / 3.0], dtype=float)
    H = np.zeros((2, 4), dtype=float)
    H[0, :2] = phi
    H[1, 2:] = phi
    return H


def _physical_point(coords: np.ndarray, xi: float, eta: float, zeta: float) -> np.ndarray:
    values, _, _, _ = _penta6_shape_values_derivatives(xi, eta, zeta)
    return values @ coords


def _raw_physical_linear_shear_basis(
    coords: np.ndarray, xi: float, eta: float, zeta: float
) -> np.ndarray:
    """2 x 4 basis using local physical in-plane coordinates.

    The centroid subtraction is only for conditioning.  The exact constant part
    of each mode is removed by D-orthogonal projection before computing M and L.
    """
    x = _physical_point(coords, xi, eta, zeta) - coords.mean(axis=0)
    phi = np.array([x[0], x[1]], dtype=float)
    H = np.zeros((2, 4), dtype=float)
    H[0, :2] = phi
    H[1, 2:] = phi
    return H


def _constant_shear_projection_coefficients(
    D_s: np.ndarray,
    coords: np.ndarray,
    points: list,
    raw_basis,
    n_modes: int,
) -> np.ndarray:
    """Constant vector subtracted from each raw mode for D-orthogonality."""
    CMC = np.zeros((2, 2), dtype=float)
    CMH = np.zeros((2, n_modes), dtype=float)
    C = np.eye(2, dtype=float)

    for point in points:
        H = raw_basis(coords, point.xi, point.eta, point.zeta)
        weight = point.weight * point.det_j
        CMC += C.T @ D_s @ C * weight
        CMH += C.T @ D_s @ H * weight

    return np.linalg.solve(CMC, CMH)  # shape 2 x n_modes


def _orthogonal_shear_basis(
    coords: np.ndarray,
    xi: float,
    eta: float,
    zeta: float,
    raw_basis,
    const_coeff: np.ndarray,
) -> np.ndarray:
    return raw_basis(coords, xi, eta, zeta) - const_coeff


def _shear_basis_energy_matrix(
    D_s: np.ndarray,
    coords: np.ndarray,
    points: list,
    raw_basis,
    const_coeff: np.ndarray,
) -> np.ndarray:
    n_modes = const_coeff.shape[1]
    M = np.zeros((n_modes, n_modes), dtype=float)
    for point in points:
        H = _orthogonal_shear_basis(
            coords, point.xi, point.eta, point.zeta, raw_basis, const_coeff
        )
        M += H.T @ D_s @ H * point.weight * point.det_j
    return _sym(M)


def _shear_basis_side_face_measurements(
    coords: np.ndarray,
    raw_basis,
    const_coeff: np.ndarray,
) -> np.ndarray:
    n_modes = const_coeff.shape[1]
    L = np.zeros((3, n_modes), dtype=float)
    for face_index, ((xi_mid, eta_mid), (start, end)) in enumerate(_side_faces()):
        edge_xy = coords[end, :2] - coords[start, :2]
        q = _normalize(edge_xy, f"side-face {face_index + 1} in-plane tangent")
        row = np.zeros(n_modes, dtype=float)
        for zeta in (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)):
            H = _orthogonal_shear_basis(coords, xi_mid, eta_mid, zeta, raw_basis, const_coeff)
            row += 0.5 * (q @ H)
        L[face_index, :] = row
    return L


def _sym(A: np.ndarray) -> np.ndarray:
    return 0.5 * (A + A.T)


def stabilization_mode() -> str:
    return _STABILIZATION_MODE
