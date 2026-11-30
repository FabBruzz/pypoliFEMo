from __future__ import annotations

import numpy as np

from ..shape_functions.hexa import Hexa8ShapeFunctions
from ..shape_functions.hexa20 import Hexa20ShapeFunctions
from ..shape_functions.penta15 import Penta15ShapeFunctions
from .hexa20 import _jacobian_matrix as _jacobian_matrix20
from .hexa8 import _jacobian_matrix as _jacobian_matrix8
from .penta6 import _condense_degenerate_matrix
from .penta6_min_energy_residual import _penta6_shape_values_derivatives
from .penta15 import _jacobian_matrix as _jacobian_matrix15


def hexa8_rotordynamic_matrices(
    density: float, coords: np.ndarray, shape: Hexa8ShapeFunctions
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _hexa_rotordynamic_matrices(
        density,
        coords,
        shape.n[:, 0, 0:8],
        shape.Ns,
        shape.Nt,
        shape.Nu,
        np.ones(8, dtype=float),
        _jacobian_matrix8,
    )


def hexa20_rotordynamic_matrices(
    density: float, coords: np.ndarray, shape: Hexa20ShapeFunctions
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _hexa_rotordynamic_matrices(
        density,
        coords,
        shape.n27[:, 0, 0:20],
        shape.Ns27,
        shape.Nt27,
        shape.Nu27,
        shape.weights27,
        _jacobian_matrix20,
    )


def penta6_rotordynamic_matrices(
    density: float, coords: np.ndarray, shape: Hexa8ShapeFunctions
) -> tuple[np.ndarray, np.ndarray]:
    degenerate_coords = np.vstack(
        [coords[0:3, :], coords[2, :], coords[3:6, :], coords[5, :]]
    )
    G8, C8 = hexa8_rotordynamic_matrices(density, degenerate_coords, shape)
    return _condense_degenerate_matrix(G8), _condense_degenerate_matrix(C8)


def penta15_rotordynamic_matrices(
    density: float,
    coords: np.ndarray,
    _hexa_shape: Hexa20ShapeFunctions,
    penta_shape: Penta15ShapeFunctions,
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _hexa_rotordynamic_matrices(
        density,
        coords,
        penta_shape.values21,
        penta_shape.Ns21,
        penta_shape.Nt21,
        penta_shape.Nu21,
        penta_shape.weights21,
        _jacobian_matrix15,
    )


def hexa8_centrifugal_matrices(
    density: float, coords: np.ndarray, shape: Hexa8ShapeFunctions, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _centrifugal_matrices(
        density,
        coords,
        shape.n[:, 0, 0:8],
        shape.Ns,
        shape.Nt,
        shape.Nu,
        np.ones(8, dtype=float),
        _jacobian_matrix8,
        omega,
    )


def hexa20_centrifugal_matrices(
    density: float, coords: np.ndarray, shape: Hexa20ShapeFunctions, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _centrifugal_matrices(
        density,
        coords,
        shape.n27[:, 0, 0:20],
        shape.Ns27,
        shape.Nt27,
        shape.Nu27,
        shape.weights27,
        _jacobian_matrix20,
        omega,
    )


def penta6_centrifugal_matrices(
    density: float, coords: np.ndarray, omega: float
) -> tuple[np.ndarray, np.ndarray]:
    values, dxi, deta, dzeta, weights = _penta6_quadrature_tables()
    return _centrifugal_matrices(
        density,
        np.asarray(coords, dtype=float),
        values,
        dxi,
        deta,
        dzeta,
        weights,
        _penta6_jacobian_matrix,
        omega,
    )


def penta15_centrifugal_matrices(
    density: float,
    coords: np.ndarray,
    shape: Penta15ShapeFunctions,
    omega: float,
) -> tuple[np.ndarray, np.ndarray]:
    coords = np.asarray(coords, dtype=float)
    return _centrifugal_matrices(
        density,
        coords,
        shape.values21,
        shape.Ns21,
        shape.Nt21,
        shape.Nu21,
        shape.weights21,
        _jacobian_matrix15,
        omega,
    )


def hexa8_stress_stiffness(
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
    D: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    return _stress_stiffness(
        np.asarray(coords, dtype=float),
        shape.Ns,
        shape.Nt,
        shape.Nu,
        np.ones(8, dtype=float),
        _jacobian_matrix8,
        D,
        displacement,
    )


def hexa20_stress_stiffness(
    coords: np.ndarray,
    shape: Hexa20ShapeFunctions,
    D: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    return _stress_stiffness(
        np.asarray(coords, dtype=float),
        shape.Ns27,
        shape.Nt27,
        shape.Nu27,
        shape.weights27,
        _jacobian_matrix20,
        D,
        displacement,
    )


def penta6_stress_stiffness(
    coords: np.ndarray, D: np.ndarray, displacement: np.ndarray
) -> np.ndarray:
    _, dxi, deta, dzeta, weights = _penta6_quadrature_tables()
    return _stress_stiffness(
        np.asarray(coords, dtype=float),
        dxi,
        deta,
        dzeta,
        weights,
        _penta6_jacobian_matrix,
        D,
        displacement,
    )


def penta15_stress_stiffness(
    coords: np.ndarray,
    shape: Penta15ShapeFunctions,
    D: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    return _stress_stiffness(
        np.asarray(coords, dtype=float),
        shape.Ns21,
        shape.Nt21,
        shape.Nu21,
        shape.weights21,
        _jacobian_matrix15,
        D,
        displacement,
    )


def _hexa_rotordynamic_matrices(
    density: float,
    coords: np.ndarray,
    shape_values: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    weights: np.ndarray,
    jacobian_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    node_count = coords.shape[0]
    dof_count = node_count * 3
    raw_G = np.zeros((dof_count, dof_count), dtype=float)
    C = np.zeros((dof_count, dof_count), dtype=float)

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    omega_coriolis = 2.0 * np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=float,
    )

    for gp_index, values in enumerate(shape_values):
        jacobian = jacobian_matrix(
            x, y, z, dxi[gp_index], deta[gp_index], dzeta[gp_index]
        )
        det_j = float(np.linalg.det(jacobian))
        derivatives_xyz = np.linalg.solve(
            jacobian, np.vstack([dxi[gp_index], deta[gp_index], dzeta[gp_index]])
        )
        dN_dz = derivatives_xyz[2, :]
        weighted_density = density * det_j * weights[gp_index]
        x_gp = float(values @ x)
        y_gp = float(values @ y)

        Nmat = _node_major_shape_matrix(values)
        C += weighted_density * (Nmat.T @ omega_coriolis @ Nmat)

        for row_node in range(node_count):
            row_x = row_node * 3
            row_y = row_x + 1
            dz_row = dN_dz[row_node]
            for col_node in range(node_count):
                col_z = col_node * 3 + 2
                raw_G[row_x, col_z] += (
                    -weighted_density * dz_row * values[col_node] * y_gp
                )
                raw_G[row_y, col_z] += (
                    weighted_density * dz_row * values[col_node] * x_gp
                )

    return raw_G - raw_G.T, C


def _centrifugal_matrices(
    density: float,
    coords: np.ndarray,
    shape_values: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    weights: np.ndarray,
    jacobian_matrix,
    omega: float,
) -> tuple[np.ndarray, np.ndarray]:
    node_count = coords.shape[0]
    dof_count = node_count * 3
    force = np.zeros(dof_count, dtype=float)
    stiffness = np.zeros((dof_count, dof_count), dtype=float)
    projector = np.diag([omega * omega, omega * omega, 0.0])
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index, values in enumerate(shape_values):
        jacobian = jacobian_matrix(
            x, y, z, dxi[gp_index], deta[gp_index], dzeta[gp_index]
        )
        det_j = float(np.linalg.det(jacobian))
        weight = density * det_j * weights[gp_index]
        radius = values @ coords
        Nmat = _node_major_shape_matrix(values)
        force += weight * (Nmat.T @ (projector @ radius))
        stiffness += weight * (Nmat.T @ projector @ Nmat)

    return force, 0.5 * (stiffness + stiffness.T)


def _stress_stiffness(
    coords: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    weights: np.ndarray,
    jacobian_matrix,
    D: np.ndarray,
    displacement: np.ndarray,
) -> np.ndarray:
    node_count = coords.shape[0]
    stiffness = np.zeros((node_count * 3, node_count * 3), dtype=float)
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index in range(dxi.shape[0]):
        jacobian = jacobian_matrix(
            x, y, z, dxi[gp_index], deta[gp_index], dzeta[gp_index]
        )
        det_j = float(np.linalg.det(jacobian))
        derivatives = np.linalg.solve(
            jacobian, np.vstack([dxi[gp_index], deta[gp_index], dzeta[gp_index]])
        )
        B = _strain_displacement_matrix(derivatives)
        stress = D @ B @ displacement
        stiffness += (
            _nastran_differential_stiffness_integrand(derivatives, stress)
            * det_j
            * weights[gp_index]
        )

    return 0.5 * (stiffness + stiffness.T)


def stress_stiffness_from_gauss_stresses(
    coords: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    weights: np.ndarray,
    jacobian_matrix,
    stresses: np.ndarray,
) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    stresses = np.asarray(stresses, dtype=float)
    if stresses.shape != (dxi.shape[0], 6):
        raise ValueError(f"stresses must have shape ({dxi.shape[0]}, 6).")

    stiffness = np.zeros((coords.shape[0] * 3, coords.shape[0] * 3), dtype=float)
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]
    for gp_index in range(dxi.shape[0]):
        jacobian = jacobian_matrix(
            x, y, z, dxi[gp_index], deta[gp_index], dzeta[gp_index]
        )
        det_j = float(np.linalg.det(jacobian))
        derivatives = np.linalg.solve(
            jacobian, np.vstack([dxi[gp_index], deta[gp_index], dzeta[gp_index]])
        )
        stiffness += (
            _nastran_differential_stiffness_integrand(derivatives, stresses[gp_index])
            * det_j
            * weights[gp_index]
        )
    return 0.5 * (stiffness + stiffness.T)


def hexa8_stress_stiffness_from_gauss_stresses(
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
    stresses: np.ndarray,
) -> np.ndarray:
    return stress_stiffness_from_gauss_stresses(
        np.asarray(coords, dtype=float),
        shape.Ns,
        shape.Nt,
        shape.Nu,
        np.ones(8, dtype=float),
        _jacobian_matrix8,
        stresses,
    )


def hexa20_stress_stiffness_from_gauss_stresses(
    coords: np.ndarray,
    shape: Hexa20ShapeFunctions,
    stresses: np.ndarray,
) -> np.ndarray:
    """Assemble Hexa20 differential stiffness from its 27 Gauss stresses."""
    return stress_stiffness_from_gauss_stresses(
        np.asarray(coords, dtype=float),
        shape.Ns27,
        shape.Nt27,
        shape.Nu27,
        shape.weights27,
        _jacobian_matrix20,
        stresses,
    )


def penta6_stress_stiffness_from_gauss_stresses(
    coords: np.ndarray, stresses: np.ndarray
) -> np.ndarray:
    """Assemble CPENTA6 differential stiffness from its native six-point rule."""
    _, dxi, deta, dzeta, weights = _penta6_quadrature_tables()
    return stress_stiffness_from_gauss_stresses(
        np.asarray(coords, dtype=float),
        dxi,
        deta,
        dzeta,
        weights,
        _penta6_jacobian_matrix,
        stresses,
    )


def penta15_stress_stiffness_from_gauss_stresses(
    coords: np.ndarray,
    shape: Penta15ShapeFunctions,
    stresses: np.ndarray,
) -> np.ndarray:
    """Assemble CPENTA15 differential stiffness from its native 21-point rule."""
    return stress_stiffness_from_gauss_stresses(
        np.asarray(coords, dtype=float),
        shape.Ns21,
        shape.Nt21,
        shape.Nu21,
        shape.weights21,
        _jacobian_matrix15,
        stresses,
    )


def _nastran_differential_stiffness_integrand(
    derivatives: np.ndarray, stress: np.ndarray
) -> np.ndarray:
    sx, sy, sz, txy, tyz, txz = np.asarray(stress, dtype=float)
    stress_matrix = np.array(
        [
            [(sy + sz) / 4.0, -txy / 4.0, -txz / 4.0],
            [-txy / 4.0, (sx + sz) / 4.0, -tyz / 4.0],
            [-txz / 4.0, -tyz / 4.0, (sx + sy) / 4.0],
        ],
        dtype=float,
    )
    cbar = np.zeros((3, derivatives.shape[1] * 3), dtype=float)
    nx = derivatives[0, :]
    ny = derivatives[1, :]
    nz = derivatives[2, :]
    cbar[0, 1::3] = -nz
    cbar[0, 2::3] = ny
    cbar[1, 0::3] = nz
    cbar[1, 2::3] = -nx
    cbar[2, 0::3] = -ny
    cbar[2, 1::3] = nx
    return cbar.T @ stress_matrix @ cbar


def _strain_displacement_matrix(derivatives: np.ndarray) -> np.ndarray:
    node_count = derivatives.shape[1]
    matrix = np.zeros((6, node_count * 3), dtype=float)
    for node_index in range(node_count):
        start = node_index * 3
        dx = derivatives[0, node_index]
        dy = derivatives[1, node_index]
        dz = derivatives[2, node_index]
        matrix[0, start] = dx
        matrix[1, start + 1] = dy
        matrix[2, start + 2] = dz
        matrix[3, start] = dy
        matrix[3, start + 1] = dx
        matrix[4, start + 1] = dz
        matrix[4, start + 2] = dy
        matrix[5, start] = dz
        matrix[5, start + 2] = dx
    return matrix


def _penta6_quadrature_tables() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    triangle_points = (
        (1.0 / 6.0, 1.0 / 6.0),
        (2.0 / 3.0, 1.0 / 6.0),
        (1.0 / 6.0, 2.0 / 3.0),
    )
    zeta_points = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    values = []
    dxi = []
    deta = []
    dzeta = []
    for zeta in zeta_points:
        for xi, eta in triangle_points:
            n, ns, nt, nu = _penta6_shape_values_derivatives(xi, eta, zeta)
            values.append(n)
            dxi.append(ns)
            deta.append(nt)
            dzeta.append(nu)
    return (
        np.asarray(values, dtype=float),
        np.asarray(dxi, dtype=float),
        np.asarray(deta, dtype=float),
        np.asarray(dzeta, dtype=float),
        np.full(6, 1.0 / 6.0, dtype=float),
    )


def _penta6_jacobian_matrix(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
) -> np.ndarray:
    coords = np.column_stack([x, y, z])
    return np.array([dxi @ coords, deta @ coords, dzeta @ coords], dtype=float)


def _node_major_shape_matrix(values: np.ndarray) -> np.ndarray:
    matrix = np.zeros((3, values.size * 3), dtype=float)
    for node_index, value in enumerate(values):
        start = node_index * 3
        matrix[:, start : start + 3] = value * np.eye(3)
    return matrix
