from __future__ import annotations

import numpy as np

from pypolifemo import assemble
from pypolifemo.elements.hexa8 import _jacobian_matrix
from pypolifemo.elements.rotordynamics import hexa8_rotordynamic_matrices
from pypolifemo.shape_functions.hexa import HEXA8_SHAPE_FUNCTIONS, _shape_values


def test_hexa8_rotordynamic_assembly_returns_skew_matrices():
    nodes = np.array(
        [
            [1, 1.0, 0.0, 0.0],
            [2, 2.0, 0.0, 0.0],
            [3, 2.0, 1.0, 0.0],
            [4, 1.0, 1.0, 0.0],
            [5, 1.0, 0.0, 1.0],
            [6, 2.0, 0.0, 1.0],
            [7, 2.0, 1.0, 1.0],
            [8, 1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=int)

    result = assemble(
        nodes,
        elements,
        np.array([200000.0]),
        np.array([0.3]),
        np.array([7.85e-9]),
        gyro=True,
    )

    assert result.G is not None
    assert result.C is not None
    G = result.G.toarray()
    C = result.C.toarray()
    assert G.shape == (24, 24)
    assert C.shape == (24, 24)
    np.testing.assert_allclose(G + G.T, 0.0, atol=1e-24)
    np.testing.assert_allclose(C + C.T, 0.0, atol=1e-24)
    assert np.linalg.norm(G) > 0.0
    assert np.linalg.norm(C) > 0.0


def test_default_assembly_does_not_allocate_rotordynamic_matrices():
    nodes = np.array(
        [
            [1, 0.0, 0.0, 0.0],
            [2, 1.0, 0.0, 0.0],
            [3, 1.0, 1.0, 0.0],
            [4, 0.0, 1.0, 0.0],
            [5, 0.0, 0.0, 1.0],
            [6, 1.0, 0.0, 1.0],
            [7, 1.0, 1.0, 1.0],
            [8, 0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=int)

    result = assemble(
        nodes,
        elements,
        np.array([200000.0]),
        np.array([0.3]),
        np.array([7.85e-9]),
    )

    assert result.G is None
    assert result.C is None


def test_hexa8_gyro_uses_quadrature_point_coordinates_not_legacy_pair_average():
    coords = np.array(
        [
            [0.2, -0.1, 0.0],
            [1.4, 0.0, 0.1],
            [1.2, 1.1, -0.2],
            [-0.1, 0.8, 0.2],
            [0.0, 0.1, 1.3],
            [1.1, -0.2, 1.0],
            [1.3, 0.9, 1.4],
            [0.1, 1.2, 0.8],
        ],
        dtype=float,
    )

    G, C = hexa8_rotordynamic_matrices(7.85e-9, coords, HEXA8_SHAPE_FUNCTIONS)
    legacy_G, legacy_C = _legacy_hexa8_rotordynamic_matrices(
        7.85e-9, coords, HEXA8_SHAPE_FUNCTIONS
    )

    np.testing.assert_allclose(G + G.T, 0.0, atol=1e-24)
    np.testing.assert_allclose(C, legacy_C, rtol=0.0, atol=1e-24)
    assert np.linalg.norm(G - legacy_G) > 1e-12 * np.linalg.norm(legacy_G)


def _legacy_hexa8_rotordynamic_matrices(density, coords, shape):
    sample_points = 0.5 * np.array(
        [
            [-1.0, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    sample_coords = (
        np.vstack([_shape_values(*point) for point in sample_points]) @ coords
    )
    x_average = 0.5 * (sample_coords[:, 0, None] + sample_coords[:, 0])
    y_average = 0.5 * (sample_coords[:, 1, None] + sample_coords[:, 1])

    raw_G = np.zeros((24, 24), dtype=float)
    C = np.zeros((24, 24), dtype=float)
    omega_coriolis = 2.0 * np.array(
        [[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=float,
    )
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index, values in enumerate(shape.n[:, 0, 0:8]):
        jacobian = _jacobian_matrix(
            x, y, z, shape.Ns[gp_index], shape.Nt[gp_index], shape.Nu[gp_index]
        )
        det_j = float(np.linalg.det(jacobian))
        derivatives_xyz = np.linalg.solve(
            jacobian,
            np.vstack([shape.Ns[gp_index], shape.Nt[gp_index], shape.Nu[gp_index]]),
        )
        dN_dz = derivatives_xyz[2, :]
        weighted_density = density * det_j
        Nmat = _node_major_shape_matrix(values)
        C += weighted_density * (Nmat.T @ omega_coriolis @ Nmat)

        for row_node in range(8):
            row_x = row_node * 3
            row_y = row_x + 1
            dz_row = dN_dz[row_node]
            for col_node in range(8):
                col_z = col_node * 3 + 2
                raw_G[row_x, col_z] += (
                    -weighted_density
                    * dz_row
                    * values[col_node]
                    * y_average[row_node, col_node]
                )
                raw_G[row_y, col_z] += (
                    weighted_density
                    * dz_row
                    * values[col_node]
                    * x_average[row_node, col_node]
                )

    return raw_G - raw_G.T, C


def _node_major_shape_matrix(values):
    matrix = np.zeros((3, values.size * 3), dtype=float)
    for node_index, value in enumerate(values):
        start = node_index * 3
        matrix[:, start : start + 3] = value * np.eye(3)
    return matrix
