from __future__ import annotations

import dataclasses

import numpy as np

from ..local_coords.hexa import local_system
from ..shape_functions.hexa import Hexa8ShapeFunctions


@dataclasses.dataclass
class Hexa8Result:
    """Element-level Hexa8 matrix result."""

    K: np.ndarray
    M: np.ndarray
    volume: float
    distortion: float
    btotal: np.ndarray
    T: np.ndarray
    B: np.ndarray
    D: np.ndarray
    det_j: np.ndarray
    Bn: np.ndarray


def hexa8_element(
    young: float,
    poisson: float,
    density: float,
    coords: np.ndarray,
    shape: Hexa8ShapeFunctions,
) -> Hexa8Result:
    """
    Compute first-order Hexa8 stiffness and mass matrices.

    The implementation mirrors the MATLAB `Hexa.m`, `Masses.m`, `Bmatrix.m`,
    and `Kbrick.m` path for first-order hexahedral solid elements, including
    the enhanced assumed strain condensation used by the beta MATLAB code.

    Parameters
    ----------
    young : float
        Young's modulus for the element material.
    poisson : float
        Poisson's ratio for the element material.
    density : float
        Density for the element material.
    coords : ndarray of shape (8, 3)
        Element node coordinates ordered with the ANSYS SOLID185 convention.
    shape : Hexa8ShapeFunctions
        Precomputed shape function values and derivatives at the eight Gauss
        points.

    Returns
    -------
    Hexa8Result
        Stiffness, mass, volume, distortion, and stress-recovery matrices.

    Raises
    ------
    ValueError
        If the coordinate table shape is not ``(8, 3)``.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.elements import hexa8_element
    >>> from pypolifemo.shape_functions.hexa import HEXA8_SHAPE_FUNCTIONS
    >>> coords = np.array([
    ...     [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    ...     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ... ], dtype=float)
    >>> result = hexa8_element(200000.0, 0.3, 7.85e-9, coords,
    ...                        HEXA8_SHAPE_FUNCTIONS)
    >>> result.K.shape
    (24, 24)
    """
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (8, 3):
        raise ValueError("coords must have shape (8, 3).")

    D = elasticity_matrix(young, poisson)
    M, volume, distortion = _mass_matrix(density, coords, shape)
    btotal, det_j, transform, det_transform, B, R, R_strain = _b_matrix(coords, shape)
    block_transform = _block_diag(transform, 8)
    B = B / volume
    M = _reorder_dof(M)
    K_total, T, Bn = _kbrick(btotal, D, det_j, det_transform, R, R_strain)
    K = block_transform.T @ K_total @ block_transform

    return Hexa8Result(
        K=K,
        M=M,
        volume=float(volume),
        distortion=float(distortion),
        btotal=btotal,
        T=T,
        B=B,
        D=D,
        det_j=det_j,
        Bn=Bn,
    )


def elasticity_matrix(young: float, poisson: float) -> np.ndarray:
    """
    Build the isotropic 3D elasticity matrix.

    Parameters
    ----------
    young : float
        Young's modulus.
    poisson : float
        Poisson's ratio.

    Returns
    -------
    ndarray of shape (6, 6)
        Constitutive matrix in Voigt order ``xx, yy, zz, xy, yz, zx``.

    Raises
    ------
    ValueError
        If the elastic constants are invalid for the isotropic matrix.

    Examples
    --------
    >>> from pypolifemo.elements.hexa8 import elasticity_matrix
    >>> elasticity_matrix(200000.0, 0.3).shape
    (6, 6)
    """
    if young <= 0.0:
        raise ValueError("young must be positive.")
    if not (-1.0 < poisson < 0.5):
        raise ValueError("poisson must be in the open interval (-1, 0.5).")

    factor = young / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    shear = (1.0 - 2.0 * poisson) / 2.0
    return factor * np.array(
        [
            [1.0 - poisson, poisson, poisson, 0.0, 0.0, 0.0],
            [poisson, 1.0 - poisson, poisson, 0.0, 0.0, 0.0],
            [poisson, poisson, 1.0 - poisson, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, shear, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, shear, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, shear],
        ]
    )


def _mass_matrix(
    density: float, coords: np.ndarray, shape: Hexa8ShapeFunctions
) -> tuple[np.ndarray, float, float]:
    mass = np.zeros((24, 24), dtype=float)
    volume = 0.0
    min_det_j = np.inf

    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index in range(8):
        n = shape.n[gp_index]
        Ns = shape.Ns[gp_index]
        Nt = shape.Nt[gp_index]
        Nu = shape.Nu[gp_index]
        det_j = _jacobian_det(x, y, z, Ns, Nt, Nu)
        mass += n.T @ n * density * det_j
        volume += det_j
        min_det_j = min(min_det_j, det_j)

    return mass, volume, min_det_j * 8.0 / volume


def _b_matrix(
    coords_original: np.ndarray,
    shape: Hexa8ShapeFunctions,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray
]:
    b1 = np.zeros((3, 30, 8), dtype=float)
    b2 = np.zeros((3, 24, 8), dtype=float)
    b2_iso = np.zeros((3, 24, 8), dtype=float)
    det_j_table = np.zeros(8, dtype=float)
    B_centroid = np.zeros((6, 30), dtype=float)

    (
        coords,
        rotation,
        strain_transform_inv,
        det_transform,
        displacement_transform,
        R,
        R_strain,
    ) = local_system(coords_original)
    x = coords[:, 0]
    y = coords[:, 1]
    z = coords[:, 2]

    for gp_index, (s, t, u) in enumerate(shape.gauss_points):
        Ns = shape.Ns[gp_index]
        Nt = shape.Nt[gp_index]
        Nu = shape.Nu[gp_index]

        J = _jacobian_matrix(x, y, z, Ns, Nt, Nu)
        det_j = float(np.linalg.det(J))
        Nxyz = np.linalg.solve(J, np.vstack([Ns, Nt, Nu]))
        Nx = Nxyz[0, :]
        Ny = Nxyz[1, :]
        Nz = Nxyz[2, :]

        b1_iso = np.vstack(
            [
                np.concatenate([Nx, np.zeros(16)]),
                np.concatenate([np.zeros(8), Ny, np.zeros(8)]),
                np.concatenate([np.zeros(16), Nz]),
            ]
        )
        b0_mac_neal = (1.0 / det_j) * np.array(
            [
                [s, 0.0, 0.0, s * t, 0.0, s * u],
                [0.0, t, 0.0, s * t, t * u, 0.0],
                [0.0, 0.0, u, 0.0, t * u, s * u],
            ]
        )

        b1[:, :, gp_index] = np.hstack([b1_iso, b0_mac_neal])
        b2_iso[:, :, gp_index] = np.vstack(
            [
                np.concatenate([Ny, Nx, np.zeros(8)]),
                np.concatenate([np.zeros(8), Nz, Ny]),
                np.concatenate([Nz, np.zeros(8), Nx]),
            ]
        )
        det_j_table[gp_index] = det_j

    integration_faces = np.array(
        [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [1, 2, 6, 5],
            [0, 3, 7, 4],
            [0, 1, 5, 4],
            [3, 2, 6, 7],
        ],
        dtype=np.int64,
    )
    for component_index in range(3):
        for side_index in range(2):
            face = integration_faces[component_index * 2 + side_index]
            weighted = np.zeros(24, dtype=float)
            total_det_j = 0.0
            for gp_index in face:
                det_j = det_j_table[gp_index]
                weighted += b2_iso[component_index, :, gp_index] * det_j
                total_det_j += det_j
            for gp_index in face:
                b2[component_index, :, gp_index] = weighted / total_det_j

    index_dof = np.array(
        [component + node for node in range(8) for component in (0, 8, 16)],
        dtype=np.int64,
    )
    b2 = b2[:, index_dof, :]
    b1[:, :24, :] = b1[:, index_dof, :]

    transform = np.eye(30)
    for node_index in range(8):
        start = node_index * 3
        transform[start : start + 3, start : start + 3] = displacement_transform

    btotal = np.zeros((6, 30, 8), dtype=float)
    for gp_index in range(8):
        raw = np.vstack(
            [b1[:, :, gp_index], np.hstack([b2[:, :, gp_index], np.zeros((3, 6))])]
        )
        btotal[:, :, gp_index] = strain_transform_inv @ raw @ transform
        B_centroid += btotal[:, :, gp_index] * det_j_table[gp_index]

    return btotal, det_j_table, rotation, det_transform, B_centroid, R, R_strain


def _kbrick(
    btotal: np.ndarray,
    D: np.ndarray,
    det_j_table: np.ndarray,
    det_transform: float,
    R: np.ndarray,
    R_strain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    condensed_source = np.zeros((30, 30), dtype=float)
    b_modified = np.zeros((6, 24, 8), dtype=float)
    for gp_index in range(8):
        b = btotal[:, :, gp_index]
        condensed_source += b.T @ D @ b * det_j_table[gp_index]

    condensed_source *= det_transform
    hidden = condensed_source[24:30, 24:30]
    coupling = condensed_source[24:30, :24]
    physical_hidden = condensed_source[:24, 24:30]
    inv_R_strain = np.linalg.inv(R_strain)

    for gp_index in range(8):
        hidden_part = btotal[:, 24:30, gp_index]
        physical_part = btotal[:, :24, gp_index]
        correction = np.linalg.solve(hidden.T, hidden_part.T).T @ coupling
        b_modified[:, :, gp_index] = inv_R_strain @ (physical_part - correction) @ R

    K_total = (
        condensed_source[:24, :24]
        - np.linalg.solve(hidden.T, physical_hidden.T).T @ coupling
    )
    T = -np.linalg.solve(hidden, coupling)
    return K_total, T, b_modified


def _jacobian_matrix(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    Ns: np.ndarray,
    Nt: np.ndarray,
    Nu: np.ndarray,
) -> np.ndarray:
    return np.array(
        [
            [Ns @ x, Ns @ y, Ns @ z],
            [Nt @ x, Nt @ y, Nt @ z],
            [Nu @ x, Nu @ y, Nu @ z],
        ],
        dtype=float,
    )


def _jacobian_det(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    Ns: np.ndarray,
    Nt: np.ndarray,
    Nu: np.ndarray,
) -> float:
    xs = Ns @ x
    xu = Nu @ x
    xt = Nt @ x
    ys = Ns @ y
    yu = Nu @ y
    yt = Nt @ y
    zs = Ns @ z
    zu = Nu @ z
    zt = Nt @ z
    return float(
        xs * yt * zu
        + ys * zt * xu
        + zs * xt * yu
        - zs * yt * xu
        - ys * xt * zu
        - xs * zt * yu
    )


def _reorder_dof(matrix: np.ndarray) -> np.ndarray:
    order = np.array(
        [component + node for node in range(8) for component in (0, 8, 16)],
        dtype=np.int64,
    )
    return matrix[np.ix_(order, order)]


def _block_diag(block: np.ndarray, count: int) -> np.ndarray:
    block = np.asarray(block, dtype=float)
    rows, cols = block.shape
    out = np.zeros((rows * count, cols * count), dtype=float)
    for index in range(count):
        row_start = index * rows
        col_start = index * cols
        out[row_start : row_start + rows, col_start : col_start + cols] = block
    return out
