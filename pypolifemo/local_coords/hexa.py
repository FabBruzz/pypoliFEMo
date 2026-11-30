from __future__ import annotations

import numpy as np


def cart_local(
    origin: np.ndarray, point_a: np.ndarray, point_b: np.ndarray
) -> np.ndarray:
    """
    Build a local Cartesian rotation matrix from three points.

    Parameters
    ----------
    origin : ndarray of shape (3,)
        Local origin.
    point_a : ndarray of shape (3,)
        Point defining the local x direction with ``origin``.
    point_b : ndarray of shape (3,)
        Point lying in the local xy plane.

    Returns
    -------
    ndarray of shape (3, 3)
        Rotation matrix whose rows are the local axes.

    Raises
    ------
    ValueError
        If the points do not define a valid Cartesian frame.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.local_coords.hexa import cart_local
    >>> rot = cart_local(np.array([0, 0, 0]), np.array([1, 0, 0]),
    ...                  np.array([0, 1, 0]))
    >>> np.allclose(rot, np.eye(3))
    True
    """
    origin = np.asarray(origin, dtype=float)
    point_a = np.asarray(point_a, dtype=float)
    point_b = np.asarray(point_b, dtype=float)
    v1 = point_a - origin
    va = point_b - origin
    v3 = np.cross(v1, va)
    v2 = np.cross(v3, v1)
    if (
        np.linalg.norm(v1) == 0.0
        or np.linalg.norm(v2) == 0.0
        or np.linalg.norm(v3) == 0.0
    ):
        raise ValueError("The supplied points do not define a valid local frame.")
    return np.vstack(
        [v1 / np.linalg.norm(v1), v2 / np.linalg.norm(v2), v3 / np.linalg.norm(v3)]
    )


def local_system(
    coords_original: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, np.ndarray
]:
    """
    Transform Hexa8 coordinates to the local distorted Cartesian system.

    This mirrors the MATLAB `local_sys.m` routine and returns the coordinate,
    displacement, and strain transformations used by the enhanced Hexa8
    stiffness routine.

    Parameters
    ----------
    coords_original : ndarray of shape (8, 3)
        Element node coordinates in the global Cartesian frame.

    Returns
    -------
    tuple
        ``(coords, rotation, strain_transform_inv, det_transform,
        displacement_transform, R, R_strain)``.

    Raises
    ------
    ValueError
        If ``coords_original`` does not have shape ``(8, 3)``.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.local_coords.hexa import local_system
    >>> coords = np.array([
    ...     [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    ...     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ... ], dtype=float)
    >>> local_system(coords)[0].shape
    (8, 3)
    """
    coords_original = np.asarray(coords_original, dtype=float)
    if coords_original.shape != (8, 3):
        raise ValueError("coords_original must have shape (8, 3).")

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    P = _interpolated_points(coords_original, points)
    origin = P[0, :]
    point_a = P[1, :]
    point_b = P[2, :]

    v1 = point_a - origin
    v2 = point_b - origin
    v3 = np.cross(v1, v2)
    v2 = np.cross(v3, v1)
    r1 = v1 / np.linalg.norm(v1)
    r2 = v2 / np.linalg.norm(v2)
    r3 = v3 / np.linalg.norm(v3)
    rotation_frame = np.vstack([r1, r2, r3])
    R = _block_diag(rotation_frame, 8)
    R_strain = _strain_rotation(r1, r2, r3)

    rotation = cart_local(origin, point_a, point_b)
    coords_rotated = (rotation @ (coords_original - origin).T).T

    P = _interpolated_points(coords_rotated, points)
    origin = P[0, :]
    point_b = P[2, :]
    point_c = P[3, :]

    v2 = point_b - origin
    v3 = point_c - origin
    c2 = v2 / np.linalg.norm(v2)
    c3 = v3 / np.linalg.norm(v3)

    angle_a = np.arcsin(c2[0])
    angle_d = np.arccos(c3[2])
    angle_t = np.atan2(c3[1], c3[0])

    cos_a = np.cos(angle_a)
    sin_a = np.sin(angle_a)
    cos_d = np.cos(angle_d)
    sin_d = np.sin(angle_d)
    cos_t = np.cos(angle_t)
    sin_t = np.sin(angle_t)

    coordinate_transform = np.array(
        [
            [
                1.0,
                -sin_a / cos_a,
                sin_d * (sin_a * sin_t - cos_a * cos_t) / (cos_a * cos_d),
            ],
            [0.0, 1.0 / cos_a, -sin_d * sin_t / (cos_a * cos_d)],
            [0.0, 0.0, 1.0 / cos_d],
        ]
    )
    det_transform = float(cos_a * cos_d)
    coords = (coordinate_transform @ (coords_rotated - origin).T).T

    displacement_transform = np.array(
        [
            [1.0, 0.0, 0.0],
            [sin_a, cos_a, 0.0],
            [cos_t * sin_d, sin_t * sin_d, cos_d],
        ]
    )
    strain_transform = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [sin_a**2, cos_a**2, 0.0, cos_a * sin_a, 0.0, 0.0],
            [
                sin_d**2 * cos_t**2,
                sin_d**2 * sin_t**2,
                cos_d**2,
                sin_d**2 * cos_t * sin_t,
                sin_d * cos_d * sin_t,
                sin_d * cos_d * cos_t,
            ],
            [2.0 * sin_a, 0.0, 0.0, cos_a, 0.0, 0.0],
            [
                2.0 * sin_a * sin_d * cos_t,
                2.0 * cos_a * sin_d * sin_t,
                0.0,
                sin_d * (cos_a * cos_t + sin_a * sin_t),
                cos_a * cos_d,
                sin_a * cos_d,
            ],
            [2.0 * sin_d * cos_t, 0.0, 0.0, sin_d * sin_t, 0.0, cos_d],
        ]
    )

    return (
        coords,
        rotation,
        np.linalg.inv(strain_transform),
        det_transform,
        displacement_transform,
        R,
        R_strain,
    )


def local_system20(
    coords_original: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Transform Hexa20 coordinates to the local distorted Cartesian system.

    Parameters
    ----------
    coords_original : ndarray of shape (20, 3)
        Element node coordinates in the global Cartesian frame.

    Returns
    -------
    tuple
        ``(coords, rotation, strain_transform_inv, det_transform,
        displacement_transform)``.

    Raises
    ------
    ValueError
        If ``coords_original`` does not have shape ``(20, 3)``.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.local_coords.hexa import local_system20
    >>> coords = np.zeros((20, 3))
    >>> coords[:8, :] = [
    ...     [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
    ...     [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ... ]
    >>> local_system20(coords)[0].shape
    (20, 3)
    """
    coords_original = np.asarray(coords_original, dtype=float)
    if coords_original.shape != (20, 3):
        raise ValueError("coords_original must have shape (20, 3).")

    points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    P = _interpolated_points(coords_original[:8, :], points)
    origin = P[0, :]
    point_a = P[1, :]
    point_b = P[2, :]

    rotation = cart_local(origin, point_a, point_b)
    coords_rotated = (rotation @ (coords_original - origin).T).T

    P = _interpolated_points(coords_rotated[:8, :], points)
    origin = P[0, :]
    point_b = P[2, :]
    point_c = P[3, :]

    v2 = point_b - origin
    v3 = point_c - origin
    c2 = v2 / np.linalg.norm(v2)
    c3 = v3 / np.linalg.norm(v3)

    angle_a = np.arcsin(c2[0])
    angle_d = np.arccos(c3[2])
    angle_t = np.atan2(c3[1], c3[0])

    cos_a = np.cos(angle_a)
    sin_a = np.sin(angle_a)
    cos_d = np.cos(angle_d)
    sin_d = np.sin(angle_d)
    cos_t = np.cos(angle_t)
    sin_t = np.sin(angle_t)

    coordinate_transform = np.array(
        [
            [
                1.0,
                -sin_a / cos_a,
                sin_d * (sin_a * sin_t - cos_a * cos_t) / (cos_a * cos_d),
            ],
            [0.0, 1.0 / cos_a, -sin_d * sin_t / (cos_a * cos_d)],
            [0.0, 0.0, 1.0 / cos_d],
        ]
    )
    det_transform = float(cos_a * cos_d)
    coords = (coordinate_transform @ (coords_rotated - origin).T).T

    displacement_transform = np.array(
        [
            [1.0, 0.0, 0.0],
            [sin_a, cos_a, 0.0],
            [cos_t * sin_d, sin_t * sin_d, cos_d],
        ]
    )
    strain_transform = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [sin_a**2, cos_a**2, 0.0, cos_a * sin_a, 0.0, 0.0],
            [
                sin_d**2 * cos_t**2,
                sin_d**2 * sin_t**2,
                cos_d**2,
                sin_d**2 * cos_t * sin_t,
                sin_d * cos_d * sin_t,
                sin_d * cos_d * cos_t,
            ],
            [2.0 * sin_a, 0.0, 0.0, cos_a, 0.0, 0.0],
            [
                2.0 * sin_a * sin_d * cos_t,
                2.0 * cos_a * sin_d * sin_t,
                0.0,
                sin_d * (cos_a * cos_t + sin_a * sin_t),
                cos_a * cos_d,
                sin_a * cos_d,
            ],
            [2.0 * sin_d * cos_t, 0.0, 0.0, sin_d * sin_t, 0.0, cos_d],
        ]
    )

    return (
        coords,
        rotation,
        np.linalg.inv(strain_transform),
        det_transform,
        displacement_transform,
    )


def _shape_values(s: float, t: float, u: float) -> np.ndarray:
    return np.array(
        [
            (1.0 - s) * (1.0 - t) * (1.0 - u) / 8.0,
            (1.0 + s) * (1.0 - t) * (1.0 - u) / 8.0,
            (1.0 + s) * (1.0 + t) * (1.0 - u) / 8.0,
            (1.0 - s) * (1.0 + t) * (1.0 - u) / 8.0,
            (1.0 - s) * (1.0 - t) * (1.0 + u) / 8.0,
            (1.0 + s) * (1.0 - t) * (1.0 + u) / 8.0,
            (1.0 + s) * (1.0 + t) * (1.0 + u) / 8.0,
            (1.0 - s) * (1.0 + t) * (1.0 + u) / 8.0,
        ],
        dtype=float,
    )


def _interpolated_points(coords: np.ndarray, points: np.ndarray) -> np.ndarray:
    interpolated = np.zeros((points.shape[0], 3), dtype=float)
    for index, (s, t, u) in enumerate(points):
        interpolated[index, :] = _shape_values(s, t, u) @ coords
    return interpolated


def _strain_rotation(r1: np.ndarray, r2: np.ndarray, r3: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [
                r1[0] ** 2,
                r1[1] ** 2,
                r1[2] ** 2,
                r1[0] * r1[1],
                r1[1] * r1[2],
                r1[2] * r1[0],
            ],
            [
                r2[0] ** 2,
                r2[1] ** 2,
                r2[2] ** 2,
                r2[0] * r2[1],
                r2[1] * r2[2],
                r2[2] * r2[0],
            ],
            [
                r3[0] ** 2,
                r3[1] ** 2,
                r3[2] ** 2,
                r3[0] * r3[1],
                r3[1] * r3[2],
                r3[2] * r3[0],
            ],
            [
                2.0 * r1[0] * r2[0],
                2.0 * r1[1] * r2[1],
                2.0 * r1[2] * r2[2],
                r1[0] * r2[1] + r2[0] * r1[1],
                r1[1] * r2[2] + r2[1] * r1[2],
                r1[2] * r2[0] + r2[2] * r1[0],
            ],
            [
                2.0 * r2[0] * r3[0],
                2.0 * r2[1] * r3[1],
                2.0 * r2[2] * r3[2],
                r2[0] * r3[1] + r3[0] * r2[1],
                r2[1] * r3[2] + r3[1] * r2[2],
                r2[2] * r3[0] + r3[2] * r2[0],
            ],
            [
                2.0 * r3[0] * r1[0],
                2.0 * r3[1] * r1[1],
                2.0 * r3[2] * r1[2],
                r3[0] * r1[1] + r1[0] * r3[1],
                r3[1] * r1[2] + r1[1] * r3[2],
                r3[2] * r1[0] + r1[2] * r3[0],
            ],
        ],
        dtype=float,
    )


def _block_diag(block: np.ndarray, count: int) -> np.ndarray:
    rows, cols = block.shape
    out = np.zeros((rows * count, cols * count), dtype=float)
    for index in range(count):
        row_start = index * rows
        col_start = index * cols
        out[row_start : row_start + rows, col_start : col_start + cols] = block
    return out
