from __future__ import annotations

import numpy as np

from ..shape_functions.penta15 import shape15_values_derivatives
from .hexa import cart_local


def local_system15(
    coords_original: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Transform Penta15 coordinates to the local distorted Cartesian system.

    This mirrors MATLAB `local_sys_P2.m` for the second-order pentahedron.

    Parameters
    ----------
    coords_original : ndarray of shape (15, 3)
        Element node coordinates in the global Cartesian frame.

    Returns
    -------
    tuple
        ``(coords, rotation, strain_transform_inv, det_transform,
        displacement_transform)``.

    Raises
    ------
    ValueError
        If ``coords_original`` does not have shape ``(15, 3)``.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo.local_coords.penta import local_system15
    >>> coords = np.zeros((15, 3))
    >>> coords[:6, :] = [[0, 0, 0], [1, 0, 0], [0, 1, 0],
    ...                  [0, 0, 1], [1, 0, 1], [0, 1, 1]]
    >>> local_system15(coords)[0].shape
    (15, 3)
    """
    coords_original = np.asarray(coords_original, dtype=float)
    if coords_original.shape != (15, 3):
        raise ValueError("coords_original must have shape (15, 3).")

    interpolation_points = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    P = _interpolated_points(coords_original, interpolation_points)
    origin = P[0, :]
    point_a = P[1, :]
    point_b = P[2, :]

    rotation = cart_local(origin, point_a, point_b)
    coords_rotated = (rotation @ (coords_original - origin).T).T

    P = _interpolated_points(coords_rotated, interpolation_points)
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
        ],
        dtype=float,
    )
    det_transform = float(cos_a * cos_d)
    coords = (coordinate_transform @ (coords_rotated - origin).T).T

    displacement_transform = np.array(
        [
            [1.0, 0.0, 0.0],
            [sin_a, cos_a, 0.0],
            [cos_t * sin_d, sin_t * sin_d, cos_d],
        ],
        dtype=float,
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
        ],
        dtype=float,
    )

    return (
        coords,
        rotation,
        np.linalg.inv(strain_transform),
        det_transform,
        displacement_transform,
    )


def _interpolated_points(coords: np.ndarray, points: np.ndarray) -> np.ndarray:
    interpolated = np.zeros((points.shape[0], 3), dtype=float)
    for index, (xi, eta, zeta) in enumerate(points):
        values, _, _, _ = shape15_values_derivatives(xi, eta, zeta)
        interpolated[index, :] = values @ coords
    return interpolated
