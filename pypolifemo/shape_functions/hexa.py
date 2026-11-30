from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Hexa8ShapeFunctions:
    """Precomputed first-order hexahedral shape function tables."""

    gauss_points: np.ndarray
    n: np.ndarray
    Ns: np.ndarray
    Nt: np.ndarray
    Nu: np.ndarray


def shape_functions8() -> Hexa8ShapeFunctions:
    """
    Compute Hexa8 shape functions at the eight Gauss points.

    Parameters
    ----------
    None
        This function has no parameters.

    Returns
    -------
    Hexa8ShapeFunctions
        Shape function matrix ``n`` with shape ``(8, 3, 24)`` and derivative
        tables ``Ns``, ``Nt``, and ``Nu`` with shape ``(8, 8)``.

    Raises
    ------
    None
        This function does not raise exceptions.

    Examples
    --------
    >>> from pypolifemo.shape_functions.hexa import shape_functions8
    >>> shape = shape_functions8()
    >>> shape.Ns.shape
    (8, 8)
    """
    pos = np.sqrt(3.0) / 3.0
    gauss_points = np.array(
        [
            [-pos, -pos, -pos],
            [pos, -pos, -pos],
            [pos, pos, -pos],
            [-pos, pos, -pos],
            [-pos, -pos, pos],
            [pos, -pos, pos],
            [pos, pos, pos],
            [-pos, pos, pos],
        ],
        dtype=float,
    )
    n = np.zeros((8, 3, 24), dtype=float)
    Ns = np.zeros((8, 8), dtype=float)
    Nt = np.zeros((8, 8), dtype=float)
    Nu = np.zeros((8, 8), dtype=float)

    for gp_index, (s, t, u) in enumerate(gauss_points):
        values = _shape_values(s, t, u)
        n[gp_index, 0, 0:8] = values
        n[gp_index, 1, 8:16] = values
        n[gp_index, 2, 16:24] = values

        Ns[gp_index, :] = [
            -((1.0 - t) * (1.0 - u)) / 8.0,
            ((1.0 - t) * (1.0 - u)) / 8.0,
            ((t + 1.0) * (1.0 - u)) / 8.0,
            -((t + 1.0) * (1.0 - u)) / 8.0,
            -((1.0 - t) * (u + 1.0)) / 8.0,
            ((1.0 - t) * (u + 1.0)) / 8.0,
            ((t + 1.0) * (u + 1.0)) / 8.0,
            -((t + 1.0) * (u + 1.0)) / 8.0,
        ]
        Nt[gp_index, :] = [
            -((1.0 - s) * (1.0 - u)) / 8.0,
            -((s + 1.0) * (1.0 - u)) / 8.0,
            ((s + 1.0) * (1.0 - u)) / 8.0,
            ((1.0 - s) * (1.0 - u)) / 8.0,
            -((1.0 - s) * (u + 1.0)) / 8.0,
            -((s + 1.0) * (u + 1.0)) / 8.0,
            ((s + 1.0) * (u + 1.0)) / 8.0,
            ((1.0 - s) * (u + 1.0)) / 8.0,
        ]
        Nu[gp_index, :] = [
            -((1.0 - s) * (1.0 - t)) / 8.0,
            -((s + 1.0) * (1.0 - t)) / 8.0,
            -((s + 1.0) * (t + 1.0)) / 8.0,
            -((1.0 - s) * (t + 1.0)) / 8.0,
            ((1.0 - s) * (1.0 - t)) / 8.0,
            ((s + 1.0) * (1.0 - t)) / 8.0,
            ((s + 1.0) * (t + 1.0)) / 8.0,
            ((1.0 - s) * (t + 1.0)) / 8.0,
        ]

    return Hexa8ShapeFunctions(gauss_points=gauss_points, n=n, Ns=Ns, Nt=Nt, Nu=Nu)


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


HEXA8_SHAPE_FUNCTIONS = shape_functions8()
