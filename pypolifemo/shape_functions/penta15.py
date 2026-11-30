from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Penta15ShapeFunctions:
    """Precomputed second-order pentahedral shape function tables."""

    gauss_points21: np.ndarray
    weights21: np.ndarray
    values21: np.ndarray
    Ns21: np.ndarray
    Nt21: np.ndarray
    Nu21: np.ndarray


def shape_functions15() -> Penta15ShapeFunctions:
    """
    Compute Penta15 shape functions for the MATLAB 3x7 integration rule.

    The node order is bottom corners, top corners, bottom midsides, top
    midsides, then vertical midsides. This mirrors `ShapeFunsP15.m` and the
    direct mass integration added in `MassesP15.m`.

    Returns
    -------
    Penta15ShapeFunctions
        Shape values, natural derivatives, and weights for 21 Gauss points.

    Examples
    --------
    >>> from pypolifemo.shape_functions.penta15 import shape_functions15
    >>> shape = shape_functions15()
    >>> shape.Ns21.shape
    (21, 15)
    """
    triangle_points = np.array(
        [
            [0.333333333333333, 0.333333333333333],
            [0.797426985353087, 0.101286507323456],
            [0.101286507323456, 0.797426985353087],
            [0.101286507323456, 0.101286507323456],
            [0.470142064105115, 0.059715871789770],
            [0.059715871789770, 0.470142064105115],
            [0.470142064105115, 0.470142064105115],
        ],
        dtype=float,
    )
    zeta_points = np.array(
        [-0.774596669241483, 0.0, 0.774596669241483], dtype=float
    )
    gauss_points = np.vstack(
        [
            np.column_stack(
                [
                    triangle_points[:, 0],
                    triangle_points[:, 1],
                    np.full(7, zeta, dtype=float),
                ]
            )
            for zeta in zeta_points
        ]
    )

    weights = np.array(
        [
            0.112500000000000,
            0.062969590272413,
            0.062969590272413,
            0.062969590272413,
            0.066197076394253,
            0.066197076394253,
            0.066197076394253,
            0.112500000000000,
            0.062969590272413,
            0.062969590272413,
            0.062969590272413,
            0.066197076394253,
            0.066197076394253,
            0.066197076394253,
            0.112500000000000,
            0.062969590272413,
            0.062969590272413,
            0.062969590272413,
            0.066197076394253,
            0.066197076394253,
            0.066197076394253,
        ],
        dtype=float,
    )
    weights[np.r_[0:7, 14:21]] /= 1.8
    weights[7:14] /= 1.125

    values = np.zeros((21, 15), dtype=float)
    Ns = np.zeros((21, 15), dtype=float)
    Nt = np.zeros((21, 15), dtype=float)
    Nu = np.zeros((21, 15), dtype=float)
    for index, (xi, eta, zeta) in enumerate(gauss_points):
        values[index, :], Ns[index, :], Nt[index, :], Nu[index, :] = (
            shape15_values_derivatives(xi, eta, zeta)
        )

    return Penta15ShapeFunctions(
        gauss_points21=gauss_points,
        weights21=weights,
        values21=values,
        Ns21=Ns,
        Nt21=Nt,
        Nu21=Nu,
    )


def shape15_values_derivatives(
    xi: float, eta: float, zeta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Penta15 shape functions and natural derivatives."""
    a = 1.0 - xi - eta

    values = np.array(
        [
            0.5 * a * (1.0 - zeta) * (2.0 * a - 2.0 - zeta),
            0.5 * xi * (1.0 - zeta) * (2.0 * xi - 2.0 - zeta),
            0.5 * eta * (1.0 - zeta) * (2.0 * eta - 2.0 - zeta),
            0.5 * a * (1.0 + zeta) * (2.0 * a - 2.0 + zeta),
            0.5 * xi * (1.0 + zeta) * (2.0 * xi - 2.0 + zeta),
            0.5 * eta * (1.0 + zeta) * (2.0 * eta - 2.0 + zeta),
            2.0 * xi * a * (1.0 - zeta),
            2.0 * xi * eta * (1.0 - zeta),
            2.0 * eta * a * (1.0 - zeta),
            2.0 * xi * a * (1.0 + zeta),
            2.0 * xi * eta * (1.0 + zeta),
            2.0 * eta * a * (1.0 + zeta),
            a * (1.0 - zeta * zeta),
            xi * (1.0 - zeta * zeta),
            eta * (1.0 - zeta * zeta),
        ],
        dtype=float,
    )

    dxi = np.array(
        [
            0.5 * (1.0 - zeta) * (4.0 * xi + 4.0 * eta + zeta - 2.0),
            0.5 * (1.0 - zeta) * (4.0 * xi - zeta - 2.0),
            0.0,
            0.5 * (1.0 + zeta) * (4.0 * xi + 4.0 * eta - zeta - 2.0),
            0.5 * (1.0 + zeta) * (4.0 * xi + zeta - 2.0),
            0.0,
            2.0 * (1.0 - zeta) * (1.0 - 2.0 * xi - eta),
            2.0 * eta * (1.0 - zeta),
            -2.0 * eta * (1.0 - zeta),
            2.0 * (1.0 + zeta) * (1.0 - 2.0 * xi - eta),
            2.0 * eta * (1.0 + zeta),
            -2.0 * eta * (1.0 + zeta),
            -(1.0 - zeta * zeta),
            1.0 - zeta * zeta,
            0.0,
        ],
        dtype=float,
    )
    deta = np.array(
        [
            0.5 * (1.0 - zeta) * (4.0 * xi + 4.0 * eta + zeta - 2.0),
            0.0,
            0.5 * (1.0 - zeta) * (4.0 * eta - zeta - 2.0),
            0.5 * (1.0 + zeta) * (4.0 * xi + 4.0 * eta - zeta - 2.0),
            0.0,
            0.5 * (1.0 + zeta) * (4.0 * eta + zeta - 2.0),
            -2.0 * xi * (1.0 - zeta),
            2.0 * xi * (1.0 - zeta),
            2.0 * (1.0 - zeta) * (1.0 - xi - 2.0 * eta),
            -2.0 * xi * (1.0 + zeta),
            2.0 * xi * (1.0 + zeta),
            2.0 * (1.0 + zeta) * (1.0 - xi - 2.0 * eta),
            -(1.0 - zeta * zeta),
            0.0,
            1.0 - zeta * zeta,
        ],
        dtype=float,
    )
    dzeta = np.array(
        [
            a * (xi + eta + zeta - 0.5),
            xi * (-xi + zeta + 0.5),
            eta * (-eta + zeta + 0.5),
            a * (-xi - eta + zeta + 0.5),
            xi * (xi + zeta - 0.5),
            eta * (eta + zeta - 0.5),
            -2.0 * xi * a,
            -2.0 * xi * eta,
            -2.0 * eta * a,
            2.0 * xi * a,
            2.0 * xi * eta,
            2.0 * eta * a,
            -2.0 * a * zeta,
            -2.0 * xi * zeta,
            -2.0 * eta * zeta,
        ],
        dtype=float,
    )
    return values, dxi, deta, dzeta


PENTA15_SHAPE_FUNCTIONS = shape_functions15()
