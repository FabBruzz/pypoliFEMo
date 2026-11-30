from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class Hexa20ShapeFunctions:
    """Precomputed second-order hexahedral shape function tables."""

    gauss_points27: np.ndarray
    weights27: np.ndarray
    n27: np.ndarray
    Ns27: np.ndarray
    Nt27: np.ndarray
    Nu27: np.ndarray
    gauss_points8: np.ndarray
    weights8: np.ndarray
    Ns8: np.ndarray
    Nt8: np.ndarray
    Nu8: np.ndarray


def shape_functions20() -> Hexa20ShapeFunctions:
    """
    Compute Hexa20 shape functions for full and reduced Gauss rules.

    The node order follows the MATLAB `ShapeFunsH20.m` convention: eight
    corner nodes, four bottom-edge midside nodes, four top-edge midside nodes,
    then four vertical-edge midside nodes.

    Parameters
    ----------
    None
        This function has no parameters.

    Returns
    -------
    Hexa20ShapeFunctions
        Shape functions and derivatives for 3x3x3 and 2x2x2 integration.

    Raises
    ------
    None
        This function does not raise exceptions.

    Examples
    --------
    >>> from pypolifemo.shape_functions.hexa20 import shape_functions20
    >>> shape = shape_functions20()
    >>> shape.n27.shape
    (27, 3, 60)
    """
    pos3 = np.sqrt(3.0 / 5.0)
    points1d = np.array([-pos3, 0.0, pos3], dtype=float)
    weights1d = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0], dtype=float)
    gauss_points27, weights27 = _tensor_points(points1d, weights1d)

    n27 = np.zeros((27, 3, 60), dtype=float)
    Ns27 = np.zeros((27, 20), dtype=float)
    Nt27 = np.zeros((27, 20), dtype=float)
    Nu27 = np.zeros((27, 20), dtype=float)
    for gp_index, (xi, eta, zeta) in enumerate(gauss_points27):
        values, dxi, deta, dzeta = shape20_values_derivatives(xi, eta, zeta)
        n27[gp_index, 0, 0:20] = values
        n27[gp_index, 1, 20:40] = values
        n27[gp_index, 2, 40:60] = values
        Ns27[gp_index, :] = dxi
        Nt27[gp_index, :] = deta
        Nu27[gp_index, :] = dzeta

    pos2 = np.sqrt(3.0) / 3.0
    gauss_points8, weights8 = _tensor_points(
        np.array([-pos2, pos2], dtype=float), np.ones(2, dtype=float)
    )
    Ns8 = np.zeros((8, 20), dtype=float)
    Nt8 = np.zeros((8, 20), dtype=float)
    Nu8 = np.zeros((8, 20), dtype=float)
    for gp_index, (xi, eta, zeta) in enumerate(gauss_points8):
        _, dxi, deta, dzeta = shape20_values_derivatives(xi, eta, zeta)
        Ns8[gp_index, :] = dxi
        Nt8[gp_index, :] = deta
        Nu8[gp_index, :] = dzeta

    return Hexa20ShapeFunctions(
        gauss_points27=gauss_points27,
        weights27=weights27,
        n27=n27,
        Ns27=Ns27,
        Nt27=Nt27,
        Nu27=Nu27,
        gauss_points8=gauss_points8,
        weights8=weights8,
        Ns8=Ns8,
        Nt8=Nt8,
        Nu8=Nu8,
    )


def shape20_values_derivatives(
    xi: float, eta: float, zeta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate Hexa20 shape functions and natural derivatives."""
    omg = 1.0 - xi
    omh = 1.0 - eta
    omr = 1.0 - zeta
    opg = 1.0 + xi
    oph = 1.0 + eta
    opr = 1.0 + zeta
    tpgphpr = opg + oph + zeta
    tmgphpr = omg + oph + zeta
    tmgmhpr = omg + omh + zeta
    tpgmhpr = opg + omh + zeta
    tpgphmr = opg + oph - zeta
    tmgphmr = omg + oph - zeta
    tmgmhmr = omg + omh - zeta
    tpgmhmr = opg + omh - zeta
    omgopg = omg * opg / 4.0
    omhoph = omh * oph / 4.0
    omropr = omr * opr / 4.0
    omgmopg = (omg - opg) / 4.0
    omhmoph = (omh - oph) / 4.0
    omrmopr = (omr - opr) / 4.0

    values = np.array(
        [
            -omg * omh * omr * tpgphpr / 8.0,
            -opg * omh * omr * tmgphpr / 8.0,
            -opg * oph * omr * tmgmhpr / 8.0,
            -omg * oph * omr * tpgmhpr / 8.0,
            -omg * omh * opr * tpgphmr / 8.0,
            -opg * omh * opr * tmgphmr / 8.0,
            -opg * oph * opr * tmgmhmr / 8.0,
            -omg * oph * opr * tpgmhmr / 8.0,
            omgopg * omh * omr,
            omhoph * opg * omr,
            omgopg * oph * omr,
            omhoph * omg * omr,
            omgopg * omh * opr,
            omhoph * opg * opr,
            omgopg * oph * opr,
            omhoph * omg * opr,
            omropr * omg * omh,
            omropr * opg * omh,
            omropr * opg * oph,
            omropr * omg * oph,
        ],
        dtype=float,
    )
    dxi = np.array(
        [
            omh * omr * (tpgphpr - omg) / 8.0,
            (opg - tmgphpr) * omh * omr / 8.0,
            (opg - tmgmhpr) * oph * omr / 8.0,
            oph * omr * (tpgmhpr - omg) / 8.0,
            omh * opr * (tpgphmr - omg) / 8.0,
            (opg - tmgphmr) * omh * opr / 8.0,
            (opg - tmgmhmr) * oph * opr / 8.0,
            oph * opr * (tpgmhmr - omg) / 8.0,
            omgmopg * omh * omr,
            omhoph * omr,
            omgmopg * oph * omr,
            -omhoph * omr,
            omgmopg * omh * opr,
            omhoph * opr,
            omgmopg * oph * opr,
            -omhoph * opr,
            -omropr * omh,
            omropr * omh,
            omropr * oph,
            -omropr * oph,
        ],
        dtype=float,
    )
    deta = np.array(
        [
            omg * omr * (tpgphpr - omh) / 8.0,
            opg * omr * (tmgphpr - omh) / 8.0,
            opg * (oph - tmgmhpr) * omr / 8.0,
            omg * (oph - tpgmhpr) * omr / 8.0,
            omg * opr * (tpgphmr - omh) / 8.0,
            opg * opr * (tmgphmr - omh) / 8.0,
            opg * (oph - tmgmhmr) * opr / 8.0,
            omg * (oph - tpgmhmr) * opr / 8.0,
            -omgopg * omr,
            omhmoph * opg * omr,
            omgopg * omr,
            omhmoph * omg * omr,
            -omgopg * opr,
            omhmoph * opg * opr,
            omgopg * opr,
            omhmoph * omg * opr,
            -omropr * omg,
            -omropr * opg,
            omropr * opg,
            omropr * omg,
        ],
        dtype=float,
    )
    dzeta = np.array(
        [
            omg * omh * (tpgphpr - omr) / 8.0,
            opg * omh * (tmgphpr - omr) / 8.0,
            opg * oph * (tmgmhpr - omr) / 8.0,
            omg * oph * (tpgmhpr - omr) / 8.0,
            omg * omh * (opr - tpgphmr) / 8.0,
            opg * omh * (opr - tmgphmr) / 8.0,
            opg * oph * (opr - tmgmhmr) / 8.0,
            omg * oph * (opr - tpgmhmr) / 8.0,
            -omgopg * omh,
            -omhoph * opg,
            -omgopg * oph,
            -omhoph * omg,
            omgopg * omh,
            omhoph * opg,
            omgopg * oph,
            omhoph * omg,
            omrmopr * omg * omh,
            omrmopr * opg * omh,
            omrmopr * opg * oph,
            omrmopr * omg * oph,
        ],
        dtype=float,
    )
    return values, dxi, deta, dzeta


def _tensor_points(
    points1d: np.ndarray, weights1d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    points: list[list[float]] = []
    weights: list[float] = []
    for z_index, zeta in enumerate(points1d):
        for eta_index, eta in enumerate(points1d):
            for xi_index, xi in enumerate(points1d):
                points.append([xi, eta, zeta])
                weights.append(
                    weights1d[xi_index] * weights1d[eta_index] * weights1d[z_index]
                )
    return np.asarray(points, dtype=float), np.asarray(weights, dtype=float)


HEXA20_SHAPE_FUNCTIONS = shape_functions20()
