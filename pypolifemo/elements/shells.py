"""CTRIA3 and CQUAD4 shell elements used by the WheelLife MATLAB model.

Reference implementation files (the source of the formulation and defaults):
``WheelLife/Elem_Sh3/Elem_Sh3_2026_05.m`` and
``WheelLife/Elem_Sh4/Elem_Sh4_2026_05.m``.  This module ports their active
2026 paths: CST/MacNeal TRIA3 and QM6/MITC4 CQUAD4.  They are linear,
non-spinning shell elements; no centrifugal, gyroscopic, Coriolis, or
stress-stiffening terms are defined here.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class ShellResult:
    """Matrices and centroid/top/bottom stress operators for one shell."""

    K: np.ndarray
    M: np.ndarray
    B: np.ndarray
    Bstress_mid: np.ndarray
    Bstress_top: np.ndarray
    Bstress_bottom: np.ndarray
    volume: float
    distortion: float


def ctria3_element(
    young: float, poisson: float, density: float, thickness: float, coords: np.ndarray
) -> ShellResult:
    """Return the active WheelLife ``Elem_Sh3_2026_05`` CTRIA3 matrices.

    Local DOFs are ``[ux, uy, uz, rx, ry, rz]`` at each node.  The returned
    operators are global and recover ``[sx, sy, sz, txy, txz, tyz]``.
    """
    _check_material(young, poisson, density, thickness)
    coords = _check_coords(coords, 3)
    T3, xy, area = _triangle_frame(coords)
    R = _element_transform(T3, 3)
    Dm = _plane_stress(young, poisson)
    Db = thickness**3 / 12.0 * Dm
    dx, dy = _tri_gradients(xy, area)

    Bm6 = np.zeros((3, 6))
    Bb9 = np.zeros((3, 9))
    for a in range(3):
        Bm6[:, 2 * a : 2 * a + 2] = [[dx[a], 0], [0, dy[a]], [dy[a], dx[a]]]
        Bb9[:, 3 * a : 3 * a + 3] = [[0, 0, -dx[a]], [0, dy[a], 0], [0, dx[a], -dy[a]]]
    Kmem = area * thickness * Bm6.T @ Dm @ Bm6
    Kbend = area * Bb9.T @ Db @ Bb9
    Bshear9, gstar = _tria_macneal_shear(xy, dx, dy, area, thickness, young, poisson)
    Kshear = area * Bshear9.T @ gstar @ Bshear9

    Klocal = np.zeros((18, 18))
    mem = np.array([0, 1, 6, 7, 12, 13])
    plate = np.array([2, 3, 4, 8, 9, 10, 14, 15, 16])
    Klocal[np.ix_(mem, mem)] += Kmem
    Klocal[np.ix_(plate, plate)] += Kbend + Kshear
    # Weak spin compatibility drilling penalty: Elem_Sh3_2026_05 lines 493-515.
    drill = np.zeros(18)
    for a in range(3):
        drill[mem[2 * a]] = -0.5 * dy[a]
        drill[mem[2 * a + 1]] = 0.5 * dx[a]
        drill[6 * a + 5] = -1.0 / 3.0
    Klocal += (1.0e-6 * Dm[2, 2] * thickness * area) * np.outer(drill, drill)
    Klocal = _symmetric(Klocal)

    Mlocal = _tria_mass(area, thickness, density)
    Bm = np.zeros((3, 18))
    Bm[:, mem] = Bm6
    Bb = np.zeros((3, 18))
    Bb[:, plate] = Bb9
    Bs = np.zeros((2, 18))
    Bs[:, plate] = Bshear9
    B = np.vstack((Bm, Bb, Bs)) @ R
    stress_mid, stress_top, stress_bottom = _stress_operators(
        B, Dm, gstar / thickness, thickness
    )
    return ShellResult(
        R.T @ Klocal @ R,
        R.T @ Mlocal @ R,
        B,
        stress_mid,
        stress_top,
        stress_bottom,
        area * thickness,
        _triangle_quality(xy, area),
    )


def cquad4_element(
    young: float, poisson: float, density: float, thickness: float, coords: np.ndarray
) -> ShellResult:
    """Return the active WheelLife ``Elem_Sh4_2026_05`` CQUAD4 matrices.

    This is its default branch: QM6 incompatible membrane, MITC4 plate/shear,
    and the area-weighted drilling stabilization.  See the MATLAB reference
    file cited in this module docstring, particularly ``qm6Membrane8`` and
    ``mitc4Plate12``.
    """
    _check_material(young, poisson, density, thickness)
    coords = _check_coords(coords, 4)
    T3, xy = _quad_frame(coords)
    R = _element_transform(T3, 4)
    Dm = _plane_stress(young, poisson)
    Db = thickness**3 / 12.0 * Dm
    Gs = 5.0 / 6.0 * young / (2.0 * (1.0 + poisson))
    Kmem = _qm6_membrane(xy, Dm, thickness)
    Kplate = _mitc4_plate(xy, Db, Gs, thickness)
    Klocal = np.zeros((24, 24))
    mem = np.array([0, 1, 6, 7, 12, 13, 18, 19])
    plate = np.array([2, 3, 4, 8, 9, 10, 14, 15, 16, 20, 21, 22])
    Klocal[np.ix_(mem, mem)] = Kmem
    Klocal[np.ix_(plate, plate)] = Kplate
    Klocal += _quad_drilling(xy, Dm, thickness)
    Klocal = _symmetric(Klocal)
    Mlocal, area = _quad_mass(xy, thickness, density)

    Bm8 = _qm6_recovery(xy, Dm, thickness)
    Bm = np.zeros((3, 24))
    Bm[:, mem] = Bm8
    Bb12, Bs12 = _mitc4_centroid_recovery(xy)
    Bb = np.zeros((3, 24))
    Bb[:, plate] = Bb12
    Bs = np.zeros((2, 24))
    Bs[:, plate] = Bs12
    B = np.vstack((Bm, Bb, Bs)) @ R
    stress_mid, stress_top, stress_bottom = _stress_operators(
        B, Dm, Gs * np.eye(2), thickness
    )
    # The MATLAB wrapper swaps CQUAD4 fibre labels for Nastran output.  The
    # direct element API exposes physical local +z/-z consistently instead.
    return ShellResult(
        R.T @ Klocal @ R,
        R.T @ Mlocal @ R,
        B,
        stress_mid,
        stress_top,
        stress_bottom,
        area * thickness,
        _quad_distortion(xy),
    )


def _plane_stress(E: float, nu: float) -> np.ndarray:
    return (
        E
        / (1.0 - nu**2)
        * np.array([[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]])
    )


def _check_material(E: float, nu: float, rho: float, t: float) -> None:
    if E <= 0 or rho < 0 or t <= 0 or not -1.0 < nu < 0.5:
        raise ValueError(
            "Require E > 0, density >= 0, thickness > 0, and -1 < nu < 0.5."
        )


def _check_coords(coords: np.ndarray, count: int) -> np.ndarray:
    coords = np.asarray(coords, dtype=float)
    if coords.shape != (count, 3):
        raise ValueError(f"coords must have shape ({count}, 3).")
    return coords


def _triangle_frame(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    ex = coords[1] - coords[0]
    ex /= np.linalg.norm(ex)
    ez = np.cross(coords[1] - coords[0], coords[2] - coords[0])
    norm = np.linalg.norm(ez)
    if norm < 1.0e-14:
        raise ValueError("Degenerate CTRIA3 geometry.")
    ez /= norm
    ey = np.cross(ez, ex)
    T3 = np.vstack((ex, ey, ez))
    xy = ((T3 @ (coords - coords[0]).T).T)[:, :2]
    area = abs(_cross2(xy[1] - xy[0], xy[2] - xy[0])) / 2.0
    return T3, xy, area


def _quad_frame(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ex = (coords[1] - coords[0]) + (coords[2] - coords[3])
    ex /= np.linalg.norm(ex)
    ez = np.cross(coords[1] - coords[0], coords[3] - coords[0]) + np.cross(
        coords[2] - coords[1], coords[3] - coords[2]
    )
    if np.linalg.norm(ez) < 1.0e-14:
        raise ValueError("Degenerate CQUAD4 geometry.")
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    T3 = np.vstack((ex, ey, ez))
    return T3, ((T3 @ (coords - coords.mean(axis=0)).T).T)[:, :2]


def _element_transform(T3: np.ndarray, nodes: int) -> np.ndarray:
    block = np.zeros((6, 6))
    block[:3, :3] = T3
    block[3:, 3:] = T3
    return np.kron(np.eye(nodes), block)


def _tri_gradients(xy: np.ndarray, area: float) -> tuple[np.ndarray, np.ndarray]:
    x, y = xy.T
    return np.array([y[1] - y[2], y[2] - y[0], y[0] - y[1]]) / (2 * area), np.array(
        [x[2] - x[1], x[0] - x[2], x[1] - x[0]]
    ) / (2 * area)


def _tria_macneal_shear(xy, dx, dy, area, t, E, nu):
    edges = ((0, 1), (1, 2), (2, 0))
    bedge = np.zeros((3, 9))
    H = np.zeros((3, 3))
    targets = []
    eq = []
    for e, (i, j) in enumerate(edges):
        v = xy[j] - xy[i]
        length = np.linalg.norm(v)
        tangent = v / length
        normal = np.array([-tangent[1], tangent[0]])
        row = np.zeros(9)
        for a in range(3):
            row[3 * a] = tangent[0] * dx[a] + tangent[1] * dy[a]
        for a in (i, j):
            row[3 * a + 1] += 0.5 * tangent[1]
            row[3 * a + 2] -= 0.5 * tangent[0]
        bedge[e] = row
        H[e] = [tangent[0], tangent[1], 1.0]
        height = 2 * area / length
        targets.append(height**2 / (E * t**2))
        eq.append([normal[0] ** 2, 2 * normal[0] * normal[1], normal[1] ** 2])
    Bq = np.linalg.solve(H, bedge)
    Z = np.linalg.solve(np.asarray(eq), np.asarray(targets))
    Z = np.array([[Z[0], Z[1]], [Z[1], Z[2]]])
    Gs = 5 / 6 * E / (2 * (1 + nu)) * t * np.eye(2)
    gstar = np.linalg.inv(np.linalg.inv(Gs) + Z)
    return Bq[:2], _symmetric(gstar)


def _tria_mass(area, t, rho):
    scalar = area * rho * t / 12 * np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2.0]])
    rotational = area * rho * t**3 / 144 * np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2.0]])
    M = np.zeros((18, 18))
    for a in range(3):
        for b in range(3):
            M[6 * a : 6 * a + 3, 6 * b : 6 * b + 3] = scalar[a, b] * np.eye(3)
            M[6 * a + 3 : 6 * a + 6, 6 * b + 3 : 6 * b + 6] = rotational[a, b] * np.eye(
                3
            )
    return M


def _q4(xi, eta):
    N = 0.25 * np.array(
        [
            (1 - xi) * (1 - eta),
            (1 + xi) * (1 - eta),
            (1 + xi) * (1 + eta),
            (1 - xi) * (1 + eta),
        ]
    )
    return (
        N,
        0.25 * np.array([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)]),
        0.25 * np.array([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi]),
    )


def _q4_derivatives(xy, xi, eta):
    N, dx, de = _q4(xi, eta)
    J = np.array([[dx @ xy[:, 0], dx @ xy[:, 1]], [de @ xy[:, 0], de @ xy[:, 1]]])
    det = np.linalg.det(J)
    if det <= 1e-14:
        raise ValueError("CQUAD4 has non-positive Jacobian.")
    dxy = np.linalg.solve(J, np.vstack((dx, de)))
    return N, dxy[0], dxy[1], det, J


def _qm6_membrane(xy, D, t):
    g = 1 / np.sqrt(3)
    Kqq = np.zeros((8, 8))
    Kqa = np.zeros((8, 4))
    Kaa = np.zeros((4, 4))
    _, _, _, _, J0 = _q4_derivatives(xy, 0, 0)
    iJ0 = np.linalg.inv(J0)
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        _, dx, dy, det, _ = _q4_derivatives(xy, xi, eta)
        B = _membrane_b(dx, dy)
        A = _qm6_internal(iJ0, xi, eta)
        Kqq += B.T @ D @ B * det * t
        Kqa += B.T @ D @ A * det * t
        Kaa += A.T @ D @ A * det * t
    return _symmetric(Kqq - Kqa @ np.linalg.solve(Kaa, Kqa.T))


def _membrane_b(dx, dy):
    B = np.zeros((3, 8))
    for a in range(4):
        B[:, 2 * a : 2 * a + 2] = [[dx[a], 0], [0, dy[a]], [dy[a], dx[a]]]
    return B


def _qm6_internal(iJ, xi, eta):
    g1 = iJ @ np.array([-2 * xi, 0.0])
    g2 = iJ @ np.array([0.0, -2 * eta])
    A = np.zeros((3, 4))
    A[:, :2] = [[g1[0], 0], [0, g1[1]], [g1[1], g1[0]]]
    A[:, 2:] = [[g2[0], 0], [0, g2[1]], [g2[1], g2[0]]]
    return A


def _mitc4_plate(xy, Db, G, t):
    g = 1 / np.sqrt(3)
    Kb = np.zeros((12, 12))
    Ks = np.zeros((12, 12))
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        _, dx, dy, det, J = _q4_derivatives(xy, xi, eta)
        Bb = np.zeros((3, 12))
        for a in range(4):
            Bb[:, 3 * a : 3 * a + 3] = [
                [0, 0, -dx[a]],
                [0, dy[a], 0],
                [0, dx[a], -dy[a]],
            ]
        Kb += Bb.T @ Db @ Bb * det
    exiA, _ = _mitc_cov(xy, 0, -1)
    exiC, _ = _mitc_cov(xy, 0, 1)
    _, eetaB = _mitc_cov(xy, 1, 0)
    _, eetaD = _mitc_cov(xy, -1, 0)
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        _, _, _, det, J = _q4_derivatives(xy, xi, eta)
        Exi = 0.5 * (1 - eta) * exiA + 0.5 * (1 + eta) * exiC
        Eeta = 0.5 * (1 + xi) * eetaB + 0.5 * (1 - xi) * eetaD
        Bs = np.linalg.solve(J, np.eye(2)).T @ np.vstack((Exi, Eeta))
        Ks += Bs.T @ (G * t * np.eye(2)) @ Bs * det
    return _symmetric(Kb + Ks)


def _mitc_cov(xy, xi, eta):
    N, dx, dy, _, J = _q4_derivatives(xy, xi, eta)
    gx = np.zeros(12)
    gy = np.zeros(12)
    for a in range(4):
        gx[3 * a] = dx[a]
        gx[3 * a + 2] = N[a]
        gy[3 * a] = dy[a]
        gy[3 * a + 1] = -N[a]
    cov = J @ np.vstack((gx, gy))
    return cov[0], cov[1]


def _mitc4_centroid_recovery(xy):
    _, dx, dy, _, J = _q4_derivatives(xy, 0, 0)
    Bb = np.zeros((3, 12))
    for a in range(4):
        Bb[:, 3 * a : 3 * a + 3] = [[0, 0, -dx[a]], [0, dy[a], 0], [0, dx[a], -dy[a]]]
    a, _ = _mitc_cov(xy, 0, -1)
    c, _ = _mitc_cov(xy, 0, 1)
    _, b = _mitc_cov(xy, 1, 0)
    _, d = _mitc_cov(xy, -1, 0)
    Bs = np.linalg.solve(J, np.eye(2)).T @ np.vstack(((a + c) / 2, (b + d) / 2))
    return Bb, Bs


def _qm6_recovery(xy, D, t):
    g = 1 / np.sqrt(3)
    _, _, _, _, J0 = _q4_derivatives(xy, 0, 0)
    iJ0 = np.linalg.inv(J0)
    Kqa = np.zeros((8, 4))
    Kaa = np.zeros((4, 4))
    parts = []
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        _, dx, dy, det, _ = _q4_derivatives(xy, xi, eta)
        B = _membrane_b(dx, dy)
        A = _qm6_internal(iJ0, xi, eta)
        parts.append((B, A))
        Kqa += B.T @ D @ A * det * t
        Kaa += A.T @ D @ A * det * t
    correction = -np.linalg.solve(Kaa, Kqa.T)
    return sum(B + A @ correction for B, A in parts) / 4


def _quad_mass(xy, t, rho):
    g = 1 / np.sqrt(3)
    m4 = np.zeros((4, 4))
    area = 0.0
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        N, _, _, det, _ = _q4_derivatives(xy, xi, eta)
        m4 += np.outer(N, N) * det
        area += det
    M = np.zeros((24, 24))
    rotary_inertia = rho * t**3 / 12
    for a in range(4):
        for b in range(4):
            M[6 * a : 6 * a + 3, 6 * b : 6 * b + 3] += rho * t * m4[a, b] * np.eye(3)
            M[6 * a + 3 : 6 * a + 5, 6 * b + 3 : 6 * b + 5] += (
                rotary_inertia * m4[a, b] * np.eye(2)
            )
    return _symmetric(M), area


def _quad_drilling(xy, D, t):
    K = np.zeros((24, 24))
    scale = 2e-4 * D[2, 2] * t
    for i, (xi, eta) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
        _, dx, dy, _, _ = _q4_derivatives(xy, xi, eta)
        row = np.zeros(24)
        for a in range(4):
            row[6 * a] = -0.5 * dy[a]
            row[6 * a + 1] = 0.5 * dx[a]
        row[6 * i + 5] = -1.0
        previous = xy[i] - xy[(i + 1) % 4]
        following = xy[(i + 1) % 4] - xy[i]
        weight = 0.5 * abs(_cross2(previous, following))
        K += scale * weight * np.outer(row, row)
    return _symmetric(K)


def _stress_operators(B, Dm, Gs, t):
    material = np.zeros((6, 5))
    material[0:2, 0:3] = Dm[:2]
    material[3, 0:3] = Dm[2]
    material[4:, 3:] = Gs

    def at(z):
        return (
            material
            @ np.block(
                [
                    [np.eye(3), z * np.eye(3), np.zeros((3, 2))],
                    [np.zeros((2, 3)), np.zeros((2, 3)), np.eye(2)],
                ]
            )
            @ B
        )

    return at(0.0), at(t / 2), at(-t / 2)


def _triangle_quality(xy, area):
    lengths = np.array(
        [
            np.linalg.norm(xy[1] - xy[0]),
            np.linalg.norm(xy[2] - xy[1]),
            np.linalg.norm(xy[0] - xy[2]),
        ]
    )
    return 4 * np.sqrt(3) * area / (lengths @ lengths)


def _quad_distortion(xy):
    _, _, _, det, _ = _q4_derivatives(xy, 0, 0)
    return det / max(
        sum(
            abs(_cross2(xy[(i + 1) % 4] - xy[i], xy[(i + 2) % 4] - xy[i]))
            for i in range(4)
        )
        / 4,
        np.finfo(float).eps,
    )


def _symmetric(matrix):
    return 0.5 * (matrix + matrix.T)


def _cross2(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])
