#!/usr/bin/env python3
"""
Prototype/test implementation for a CPENTA6 formulation candidate:

    rectangular-side-face projected axial shear
    + condensed direct-normal enhanced assumed strain (EAS) modes

The script can be run directly on the attached single-element BDF/PCH pair:

    python penta6_rect_face_sri_eas_test.py \
        --bdf 06_cpenta6_single_straight_v2.bdf \
        --pch 06_cpenta6_single_straight_v2.pch

Default candidate tested here:
    face weights : equal weights for the three rectangular side faces
    EAS modes    : diag3 = [eps_xx*(r-1/3), eps_yy*(s-1/3), eps_zz*zeta] / detJ

Also useful:
    --face-weights fitted --diag-factor 1.129736

This is a research/prototype element, not a claim that the formulation is the
actual MSC Nastran implementation.
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


# -----------------------------------------------------------------------------
# Basic Nastran small-field parsing helpers for the attached deck style.
# -----------------------------------------------------------------------------


def nastran_float(text: str | None) -> float | None:
    """Parse ordinary or compact Nastran floats, e.g. '7.85-9'."""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    s = s.replace("D", "E").replace("d", "E")
    try:
        return float(s)
    except ValueError:
        match = re.match(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))([+-]\d+)$", s)
        if match:
            return float(match.group(1) + "E" + match.group(2))
        raise


def fixed_fields(line: str) -> list[str]:
    """Return 8-character Nastran small fields. Comma-free fixed format only."""
    raw = line.rstrip("\n")
    if "," in raw:
        return [field.strip() for field in raw.split(",")]
    return [raw[0:8].strip()] + [raw[i : i + 8].strip() for i in range(8, len(raw), 8)]


def field(fields: list[str], index: int) -> str:
    return fields[index] if index < len(fields) else ""


@dataclass(frozen=True)
class SinglePentaDeck:
    young: float
    poisson: float
    density: float | None
    node_ids: tuple[int, int, int, int, int, int]
    coords: np.ndarray  # shape (6, 3), CPENTA node order


def read_single_cpenta6_bdf(path: str | Path) -> SinglePentaDeck:
    """Read one CPENTA6, PSOLID, MAT1, and GRID set from a simple BDF."""
    path = Path(path)
    grids: dict[int, np.ndarray] = {}
    ps_to_mat: dict[int, int] = {}
    mats: dict[int, tuple[float, float, float | None]] = {}
    cpenta_pid: int | None = None
    cpenta_nodes: tuple[int, int, int, int, int, int] | None = None

    for raw in path.read_text().splitlines():
        if not raw.strip() or raw.lstrip().startswith("$"):
            continue
        fields = fixed_fields(raw)
        card = field(fields, 0).upper().rstrip("*")

        if card == "GRID":
            gid = int(field(fields, 1))
            x = nastran_float(field(fields, 3))
            y = nastran_float(field(fields, 4))
            z = nastran_float(field(fields, 5))
            if x is None or y is None or z is None:
                raise ValueError(f"Could not parse GRID coordinates from line: {raw!r}")
            grids[gid] = np.array([x, y, z], dtype=float)

        elif card == "CPENTA":
            cpenta_pid = int(field(fields, 2))
            cpenta_nodes = tuple(int(field(fields, i)) for i in range(3, 9))  # type: ignore[assignment]

        elif card == "PSOLID":
            pid = int(field(fields, 1))
            mid = int(field(fields, 2))
            ps_to_mat[pid] = mid

        elif card == "MAT1":
            mid = int(field(fields, 1))
            young = nastran_float(field(fields, 2))
            shear = nastran_float(field(fields, 3))
            poisson = nastran_float(field(fields, 4))
            density = nastran_float(field(fields, 5))
            if young is None:
                raise ValueError("This prototype expects MAT1 E to be provided.")
            if poisson is None:
                if shear is None:
                    raise ValueError("This prototype expects MAT1 NU or G to be provided.")
                poisson = young / (2.0 * shear) - 1.0
            mats[mid] = (young, poisson, density)

    if cpenta_pid is None or cpenta_nodes is None:
        raise ValueError("No CPENTA card found.")
    if cpenta_pid not in ps_to_mat:
        raise ValueError(f"No PSOLID found for PID {cpenta_pid}.")
    mid = ps_to_mat[cpenta_pid]
    if mid not in mats:
        raise ValueError(f"No MAT1 found for MID {mid}.")

    coords = np.vstack([grids[nid] for nid in cpenta_nodes])
    young, poisson, density = mats[mid]
    return SinglePentaDeck(young, poisson, density, cpenta_nodes, coords)


# -----------------------------------------------------------------------------
# PCH DMIG stiffness parser.
# -----------------------------------------------------------------------------


_DMIG_VALUE = re.compile(
    r"^\*\s+(\d+)\s+(\d)\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)E[+-]\d+)",
    re.IGNORECASE,
)


def read_dmig_from_pch(path: str | Path, dmig_name: str, node_order: Iterable[int]) -> np.ndarray:
    """Read a real symmetric GRID/component DMIG from an MSC/Nastran PCH file."""
    node_order = tuple(node_order)
    index = {(gid, comp): 3 * i + (comp - 1) for i, gid in enumerate(node_order) for comp in (1, 2, 3)}
    n = 3 * len(node_order)
    out = np.zeros((n, n), dtype=float)

    in_matrix = False
    current_col: int | None = None

    for line in Path(path).read_text().splitlines():
        if line.startswith("DMIG    "):
            parts = line.split()
            in_matrix = len(parts) > 1 and parts[1] == dmig_name
            current_col = None
            continue
        if not in_matrix:
            continue

        if line.startswith("DMIG*"):
            parts = line.split()
            if len(parts) >= 4 and parts[1] == dmig_name:
                key = (int(parts[2]), int(parts[3]))
                current_col = index.get(key)
            continue

        if line.lstrip().startswith("*") and current_col is not None:
            match = _DMIG_VALUE.match(line)
            if not match:
                continue
            row_key = (int(match.group(1)), int(match.group(2)))
            row = index.get(row_key)
            if row is None:
                continue
            value = float(match.group(3).replace("D", "E"))
            out[row, current_col] = value
            out[current_col, row] = value

    return out


# -----------------------------------------------------------------------------
# Element algebra.
# -----------------------------------------------------------------------------


TRI_3 = (
    (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0),
    (2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0),
    (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0),
)
ZETA_2 = ((-1.0 / math.sqrt(3.0), 1.0), (1.0 / math.sqrt(3.0), 1.0))


def elasticity_matrix(young: float, poisson: float) -> np.ndarray:
    if young <= 0.0:
        raise ValueError("young must be positive.")
    if not (-1.0 < poisson < 0.5):
        raise ValueError("poisson must be in (-1, 0.5).")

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
        ],
        dtype=float,
    )


def normalize(vec: np.ndarray, what: str) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        raise ValueError(f"Degenerate vector while computing {what}.")
    return vec / norm


def local_axes_for_penta6(coords_global: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Return local coordinates and axes.

    axes rows are [e1, e2, e3]. Local displacement components are u_l = axes @ u_g.
    """
    bottom_centroid = coords_global[:3].mean(axis=0)
    top_centroid = coords_global[3:].mean(axis=0)
    e3 = normalize(top_centroid - bottom_centroid, "penta axial direction")

    trial_edges = (coords_global[1] - coords_global[0], coords_global[2] - coords_global[0])
    e1 = None
    for edge in trial_edges:
        projected = edge - np.dot(edge, e3) * e3
        if np.linalg.norm(projected) > 1.0e-14:
            e1 = normalize(projected, "penta transverse e1")
            break
    if e1 is None:
        raise ValueError("Could not build transverse local axis e1.")

    e2 = normalize(np.cross(e3, e1), "penta transverse e2")
    axes = np.vstack([e1, e2, e3])
    origin = bottom_centroid
    coords_local = (coords_global - origin) @ axes.T
    return coords_local, axes


def block_diag_3(block: np.ndarray, count: int) -> np.ndarray:
    out = np.zeros((3 * count, 3 * count), dtype=float)
    for i in range(count):
        out[3 * i : 3 * i + 3, 3 * i : 3 * i + 3] = block
    return out


def shape_penta6(r: float, s: float, zeta: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Shape functions and parent derivatives for CPENTA node order 1-2-3-4-5-6."""
    L = np.array([1.0 - r - s, r, s], dtype=float)
    dLdr = np.array([-1.0, 1.0, 0.0], dtype=float)
    dLds = np.array([-1.0, 0.0, 1.0], dtype=float)

    N = np.empty(6, dtype=float)
    dNdr = np.empty(6, dtype=float)
    dNds = np.empty(6, dtype=float)
    dNdz = np.empty(6, dtype=float)

    for i in range(3):
        N[i] = 0.5 * (1.0 - zeta) * L[i]
        dNdr[i] = 0.5 * (1.0 - zeta) * dLdr[i]
        dNds[i] = 0.5 * (1.0 - zeta) * dLds[i]
        dNdz[i] = -0.5 * L[i]

        j = i + 3
        N[j] = 0.5 * (1.0 + zeta) * L[i]
        dNdr[j] = 0.5 * (1.0 + zeta) * dLdr[i]
        dNds[j] = 0.5 * (1.0 + zeta) * dLds[i]
        dNdz[j] = 0.5 * L[i]

    return N, dNdr, dNds, dNdz


def penta6_B(coords_local: np.ndarray, r: float, s: float, zeta: float) -> tuple[np.ndarray, float]:
    """Return standard compatible B and detJ in local coordinates."""
    _, dNdr, dNds, dNdz = shape_penta6(r, s, zeta)
    J = np.vstack([dNdr @ coords_local, dNds @ coords_local, dNdz @ coords_local])
    det_j = float(np.linalg.det(J))
    if det_j <= 0.0:
        raise ValueError(f"Non-positive detJ={det_j:g} at r={r:g}, s={s:g}, zeta={zeta:g}.")

    dNxyz = np.linalg.solve(J, np.vstack([dNdr, dNds, dNdz]))
    Nx, Ny, Nz = dNxyz

    B = np.zeros((6, 18), dtype=float)
    for i in range(6):
        c = 3 * i
        B[0, c] = Nx[i]
        B[1, c + 1] = Ny[i]
        B[2, c + 2] = Nz[i]
        B[3, c] = Ny[i]
        B[3, c + 1] = Nx[i]
        B[4, c + 1] = Nz[i]
        B[4, c + 2] = Ny[i]
        B[5, c] = Nz[i]
        B[5, c + 2] = Nx[i]
    return B, det_j


@dataclass(frozen=True)
class GaussPoint:
    r: float
    s: float
    zeta: float
    weight: float
    det_j: float
    B: np.ndarray


def volume_gauss_points(coords_local: np.ndarray) -> list[GaussPoint]:
    points: list[GaussPoint] = []
    for zeta, wz in ZETA_2:
        for r, s, wt in TRI_3:
            B, det_j = penta6_B(coords_local, r, s, zeta)
            points.append(GaussPoint(r, s, zeta, wt * wz, det_j, B))
    return points


def direct_normal_eas_matrix(gp: GaussPoint, mode_set: str) -> np.ndarray | None:
    """
    Enhanced direct-normal strain matrix M_g.

    diag3:
        eps_xx=(r-1/3)/J, eps_yy=(s-1/3)/J, eps_zz=zeta/J

    tri5_optional:
        diag3 plus two coupled normal modes from the MD note:
        eps_yy=eps_zz=(r-1/3)*zeta/J and eps_xx=eps_zz=(s-1/3)*zeta/J

    min5_old:
        Older exploratory 5-mode set used during triage:
        eps_xx=(r-1/3)/J and (s-1/3)/J,
        eps_yy=(r-1/3)/J and (s-1/3)/J,
        eps_zz=zeta/J.
    """
    if mode_set == "none":
        return None

    pr = gp.r - 1.0 / 3.0
    ps = gp.s - 1.0 / 3.0
    z = gp.zeta
    inv_j = 1.0 / gp.det_j

    if mode_set == "diag3":
        M = np.zeros((6, 3), dtype=float)
        M[0, 0] = pr * inv_j
        M[1, 1] = ps * inv_j
        M[2, 2] = z * inv_j
        return M

    if mode_set == "tri5_optional":
        M = np.zeros((6, 5), dtype=float)
        M[0, 0] = pr * inv_j
        M[1, 1] = ps * inv_j
        M[2, 2] = z * inv_j
        M[1, 3] = pr * z * inv_j
        M[2, 3] = pr * z * inv_j
        M[0, 4] = ps * z * inv_j
        M[2, 4] = ps * z * inv_j
        return M

    if mode_set == "min5_old":
        M = np.zeros((6, 5), dtype=float)
        M[0, 0] = pr * inv_j
        M[0, 1] = ps * inv_j
        M[1, 2] = pr * inv_j
        M[1, 3] = ps * inv_j
        M[2, 4] = z * inv_j
        return M

    raise ValueError(f"Unknown EAS mode set {mode_set!r}.")


def side_face_area(coords_local: np.ndarray, bottom_i: int, bottom_j: int) -> float:
    """Quadrilateral side face area by two triangles. bottom_i/bottom_j are 0-based lower nodes."""
    top_i = bottom_i + 3
    top_j = bottom_j + 3
    p0, p1, p2, p3 = coords_local[bottom_i], coords_local[bottom_j], coords_local[top_j], coords_local[top_i]
    return 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0)) + 0.5 * np.linalg.norm(np.cross(p2 - p0, p3 - p0))


def rectangular_face_project_axial_shear(
    coords_local: np.ndarray,
    gps: list[GaussPoint],
    face_weights: str = "equal",
    diagonal_face_factor: float = 1.129736,
    gamma_xy_treatment: str = "full",
) -> list[np.ndarray]:
    """
    Replace gamma_yz and gamma_xz by a rectangular-side-face projection.

    Strain row order is:
        0 eps_xx, 1 eps_yy, 2 eps_zz, 3 gamma_xy, 4 gamma_yz, 5 gamma_xz

    Projection equation:
        p_a = average_on_face_a(q_x * B_gamma_xz + q_y * B_gamma_yz)
        Gbar = inv(sum w_a q_a q_a^T) * sum w_a q_a p_a

    Then:
        B_gamma_xz <- Gbar[0, :]
        B_gamma_yz <- Gbar[1, :]
    """
    Bhat = [gp.B.copy() for gp in gps]

    # Each tuple is: edge midpoint in parent triangle, lower-edge node pair (0-based).
    # face 1: edge 2-3, face 2: edge 3-1, face 3: edge 1-2.
    faces = (
        ((0.5, 0.5), (1, 2)),
        ((0.0, 0.5), (2, 0)),
        ((0.5, 0.0), (0, 1)),
    )

    normal_matrix = np.zeros((2, 2), dtype=float)
    rhs = np.zeros((2, 18), dtype=float)

    for face_index, ((r_mid, s_mid), (i, j)) in enumerate(faces):
        edge_xy = coords_local[j, :2] - coords_local[i, :2]
        q = normalize(edge_xy, f"side-face {face_index + 1} in-plane edge tangent")

        if face_weights == "equal":
            w_face = 1.0
        elif face_weights == "edge":
            w_face = float(np.linalg.norm(edge_xy))
        elif face_weights == "area":
            w_face = side_face_area(coords_local, i, j)
        elif face_weights == "fitted":
            # Diagnostic only for the attached right-triangle prism: give the diagonal
            # side face a separate weight. Do not generalize this blindly.
            w_face = diagonal_face_factor if face_index == 0 else 1.0
        else:
            raise ValueError(f"Unknown face weighting rule {face_weights!r}.")

        projected_row = np.zeros(18, dtype=float)
        for zeta, wz in ZETA_2:
            B_face, _ = penta6_B(coords_local, r_mid, s_mid, zeta)
            projected_row += 0.5 * wz * (q[0] * B_face[5, :] + q[1] * B_face[4, :])

        normal_matrix += w_face * np.outer(q, q)
        rhs += w_face * q[:, None] * projected_row[None, :]

    Gbar = np.linalg.solve(normal_matrix, rhs)
    B_gamma_xz = Gbar[0, :]
    B_gamma_yz = Gbar[1, :]

    for B in Bhat:
        B[5, :] = B_gamma_xz
        B[4, :] = B_gamma_yz

    if gamma_xy_treatment == "full":
        pass
    elif gamma_xy_treatment == "layer_avg":
        for zeta, _ in ZETA_2:
            indices = [i for i, gp in enumerate(gps) if abs(gp.zeta - zeta) < 1.0e-14]
            total = sum(gps[i].weight * gps[i].det_j for i in indices)
            avg = sum(Bhat[i][3, :] * gps[i].weight * gps[i].det_j for i in indices) / total
            for i in indices:
                Bhat[i][3, :] = avg
    elif gamma_xy_treatment == "global_avg":
        total = sum(gp.weight * gp.det_j for gp in gps)
        avg = sum(Bhat[i][3, :] * gp.weight * gp.det_j for i, gp in enumerate(gps)) / total
        for B in Bhat:
            B[3, :] = avg
    else:
        raise ValueError(f"Unknown gamma_xy treatment {gamma_xy_treatment!r}.")

    return Bhat


def assemble_stiffness(B_list: list[np.ndarray], gps: list[GaussPoint], D: np.ndarray, eas: str) -> np.ndarray:
    Kuu = np.zeros((18, 18), dtype=float)

    M0 = direct_normal_eas_matrix(gps[0], eas)
    if M0 is None:
        for B, gp in zip(B_list, gps):
            Kuu += B.T @ D @ B * gp.weight * gp.det_j
        return 0.5 * (Kuu + Kuu.T)

    n_alpha = M0.shape[1]
    Kua = np.zeros((18, n_alpha), dtype=float)
    Kaa = np.zeros((n_alpha, n_alpha), dtype=float)

    for B, gp in zip(B_list, gps):
        M = direct_normal_eas_matrix(gp, eas)
        assert M is not None
        wt = gp.weight * gp.det_j
        Kuu += B.T @ D @ B * wt
        Kua += B.T @ D @ M * wt
        Kaa += M.T @ D @ M * wt

    K = Kuu - Kua @ np.linalg.solve(Kaa, Kua.T)
    return 0.5 * (K + K.T)


def penta6_full_integration_stiffness_local(young: float, poisson: float, coords_local: np.ndarray) -> np.ndarray:
    D = elasticity_matrix(young, poisson)
    gps = volume_gauss_points(coords_local)
    return assemble_stiffness([gp.B for gp in gps], gps, D, eas="none")


def penta6_rect_face_sri_eas_stiffness_local(
    young: float,
    poisson: float,
    coords_local: np.ndarray,
    face_weights: str = "equal",
    diagonal_face_factor: float = 1.129736,
    eas: str = "diag3",
    gamma_xy_treatment: str = "full",
) -> np.ndarray:
    D = elasticity_matrix(young, poisson)
    gps = volume_gauss_points(coords_local)
    Bhat = rectangular_face_project_axial_shear(
        coords_local,
        gps,
        face_weights=face_weights,
        diagonal_face_factor=diagonal_face_factor,
        gamma_xy_treatment=gamma_xy_treatment,
    )
    return assemble_stiffness(Bhat, gps, D, eas=eas)


def to_global_stiffness(K_local: np.ndarray, axes: np.ndarray, n_nodes: int = 6) -> np.ndarray:
    # u_local = T * u_global, with T blocks equal to axes.
    T = block_diag_3(axes, n_nodes)
    return T.T @ K_local @ T


def relative_frobenius(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A - B) / np.linalg.norm(B))


def print_matrix_diagnostics(label: str, K: np.ndarray, K_ref: np.ndarray | None = None) -> None:
    print(f"\n{label}")
    print("-" * len(label))
    print(f"symmetry max abs  : {np.max(np.abs(K - K.T)):.6e}")
    print(f"row-sum max abs   : {np.max(np.abs(K.sum(axis=1))):.6e}")
    eig = np.linalg.eigvalsh(0.5 * (K + K.T))
    print("eig first 10      :", np.array2string(eig[:10], precision=6, suppress_small=False))
    print("diag first 6      :", np.array2string(np.diag(K)[:6], precision=6, suppress_small=False))
    if K_ref is not None:
        print(f"rel Frobenius diff: {relative_frobenius(K, K_ref):.9f}")
        print(f"max abs diff      : {np.max(np.abs(K - K_ref)):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdf", default="06_cpenta6_single_straight_v2.bdf", help="Input BDF with one CPENTA6.")
    parser.add_argument("--pch", default="06_cpenta6_single_straight_v2.pch", help="Optional PCH with KAAX DMIG.")
    parser.add_argument("--dmig", default="KAAX", help="Stiffness DMIG name in PCH.")
    parser.add_argument(
        "--face-weights",
        default="equal",
        choices=("equal", "edge", "area", "fitted"),
        help="Rectangular side-face weighting rule.",
    )
    parser.add_argument(
        "--diag-factor",
        type=float,
        default=1.129736,
        help="Diagnostic weight for the diagonal side face when --face-weights=fitted.",
    )
    parser.add_argument(
        "--eas",
        default="diag3",
        choices=("none", "diag3", "tri5_optional", "min5_old"),
        help="Internal direct-normal EAS mode set.",
    )
    parser.add_argument(
        "--gamma-xy",
        default="full",
        choices=("full", "layer_avg", "global_avg"),
        help="Treatment of the in-plane triangular shear row gamma_xy.",
    )
    parser.add_argument("--save", default="", help="Optional .npy path for candidate stiffness.")
    args = parser.parse_args()

    deck = read_single_cpenta6_bdf(args.bdf)
    coords_local, axes = local_axes_for_penta6(deck.coords)

    K_full_local = penta6_full_integration_stiffness_local(deck.young, deck.poisson, coords_local)
    K_cand_local = penta6_rect_face_sri_eas_stiffness_local(
        deck.young,
        deck.poisson,
        coords_local,
        face_weights=args.face_weights,
        diagonal_face_factor=args.diag_factor,
        eas=args.eas,
        gamma_xy_treatment=args.gamma_xy,
    )

    K_full = to_global_stiffness(K_full_local, axes)
    K_cand = to_global_stiffness(K_cand_local, axes)

    K_msc = None
    pch = Path(args.pch)
    if pch.exists():
        K_msc = read_dmig_from_pch(pch, args.dmig, deck.node_ids)
        print_matrix_diagnostics(f"Reference PCH DMIG {args.dmig}", K_msc)

    print(f"\nDeck material: E={deck.young:g}, nu={deck.poisson:g}, rho={deck.density}")
    print("Node order    :", deck.node_ids)
    print("Local coords  :")
    print(np.array2string(coords_local, precision=8, suppress_small=True))

    print_matrix_diagnostics("Standard 2x3 full-integration CPENTA6", K_full, K_msc)
    print_matrix_diagnostics(
        f"Rect-face axial SRI + EAS candidate "
        f"[face_weights={args.face_weights}, eas={args.eas}, gamma_xy={args.gamma_xy}]",
        K_cand,
        K_msc,
    )

    if args.save:
        np.save(args.save, K_cand)
        print(f"\nSaved candidate stiffness to {args.save}")


if __name__ == "__main__":
    main()
