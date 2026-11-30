from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from pypolifemo import assemble
from pypolifemo.io import read_hb_matrix


ROTSPD = 100.0
DEFAULT_DENSITY = 7.85e-9


@dataclass(frozen=True)
class RingCase:
    family: str
    order: int
    quantity: str
    result_attr: str
    sign: float
    rel_tol: float
    abs_tol: float


@dataclass(frozen=True)
class RingStiffnessCase:
    family: str
    order: int
    quantity: str
    result_attr: str
    rel_tol: float
    abs_tol: float


RING_CASES = (
    RingCase("hexa8", 1, "stationary_gyro", "G", -1.0, 1e-10, 1e-16),
    RingCase("hexa8", 1, "rotating_coriolis", "C", 1.0, 1e-10, 1e-16),
    RingCase("penta6", 1, "stationary_gyro", "G", -1.0, 1e-10, 1e-16),
    RingCase("penta6", 1, "rotating_coriolis", "C", 1.0, 1e-10, 1e-16),
    pytest.param(
        RingCase("hexa20", 2, "stationary_gyro", "G", -1.0, 1e-10, 1e-16),
        marks=pytest.mark.xfail(
            reason="Current second-order gyroscopic matrix differs from ANSYS HB reference."
        ),
    ),
    pytest.param(
        RingCase("hexa20", 2, "rotating_coriolis", "C", 1.0, 1e-10, 1e-16),
        marks=pytest.mark.xfail(
            reason="Current second-order Coriolis matrix differs from ANSYS HB reference."
        ),
    ),
    pytest.param(
        RingCase("penta15", 2, "stationary_gyro", "G", -1.0, 1e-10, 1e-16),
        marks=pytest.mark.xfail(
            reason=(
                "Native Penta15 gyroscopic integration still differs from the "
                "ANSYS degenerate SOLID186 HB reference."
            )
        ),
    ),
    pytest.param(
        RingCase("penta15", 2, "rotating_coriolis", "C", 1.0, 1e-10, 1e-16),
        marks=pytest.mark.xfail(
            reason=(
                "Native Penta15 Coriolis integration still differs from the "
                "ANSYS degenerate SOLID186 HB reference."
            )
        ),
    ),
)


RING_STIFFNESS_CASES = (
    pytest.param(
        RingStiffnessCase("hexa8", 1, "spin_softening", "Krot", 1e-10, 1e-12),
        marks=pytest.mark.xfail(
            reason="Current Hexa8 spin-softening stiffness differs from ANSYS STIFF reference."
        ),
    ),
    pytest.param(
        RingStiffnessCase("penta6", 1, "spin_softening", "Krot", 1e-10, 1e-12),
        marks=pytest.mark.xfail(
            reason="Current Penta6 spin-softening stiffness differs from ANSYS STIFF reference."
        ),
    ),
    pytest.param(
        RingStiffnessCase("hexa20", 2, "spin_softening", "Krot", 1e-10, 1e-12),
        marks=pytest.mark.xfail(
            reason="Current Hexa20 spin-softening stiffness differs from ANSYS STIFF reference."
        ),
    ),
    pytest.param(
        RingStiffnessCase("penta15", 2, "spin_softening", "Krot", 1e-10, 1e-12),
        marks=pytest.mark.xfail(
            reason="Current Penta15 spin-softening stiffness differs from ANSYS STIFF reference."
        ),
    ),
)


@pytest.mark.parametrize("case", RING_CASES)
def test_ansys_ring_rotordynamic_matrix(case: RingCase, test_library: Path):
    deck = _read_ansys_cdb(test_library / f"ring_{case.family}.cdb")
    result = assemble(
        deck.nodes,
        deck.elements,
        np.array([deck.youngs_modulus]),
        np.array([deck.poisson_ratio]),
        np.array([deck.density]),
        gyro=True,
        order=case.order,
    )
    actual = getattr(result, case.result_attr)
    assert actual is not None

    reference = (
        read_hb_matrix(test_library / f"ring_{case.family}_{case.quantity}_damp.matrix")
        .tocsr()
        / ROTSPD
    )
    mapping = _read_ansys_mapping(
        test_library / f"ring_{case.family}_{case.quantity}_damp.mapping"
    )
    actual = _reorder_to_ansys_equation_order(actual.tocsr(), result.nodes, mapping)

    diff = case.sign * actual - reference
    rel_error = _sparse_norm(diff) / max(_sparse_norm(reference), np.finfo(float).tiny)
    max_abs = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    print(
        f"{case.family:8s} {case.quantity:17s} "
        f"rel={rel_error:.6e} max_abs={max_abs:.6e}"
    )

    assert rel_error <= case.rel_tol
    assert max_abs <= case.abs_tol


@pytest.mark.parametrize("case", RING_STIFFNESS_CASES)
def test_ansys_ring_rotating_stiffness_matrix(
    case: RingStiffnessCase, test_library: Path
):
    deck = _read_ansys_cdb(test_library / f"ring_{case.family}.cdb")
    with pytest.warns(UserWarning):
        result = assemble(
            deck.nodes,
            deck.elements,
            np.array([deck.youngs_modulus]),
            np.array([deck.poisson_ratio]),
            np.array([deck.density]),
            order=case.order,
            rotating_body=True,
            spin_speed=ROTSPD,
        )
    actual = getattr(result, case.result_attr)
    assert actual is not None

    reference = _read_ansys_additional_stiffness(
        test_library,
        case.family,
        case.quantity,
    )
    mapping = _read_ansys_mapping(
        test_library / f"ring_{case.family}_{case.quantity}_k_stiff.mapping"
    )
    actual = _reorder_to_ansys_equation_order(actual.tocsr(), result.nodes, mapping)

    diff = actual - reference
    rel_error = _sparse_norm(diff) / max(_sparse_norm(reference), np.finfo(float).tiny)
    max_abs = float(np.max(np.abs(diff.data))) if diff.nnz else 0.0
    print(
        f"{case.family:8s} {case.quantity:17s} "
        f"rel={rel_error:.6e} max_abs={max_abs:.6e}"
    )

    assert rel_error <= case.rel_tol
    assert max_abs <= case.abs_tol


@dataclass(frozen=True)
class _AnsysCdbDeck:
    nodes: np.ndarray
    elements: np.ndarray
    youngs_modulus: float
    poisson_ratio: float
    density: float


def _read_ansys_cdb(path: Path) -> _AnsysCdbDeck:
    lines = path.read_text(encoding="ascii", errors="ignore").splitlines()
    nodes: list[list[float]] = []
    elements: list[list[int]] = []
    youngs_modulus = 200000.0
    poisson_ratio = 0.3
    density = DEFAULT_DENSITY

    index = 0
    while index < len(lines):
        line = lines[index].strip()
        upper = line.upper()
        if upper.startswith("MPDATA"):
            fields = [field.strip() for field in line.split(",")]
            if len(fields) >= 7:
                value = float(fields[6].replace("D", "E"))
                label = fields[2].upper()
                if label == "EX":
                    youngs_modulus = value
                elif label == "NUXY":
                    poisson_ratio = value
                elif label == "DENS":
                    density = value
        elif upper.startswith("NBLOCK"):
            index = _read_nblock(lines, index + 2, nodes)
        elif upper.startswith("EBLOCK"):
            index = _read_eblock(lines, index + 2, elements)
        index += 1

    if not nodes:
        raise ValueError(f"{path} contains no NBLOCK nodes.")
    if not elements:
        raise ValueError(f"{path} contains no EBLOCK elements.")

    node_lookup = {
        int(row[0]): np.asarray(row[1:4], dtype=float).copy() for row in nodes
    }
    elements = [
        _normalize_ansys_solid186_row_by_geometry(element, node_lookup)
        if len(element) == 21
        else element
        for element in elements
    ]

    return _AnsysCdbDeck(
        nodes=_sorted_node_table(nodes),
        elements=np.asarray(elements, dtype=np.int64),
        youngs_modulus=youngs_modulus,
        poisson_ratio=poisson_ratio,
        density=density,
    )


def _sorted_node_table(nodes: list[list[float]]) -> np.ndarray:
    table = np.asarray(nodes, dtype=float)
    return table[np.argsort(table[:, 0], kind="stable"), :]


def _read_nblock(lines: list[str], index: int, nodes: list[list[float]]) -> int:
    while index < len(lines):
        fields = lines[index].strip().split()
        if not fields or fields[0] in {"N,", "-1"}:
            break
        if len(fields) >= 6:
            nodes.append(
                [
                    int(fields[0]),
                    float(fields[3].replace("D", "E")),
                    float(fields[4].replace("D", "E")),
                    float(fields[5].replace("D", "E")),
                ]
            )
        index += 1
    return index


def _read_eblock(lines: list[str], index: int, elements: list[list[int]]) -> int:
    pending: list[int] = []
    while index < len(lines):
        line = lines[index].strip()
        if not line or line.startswith("-1"):
            break
        pending.extend(int(field) for field in line.split())
        while len(pending) >= 19:
            node_count = pending[8]
            record_length = 11 + node_count
            if len(pending) < record_length:
                break
            record = pending[:record_length]
            del pending[:record_length]
            if node_count not in (8, 20):
                raise ValueError(f"Unsupported ANSYS solid node count {node_count}.")
            elements.append([record[10], *record[11:record_length]])
        index += 1
    return index


def _normalize_ansys_solid186_row_by_geometry(
    row: list[int], node_lookup: dict[int, np.ndarray]
) -> list[int]:
    raw = list(row)
    swapped = _solid186_to_polifemo_hexa20_row(raw[0], raw[1:])
    raw_error = _hexa20_midside_error(raw, node_lookup)
    swapped_error = _hexa20_midside_error(swapped, node_lookup)
    return swapped if swapped_error < raw_error else raw


def _solid186_to_polifemo_hexa20_row(eid: int, grids: list[int]) -> list[int]:
    # ANSYS SOLID186 stores vertical-edge midsides before top-edge midsides.
    # poliFEMo's Hexa20 shape functions expect bottom, top, then vertical.
    return [eid, *grids[0:12], *grids[16:20], *grids[12:16]]


def _hexa20_midside_error(
    row: list[int], node_lookup: dict[int, np.ndarray]
) -> float:
    grids = row[1:]
    coords = [node_lookup[int(node_id)] for node_id in grids]
    edge_pairs = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ]
    error = 0.0
    for midside_offset, (first, second) in enumerate(edge_pairs, start=8):
        expected = 0.5 * (coords[first] + coords[second])
        error += float(np.linalg.norm(coords[midside_offset] - expected))
    return error


def _read_ansys_mapping(path: Path) -> list[tuple[int, int]]:
    component_index = {"UX": 0, "UY": 1, "UZ": 2}
    rows: list[tuple[int, int]] = []
    for line in path.read_text(encoding="ascii", errors="ignore").splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 3 and fields[0].isdigit():
            rows.append((int(fields[1]), component_index[fields[2].upper()]))
    if not rows:
        raise ValueError(f"{path} contains no equation mapping rows.")
    return rows


def _read_ansys_additional_stiffness(
    test_library: Path, family: str, quantity: str
) -> sparse.csr_array:
    pure_mapping = _read_ansys_mapping(
        test_library / f"ring_{family}_pure_k_stiff.mapping"
    )
    quantity_mapping = _read_ansys_mapping(
        test_library / f"ring_{family}_{quantity}_k_stiff.mapping"
    )
    if pure_mapping != quantity_mapping:
        raise ValueError(f"{family} {quantity} stiffness mapping differs from pure K.")

    pure = _expand_symmetric_ansys_stiffness(
        read_hb_matrix(test_library / f"ring_{family}_pure_k_stiff.matrix").tocsr()
    )
    total = _expand_symmetric_ansys_stiffness(
        read_hb_matrix(test_library / f"ring_{family}_{quantity}_k_stiff.matrix").tocsr()
    )
    return (total - pure).tocsr()


def _expand_symmetric_ansys_stiffness(matrix: sparse.csr_array) -> sparse.csr_array:
    asymmetry = _sparse_norm(matrix - matrix.T)
    norm = _sparse_norm(matrix)
    if asymmetry <= 1e-12 * max(norm, np.finfo(float).tiny):
        return matrix
    diagonal = sparse.diags(matrix.diagonal(), format="csr")
    return (matrix + matrix.T - diagonal).tocsr()


def _reorder_to_ansys_equation_order(
    matrix: sparse.csr_array, nodes: np.ndarray, mapping: list[tuple[int, int]]
) -> sparse.csr_array:
    id_to_row = {int(node_id): row for row, node_id in enumerate(nodes[:, 0])}
    dofs = np.asarray(
        [id_to_row[node_id] * 3 + component for node_id, component in mapping],
        dtype=np.int64,
    )
    return matrix[dofs, :][:, dofs]


def _sparse_norm(matrix: sparse.spmatrix | sparse.sparray) -> float:
    return float(sparse.linalg.norm(matrix))
