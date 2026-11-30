from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
from scipy import sparse
from ..connections import (BoundaryCondition, Damper, LumpedMass,
                           ModelConnections, RBE2, RBE3, Spring)


@dataclasses.dataclass(frozen=True)
class BdfDeck:
    """Parsed Nastran solid/shell deck.

    ``element_types`` and ``shell_thickness`` are populated for CTRIA3/CQUAD4
    decks and can be passed straight to :func:`pypolifemo.assemble`.
    """

    bdf_path: Path
    nodes: np.ndarray
    elements: np.ndarray
    E: np.ndarray
    nu: np.ndarray
    rho: np.ndarray
    elem_material: np.ndarray
    order: int
    material_ids: np.ndarray
    element_types: tuple[str, ...] = ()
    shell_thickness: np.ndarray | None = None
    connections: ModelConnections | None = None


@dataclasses.dataclass(frozen=True)
class DmigMatrix:
    """Parsed Nastran DMIG matrix and its DOF table."""

    name: str
    form: int
    size: int
    dofs: np.ndarray
    matrix: sparse.csr_array


@dataclasses.dataclass
class _BulkCard:
    name: str
    fields: list[str]


@dataclasses.dataclass
class _SolidElement:
    eid: int
    pid: int
    type: str
    order: int
    poli_row: list[int]


_IMPLICIT_EXPONENT = re.compile(r"^([+-]?(?:\d+\.?\d*|\.\d+))([+-]\d+)$")


def read_structural_bdf(
    bdf_path: str | Path,
    *,
    default_material: tuple[float, float, float] | None = None,
) -> BdfDeck:
    """
    Read a fixed-field Nastran solid BDF validation deck.

    The reader supports the committed `TestLibrary` deck subset: ``GRID``,
    ``MAT1``, ``PSOLID``, ``CHEXA``, and ``CPENTA`` cards. CPENTA rows are
    converted to the repeated-node convention used by `poliFEMo`.

    Parameters
    ----------
    bdf_path : str or pathlib.Path
        Path to a Nastran bulk data file.

    Returns
    -------
    BdfDeck
        Parsed node table, element table, material arrays, element-material
        map, and detected element order.

    Raises
    ------
    FileNotFoundError
        If ``bdf_path`` does not exist.
    ValueError
        If required cards are missing or unsupported element orders are mixed.

    Examples
    --------
    >>> from pathlib import Path
    >>> from pypolifemo.io import read_solid_bdf
    >>> deck = read_solid_bdf(Path("..") / "TestLibrary" /
    ...                       "01_chexa8_single_straight.bdf")
    >>> deck.nodes.shape[1]
    4
    """
    bdf_path = Path(bdf_path)
    if not bdf_path.is_file():
        raise FileNotFoundError(f"BDF file not found: {bdf_path}")

    cards = _read_bulk_cards(bdf_path)
    nodes: list[list[float]] = []
    material_ids: list[int] = []
    youngs: list[float] = []
    poissons: list[float] = []
    densities: list[float] = []
    property_pid: list[int] = []
    property_mid: list[int] = []
    property_thickness: list[float] = []
    elements: list[_SolidElement] = []
    spcs = []; springs = []; dampers = []; masses = []; rbe2 = []; rbe3 = []
    pelas: dict[int, float] = {}; pdamp: dict[int, float] = {}

    for card in cards:
        name = card.name.upper()
        if name == "GRID":
            nodes.append(_parse_grid(card))
        elif name == "MAT1":
            mid, young, poisson, density = _parse_mat1(card)
            material_ids.append(mid)
            youngs.append(young)
            poissons.append(poisson)
            densities.append(density)
        elif name == "PSOLID":
            pid, mid = _parse_psolid(card)
            property_pid.append(pid)
            property_mid.append(mid)
            property_thickness.append(float("nan"))
        elif name == "PSHELL":
            pid, mid, thickness = _parse_pshell(card)
            property_pid.append(pid)
            property_mid.append(mid)
            property_thickness.append(thickness)
        elif name in {"CHEXA", "CPENTA"}:
            elements.append(_parse_solid_element(card))
        elif name in {"CTRIA3", "CQUAD4"}:
            elements.append(_parse_shell_element(card))
        elif name == "PELAS":
            pelas[_field_to_int(card.fields[0], "PELAS ID")] = _field_to_float(card.fields[1], "PELAS K")
        elif name == "PDAMP":
            pdamp[_field_to_int(card.fields[0], "PDAMP ID")] = _field_to_float(card.fields[1], "PDAMP B")
        elif name == "SPC":
            f = _require_fields(card, 3)
            grid = _field_to_int(f[1], "SPC grid")
            value = _optional_float(f[3]) if len(f) > 3 else 0.0
            for dof in str(f[2]):
                spcs.append(BoundaryCondition(grid, int(dof), value))
        elif name == "SPC1":
            f = _require_fields(card, 3)
            for grid in f[2:]:
                if grid.strip():
                    for dof in str(f[1]): spcs.append(BoundaryCondition(_field_to_int(grid, "SPC1 grid"), int(dof)))
        elif name in {"CELAS1", "CELAS2"}:
            f = _require_fields(card, 4); value = (pelas.get(_field_to_int(f[1], "CELAS1 PID")) if name == "CELAS1" else _field_to_float(f[1], "CELAS2 K"))
            if value is None: raise ValueError(f"{name} requires a defined PELAS property.")
            springs.append(Spring(_field_to_int(f[2], "CELAS grid 1"), _field_to_int(f[3], "CELAS component 1"), _field_to_int(f[4], "CELAS grid 2") if len(f)>4 and f[4].strip() else None, _field_to_int(f[5], "CELAS component 2") if len(f)>5 and f[5].strip() else None, value))
        elif name in {"CDAMP1", "CDAMP2"}:
            f = _require_fields(card, 4); value = (pdamp.get(_field_to_int(f[1], "CDAMP1 PID")) if name == "CDAMP1" else _field_to_float(f[1], "CDAMP2 B"))
            if value is None: raise ValueError(f"{name} requires a defined PDAMP property.")
            dampers.append(Damper(_field_to_int(f[2], "CDAMP grid 1"), _field_to_int(f[3], "CDAMP component 1"), _field_to_int(f[4], "CDAMP grid 2") if len(f)>4 and f[4].strip() else None, _field_to_int(f[5], "CDAMP component 2") if len(f)>5 and f[5].strip() else None, value))
        elif name == "RBE2":
            f = _require_fields(card, 4); rbe2.append(RBE2(_field_to_int(f[1], "RBE2 master"), tuple(_field_to_int(x,"RBE2 slave") for x in f[3:] if x.strip()), tuple(int(x) for x in str(f[2]))))
        elif name == "RBE3":
            f = _require_fields(card, 6)
            independent = tuple(_field_to_int(x, "RBE3 independent") for x in f[5:] if x.strip())
            rbe3.append(RBE3(_field_to_int(f[1], "RBE3 reference"), independent,
                             (_field_to_float(f[3], "RBE3 weight"),) * len(independent),
                             tuple(int(x) for x in str(f[4]))))
        elif name == "CONM2":
            f = _require_fields(card, 5); mass = _field_to_float(f[3], "CONM2 mass"); inertia = np.zeros((3,3));
            if len(f) >= 13:
                vals = [_field_to_float(x,"CONM2 inertia") for x in f[7:13]]
                inertia[:] = [[vals[0], vals[1], vals[3]], [vals[1], vals[2], vals[4]], [vals[3], vals[4], vals[5]]]
            masses.append(LumpedMass(_field_to_int(f[1], "CONM2 grid"), (mass, mass, mass), inertia))

    if not nodes:
        raise ValueError(f"{bdf_path} contains no GRID cards.")
    if not elements:
        raise ValueError(f"{bdf_path} contains no supported solid or shell cards.")
    if default_material is not None:
        default = np.asarray(default_material, dtype=float)
        if default.shape != (3,) or not np.all(np.isfinite(default)):
            raise ValueError("default_material must be a finite (E, nu, rho) tuple.")
        if default[0] <= 0 or not -1.0 < default[1] < 0.5 or default[2] <= 0:
            raise ValueError("default_material must have E > 0, -1 < nu < 0.5, rho > 0.")
        # HyperMesh meshes commonly use PID 0 with material supplied by the
        # analysis environment.  Make that convention explicit for examples.
        material_ids.append(0)
        youngs.append(float(default[0]))
        poissons.append(float(default[1]))
        densities.append(float(default[2]))
        property_pid.append(0)
        property_mid.append(0)
    if not material_ids:
        raise ValueError(f"{bdf_path} contains no MAT1 cards; supply default_material.")

    material_order = np.argsort(np.asarray(material_ids, dtype=np.int64))
    material_ids_array = np.asarray(material_ids, dtype=np.int64)[material_order]
    E = np.asarray(youngs, dtype=float)[material_order]
    nu = np.asarray(poissons, dtype=float)[material_order]
    rho = np.asarray(densities, dtype=float)[material_order]

    nodes_array = np.asarray(nodes, dtype=float)
    nodes_array = nodes_array[np.argsort(nodes_array[:, 0], kind="stable"), :]

    orders = np.asarray([element.order for element in elements], dtype=np.int64)
    unique_orders = np.unique(orders)
    if unique_orders.size != 1:
        raise ValueError(f"{bdf_path} mixes first- and second-order elements.")
    order = int(unique_orders[0])
    width = 9 if order == 1 else 21
    elements_array = np.zeros((len(elements), width), dtype=np.int64)
    elem_material = np.zeros((len(elements), 2), dtype=np.int64)
    node_lookup = {int(row[0]): row[1:4].copy() for row in nodes_array}

    for index, element in enumerate(elements):
        poli_row = element.poli_row
        if element.type == "CHEXA" and element.order == 2:
            poli_row = _normalize_hexa20_row_by_geometry(poli_row, node_lookup)
        elements_array[index, :] = poli_row
        mid = _material_for_pid(element.pid, property_pid, property_mid, bdf_path)
        material_row = np.nonzero(material_ids_array == mid)[0]
        if material_row.size == 0:
            raise ValueError(
                f"{bdf_path} references MAT1 {mid} through PSOLID {element.pid}, "
                "but that MAT1 is absent."
            )
        elem_material[index, :] = [element.eid, int(material_row[0]) + 1]

    shell_thickness = np.full(len(elements), np.nan)
    for index, element in enumerate(elements):
        if element.type in {"CTRIA3", "CQUAD4"}:
            shell_thickness[index] = _thickness_for_pid(
                element.pid, property_pid, property_thickness, bdf_path
            )
    return BdfDeck(
        bdf_path=bdf_path,
        nodes=nodes_array,
        elements=elements_array,
        E=E,
        nu=nu,
        rho=rho,
        elem_material=elem_material,
        order=order,
        material_ids=material_ids_array,
        element_types=(
            tuple(element.type for element in elements)
            if np.any(np.isfinite(shell_thickness))
            else ()
        ),
        shell_thickness=shell_thickness
        if np.any(np.isfinite(shell_thickness))
        else None,
        connections=ModelConnections(tuple(spcs), springs=tuple(springs), dampers=tuple(dampers), lumped_masses=tuple(masses), rbe2=tuple(rbe2), rbe3=tuple(rbe3)) if any((spcs,springs,dampers,masses,rbe2,rbe3)) else None,
    )


# Historical public spelling retained for solid-only callers.
read_solid_bdf = read_structural_bdf


def read_pch_dmig(
    pch_path: str | Path,
    requested_names: str | list[str] | tuple[str, ...] | None = None,
    *,
    allow_incomplete_dofs: bool = False,
) -> dict[str, DmigMatrix]:
    """
    Read DMIG matrices from a Nastran punch file.

    Parameters
    ----------
    pch_path : str or pathlib.Path
        Path to a Nastran ``.pch`` file containing DMIG matrix output.
    requested_names : str or sequence of str or None, optional
        Optional matrix names to retain, for example ``["KAAX", "MAAX"]``.
        Name matching is case-insensitive.
    allow_incomplete_dofs : bool, optional
        If false, require the number of DOFs actually punched to match the
        DMIG header size. If true, keep only the DOFs present in the DMIG
        column/row stream. This is useful for restart KAAX punch files that
        declare a larger database size than the structural block printed.

    Returns
    -------
    dict of str to DmigMatrix
        Parsed matrices keyed by uppercase DMIG name.

    Raises
    ------
    FileNotFoundError
        If ``pch_path`` does not exist.
    ValueError
        If the DMIG stream is malformed.

    Examples
    --------
    >>> from pathlib import Path
    >>> from pypolifemo.io import read_pch_dmig
    >>> matrices = read_pch_dmig(Path("..") / "TestLibrary" /
    ...                          "01_chexa8_single_straight.pch", ["KAAX"])
    >>> "KAAX" in matrices
    True
    """
    pch_path = Path(pch_path)
    if not pch_path.is_file():
        raise FileNotFoundError(f"PCH file not found: {pch_path}")

    requested = _normalize_requested_names(requested_names)
    matrices: dict[str, DmigMatrix] = {}
    current: _DmigBuilder | None = None

    with pch_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line.startswith("DMIG    "):
                _store_dmig(matrices, current, allow_incomplete_dofs)
                current = _start_dmig(line, requested)
            elif line.startswith("DMIG*"):
                if current is None:
                    raise ValueError(
                        f"DMIG column appears before a header in {pch_path}."
                    )
                if current.skip:
                    continue
                current.read_column(line)
            elif line.startswith("*"):
                if current is None:
                    raise ValueError(
                        f"DMIG entry appears before a matrix in {pch_path}."
                    )
                if current.skip:
                    continue
                if current.current_column < 0:
                    raise ValueError(
                        f"DMIG entry appears before a column in {pch_path}."
                    )
                current.read_entry(line)
            elif not line.strip():
                continue
            else:
                _store_dmig(matrices, current, allow_incomplete_dofs)
                current = None
    _store_dmig(matrices, current, allow_incomplete_dofs)
    return matrices


@dataclasses.dataclass
class _DmigBuilder:
    name: str
    form: int
    size: int
    skip: bool
    dofs: np.ndarray
    dof_count: int
    dof_map: dict[tuple[int, int], int]
    rows: list[int]
    cols: list[int]
    values: list[float]
    current_column: int

    def read_column(self, line: str) -> None:
        matrix_name = _slice(line, 9, 24).strip()
        if matrix_name != self.name:
            raise ValueError(
                f"Column for {matrix_name} appears while reading {self.name}."
            )
        grid_id = _field_to_int(_slice(line, 25, 40), "DMIG column grid")
        component = _field_to_int(_slice(line, 41, 56), "DMIG column component")
        self.current_column = self.ensure_dof(grid_id, component)

    def read_entry(self, line: str) -> None:
        grid_id = _field_to_int(_slice(line, 9, 24), "DMIG row grid")
        component = _field_to_int(_slice(line, 25, 40), "DMIG row component")
        value = _field_to_float(_slice(line, 41, 56), "DMIG value")
        row = self.ensure_dof(grid_id, component)
        self.rows.append(row)
        self.cols.append(self.current_column)
        self.values.append(value)

    def ensure_dof(self, grid_id: int, component: int) -> int:
        key = (grid_id, component)
        if key in self.dof_map:
            return self.dof_map[key]
        if self.dof_count >= self.size:
            raise ValueError(
                f"DMIG matrix {self.name} declares size {self.size} but references "
                "more DOFs."
            )
        self.dofs[self.dof_count, :] = [grid_id, component]
        self.dof_map[key] = self.dof_count
        self.dof_count += 1
        return self.dof_count - 1


def _read_bulk_cards(bdf_path: Path) -> list[_BulkCard]:
    cards: list[_BulkCard] = []
    current: _BulkCard | None = None
    in_bulk = False

    with bdf_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            trimmed = line.strip()
            if not trimmed or trimmed.startswith("$"):
                continue
            if trimmed.upper() == "BEGIN BULK":
                in_bulk = True
                continue
            if not in_bulk:
                continue
            if trimmed.upper().startswith("ENDDATA"):
                _append_card(cards, current)
                current = None
                break

            raw_line = line.rstrip("\n")
            fields = _split_bdf_line(raw_line)
            # Fixed-field Nastran reserves columns 73--80 for a continuation
            # identifier.  It is not card data (HyperMesh writes '+' there).
            if "," not in raw_line and len(fields) == 10:
                fields = fields[:9]
            name = fields[0].strip().upper()
            is_continuation = name in {"", "+", "*"}
            if is_continuation:
                if current is None:
                    raise ValueError(f"Continuation without active card in {bdf_path}.")
                current.fields.extend(fields[1:])
            else:
                _append_card(cards, current)
                current = _BulkCard(name=name, fields=fields[1:])

    _append_card(cards, current)
    return cards


def _append_card(cards: list[_BulkCard], card: _BulkCard | None) -> None:
    if card is None:
        return
    card.fields = _trim_trailing_empty(card.fields)
    cards.append(card)


def _split_bdf_line(line: str) -> list[str]:
    if "," in line:
        return [field.strip() for field in line.split(",")]
    if len(line) < 80:
        line = line + " " * (80 - len(line))
    field_count = (len(line) + 7) // 8
    return [line[index * 8 : (index + 1) * 8].strip() for index in range(field_count)]


def _trim_trailing_empty(fields: list[str]) -> list[str]:
    last = len(fields)
    while last > 0 and not fields[last - 1].strip():
        last -= 1
    return fields[:last]


def _parse_grid(card: _BulkCard) -> list[float]:
    fields = _require_fields(card, 5)
    return [
        float(_field_to_int(fields[0], "GRID ID")),
        _field_to_float(fields[2], "GRID X"),
        _field_to_float(fields[3], "GRID Y"),
        _field_to_float(fields[4], "GRID Z"),
    ]


def _parse_mat1(card: _BulkCard) -> tuple[int, float, float, float]:
    fields = _require_fields(card, 5)
    mid = _field_to_int(fields[0], "MAT1 ID")
    young = _field_to_float(fields[1], "MAT1 E")
    shear = _optional_float(fields[2])
    poisson = _optional_float(fields[3])
    density = _field_to_float(fields[4], "MAT1 RHO")
    if np.isnan(poisson):
        if np.isnan(shear):
            raise ValueError(f"MAT1 {mid} must provide either nu or G.")
        poisson = young / (2.0 * shear) - 1.0
    return mid, young, poisson, density


def _parse_psolid(card: _BulkCard) -> tuple[int, int]:
    fields = _require_fields(card, 2)
    return _field_to_int(fields[0], "PSOLID ID"), _field_to_int(fields[1], "PSOLID MID")


def _parse_pshell(card: _BulkCard) -> tuple[int, int, float]:
    fields = _require_fields(card, 3)
    return (
        _field_to_int(fields[0], "PSHELL ID"),
        _field_to_int(fields[1], "PSHELL MID1"),
        _field_to_float(fields[2], "PSHELL thickness"),
    )


def _parse_solid_element(card: _BulkCard) -> _SolidElement:
    fields = _trim_trailing_empty(card.fields)
    eid = _field_to_int(fields[0], "element ID")
    pid = _field_to_int(fields[1], "element PID")
    grids = [_field_to_int(field, "grid ID") for field in fields[2:] if field.strip()]
    element_type = card.name.upper()
    if element_type == "CHEXA":
        if len(grids) == 8:
            return _SolidElement(eid, pid, element_type, 1, [eid, *grids])
        if len(grids) == 20:
            return _SolidElement(eid, pid, element_type, 2, [eid, *grids])
        raise ValueError(f"CHEXA {eid} has {len(grids)} grid IDs; expected 8 or 20.")
    if element_type == "CPENTA":
        if len(grids) == 6:
            return _SolidElement(
                eid,
                pid,
                element_type,
                1,
                [
                    eid,
                    grids[0],
                    grids[1],
                    grids[2],
                    grids[2],
                    grids[3],
                    grids[4],
                    grids[5],
                    grids[5],
                ],
            )
        if len(grids) == 15:
            unique_poli = [*grids[0:9], *grids[12:15], *grids[9:12]]
            return _SolidElement(
                eid,
                pid,
                element_type,
                2,
                [
                    eid,
                    unique_poli[0],
                    unique_poli[1],
                    unique_poli[2],
                    unique_poli[2],
                    unique_poli[3],
                    unique_poli[4],
                    unique_poli[5],
                    unique_poli[5],
                    unique_poli[6],
                    unique_poli[7],
                    unique_poli[2],
                    unique_poli[8],
                    unique_poli[9],
                    unique_poli[10],
                    unique_poli[5],
                    unique_poli[11],
                    unique_poli[12],
                    unique_poli[13],
                    unique_poli[14],
                    unique_poli[14],
                ],
            )
        raise ValueError(f"CPENTA {eid} has {len(grids)} grid IDs; expected 6 or 15.")
    raise ValueError(f"Unsupported solid element card: {element_type}")


def _parse_shell_element(card: _BulkCard) -> _SolidElement:
    fields = _trim_trailing_empty(card.fields)
    eid = _field_to_int(fields[0], "element ID")
    pid = _field_to_int(fields[1], "element PID")
    grids = [_field_to_int(field, "grid ID") for field in fields[2:] if field.strip()]
    element_type = card.name.upper()
    expected = 3 if element_type == "CTRIA3" else 4
    if len(grids) != expected:
        raise ValueError(
            f"{element_type} {eid} has {len(grids)} grid IDs; expected {expected}."
        )
    return _SolidElement(
        eid, pid, element_type, 1, [eid, *grids, *([0] * (8 - expected))]
    )


def _hexa20_to_poli_row(eid: int, grids: list[int]) -> list[int]:
    # Nastran CHEXA20 orders nodes 13-16 on the vertical edges and 17-20 on
    # the top edges. ShapeFunsH20 expects top-edge midsides before verticals.
    return [eid, *grids[0:12], *grids[16:20], *grids[12:16]]


def _normalize_hexa20_row_by_geometry(
    row: list[int], node_lookup: dict[int, np.ndarray]
) -> list[int]:
    raw = list(row)
    swapped = _hexa20_to_poli_row(raw[0], raw[1:])
    raw_error = _hexa20_midside_error(raw, node_lookup)
    swapped_error = _hexa20_midside_error(swapped, node_lookup)
    return swapped if swapped_error < raw_error else raw


def _hexa20_midside_error(row: list[int], node_lookup: dict[int, np.ndarray]) -> float:
    nodes = row[1:]
    coords = [node_lookup[int(node_id)] for node_id in nodes]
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


def _material_for_pid(
    pid: int, psolid_pid: list[int], psolid_mid: list[int], path: Path
) -> int:
    for candidate_pid, candidate_mid in zip(psolid_pid, psolid_mid, strict=True):
        if candidate_pid == pid:
            return candidate_mid
    raise ValueError(f"{path} references PSOLID {pid}, but that PSOLID is absent.")


def _thickness_for_pid(
    pid: int, pids: list[int], thicknesses: list[float], path: Path
) -> float:
    for candidate, thickness in zip(pids, thicknesses, strict=True):
        if candidate == pid:
            if not np.isfinite(thickness) or thickness <= 0.0:
                raise ValueError(
                    f"{path} shell {pid} requires a PSHELL with positive thickness."
                )
            return thickness
    raise ValueError(f"{path} references missing PSHELL {pid}.")


def _require_fields(card: _BulkCard, count: int) -> list[str]:
    if len(card.fields) < count:
        raise ValueError(
            f"{card.name} card has {len(card.fields)} fields; "
            f"expected at least {count}."
        )
    return card.fields


def _normalize_requested_names(
    requested_names: str | list[str] | tuple[str, ...] | None,
) -> set[str]:
    if requested_names is None:
        return set()
    if isinstance(requested_names, str):
        requested_names = [requested_names]
    return {name.strip().upper() for name in requested_names}


def _start_dmig(line: str, requested: set[str]) -> _DmigBuilder:
    name = _slice(line, 9, 16).strip()
    form = _field_to_int(_slice(line, 25, 32), "DMIG form")
    size = _parse_last_int(line, "DMIG size")
    if not name:
        raise ValueError("DMIG header has an empty matrix name.")
    if size <= 0:
        raise ValueError(f"DMIG matrix {name} has invalid size {size}.")
    return _DmigBuilder(
        name=name,
        form=form,
        size=size,
        skip=bool(requested) and name.upper() not in requested,
        dofs=np.zeros((size, 2), dtype=np.int64),
        dof_count=0,
        dof_map={},
        rows=[],
        cols=[],
        values=[],
        current_column=-1,
    )


def _store_dmig(
    matrices: dict[str, DmigMatrix],
    current: _DmigBuilder | None,
    allow_incomplete_dofs: bool,
) -> None:
    if current is None or current.skip:
        return
    if current.dof_count != current.size and not allow_incomplete_dofs:
        raise ValueError(
            f"DMIG matrix {current.name} declares {current.size} DOFs but "
            f"{current.dof_count} were read."
        )
    size = current.dof_count if allow_incomplete_dofs else current.size
    matrix = sparse.coo_array(
        (current.values, (current.rows, current.cols)),
        shape=(size, size),
    ).tocsr()
    if current.form == 6:
        diagonal = sparse.coo_array(
            (matrix.diagonal(), (np.arange(size), np.arange(size))),
            shape=(size, size),
        ).tocsr()
        matrix = matrix + matrix.T - diagonal
    matrices[current.name.upper()] = DmigMatrix(
        name=current.name,
        form=current.form,
        size=size,
        dofs=current.dofs[:size, :].copy(),
        matrix=matrix.tocsr(),
    )


def _slice(line: str, first_column: int, last_column: int) -> str:
    if len(line) < last_column:
        line = line + " " * (last_column - len(line))
    return line[first_column - 1 : last_column]


def _parse_last_int(line: str, field_name: str) -> int:
    matches = re.findall(r"[-+]?\d+", line)
    if not matches:
        raise ValueError(f"{field_name} must be present in line {line!r}.")
    return int(matches[-1])


def _field_to_int(text: str, field_name: str) -> int:
    value = _field_to_float(text, field_name)
    rounded = round(value)
    if abs(value - rounded) > 1e-9:
        raise ValueError(f"{field_name} must be an integer, got {text!r}.")
    return rounded


def _field_to_float(text: str, field_name: str) -> float:
    value = _optional_float(text)
    if np.isnan(value):
        raise ValueError(f"{field_name} must be numeric, got {text!r}.")
    return value


def _optional_float(text: str) -> float:
    text = text.strip()
    if not text:
        return float("nan")
    text = text.replace("D", "E").replace("d", "E")
    try:
        return float(text)
    except ValueError:
        match = _IMPLICIT_EXPONENT.match(text)
        if match is None:
            return float("nan")
        return float(f"{match.group(1)}E{match.group(2)}")
