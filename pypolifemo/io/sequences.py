"""Conservative analysis-sequence hints read from Nastran and APDL text decks.

Only analysis identifiers are interpreted here.  Python specifications remain
the authoritative way to provide load vectors, numerical controls and any
feature whose solver semantics cannot be inferred safely from a mesh reader.
"""

from __future__ import annotations

from pathlib import Path
import re
import warnings

import numpy as np

from ..analysis import BucklingSpec, HarmonicSpec, ModalSpec, StaticSpec
from .nastran import _field_to_float, _read_bulk_cards


def read_analysis_specs(path: str | Path, *, nodes=None):
    """Return conservative sequence defaults recognized in a BDF/APDL file.

    Recognized Nastran SOL values are 101, 103, 105 and 108/111.  Recognized
    APDL ``ANTYPE`` values are STATIC, MODAL, BUCKLE and HARMIC.  This function
    Direct Nastran ``FORCE``/``GRAV`` and APDL ``F``/``ACEL`` records are
    converted when a sorted ``[node_id, x, y, z]`` table is supplied through
    ``nodes``. Python specifications may replace every imported value.
    """
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    suffix = path.suffix.lower()
    if suffix in {".bdf", ".dat", ".nas"}:
        return _nastran(path, text, nodes)
    return _ansys(path, text, nodes)


def _nastran(path, text, nodes):
    cards = _read_bulk_cards(path)
    loads, gravity = _nastran_loads(cards, nodes)
    eigrl = _nastran_eigrl(cards)
    prestress = bool(re.search(r"\bPSTRES\s*=\s*ON\b", text, re.I))
    found = []
    for line_no, line in enumerate(text.splitlines(), 1):
        match = re.match(r"\s*SOL\s+(\d+)", line, re.I)
        if not match:
            continue
        sol = int(match.group(1))
        spec = {
            101: StaticSpec(loads=loads, gravity=gravity),
            103: ModalSpec(modes=eigrl, preload="static" if prestress else None),
            105: BucklingSpec(),
            108: HarmonicSpec(),
            111: HarmonicSpec(),
        }.get(sol)
        if spec is None:
            warnings.warn(
                f"{path}:{line_no}: unsupported Nastran SOL {sol} ignored.",
                UserWarning,
                stacklevel=3,
            )
        else:
            found.append(spec)
    return tuple(found)


def _ansys(path, text, nodes):
    loads, gravity, modal_count, prestress = _ansys_loads(text, nodes)
    found = []
    for line_no, line in enumerate(text.splitlines(), 1):
        raw = line.split("!", 1)[0].strip()
        fields = [x.strip().upper() for x in raw.split(",")]
        if not fields or fields[0] != "ANTYPE":
            continue
        kind = fields[1] if len(fields) > 1 else ""
        spec = {
            "STATIC": StaticSpec(loads=loads, gravity=gravity),
            "MODAL": ModalSpec(
                modes=modal_count, preload="static" if prestress else None
            ),
            "BUCKLE": BucklingSpec(),
            "HARMIC": HarmonicSpec(),
        }.get(kind)
        if spec is None:
            warnings.warn(
                f"{path}:{line_no}: unsupported ANTYPE {kind!r} ignored.",
                UserWarning,
                stacklevel=3,
            )
        else:
            found.append(spec)
    return tuple(found)


def _node_rows(nodes):
    if nodes is None:
        return None
    table = {int(row[0]): row_index for row_index, row in enumerate(nodes)}
    if not table:
        raise ValueError("nodes must contain at least one node.")
    return table


def _nastran_loads(cards, nodes):
    rows = _node_rows(nodes)
    if rows is None:
        return None, None
    loads = np.zeros(len(rows) * 3)
    gravity = None
    for card in cards:
        name = card.name.upper()
        fields = card.fields
        if name == "FORCE" and len(fields) >= 7:
            node = int(fields[1])
            if node not in rows:
                raise ValueError(f"FORCE references missing GRID {node}.")
            coordinate = int(fields[2] or 0)
            if coordinate != 0:
                raise NotImplementedError(
                    "Only FORCE in Nastran basic coordinates is supported."
                )
            magnitude = _field_to_float(fields[3], "FORCE magnitude")
            direction = np.array(
                [_field_to_float(x, "FORCE direction") for x in fields[4:7]]
            )
            norm = np.linalg.norm(direction)
            if norm == 0:
                raise ValueError("FORCE direction must be non-zero.")
            loads[3 * rows[node] : 3 * rows[node] + 3] += magnitude * direction / norm
        elif name == "GRAV" and len(fields) >= 6:
            coordinate = int(fields[1] or 0)
            if coordinate != 0:
                raise NotImplementedError(
                    "Only GRAV in Nastran basic coordinates is supported."
                )
            scale = _field_to_float(fields[2], "GRAV scale")
            gravity = scale * np.array(
                [_field_to_float(x, "GRAV direction") for x in fields[3:6]]
            )
    return loads, gravity


def _nastran_eigrl(cards):
    for card in cards:
        if card.name.upper() == "EIGRL" and len(card.fields) >= 4:
            value = card.fields[3].strip()
            if value:
                return int(value)
    return 10


def _ansys_loads(text, nodes):
    rows = _node_rows(nodes)
    loads = None if rows is None else np.zeros(len(rows) * 3)
    gravity = None
    modal_count = 10
    prestress = False
    labels = {"FX": 0, "FY": 1, "FZ": 2}
    for raw in text.splitlines():
        fields = [field.strip() for field in raw.split("!", 1)[0].split(",")]
        if not fields:
            continue
        name = fields[0].upper()
        if name == "F" and len(fields) >= 4 and loads is not None:
            node = int(fields[1])
            if node not in rows:
                raise ValueError(f"APDL F references missing node {node}.")
            label = fields[2].upper()
            if label not in labels:
                warnings.warn(
                    f"Unsupported APDL force label {label!r} ignored.", UserWarning
                )
                continue
            loads[3 * rows[node] + labels[label]] += float(fields[3])
        elif name == "ACEL" and len(fields) >= 4:
            gravity = np.array([float(value or 0.0) for value in fields[1:4]])
        elif name == "MODOPT" and len(fields) >= 3 and fields[2]:
            modal_count = int(fields[2])
        elif name == "PSTRES" and len(fields) >= 2:
            prestress = fields[1].upper() == "ON"
    return loads, gravity, modal_count, prestress
