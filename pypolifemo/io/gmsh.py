"""Gmsh ``.msh`` import for the solid-element assembly interface.

The optional :mod:`gmsh` dependency is imported only when a mesh is read.  This
keeps the core package usable without the Gmsh SDK installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping, Sequence

import numpy as np

from ..connections import BoundaryCondition, ModelConnections, RBE2


@dataclass(frozen=True)
class GmshMaterial:
    """Isotropic material assigned through a named physical volume.

    Parameters
    ----------
    young : float
        Young's modulus in Pa.
    poisson : float
        Poisson's ratio.
    density : float
        Mass density in kg/m^3.
    """

    young: float
    poisson: float
    density: float


@dataclass(frozen=True)
class RBE2Group:
    """Create an :class:`~pypolifemo.connections.RBE2` from physical groups.

    Parameters
    ----------
    master_group : str
        Name of a physical point group containing exactly one reference node.
    dofs : sequence of int, optional
        Constrained components in the pypoliFEMo 1-based convention.  The
        default is translational X/Y/Z.
    """

    master_group: str
    dofs: Sequence[int] = (1, 2, 3)


@dataclass(frozen=True)
class PhysicalGroup:
    """Named Gmsh physical group and the mesh nodes belonging to it."""

    name: str
    dimension: int
    tag: int
    node_ids: np.ndarray


@dataclass(frozen=True)
class GmshDeck:
    """Mesh, material, and physical-group data read from a Gmsh model.

    ``elements`` uses the native pypoliFEMo table conventions.  ``connections``
    is ``None`` unless boundary-condition or RBE group rules were supplied.
    """

    path: Path
    nodes: np.ndarray
    elements: np.ndarray
    E: np.ndarray
    nu: np.ndarray
    rho: np.ndarray
    elem_material: np.ndarray
    order: int
    element_types: tuple[str, ...]
    physical_groups: Mapping[str, PhysicalGroup]
    connections: ModelConnections | None


def read_gmsh(
    path: str | Path,
    *,
    materials: Mapping[str, GmshMaterial],
    boundary_conditions: Mapping[str, Sequence[int]] | None = None,
    rbe2_groups: Mapping[str, RBE2Group] | None = None,
) -> GmshDeck:
    """Read a Gmsh model into pypoliFEMo solid-element input tables.

    Physical volume names select materials.  Physical point, curve, or surface
    names can be mapped to translational SPCs; an RBE2 rule maps a slave group
    to a one-node master physical point.  Gmsh stores groups, not structural
    boundary-condition or rigid-element semantics, so those rules are explicit
    arguments to this function.

    Parameters
    ----------
    path : str or pathlib.Path
        Existing Gmsh ``.msh`` file.
    materials : mapping of str to GmshMaterial
        Physical-volume name to isotropic material. Every imported solid must
        belong to exactly one of these named groups.
    boundary_conditions : mapping of str to sequence of int, optional
        Physical-group name to pypoliFEMo one-based constrained DOFs. For a
        solid-only model use components 1, 2, and 3.
    rbe2_groups : mapping of str to RBE2Group, optional
        Slave physical-group name to an RBE2 definition. The referenced master
        group must contain exactly one mesh node.

    Returns
    -------
    GmshDeck
        Nodes, supported solid elements, material rows, physical-group node
        sets, and optional interpreted connection data.

    Raises
    ------
    ImportError
        If the optional ``gmsh`` Python package is unavailable.
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If an element is unsupported, polynomial orders are mixed, a material
        assignment is missing or ambiguous, or a group rule is invalid.

    Examples
    --------
    >>> from pypolifemo.io.gmsh import GmshMaterial, read_gmsh
    >>> deck = read_gmsh("brick.msh", materials={
    ...     "MAT_STEEL": GmshMaterial(210e9, 0.3, 7850.0),
    ... })
    >>> deck.elements.shape[1] in (9, 21)
    True
    """
    mesh_path = Path(path)
    if not mesh_path.is_file():
        raise FileNotFoundError(f"Gmsh mesh not found: {mesh_path}")
    if not materials:
        raise ValueError("materials must map at least one physical volume name.")
    try:
        import gmsh
    except ImportError as exc:  # pragma: no cover - depends on user environment
        raise ImportError(
            "Gmsh import requires the optional 'gmsh' package: pip install gmsh"
        ) from exc

    initialized_here = False
    if not gmsh.isInitialized():
        gmsh.initialize()
        initialized_here = True
    try:
        gmsh.open(str(mesh_path))
        node_tags, coordinates, _ = gmsh.model.mesh.getNodes()
        nodes = np.column_stack((node_tags, np.asarray(coordinates).reshape(-1, 3)))
        nodes = nodes[np.argsort(nodes[:, 0])]
        node_coordinates = {int(row[0]): row[1:4] for row in nodes}
        groups = _physical_groups(gmsh)
        rows, families, order, element_ids = _solid_rows(gmsh, node_coordinates)
        material_rows, E, nu, rho = _material_rows(gmsh, materials, element_ids, groups)
        connections = _connections(groups, boundary_conditions, rbe2_groups)
        return GmshDeck(
            mesh_path,
            nodes,
            np.asarray(rows, dtype=np.int64),
            E,
            nu,
            rho,
            material_rows,
            order,
            tuple(families),
            groups,
            connections,
        )
    finally:
        if initialized_here:
            gmsh.finalize()


def _physical_groups(gmsh) -> dict[str, PhysicalGroup]:
    groups: dict[str, PhysicalGroup] = {}
    for dimension, tag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(dimension, tag) or f"{dimension}:{tag}"
        if name in groups:
            raise ValueError(f"Physical group name {name!r} is not unique.")
        node_ids, _ = gmsh.model.mesh.getNodesForPhysicalGroup(dimension, tag)
        groups[name] = PhysicalGroup(
            name,
            int(dimension),
            int(tag),
            np.unique(np.asarray(node_ids, dtype=np.int64)),
        )
    return groups


def _solid_rows(gmsh, node_coordinates):
    types, tags_by_type, nodes_by_type = gmsh.model.mesh.getElements(3)
    rows: list[list[int]] = []
    families: list[str] = []
    element_ids: list[int] = []
    orders: set[int] = set()
    for element_type, element_tags, node_tags in zip(
        types, tags_by_type, nodes_by_type, strict=True
    ):
        name, dimension, polynomial_order, node_count, *_ = (
            gmsh.model.mesh.getElementProperties(element_type)
        )
        family = _supported_family(name, int(dimension), int(node_count))
        if family is None:
            raise ValueError(
                f"Unsupported Gmsh 3D element {name!r} (type {element_type}, "
                f"{node_count} nodes). Supported: Hexahedron 8/20 and Prism 6/15."
            )
        expected_order = 1 if family in {"HEXA8", "CPENTA6"} else 2
        if polynomial_order != expected_order:
            raise ValueError(f"Unsupported polynomial order for {name!r}.")
        orders.add(expected_order)
        connectivity = np.asarray(node_tags, dtype=np.int64).reshape(-1, node_count)
        for element_id, conn in zip(element_tags, connectivity, strict=True):
            rows.append(
                _poli_row(int(element_id), family, conn.tolist(), node_coordinates)
            )
            families.append(family)
            element_ids.append(int(element_id))
    if not rows:
        raise ValueError("Gmsh model contains no 3D solid elements.")
    if len(orders) != 1:
        raise ValueError("Mixed first- and second-order solids are not supported.")
    return rows, families, orders.pop(), element_ids


def _supported_family(name: str, dimension: int, node_count: int) -> str | None:
    if dimension != 3:
        return None
    lower = name.lower()
    if "hexahedron" in lower and node_count == 8:
        return "HEXA8"
    if "prism" in lower and node_count == 6:
        return "CPENTA6"
    if "hexahedron" in lower and node_count == 20:
        return "HEXA20"
    if "prism" in lower and node_count == 15:
        return "CPENTA15"
    return None


def _poli_row(
    element_id: int, family: str, conn: list[int], node_coordinates
) -> list[int]:
    if family == "HEXA8":
        return [element_id, *conn]
    if family == "HEXA20":
        return [
            element_id,
            *_with_ordered_midsides(conn, _HEXA20_EDGES, node_coordinates),
        ]
    if family == "CPENTA6":
        return [element_id, conn[0], conn[1], conn[2], conn[2], *conn[3:], conn[5]]
    ordered = _with_ordered_midsides(conn, _PENTA15_EDGES, node_coordinates)
    return [
        element_id,
        ordered[0],
        ordered[1],
        ordered[2],
        ordered[2],
        ordered[3],
        ordered[4],
        ordered[5],
        ordered[5],
        ordered[6],
        ordered[7],
        ordered[2],
        ordered[8],
        ordered[9],
        ordered[10],
        ordered[5],
        ordered[11],
        ordered[12],
        ordered[13],
        ordered[14],
        ordered[14],
    ]


_HEXA20_EDGES = (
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
)
_PENTA15_EDGES = (
    (0, 1),
    (1, 2),
    (2, 0),
    (3, 4),
    (4, 5),
    (5, 3),
    (0, 3),
    (1, 4),
    (2, 5),
)


def _with_ordered_midsides(conn, edge_pairs, node_coordinates):
    """Return Gmsh high-order connectivity in pypoliFEMo edge order."""
    corner_count = len(conn) - len(edge_pairs)
    corners = conn[:corner_count]
    midsides = conn[corner_count:]
    available = set(midsides)
    ordered = list(corners)
    for first, second in edge_pairs:
        midpoint = 0.5 * (
            node_coordinates[corners[first]] + node_coordinates[corners[second]]
        )
        midside = min(
            available,
            key=lambda node: float(np.linalg.norm(node_coordinates[node] - midpoint)),
        )
        available.remove(midside)
        ordered.append(midside)
    return ordered


def _material_rows(gmsh, materials, element_ids, groups):
    memberships: dict[int, str] = {}
    for name, material in materials.items():
        if not isinstance(material, GmshMaterial):
            raise TypeError(f"Material {name!r} must be a GmshMaterial.")
        group = groups.get(name)
        if group is None or group.dimension != 3:
            raise ValueError(f"Material {name!r} needs a named physical volume.")
        for entity in gmsh.model.getEntitiesForPhysicalGroup(3, group.tag):
            _, ids_by_type, _ = gmsh.model.mesh.getElements(3, entity)
            for ids in ids_by_type:
                for element_id in ids:
                    previous = memberships.setdefault(int(element_id), name)
                    if previous != name:
                        raise ValueError(
                            f"Element {element_id} has multiple material groups."
                        )
    missing = [
        element_id for element_id in element_ids if element_id not in memberships
    ]
    if missing:
        raise ValueError(
            f"Solid elements have no configured material group: {missing[:5]}"
        )
    names = list(materials)
    index = {name: i + 1 for i, name in enumerate(names)}
    E = np.asarray([materials[name].young for name in names], dtype=float)
    nu = np.asarray([materials[name].poisson for name in names], dtype=float)
    rho = np.asarray([materials[name].density for name in names], dtype=float)
    if not all(np.all(np.isfinite(values)) for values in (E, nu, rho)):
        raise ValueError("Gmsh material properties must be finite.")
    return (
        np.asarray([[eid, index[memberships[eid]]] for eid in element_ids]),
        E,
        nu,
        rho,
    )


def _connections(groups, boundary_conditions, rbe2_groups):
    bcs: list[BoundaryCondition] = []
    rbe2: list[RBE2] = []
    for name, dofs in (boundary_conditions or {}).items():
        group = _required_group(groups, name)
        for dof in dofs:
            if int(dof) not in range(1, 7):
                raise ValueError("Boundary-condition DOFs must be in 1..6.")
            bcs.extend(
                BoundaryCondition(int(node), int(dof)) for node in group.node_ids
            )
    for slave_name, rule in (rbe2_groups or {}).items():
        if not isinstance(rule, RBE2Group):
            raise TypeError(f"RBE rule for {slave_name!r} must be an RBE2Group.")
        slave = _required_group(groups, slave_name)
        master = _required_group(groups, rule.master_group)
        if master.node_ids.size != 1:
            raise ValueError(
                f"RBE master group {rule.master_group!r} must contain one node."
            )
        rbe2.append(
            RBE2(
                int(master.node_ids[0]),
                tuple(map(int, slave.node_ids)),
                tuple(map(int, rule.dofs)),
            )
        )
    if not bcs and not rbe2:
        return None
    return ModelConnections(boundary_conditions=tuple(bcs), rbe2=tuple(rbe2))


def _required_group(groups, name):
    try:
        return groups[name]
    except KeyError as exc:
        raise ValueError(
            f"Physical group {name!r} is not present in the Gmsh model."
        ) from exc
