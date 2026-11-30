from __future__ import annotations

import dataclasses
import warnings

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg

from .connections import (
    BoundaryCondition,
    ModelConnections,
    add_connection_matrices,
    constraint_transformation,
)

from .elements.hexa20 import hexa20_element
from .elements.hexa8 import hexa8_element
from .elements.penta6 import penta6_element
from .elements.penta15 import penta15_element
from .elements.shells import cquad4_element, ctria3_element
from .elements.rotordynamics import (
    hexa20_centrifugal_matrices,
    hexa20_rotordynamic_matrices,
    hexa20_stress_stiffness,
    hexa8_centrifugal_matrices,
    hexa8_rotordynamic_matrices,
    hexa8_stress_stiffness,
    penta15_centrifugal_matrices,
    penta15_rotordynamic_matrices,
    penta15_stress_stiffness,
    penta6_centrifugal_matrices,
    penta6_rotordynamic_matrices,
    penta6_stress_stiffness,
)
from .shape_functions.hexa20 import HEXA20_SHAPE_FUNCTIONS
from .shape_functions.hexa import HEXA8_SHAPE_FUNCTIONS
from .shape_functions.penta15 import PENTA15_SHAPE_FUNCTIONS


_PENTA15_UNIQUE_NODE_INDICES = np.array(
    [0, 1, 2, 4, 5, 6, 8, 9, 11, 12, 13, 15, 16, 17, 18],
    dtype=np.int64,
)


@dataclasses.dataclass
class AssemblyResult:
    """Sparse structural assembly result."""

    K: sparse.csr_array
    M: sparse.csr_array
    M_lumped: sparse.csr_array
    volume: float
    distortion: np.ndarray
    map: np.ndarray
    elemconv: np.ndarray
    nodes: np.ndarray
    elements: np.ndarray
    penta_list: np.ndarray
    G: sparse.csr_array | None = None
    C: sparse.csr_array | None = None
    BK: np.ndarray | None = None
    BG: np.ndarray | None = None
    SG: np.ndarray | None = None
    Te: np.ndarray | None = None
    Fcen: np.ndarray | None = None
    Kspin: sparse.csr_array | None = None
    Ksigma: sparse.csr_array | None = None
    Krot: sparse.csr_array | None = None
    rotating_body_spin_speed: float | None = None
    rotating_body_normalized: bool | None = None
    element_constitutive: np.ndarray | None = None
    element_families: tuple[str, ...] = ()
    dofs_per_node: int = 3
    element_recovery: tuple[object, ...] = ()
    T: sparse.csr_array | None = None
    K_reduced: sparse.csr_array | None = None
    M_reduced: sparse.csr_array | None = None
    C_reduced: sparse.csr_array | None = None
    prescribed_displacements: np.ndarray | None = None
    free_dofs: np.ndarray | None = None
    constrained_dofs: np.ndarray | None = None
    # Local elastic matrices and 1-based material IDs are retained for modal
    # energy reporting.  They deliberately exclude connection contributions.
    element_stiffness: tuple[np.ndarray, ...] = ()
    element_materials: np.ndarray | None = None

    def equivalent_free_load(self, full_load: np.ndarray | None = None) -> np.ndarray:
        """Return reduced loading including the prescribed-displacement term."""
        if self.T is None or self.K_reduced is None:
            raise ValueError("This result has no connection constraint transformation.")
        load = np.zeros(self.K.shape[0]) if full_load is None else np.asarray(full_load, dtype=float)
        if load.shape != (self.K.shape[0],):
            raise ValueError("full_load has an incompatible shape.")
        return np.asarray(self.T.T @ (load - self.K @ self.prescribed_displacements)).ravel()

    def recover_strains_stresses(self, displacement: np.ndarray):
        """Recover element and globally averaged nodal strain/stress values."""
        from .recovery import recover_strains_stresses

        return recover_strains_stresses(self, displacement)


def assemble(
    nodes: np.ndarray,
    elements: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    rho: np.ndarray,
    *,
    gyro: bool = False,
    order: int | None = None,
    elem_material: np.ndarray | None = None,
    hexa20_stiffness_rule: str = "reduced_shear",
    rotating_body: bool = False,
    spin_speed: float | None = None,
    stress_stiffening: bool = False,
    static_constrained_nodes: np.ndarray | None = None,
    element_types: tuple[str, ...] | list[str] | np.ndarray | None = None,
    shell_thickness: np.ndarray | float | None = None,
    connections: ModelConnections | None = None,
) -> AssemblyResult:
    """
    Assemble sparse structural matrices from a 3D solid FEM mesh.

    This Python port supports Hexa8, Penta6, Hexa20, and Penta15 elements. The node
    numbering follows the MATLAB poliFEMo convention; the Nastran reader
    converts CHEXA20 and CPENTA15 midside ordering before calling this
    function.

    Parameters
    ----------
    nodes : ndarray of shape (N, 4)
        Node table ``[node_id, x, y, z]``. Nodes are sorted by ``node_id`` if
        needed, and the sorted table is returned in the result.
    elements : ndarray of shape (E, 9) or (E, 21)
        Element connectivity. Penta rows use the repeated-node convention from
        MATLAB `poliFEMo_sparse`.
    E : ndarray of shape (M,)
        Young's modulus for each material.
    nu : ndarray of shape (M,)
        Poisson's ratio for each material.
    rho : ndarray of shape (M,)
        Density for each material.
    gyro : bool, optional
        Assemble stationary-frame gyroscopic matrix ``G`` and rotating-frame
        Coriolis matrix ``C`` for rotation about the global Z axis. The
        matrices are per unit angular speed. Default is False.
    order : {1, 2, None}, optional
        Element order. ``None`` auto-detects from ``elements`` width.
    elem_material : ndarray of shape (E, 2) or None, optional
        ``[element_id, material_index]`` mapping. Material indices are 1-based
        to match the MATLAB implementation and BDF reader.
    hexa20_stiffness_rule : str, optional
        Hexa20 stiffness formulation. The default ``"reduced_shear"`` is the
        Nastran-style projected reduced-shear rule. Use ``"matlab_reduced"``
        or its alias ``"reduced"`` for the legacy MATLAB 2x2x2 formulation.
    rotating_body : bool, optional
        Assemble centrifugal force ``Fcen`` and spin-softening matrix
        ``Kspin`` for a body rotating about the global Z axis through the
        origin. Default is False.
    spin_speed : float or None, optional
        Angular speed in rad/s for rotating-body quantities. With the default
        ``None``, the element terms are computed at 1000 rad/s and divided by
        ``1000**2`` so returned values are per unit speed squared. Supplying a
        value returns physical-speed quantities and emits a ``UserWarning``.
    stress_stiffening : bool, optional
        When used with ``rotating_body=True``, solve a static centrifugal
        preload, recover Gauss-point stresses, and assemble ``Ksigma``. Then
        ``Krot = Ksigma - Kspin``. Without stress stiffening, ``Krot`` is
        ``-Kspin``.
    static_constrained_nodes : ndarray or None, optional
        Node IDs whose X/Y/Z translational DOFs are fixed for the static
        preload solve. If omitted while stress stiffening is requested, an
        unconstrained singular-tolerant least-squares solve is used and a
        ``UserWarning`` is emitted.

    Returns
    -------
    AssemblyResult
        Dataclass containing sparse stiffness, consistent mass, lumped mass,
        volume, distortion, maps, sorted inputs, and stress recovery arrays
        available for the Hexa8 path. Rotating-body fields are ``None`` unless
        ``rotating_body=True``.

    Raises
    ------
    ValueError
        If input shapes, material references, or node IDs are invalid.
    NotImplementedError
        Reserved for unsupported future rotordynamic options.

    Examples
    --------
    >>> import numpy as np
    >>> from pypolifemo import assemble
    >>> nodes = np.array([
    ...     [1, 0.0, 0.0, 0.0], [2, 1.0, 0.0, 0.0],
    ...     [3, 1.0, 1.0, 0.0], [4, 0.0, 1.0, 0.0],
    ...     [5, 0.0, 0.0, 1.0], [6, 1.0, 0.0, 1.0],
    ...     [7, 1.0, 1.0, 1.0], [8, 0.0, 1.0, 1.0],
    ... ])
    >>> elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]])
    >>> result = assemble(nodes, elements, np.array([200000.0]),
    ...                   np.array([0.3]), np.array([7.85e-9]))
    >>> result.K.shape
    (24, 24)

    References
    ----------
    Cook R.D. et al., *Concepts and Applications of Finite Element
    Analysis*, 4th ed., Wiley, 2002.
    """
    # Shell support intentionally uses an explicit family vector: numeric
    # connectivity alone cannot distinguish a 4-node shell from a partial
    # solid row.  Keeping it optional preserves the original solid API.
    if element_types is not None or connections is not None:
        return _assemble_typed_model(
            nodes,
            elements,
            E,
            nu,
            rho,
            element_types=element_types,
            shell_thickness=shell_thickness,
            elem_material=elem_material,
            gyro=gyro,
            rotating_body=rotating_body,
            spin_speed=spin_speed,
            stress_stiffening=stress_stiffening,
            connections=connections,
        )

    nodes = _as_float_table(nodes, "nodes", 4)
    elements = _as_integer_table(elements, "elements")
    E = _as_material_vector(E, "E")
    nu = _as_material_vector(nu, "nu")
    rho = _as_material_vector(rho, "rho")
    _validate_material_lengths(E, nu, rho)

    if order is None:
        order = _detect_order(elements)
    if order not in (1, 2):
        raise ValueError("order must be 1, 2, or None.")
    expected_width = 9 if order == 1 else 21
    if elements.shape[1] != expected_width:
        raise ValueError(
            f"order={order} requires elements with {expected_width} columns."
        )

    nodes = _sort_nodes(nodes)
    node_ids = _validate_node_ids(nodes)
    material_rows = _material_rows(elements, E, elem_material)

    n_elements = elements.shape[0]
    n_nodes = nodes.shape[0]
    total_dofs = n_nodes * 3
    id_to_row = {int(node_id): row for row, node_id in enumerate(node_ids)}
    if spin_speed is not None and spin_speed <= 0.0:
        raise ValueError("spin_speed must be positive when provided.")
    if stress_stiffening and not rotating_body:
        raise ValueError("stress_stiffening=True requires rotating_body=True.")
    rotating_omega = 1000.0 if spin_speed is None else float(spin_speed)
    rotating_normalized = rotating_body and spin_speed is None
    if rotating_body and spin_speed is not None:
        warnings.warn(
            "Rotating-body quantities are returned at the supplied physical "
            "spin speed, not normalized per unit speed squared.",
            UserWarning,
            stacklevel=2,
        )

    local_node_count = 8 if order == 1 else 20
    local_dof_count = local_node_count * 3
    stress_rows = 48 if order == 1 else 162
    b_width = 30 if order == 1 else 60

    elemconv = np.zeros((n_elements, local_node_count), dtype=np.int64)
    dof_map = np.zeros((n_elements, local_dof_count), dtype=np.int64)
    distortion = np.zeros((n_elements, 2), dtype=float)
    BK = np.zeros((6, b_width, n_elements), dtype=float)
    SG = np.zeros((stress_rows, b_width, n_elements), dtype=float)
    Te = np.zeros((6, 24, n_elements), dtype=float) if order == 1 else None

    element_matrices_k: list[np.ndarray] = []
    element_matrices_m: list[np.ndarray] = []
    element_matrices_g: list[np.ndarray] = []
    element_matrices_c: list[np.ndarray] = []
    element_vectors_fcen: list[np.ndarray] = []
    element_maps: list[np.ndarray] = []
    element_constitutive: list[np.ndarray] = []
    element_families: list[str] = []
    rotating_records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    penta_rows: list[tuple[int, int]] = []
    volume = 0.0

    for element_index, row in enumerate(elements):
        element_id = int(row[0])
        connectivity = row[1 : 1 + local_node_count]
        is_penta = (
            connectivity[2] == connectivity[3] and connectivity[6] == connectivity[7]
        )
        if not is_penta and (
            connectivity[2] == connectivity[3] or connectivity[6] == connectivity[7]
        ):
            raise ValueError(
                f"Element {element_id} is neither a valid hexa nor penta row."
            )

        try:
            node_rows = np.array([id_to_row[int(node)] for node in connectivity])
        except KeyError as exc:
            raise ValueError(
                f"Element {element_id} references missing node {exc.args[0]}."
            ) from exc

        material_index = material_rows[element_index]
        if is_penta:
            penta_rows.append((element_id, element_index))
            if order == 1:
                penta_node_rows = node_rows[[0, 1, 2, 4, 5, 6]]
                elemconv[element_index, : penta_node_rows.size] = penta_node_rows
                coord = nodes[penta_node_rows, 1:4]
                element_result = penta6_element(
                    E[material_index],
                    nu[material_index],
                    rho[material_index],
                    coord,
                    HEXA8_SHAPE_FUNCTIONS,
                )
                if gyro:
                    G_element, C_element = penta6_rotordynamic_matrices(
                        rho[material_index], coord, HEXA8_SHAPE_FUNCTIONS
                    )
                dofs = _element_dofs(penta_node_rows)
                family = "penta6"
            else:
                penta_node_rows = node_rows[_PENTA15_UNIQUE_NODE_INDICES]
                elemconv[element_index, : penta_node_rows.size] = penta_node_rows
                coord = nodes[penta_node_rows, 1:4]
                element_result = penta15_element(
                    E[material_index],
                    nu[material_index],
                    rho[material_index],
                    coord,
                    PENTA15_SHAPE_FUNCTIONS,
                )
                if gyro:
                    G_element, C_element = penta15_rotordynamic_matrices(
                        rho[material_index],
                        coord,
                        HEXA20_SHAPE_FUNCTIONS,
                        PENTA15_SHAPE_FUNCTIONS,
                    )
                dofs = _element_dofs(penta_node_rows)
                family = "penta15"
        elif order == 1:
            elemconv[element_index, :] = node_rows
            coord = nodes[node_rows, 1:4]
            element_result = hexa8_element(
                E[material_index],
                nu[material_index],
                rho[material_index],
                coord,
                HEXA8_SHAPE_FUNCTIONS,
            )
            if gyro:
                G_element, C_element = hexa8_rotordynamic_matrices(
                    rho[material_index], coord, HEXA8_SHAPE_FUNCTIONS
                )
            dofs = _element_dofs(node_rows)
            family = "hexa8"
        else:
            elemconv[element_index, :] = node_rows
            coord = nodes[node_rows, 1:4]
            element_result = hexa20_element(
                E[material_index],
                nu[material_index],
                rho[material_index],
                coord,
                HEXA20_SHAPE_FUNCTIONS,
                stiffness_rule=hexa20_stiffness_rule,
            )
            if gyro:
                G_element, C_element = hexa20_rotordynamic_matrices(
                    rho[material_index], coord, HEXA20_SHAPE_FUNCTIONS
                )
            dofs = _element_dofs(node_rows)
            family = "hexa20"

        dof_map[element_index, : dofs.size] = dofs
        element_maps.append(dofs)
        element_matrices_k.append(element_result.K)
        element_matrices_m.append(element_result.M)
        element_constitutive.append(element_result.D)
        element_families.append(family)
        if gyro:
            element_matrices_g.append(G_element)
            element_matrices_c.append(C_element)
        if rotating_body:
            Fcen_element = _rotating_element_force(
                family, rho[material_index], coord, rotating_omega
            )
            element_vectors_fcen.append(Fcen_element)
            rotating_records.append(
                (family, coord.copy(), element_result.D, dofs.copy())
            )

        recovery_width = element_result.B.shape[1]
        BK[:, :recovery_width, element_index] = element_result.B
        for gp_index in range(element_result.btotal.shape[2]):
            start = gp_index * 6
            stop = start + 6
            SG[start:stop, :recovery_width, element_index] = (
                element_result.D @ element_result.btotal[:, :, gp_index]
            )
        if Te is not None:
            Te[:, :, element_index] = element_result.T
        volume += element_result.volume
        distortion[element_index, :] = [element_id, element_result.distortion]

    if penta_rows:
        penta_list = np.asarray(penta_rows, dtype=np.int64)
    else:
        penta_list = np.zeros((0, 2), dtype=np.int64)

    if not element_matrices_k:
        hexa_name = "Hexa8" if order == 1 else "Hexa20"
        raise ValueError(f"No supported {hexa_name} elements were found.")

    K = _assemble_sparse(element_matrices_k, element_maps, total_dofs)
    M = _assemble_sparse(element_matrices_m, element_maps, total_dofs)
    G = _assemble_sparse(element_matrices_g, element_maps, total_dofs) if gyro else None
    C = _assemble_sparse(element_matrices_c, element_maps, total_dofs) if gyro else None
    Fcen = None
    Kspin = None
    Ksigma = None
    Krot = None
    if rotating_body:
        Fcen = _assemble_vector(element_vectors_fcen, element_maps, total_dofs)
        Kspin = _spin_softening_from_mass(M, rotating_omega)
        if stress_stiffening:
            preload_displacement = _static_preload_displacement(
                K, Fcen, node_ids, static_constrained_nodes
            )
            element_matrices_ksigma = [
                _stress_stiffness_element(family, coord, D, preload_displacement[dofs])
                for family, coord, D, dofs in rotating_records
            ]
            Ksigma = _assemble_sparse(element_matrices_ksigma, element_maps, total_dofs)
            Krot = (Ksigma - Kspin).tocsr()
        else:
            Krot = (-Kspin).tocsr()

        if rotating_normalized:
            scale = rotating_omega * rotating_omega
            Fcen = Fcen / scale
            Kspin = (Kspin / scale).tocsr()
            Ksigma = (Ksigma / scale).tocsr() if Ksigma is not None else None
            Krot = (Krot / scale).tocsr()
    row_sums = np.asarray(M.sum(axis=1)).ravel()
    diag_index = np.arange(total_dofs)
    M_lumped = sparse.coo_array(
        (row_sums, (diag_index, diag_index)), shape=(total_dofs, total_dofs)
    ).tocsr()

    return AssemblyResult(
        K=K,
        M=M,
        M_lumped=M_lumped,
        volume=float(volume),
        distortion=distortion,
        map=dof_map,
        elemconv=elemconv,
        nodes=nodes,
        elements=elements,
        penta_list=penta_list,
        G=G,
        C=C,
        BK=BK,
        SG=SG,
        Te=Te,
        Fcen=Fcen,
        Kspin=Kspin,
        Ksigma=Ksigma,
        Krot=Krot,
        rotating_body_spin_speed=rotating_omega if rotating_body else None,
        rotating_body_normalized=rotating_normalized if rotating_body else None,
        element_constitutive=np.stack(element_constitutive),
        element_families=tuple(element_families),
        element_stiffness=tuple(element_matrices_k),
        element_materials=material_rows + 1,
    )


def _as_float_table(values: np.ndarray, name: str, width: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} must have shape (N, {width}).")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array.copy()


def _assemble_typed_model(
    nodes: np.ndarray,
    elements: np.ndarray,
    E: np.ndarray,
    nu: np.ndarray,
    rho: np.ndarray,
    *,
    element_types: tuple[str, ...] | list[str] | np.ndarray,
    shell_thickness: np.ndarray | float | None,
    elem_material: np.ndarray | None,
    gyro: bool,
    rotating_body: bool,
    spin_speed: float | None,
    stress_stiffening: bool,
    connections: ModelConnections | None,
) -> AssemblyResult:
    """Assemble explicit-family first-order solid/shell models.

    ``CTRIA3`` and ``CQUAD4`` activate a six-DOF node layout.  Solid rows are
    embedded in its translational DOFs, leaving their rotational DOFs free for
    future connection elements.  This is the maintenance boundary between the
    original solid-only API and WheelLife shell support.
    """
    nodes = _sort_nodes(_as_float_table(nodes, "nodes", 4))
    elements = _as_integer_table(elements, "elements")
    E = _as_material_vector(E, "E")
    nu = _as_material_vector(nu, "nu")
    rho = _as_material_vector(rho, "rho")
    _validate_material_lengths(E, nu, rho)
    if element_types is None:
        if elements.shape[1] != 9:
            raise ValueError("connections currently support first-order elements only.")
        types = tuple(
            "CPENTA6" if row[3] == row[4] and row[7] == row[8] else "HEXA8"
            for row in elements
        )
    else:
        types = tuple(str(value).upper() for value in element_types)
    if len(types) != elements.shape[0]:
        raise ValueError("element_types must contain one family for each element row.")
    allowed = {"HEXA8", "CPENTA6", "CTRIA3", "CQUAD4"}
    unknown = set(types) - allowed
    if unknown:
        raise ValueError(
            f"Unsupported typed element family/families: {sorted(unknown)}."
        )
    if elements.shape[1] != 9:
        raise ValueError("Typed solid/shell models use 9-column first-order rows.")
    shell_mask = np.array([kind in {"CTRIA3", "CQUAD4"} for kind in types])
    if connections is not None and not np.any(shell_mask):
        # Solids do not supply rotational stiffness.  Their shared 6-DOF
        # connection layout therefore needs all unreferenced rotations fixed.
        rotational_nodes = {
            int(item.node_id)
            for item in connections.boundary_conditions
            if int(item.dof) > 3
        }
        for tie in connections.rbe2:
            if any(int(dof) > 3 for dof in tie.dofs):
                rotational_nodes.add(int(tie.master_node))
                rotational_nodes.update(int(node) for node in tie.dependent_nodes)
        for tie in connections.rbe3:
            if any(int(dof) > 3 for dof in tie.dofs):
                # The RBE3 reference rotations are already dependent DOFs.
                # Do not also add automatic solid-model rotation SPCs there.
                rotational_nodes.add(int(tie.reference_node))
        added = tuple(
            BoundaryCondition(int(node_id), dof)
            for node_id in nodes[:, 0]
            if int(node_id) not in rotational_nodes
            for dof in (4, 5, 6)
        )
        if added:
            connections = dataclasses.replace(
                connections,
                boundary_conditions=(*connections.boundary_conditions, *added),
            )
    if not np.any(shell_mask) and connections is None:
        raise ValueError(
            "element_types is only needed for models containing CTRIA3 or CQUAD4."
        )
    if (rotating_body or stress_stiffening) and np.any(shell_mask):
        raise NotImplementedError(
            "Rotating-body and stress-stiffening assembly is not defined for "
            "mixed shell models; shells are intentionally non-spinning."
        )
    if spin_speed is not None and spin_speed <= 0.0:
        raise ValueError("spin_speed must be positive when provided.")
    rotating_omega = 1000.0 if spin_speed is None else float(spin_speed)
    thickness = (_typed_shell_thickness(shell_thickness, elements.shape[0], shell_mask)
                 if np.any(shell_mask) else np.full(elements.shape[0], np.nan))
    material_rows = _material_rows(elements, E, elem_material)
    node_ids = _validate_node_ids(nodes)
    id_to_row = {int(node_id): row for row, node_id in enumerate(node_ids)}
    total_dofs = 6 * nodes.shape[0]
    matrices_k: list[np.ndarray] = []
    matrices_m: list[np.ndarray] = []
    matrices_g: list[np.ndarray] = []
    matrices_c: list[np.ndarray] = []
    vectors_fcen: list[np.ndarray] = []
    matrices_kspin: list[np.ndarray] = []
    maps: list[np.ndarray] = []
    families: list[str] = []
    recovery: list[object] = []
    constitutive: list[np.ndarray] = []
    elemconv = np.zeros((elements.shape[0], 8), dtype=np.int64)
    dof_map = np.full((elements.shape[0], 48), -1, dtype=np.int64)
    distortion = np.zeros((elements.shape[0], 2), dtype=float)
    penta_rows: list[tuple[int, int]] = []
    volume = 0.0

    for index, (row, family) in enumerate(zip(elements, types, strict=True)):
        count = {"HEXA8": 8, "CPENTA6": 6, "CTRIA3": 3, "CQUAD4": 4}[family]
        connectivity = (row[[1, 2, 3, 5, 6, 7]] if family == "CPENTA6" and row[3] == row[4]
                        else row[1 : count + 1])
        if np.any(connectivity <= 0):
            raise ValueError(
                f"Element {int(row[0])} has missing {family} connectivity."
            )
        try:
            rows = np.array(
                [id_to_row[int(node)] for node in connectivity], dtype=np.int64
            )
        except KeyError as exc:
            raise ValueError(
                f"Element {int(row[0])} references missing node {exc.args[0]}."
            ) from exc
        coord = nodes[rows, 1:4]
        mat = material_rows[index]
        if family == "CTRIA3":
            result = ctria3_element(E[mat], nu[mat], rho[mat], thickness[index], coord)
            local_map = _element_dofs6(rows)
            recovery.append(result)
        elif family == "CQUAD4":
            result = cquad4_element(E[mat], nu[mat], rho[mat], thickness[index], coord)
            local_map = _element_dofs6(rows)
            recovery.append(result)
        elif family == "HEXA8":
            result = hexa8_element(
                E[mat], nu[mat], rho[mat], coord, HEXA8_SHAPE_FUNCTIONS
            )
            local_map = _element_dofs6(rows)
            result = _embed_solid_result(result, count)
            recovery.append(None)
            constitutive.append(result.D)
            if gyro:
                G, C = hexa8_rotordynamic_matrices(
                    rho[mat], coord, HEXA8_SHAPE_FUNCTIONS
                )
                matrices_g.append(_embed_translational_matrix(G, count))
                matrices_c.append(_embed_translational_matrix(C, count))
            if rotating_body:
                fcen, kspin = hexa8_centrifugal_matrices(
                    rho[mat], coord, HEXA8_SHAPE_FUNCTIONS, rotating_omega
                )
                vectors_fcen.append(_embed_translational_vector(fcen, count))
                matrices_kspin.append(_embed_translational_matrix(kspin, count))
        else:
            # Explicit CPENTA6 rows use their six unique nodes rather than the
            # legacy repeated-node representation required by the solid API.
            result = penta6_element(
                E[mat], nu[mat], rho[mat], coord, HEXA8_SHAPE_FUNCTIONS
            )
            local_map = _element_dofs6(rows)
            result = _embed_solid_result(result, count)
            recovery.append(None)
            constitutive.append(result.D)
            penta_rows.append((int(row[0]), index))
            if gyro:
                G, C = penta6_rotordynamic_matrices(
                    rho[mat], coord, HEXA8_SHAPE_FUNCTIONS
                )
                matrices_g.append(_embed_translational_matrix(G, count))
                matrices_c.append(_embed_translational_matrix(C, count))
            if rotating_body:
                fcen, kspin = penta6_centrifugal_matrices(
                    rho[mat], coord, rotating_omega
                )
                vectors_fcen.append(_embed_translational_vector(fcen, count))
                matrices_kspin.append(_embed_translational_matrix(kspin, count))
        if gyro and family in {"CTRIA3", "CQUAD4"}:
            matrices_g.append(np.zeros_like(result.K))
            matrices_c.append(np.zeros_like(result.K))
        matrices_k.append(result.K)
        matrices_m.append(result.M)
        maps.append(local_map)
        families.append(family.lower())
        elemconv[index, :count] = rows
        dof_map[index, : local_map.size] = local_map
        distortion[index] = [row[0], result.distortion]
        volume += result.volume

    K = _assemble_sparse(matrices_k, maps, total_dofs)
    M = _assemble_sparse(matrices_m, maps, total_dofs)
    G = _assemble_sparse(matrices_g, maps, total_dofs) if gyro else None
    C = (_assemble_sparse(matrices_c, maps, total_dofs) if gyro else
         (sparse.csr_array((total_dofs, total_dofs)) if connections is not None else None))
    Fcen = (
        _assemble_vector(vectors_fcen, maps, total_dofs)
        if rotating_body else None
    )
    Kspin = (
        _assemble_sparse(matrices_kspin, maps, total_dofs)
        if rotating_body else None
    )
    T = u0 = free = constrained = None
    if connections is not None:
        assert C is not None
        K, M, C = add_connection_matrices(K, M, C, nodes, connections)
        T, u0, free, constrained = constraint_transformation(nodes, connections)
    Ksigma = None
    Krot = None if Kspin is None else -Kspin
    if stress_stiffening:
        if Fcen is None or Kspin is None or T is None or u0 is None:
            raise ValueError(
                "Stress-stiffening requires rotating-body assembly with connections."
            )
        preload = _connection_preload_displacement(K, Fcen, T, u0)
        sigma_matrices = []
        for family, rows, constitutive_matrix, local_map in zip(
            families, elemconv, constitutive, maps, strict=True
        ):
            count = 8 if family == "hexa8" else 6
            coordinates = nodes[rows[:count], 1:4]
            translational = local_map.reshape(-1, 6)[:, :3].ravel()
            local_sigma = _stress_stiffness_element(
                family, coordinates, constitutive_matrix, preload[translational]
            )
            sigma_matrices.append(_embed_translational_matrix(local_sigma, count))
        Ksigma = _assemble_sparse(sigma_matrices, maps, total_dofs)
        Krot = (Ksigma - Kspin).tocsr()
    diagonal = np.arange(total_dofs)
    M_lumped = sparse.coo_array(
        (np.asarray(M.sum(axis=1)).ravel(), (diagonal, diagonal)),
        shape=(total_dofs, total_dofs),
    ).tocsr()
    result = AssemblyResult(
        K=K,
        M=M,
        M_lumped=M_lumped,
        volume=float(volume),
        distortion=distortion,
        map=dof_map,
        elemconv=elemconv,
        nodes=nodes,
        elements=elements,
        penta_list=np.asarray(penta_rows, dtype=np.int64).reshape(-1, 2),
        G=G,
        C=C,
        Fcen=Fcen,
        Kspin=Kspin,
        Ksigma=Ksigma,
        Krot=Krot,
        rotating_body_spin_speed=spin_speed,
        rotating_body_normalized=rotating_body and spin_speed is None,
        element_constitutive=tuple(constitutive),
        element_families=tuple(families),
        dofs_per_node=6,
        element_recovery=tuple(recovery),
        element_stiffness=tuple(matrices_k),
        element_materials=material_rows + 1,
    )
    if T is not None:
        assert u0 is not None and free is not None and constrained is not None
        return dataclasses.replace(
            result,
            T=T,
            K_reduced=(T.T @ K @ T).tocsr(),
            M_reduced=(T.T @ M @ T).tocsr(),
            C_reduced=(T.T @ C @ T).tocsr(),
            prescribed_displacements=u0,
            free_dofs=free,
            constrained_dofs=constrained,
        )
    return result


def _connection_preload_displacement(K, force, transform, prescribed):
    """Solve the affine connection-constrained centrifugal preload system."""
    reduced_k = (transform.T @ K @ transform).tocsr()
    reduced_force = np.asarray(transform.T @ (force - K @ prescribed)).ravel()
    q = sparse_linalg.spsolve(reduced_k, reduced_force)
    return np.asarray(transform @ q).ravel() + prescribed


def _typed_shell_thickness(
    values: np.ndarray | float | None, count: int, shell_mask: np.ndarray
) -> np.ndarray:
    if values is None:
        raise ValueError(
            "shell_thickness is required when CTRIA3 or CQUAD4 elements are present."
        )
    raw = np.asarray(values, dtype=float)
    if raw.ndim == 0:
        raw = np.full(count, float(raw))
    if (
        raw.shape != (count,)
        or not np.all(np.isfinite(raw[shell_mask]))
        or np.any(raw[shell_mask] <= 0)
    ):
        raise ValueError(
            "shell_thickness must be a positive scalar or one value per element."
        )
    return raw


def _element_dofs6(node_rows: np.ndarray) -> np.ndarray:
    return np.repeat(node_rows, 6) * 6 + np.tile(
        np.arange(6, dtype=np.int64), node_rows.size
    )


def _embed_translational_matrix(matrix: np.ndarray, nodes: int) -> np.ndarray:
    out = np.zeros((nodes * 6, nodes * 6), dtype=float)
    translational = np.array([6 * i + j for i in range(nodes) for j in range(3)])
    out[np.ix_(translational, translational)] = matrix
    return out


def _embed_translational_vector(vector: np.ndarray, nodes: int) -> np.ndarray:
    """Embed a solid XYZ vector in the translational slots of a 6-DOF element."""
    out = np.zeros(nodes * 6, dtype=float)
    out.reshape(nodes, 6)[:, :3] = np.asarray(vector).reshape(nodes, 3)
    return out


def _embed_solid_result(result, nodes: int):
    """Adapt a solid element result to the common six-DOF typed assembly."""
    return dataclasses.replace(
        result,
        K=_embed_translational_matrix(result.K, nodes),
        M=_embed_translational_matrix(result.M, nodes),
    )


def _as_integer_table(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1] not in (9, 21):
        raise ValueError(f"{name} must have shape (N, 9) or (N, 21).")
    if not np.all(np.isfinite(array.astype(float))):
        raise ValueError(f"{name} contains non-finite values.")
    rounded = np.rint(array.astype(float))
    if not np.allclose(array.astype(float), rounded, rtol=0.0, atol=1e-9):
        raise ValueError(f"{name} must contain integer IDs.")
    return rounded.astype(np.int64)


def _as_material_vector(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one material value.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} contains non-finite values.")
    return array


def _validate_material_lengths(E: np.ndarray, nu: np.ndarray, rho: np.ndarray) -> None:
    if E.size != nu.size or E.size != rho.size:
        raise ValueError("E, nu, and rho must have the same length.")


def _detect_order(elements: np.ndarray) -> int:
    if elements.shape[1] == 9:
        return 1
    if elements.shape[1] == 21:
        return 2
    raise ValueError("Unable to detect element order from element table width.")


def _sort_nodes(nodes: np.ndarray) -> np.ndarray:
    if np.all(nodes[:-1, 0] <= nodes[1:, 0]):
        return nodes
    warnings.warn(
        "Node table was not sorted by node_id and has been sorted.",
        UserWarning,
        stacklevel=2,
    )
    return nodes[np.argsort(nodes[:, 0], kind="stable"), :]


def _validate_node_ids(nodes: np.ndarray) -> np.ndarray:
    rounded = np.rint(nodes[:, 0])
    if not np.allclose(nodes[:, 0], rounded, rtol=0.0, atol=1e-9):
        raise ValueError("Node IDs must be integers.")
    node_ids = rounded.astype(np.int64)
    if np.unique(node_ids).size != node_ids.size:
        raise ValueError("Node IDs must be unique.")
    return node_ids


def _material_rows(
    elements: np.ndarray,
    E: np.ndarray,
    elem_material: np.ndarray | None,
) -> np.ndarray:
    if elem_material is None:
        if E.size > 1:
            raise ValueError("elem_material is required when multiple materials exist.")
        return np.zeros(elements.shape[0], dtype=np.int64)

    table_values = np.asarray(elem_material)
    if table_values.ndim != 2 or table_values.shape[1] != 2:
        raise ValueError("elem_material must have shape (n_elements, 2).")
    if not np.all(np.isfinite(table_values.astype(float))):
        raise ValueError("elem_material contains non-finite values.")
    rounded = np.rint(table_values.astype(float))
    if not np.allclose(table_values.astype(float), rounded, rtol=0.0, atol=1e-9):
        raise ValueError("elem_material must contain integer IDs.")
    table = rounded.astype(np.int64)
    if table.shape[0] != elements.shape[0]:
        raise ValueError("elem_material must have shape (n_elements, 2).")

    row_by_element_id = {int(row[0]): int(row[1]) - 1 for row in table}
    material_rows = np.zeros(elements.shape[0], dtype=np.int64)
    for index, element_id in enumerate(elements[:, 0]):
        try:
            material_row = row_by_element_id[int(element_id)]
        except KeyError as exc:
            raise ValueError(
                f"elem_material does not contain element {int(element_id)}."
            ) from exc
        if material_row < 0 or material_row >= E.size:
            raise ValueError(
                f"Element {int(element_id)} references material {material_row + 1}, "
                f"but only {E.size} material rows exist."
            )
        material_rows[index] = material_row
    return material_rows


def _element_dofs(node_rows: np.ndarray) -> np.ndarray:
    return np.repeat(node_rows, 3) * 3 + np.tile(
        np.arange(3, dtype=np.int64), node_rows.size
    )


def _assemble_sparse(
    element_matrices: list[np.ndarray], maps: list[np.ndarray], total_dofs: int
) -> sparse.csr_array:
    row_blocks: list[np.ndarray] = []
    col_blocks: list[np.ndarray] = []
    data_blocks: list[np.ndarray] = []
    for matrix, dofs in zip(element_matrices, maps, strict=True):
        n_local = dofs.size
        rows = np.repeat(dofs[:, np.newaxis], n_local, axis=1)
        cols = np.repeat(dofs[np.newaxis, :], n_local, axis=0)
        values = np.asarray(matrix).ravel()
        keep = values != 0.0
        row_blocks.append(rows.ravel()[keep])
        col_blocks.append(cols.ravel()[keep])
        data_blocks.append(values[keep])

    assembled = sparse.coo_array(
        (
            np.concatenate(data_blocks),
            (np.concatenate(row_blocks), np.concatenate(col_blocks)),
        ),
        shape=(total_dofs, total_dofs),
    ).tocsr()
    # Duplicate element contributions can cancel exactly at assembly time.
    assembled.eliminate_zeros()
    return assembled


def _assemble_vector(
    element_vectors: list[np.ndarray], maps: list[np.ndarray], total_dofs: int
) -> np.ndarray:
    vector = np.zeros(total_dofs, dtype=float)
    for element_vector, dofs in zip(element_vectors, maps, strict=True):
        np.add.at(vector, dofs, element_vector)
    return vector


def _rotating_element_force(
    family: str, density: float, coords: np.ndarray, omega: float
) -> np.ndarray:
    if family == "hexa8":
        return hexa8_centrifugal_matrices(
            density, coords, HEXA8_SHAPE_FUNCTIONS, omega
        )[0]
    if family == "hexa20":
        return hexa20_centrifugal_matrices(
            density, coords, HEXA20_SHAPE_FUNCTIONS, omega
        )[0]
    if family == "penta6":
        return penta6_centrifugal_matrices(density, coords, omega)[0]
    if family == "penta15":
        return penta15_centrifugal_matrices(
            density, coords, PENTA15_SHAPE_FUNCTIONS, omega
        )[0]
    raise ValueError(f"Unsupported rotating-body element family {family!r}.")


def _spin_softening_from_mass(M: sparse.csr_array, omega: float) -> sparse.csr_array:
    """Return the positive softening matrix for z-axis rotation."""
    dof_count = M.shape[0]
    components = np.arange(dof_count, dtype=np.int64) % 3
    projector = sparse.diags(
        np.where(components == 2, 0.0, omega * omega),
        format="csr",
    )
    Kspin = (projector @ M).tocsr()
    return ((Kspin + Kspin.T) * 0.5).tocsr()


def _stress_stiffness_element(
    family: str, coords: np.ndarray, D: np.ndarray, displacement: np.ndarray
) -> np.ndarray:
    if family == "hexa8":
        return hexa8_stress_stiffness(coords, HEXA8_SHAPE_FUNCTIONS, D, displacement)
    if family == "hexa20":
        return hexa20_stress_stiffness(coords, HEXA20_SHAPE_FUNCTIONS, D, displacement)
    if family in {"penta6", "cpenta6"}:
        return penta6_stress_stiffness(coords, D, displacement)
    if family == "penta15":
        return penta15_stress_stiffness(
            coords, PENTA15_SHAPE_FUNCTIONS, D, displacement
        )
    raise ValueError(f"Unsupported stress-stiffening element family {family!r}.")


def _static_preload_displacement(
    K: sparse.csr_array,
    F: np.ndarray,
    node_ids: np.ndarray,
    static_constrained_nodes: np.ndarray | None,
) -> np.ndarray:
    if static_constrained_nodes is None:
        warnings.warn(
            "Stress-stiffening requested without static_constrained_nodes; "
            "using an unconstrained least-squares preload solve that may "
            "contain rigid-body drift.",
            UserWarning,
            stacklevel=2,
        )
        return sparse_linalg.lsmr(K, F)[0]

    constrained_node_ids = _as_node_id_vector(static_constrained_nodes)
    row_by_node_id = {int(node_id): index for index, node_id in enumerate(node_ids)}
    constrained_rows = []
    for node_id in constrained_node_ids:
        try:
            constrained_rows.append(row_by_node_id[int(node_id)])
        except KeyError as exc:
            raise ValueError(
                f"static_constrained_nodes references missing node {int(node_id)}."
            ) from exc

    constrained_dofs = _element_dofs(np.asarray(constrained_rows, dtype=np.int64))
    total_dofs = K.shape[0]
    fixed = np.zeros(total_dofs, dtype=bool)
    fixed[constrained_dofs] = True
    free = np.flatnonzero(~fixed)
    displacement = np.zeros(total_dofs, dtype=float)
    if free.size == 0:
        return displacement

    Kff = K[free, :][:, free]
    Ff = F[free]
    displacement[free] = sparse_linalg.spsolve(Kff, Ff)
    return displacement


def _as_node_id_vector(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim == 0:
        array = array.reshape(1)
    array = array.reshape(-1)
    if not np.all(np.isfinite(array.astype(float))):
        raise ValueError("static_constrained_nodes contains non-finite values.")
    rounded = np.rint(array.astype(float))
    if not np.allclose(array.astype(float), rounded, rtol=0.0, atol=1e-9):
        raise ValueError("static_constrained_nodes must contain integer node IDs.")
    return rounded.astype(np.int64)
