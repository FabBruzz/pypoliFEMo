"""Element and nodal strain/stress recovery for supported solid elements."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from .elements.hexa20 import _jacobian_matrix as _jacobian_matrix20
from .elements.hexa8 import _jacobian_matrix as _jacobian_matrix8
from .elements.penta15 import _jacobian_matrix as _jacobian_matrix15
from .elements.rotordynamics import (
    _penta6_jacobian_matrix,
    _penta6_quadrature_tables,
    _strain_displacement_matrix,
)
from .shape_functions.hexa import HEXA8_SHAPE_FUNCTIONS
from .shape_functions.hexa20 import HEXA20_SHAPE_FUNCTIONS
from .shape_functions.penta15 import PENTA15_SHAPE_FUNCTIONS

if TYPE_CHECKING:
    from .assembly import AssemblyResult


@dataclasses.dataclass(frozen=True)
class StressRecoveryResult:
    """Strains and stresses at integration points, element nodes, and mesh nodes.

    Element arrays use ``NaN`` padding for rows beyond an element's native
    node or Gauss-point count. Strain components are ``xx, yy, zz, xy, yz,
    xz`` with engineering shear strains; stresses use the matching Voigt order.
    """

    gauss_strains: np.ndarray
    gauss_stresses: np.ndarray
    element_nodal_strains: np.ndarray
    element_nodal_stresses: np.ndarray
    nodal_strains: np.ndarray
    nodal_stresses: np.ndarray
    nodal_counts: np.ndarray
    shell_mid_stresses: np.ndarray | None = None
    shell_top_stresses: np.ndarray | None = None
    shell_bottom_stresses: np.ndarray | None = None


def recover_strains_stresses(
    result: AssemblyResult, displacement: np.ndarray
) -> StressRecoveryResult:
    """Recover strains and stresses from a global translational displacement.

    Gauss-point values are evaluated with each family's native interpolation and
    quadrature. Nodal values are extrapolated with a least-squares fit in the
    element shape-function space; shared mesh nodes are then arithmetic means
    of their incident element contributions.
    """
    displacement = np.asarray(displacement, dtype=float).reshape(-1)
    dof_count = result.nodes.shape[0] * result.dofs_per_node
    if displacement.shape != (dof_count,):
        raise ValueError(f"displacement must have shape ({dof_count},).")
    # Typed all-solid models retain a tuple of ``None`` placeholders so that
    # their element indexing matches mixed shell/solid models.  Only dispatch
    # to shell recovery when at least one actual shell recovery record exists.
    if any(record is not None for record in result.element_recovery):
        return _recover_typed_shells(result, displacement)
    if (
        result.element_constitutive is None
        or len(result.element_families) != result.elements.shape[0]
    ):
        raise ValueError("Assembly result does not contain constitutive recovery data.")

    element_count = result.elements.shape[0]
    max_nodes = 20
    max_gauss_points = 27
    gauss_strains = np.full((element_count, max_gauss_points, 6), np.nan)
    gauss_stresses = np.full((element_count, max_gauss_points, 6), np.nan)
    element_nodal_strains = np.full((element_count, max_nodes, 6), np.nan)
    element_nodal_stresses = np.full((element_count, max_nodes, 6), np.nan)
    nodal_strain_sum = np.zeros((result.nodes.shape[0], 6), dtype=float)
    nodal_stress_sum = np.zeros((result.nodes.shape[0], 6), dtype=float)
    nodal_counts = np.zeros(result.nodes.shape[0], dtype=np.int64)

    for element_index, family in enumerate(result.element_families):
        node_count, values, dxi, deta, dzeta, jacobian_matrix = _family_tables(family)
        node_rows = result.elemconv[element_index, :node_count]
        coords = result.nodes[node_rows, 1:4]
        if result.dofs_per_node == 6:
            # Typed solid models embed translational DOFs in a six-DOF
            # connection layout.  Exclude the unused rotational slots before
            # feeding a 3-DOF solid B matrix.
            local_map = result.map[element_index, : node_count * 6]
            element_dofs = local_map.reshape(node_count, 6)[:, :3].ravel()
        else:
            element_dofs = result.map[element_index, : node_count * 3]
        element_displacement = displacement[element_dofs]
        strains = _gauss_strains(
            coords, element_displacement, dxi, deta, dzeta, jacobian_matrix
        )
        stresses = strains @ result.element_constitutive[element_index].T
        nodal_strains = _extrapolate_to_nodes(values, strains)
        nodal_stresses = _extrapolate_to_nodes(values, stresses)

        point_count = values.shape[0]
        gauss_strains[element_index, :point_count] = strains
        gauss_stresses[element_index, :point_count] = stresses
        element_nodal_strains[element_index, :node_count] = nodal_strains
        element_nodal_stresses[element_index, :node_count] = nodal_stresses
        np.add.at(nodal_strain_sum, node_rows, nodal_strains)
        np.add.at(nodal_stress_sum, node_rows, nodal_stresses)
        np.add.at(nodal_counts, node_rows, 1)

    nodal_strains = np.full_like(nodal_strain_sum, np.nan)
    nodal_stresses = np.full_like(nodal_stress_sum, np.nan)
    present = nodal_counts > 0
    nodal_strains[present] = nodal_strain_sum[present] / nodal_counts[present, None]
    nodal_stresses[present] = nodal_stress_sum[present] / nodal_counts[present, None]
    return StressRecoveryResult(
        gauss_strains=gauss_strains,
        gauss_stresses=gauss_stresses,
        element_nodal_strains=element_nodal_strains,
        element_nodal_stresses=element_nodal_stresses,
        nodal_strains=nodal_strains,
        nodal_stresses=nodal_stresses,
        nodal_counts=nodal_counts,
    )


def _recover_typed_shells(
    result: AssemblyResult, displacement: np.ndarray
) -> StressRecoveryResult:
    """Recover WheelLife shell stresses for a six-DOF mixed assembly.

    Shell values are evaluated at the element centroid.  The explicit
    ``shell_*_stresses`` arrays carry the physically meaningful mid/top/bottom
    surface results in the shell's local material axes.  Existing generic
    arrays retain centroid values and NaN padding for solid rows.
    """
    count = result.elements.shape[0]
    gauss_strains = np.full((count, 27, 6), np.nan)
    gauss_stresses = np.full((count, 27, 6), np.nan)
    element_nodal_strains = np.full((count, 20, 6), np.nan)
    element_nodal_stresses = np.full((count, 20, 6), np.nan)
    mid = np.full((count, 6), np.nan)
    top = np.full((count, 6), np.nan)
    bottom = np.full((count, 6), np.nan)
    nodal_strain_sum = np.zeros((result.nodes.shape[0], 6))
    nodal_stress_sum = np.zeros((result.nodes.shape[0], 6))
    nodal_counts = np.zeros(result.nodes.shape[0], dtype=np.int64)
    for index, record in enumerate(result.element_recovery):
        if record is None:
            continue
        local_dofs = result.map[index, : record.K.shape[0]]
        u = displacement[local_dofs]
        generalized = record.B @ u
        # [epsx, epsy, gamma_xy, kx, ky, kxy, gamma_xz, gamma_yz]
        strain = np.array(
            [
                generalized[0],
                generalized[1],
                0.0,
                generalized[2],
                generalized[7],
                generalized[6],
            ]
        )
        mid[index] = record.Bstress_mid @ u
        top[index] = record.Bstress_top @ u
        bottom[index] = record.Bstress_bottom @ u
        gauss_strains[index, 0] = strain
        gauss_stresses[index, 0] = mid[index]
        node_count = 3 if result.element_families[index] == "ctria3" else 4
        node_rows = result.elemconv[index, :node_count]
        element_nodal_strains[index, :node_count] = strain
        element_nodal_stresses[index, :node_count] = mid[index]
        np.add.at(nodal_strain_sum, node_rows, strain)
        np.add.at(nodal_stress_sum, node_rows, mid[index])
        np.add.at(nodal_counts, node_rows, 1)
    nodal_strains = np.full_like(nodal_strain_sum, np.nan)
    nodal_stresses = np.full_like(nodal_stress_sum, np.nan)
    present = nodal_counts > 0
    nodal_strains[present] = nodal_strain_sum[present] / nodal_counts[present, None]
    nodal_stresses[present] = nodal_stress_sum[present] / nodal_counts[present, None]
    return StressRecoveryResult(
        gauss_strains,
        gauss_stresses,
        element_nodal_strains,
        element_nodal_stresses,
        nodal_strains,
        nodal_stresses,
        nodal_counts,
        mid,
        top,
        bottom,
    )


def _family_tables(family: str):
    if family == "hexa8":
        return (
            8,
            HEXA8_SHAPE_FUNCTIONS.n[:, 0, :8],
            HEXA8_SHAPE_FUNCTIONS.Ns,
            HEXA8_SHAPE_FUNCTIONS.Nt,
            HEXA8_SHAPE_FUNCTIONS.Nu,
            _jacobian_matrix8,
        )
    if family == "hexa20":
        return (
            20,
            HEXA20_SHAPE_FUNCTIONS.n27[:, 0, :20],
            HEXA20_SHAPE_FUNCTIONS.Ns27,
            HEXA20_SHAPE_FUNCTIONS.Nt27,
            HEXA20_SHAPE_FUNCTIONS.Nu27,
            _jacobian_matrix20,
        )
    if family in {"penta6", "cpenta6"}:
        values, dxi, deta, dzeta, _ = _penta6_quadrature_tables()
        return 6, values, dxi, deta, dzeta, _penta6_jacobian_matrix
    if family == "penta15":
        return (
            15,
            PENTA15_SHAPE_FUNCTIONS.values21,
            PENTA15_SHAPE_FUNCTIONS.Ns21,
            PENTA15_SHAPE_FUNCTIONS.Nt21,
            PENTA15_SHAPE_FUNCTIONS.Nu21,
            _jacobian_matrix15,
        )
    raise ValueError(f"Unsupported recovery element family {family!r}.")


def _gauss_strains(
    coords: np.ndarray,
    displacement: np.ndarray,
    dxi: np.ndarray,
    deta: np.ndarray,
    dzeta: np.ndarray,
    jacobian_matrix,
) -> np.ndarray:
    strains = np.empty((dxi.shape[0], 6), dtype=float)
    x, y, z = coords.T
    for point_index in range(dxi.shape[0]):
        jacobian = jacobian_matrix(
            x, y, z, dxi[point_index], deta[point_index], dzeta[point_index]
        )
        natural_derivatives = np.vstack(
            [dxi[point_index], deta[point_index], dzeta[point_index]]
        )
        derivatives = np.linalg.solve(jacobian, natural_derivatives)
        strains[point_index] = _strain_displacement_matrix(derivatives) @ displacement
    return strains


def _extrapolate_to_nodes(values: np.ndarray, gauss_values: np.ndarray) -> np.ndarray:
    """Fit integration-point values in the element shape-function space."""
    return np.linalg.lstsq(values, gauss_values, rcond=None)[0]
