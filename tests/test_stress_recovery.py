from __future__ import annotations

import numpy as np
import pytest

from pypolifemo import assemble
from pypolifemo.elements.hexa8 import elasticity_matrix
from pypolifemo.io import read_pch_dmig, read_solid_bdf


@pytest.mark.parametrize(
    ("case_name", "order", "node_count", "gauss_count"),
    [
        ("01_chexa8_single_straight", 1, 8, 8),
        ("04_chexa20_single_straight", 2, 20, 27),
        ("06_cpenta6_single_straight", 1, 6, 6),
        ("08_cpenta15_single_straight", 2, 15, 21),
    ],
)
def test_recovery_returns_exact_affine_strain_and_stress(
    test_library, case_name, order, node_count, gauss_count
):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=order,
        elem_material=deck.elem_material,
    )
    expected_strain = np.array([1.0e-3, -2.0e-3, 3.0e-3, 0.0, 0.0, 0.0])
    displacement = np.zeros(result.nodes.shape[0] * 3)
    displacement[0::3] = expected_strain[0] * result.nodes[:, 1]
    displacement[1::3] = expected_strain[1] * result.nodes[:, 2]
    displacement[2::3] = expected_strain[2] * result.nodes[:, 3]

    recovered = result.recover_strains_stresses(displacement)
    expected_stress = elasticity_matrix(deck.E[0], deck.nu[0]) @ expected_strain
    np.testing.assert_allclose(
        recovered.gauss_strains[0, :gauss_count],
        np.tile(expected_strain, (gauss_count, 1)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        recovered.element_nodal_strains[0, :node_count],
        np.tile(expected_strain, (node_count, 1)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        recovered.nodal_strains,
        np.tile(expected_strain, (result.nodes.shape[0], 1)),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        recovered.gauss_stresses[0, :gauss_count],
        np.tile(expected_stress, (gauss_count, 1)),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        recovered.element_nodal_stresses[0, :node_count],
        np.tile(expected_stress, (node_count, 1)),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        recovered.nodal_stresses,
        np.tile(expected_stress, (result.nodes.shape[0], 1)),
        atol=1e-7,
    )
    assert np.all(recovered.nodal_counts == 1)
    assert np.all(np.isnan(recovered.gauss_strains[0, gauss_count:]))
    assert np.all(np.isnan(recovered.element_nodal_strains[0, node_count:]))

    reactions = (result.K @ displacement).reshape(-1, 3)
    np.testing.assert_allclose(reactions.sum(axis=0), 0.0, atol=1e-8)
    expected_energy = 0.5 * result.volume * expected_strain @ expected_stress
    actual_energy = 0.5 * displacement @ result.K @ displacement
    np.testing.assert_allclose(actual_energy, expected_energy, rtol=1e-10, atol=1e-12)


def test_recovery_rejects_incorrect_global_displacement_length(test_library):
    deck = read_solid_bdf(test_library / "01_chexa8_single_straight.bdf")
    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        elem_material=deck.elem_material,
    )

    with pytest.raises(ValueError, match="displacement must have shape"):
        result.recover_strains_stresses(np.zeros(result.K.shape[0] - 1))


def _patch_displacement(nodes: np.ndarray, patch: str) -> tuple[np.ndarray, np.ndarray]:
    coordinates = nodes[:, 1:4]
    x, y, z = coordinates.T
    if patch == "uniaxial_x":
        components = (1e-3 * x, -3e-4 * y, -3e-4 * z)
        strain = (1e-3, -3e-4, -3e-4, 0.0, 0.0, 0.0)
    elif patch == "pure_shear_xy":
        components = (5e-4 * y, 5e-4 * x, np.zeros_like(x))
        strain = (0.0, 0.0, 0.0, 1e-3, 0.0, 0.0)
    elif patch == "volumetric":
        components = (5e-4 * x, 5e-4 * y, 5e-4 * z)
        strain = (5e-4, 5e-4, 5e-4, 0.0, 0.0, 0.0)
    elif patch == "mixed_linear":
        components = (
            1e-3 * x + 2e-4 * y - 1e-4 * z,
            -2e-4 * x + 7e-4 * y + 1e-4 * z,
            3e-4 * x - 1e-4 * y + 4e-4 * z,
        )
        strain = (1e-3, 7e-4, 4e-4, 0.0, 0.0, 2e-4)
    else:
        raise ValueError(f"Unknown patch: {patch}")
    displacement = np.empty(nodes.shape[0] * 3)
    displacement[0::3], displacement[1::3], displacement[2::3] = components
    return displacement, np.asarray(strain)


def _reorder_to_dmig(matrix: np.ndarray, nodes: np.ndarray, dofs: np.ndarray) -> np.ndarray:
    row_by_dof = {
        (int(node_id), component): index * 3 + component - 1
        for index, node_id in enumerate(nodes[:, 0].astype(int))
        for component in (1, 2, 3)
    }
    indices = [row_by_dof[(int(node_id), int(component))] for node_id, component in dofs]
    return matrix[np.ix_(indices, indices)]


@pytest.mark.parametrize(
    ("case_name", "patch", "energy_relative_tolerance"),
    (
        ("16_chexa8_affine_uniaxial_x_patch_straight", "uniaxial_x", 1e-8),
        ("17_chexa8_affine_pure_shear_xy_patch_distorted", "pure_shear_xy", 1e-8),
        ("18_chexa20_affine_mixed_linear_patch_distorted", "mixed_linear", 1e-5),
        ("19_cpenta6_affine_volumetric_patch_straight", "volumetric", 2e-4),
        ("20_cpenta15_affine_mixed_linear_patch_distorted", "mixed_linear", 6e-3),
    ),
)
def test_affine_patch_fixtures_recover_strain_and_match_nastran_energy(
    test_library, case_name, patch, energy_relative_tolerance
):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    result = assemble(
        deck.nodes, deck.elements, deck.E, deck.nu, deck.rho,
        order=deck.order, elem_material=deck.elem_material,
    )
    displacement, expected_strain = _patch_displacement(result.nodes, patch)
    recovered = result.recover_strains_stresses(displacement)
    np.testing.assert_allclose(
        recovered.nodal_strains,
        np.tile(expected_strain, (result.nodes.shape[0], 1)),
        atol=1e-11,
    )
    np.testing.assert_allclose(
        (result.K @ displacement).reshape(-1, 3).sum(axis=0), 0.0, atol=1e-8
    )

    reference = read_pch_dmig(test_library / f"{case_name}.pch", ["KAAX"])["KAAX"]
    stiffness = _reorder_to_dmig(result.K.toarray(), result.nodes, reference.dofs)
    node_rows = {int(node_id): index for index, node_id in enumerate(result.nodes[:, 0])}
    indices = [node_rows[int(node_id)] * 3 + int(component) - 1 for node_id, component in reference.dofs]
    ordered_displacement = displacement[indices]
    candidate_energy = 0.5 * ordered_displacement @ stiffness @ ordered_displacement
    reference_energy = (
        0.5 * ordered_displacement @ reference.matrix.toarray() @ ordered_displacement
    )
    assert abs(candidate_energy - reference_energy) / reference_energy <= energy_relative_tolerance
