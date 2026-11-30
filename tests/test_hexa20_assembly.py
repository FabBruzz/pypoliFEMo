from __future__ import annotations

import numpy as np
import pytest

from pypolifemo import assemble
from pypolifemo.io import read_pch_dmig, read_solid_bdf


def _reorder_to_dmig(matrix, nodes, dofs):
    node_ids = nodes[:, 0].astype(int)
    row_by_dof = {
        (int(node_id), component): node_index * 3 + component - 1
        for node_index, node_id in enumerate(node_ids)
        for component in (1, 2, 3)
    }
    indices = [
        row_by_dof[(int(node_id), int(component))] for node_id, component in dofs
    ]
    dense = matrix.toarray()
    return dense[np.ix_(indices, indices)]


@pytest.mark.parametrize(
    "case_name",
    [
        "04_chexa20_single_straight",
        "05_chexa20_single_distorted",
        "18_chexa20_affine_mixed_linear_patch_distorted",
        "21_chexa20_high_aspect_ratio_distorted",
    ],
)
def test_hexa20_default_reduced_shear_matches_nastran(test_library, case_name):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    reference = read_pch_dmig(test_library / f"{case_name}.pch", ["KAAX", "MAAX"])

    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
    )

    stiffness = _reorder_to_dmig(result.K, result.nodes, reference["KAAX"].dofs)
    mass = _reorder_to_dmig(result.M, result.nodes, reference["MAAX"].dofs)
    stiffness_diff = stiffness - reference["KAAX"].matrix.toarray()
    mass_diff = mass - reference["MAAX"].matrix.toarray()
    stiffness_rel = np.linalg.norm(stiffness_diff, "fro") / np.linalg.norm(
        reference["KAAX"].matrix.toarray(), "fro"
    )
    mass_rel = np.linalg.norm(mass_diff, "fro") / np.linalg.norm(
        reference["MAAX"].matrix.toarray(), "fro"
    )

    assert result.K.shape[0] == result.K.shape[1]
    assert result.M.shape == result.K.shape
    assert stiffness_rel < 5e-4
    assert np.max(np.abs(stiffness_diff)) < 100.0
    assert mass_rel < 1e-6
    assert np.max(np.abs(mass_diff)) < 1e-18


@pytest.mark.parametrize(
    "case_name",
    [
        "08_cpenta15_single_straight",
        "09_cpenta15_single_distorted",
        "13_cpenta15_two_separated_distorted_multimaterial",
        "20_cpenta15_affine_mixed_linear_patch_distorted",
        "22_cpenta15_slender_pair_multimaterial",
    ],
)
def test_penta15_cases_match_relaxed_matlab_validation(test_library, case_name):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    reference = read_pch_dmig(test_library / f"{case_name}.pch", ["KAAX", "MAAX"])

    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
    )

    stiffness = _reorder_to_dmig(result.K, result.nodes, reference["KAAX"].dofs)
    mass = _reorder_to_dmig(result.M, result.nodes, reference["MAAX"].dofs)
    stiffness_diff = stiffness - reference["KAAX"].matrix.toarray()
    mass_diff = mass - reference["MAAX"].matrix.toarray()
    stiffness_rel = np.linalg.norm(stiffness_diff, "fro") / np.linalg.norm(
        reference["KAAX"].matrix.toarray(), "fro"
    )
    mass_rel = np.linalg.norm(mass_diff, "fro") / np.linalg.norm(
        reference["MAAX"].matrix.toarray(), "fro"
    )

    assert result.penta_list.shape[0] >= 1
    assert stiffness_rel < 0.08
    assert mass_rel < 1e-6


def test_mixed_hexa20_penta15_case15_mass_matches_nastran(test_library):
    deck = read_solid_bdf(test_library / "15_mixed_chexa20_cpenta15_multimaterial.bdf")
    reference = read_pch_dmig(
        test_library / "15_mixed_chexa20_cpenta15_multimaterial.pch",
        ["KAAX", "MAAX"],
    )

    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
    )

    stiffness = _reorder_to_dmig(result.K, result.nodes, reference["KAAX"].dofs)
    mass = _reorder_to_dmig(result.M, result.nodes, reference["MAAX"].dofs)
    stiffness_diff = stiffness - reference["KAAX"].matrix.toarray()
    mass_diff = mass - reference["MAAX"].matrix.toarray()
    stiffness_rel = np.linalg.norm(stiffness_diff, "fro") / np.linalg.norm(
        reference["KAAX"].matrix.toarray(), "fro"
    )
    mass_rel = np.linalg.norm(mass_diff, "fro") / np.linalg.norm(
        reference["MAAX"].matrix.toarray(), "fro"
    )

    assert result.K.shape == (105, 105)
    assert result.M.shape == (105, 105)
    assert result.penta_list.tolist() == [[2, 1]]
    assert stiffness_rel < 0.01
    assert mass_rel < 1e-6
