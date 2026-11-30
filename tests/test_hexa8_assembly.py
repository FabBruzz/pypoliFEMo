from __future__ import annotations

import numpy as np
import pytest

from pypolifemo import assemble
from pypolifemo.io import read_pch_dmig, read_solid_bdf


@pytest.mark.parametrize(
    "case_name",
    [
        "01_chexa8_single_straight",
        "02_chexa8_single_mild_distortion",
        "03_chexa8_single_severe_distortion",
        "10_chexa8_multi_2x1x1_conformal_straight",
        "11_chexa8_multi_2x2x1_distorted_multimaterial",
    ],
)
def test_hexa8_assembly_matches_nastran_dmig(test_library, case_name):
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

    np.testing.assert_allclose(
        result.K.toarray(), reference["KAAX"].matrix.toarray(), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        result.M.toarray(), reference["MAAX"].matrix.toarray(), rtol=1e-6, atol=1e-20
    )
    assert result.K.shape == reference["KAAX"].matrix.shape
    assert result.M.shape == reference["MAAX"].matrix.shape
    assert result.volume > 0.0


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
    ("case_name", "expected_status"),
    [
        ("06_cpenta6_single_straight", "passed"),
        ("06_cpenta6_single_straight_v2", "passed"),
        ("07_cpenta6_single_distorted", "failed"),
        ("12_cpenta6_two_separated_distorted_multimaterial", "failed"),
        ("14_mixed_chexa8_cpenta6_singlematerial", "failed"),
        ("19_cpenta6_affine_volumetric_patch_straight", "passed"),
    ],
)
def test_penta6_matches_current_matlab_validation_status(
    test_library, case_name, expected_status
):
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

    status = "passed" if stiffness_rel <= 0.08 and mass_rel <= 1e-6 else "failed"
    assert result.penta_list.shape[0] >= 1
    assert status == expected_status


def test_penta6_case06_min_energy_residual(test_library):
    case_name = "06_cpenta6_single_straight"
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    reference = read_pch_dmig(test_library / f"{case_name}.pch", ["KAAX"])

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
    reference_stiffness = reference["KAAX"].matrix.toarray()
    stiffness_diff = stiffness - reference_stiffness
    stiffness_rel = np.linalg.norm(stiffness_diff, "fro") / np.linalg.norm(
        reference_stiffness, "fro"
    )
    pattern_mismatch = np.count_nonzero(
        (np.abs(stiffness) > 1e-10) != (np.abs(reference_stiffness) > 1e-10)
    )

    np.testing.assert_allclose(stiffness_rel, 0.011779534235716, rtol=1e-12)
    assert pattern_mismatch == 24


def test_penta6_case06_v2_aligned_straight_residual(test_library):
    case_name = "06_cpenta6_single_straight_v2"
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    reference = read_pch_dmig(test_library / f"{case_name}.pch", ["KAAX"])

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
    reference_stiffness = reference["KAAX"].matrix.toarray()
    stiffness_diff = stiffness - reference_stiffness
    stiffness_rel = np.linalg.norm(stiffness_diff, "fro") / np.linalg.norm(
        reference_stiffness, "fro"
    )
    max_abs = np.max(np.abs(stiffness_diff))
    pattern_mismatch = np.count_nonzero(
        (np.abs(stiffness) > 1e-10) != (np.abs(reference_stiffness) > 1e-10)
    )
    zero_pairs = {
        tuple(pair)
        for pair in (np.argwhere(np.abs(reference_stiffness) <= 1e-10) + 1)
    }

    assert zero_pairs == {
        (1, 12),
        (2, 12),
        (3, 4),
        (3, 5),
        (3, 7),
        (3, 8),
        (3, 10),
        (3, 11),
        (3, 14),
        (3, 16),
        (4, 3),
        (4, 15),
        (5, 3),
        (5, 12),
        (6, 13),
        (7, 3),
        (7, 12),
        (8, 3),
        (8, 18),
        (9, 17),
        (10, 3),
        (11, 3),
        (12, 1),
        (12, 2),
        (12, 5),
        (12, 7),
        (12, 13),
        (12, 14),
        (12, 16),
        (12, 17),
        (13, 6),
        (13, 12),
        (14, 3),
        (14, 12),
        (15, 4),
        (16, 3),
        (16, 12),
        (17, 9),
        (17, 12),
        (18, 8),
    }
    np.testing.assert_allclose(stiffness_rel, 0.003843085083465408, rtol=1e-12)
    np.testing.assert_allclose(max_abs, 406.4521939031962, rtol=1e-12)
    assert pattern_mismatch == 0
