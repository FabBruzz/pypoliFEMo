from __future__ import annotations

import numpy as np
import pytest

from pypolifemo import assemble
from pypolifemo.io import read_solid_bdf


_REPRESENTATIVE_CASES = (
    "01_chexa8_single_straight",
    "04_chexa20_single_straight",
    "06_cpenta6_single_straight",
    "08_cpenta15_single_straight",
)

_CLAIMED_HEXA8_CASES = (
    "01_chexa8_single_straight",
    "02_chexa8_single_mild_distortion",
    "03_chexa8_single_severe_distortion",
    "10_chexa8_multi_2x1x1_conformal_straight",
    "11_chexa8_multi_2x2x1_distorted_multimaterial",
)

_STRUCTURAL_PROPERTY_CASES = _CLAIMED_HEXA8_CASES + tuple(
    case for case in _REPRESENTATIVE_CASES if case not in _CLAIMED_HEXA8_CASES
)


def _assemble_case(test_library, case_name):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    return assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
    )


def _rigid_body_modes(nodes: np.ndarray) -> np.ndarray:
    """Return three translations and three infinitesimal rotations."""
    coordinates = nodes[:, 1:4]
    center = coordinates.mean(axis=0)
    relative = coordinates - center
    node_count = coordinates.shape[0]
    modes = np.zeros((node_count * 3, 6), dtype=float)

    for component in range(3):
        modes[component::3, component] = 1.0

    rotation_axes = np.eye(3)
    for axis_index, axis in enumerate(rotation_axes):
        modes[:, 3 + axis_index] = np.cross(axis, relative).ravel()
    return modes


@pytest.mark.parametrize("case_name", _STRUCTURAL_PROPERTY_CASES)
def test_structural_matrices_preserve_core_properties(test_library, case_name):
    result = _assemble_case(test_library, case_name)
    stiffness = result.K.toarray()
    mass = result.M.toarray()
    lumped_mass = result.M_lumped.toarray()

    np.testing.assert_allclose(stiffness, stiffness.T, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(mass, mass.T, rtol=0.0, atol=1e-22)
    np.testing.assert_allclose(lumped_mass, lumped_mass.T, rtol=0.0, atol=1e-22)
    np.testing.assert_allclose(
        lumped_mass,
        np.diag(np.sum(mass, axis=1)),
        rtol=1e-13,
        atol=1e-24,
    )

    rigid_residual = stiffness @ _rigid_body_modes(result.nodes)
    stiffness_scale = max(np.linalg.norm(stiffness, ord="fro"), 1.0)
    assert np.linalg.norm(rigid_residual, ord="fro") / stiffness_scale < 1e-10

    stiffness_eigenvalues = np.linalg.eigvalsh(stiffness)
    mass_eigenvalues = np.linalg.eigvalsh(mass)
    stiffness_tolerance = 1e-10 * max(np.max(np.abs(stiffness_eigenvalues)), 1.0)
    assert np.min(stiffness_eigenvalues) >= -stiffness_tolerance
    assert np.min(mass_eigenvalues) > 0.0

    consistent_total_mass = np.sum(mass) / 3.0
    lumped_total_mass = np.trace(lumped_mass) / 3.0
    np.testing.assert_allclose(
        lumped_total_mass,
        consistent_total_mass,
        rtol=1e-13,
        atol=1e-24,
    )


@pytest.mark.parametrize("case_name", _REPRESENTATIVE_CASES)
def test_lumped_mass_is_isotropic_per_node(test_library, case_name):
    result = _assemble_case(test_library, case_name)
    lumped_diagonal = result.M_lumped.diagonal().reshape(-1, 3)

    np.testing.assert_allclose(
        lumped_diagonal,
        np.repeat(lumped_diagonal[:, :1], 3, axis=1),
        rtol=0.0,
        atol=1e-24,
    )


@pytest.mark.parametrize(
    "case_name",
    ("01_chexa8_single_straight", "06_cpenta6_single_straight"),
)
def test_first_order_row_sum_lumped_mass_has_nonnegative_nodal_masses(
    test_library, case_name
):
    result = _assemble_case(test_library, case_name)
    assert np.all(result.M_lumped.diagonal() >= 0.0)


def _mass_properties(scalar_mass: np.ndarray, coordinates: np.ndarray):
    """Return total mass, center of mass, and centroidal inertia tensor."""
    ones = np.ones(coordinates.shape[0])
    total_mass = float(ones @ scalar_mass @ ones)
    center = (ones @ scalar_mass @ coordinates) / total_mass
    relative = coordinates - center
    inertia = np.empty((3, 3), dtype=float)
    for first in range(3):
        for second in range(3):
            if first == second:
                remaining = [axis for axis in range(3) if axis != first]
                inertia[first, first] = sum(
                    relative[:, axis] @ scalar_mass @ relative[:, axis]
                    for axis in remaining
                )
            else:
                inertia[first, second] = -(
                    relative[:, first] @ scalar_mass @ relative[:, second]
                )
    return total_mass, center, inertia


def test_hexa8_consistent_mass_matches_analytic_unit_cube_properties(test_library):
    result = _assemble_case(test_library, "01_chexa8_single_straight")
    scalar_mass = result.M.toarray()[::3, ::3]
    total_mass, center, inertia = _mass_properties(
        scalar_mass, result.nodes[:, 1:4]
    )

    expected_mass = 7.85e-9
    np.testing.assert_allclose(total_mass, expected_mass, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(center, (0.5, 0.5, 0.5), rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        inertia,
        np.eye(3) * expected_mass / 6.0,
        rtol=1e-13,
        atol=1e-24,
    )


def test_hexa8_row_sum_lumping_preserves_mass_and_centroid_but_not_inertia(
    test_library,
):
    result = _assemble_case(test_library, "01_chexa8_single_straight")
    consistent = result.M.toarray()[::3, ::3]
    lumped = np.diag(result.M_lumped.diagonal()[::3])
    coordinates = result.nodes[:, 1:4]
    consistent_mass, consistent_center, consistent_inertia = _mass_properties(
        consistent, coordinates
    )
    lumped_mass, lumped_center, lumped_inertia = _mass_properties(lumped, coordinates)

    np.testing.assert_allclose(lumped_mass, consistent_mass, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(lumped_center, consistent_center, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        lumped_inertia,
        np.eye(3) * consistent_mass / 2.0,
        rtol=1e-13,
        atol=1e-24,
    )
    assert not np.allclose(lumped_inertia, consistent_inertia, rtol=1e-3, atol=1e-24)


def test_penta6_consistent_mass_matches_analytic_right_prism_properties(test_library):
    result = _assemble_case(test_library, "06_cpenta6_single_straight")
    scalar_mass = result.M.toarray()[::3, ::3]
    total_mass, center, inertia = _mass_properties(
        scalar_mass, result.nodes[:, 1:4]
    )

    base_x, base_y, height = 1.0, 0.8, 1.2
    expected_mass = 7.85e-9 * base_x * base_y * height / 2.0
    expected_inertia = expected_mass * np.array(
        [
            (base_y**2 / 18.0 + height**2 / 12.0, base_x * base_y / 36.0, 0.0),
            (base_x * base_y / 36.0, base_x**2 / 18.0 + height**2 / 12.0, 0.0),
            (0.0, 0.0, (base_x**2 + base_y**2) / 18.0),
        ]
    )
    np.testing.assert_allclose(total_mass, expected_mass, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(
        center,
        (base_x / 3.0, base_y / 3.0, height / 2.0),
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(inertia, expected_inertia, rtol=1e-13, atol=1e-24)


@pytest.mark.parametrize(
    ("case_name", "shape"),
    (
        ("04_chexa20_single_straight", "unit_cube"),
        ("08_cpenta15_single_straight", "right_prism"),
    ),
)
def test_second_order_consistent_mass_matches_analytic_canonical_properties(
    test_library, case_name, shape
):
    result = _assemble_case(test_library, case_name)
    total_mass, center, inertia = _mass_properties(
        result.M.toarray()[::3, ::3], result.nodes[:, 1:4]
    )
    if shape == "unit_cube":
        expected_mass = 7.85e-9
        expected_center = (0.5, 0.5, 0.5)
        expected_inertia = np.eye(3) * expected_mass / 6.0
    else:
        base_x, base_y, height = 1.0, 0.8, 1.2
        expected_mass = 7.85e-9 * base_x * base_y * height / 2.0
        expected_center = (base_x / 3.0, base_y / 3.0, height / 2.0)
        expected_inertia = expected_mass * np.array(
            [
                (base_y**2 / 18.0 + height**2 / 12.0, base_x * base_y / 36.0, 0.0),
                (base_x * base_y / 36.0, base_x**2 / 18.0 + height**2 / 12.0, 0.0),
                (0.0, 0.0, (base_x**2 + base_y**2) / 18.0),
            ]
        )
    np.testing.assert_allclose(total_mass, expected_mass, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(center, expected_center, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(inertia, expected_inertia, rtol=1e-12, atol=1e-23)


def test_penta6_row_sum_lumping_preserves_mass_and_centroid_but_not_inertia(
    test_library,
):
    result = _assemble_case(test_library, "06_cpenta6_single_straight")
    coordinates = result.nodes[:, 1:4]
    consistent = result.M.toarray()[::3, ::3]
    lumped = np.diag(result.M_lumped.diagonal()[::3])
    consistent_mass, consistent_center, consistent_inertia = _mass_properties(
        consistent, coordinates
    )
    lumped_mass, lumped_center, lumped_inertia = _mass_properties(lumped, coordinates)

    np.testing.assert_allclose(lumped_mass, consistent_mass, rtol=1e-13, atol=1e-24)
    np.testing.assert_allclose(lumped_center, consistent_center, rtol=0.0, atol=1e-14)
    assert not np.allclose(lumped_inertia, consistent_inertia, rtol=1e-3, atol=1e-24)


@pytest.mark.parametrize(
    "case_name", ("04_chexa20_single_straight", "08_cpenta15_single_straight")
)
def test_second_order_row_sum_lumping_has_negative_nodal_masses(test_library, case_name):
    result = _assemble_case(test_library, case_name)
    scalar_lumped_mass = result.M_lumped.diagonal()[::3]

    assert np.min(scalar_lumped_mass) < 0.0
    np.testing.assert_allclose(
        scalar_lumped_mass.sum(),
        result.M.toarray()[::3, ::3].sum(),
        rtol=1e-13,
        atol=1e-24,
    )


@pytest.mark.parametrize(
    "case_name",
    ("14_mixed_chexa8_cpenta6_singlematerial", "15_mixed_chexa20_cpenta15_multimaterial"),
)
def test_mixed_element_material_fixtures_preserve_global_matrix_properties(
    test_library, case_name
):
    result = _assemble_case(test_library, case_name)
    stiffness = result.K.toarray()
    mass = result.M.toarray()
    lumped_mass = result.M_lumped.toarray()

    np.testing.assert_allclose(stiffness, stiffness.T, rtol=0.0, atol=1e-8)
    np.testing.assert_allclose(mass, mass.T, rtol=0.0, atol=1e-22)
    rigid_residual = stiffness @ _rigid_body_modes(result.nodes)
    stiffness_scale = max(np.linalg.norm(stiffness, ord="fro"), 1.0)
    assert np.linalg.norm(rigid_residual, ord="fro") / stiffness_scale < 1e-10
    np.testing.assert_allclose(
        np.trace(lumped_mass) / 3.0,
        mass[::3, ::3].sum(),
        rtol=1e-13,
        atol=1e-24,
    )


@pytest.mark.parametrize("case_name", _REPRESENTATIVE_CASES)
def test_rotordynamic_matrices_are_skew_symmetric_for_each_solid_family(
    test_library, case_name
):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
        gyro=True,
    )

    assert result.G is not None
    assert result.C is not None
    for matrix in (result.G.toarray(), result.C.toarray()):
        scale = max(np.linalg.norm(matrix, ord="fro"), 1.0)
        assert np.linalg.norm(matrix + matrix.T, ord="fro") / scale < 1e-12


@pytest.mark.parametrize("case_name", _REPRESENTATIVE_CASES)
@pytest.mark.parametrize("spin_speed", (0.0, 100.0, 1000.0))
def test_rotordynamic_skew_symmetry_is_preserved_at_physical_speeds(
    test_library, case_name, spin_speed
):
    deck = read_solid_bdf(test_library / f"{case_name}.bdf")
    result = assemble(
        deck.nodes,
        deck.elements,
        deck.E,
        deck.nu,
        deck.rho,
        order=deck.order,
        elem_material=deck.elem_material,
        gyro=True,
    )

    assert result.G is not None
    assert result.C is not None
    for matrix in (spin_speed * result.G.toarray(), spin_speed * result.C.toarray()):
        scale = max(np.linalg.norm(matrix, ord="fro"), 1.0)
        assert np.linalg.norm(matrix + matrix.T, ord="fro") / scale < 1e-12
