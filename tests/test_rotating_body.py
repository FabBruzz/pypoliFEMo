from __future__ import annotations

import numpy as np
import pytest

import pypolifemo.assembly as assembly_module
from pypolifemo import assemble
from pypolifemo.io import read_solid_bdf


def _hexa8_mesh():
    nodes = np.array(
        [
            [1, 1.0, 0.0, 0.0],
            [2, 2.0, 0.0, 0.0],
            [3, 2.0, 1.0, 0.0],
            [4, 1.0, 1.0, 0.0],
            [5, 1.0, 0.0, 1.0],
            [6, 2.0, 0.0, 1.0],
            [7, 2.0, 1.0, 1.0],
            [8, 1.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=int)
    return nodes, elements


def test_default_rotating_body_normalization_matches_custom_speed():
    nodes, elements = _hexa8_mesh()
    material = (np.array([200000.0]), np.array([0.3]), np.array([7.85e-9]))

    normalized = assemble(nodes, elements, *material, rotating_body=True)
    with pytest.warns(UserWarning, match="physical spin speed"):
        physical = assemble(
            nodes, elements, *material, rotating_body=True, spin_speed=1000.0
        )

    assert normalized.rotating_body_spin_speed == 1000.0
    assert normalized.rotating_body_normalized is True
    assert physical.rotating_body_normalized is False
    np.testing.assert_allclose(normalized.Fcen, physical.Fcen / 1000.0**2)
    np.testing.assert_allclose(
        normalized.Kspin.toarray(), physical.Kspin.toarray() / 1000.0**2
    )
    np.testing.assert_allclose(
        normalized.Krot.toarray(), physical.Krot.toarray() / 1000.0**2
    )


def test_rotating_body_fields_are_none_by_default():
    nodes, elements = _hexa8_mesh()

    result = assemble(
        nodes,
        elements,
        np.array([200000.0]),
        np.array([0.3]),
        np.array([7.85e-9]),
    )

    assert result.Fcen is None
    assert result.Kspin is None
    assert result.Ksigma is None
    assert result.Krot is None
    assert result.rotating_body_spin_speed is None
    assert result.rotating_body_normalized is None


def test_spin_stress_and_rotating_stiffness_are_symmetric():
    nodes, elements = _hexa8_mesh()

    result = assemble(
        nodes,
        elements,
        np.array([200000.0]),
        np.array([0.3]),
        np.array([7.85e-9]),
        rotating_body=True,
        stress_stiffening=True,
        static_constrained_nodes=np.array([1, 2, 3, 4]),
    )

    assert result.Kspin is not None
    assert result.Ksigma is not None
    assert result.Krot is not None
    np.testing.assert_allclose(result.Kspin.toarray(), result.Kspin.toarray().T)
    np.testing.assert_allclose(result.Ksigma.toarray(), result.Ksigma.toarray().T)
    np.testing.assert_allclose(result.Krot.toarray(), result.Krot.toarray().T)


def test_static_constrained_nodes_fix_all_xyz_dofs(monkeypatch):
    nodes, elements = _hexa8_mesh()
    captured = {}

    def fake_stress_stiffness(family, coords, D, displacement):
        captured["family"] = family
        captured["displacement"] = displacement.copy()
        return np.zeros((displacement.size, displacement.size), dtype=float)

    monkeypatch.setattr(
        assembly_module, "_stress_stiffness_element", fake_stress_stiffness
    )

    result = assemble(
        nodes,
        elements,
        np.array([200000.0]),
        np.array([0.3]),
        np.array([7.85e-9]),
        rotating_body=True,
        stress_stiffening=True,
        static_constrained_nodes=np.array([1]),
    )

    assert captured["family"] == "hexa8"
    np.testing.assert_allclose(captured["displacement"][:3], 0.0)
    np.testing.assert_allclose(result.Ksigma.toarray(), 0.0)


def test_missing_static_constraints_warns_and_returns_stress_stiffening():
    nodes, elements = _hexa8_mesh()

    with pytest.warns(UserWarning, match="without static_constrained_nodes"):
        result = assemble(
            nodes,
            elements,
            np.array([200000.0]),
            np.array([0.3]),
            np.array([7.85e-9]),
            rotating_body=True,
            stress_stiffening=True,
        )

    assert result.Ksigma is not None
    assert result.Krot is not None


@pytest.mark.parametrize(
    ("case_name", "order"),
    [
        ("01_chexa8_single_straight", 1),
        ("04_chexa20_single_straight", 2),
        ("06_cpenta6_single_straight", 1),
        ("08_cpenta15_single_straight", 2),
    ],
)
def test_all_supported_element_families_assemble_rotating_body_terms(
    test_library, case_name, order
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
        rotating_body=True,
    )

    assert result.Fcen is not None
    assert result.Kspin is not None
    assert result.Krot is not None
    assert result.Fcen.shape == (result.nodes.shape[0] * 3,)
    assert result.Kspin.shape == result.K.shape
    assert np.linalg.norm(result.Fcen) > 0.0
    assert result.Kspin.nnz > 0


@pytest.mark.parametrize(
    ("case_name", "order"),
    [
        ("01_chexa8_single_straight", 1),
        ("04_chexa20_single_straight", 2),
        ("06_cpenta6_single_straight", 1),
        ("08_cpenta15_single_straight", 2),
    ],
)
def test_all_supported_element_families_assemble_stress_stiffening(
    test_library, case_name, order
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
        rotating_body=True,
        stress_stiffening=True,
        static_constrained_nodes=np.array([1, 2, 3, 4]),
    )

    assert result.Ksigma is not None
    assert result.Krot is not None
    assert result.Ksigma.shape == result.K.shape
    assert result.Ksigma.nnz > 0
    np.testing.assert_allclose(result.Ksigma.toarray(), result.Ksigma.toarray().T)
