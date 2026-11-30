from __future__ import annotations

# ruff: noqa: N802 -- these methods intentionally mirror the Gmsh Python API.

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pypolifemo.io import GmshMaterial, RBE2Group, read_gmsh


class _FakeMesh:
    def getNodes(self):
        return (
            np.arange(1, 9),
            np.array(
                [
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                    1,
                    1,
                    0,
                    0,
                    1,
                    0,
                    0,
                    0,
                    1,
                    1,
                    0,
                    1,
                    1,
                    1,
                    1,
                    0,
                    1,
                    1,
                ],
                dtype=float,
            ),
            [],
        )

    def getNodesForPhysicalGroup(self, dimension, tag):
        nodes = {
            (3, 1): np.arange(1, 9),
            (2, 2): np.array([1, 2, 3, 4]),
            (0, 3): np.array([8]),
        }
        return nodes[(dimension, tag)], []

    def getElements(self, dimension, tag=-1):
        assert dimension == 3
        return [5], [np.array([10])], [np.arange(1, 9)]

    def getElementProperties(self, element_type):
        assert element_type == 5
        return "Hexahedron 8", 3, 1, 8, [], 8


class _FakeModel:
    mesh = _FakeMesh()

    @staticmethod
    def getPhysicalGroups():
        return [(3, 1), (2, 2), (0, 3)]

    @staticmethod
    def getPhysicalName(dimension, tag):
        return {(3, 1): "MAT_STEEL", (2, 2): "BC_FIXED", (0, 3): "RBE_MASTER"}[
            (dimension, tag)
        ]

    @staticmethod
    def getEntitiesForPhysicalGroup(dimension, tag):
        assert (dimension, tag) == (3, 1)
        return [1]


@pytest.fixture
def fake_gmsh(monkeypatch):
    fake = SimpleNamespace(
        model=_FakeModel(),
        isInitialized=lambda: False,
        initialize=lambda: None,
        finalize=lambda: None,
        open=lambda path: None,
    )
    monkeypatch.setitem(sys.modules, "gmsh", fake)


def test_read_gmsh_hexa8_and_physical_group_rules(fake_gmsh):
    mesh = Path(__file__)
    deck = read_gmsh(
        mesh,
        materials={"MAT_STEEL": GmshMaterial(210e9, 0.3, 7850.0)},
        boundary_conditions={"BC_FIXED": (1, 2, 3)},
        rbe2_groups={"BC_FIXED": RBE2Group("RBE_MASTER")},
    )

    assert deck.order == 1
    assert deck.element_types == ("HEXA8",)
    assert deck.elements.tolist() == [[10, 1, 2, 3, 4, 5, 6, 7, 8]]
    assert deck.elem_material.tolist() == [[10, 1]]
    np.testing.assert_array_equal(
        deck.physical_groups["BC_FIXED"].node_ids, [1, 2, 3, 4]
    )
    assert len(deck.connections.boundary_conditions) == 12
    assert deck.connections.rbe2[0].master_node == 8
    assert deck.connections.rbe2[0].dependent_nodes == (1, 2, 3, 4)


def test_read_gmsh_requires_a_physical_volume_material(fake_gmsh):
    mesh = Path(__file__)
    with pytest.raises(ValueError, match="physical volume"):
        read_gmsh(mesh, materials={"OTHER": GmshMaterial(1.0, 0.3, 1.0)})
