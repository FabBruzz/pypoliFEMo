from __future__ import annotations

import numpy as np

from pypolifemo import (
    AnalysisModel,
    DeformedCampbellSpec,
    ModelConnections,
    Spring,
    solve_deformed_campbell,
)
from pypolifemo.io import read_ansys_deck


def _weakly_supported_hexa_model() -> AnalysisModel:
    nodes = np.array([
        [1, 1.0, 0.0, 0.0], [2, 2.0, 0.0, 0.0],
        [3, 2.0, 1.0, 0.0], [4, 1.0, 1.0, 0.0],
        [5, 1.0, 0.0, 1.0], [6, 2.0, 0.0, 1.0],
        [7, 2.0, 1.0, 1.0], [8, 1.0, 1.0, 1.0],
    ], dtype=float)
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=int)
    springs = tuple(Spring(int(node), dof, None, None, 1.0e-3)
                    for node in nodes[:, 0] for dof in (1, 2, 3))
    return AnalysisModel(
        nodes, elements, np.array([200000.0]), np.array([0.3]),
        np.array([7.85e-9]), connections=ModelConnections(springs=springs),
    )


def test_deformed_campbell_rebuilds_rotating_matrices_after_static_preload():
    result = solve_deformed_campbell(
        _weakly_supported_hexa_model(),
        DeformedCampbellSpec("ring", np.array([100.0]), modes=2),
    )

    assert result.frame == "rotating"
    assert result.static_displacements.shape == (1, 48)
    assert len(result.stress_stiffness) == len(result.spin_stiffness) == 1
    assert result.stress_stiffness[0].nnz > 0
    assert result.spin_stiffness[0].nnz > 0
    assert result.assembly.C is not None
    assert np.all(np.isfinite(result.frequencies))
    assert np.linalg.norm(result.static_displacements) > 0.0
    recovered = result.assembly.recover_strains_stresses(result.static_displacements[0])
    assert np.all(np.isfinite(recovered.nodal_stresses))


def test_ansys_thinring_cdb_import_skips_legacy_combin14_and_keeps_solids():
    deck = read_ansys_deck("examples/ansys/Thinring.cdb")

    assert deck.elements.shape == (864, 9)
    assert set(deck.element_types) == {"HEXA8"}
