"""Regression coverage for the WheelLife 2026 CTRIA3/CQUAD4 port.

Reference files: WheelLife/Elem_Sh3/Elem_Sh3_2026_05.m and
WheelLife/Elem_Sh4/Elem_Sh4_2026_05.m.
"""

from __future__ import annotations

import numpy as np

from pypolifemo import assemble
from pypolifemo.elements import cquad4_element, ctria3_element


def test_wheellife_shell_element_matrices_are_symmetric_and_have_recovery():
    triangle = ctria3_element(
        210e9,
        0.3,
        7800.0,
        0.01,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    )
    quad = cquad4_element(
        210e9,
        0.3,
        7800.0,
        0.01,
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]),
    )

    for result, size in ((triangle, 18), (quad, 24)):
        assert result.K.shape == (size, size)
        assert result.M.shape == (size, size)
        np.testing.assert_allclose(result.K, result.K.T, atol=1e-4)
        np.testing.assert_allclose(result.M, result.M.T, atol=1e-12)
        assert result.B.shape == (8, size)
        assert result.Bstress_mid.shape == (6, size)


def test_mixed_shell_solid_assembly_uses_six_dof_nodes_and_recovers_surfaces():
    nodes = np.array(
        [
            [1, 0.0, 0.0, 0.0],
            [2, 1.0, 0.0, 0.0],
            [3, 1.0, 1.0, 0.0],
            [4, 0.0, 1.0, 0.0],
            [5, 0.0, 0.0, 1.0],
            [6, 1.0, 0.0, 1.0],
            [7, 1.0, 1.0, 1.0],
            [8, 0.0, 1.0, 1.0],
        ]
    )
    elements = np.array(
        [
            [1, 1, 2, 3, 0, 0, 0, 0, 0],
            [2, 1, 2, 3, 4, 0, 0, 0, 0],
            [3, 1, 2, 3, 4, 5, 6, 7, 8],
        ]
    )
    result = assemble(
        nodes,
        elements,
        E=np.array([210e9]),
        nu=np.array([0.3]),
        rho=np.array([7800.0]),
        element_types=["CTRIA3", "CQUAD4", "HEXA8"],
        shell_thickness=np.array([0.01, 0.01, np.nan]),
    )

    assert result.dofs_per_node == 6
    assert result.K.shape == (48, 48)
    assert result.element_families == ("ctria3", "cquad4", "hexa8")
    recovered = result.recover_strains_stresses(np.zeros(48))
    assert recovered.shell_mid_stresses is not None
    assert recovered.shell_top_stresses is not None
    assert recovered.shell_bottom_stresses is not None
    np.testing.assert_allclose(recovered.shell_mid_stresses[:2], 0.0)
