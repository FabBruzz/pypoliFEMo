from __future__ import annotations

import numpy as np
import pytest

from pypolifemo import (BoundaryCondition, Damper, ImposedDisplacement,
                      LumpedMass, MPC, ModelConnections, RBE2, RBE3,
                      ReducedComponent, RigidJoint, Spring, assemble)
from pypolifemo.io import read_ansys_deck, read_structural_bdf


def _model():
    nodes = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [3, 1, 1, 0], [4, 0, 1, 0],
                      [5, 0, 0, 1], [6, 1, 0, 1], [7, 1, 1, 1], [8, 0, 1, 1]], float)
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]])
    return nodes, elements


def _assemble(connections):
    nodes, elements = _model()
    return assemble(nodes, elements, np.array([210e9]), np.array([.3]), np.array([1.]), connections=connections)


def test_0d_connectors_mass_and_reduced_component_are_assembled():
    c = ModelConnections(springs=(Spring(1, 1, 2, 1, 12.0),),
                         dampers=(Damper(1, 2, None, None, 3.0),),
                         lumped_masses=(LumpedMass(1, (2, 3, 4), np.diag([5., 6., 7.])),),
                         reduced_components=(ReducedComponent(((1, 3), (2, 3)), stiffness=np.array([[2., -2.], [-2., 2.]])),))
    result = _assemble(c)
    assert result.K.shape == (48, 48)
    assert result.K[0, 0] > 11.0 and result.K[0, 6] < -11.0
    assert result.C[1, 1] == pytest.approx(3.0)
    baseline = _assemble(ModelConnections())
    np.testing.assert_allclose((result.M - baseline.M).diagonal()[:6], [2, 3, 4, 5, 6, 7], atol=1e-10)


def test_affine_constraints_and_rigid_joint_kinematics():
    result = _assemble(ModelConnections(
        rigid_joints=(RigidJoint(1, 2),),
        imposed_displacements=(ImposedDisplacement(1, 1, 2.0),),
    ))
    # Slave X has master X plus theta_y*r_z - theta_z*r_y; here r=(1,0,0).
    np.testing.assert_allclose(result.T[6].toarray(), result.T[0].toarray())
    assert result.prescribed_displacements[0] == pytest.approx(2.0)
    assert result.K_reduced.shape == (41, 41)
    assert result.equivalent_free_load().shape == (41,)


def test_rbe2_mpc_rbe3_and_errors():
    result = _assemble(ModelConnections(rbe2=(RBE2(1, (2,), (1,)),),
                                         rbe3=(RBE3(3, (1, 2), (1, 3), (1, 2, 3, 4, 5, 6)),)))
    np.testing.assert_allclose(result.T[13].toarray(), .25 * result.T[1].toarray() + .75 * result.T[7].toarray())
    with pytest.raises(ValueError, match="Duplicate dependent"):
        _assemble(ModelConnections(mpcs=(MPC((1, 1), {(2, 1): 1}), MPC((1, 1), {(3, 1): 1}))))
    with pytest.raises(ValueError, match="Cyclic"):
        _assemble(ModelConnections(mpcs=(MPC((1, 1), {(2, 1): 1}), MPC((2, 1), {(1, 1): 1}))))


def test_rbe2_applies_rigid_offset_kinematics():
    result = _assemble(ModelConnections(
        rbe2=(RBE2(1, (2,), (1, 2, 3, 4, 5, 6)),),
    ))
    # Node 2 is one unit along global X from node 1.  Therefore its Y
    # translation contains the master Z rotation, and its Z translation
    # contains minus the master Y rotation.
    np.testing.assert_allclose(
        result.T[7].toarray(), result.T[1].toarray() + result.T[5].toarray()
    )
    np.testing.assert_allclose(
        result.T[8].toarray(), result.T[2].toarray() - result.T[4].toarray()
    )


def test_structural_bdf_reads_connection_cards():
    deck = read_structural_bdf("tests/data/connections.bdf")
    assert deck.connections is not None
    assert len(deck.connections.boundary_conditions) == 3
    assert len(deck.connections.springs) == len(deck.connections.dampers) == 1
    assert len(deck.connections.rbe2) == len(deck.connections.rbe3) == 1
    assembled = assemble(deck.nodes, deck.elements, deck.E, deck.nu, deck.rho,
                         elem_material=deck.elem_material, connections=deck.connections)
    assert assembled.K.shape == (48, 48)


def test_ansys_apdl_interface_maps_elements_and_connectors():
    deck = read_ansys_deck("tests/data/ansys_connections.inp")
    assert deck.element_types == ("HEXA8",)
    assert deck.connections is not None
    assert len(deck.connections.springs) == len(deck.connections.dampers) == 1
    assert len(deck.connections.rigid_joints) == len(deck.connections.rbe2) == 1
    result = assemble(deck.nodes, deck.elements, deck.E, deck.nu, deck.rho,
                      elem_material=deck.elem_material, connections=deck.connections)
    assert result.K.shape == (48, 48)
