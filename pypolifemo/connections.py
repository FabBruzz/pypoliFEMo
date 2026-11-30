"""Six-degree-of-freedom connection elements and kinematic constraints."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class BoundaryCondition:
    node_id: int
    dof: int
    value: float = 0.0


@dataclass(frozen=True)
class ImposedDisplacement:
    node_id: int
    dof: int
    value: float


@dataclass(frozen=True)
class Spring:
    node_a: int
    dof_a: int
    node_b: int | None
    dof_b: int | None
    stiffness: float


@dataclass(frozen=True)
class Damper:
    node_a: int
    dof_a: int
    node_b: int | None
    dof_b: int | None
    damping: float


@dataclass(frozen=True)
class LumpedMass:
    node_id: int
    mass_xyz: Sequence[float]
    inertia_3x3: Sequence[Sequence[float]]


@dataclass(frozen=True)
class RigidJoint:
    master_node: int
    slave_node: int


@dataclass(frozen=True)
class RBE2:
    master_node: int
    dependent_nodes: Sequence[int]
    dofs: Sequence[int]


@dataclass(frozen=True)
class MPC:
    """``dependent_dof = sum(coefficients.values() * independent_dofs) + rhs``.

    DOFs are ``(node_id, component)`` pairs, with components in 1..6.
    """
    dependent_dof: tuple[int, int]
    coefficients: Mapping[tuple[int, int], float]
    rhs: float = 0.0


@dataclass(frozen=True)
class RBE3:
    reference_node: int
    independent_nodes: Sequence[int]
    weights: Sequence[float]
    dofs: Sequence[int]

    def mpcs(self) -> tuple[MPC, ...]:
        if len(self.independent_nodes) != len(self.weights) or not self.weights:
            raise ValueError("RBE3 requires one non-empty weight per independent node.")
        weight = np.asarray(self.weights, dtype=float)
        if not np.all(np.isfinite(weight)) or np.isclose(weight.sum(), 0.0):
            raise ValueError("RBE3 weights must be finite with a non-zero sum.")
        weight = weight / weight.sum()
        return tuple(MPC((self.reference_node, int(dof)), {
            (int(node), int(dof)): float(value)
            for node, value in zip(self.independent_nodes, weight, strict=True)
        }) for dof in self.dofs)


@dataclass(frozen=True)
class ReducedComponent:
    node_dofs: Sequence[tuple[int, int]]
    mass: np.ndarray | None = None
    damping: np.ndarray | None = None
    stiffness: np.ndarray | None = None


@dataclass(frozen=True)
class ModelConnections:
    boundary_conditions: Sequence[BoundaryCondition] = field(default_factory=tuple)
    imposed_displacements: Sequence[ImposedDisplacement] = field(default_factory=tuple)
    springs: Sequence[Spring] = field(default_factory=tuple)
    dampers: Sequence[Damper] = field(default_factory=tuple)
    lumped_masses: Sequence[LumpedMass] = field(default_factory=tuple)
    rigid_joints: Sequence[RigidJoint] = field(default_factory=tuple)
    rbe2: Sequence[RBE2] = field(default_factory=tuple)
    mpcs: Sequence[MPC] = field(default_factory=tuple)
    rbe3: Sequence[RBE3] = field(default_factory=tuple)
    reduced_components: Sequence[ReducedComponent] = field(default_factory=tuple)


def add_connection_matrices(K, M, C, nodes: np.ndarray, connections: ModelConnections):
    """Add sparse 0D and reduced-component matrices to full six-DOF matrices."""
    ids = {int(row[0]): i for i, row in enumerate(nodes)}
    size = 6 * len(nodes)
    k = K.tolil(copy=True); m = M.tolil(copy=True); c = C.tolil(copy=True)
    def index(node, dof):
        if int(node) not in ids: raise ValueError(f"Connection references missing node {node}.")
        if int(dof) not in range(1, 7): raise ValueError("Connection DOFs must be in 1..6.")
        return 6 * ids[int(node)] + int(dof) - 1
    def connector(item, value, matrix, label):
        if not np.isfinite(value) or value <= 0: raise ValueError(f"{label} must be finite and positive.")
        a = index(item.node_a, item.dof_a); b = None if item.node_b in (None, 0) else index(item.node_b, item.dof_b)
        matrix[a, a] += value
        if b is not None:
            matrix[b, b] += value; matrix[a, b] -= value; matrix[b, a] -= value
    for item in connections.springs: connector(item, item.stiffness, k, "Spring stiffness")
    for item in connections.dampers: connector(item, item.damping, c, "Damper damping")
    for item in connections.lumped_masses:
        xyz = np.asarray(item.mass_xyz, dtype=float); inertia = np.asarray(item.inertia_3x3, dtype=float)
        if xyz.shape != (3,) or np.any(~np.isfinite(xyz)) or np.any(xyz <= 0): raise ValueError("Lumped mass_xyz must contain three positive finite values.")
        if inertia.shape != (3, 3) or not np.all(np.isfinite(inertia)) or not np.allclose(inertia, inertia.T): raise ValueError("Lumped inertia_3x3 must be finite and symmetric.")
        base = index(item.node_id, 1)
        for i in range(3): m[base+i, base+i] += xyz[i]
        m[base+3:base+6, base+3:base+6] += inertia
    for component in connections.reduced_components:
        dofs = [index(*dof) for dof in component.node_dofs]
        for value, matrix, name in ((component.stiffness,k,"stiffness"),(component.mass,m,"mass"),(component.damping,c,"damping")):
            if value is None: continue
            value = np.asarray(value, dtype=float)
            if value.shape != (len(dofs), len(dofs)) or not np.all(np.isfinite(value)) or not np.allclose(value, value.T):
                raise ValueError(f"Reduced component {name} must be a finite symmetric local matrix.")
            matrix[np.ix_(dofs,dofs)] += value
    return k.tocsr(), m.tocsr(), c.tocsr()


def constraint_transformation(nodes: np.ndarray, connections: ModelConnections):
    """Return affine constraint data ``u = T q + u0`` in deterministic order."""
    ids = {int(row[0]): i for i, row in enumerate(nodes)}
    n = 6 * len(nodes); equations: dict[int, tuple[dict[int,float],float]] = {}
    def ix(pair):
        node, dof = pair
        if int(node) not in ids: raise ValueError(f"Constraint references missing node {node}.")
        if int(dof) not in range(1,7): raise ValueError("Constraint DOFs must be in 1..6.")
        return 6*ids[int(node)] + int(dof)-1
    def add(dep, coeff, rhs=0.):
        if dep in equations: raise ValueError(f"Duplicate dependent DOF {dep} in constraints.")
        if dep in coeff: raise ValueError("A constraint cannot depend on itself.")
        if not np.isfinite(rhs) or not all(np.isfinite(x) for x in coeff.values()): raise ValueError("Constraint coefficients must be finite.")
        equations[dep]=(coeff,float(rhs))
    for joint in connections.rigid_joints:
        m, s = ix((joint.master_node,1)), ix((joint.slave_node,1)); r = nodes[ids[joint.slave_node],1:4]-nodes[ids[joint.master_node],1:4]
        # u_slave = u_master + theta_master cross r
        coeffs=(({m:1,m+4:r[2],m+5:-r[1]}, {m+1:1,m+3:-r[2],m+5:r[0]}, {m+2:1,m+3:r[1],m+4:-r[0]}) )
        for i in range(3): add(s+i, coeffs[i])
        for i in range(3): add(s+3+i,{m+3+i:1.})
    for tie in connections.rbe2:
        for node in tie.dependent_nodes:
            master = ix((tie.master_node, 1))
            slave = ix((node, 1))
            offset = nodes[ids[int(node)], 1:4] - nodes[ids[int(tie.master_node)], 1:4]
            # Nastran RBE2 rigid-body kinematics: slave translations include
            # the master rotation cross the master-to-slave position vector.
            translations = (
                {master: 1.0, master + 4: offset[2], master + 5: -offset[1]},
                {master + 1: 1.0, master + 3: -offset[2], master + 5: offset[0]},
                {master + 2: 1.0, master + 3: offset[1], master + 4: -offset[0]},
            )
            for dof in tie.dofs:
                component = int(dof)
                if component in (1, 2, 3):
                    add(slave + component - 1, translations[component - 1])
                else:
                    add(slave + component - 1, {master + component - 1: 1.0})
    for mpc in (*connections.mpcs, *(m for r in connections.rbe3 for m in r.mpcs())):
        add(ix(mpc.dependent_dof), {ix(key):float(value) for key,value in mpc.coefficients.items()}, mpc.rhs)
    for bc in connections.boundary_conditions:
        if bc.value != 0: raise ValueError("BoundaryCondition is zero-valued; use ImposedDisplacement.")
        add(ix((bc.node_id,bc.dof)), {})
    for bc in connections.imposed_displacements: add(ix((bc.node_id,bc.dof)), {}, bc.value)
    free = np.array([i for i in range(n) if i not in equations], dtype=int); free_col={d:i for i,d in enumerate(free)}
    cache={}
    def resolve(d, visiting=()):
        if d in cache:return cache[d]
        if d in visiting: raise ValueError("Cyclic constraint dependency detected.")
        if d not in equations: out=({free_col[d]:1.},0.)
        else:
            co,rhs=equations[d]; outco={}; outv=rhs
            for child, scale in co.items():
                childco, childv=resolve(child, visiting+(d,)); outv += scale*childv
                for col,val in childco.items(): outco[col]=outco.get(col,0.)+scale*val
            out=(outco,outv)
        cache[d]=out; return out
    rows=[]; cols=[]; data=[]; u0=np.zeros(n)
    for d in range(n):
        co,val=resolve(d); u0[d]=val
        rows.extend([d]*len(co)); cols.extend(co); data.extend(co.values())
    T=sparse.coo_array((data,(rows,cols)),shape=(n,len(free))).tocsr()
    return T, u0, free, np.array(sorted(equations), dtype=int)
