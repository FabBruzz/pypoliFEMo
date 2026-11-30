"""Linear solution sequences built on top of :mod:`pypolifemo.assembly`.

The module deliberately keeps sequence definitions independent from input-file
syntax: deck readers may provide defaults, while a Python specification is the
authoritative, reproducible description of a run.
"""

from __future__ import annotations

import dataclasses
import gc
from dataclasses import dataclass, field
from pathlib import Path
import json

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla
from scipy.linalg import eig

from .assembly import (
    AssemblyResult,
    _assemble_sparse,
    _stress_stiffness_element,
    assemble,
)


@dataclass(frozen=True)
class AnalysisModel:
    """Mesh, material and assembly options used by solution sequences."""

    nodes: np.ndarray
    elements: np.ndarray
    E: np.ndarray
    nu: np.ndarray
    rho: np.ndarray
    order: int | None = None
    elem_material: np.ndarray | None = None
    element_types: tuple[str, ...] | None = None
    shell_thickness: np.ndarray | float | None = None
    connections: object | None = None
    rotation_axis_point: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=float)
    )
    rotation_axis_direction: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 1.0])
    )

    @classmethod
    def from_deck(cls, deck) -> AnalysisModel:
        return cls(
            deck.nodes,
            deck.elements,
            deck.E,
            deck.nu,
            deck.rho,
            deck.order,
            deck.elem_material,
            getattr(deck, "element_types", ()) or None,
            getattr(deck, "shell_thickness", None),
            getattr(deck, "connections", None),
        )

    def assemble(
        self,
        *,
        gyro: bool = False,
        rotating_body: bool = False,
        spin_speed: float | None = None,
        stress_stiffening: bool = False,
    ) -> AssemblyResult:
        axis = _axis_frame(self.rotation_axis_point, self.rotation_axis_direction)
        local_nodes = self.nodes.copy()
        local_nodes[:, 1:4] = (
            axis @ (local_nodes[:, 1:4] - self.rotation_axis_point).T
        ).T
        local = assemble(
            local_nodes,
            self.elements,
            self.E,
            self.nu,
            self.rho,
            order=self.order,
            elem_material=self.elem_material,
            element_types=self.element_types,
            shell_thickness=self.shell_thickness,
            connections=self.connections,
            gyro=gyro,
            rotating_body=rotating_body,
            spin_speed=spin_speed,
            stress_stiffening=stress_stiffening,
        )
        direction = np.asarray(self.rotation_axis_direction, dtype=float)
        if (
            np.allclose(self.rotation_axis_point, 0.0)
            and np.allclose(np.cross(direction, (0.0, 0.0, 1.0)), 0.0)
        ):
            return dataclasses.replace(
                local, nodes=np.asarray(self.nodes, dtype=float).copy()
            )
        return _rotate_assembly_to_global(local, self.nodes, axis)


@dataclass(frozen=True)
class StaticSpec:
    name: str = "static"
    loads: np.ndarray | None = None
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    prescribed_values: np.ndarray | None = None
    spin_speed: float | None = None
    centrifugal: bool = False
    gravity: np.ndarray | None = None


@dataclass(frozen=True)
class ModalSpec:
    name: str = "modal"
    modes: int = 10
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    preload: str | None = None
    normalization: str = "mass"


@dataclass(frozen=True)
class CampbellSpec:
    name: str = "campbell"
    speeds: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1000.0, 11))
    modes: int = 10
    frame: str = "stationary"
    prestress: bool = False
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    normalization: str = "mass"
    synchronous_orders: tuple[float, ...] = (1.0,)
    include_coriolis: bool = True
    mode_storage_path: str | Path | None = None


@dataclass(frozen=True)
class DeformedCampbellSpec:
    """One updated-geometry centrifugal preload followed by rotating modes.

    At each speed this sequence solves the centrifugal static state on the
    reference mesh, recovers its differential stress stiffness, updates the
    nodal coordinates by that displacement, then rebuilds elastic, mass,
    Coriolis, and spin-softening matrices on the updated mesh.  It is the
    explicit Python counterpart of an APDL nonlinear prestress/perturbation
    modal pass; it is intentionally one geometry update, not a general
    Newton-Raphson nonlinear solver.
    """

    name: str = "deformed_campbell"
    speeds: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1000.0, 11))
    modes: int = 10
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    normalization: str = "mass"
    include_coriolis: bool = True


@dataclass(frozen=True)
class HarmonicSpec:
    name: str = "harmonic"
    frequencies: np.ndarray = field(
        default_factory=lambda: np.linspace(0.0, 100.0, 101)
    )
    loads: np.ndarray | None = None
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))
    damping: float = 0.0
    spin_speed: float = 0.0


@dataclass(frozen=True)
class BucklingSpec:
    name: str = "buckling"
    preload: str = "static"
    modes: int = 10
    fixed_dofs: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=int))


@dataclass
class StaticResult:
    name: str
    assembly: AssemblyResult
    displacement: np.ndarray
    loads: np.ndarray
    reactions: np.ndarray
    residual_norm: float
    geometric_stiffness: sparse.csr_array

    def recovery(self):
        return self.assembly.recover_strains_stresses(self.displacement)

    @property
    def strain_energy(self) -> float:
        from .postprocess import total_strain_energy

        return total_strain_energy(self.assembly.K, self.displacement)


@dataclass
class ModalResult:
    name: str
    assembly: AssemblyResult
    eigenvalues: np.ndarray
    frequencies: np.ndarray
    modes: np.ndarray
    generalized_mass: np.ndarray
    geometric_stiffness: sparse.csr_array | None = None
    normalization: str = "mass"
    participation_factors: np.ndarray | None = None
    effective_modal_mass: np.ndarray | None = None
    modal_strain_energy: np.ndarray | None = None
    material_strain_energy: np.ndarray | None = None


@dataclass
class CampbellResult:
    name: str
    assembly: AssemblyResult
    speeds: np.ndarray
    eigenvalues: np.ndarray
    frequencies: np.ndarray
    modes: list[np.ndarray]
    mac: np.ndarray
    frame: str
    normalization: str = "mass"
    generalized_mass: np.ndarray | None = None
    damping_ratio: np.ndarray | None = None
    growth_rate: np.ndarray | None = None
    whirl: np.ndarray | None = None
    synchronous_orders: np.ndarray | None = None
    synchronous_frequencies: np.ndarray | None = None
    critical_speeds: np.ndarray | None = None


@dataclass
class DeformedCampbellResult(CampbellResult):
    """Campbell data plus state retained from each updated-geometry pass."""

    static_displacements: np.ndarray | None = None
    stress_stiffness: list[sparse.csr_array] = field(default_factory=list)
    spin_stiffness: list[sparse.csr_array] = field(default_factory=list)


@dataclass
class HarmonicResult:
    name: str
    assembly: AssemblyResult
    frequencies: np.ndarray
    displacement: np.ndarray
    reactions: np.ndarray


@dataclass
class BucklingResult:
    name: str
    load_factors: np.ndarray
    modes: np.ndarray
    preload: StaticResult


def run_analysis(
    model: AnalysisModel, spec, *, results: dict[str, object] | None = None
):
    """Run one specification; named preceding results enable sequence dependencies."""
    results = {} if results is None else results
    if isinstance(spec, StaticSpec):
        answer = solve_static(model, spec)
    elif isinstance(spec, ModalSpec):
        preload = results.get(spec.preload) if spec.preload else None
        answer = solve_modal(model, spec, preload=preload)
    elif isinstance(spec, CampbellSpec):
        answer = solve_campbell(model, spec)
    elif isinstance(spec, DeformedCampbellSpec):
        answer = solve_deformed_campbell(model, spec)
    elif isinstance(spec, HarmonicSpec):
        answer = solve_harmonic(model, spec)
    elif isinstance(spec, BucklingSpec):
        preload = results.get(spec.preload)
        if not isinstance(preload, StaticResult):
            raise ValueError(
                f"Buckling preload {spec.preload!r} is not a StaticResult."
            )
        answer = solve_buckling(model, spec, preload)
    else:
        raise TypeError(f"Unsupported analysis specification {type(spec).__name__}.")
    results[spec.name] = answer
    return answer


def solve_static(model: AnalysisModel, spec: StaticSpec) -> StaticResult:
    result = model.assemble(rotating_body=spec.centrifugal, spin_speed=spec.spin_speed)
    force = (
        np.zeros(result.K.shape[0])
        if spec.loads is None
        else np.asarray(spec.loads, float).copy()
    )
    if force.shape != (result.K.shape[0],):
        raise ValueError("Static loads must have one value per assembled DOF.")
    if spec.centrifugal:
        force += result.Fcen
    if spec.gravity is not None:
        gravity = np.asarray(spec.gravity, dtype=float)
        if gravity.shape != (3,):
            raise ValueError("gravity must be a global XYZ acceleration vector.")
        acceleration = np.tile(gravity, result.nodes.shape[0])
        force += np.asarray(result.M @ acceleration).ravel()
    displacement = _constrained_solve(
        result.K, force, spec.fixed_dofs, spec.prescribed_values, result.T,
        result.prescribed_displacements,
    )
    reaction = np.asarray(result.K @ displacement - force).ravel()
    residual = (
        np.asarray(result.T.T @ reaction).ravel()
        if result.T is not None
        else reaction[_free(result.K.shape[0], spec.fixed_dofs)]
    )
    return StaticResult(
        spec.name,
        result,
        displacement,
        force,
        reaction,
        float(np.linalg.norm(residual)),
        geometric_stiffness(result, displacement),
    )


def solve_modal(
    model: AnalysisModel, spec: ModalSpec, *, preload: StaticResult | None = None
) -> ModalResult:
    result = preload.assembly if preload is not None else model.assemble()
    kg = None if preload is None else preload.geometric_stiffness
    values, vectors = _generalized_modes(
        result.K if kg is None else result.K + kg, result.M, spec.fixed_dofs,
        spec.modes, result.T,
    )
    vectors = _normalize_modes(vectors, result.M, spec.normalization)
    generalized_mass = _generalized_mass(vectors, result.M)
    participation, effective_mass = _modal_participation(
        vectors, result.M, result.dofs_per_node
    )
    element_energy, material_energy = _modal_strain_energy(result, vectors)
    return ModalResult(
        spec.name,
        result,
        values,
        np.sqrt(np.abs(values)) / (2 * np.pi),
        vectors,
        generalized_mass,
        kg,
        spec.normalization,
        participation,
        effective_mass,
        element_energy,
        material_energy,
    )


def solve_campbell(model: AnalysisModel, spec: CampbellSpec) -> CampbellResult:
    speeds = np.asarray(spec.speeds, float)
    if speeds.ndim != 1 or np.any(speeds < 0):
        raise ValueError("Campbell speeds must be a non-negative vector.")
    previous = None
    branches = []
    values = []
    scores = []
    masses = []
    if spec.frame not in {"stationary", "rotating"}:
        raise ValueError("frame must be 'stationary' or 'rotating'.")
    base = model.assemble(gyro=True) if not spec.prestress else None
    mode_store = None
    reduced_base = None
    if base is not None:
        transform = base.T
        K_base = base.K if base.Krot is None else base.K + base.Krot
        if transform is None:
            free = _free(K_base.shape[0], spec.fixed_dofs)
            K_reduced = K_base[free, :][:, free].tocsr()
            M_reduced = base.M[free, :][:, free].tocsr()
            G_reduced = (
                None if base.G is None else base.G[free, :][:, free].tocsr()
            )
            C_reduced = (
                None if base.C is None else base.C[free, :][:, free].tocsr()
            )
        else:
            K_reduced = (
                base.K_reduced if base.Krot is None
                else (transform.T @ K_base @ transform).tocsr()
            )
            M_reduced = base.M_reduced
            G_reduced = (
                None if base.G is None else (transform.T @ base.G @ transform).tocsr()
            )
            C_reduced = base.C_reduced
        dynamic_reduced = G_reduced if spec.frame == "stationary" else None
        if spec.include_coriolis and C_reduced is not None:
            dynamic_reduced = (
                C_reduced if dynamic_reduced is None
                else (dynamic_reduced + C_reduced).tocsr()
            )
        if dynamic_reduced is not None:
            dynamic_reduced.eliminate_zeros()
        reduced_base = (K_reduced, M_reduced, dynamic_reduced, transform)
    for speed in speeds:
        # The assembler intentionally rejects a supplied zero physical speed.
        # At zero speed the rotating terms vanish, so use its ordinary path.
        assembled = (
            base
            if base is not None
            else (
                model.assemble(gyro=True)
                if speed == 0
                else model.assemble(
                gyro=True,
                rotating_body=spec.prestress,
                spin_speed=float(speed),
                stress_stiffening=spec.prestress,
                )
            )
        )
        if reduced_base is not None:
            K_reduced, M_reduced, dynamic_reduced, transform = reduced_base
            if dynamic_reduced is None or speed == 0.0:
                C_reduced = sparse.csr_array(K_reduced.shape)
            else:
                C_reduced = dynamic_reduced * speed
            lam, reduced_vec = _complex_modes_reduced(
                K_reduced, M_reduced, C_reduced, spec.modes
            )
            vec = (
                np.asarray(transform @ reduced_vec)
                if transform is not None
                else _expand_vectors(reduced_vec, assembled.K.shape[0], spec.fixed_dofs)
            )
        else:
            K = assembled.K + (assembled.Krot if assembled.Krot is not None else 0)
            C = assembled.G * speed if assembled.G is not None else sparse.csr_array(K.shape)
            if spec.include_coriolis and assembled.C is not None:
                C = C + assembled.C * speed
            if spec.frame == "rotating":
                C = assembled.C * speed if spec.include_coriolis and assembled.C is not None else sparse.csr_array(K.shape)
            lam, vec = _complex_modes(
                K, assembled.M, C, spec.fixed_dofs, spec.modes, assembled.T
            )
        if previous is not None:
            mac = _mac(previous, vec, assembled.M)
            order = _track(mac)
            vec = vec[:, order]
            lam = lam[order]
            scores.append(mac[:, order])
        else:
            scores.append(np.eye(vec.shape[1]))
        vec = _normalize_modes(vec, assembled.M, spec.normalization)
        if spec.mode_storage_path is not None:
            if mode_store is None:
                path = Path(spec.mode_storage_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                mode_store = np.lib.format.open_memmap(
                    path,
                    mode="w+",
                    dtype=vec.dtype,
                    shape=(speeds.size, vec.shape[0], vec.shape[1]),
                )
            mode_store[len(branches)] = vec
            mode_store.flush()
            vec = mode_store[len(branches)]
        previous = vec
        branches.append(vec)
        values.append(lam)
        masses.append(_generalized_mass(vec, assembled.M))
        print(
            f"Campbell speed complete: {float(speed):.9g} rad/s "
            f"({float(speed) * 60.0 / (2.0 * np.pi):.3f} rpm)",
            flush=True,
        )
        # ARPACK/SuperLU owns large native work arrays.  Explicit collection at
        # this boundary releases unreachable sparse solver objects before the
        # next Campbell speed constructs another state-space factorization.
        gc.collect()
    eigs = np.asarray(values)
    orders = _validate_synchronous_orders(spec.synchronous_orders)
    frequencies = np.abs(np.imag(eigs)) / (2 * np.pi)
    synchronous = speeds[:, None] * orders[None, :] / (2 * np.pi)
    return CampbellResult(
        spec.name,
        assembled,
        speeds,
        eigs,
        frequencies,
        branches,
        np.asarray(scores),
        spec.frame,
        spec.normalization,
        np.asarray(masses),
        -np.real(eigs) / np.maximum(np.abs(eigs), np.finfo(float).tiny),
        np.real(eigs),
        _whirl_classification(
            branches, model.rotation_axis_direction, assembled.dofs_per_node
        ),
        orders,
        synchronous,
        _critical_speeds(speeds, frequencies, orders),
    )


def solve_deformed_campbell(
    model: AnalysisModel, spec: DeformedCampbellSpec
) -> DeformedCampbellResult:
    """Solve centrifugal preload, updated geometry, and rotating-frame modes.

    ``Ksigma`` comes from recovered static stress, while ``Kspin`` and the
    Coriolis matrix come from a fresh assembly on the displaced geometry.
    This separation prevents the common error of using reference-geometry
    inertial matrices after an NLGEOM-style preload pass.
    """
    speeds = np.asarray(spec.speeds, dtype=float)
    if speeds.ndim != 1 or np.any(speeds < 0.0):
        raise ValueError("Deformed Campbell speeds must be a non-negative vector.")
    if spec.modes < 1:
        raise ValueError("Deformed Campbell mode count must be positive.")

    previous = None
    branches: list[np.ndarray] = []
    values: list[np.ndarray] = []
    scores: list[np.ndarray] = []
    masses: list[np.ndarray] = []
    displacements: list[np.ndarray] = []
    ksigmas: list[sparse.csr_array] = []
    kspins: list[sparse.csr_array] = []
    assembled = None

    for speed in speeds:
        if speed == 0.0:
            reference = model.assemble(gyro=True)
            displacement = np.zeros(reference.K.shape[0])
            ksigma = sparse.csr_array(reference.K.shape)
            deformed = model
            assembled = reference
            kspin = sparse.csr_array(reference.K.shape)
        else:
            reference = model.assemble(
                gyro=True, rotating_body=True, spin_speed=float(speed)
            )
            force = np.asarray(reference.Fcen, dtype=float)
            displacement = _constrained_solve(
                reference.K, force, spec.fixed_dofs, None, reference.T,
                reference.prescribed_displacements,
            )
            ksigma = geometric_stiffness(reference, displacement)
            nodes = np.asarray(model.nodes, dtype=float).copy()
            nodes[:, 1:4] += displacement.reshape(-1, reference.dofs_per_node)[:, :3]
            deformed = dataclasses.replace(model, nodes=nodes)
            assembled = deformed.assemble(
                gyro=True, rotating_body=True, spin_speed=float(speed)
            )
            if assembled.Kspin is None:
                raise RuntimeError("Rotating assembly did not return Kspin.")
            kspin = assembled.Kspin

        K = (assembled.K + ksigma - kspin).tocsr()
        C = (
            assembled.C * speed
            if spec.include_coriolis and assembled.C is not None and speed != 0.0
            else sparse.csr_array(K.shape)
        )
        lam, vec = _complex_modes(
            K, assembled.M, C, spec.fixed_dofs, spec.modes, assembled.T
        )
        if previous is not None:
            mac = _mac(previous, vec, assembled.M)
            order = _track(mac)
            vec, lam = vec[:, order], lam[order]
            scores.append(mac[:, order])
        else:
            scores.append(np.eye(vec.shape[1]))
        vec = _normalize_modes(vec, assembled.M, spec.normalization)
        previous = vec
        branches.append(vec)
        values.append(lam)
        masses.append(_generalized_mass(vec, assembled.M))
        displacements.append(displacement)
        ksigmas.append(ksigma)
        kspins.append(kspin)
        print(
            f"Deformed Campbell speed complete: {float(speed):.9g} rad/s "
            f"({float(speed) * 60.0 / (2.0 * np.pi):.3f} rpm)", flush=True
        )
        gc.collect()

    assert assembled is not None
    eigs = np.asarray(values)
    frequencies = np.abs(np.imag(eigs)) / (2.0 * np.pi)
    return DeformedCampbellResult(
        spec.name, assembled, speeds, eigs, frequencies, branches,
        np.asarray(scores), "rotating", spec.normalization, np.asarray(masses),
        -np.real(eigs) / np.maximum(np.abs(eigs), np.finfo(float).tiny),
        np.real(eigs),
        _whirl_classification(branches, model.rotation_axis_direction, assembled.dofs_per_node),
        None, None, None, np.asarray(displacements), ksigmas, kspins,
    )


def solve_harmonic(model: AnalysisModel, spec: HarmonicSpec) -> HarmonicResult:
    result = model.assemble(gyro=spec.spin_speed != 0)
    force = (
        np.zeros(result.K.shape[0], complex)
        if spec.loads is None
        else np.asarray(spec.loads, complex)
    )
    if force.shape != (result.K.shape[0],):
        raise ValueError("Harmonic loads must have one value per assembled DOF.")
    freq = np.asarray(spec.frequencies, float)
    response = np.empty((force.size, freq.size), complex)
    reactions = np.empty_like(response)
    C = (
        result.C * spec.spin_speed
        if result.C is not None
        else sparse.csr_array(result.K.shape)
    ) + spec.damping * result.M
    if result.G is not None:
        C = C + result.G * spec.spin_speed
    for index, value in enumerate(freq):
        omega = 2 * np.pi * value
        dyn = result.K + 1j * omega * C - omega**2 * result.M
        response[:, index] = _constrained_solve(dyn, force, spec.fixed_dofs)
        reactions[:, index] = dyn @ response[:, index] - force
    return HarmonicResult(spec.name, result, freq, response, reactions)


def solve_buckling(
    model: AnalysisModel, spec: BucklingSpec, preload: StaticResult
) -> BucklingResult:
    K = _reduced(preload.assembly.K, spec.fixed_dofs)
    Kg = _reduced(preload.geometric_stiffness, spec.fixed_dofs)
    vals, vec = eig(K.toarray(), -Kg.toarray())
    keep = np.isfinite(vals) & (np.real(vals) > 0)
    vals = np.real(vals[keep])
    vec = np.real(vec[:, keep])
    order = np.argsort(vals)[: spec.modes]
    return BucklingResult(
        spec.name,
        vals[order],
        _expand_vectors(vec[:, order], preload.assembly.K.shape[0], spec.fixed_dofs),
        preload,
    )


def geometric_stiffness(
    result: AssemblyResult, displacement: np.ndarray
) -> sparse.csr_array:
    """Assemble differential stiffness for a solved small-displacement preload."""
    if result.element_constitutive is None or result.dofs_per_node not in (3, 6):
        raise NotImplementedError(
            "Generic preload stiffness currently supports 3-DOF solid assemblies."
        )
    matrices = []
    maps = []
    for i, family in enumerate(result.element_families):
        count = {"hexa8": 8, "penta6": 6, "cpenta6": 6, "hexa20": 20, "penta15": 15}[family]
        dofs = result.map[i, : count * result.dofs_per_node]
        coords = result.nodes[result.elemconv[i, :count], 1:4]
        if result.dofs_per_node == 6:
            translational = dofs.reshape(count, 6)[:, :3].ravel()
            local_displacement = displacement[translational]
            dofs = translational
        else:
            local_displacement = displacement[dofs]
        matrices.append(
            _stress_stiffness_element(family, coords, result.element_constitutive[i], local_displacement)
        )
        maps.append(dofs)
    return _assemble_sparse(matrices, maps, result.K.shape[0])


def export_result(result, directory: str | Path) -> tuple[Path, Path]:
    """Persist numerical arrays in NPZ and minimal portable metadata in JSON."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = getattr(result, "name", "result")
    arrays = {k: v for k, v in vars(result).items() if isinstance(v, np.ndarray)}
    npz = directory / f"{name}.npz"
    np.savez_compressed(npz, **arrays)
    meta = directory / f"{name}.json"
    meta.write_text(
        json.dumps(
            {"name": name, "type": type(result).__name__, "arrays": list(arrays)},
            indent=2,
        ),
        encoding="utf-8",
    )
    return npz, meta


def _constrained_solve(K, force, fixed, values=None, transform=None, prescribed=None):
    if transform is not None:
        u0 = np.zeros(K.shape[0]) if prescribed is None else np.asarray(prescribed)
        reduced_k = (transform.T @ K @ transform).tocsr()
        reduced_f = np.asarray(transform.T @ (force - K @ u0)).ravel()
        q = spla.spsolve(reduced_k, reduced_f)
        return np.asarray(transform @ q).ravel() + u0
    fixed = np.asarray(fixed, int)
    free = _free(K.shape[0], fixed)
    u = np.zeros(K.shape[0], dtype=np.result_type(K.dtype, force.dtype))
    if values is not None:
        u[fixed] = np.asarray(values, dtype=u.dtype)
    u[free] = spla.spsolve(K[free, :][:, free], np.asarray(force - K @ u)[free])
    return u


def _free(n, fixed):
    mask = np.ones(n, bool)
    mask[np.asarray(fixed, int)] = False
    return np.flatnonzero(mask)


def _reduced(A, fixed):
    free = _free(A.shape[0], fixed)
    return A[free, :][:, free]


def _expand_vectors(v, n, fixed):
    out = np.zeros((n, v.shape[1]), v.dtype)
    out[_free(n, fixed)] = v
    return out


def _generalized_modes(K, M, fixed, count, transform=None):
    total = K.shape[0]
    if transform is not None:
        K = (transform.T @ K @ transform).tocsr()
        M = (transform.T @ M @ transform).tocsr()
    else:
        K = _reduced(K, fixed)
        M = _reduced(M, fixed)
    n = K.shape[0]
    k = min(count, max(1, n - 1))
    vals, vec = spla.eigsh(K, k=k, M=M, sigma=0.0, which="LM")
    order = np.argsort(vals)
    vectors = vec[:, order]
    return vals[order], (
        np.asarray(transform @ vectors) if transform is not None
        else _expand_vectors(vectors, total, fixed)
    )


def _generalized_mass(vectors, mass):
    """Return ``phi^H M phi`` for every column in ``vectors``."""
    return np.real(np.sum(vectors.conj() * (mass @ vectors), axis=0))


def _normalize_modes(vectors, mass, method):
    """Apply an explicit, reproducible eigenvector normalization convention."""
    aliases = {"mass": "mass", "unit": "unit", "max": "max", "none": "none"}
    try:
        method = aliases[method.lower()]
    except (AttributeError, KeyError) as exc:
        raise ValueError(
            "normalization must be 'mass', 'unit', 'max', or 'none'."
        ) from exc
    vectors = np.asarray(vectors, dtype=complex).copy()
    if method == "none":
        return vectors
    if method == "mass":
        scale = np.sqrt(
            np.maximum(_generalized_mass(vectors, mass), np.finfo(float).tiny)
        )
    elif method == "unit":
        scale = np.linalg.norm(vectors, axis=0)
    else:
        scale = np.max(np.abs(vectors), axis=0)
    return vectors / np.maximum(scale, np.finfo(float).tiny)


def _modal_participation(vectors, mass, dofs_per_node):
    """Return translational participation factors and effective modal masses."""
    directions = min(3, dofs_per_node)
    influence = np.zeros((vectors.shape[0], directions))
    for direction in range(directions):
        influence[direction::dofs_per_node, direction] = 1.0
    denominator = np.maximum(_generalized_mass(vectors, mass), np.finfo(float).tiny)
    numerator = vectors.conj().T @ (mass @ influence)
    participation = np.real(numerator / denominator[:, None])
    effective = np.real(np.abs(numerator) ** 2 / denominator[:, None])
    return participation, effective


def _modal_strain_energy(assembly, vectors):
    """Distribute each modal elastic energy to its contributing elements."""
    count = len(assembly.element_stiffness)
    energy = np.full((count, vectors.shape[1]), np.nan)
    if count == 0:
        return energy, np.empty((0, vectors.shape[1]))
    for index, stiffness in enumerate(assembly.element_stiffness):
        dofs = assembly.map[index]
        dofs = dofs[dofs >= 0][: stiffness.shape[0]]
        local = vectors[dofs]
        energy[index] = np.real(
            0.5 * np.sum(local.conj() * (stiffness @ local), axis=0)
        )
    materials = assembly.element_materials
    if materials is None:
        materials = np.ones(count, dtype=int)
    material_energy = np.zeros((int(np.max(materials)), vectors.shape[1]))
    for material in np.unique(materials):
        material_energy[int(material) - 1] = energy[materials == material].sum(axis=0)
    return energy, material_energy


def _complex_modes(K, M, C, fixed, count, transform=None):
    total = K.shape[0]
    if transform is not None:
        K = (transform.T @ K @ transform).tocsr()
        M = (transform.T @ M @ transform).tocsr()
        C = (transform.T @ C @ transform).tocsr()
    else:
        K = _reduced(K, fixed)
        M = _reduced(M, fixed)
        C = _reduced(C, fixed)
    vals, vectors = _complex_modes_reduced(K, M, C, count)
    return vals, (
        np.asarray(transform @ vectors) if transform is not None
        else _expand_vectors(vectors, total, fixed)
    )


def _complex_modes_reduced(K, M, C, count):
    """Return positive-imaginary damped modes of already constrained matrices."""
    n = K.shape[0]
    z = sparse.csr_array((n, n))
    A = sparse.bmat([[z, sparse.eye(n)], [-K, -C]], format="csr")
    B = sparse.bmat([[sparse.eye(n), z], [z, M]], format="csr")
    vals, vec = spla.eigs(A, M=B, k=min(2 * count, max(1, 2 * n - 2)), sigma=0)
    keep = np.imag(vals) >= 0
    vals = vals[keep][:count]
    vectors = vec[:n, keep][:, :count]
    return vals, vectors


def _mac(a, b, M):
    num = np.abs(a.conj().T @ (M @ b)) ** 2
    den = (
        np.real(np.sum(a.conj() * (M @ a), axis=0))[:, None]
        * np.real(np.sum(b.conj() * (M @ b), axis=0))[None, :]
    )
    return num / np.maximum(den, np.finfo(float).tiny)


def _track(mac):
    chosen = []
    for row in mac:
        for col in np.argsort(row)[::-1]:
            if col not in chosen:
                chosen.append(int(col))
                break
    return np.asarray(chosen)


def _whirl_classification(branches, axis, dofs_per_node):
    """Classify complex displacement orbits relative to the positive spin axis.

    With the ``exp(lambda*t)`` convention, negative imaginary orbital angular
    momentum is forward whirl; positive is backward.  Nearly linear orbits are
    labelled ``linear`` rather than forcing a direction.
    """
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    labels = np.empty((len(branches), branches[0].shape[1]), dtype="U8")
    for step, modes in enumerate(branches):
        translation = modes.reshape(-1, dofs_per_node, modes.shape[1])[:, :3]
        orbital = np.imag(
            np.sum(np.cross(translation.conj(), translation, axis=1), axis=0)
        )
        signed = axis @ orbital
        threshold = 1e-10 * np.maximum(np.max(np.abs(signed)), 1.0)
        labels[step] = np.where(
            signed < -threshold,
            "forward",
            np.where(signed > threshold, "backward", "linear"),
        )
    return labels


def _validate_synchronous_orders(orders):
    values = np.asarray(orders, dtype=float)
    if (
        values.ndim != 1
        or values.size == 0
        or np.any(~np.isfinite(values))
        or np.any(values <= 0)
    ):
        raise ValueError(
            "synchronous_orders must be a non-empty vector of positive values."
        )
    return values


def _critical_speeds(speeds, frequencies, orders):
    """Linearly interpolate Campbell/synchronous-line intersections."""
    records = []
    for order_index, order in enumerate(orders):
        delta = frequencies - speeds[:, None] * order / (2 * np.pi)
        for branch in range(frequencies.shape[1]):
            for step in range(speeds.size - 1):
                left, right = delta[step, branch], delta[step + 1, branch]
                if left == 0 or left * right < 0:
                    fraction = 0.0 if left == 0 else left / (left - right)
                    speed = speeds[step] + fraction * (speeds[step + 1] - speeds[step])
                    frequency = frequencies[step, branch] + fraction * (
                        frequencies[step + 1, branch] - frequencies[step, branch]
                    )
                    records.append((order, branch, speed, frequency))
    dtype = [("order", float), ("branch", int), ("speed", float), ("frequency", float)]
    return np.array(records, dtype=dtype)


def _axis_frame(point: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """Return a global-to-local frame whose local Z axis follows ``direction``."""
    point = np.asarray(point, dtype=float)
    z_axis = np.asarray(direction, dtype=float)
    if point.shape != (3,) or z_axis.shape != (3,) or not np.all(np.isfinite(point)):
        raise ValueError(
            "rotation axis point and direction must be finite XYZ vectors."
        )
    magnitude = np.linalg.norm(z_axis)
    if not np.isfinite(magnitude) or magnitude == 0:
        raise ValueError("rotation axis direction must be non-zero.")
    z_axis = z_axis / magnitude
    # Preserve the global Cartesian basis for the overwhelmingly common
    # global-Z rotor.  Without this, the generic basis builder chooses an
    # arbitrary in-plane 90-degree rotation; the six-DOF connection path
    # returns local matrices/vectors directly for this case, so Fcen would be
    # expressed in that rotated basis while nodes remain global.
    if np.allclose(z_axis, (0.0, 0.0, 1.0)):
        return np.eye(3)
    reference = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(reference, z_axis)) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(reference, z_axis)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return np.vstack((x_axis, y_axis, z_axis))


def _rotate_assembly_to_global(
    local: AssemblyResult, global_nodes: np.ndarray, frame: np.ndarray
) -> AssemblyResult:
    """Congruence-transform local-Z rotating matrices and vectors to global XYZ."""
    if local.dofs_per_node != 3:
        raise NotImplementedError(
            "Arbitrary-axis rotation currently supports 3-DOF solid models only."
        )
    transform = sparse.kron(
        sparse.eye(global_nodes.shape[0], format="csr"),
        sparse.csr_array(frame),
        format="csr",
    )

    def matrix(value):
        return None if value is None else (transform.T @ value @ transform).tocsr()

    def vector(value):
        return None if value is None else np.asarray(transform.T @ value).ravel()

    return dataclasses.replace(
        local,
        K=matrix(local.K),
        M=matrix(local.M),
        M_lumped=matrix(local.M_lumped),
        G=matrix(local.G),
        C=matrix(local.C),
        Fcen=vector(local.Fcen),
        Kspin=matrix(local.Kspin),
        Ksigma=matrix(local.Ksigma),
        Krot=matrix(local.Krot),
        nodes=np.asarray(global_nodes, dtype=float).copy(),
    )
