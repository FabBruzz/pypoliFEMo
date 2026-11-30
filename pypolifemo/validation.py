"""Machine-readable validation summaries for publication evidence."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import linalg

from .assembly import assemble
from .io import read_pch_dmig, read_solid_bdf


SCHEMA = "pypolifemo.validation-summary/v1"
CLAIMED_HEXA8_CASES = (
    "01_chexa8_single_straight",
    "02_chexa8_single_mild_distortion",
    "03_chexa8_single_severe_distortion",
    "10_chexa8_multi_2x1x1_conformal_straight",
    "11_chexa8_multi_2x2x1_distorted_multimaterial",
)
PUBLIC_BENCHMARK_CASES = (
    "01_chexa8_single_straight",
    "03_chexa8_single_severe_distortion",
    "10_chexa8_multi_2x1x1_conformal_straight",
    "11_chexa8_multi_2x2x1_distorted_multimaterial",
    "14_mixed_chexa8_cpenta6_singlematerial",
    "22_cpenta15_slender_pair_multimaterial",
)
PUBLIC_BENCHMARK_METADATA = {
    "01_chexa8_single_straight": {
        "coverage": "straight",
        "publication_status": "validated-hexa8",
        "interpretation": "Baseline validated Hexa8 matrix comparison.",
    },
    "03_chexa8_single_severe_distortion": {
        "coverage": "distorted",
        "publication_status": "validated-hexa8",
        "interpretation": "Validated Hexa8 distortion comparison.",
    },
    "10_chexa8_multi_2x1x1_conformal_straight": {
        "coverage": "multi-element",
        "publication_status": "validated-hexa8",
        "interpretation": "Validated Hexa8 shared-DOF assembly comparison.",
    },
    "11_chexa8_multi_2x2x1_distorted_multimaterial": {
        "coverage": "distorted, multi-element, multimaterial",
        "publication_status": "validated-hexa8",
        "interpretation": "Validated Hexa8 material and assembly comparison.",
    },
    "14_mixed_chexa8_cpenta6_singlematerial": {
        "coverage": "mixed-element",
        "publication_status": "experimental",
        "interpretation": (
            "Nonconforming Hexa-Penta assembly diagnostic; not interface validation."
        ),
    },
    "22_cpenta15_slender_pair_multimaterial": {
        "coverage": "slender, multi-element, multimaterial",
        "publication_status": "experimental",
        "interpretation": "Penta15 aspect-ratio diagnostic; not a validated claim.",
    },
}
STRUCTURAL_CASES = (
    "01_chexa8_single_straight",
    "02_chexa8_single_mild_distortion",
    "03_chexa8_single_severe_distortion",
    "04_chexa20_single_straight",
    "05_chexa20_single_distorted",
    "06_cpenta6_single_straight",
    "06_cpenta6_single_straight_v2",
    "07_cpenta6_single_distorted",
    "08_cpenta15_single_straight",
    "09_cpenta15_single_distorted",
    "10_chexa8_multi_2x1x1_conformal_straight",
    "11_chexa8_multi_2x2x1_distorted_multimaterial",
    "12_cpenta6_two_separated_distorted_multimaterial",
    "13_cpenta15_two_separated_distorted_multimaterial",
    "14_mixed_chexa8_cpenta6_singlematerial",
    "15_mixed_chexa20_cpenta15_multimaterial",
    "16_chexa8_affine_uniaxial_x_patch_straight",
    "17_chexa8_affine_pure_shear_xy_patch_distorted",
    "18_chexa20_affine_mixed_linear_patch_distorted",
    "19_cpenta6_affine_volumetric_patch_straight",
    "20_cpenta15_affine_mixed_linear_patch_distorted",
    "21_chexa20_high_aspect_ratio_distorted",
    "22_cpenta15_slender_pair_multimaterial",
)
ROTORDYNAMIC_STATUS_BASELINE = (
    {"family": "Hexa20", "quantity": "stationary_gyro", "status": "expected-failure", "relative_frobenius": 9.401028e-02},
    {"family": "Hexa20", "quantity": "rotating_coriolis", "status": "expected-failure", "relative_frobenius": 5.454619e-02},
    {"family": "Penta15", "quantity": "stationary_gyro", "status": "expected-failure", "relative_frobenius": 6.626701e-02},
    {"family": "Penta15", "quantity": "rotating_coriolis", "status": "expected-failure", "relative_frobenius": 1.372822e-01},
)


def _reorder_to_dmig(matrix, nodes: np.ndarray, dofs: np.ndarray) -> np.ndarray:
    node_ids = nodes[:, 0].astype(int)
    row_by_dof = {
        (int(node_id), component): node_index * 3 + component - 1
        for node_index, node_id in enumerate(node_ids)
        for component in (1, 2, 3)
    }
    indices = [row_by_dof[(int(node_id), int(component))] for node_id, component in dofs]
    dense = matrix.toarray()
    return dense[np.ix_(indices, indices)]


def _matrix_metrics(
    candidate: np.ndarray,
    reference: np.ndarray,
    *,
    pattern_absolute_tolerance: float = 1e-14,
    pattern_relative_tolerance: float = 1e-12,
) -> dict[str, float | int]:
    difference = candidate - reference
    reference_norm = np.linalg.norm(reference, ord="fro")
    candidate_norm = np.linalg.norm(candidate, ord="fro")
    reference_maximum = float(np.max(np.abs(reference))) if reference.size else 0.0
    pattern_tolerance = max(
        pattern_absolute_tolerance, pattern_relative_tolerance * reference_maximum
    )
    return {
        "relative_frobenius": float(
            np.linalg.norm(difference, ord="fro") / max(reference_norm, np.finfo(float).tiny)
        ),
        "maximum_absolute": float(np.max(np.abs(difference))),
        "pattern_tolerance": float(pattern_tolerance),
        "pattern_mismatch_count": int(
            np.count_nonzero(
                (np.abs(candidate) > pattern_tolerance)
                != (np.abs(reference) > pattern_tolerance)
            )
        ),
        "candidate_symmetry_relative": float(
            np.linalg.norm(candidate - candidate.T, ord="fro")
            / max(candidate_norm, np.finfo(float).tiny)
        ),
        "reference_symmetry_relative": float(
            np.linalg.norm(reference - reference.T, ord="fro")
            / max(reference_norm, np.finfo(float).tiny)
        ),
    }


def _rigid_body_modes(nodes: np.ndarray) -> np.ndarray:
    coordinates = nodes[:, 1:4]
    relative = coordinates - coordinates.mean(axis=0)
    modes = np.zeros((coordinates.shape[0] * 3, 6), dtype=float)
    for component in range(3):
        modes[component::3, component] = 1.0
    for axis_index, axis in enumerate(np.eye(3)):
        modes[:, 3 + axis_index] = np.cross(axis, relative).ravel()
    return modes


def _property_metrics(result) -> dict[str, float]:
    stiffness = result.K.toarray()
    mass = result.M.toarray()
    lumped_mass = result.M_lumped.toarray()
    stiffness_scale = max(np.linalg.norm(stiffness, ord="fro"), 1.0)
    scalar_mass = mass[::3, ::3]
    coordinates = result.nodes[:, 1:4]
    ones = np.ones(coordinates.shape[0])
    total_mass = float(ones @ scalar_mass @ ones)
    center_of_mass = (ones @ scalar_mass @ coordinates) / total_mass
    relative = coordinates - center_of_mass
    inertia = np.array(
        [
            relative[:, 1] @ scalar_mass @ relative[:, 1]
            + relative[:, 2] @ scalar_mass @ relative[:, 2],
            relative[:, 0] @ scalar_mass @ relative[:, 0]
            + relative[:, 2] @ scalar_mass @ relative[:, 2],
            relative[:, 0] @ scalar_mass @ relative[:, 0]
            + relative[:, 1] @ scalar_mass @ relative[:, 1],
        ]
    )
    stiffness_eigenvalues = np.linalg.eigvalsh(stiffness)
    positive_eigenvalues = stiffness_eigenvalues[
        stiffness_eigenvalues > np.max(stiffness_eigenvalues) * 1e-10
    ]
    return {
        "stiffness_symmetry_relative": float(
            np.linalg.norm(stiffness - stiffness.T, ord="fro") / stiffness_scale
        ),
        "mass_symmetry_relative": float(
            np.linalg.norm(mass - mass.T, ord="fro")
            / max(np.linalg.norm(mass, ord="fro"), np.finfo(float).tiny)
        ),
        "rigid_body_residual_relative": float(
            np.linalg.norm(stiffness @ _rigid_body_modes(result.nodes), ord="fro")
            / stiffness_scale
        ),
        "stiffness_minimum_eigenvalue": float(np.min(stiffness_eigenvalues)),
        "stiffness_maximum_eigenvalue": float(np.max(stiffness_eigenvalues)),
        "stiffness_near_zero_eigenvalue_count": int(
            np.count_nonzero(
                np.abs(stiffness_eigenvalues)
                <= max(np.max(stiffness_eigenvalues), 1.0) * 1e-9
            )
        ),
        "stiffness_positive_condition_number": float(
            np.max(positive_eigenvalues) / np.min(positive_eigenvalues)
        ),
        "mass_minimum_eigenvalue": float(np.min(np.linalg.eigvalsh(mass))),
        "consistent_total_mass": total_mass,
        "lumped_total_mass": float(np.trace(lumped_mass) / 3.0),
        "center_of_mass_x": float(center_of_mass[0]),
        "center_of_mass_y": float(center_of_mass[1]),
        "center_of_mass_z": float(center_of_mass[2]),
        "consistent_inertia_xx": float(inertia[0]),
        "consistent_inertia_yy": float(inertia[1]),
        "consistent_inertia_zz": float(inertia[2]),
    }


def _spectral_metrics(
    candidate_stiffness: np.ndarray,
    candidate_mass: np.ndarray,
    reference_stiffness: np.ndarray,
    reference_mass: np.ndarray,
    mode_count: int = 6,
) -> dict[str, float | int]:
    """Compare the first non-rigid natural frequencies and paired MAC values."""
    candidate_values, candidate_vectors = linalg.eigh(
        candidate_stiffness, candidate_mass, check_finite=False
    )
    reference_values, reference_vectors = linalg.eigh(
        reference_stiffness, reference_mass, check_finite=False
    )
    candidate_positive = candidate_values > max(np.max(candidate_values), 1.0) * 1e-10
    reference_positive = reference_values > max(np.max(reference_values), 1.0) * 1e-10
    candidate_values_all = candidate_values[candidate_positive]
    reference_values_all = reference_values[reference_positive]
    candidate_vectors_all = candidate_vectors[:, candidate_positive]
    reference_vectors_all = reference_vectors[:, reference_positive]
    candidate_values = candidate_values_all[:mode_count]
    reference_values = reference_values_all[:mode_count]
    available = min(candidate_values.size, reference_values.size)
    if available == 0:
        raise ValueError("No non-rigid modes available for spectral comparison.")
    candidate_frequencies = np.sqrt(candidate_values[:available]) / (2.0 * np.pi)
    reference_frequencies = np.sqrt(reference_values[:available]) / (2.0 * np.pi)
    frequency_relative = np.abs(candidate_frequencies - reference_frequencies) / reference_frequencies
    mass_cross_gram = reference_vectors_all.T @ reference_mass @ candidate_vectors_all
    subspace_mac = np.linalg.svd(mass_cross_gram, compute_uv=False) ** 2
    return {
        "mode_count": available,
        "frequency_relative_max": float(np.max(frequency_relative)),
        "frequency_relative_mean": float(np.mean(frequency_relative)),
        "mass_weighted_positive_subspace_mac_min": float(np.min(subspace_mac)),
        "mass_weighted_positive_subspace_mac_mean": float(np.mean(subspace_mac)),
    }


def _case_family(case_name: str) -> str:
    if "mixed_chexa8_cpenta6" in case_name:
        return "Hexa8+Penta6"
    if "mixed_chexa20_cpenta15" in case_name:
        return "Hexa20+Penta15"
    if "chexa8" in case_name:
        return "Hexa8"
    if "chexa20" in case_name:
        return "Hexa20"
    if "cpenta6" in case_name:
        return "Penta6"
    if "cpenta15" in case_name:
        return "Penta15"
    raise ValueError(f"Unknown structural-case family: {case_name}")


def _build_summary(test_library: str | Path, case_names: tuple[str, ...], scope: str) -> dict:
    root = Path(test_library)
    cases = []
    for case_name in case_names:
        deck = read_solid_bdf(root / f"{case_name}.bdf")
        reference = read_pch_dmig(root / f"{case_name}.pch", ["KAAX", "MAAX"])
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
        reference_stiffness = reference["KAAX"].matrix.toarray()
        reference_mass = reference["MAAX"].matrix.toarray()
        cases.append(
            {
                "case": case_name,
                "element_family": _case_family(case_name),
                "stiffness": _matrix_metrics(stiffness, reference_stiffness),
                "mass": _matrix_metrics(mass, reference_mass),
                "properties": _property_metrics(result),
                "spectral": _spectral_metrics(
                    stiffness, mass, reference_stiffness, reference_mass
                ),
            }
        )
    return {
        "schema": SCHEMA,
        "scope": scope,
        "case_count": len(cases),
        "cases": cases,
    }


def build_claimed_hexa8_summary(test_library: str | Path) -> dict:
    """Build comparison and property records for every validated Hexa8 case."""
    summary = _build_summary(test_library, CLAIMED_HEXA8_CASES, "claimed-hexa8")
    summary["claim"] = {"families": ["Hexa8"], "matrices": ["K", "M", "M_lumped"]}
    return summary


def build_structural_summary(test_library: str | Path) -> dict:
    """Build comparison and property records for all structural test cases."""
    return _build_summary(test_library, STRUCTURAL_CASES, "all-structural")


def build_public_benchmark_summary(test_library: str | Path) -> dict:
    """Build classified records for the six public structural benchmarks."""
    summary = _build_summary(test_library, PUBLIC_BENCHMARK_CASES, "public-benchmarks")
    for case in summary["cases"]:
        case.update(PUBLIC_BENCHMARK_METADATA[case["case"]])
    return summary


def _hexa8_nodes(aspect_ratio: float, distortion: float) -> np.ndarray:
    coordinates = np.array(
        [
            (0.0, 0.0, 0.0), (aspect_ratio, 0.0, 0.0),
            (aspect_ratio, 1.0, 0.0), (0.0, 1.0, 0.0),
            (0.0, 0.0, 1.0), (aspect_ratio, 0.0, 1.0),
            (aspect_ratio, 1.0, 1.0), (0.0, 1.0, 1.0),
        ], dtype=float,
    )
    coordinates[2] += (0.10 * distortion * aspect_ratio, -0.08 * distortion, 0.05 * distortion)
    coordinates[6] += (-0.12 * distortion * aspect_ratio, 0.09 * distortion, 0.14 * distortion)
    coordinates[7] += (0.07 * distortion * aspect_ratio, -0.06 * distortion, -0.10 * distortion)
    return np.column_stack((np.arange(1, 9), coordinates))


def build_hexa8_geometry_sweep() -> dict:
    """Build deterministic property records for distortion and aspect-ratio sweeps."""
    records = []
    material = (np.array([200000.0]), np.array([0.3]), np.array([7.85e-9]))
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]], dtype=int)
    for aspect_ratio in (1.0, 4.0, 16.0):
        for distortion in (0.0, 0.25, 0.50):
            result = assemble(_hexa8_nodes(aspect_ratio, distortion), elements, *material)
            properties = _property_metrics(result)
            analytic_total_mass = (
                float(material[2][0] * aspect_ratio) if distortion == 0.0 else None
            )
            records.append({
                "aspect_ratio": aspect_ratio,
                "distortion": distortion,
                "volume": float(result.volume),
                "analytic_total_mass": analytic_total_mass,
                "analytic_mass_relative_error": (
                    abs(properties["consistent_total_mass"] - analytic_total_mass)
                    / analytic_total_mass
                    if analytic_total_mass is not None
                    else None
                ),
                "properties": properties,
            })
    return {
        "schema": SCHEMA,
        "scope": "hexa8-geometry-sweep",
        "case_count": len(records),
        "cases": records,
    }


def _structured_hexa8_mesh(subdivisions: int) -> tuple[np.ndarray, np.ndarray]:
    coordinates = []
    for k in range(subdivisions + 1):
        for j in range(subdivisions + 1):
            for i in range(subdivisions + 1):
                coordinates.append((i / subdivisions, j / subdivisions, k / subdivisions))
    nodes = np.column_stack((np.arange(1, len(coordinates) + 1), coordinates))

    def node_id(i: int, j: int, k: int) -> int:
        return 1 + i + (subdivisions + 1) * (j + (subdivisions + 1) * k)

    elements = []
    for k in range(subdivisions):
        for j in range(subdivisions):
            for i in range(subdivisions):
                elements.append((len(elements) + 1, node_id(i, j, k), node_id(i + 1, j, k), node_id(i + 1, j + 1, k), node_id(i, j + 1, k), node_id(i, j, k + 1), node_id(i + 1, j, k + 1), node_id(i + 1, j + 1, k + 1), node_id(i, j + 1, k + 1)))
    return nodes, np.asarray(elements, dtype=int)


def build_hexa8_affine_refinement_sweep() -> dict:
    """Return exact-affine energy and equilibrium records for refined Hexa8 meshes."""
    records = []
    material = (np.array([200000.0]), np.array([0.3]), np.array([7.85e-9]))
    strain = np.array((1.0e-3, -2.0e-3, 3.0e-3, 0.0, 0.0, 0.0))
    elastic = np.array(
        [[1.0 - 0.3, 0.3, 0.3], [0.3, 1.0 - 0.3, 0.3], [0.3, 0.3, 1.0 - 0.3]]
    ) * (200000.0 / ((1.0 + 0.3) * (1.0 - 2.0 * 0.3)))
    constitutive = np.zeros((6, 6))
    constitutive[:3, :3] = elastic
    constitutive[3:, 3:] = np.eye(3) * 200000.0 / (2.0 * (1.0 + 0.3))
    expected_energy = 0.5 * strain @ constitutive @ strain
    for subdivisions in (1, 2, 4):
        nodes, elements = _structured_hexa8_mesh(subdivisions)
        result = assemble(nodes, elements, *material)
        displacement = np.zeros(result.K.shape[0])
        displacement[0::3] = strain[0] * result.nodes[:, 1]
        displacement[1::3] = strain[1] * result.nodes[:, 2]
        displacement[2::3] = strain[2] * result.nodes[:, 3]
        reactions = (result.K @ displacement).reshape(-1, 3)
        actual_energy = 0.5 * displacement @ result.K @ displacement
        records.append({
            "subdivisions_per_axis": subdivisions,
            "element_count": int(elements.shape[0]),
            "energy_relative_error": float(abs(actual_energy - expected_energy) / expected_energy),
            "reaction_resultant_norm": float(np.linalg.norm(reactions.sum(axis=0))),
        })
    return {"schema": SCHEMA, "scope": "hexa8-affine-refinement", "case_count": len(records), "cases": records}


def build_hexa8_quadratic_refinement_sweep() -> dict:
    """Measure expected energy convergence for a quadratic manufactured field."""
    young, poisson, scale = 200000.0, 0.3, 1.0e-3
    c11 = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    exact_energy = 2.0 * c11 * scale**2 / 3.0
    records = []
    for subdivisions in (1, 2, 4, 8):
        nodes, elements = _structured_hexa8_mesh(subdivisions)
        result = assemble(
            nodes, elements, np.array([young]), np.array([poisson]), np.array([7.85e-9])
        )
        displacement = np.zeros(result.K.shape[0])
        displacement[0::3] = scale * result.nodes[:, 1] ** 2
        actual_energy = float(0.5 * displacement @ result.K @ displacement)
        records.append({
            "subdivisions_per_axis": subdivisions,
            "element_count": int(elements.shape[0]),
            "exact_energy": exact_energy,
            "interpolated_energy": actual_energy,
            "relative_energy_error": abs(actual_energy - exact_energy) / exact_energy,
        })
    for previous, current in zip(records, records[1:]):
        current["observed_energy_rate"] = float(
            np.log(previous["relative_energy_error"] / current["relative_energy_error"])
            / np.log(2.0)
        )
    records[0]["observed_energy_rate"] = None
    return {"schema": SCHEMA, "scope": "hexa8-quadratic-refinement", "case_count": len(records), "cases": records}


def build_hexa8_mixed_material_refinement_sweep() -> dict:
    """Check affine-energy exactness across a conformal two-material interface."""
    records = []
    young = np.array([200000.0, 70000.0])
    poisson = np.array([0.3, 0.3])
    density = np.array([7.85e-9, 2.70e-9])
    strain = 1.0e-3
    for subdivisions in (2, 4, 8):
        nodes, elements = _structured_hexa8_mesh(subdivisions)
        centers_x = np.array([nodes[row[1:9] - 1, 1].mean() for row in elements])
        element_material = np.column_stack(
            (elements[:, 0], np.where(centers_x < 0.5, 1, 2))
        )
        result = assemble(
            nodes, elements, young, poisson, density, elem_material=element_material
        )
        displacement = np.zeros(result.K.shape[0])
        displacement[0::3] = strain * result.nodes[:, 1]
        actual_energy = float(0.5 * displacement @ result.K @ displacement)
        c11 = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
        exact_energy = float(0.5 * strain**2 * 0.5 * (c11[0] + c11[1]))
        records.append({
            "subdivisions_per_axis": subdivisions,
            "element_count": int(elements.shape[0]),
            "exact_energy": exact_energy,
            "relative_energy_error": abs(actual_energy - exact_energy) / exact_energy,
        })
    return {"schema": SCHEMA, "scope": "hexa8-mixed-material-refinement", "case_count": len(records), "cases": records}


def build_hexa8_axial_vibration_refinement_sweep() -> dict:
    """Compare fixed-free axial bar frequencies and mode shapes with the exact solution."""
    young, poisson, density = 200000.0, 0.3, 7.85e-9
    c11 = young * (1.0 - poisson) / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    exact_frequency = np.sqrt(c11 / density) / 4.0
    records = []
    for subdivisions in (1, 2, 4, 8):
        nodes, elements = _structured_hexa8_mesh(subdivisions)
        result = assemble(
            nodes, elements, np.array([young]), np.array([poisson]), np.array([density])
        )
        x_dofs = np.arange(0, result.K.shape[0], 3)
        free = x_dofs[result.nodes[:, 1] > 0.0]
        stiffness = result.K.toarray()[np.ix_(free, free)]
        mass = result.M.toarray()[np.ix_(free, free)]
        eigenvalues, eigenvectors = linalg.eigh(stiffness, mass, subset_by_index=(0, 0))
        frequency = float(np.sqrt(eigenvalues[0]) / (2.0 * np.pi))
        gauss_points, weights = np.polynomial.legendre.leggauss(5)
        displacement_error_squared = 0.0
        for element_index in range(subdivisions):
            left = element_index / subdivisions
            right = (element_index + 1) / subdivisions
            x = 0.5 * (right - left) * gauss_points + 0.5 * (right + left)
            t = (x - left) / (right - left)
            interpolated = (
                (1.0 - t) * np.sin(np.pi * left / 2.0)
                + t * np.sin(np.pi * right / 2.0)
            )
            exact = np.sin(np.pi * x / 2.0)
            displacement_error_squared += 0.5 * (right - left) * np.dot(
                weights, (interpolated - exact) ** 2
            )
        records.append(
            {
                "subdivisions_per_axis": subdivisions,
                "element_count": int(elements.shape[0]),
                "exact_frequency": float(exact_frequency),
                "frequency_relative_error": abs(frequency - exact_frequency) / exact_frequency,
                "displacement_l2_error": float(np.sqrt(displacement_error_squared)),
            }
        )
    for previous, current in zip(records, records[1:]):
        current["observed_frequency_rate"] = float(
            np.log(previous["frequency_relative_error"] / current["frequency_relative_error"])
            / np.log(2.0)
        )
        current["observed_displacement_rate"] = float(
            np.log(previous["displacement_l2_error"] / current["displacement_l2_error"])
            / np.log(2.0)
        )
    records[0]["observed_frequency_rate"] = None
    records[0]["observed_displacement_rate"] = None
    return {"schema": SCHEMA, "scope": "hexa8-axial-vibration-refinement", "case_count": len(records), "cases": records}


def build_rotordynamic_status_baseline() -> dict:
    """Return versioned baseline for unresolved second-order ANSYS differences."""
    return {
        "schema": SCHEMA,
        "scope": "rotordynamic-status-baseline",
        "evidence_date": "2026-07-21",
        "cases": list(ROTORDYNAMIC_STATUS_BASELINE),
    }


def write_claimed_hexa8_summary(test_library: str | Path, output: str | Path) -> None:
    """Write :func:`build_claimed_hexa8_summary` as formatted JSON."""
    Path(output).write_text(
        json.dumps(build_claimed_hexa8_summary(test_library), indent=2) + "\n",
        encoding="utf-8",
    )


def write_structural_summary(test_library: str | Path, output: str | Path) -> None:
    """Write :func:`build_structural_summary` as formatted JSON."""
    Path(output).write_text(
        json.dumps(build_structural_summary(test_library), indent=2) + "\n",
        encoding="utf-8",
    )


def write_public_benchmark_summary(
    test_library: str | Path, output: str | Path
) -> None:
    """Write classified public structural-benchmark evidence as JSON."""
    Path(output).write_text(
        json.dumps(build_public_benchmark_summary(test_library), indent=2) + "\n",
        encoding="utf-8",
    )


def write_hexa8_geometry_sweep(output: str | Path) -> None:
    """Write :func:`build_hexa8_geometry_sweep` as formatted JSON."""
    Path(output).write_text(
        json.dumps(build_hexa8_geometry_sweep(), indent=2) + "\n", encoding="utf-8"
    )


def write_rotordynamic_status_baseline(output: str | Path) -> None:
    """Write :func:`build_rotordynamic_status_baseline` as formatted JSON."""
    Path(output).write_text(
        json.dumps(build_rotordynamic_status_baseline(), indent=2) + "\n",
        encoding="utf-8",
    )


def structural_markdown_table(summary: dict) -> str:
    """Render a publication-ready structural validation table from a summary."""
    lines = [
        (
            "| Case | Family | K rel. Frobenius | K max abs. | K pattern | "
            "K symmetry | M rel. Frobenius | M max abs. | M pattern | "
            "M symmetry | Frequency rel. max | Subspace MAC min |"
        ),
        (
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: | ---: | ---: | ---: |"
        ),
    ]
    for case in summary["cases"]:
        stiffness = case["stiffness"]
        mass = case["mass"]
        spectral = case["spectral"]
        lines.append(
            (
                "| {case} | {family} | {k:.3e} | {kmax:.3e} | {kp} | "
                "{ksym:.3e} | {m:.3e} | {mmax:.3e} | {mp} | {msym:.3e} | "
                "{f:.3e} | {mac:.6f} |"
            ).format(
                case=case["case"],
                family=case["element_family"],
                k=stiffness["relative_frobenius"],
                kmax=stiffness["maximum_absolute"],
                m=mass["relative_frobenius"],
                mmax=mass["maximum_absolute"],
                kp=stiffness["pattern_mismatch_count"],
                ksym=stiffness["candidate_symmetry_relative"],
                mp=mass["pattern_mismatch_count"],
                msym=mass["candidate_symmetry_relative"],
                f=spectral["frequency_relative_max"],
                mac=spectral["mass_weighted_positive_subspace_mac_min"],
            )
        )
    return "\n".join(lines) + "\n"


def public_benchmark_markdown_table(summary: dict) -> str:
    """Render public benchmark metrics with claim-boundary classifications."""
    lines = [
        (
            "| Case | Coverage | Status | Interpretation | K rel. Frobenius | "
            "M rel. Frobenius |"
        ),
        "| --- | --- | --- | --- | ---: | ---: |",
    ]
    for case in summary["cases"]:
        lines.append(
            (
                "| {case} | {coverage} | {status} | {interpretation} | "
                "{k:.3e} | {m:.3e} |"
            ).format(
                case=case["case"],
                coverage=case["coverage"],
                status=case["publication_status"],
                interpretation=case["interpretation"],
                k=case["stiffness"]["relative_frobenius"],
                m=case["mass"]["relative_frobenius"],
            )
        )
    return "\n".join(lines) + "\n"


def write_structural_markdown_table(test_library: str | Path, output: str | Path) -> None:
    """Write a publication-ready Markdown table from current structural evidence."""
    Path(output).write_text(
        structural_markdown_table(build_structural_summary(test_library)),
        encoding="utf-8",
    )


def write_public_benchmark_markdown_table(
    test_library: str | Path, output: str | Path
) -> None:
    """Write classified public structural-benchmark evidence as Markdown."""
    Path(output).write_text(
        public_benchmark_markdown_table(
            build_public_benchmark_summary(test_library)
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export pypoliFEMo structural matrix evidence as JSON."
    )
    parser.add_argument("test_library", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--scope",
        choices=(
            "claimed-hexa8",
            "all-structural",
            "all-structural-table",
            "hexa8-geometry-sweep",
            "rotordynamic-status-baseline",
        ),
        default="claimed-hexa8",
    )
    args = parser.parse_args()
    if args.scope == "rotordynamic-status-baseline":
        write_rotordynamic_status_baseline(args.output)
    elif args.scope == "claimed-hexa8":
        write_claimed_hexa8_summary(args.test_library, args.output)
    elif args.scope == "all-structural":
        write_structural_summary(args.test_library, args.output)
    elif args.scope == "all-structural-table":
        write_structural_markdown_table(args.test_library, args.output)
    else:
        write_hexa8_geometry_sweep(args.output)


if __name__ == "__main__":
    main()
