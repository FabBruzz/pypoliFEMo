from __future__ import annotations

import json

import numpy as np

from pypolifemo.validation import (
    CLAIMED_HEXA8_CASES,
    PUBLIC_BENCHMARK_CASES,
    SCHEMA,
    STRUCTURAL_CASES,
    build_claimed_hexa8_summary,
    build_hexa8_affine_refinement_sweep,
    build_hexa8_axial_vibration_refinement_sweep,
    build_hexa8_mixed_material_refinement_sweep,
    build_hexa8_quadratic_refinement_sweep,
    build_hexa8_geometry_sweep,
    build_public_benchmark_summary,
    build_structural_summary,
    public_benchmark_markdown_table,
    structural_markdown_table,
    build_rotordynamic_status_baseline,
    write_claimed_hexa8_summary,
)


def test_claimed_hexa8_summary_captures_matrix_and_property_metrics(test_library):
    summary = build_claimed_hexa8_summary(test_library)

    assert summary["schema"] == SCHEMA
    assert summary["case_count"] == len(CLAIMED_HEXA8_CASES)
    assert [case["case"] for case in summary["cases"]] == list(CLAIMED_HEXA8_CASES)
    for case in summary["cases"]:
        assert case["stiffness"]["relative_frobenius"] < 1e-8
        assert case["mass"]["relative_frobenius"] < 1e-8
        assert case["stiffness"]["pattern_mismatch_count"] == 0
        assert case["mass"]["pattern_mismatch_count"] == 0
        assert case["properties"]["rigid_body_residual_relative"] < 1e-10
        assert case["properties"]["mass_minimum_eigenvalue"] > 0.0
        assert case["spectral"]["mode_count"] == 6
        assert case["spectral"]["frequency_relative_max"] < 1e-8
        assert case["spectral"]["mass_weighted_positive_subspace_mac_min"] > 0.999999
        np.testing.assert_allclose(
            case["properties"]["consistent_total_mass"],
            case["properties"]["lumped_total_mass"],
            rtol=1e-13,
            atol=1e-24,
        )


def test_structural_summary_captures_every_committed_matrix_case(test_library):
    summary = build_structural_summary(test_library)

    assert summary["schema"] == SCHEMA
    assert summary["scope"] == "all-structural"
    assert summary["case_count"] == len(STRUCTURAL_CASES)
    assert [case["case"] for case in summary["cases"]] == list(STRUCTURAL_CASES)
    assert all("stiffness" in case and "mass" in case for case in summary["cases"])
    for case in summary["cases"]:
        properties = case["properties"]
        assert properties["stiffness_symmetry_relative"] < 1e-12
        assert properties["mass_symmetry_relative"] < 1e-12
        assert properties["stiffness_minimum_eigenvalue"] >= (
            -1e-10 * properties["stiffness_maximum_eigenvalue"]
        )
        assert properties["mass_minimum_eigenvalue"] > 0.0
        np.testing.assert_allclose(
            properties["consistent_total_mass"],
            properties["lumped_total_mass"],
            rtol=1e-13,
            atol=1e-24,
        )

    claimed = {case["case"]: case for case in summary["cases"]}
    for case_name in CLAIMED_HEXA8_CASES:
        assert claimed[case_name]["properties"]["stiffness_near_zero_eigenvalue_count"] == 6


def test_public_benchmark_summary_separates_claims_from_diagnostics(test_library):
    summary = build_public_benchmark_summary(test_library)

    assert summary["scope"] == "public-benchmarks"
    assert [case["case"] for case in summary["cases"]] == list(PUBLIC_BENCHMARK_CASES)
    assert [case["publication_status"] for case in summary["cases"]] == [
        "validated-hexa8",
        "validated-hexa8",
        "validated-hexa8",
        "validated-hexa8",
        "experimental",
        "experimental",
    ]
    table = public_benchmark_markdown_table(summary)
    assert "Nonconforming Hexa-Penta assembly diagnostic" in table
    assert "Penta15 aspect-ratio diagnostic" in table


def test_hexa8_geometry_sweep_records_distortion_and_aspect_ratio_properties():
    summary = build_hexa8_geometry_sweep()

    assert summary["schema"] == SCHEMA
    assert summary["scope"] == "hexa8-geometry-sweep"
    assert summary["case_count"] == 9
    assert {case["aspect_ratio"] for case in summary["cases"]} == {1.0, 4.0, 16.0}
    assert {case["distortion"] for case in summary["cases"]} == {0.0, 0.25, 0.5}
    for case in summary["cases"]:
        assert case["volume"] > 0.0
        assert case["properties"]["rigid_body_residual_relative"] < 1e-10
        assert case["properties"]["stiffness_positive_condition_number"] > 1.0
        if case["distortion"] == 0.0:
            assert case["analytic_total_mass"] is not None
            assert case["analytic_mass_relative_error"] < 1e-13
        else:
            assert case["analytic_total_mass"] is None


def test_hexa8_affine_refinement_sweep_preserves_exact_energy_and_equilibrium():
    summary = build_hexa8_affine_refinement_sweep()

    assert summary["scope"] == "hexa8-affine-refinement"
    assert [case["element_count"] for case in summary["cases"]] == [1, 8, 64]
    for case in summary["cases"]:
        assert case["energy_relative_error"] < 1e-12
        assert case["reaction_resultant_norm"] < 1e-8


def test_hexa8_quadratic_refinement_has_second_order_energy_convergence():
    summary = build_hexa8_quadratic_refinement_sweep()

    assert summary["scope"] == "hexa8-quadratic-refinement"
    assert [case["element_count"] for case in summary["cases"]] == [1, 8, 64, 512]
    assert all(case["relative_energy_error"] > 0.0 for case in summary["cases"])
    assert all(
        case["observed_energy_rate"] > 1.99 for case in summary["cases"][1:]
    )


def test_hexa8_mixed_material_refinement_preserves_affine_energy():
    summary = build_hexa8_mixed_material_refinement_sweep()

    assert summary["scope"] == "hexa8-mixed-material-refinement"
    assert [case["element_count"] for case in summary["cases"]] == [8, 64, 512]
    assert all(case["relative_energy_error"] < 1e-12 for case in summary["cases"])


def test_hexa8_axial_vibration_refinement_has_second_order_frequency_and_displacement_rates():
    summary = build_hexa8_axial_vibration_refinement_sweep()

    assert summary["scope"] == "hexa8-axial-vibration-refinement"
    assert [case["element_count"] for case in summary["cases"]] == [1, 8, 64, 512]
    assert all(
        case["observed_frequency_rate"] > 1.98 for case in summary["cases"][1:]
    )
    assert all(
        case["observed_displacement_rate"] > 1.94
        for case in summary["cases"][1:]
    )


def test_structural_markdown_table_is_derived_from_all_structural_cases(test_library):
    table = structural_markdown_table(build_structural_summary(test_library))

    lines = table.splitlines()
    assert lines[0] == (
        "| Case | Family | K rel. Frobenius | K max abs. | K pattern | K symmetry | "
        "M rel. Frobenius | M max abs. | M pattern | M symmetry | "
        "Frequency rel. max | Subspace MAC min |"
    )
    assert len(lines) == len(STRUCTURAL_CASES) + 2
    assert "| 01_chexa8_single_straight | Hexa8 | 1.832e-10 |" in table
    assert "| 22_cpenta15_slender_pair_multimaterial | Penta15 |" in table


def test_rotordynamic_status_baseline_tracks_second_order_expected_failures():
    baseline = build_rotordynamic_status_baseline()

    assert baseline["schema"] == SCHEMA
    assert baseline["scope"] == "rotordynamic-status-baseline"
    assert baseline["evidence_date"] == "2026-07-21"
    assert {(row["family"], row["quantity"]) for row in baseline["cases"]} == {
        ("Hexa20", "stationary_gyro"),
        ("Hexa20", "rotating_coriolis"),
        ("Penta15", "stationary_gyro"),
        ("Penta15", "rotating_coriolis"),
    }
    assert all(row["status"] == "expected-failure" for row in baseline["cases"])


def test_claimed_hexa8_summary_writes_valid_json(test_library, monkeypatch):
    captured = {}

    def capture_write_text(self, text, *, encoding):
        captured["path"] = self
        captured["text"] = text
        captured["encoding"] = encoding
        return len(text)

    monkeypatch.setattr(type(test_library), "write_text", capture_write_text)
    output = test_library / "validation-summary.json"
    write_claimed_hexa8_summary(test_library, output)

    summary = json.loads(captured["text"])
    assert captured["path"] == output
    assert captured["encoding"] == "utf-8"
    assert summary["schema"] == SCHEMA
    assert summary["case_count"] == len(CLAIMED_HEXA8_CASES)
