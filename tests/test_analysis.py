from __future__ import annotations

import numpy as np

from pypolifemo import (
    AnalysisModel,
    HarmonicSpec,
    CampbellSpec,
    ModalSpec,
    StaticSpec,
    export_result,
    run_analysis,
)
from pypolifemo.io import read_analysis_specs


def _model():
    nodes = np.array(
        [
            [1, 0, 0, 0],
            [2, 1, 0, 0],
            [3, 1, 1, 0],
            [4, 0, 1, 0],
            [5, 0, 0, 1],
            [6, 1, 0, 1],
            [7, 1, 1, 1],
            [8, 0, 1, 1],
        ],
        float,
    )
    elements = np.array([[1, 1, 2, 3, 4, 5, 6, 7, 8]])
    return AnalysisModel(
        nodes, elements, np.array([210e9]), np.array([0.3]), np.array([7800.0])
    )


def test_static_modal_harmonic_and_export(tmp_path):
    model = _model()
    fixed = np.arange(12)
    load = np.zeros(24)
    load[18] = -1000
    static = run_analysis(model, StaticSpec("preload", load, fixed))
    assert static.displacement[18] < 0 and static.geometric_stiffness.shape == (24, 24)
    modal = run_analysis(
        model, ModalSpec("modes", 3, fixed, "preload"), results={"preload": static}
    )
    assert modal.frequencies.size == 3 and np.all(modal.frequencies > 0)
    np.testing.assert_allclose(modal.generalized_mass, 1.0)
    assert (
        modal.participation_factors.shape
        == modal.effective_modal_mass.shape
        == (3, 3)
    )
    assert modal.modal_strain_energy.shape == (1, 3)
    np.testing.assert_allclose(modal.material_strain_energy, modal.modal_strain_energy)
    harmonic = run_analysis(
        model, HarmonicSpec("frf", np.array([1.0, 2.0]), load, fixed)
    )
    assert harmonic.displacement.shape == (24, 2)
    npz, meta = export_result(static, tmp_path)
    assert npz.is_file() and meta.is_file()


def test_modal_reporting_and_campbell_synchronous_critical_speeds():
    model = _model()
    fixed = np.arange(12)
    modal = run_analysis(model, ModalSpec("modes", 2, fixed, normalization="max"))
    np.testing.assert_allclose(np.max(np.abs(modal.modes), axis=0), 1.0)
    assert np.all(modal.generalized_mass > 0)
    campbell = run_analysis(
        model,
        CampbellSpec(
            "campbell", np.array([0.0, 20.0, 40.0]), 2, "stationary", False,
            fixed, "mass", (1.0, 2.0),
        ),
    )
    assert campbell.damping_ratio.shape == campbell.frequencies.shape
    assert campbell.growth_rate.shape == campbell.frequencies.shape
    assert campbell.whirl.shape == campbell.frequencies.shape
    np.testing.assert_allclose(campbell.frequencies[0], modal.frequencies)
    np.testing.assert_allclose(
        campbell.synchronous_frequencies[:, 1], campbell.speeds / np.pi
    )


def test_campbell_can_store_full_modes_on_disk_and_use_g_only(tmp_path):
    model = _model()
    path = tmp_path / "campbell_modes.npy"
    campbell = run_analysis(
        model,
        CampbellSpec(
            "campbell", np.array([0.0, 20.0]), 2, "stationary", False,
            normalization="max", include_coriolis=False, mode_storage_path=path,
        ),
    )
    stored = np.load(path, mmap_mode="r")
    assert stored.shape == (2, 24, 2)
    np.testing.assert_allclose(stored[0], campbell.modes[0])


def test_sequence_hints_are_conservative(tmp_path):
    deck = tmp_path / "case.bdf"
    deck.write_text("SOL 101\nSOL 103\nSOL 999\n")
    specs = read_analysis_specs(deck)
    assert [type(x).__name__ for x in specs] == ["StaticSpec", "ModalSpec"]


def test_nastran_direct_force_gravity_and_modal_request(tmp_path):
    deck = tmp_path / "case.bdf"
    deck.write_text(
        "SOL 101\nSOL 103\nPSTRES = ON\nBEGIN BULK\n"
        "FORCE,1,2,0,10.,0.,0.,-2.\n"
        "GRAV,1,0,9.81,0.,0.,-1.\n"
        "EIGRL,1,,,4\nENDDATA\n"
    )
    nodes = np.array([[1, 0, 0, 0], [2, 1, 0, 0]], float)
    static, modal = read_analysis_specs(deck, nodes=nodes)
    np.testing.assert_allclose(static.loads, [0, 0, 0, 0, 0, -10])
    np.testing.assert_allclose(static.gravity, [0, 0, -9.81])
    assert modal.modes == 4 and modal.preload == "static"


def test_arbitrary_rotation_axis_preserves_elastic_stiffness():
    model = _model()
    x_axis = AnalysisModel(
        model.nodes,
        model.elements,
        model.E,
        model.nu,
        model.rho,
        rotation_axis_direction=np.array([1.0, 0.0, 0.0]),
    )
    reference = model.assemble()
    rotated = x_axis.assemble(rotating_body=True, spin_speed=100.0)
    np.testing.assert_allclose(reference.K.toarray(), rotated.K.toarray())
    np.testing.assert_allclose(rotated.Fcen.reshape(-1, 3)[:, 0], 0.0)
