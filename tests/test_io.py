from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import io, sparse

from pypolifemo.io import read_hb_matrix, read_pch_dmig, read_solid_bdf


def test_read_solid_bdf_hexa8(test_library):
    deck = read_solid_bdf(test_library / "01_chexa8_single_straight.bdf")

    assert deck.nodes.shape == (8, 4)
    assert deck.elements.shape == (1, 9)
    assert deck.order == 1
    assert deck.elem_material.tolist() == [[1, 1]]
    assert deck.material_ids.tolist() == [1, 2, 3]


def test_read_pch_dmig_stiffness_and_mass(test_library):
    matrices = read_pch_dmig(
        test_library / "01_chexa8_single_straight.pch", ["KAAX", "MAAX"]
    )

    assert set(matrices) == {"KAAX", "MAAX"}
    assert matrices["KAAX"].matrix.shape == (24, 24)
    assert matrices["MAAX"].dofs[0].tolist() == [1, 1]


def test_read_solid_bdf_normalizes_chexa20_midside_order(test_library):
    deck = read_solid_bdf(
        test_library / "21_chexa20_high_aspect_ratio_distorted.bdf"
    )

    assert deck.order == 2
    assert deck.elements.shape == (1, 21)
    assert deck.elements[0, 13:21].tolist() == [17, 18, 19, 20, 13, 14, 15, 16]


def test_read_solid_bdf_normalizes_updated_chexa20_test5_order(test_library):
    deck = read_solid_bdf(test_library / "05_chexa20_single_distorted.bdf")

    assert deck.order == 2
    assert deck.elements[0, 13:21].tolist() == [17, 18, 19, 20, 13, 14, 15, 16]


def test_read_hb_matrix_round_trips_sparse_matrix():
    expected = sparse.csc_matrix(
        np.array(
            [
                [10.0, 0.0, -2.0],
                [0.0, 3.5, 0.0],
                [4.0, 0.0, 7.0],
            ]
        )
    )
    hb_path = Path(__file__).with_name("_hb_roundtrip.hb")
    try:
        io.hb_write(str(hb_path), expected)
        actual = read_hb_matrix(hb_path)
    finally:
        hb_path.unlink(missing_ok=True)

    assert sparse.issparse(actual)
    np.testing.assert_allclose(actual.toarray(), expected.toarray())


def test_read_hb_matrix_accepts_ansys_four_format_header_without_rhs():
    hb_path = Path(__file__).with_name("_ansys_style.hb")
    hb_text = (
        "ANSYS HB test matrix                                                     KEY     \n"
        "            10             4             3             3             0\n"
        "RUA                        3             3             3             0\n"
        "(I14)           (I14)           (d25.15)            (d25.15)            \n"
        "             1\n"
        "             2\n"
        "             3\n"
        "             4\n"
        "             1\n"
        "             2\n"
        "             3\n"
        "    0.100000000000000D+01\n"
        "    0.200000000000000D+01\n"
        "    0.300000000000000D+01\n"
    )
    try:
        hb_path.write_text(hb_text, encoding="ascii")
        actual = read_hb_matrix(hb_path)
    finally:
        hb_path.unlink(missing_ok=True)

    np.testing.assert_allclose(actual.toarray(), np.diag([1.0, 2.0, 3.0]))
