from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def test_library() -> Path:
    return Path(__file__).resolve().parents[2] / "TestLibrary"


@pytest.fixture(scope="session")
def hexa8_cases() -> tuple[str, ...]:
    return (
        "01_chexa8_single_straight",
        "02_chexa8_single_mild_distortion",
        "03_chexa8_single_severe_distortion",
        "10_chexa8_multi_2x1x1_conformal_straight",
        "11_chexa8_multi_2x2x1_distorted_multimaterial",
    )
