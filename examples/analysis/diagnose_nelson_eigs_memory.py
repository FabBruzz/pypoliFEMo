"""Measure native memory retained by repeated Nelson sparse ``eigs`` solves."""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import psutil
from scipy import sparse
from scipy.sparse import linalg as spla

from pypolifemo import AnalysisModel
from pypolifemo.io import read_structural_bdf


def report(label: str) -> None:
    info = psutil.Process().memory_info()
    print(
        f"{label:24s} rss={info.rss / 2**30:6.2f} GiB "
        f"private={info.private / 2**30:6.2f} GiB",
        flush=True,
    )


def main() -> None:
    deck = read_structural_bdf(
        Path(__file__).resolve().parents[1] / "nastran" / "Nelson_rbe2.bdf",
        default_material=(210_000.0, 0.30, 7.85e-9),
    )
    assembled = AnalysisModel.from_deck(deck).assemble(gyro=True)
    transform = assembled.T
    K = assembled.K_reduced
    M = assembled.M_reduced
    G = (transform.T @ assembled.G @ transform).tocsr()
    n = K.shape[0]
    zero = sparse.csr_array((n, n))
    identity = sparse.eye(n, format="csr")
    report("after assembly/reduction")

    for rpm in (0.0, 5_000.0, 10_000.0):
        speed = rpm * 2.0 * np.pi / 60.0
        C = zero if speed == 0.0 else G * speed
        report(f"{rpm:,.0f} rpm before A/B")
        A = sparse.bmat([[zero, identity], [-K, -C]], format="csr")
        B = sparse.bmat([[identity, zero], [zero, M]], format="csr")
        report(f"{rpm:,.0f} rpm after A/B")
        vals, vec = spla.eigs(A, M=B, k=40, sigma=0)
        report(f"{rpm:,.0f} rpm after eigs")
        del C, A, B, vals, vec
        gc.collect()
        report(f"{rpm:,.0f} rpm after gc")


if __name__ == "__main__":
    main()
