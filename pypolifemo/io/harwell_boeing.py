from __future__ import annotations

from pathlib import Path
import re

import numpy as np
from scipy import io, sparse


def read_hb_matrix(path: str | Path) -> sparse.csc_array:
    """
    Read a Harwell-Boeing sparse matrix.

    This is the Python counterpart of MATLAB ``hb_to_msm.m`` for the matrix
    path used by ANSYS ``HBMAT`` exports. The returned matrix uses CSC storage,
    matching the column-compressed structure of Harwell-Boeing files.
    """
    try:
        matrix = io.hb_read(str(path))
    except ValueError:
        matrix = _read_ansys_hb_matrix(path)
    return sparse.csc_array(matrix)


def _read_ansys_hb_matrix(path: str | Path) -> sparse.csc_array:
    with Path(path).open("r", encoding="ascii", errors="ignore") as handle:
        lines = handle.readlines()

    if len(lines) < 4:
        raise ValueError("Harwell-Boeing file is missing required header records.")

    counts = _parse_ints(lines[1])
    if len(counts) < 5:
        raise ValueError("Invalid Harwell-Boeing count record.")
    _, ptrcrd, indcrd, valcrd, _ = counts[:5]

    matrix_info = lines[2].split()
    if len(matrix_info) < 4:
        raise ValueError("Invalid Harwell-Boeing matrix-info record.")
    nrow = int(matrix_info[1])
    ncol = int(matrix_info[2])
    nnzero = int(matrix_info[3])

    formats = re.findall(r"\([^)]*\)", lines[3])
    if len(formats) < 3:
        raise ValueError("Invalid Harwell-Boeing format record.")
    ptrfmt, indfmt, valfmt = formats[:3]

    cursor = 4
    colptr = _read_fixed_values(lines[cursor : cursor + ptrcrd], ncol + 1, ptrfmt, int)
    cursor += ptrcrd
    rowind = _read_fixed_values(lines[cursor : cursor + indcrd], nnzero, indfmt, int)
    cursor += indcrd
    values = _read_fixed_values(lines[cursor : cursor + valcrd], nnzero, valfmt, float)

    colptr = np.asarray(colptr, dtype=np.int64)
    rowind = np.asarray(rowind, dtype=np.int64)
    values = np.asarray(values, dtype=float)
    columns = np.empty(nnzero, dtype=np.int64)
    for column in range(ncol):
        start = colptr[column] - 1
        stop = colptr[column + 1] - 1
        columns[start:stop] = column

    return sparse.coo_array(
        (values, (rowind - 1, columns)), shape=(nrow, ncol)
    ).tocsc()


def _parse_ints(line: str) -> list[int]:
    return [int(value) for value in re.findall(r"[-+]?\d+", line)]


def _read_fixed_values(
    lines: list[str], count: int, fortran_format: str, converter
) -> list[int] | list[float]:
    match = re.fullmatch(
        r"\(\s*(?:(\d+)\s*)?([A-Za-z])\s*(\d+)(?:\s*\.\s*\d+)?\s*\)",
        fortran_format.strip(),
    )
    if match is None:
        raise ValueError(f"Unsupported Harwell-Boeing format {fortran_format!r}.")
    repeat = int(match.group(1) or "1")
    code = match.group(2).upper()
    width = int(match.group(3))
    values = []

    for line in lines:
        for index in range(repeat):
            if len(values) == count:
                return values
            token = line[index * width : (index + 1) * width].strip()
            if not token:
                continue
            if converter is float and code == "D":
                token = token.replace("D", "E").replace("d", "e")
            values.append(converter(token))

    if len(values) != count:
        raise ValueError(
            f"Harwell-Boeing data ended after {len(values)} values; expected {count}."
        )
    return values
