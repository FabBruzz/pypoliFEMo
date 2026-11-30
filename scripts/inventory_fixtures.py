"""Write a deterministic inventory of publication-relevant fixture files.

Run from ``pythonport``::

    python scripts/inventory_fixtures.py

The generated JSON records every matching artifact, size, SHA-256 digest, and
fixture set.  It deliberately does not infer a licence or redistribution right:
those fields are maintained in ``docs/fixture-provenance.md`` and must be
affirmatively verified before a release.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs" / "fixture-inventory.json"
EXTENSIONS = {
    ".asv", ".bdf", ".cdb", ".csv", ".dsp", ".emat", ".esav", ".f06",
    ".full", ".geo", ".html", ".inp", ".json", ".ldhi", ".mapping",
    ".mat", ".matrix", ".mlv", ".mode", ".msh", ".mntr", ".npz", ".pch",
    ".pvd", ".png", ".rdb", ".rst", ".rstp", ".stat", ".vtu",
}
IGNORED_PARTS = {
    ".git",
    ".pytest-campbell-20260908",
    ".pytest-tmp",
    ".test-tmp-analysis",
}


def _fixture_set(path: Path) -> str:
    parts = path.relative_to(ROOT).parts
    if parts[:2] == ("tests", "data"):
        return "parser-and-connection-test-fixtures"
    if parts[:2] == ("examples", "gmsh"):
        return "gmsh-source-meshes"
    if parts[:2] == ("examples", "nastran"):
        return "nastran-nelson-decks"
    if parts[:3] == ("examples", "analysis", "generated_visuals"):
        return "generated-analysis-visuals"
    if parts[:3] == ("examples", "ansys", "results"):
        return "ansys-and-pypolifemo-result-artifacts"
    if parts[:2] == ("examples", "ansys"):
        return "ansys-and-hypermesh-input-output"
    return "other"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    entries = []
    for path in sorted(ROOT.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        if any(part in IGNORED_PARTS for part in path.relative_to(ROOT).parts):
            continue
        entries.append(
            {
                "path": path.relative_to(ROOT).as_posix(),
                "fixture_set": _fixture_set(path),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    OUTPUT.write_text(
        json.dumps({"schema_version": 1, "fixtures": entries}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(entries)} fixture records to {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
