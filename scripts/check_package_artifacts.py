"""Check wheel and source-distribution contents before a release."""

from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path


REQUIRED_SDIST_SUFFIXES = (
    "LICENSE",
    "README.md",
    "pyproject.toml",
    "pypolifemo/__init__.py",
    "pypolifemo/assembly.py",
)
REQUIRED_WHEEL_SUFFIXES = (
    "pypolifemo/__init__.py",
    "pypolifemo/assembly.py",
)
FORBIDDEN_PARTS = (
    "/.matplotlib-cache/",
    "/.pytest-",
    "/.pytest_cache/",
    "/.ruff_cache/",
    "/.test-tmp-",
    "/artifacts/",
    "/examples/analysis/results/",
)


def _check_names(
    names: list[str], artifact: Path, required_suffixes: tuple[str, ...]
) -> list[str]:
    normalized = [name.replace("\\", "/") for name in names]
    failures = [
        f"{artifact.name}: missing {suffix}"
        for suffix in required_suffixes
        if not any(name.endswith(suffix) for name in normalized)
    ]
    failures.extend(
        f"{artifact.name}: forbidden release content {name}"
        for name in normalized
        if any(part in f"/{name}" for part in FORBIDDEN_PARTS)
    )
    return failures


def check_artifact(artifact: Path) -> list[str]:
    """Return content-policy failures for one wheel or source distribution."""
    if artifact.suffix == ".whl":
        with zipfile.ZipFile(artifact) as archive:
            return _check_names(archive.namelist(), artifact, REQUIRED_WHEEL_SUFFIXES)
    if artifact.name.endswith(".tar.gz"):
        with tarfile.open(artifact) as archive:
            return _check_names(
                archive.getnames(), artifact, REQUIRED_SDIST_SUFFIXES
            )
    return [f"Unsupported artifact: {artifact.name}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist_dir", type=Path, nargs="?", default=Path("dist"))
    args = parser.parse_args()
    artifacts = sorted((*args.dist_dir.glob("*.whl"), *args.dist_dir.glob("*.tar.gz")))
    if len(artifacts) < 2:
        raise SystemExit("Expected both a wheel and source distribution in dist_dir.")

    failures = [failure for artifact in artifacts for failure in check_artifact(artifact)]
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Package contents verified: {', '.join(artifact.name for artifact in artifacts)}")


if __name__ == "__main__":
    main()
