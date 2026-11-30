"""Derived scalar output fields for linear structural results."""

from __future__ import annotations

import numpy as np


def von_mises(stress: np.ndarray) -> np.ndarray:
    """Return von Mises stress from Voigt stress ``xx, yy, zz, xy, yz, xz``."""
    s = np.asarray(stress)
    xx, yy, zz, xy, yz, xz = np.moveaxis(s, -1, 0)
    return np.sqrt(
        0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
        + 3 * (xy**2 + yz**2 + xz**2)
    )


def hydrostatic_stress(stress: np.ndarray) -> np.ndarray:
    return np.asarray(stress)[..., :3].mean(axis=-1)


def principal_stresses(stress: np.ndarray) -> np.ndarray:
    s = np.asarray(stress)
    tensor = np.zeros(s.shape[:-1] + (3, 3), dtype=s.dtype)
    tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2] = (
        s[..., 0],
        s[..., 1],
        s[..., 2],
    )
    tensor[..., 0, 1] = tensor[..., 1, 0] = s[..., 3]
    tensor[..., 1, 2] = tensor[..., 2, 1] = s[..., 4]
    tensor[..., 0, 2] = tensor[..., 2, 0] = s[..., 5]
    return np.linalg.eigvalsh(tensor)


def total_strain_energy(stiffness, displacement: np.ndarray) -> float:
    u = np.asarray(displacement)
    return float(np.real(0.5 * u.conj() @ (stiffness @ u)))


def strain_energy_density(strain: np.ndarray, stress: np.ndarray) -> np.ndarray:
    """Return elastic strain-energy density from matching engineering-Voigt fields."""
    strain = np.asarray(strain)
    stress = np.asarray(stress)
    if strain.shape != stress.shape or strain.shape[-1] != 6:
        raise ValueError(
            "strain and stress must have matching trailing Voigt dimension 6."
        )
    return 0.5 * np.sum(strain * stress, axis=-1)
