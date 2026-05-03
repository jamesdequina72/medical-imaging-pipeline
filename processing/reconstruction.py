"""
processing/reconstruction.py
-----------------------------
3D volume reconstruction methods — replicating 3D Slicer's volume rendering.

Supports:
  - Maximum Intensity Projection (MIP): highlights brightest structures
  - Average Intensity Projection (AIP): useful for soft tissue context
  - Minimum Intensity Projection (MinIP): highlights low-density structures (lungs)

All projections are computed along all three standard anatomical planes:
  Axial (top-down), Coronal (front-back), Sagittal (left-right).
"""

import numpy as np


PLANES = ("Axial", "Coronal", "Sagittal")   # axes 0, 1, 2


def max_intensity_projection(volume: np.ndarray) -> dict:
    """
    Maximum Intensity Projection (MIP) along all three anatomical planes.

    Best for: bone, vessels, high-contrast structures.

    Args:
        volume: 3D np.ndarray (slices, H, W) in Hounsfield Units.

    Returns:
        dict: {"Axial": 2D array, "Coronal": 2D array, "Sagittal": 2D array}
    """
    return {plane: np.max(volume, axis=i) for i, plane in enumerate(PLANES)}


def average_intensity_projection(volume: np.ndarray) -> dict:
    """
    Average Intensity Projection (AIP) along all three anatomical planes.

    Best for: soft tissue overview, noise reduction.

    Args:
        volume: 3D np.ndarray (slices, H, W) in Hounsfield Units.

    Returns:
        dict: {"Axial": 2D array, "Coronal": 2D array, "Sagittal": 2D array}
    """
    return {plane: np.mean(volume, axis=i) for i, plane in enumerate(PLANES)}


def min_intensity_projection(volume: np.ndarray) -> dict:
    """
    Minimum Intensity Projection (MinIP) along all three anatomical planes.

    Best for: airways, lung parenchyma.

    Args:
        volume: 3D np.ndarray (slices, H, W) in Hounsfield Units.

    Returns:
        dict: {"Axial": 2D array, "Coronal": 2D array, "Sagittal": 2D array}
    """
    return {plane: np.min(volume, axis=i) for i, plane in enumerate(PLANES)}


def volume_summary(volume: np.ndarray) -> dict:
    """
    Compute global HU statistics for a volume.

    Args:
        volume: 3D np.ndarray in Hounsfield Units.

    Returns:
        dict with shape, voxel count, HU range, mean, std.
    """
    flat = volume.flatten()
    return {
        "shape":       volume.shape,
        "total_voxels": int(flat.size),
        "hu_min":      float(flat.min()),
        "hu_max":      float(flat.max()),
        "hu_mean":     float(flat.mean()),
        "hu_std":      float(flat.std()),
    }
