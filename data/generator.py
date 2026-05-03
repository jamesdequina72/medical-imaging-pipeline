"""
data/generator.py
-----------------
CT volume generation and DICOM loading.

For synthetic data:   generate_ct_volume()
For real DICOM data:  load_dicom_series(directory)

Designed to scale — volumes are generated/loaded one at a time and
can be fed into a batch processor without holding everything in memory.
"""

import os
import numpy as np
from skimage.draw import ellipse, disk
from config import VOLUME_SLICES, VOLUME_SIZE, RANDOM_SEED


def generate_ct_volume(
    slices: int = VOLUME_SLICES,
    size: int = VOLUME_SIZE,
    seed: int = RANDOM_SEED,
) -> np.ndarray:
    """
    Generate a realistic synthetic CT chest volume in Hounsfield Units (HU).

    Simulates:
      - Torso outline (soft tissue ~50 HU)
      - Bilateral lungs (~-600 HU)
      - Spine / ribs (bone ~600–700 HU)
      - Heart / mediastinum (~55 HU)
      - Realistic Gaussian noise per slice

    Returns:
        np.ndarray: shape (slices, size, size), dtype float32
    """
    rng = np.random.default_rng(seed)
    volume = np.full((slices, size, size), -1000.0, dtype=np.float32)
    cx, cy = size // 2, size // 2

    for i in range(slices):
        # Body outline
        rr, cc = ellipse(cx, cy, int(size * 0.38), int(size * 0.30))
        volume[i, rr, cc] = rng.normal(50, 10, len(rr))

        # Spine
        rr, cc = disk((cx + int(size * 0.18), cy), int(size * 0.04))
        volume[i, rr, cc] = rng.normal(700, 50, len(rr))

        # Left lung
        rr, cc = ellipse(cx - int(size * 0.10), cy - int(size * 0.12),
                         int(size * 0.16), int(size * 0.10))
        volume[i, rr, cc] = rng.normal(-600, 80, len(rr))

        # Right lung
        rr, cc = ellipse(cx - int(size * 0.10), cy + int(size * 0.12),
                         int(size * 0.16), int(size * 0.10))
        volume[i, rr, cc] = rng.normal(-600, 80, len(rr))

        # Heart / mediastinum
        rr, cc = ellipse(cx - int(size * 0.05), cy, int(size * 0.09), int(size * 0.07))
        volume[i, rr, cc] = rng.normal(55, 15, len(rr))

        # Ribs (bilateral)
        for side in [-1, 1]:
            for rib in range(4):
                rx = int(cx - size * 0.08 + rib * size * 0.02)
                ry = int(cy + side * size * 0.22)
                rr, cc = disk((rx, ry), int(size * 0.02))
                volume[i, rr, cc] = rng.normal(600, 40, len(rr))

        # CT noise
        noise_mask = volume[i] > -900
        volume[i][noise_mask] += rng.normal(0, 8, noise_mask.sum())

    return volume


def load_dicom_series(directory: str) -> np.ndarray:
    """
    Load a real DICOM series from disk into a numpy volume (HU).

    Requires: pydicom

    Args:
        directory: Path to folder containing .dcm files.

    Returns:
        np.ndarray: shape (slices, H, W), dtype float32, in Hounsfield Units.

    Raises:
        ImportError: if pydicom is not installed.
        FileNotFoundError: if directory doesn't exist or has no DICOM files.
    """
    try:
        import pydicom
    except ImportError:
        raise ImportError("pydicom is required for DICOM loading: pip install pydicom")

    if not os.path.isdir(directory):
        raise FileNotFoundError(f"DICOM directory not found: {directory}")

    files = [
        os.path.join(directory, f)
        for f in os.listdir(directory)
        if f.endswith(".dcm")
    ]
    if not files:
        raise FileNotFoundError(f"No .dcm files found in: {directory}")

    slices = [pydicom.dcmread(f) for f in files]

    # Sort by slice position
    slices.sort(key=lambda s: float(s.ImagePositionPatient[2]))

    volume = np.stack([
        s.pixel_array.astype(np.float32) * float(s.RescaleSlope) + float(s.RescaleIntercept)
        for s in slices
    ])

    return volume


def volume_generator(n_volumes: int, slices: int = VOLUME_SLICES, size: int = VOLUME_SIZE):
    """
    Generator that yields synthetic volumes one at a time.
    Use this for large-scale batch processing to avoid loading
    everything into memory simultaneously.

    Args:
        n_volumes: Total number of volumes to generate.
        slices:    Slices per volume.
        size:      Spatial resolution.

    Yields:
        Tuple[int, np.ndarray]: (index, volume)
    """
    for i in range(n_volumes):
        yield i, generate_ct_volume(slices=slices, size=size, seed=RANDOM_SEED + i)
