"""
processing/segmentation.py
--------------------------
Threshold-based tissue segmentation — mirrors 3D Slicer's Segment Editor.

Classifies each voxel into a tissue category based on its Hounsfield Unit
value, then optionally cleans the mask using morphological operations for
a production-quality result at scale.
"""

import numpy as np
from skimage import morphology
from config import TISSUE_SEGMENTS


def segment_tissues(slice_hu: np.ndarray) -> np.ndarray:
    """
    Classify each pixel of a 2D HU slice into a tissue category.

    Args:
        slice_hu: 2D np.ndarray of Hounsfield Unit values.

    Returns:
        np.ndarray: RGB image (H, W, 3), float32, values in [0, 1].
                    Each tissue class has a distinct color per config.TISSUE_SEGMENTS.
    """
    seg = np.zeros((*slice_hu.shape, 3), dtype=np.float32)

    for name, (lo, hi, hex_color) in TISSUE_SEGMENTS.items():
        mask = (slice_hu >= lo) & (slice_hu < hi)
        rgb  = _hex_to_rgb(hex_color)
        seg[mask] = rgb

    return seg


def segment_lung(slice_hu: np.ndarray, min_size: int = 100) -> np.ndarray:
    """
    Isolate the lung region using HU thresholding + morphological cleanup.

    Replicates 3D Slicer's "Threshold" → "Island removal" workflow.

    Args:
        slice_hu: 2D HU slice.
        min_size: Minimum connected component size (voxels) to keep.

    Returns:
        np.ndarray: Boolean mask (H, W), True = lung voxel.
    """
    mask = (slice_hu >= -700) & (slice_hu <= -100)
    mask = morphology.remove_small_objects(mask, max_size=min_size)
    mask = morphology.closing(mask, morphology.disk(2))
    return mask


def segment_bone(slice_hu: np.ndarray) -> np.ndarray:
    """
    Isolate bone using HU thresholding (>= 400 HU).

    Args:
        slice_hu: 2D HU slice.

    Returns:
        np.ndarray: Boolean mask (H, W), True = bone voxel.
    """
    return slice_hu >= 400


def compute_tissue_volumes(volume: np.ndarray) -> dict:
    """
    Compute voxel counts and percentage for each tissue class across a full volume.

    Designed to scale — iterates slice by slice to minimize peak memory usage.

    Args:
        volume: 3D np.ndarray (slices, H, W) in Hounsfield Units.

    Returns:
        dict: {tissue_name: {"voxels": int, "pct": float}}
    """
    counts = {name: 0 for name in TISSUE_SEGMENTS}
    total  = 0

    for sl in volume:
        for name, (lo, hi, _) in TISSUE_SEGMENTS.items():
            counts[name] += int(((sl >= lo) & (sl < hi)).sum())
        total += sl.size

    return {
        name: {
            "voxels": counts[name],
            "pct":    round(counts[name] / total * 100, 2),
        }
        for name in TISSUE_SEGMENTS
    }


# ── Internal helper ───────────────────────────────────────────────────────────
def _hex_to_rgb(hex_color: str) -> np.ndarray:
    """Convert '#rrggbb' to normalized [r, g, b] float32 array."""
    h = hex_color.lstrip("#")
    return np.array([int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4)], dtype=np.float32)
