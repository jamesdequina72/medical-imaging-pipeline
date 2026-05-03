"""
processing/windowing.py
-----------------------
Hounsfield Unit (HU) windowing — identical to 3D Slicer's window/level presets.

Windowing clips and normalizes a raw HU volume to [0, 1] for a given
tissue window (Lung, Soft Tissue, Bone, Brain), making structures visible
that would otherwise be washed out in a full-range display.
"""

import numpy as np
from config import HU_WINDOWS


def apply_window(volume: np.ndarray, window_name: str) -> np.ndarray:
    """
    Apply a named HU window to a volume or single slice.

    Args:
        volume:      np.ndarray of any shape, values in Hounsfield Units.
        window_name: One of the keys in config.HU_WINDOWS
                     ("Lung", "Soft Tissue", "Bone", "Brain").

    Returns:
        np.ndarray: Same shape as input, values clipped and normalized to [0, 1].

    Raises:
        KeyError: if window_name is not found in HU_WINDOWS.
    """
    if window_name not in HU_WINDOWS:
        raise KeyError(
            f"Unknown window '{window_name}'. "
            f"Available: {list(HU_WINDOWS.keys())}"
        )

    center, width = HU_WINDOWS[window_name]
    low  = center - width / 2
    high = center + width / 2

    windowed = np.clip(volume, low, high)
    windowed = (windowed - low) / (high - low)
    return windowed.astype(np.float32)


def apply_custom_window(volume: np.ndarray, center: float, width: float) -> np.ndarray:
    """
    Apply a custom HU window by specifying center and width directly.

    Useful for tuning beyond the standard presets, e.g. when reviewing
    pathological tissue with unusual HU values.

    Args:
        volume:  np.ndarray in Hounsfield Units.
        center:  Window center (HU).
        width:   Window width (HU).

    Returns:
        np.ndarray: Normalized [0, 1] float32 array.
    """
    low  = center - width / 2
    high = center + width / 2
    windowed = np.clip(volume, low, high)
    return ((windowed - low) / (high - low)).astype(np.float32)


def window_statistics(volume: np.ndarray, window_name: str) -> dict:
    """
    Return descriptive statistics for a windowed volume.

    Args:
        volume:      Raw HU volume.
        window_name: Window preset name.

    Returns:
        dict with keys: window, center, width, mean, std, min, max
    """
    center, width = HU_WINDOWS[window_name]
    windowed = apply_window(volume, window_name)
    return {
        "window": window_name,
        "hu_center": center,
        "hu_width": width,
        "mean": float(windowed.mean()),
        "std":  float(windowed.std()),
        "min":  float(windowed.min()),
        "max":  float(windowed.max()),
    }
