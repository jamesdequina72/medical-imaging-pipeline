"""
visualization/plots.py
----------------------
All plotting and visualization functions for the medical imaging pipeline.

Each function saves a figure to the outputs/ directory and returns the path.
Styling matches a dark, clinical aesthetic — consistent with 3D Slicer's UI.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import (
    OUTPUT_DIR, FIGURE_DPI, FIGURE_BG, ACCENT_COLOR,
    HU_WINDOWS, TISSUE_SEGMENTS
)
from processing.windowing import apply_window
from processing.segmentation import segment_tissues, segment_lung
from processing.reconstruction import max_intensity_projection

os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor=FIGURE_BG)
    plt.close(fig)
    print(f"  ✅ {path}")
    return path


def plot_window_presets(volume: np.ndarray) -> str:
    """
    Render the four standard HU window presets for the middle axial slice.
    Equivalent to switching window presets in 3D Slicer's slice viewer.
    """
    mid = len(volume) // 2
    sl  = volume[mid]

    fig, axes = plt.subplots(2, 2, figsize=(10, 10), facecolor=FIGURE_BG)
    fig.suptitle("CT Window Presets  (3D Slicer Equivalent)",
                 color="white", fontsize=14, fontfamily="monospace", y=0.98)

    for ax, window_name in zip(axes.flat, HU_WINDOWS):
        windowed = apply_window(np.array([sl]), window_name)[0]
        ax.imshow(windowed, cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"{window_name} Window", color=ACCENT_COLOR,
                     fontsize=11, fontfamily="monospace")
        ax.axis("off")
        ax.set_facecolor(FIGURE_BG)

    plt.tight_layout()
    return _save(fig, "01_window_presets.png")


def plot_segmentation(volume: np.ndarray) -> str:
    """
    Show the full tissue segmentation pipeline for the middle axial slice:
    Raw HU → Lung mask → Full tissue classification.
    """
    mid = len(volume) // 2
    sl  = volume[mid]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=FIGURE_BG)
    fig.suptitle("Tissue Segmentation Pipeline",
                 color="white", fontsize=13, fontfamily="monospace")

    axes[0].imshow(sl, cmap="gray", vmin=-1000, vmax=1000)
    axes[0].set_title("Raw HU Slice", color=ACCENT_COLOR, fontfamily="monospace")
    axes[0].axis("off")

    lung_mask = segment_lung(sl)
    axes[1].imshow(sl, cmap="gray", vmin=-1000, vmax=1000)
    axes[1].imshow(lung_mask, cmap="Blues", alpha=0.6)
    axes[1].set_title("Lung Segmentation", color=ACCENT_COLOR, fontfamily="monospace")
    axes[1].axis("off")

    seg = segment_tissues(sl)
    axes[2].imshow(seg)
    axes[2].set_title("Tissue Classification", color=ACCENT_COLOR, fontfamily="monospace")
    axes[2].axis("off")

    patches = [
        mpatches.Patch(
            color=[int(c[1:3], 16)/255, int(c[3:5], 16)/255, int(c[5:7], 16)/255],
            label=name
        )
        for name, (_, _, c) in TISSUE_SEGMENTS.items()
    ]
    axes[2].legend(handles=patches, loc="lower right", fontsize=8,
                   facecolor="#1a1a2e", labelcolor="white", framealpha=0.8)

    for ax in axes:
        ax.set_facecolor(FIGURE_BG)

    plt.tight_layout()
    return _save(fig, "02_segmentation.png")


def plot_slice_viewer(volume: np.ndarray, window: str = "Lung") -> str:
    """
    Multi-slice axial viewer across 9 evenly spaced slices.
    Equivalent to 3D Slicer's slice panel with scroll.
    """
    indices = np.linspace(4, len(volume) - 5, 9, dtype=int)
    windowed_vol = apply_window(volume, window)

    fig, axes = plt.subplots(3, 3, figsize=(12, 12), facecolor=FIGURE_BG)
    fig.suptitle(f"Multi-Slice Viewer  —  Axial Plane  [{window} Window]",
                 color="white", fontsize=13, fontfamily="monospace", y=0.98)

    for ax, idx in zip(axes.flat, indices):
        ax.imshow(windowed_vol[idx], cmap="gray")
        ax.set_title(f"Slice {idx:02d}", color=ACCENT_COLOR,
                     fontsize=9, fontfamily="monospace")
        ax.axis("off")
        ax.set_facecolor(FIGURE_BG)

    plt.tight_layout()
    return _save(fig, "03_slice_viewer.png")


def plot_tissue_analysis(tissue_volumes: dict, volume: np.ndarray) -> str:
    """
    Quantitative tissue analysis: bar chart of tissue composition + HU histogram.

    Args:
        tissue_volumes: Output of processing.segmentation.compute_tissue_volumes()
        volume:         Raw HU volume (for histogram).
    """
    labels = list(tissue_volumes.keys())
    values = [tissue_volumes[n]["pct"] for n in labels]
    colors = [c for _, (_, _, c) in TISSUE_SEGMENTS.items()]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6), facecolor=FIGURE_BG)
    fig.suptitle("Quantitative Tissue Volume Analysis",
                 color="white", fontsize=13, fontfamily="monospace")

    bars = ax1.barh(labels, values, color=colors, edgecolor=FIGURE_BG, height=0.6)
    ax1.set_xlabel("Volume %", color="white")
    ax1.set_facecolor("#13161d")
    ax1.tick_params(colors="white")
    ax1.spines[:].set_color("#1e2330")
    for bar, val in zip(bars, values):
        ax1.text(val + 0.3, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", color="white", fontsize=9)
    ax1.set_title("Tissue Composition", color=ACCENT_COLOR, fontfamily="monospace")

    flat = volume.flatten()
    flat = flat[flat > -950]
    ax2.hist(flat, bins=120, color=ACCENT_COLOR, alpha=0.8, edgecolor="none")
    for name, (lo, hi, c) in TISSUE_SEGMENTS.items():
        ax2.axvspan(lo, hi, alpha=0.15, color=c, label=name)
    ax2.set_xlabel("Hounsfield Units (HU)", color="white")
    ax2.set_ylabel("Voxel Count", color="white")
    ax2.set_facecolor("#13161d")
    ax2.tick_params(colors="white")
    ax2.spines[:].set_color("#1e2330")
    ax2.legend(fontsize=8, facecolor="#1a1a2e", labelcolor="white", framealpha=0.8)
    ax2.set_title("HU Distribution", color=ACCENT_COLOR, fontfamily="monospace")

    plt.tight_layout()
    return _save(fig, "04_tissue_analysis.png")


def plot_3d_reconstruction(volume: np.ndarray) -> str:
    """
    Maximum Intensity Projection across Axial, Coronal, and Sagittal planes.
    Equivalent to 3D Slicer's volume rendering (MIP mode).
    """
    projections = max_intensity_projection(volume)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor=FIGURE_BG)
    fig.suptitle("Maximum Intensity Projection  —  3D Volume Reconstruction",
                 color="white", fontsize=13, fontfamily="monospace")

    for ax, (plane, mip) in zip(axes, projections.items()):
        clipped = np.clip(mip, -600, 800)
        ax.imshow(clipped, cmap="bone")
        ax.set_title(plane, color=ACCENT_COLOR, fontfamily="monospace")
        ax.axis("off")
        ax.set_facecolor(FIGURE_BG)

    plt.tight_layout()
    return _save(fig, "05_3d_reconstruction.png")
