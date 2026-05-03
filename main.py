"""
main.py
-------
Medical Imaging Analysis Pipeline — Entrypoint

Author: James Dequina
GitHub: github.com/Jamesdequina72

Run single-volume analysis + visualization:
    python main.py

Run large-scale batch processing (10 volumes):
    python main.py --batch

Run batch with custom volume count:
    python main.py --batch --n 50
"""

import argparse
import sys

from data.generator import generate_ct_volume
from processing.segmentation import compute_tissue_volumes
from processing.reconstruction import volume_summary
from visualization.plots import (
    plot_window_presets,
    plot_segmentation,
    plot_slice_viewer,
    plot_tissue_analysis,
    plot_3d_reconstruction,
)
from utils.io import log, export_tissue_csv, export_summary_csv
from utils.batch import run_batch


def run_single() -> None:
    """Full single-volume pipeline: generate → analyze → visualize → export."""
    log("Generating synthetic CT volume...")
    volume = generate_ct_volume()

    # ── Analysis ──────────────────────────────────────────────────────────────
    summary  = volume_summary(volume)
    tissues  = compute_tissue_volumes(volume)

    log("Volume Summary")
    print("─" * 42)
    print(f"  Shape        : {summary['shape']}")
    print(f"  Total voxels : {summary['total_voxels']:,}")
    print(f"  HU range     : {summary['hu_min']:.0f} → {summary['hu_max']:.0f}")
    print(f"  Mean HU      : {summary['hu_mean']:.1f}")
    print("─" * 42)
    for name, stats in tissues.items():
        print(f"  {name:<20} {stats['pct']:>5.1f}%")
    print("─" * 42)

    # ── Visualizations ────────────────────────────────────────────────────────
    log("Rendering visualizations...")
    plot_window_presets(volume)
    plot_segmentation(volume)
    plot_slice_viewer(volume)
    plot_tissue_analysis(tissues, volume)
    plot_3d_reconstruction(volume)

    # ── Export ────────────────────────────────────────────────────────────────
    log("Exporting CSV...")
    export_tissue_csv(tissues, volume_id=0)
    export_summary_csv([{**summary, "volume_id": 0}])

    log("Done! Check the outputs/ folder.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Medical Imaging Analysis Pipeline — James Dequina"
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Run large-scale batch processing instead of single-volume mode."
    )
    parser.add_argument(
        "--n", type=int, default=10,
        help="Number of volumes for batch mode (default: 10)."
    )
    args = parser.parse_args()

    print("=" * 50)
    print("  🏥 Medical Imaging Analysis Pipeline")
    print("     github.com/Jamesdequina72 | James Dequina")
    print("=" * 50 + "\n")

    if args.batch:
        log(f"Batch mode: {args.n} volumes")
        run_batch(n_volumes=args.n)
    else:
        run_single()


if __name__ == "__main__":
    main()
