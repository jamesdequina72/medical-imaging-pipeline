"""
utils/io.py
-----------
File I/O, logging, and CSV export utilities.

Designed for scale:
  - export_tissue_csv()  writes results for one volume at a time (append mode)
    so large batch jobs don't accumulate everything in memory before writing.
  - log() provides simple timestamped console logging without a heavy
    logging framework dependency.
"""

import os
import csv
import datetime
from config import OUTPUT_DIR


def log(message: str, level: str = "INFO") -> None:
    """
    Lightweight timestamped logger.

    Args:
        message: Text to print.
        level:   Log level label ("INFO", "WARN", "ERROR").
    """
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    prefix = {"INFO": "ℹ️ ", "WARN": "⚠️ ", "ERROR": "❌"}.get(level, "")
    print(f"[{ts}] {prefix} {message}")


def export_tissue_csv(
    tissue_volumes: dict,
    volume_id: int | str,
    path: str = None,
    append: bool = False,
) -> str:
    """
    Write tissue segmentation results to CSV.

    Supports append mode for large-scale batch jobs — each volume's results
    are written immediately so the process can resume if interrupted.

    Args:
        tissue_volumes: Output of processing.segmentation.compute_tissue_volumes()
        volume_id:      Identifier for this volume (int index or string name).
        path:           Output CSV path. Defaults to outputs/tissue_results.csv.
        append:         If True, appends to existing file (batch mode).

    Returns:
        str: Path to the written CSV file.
    """
    if path is None:
        path = os.path.join(OUTPUT_DIR, "tissue_results.csv")

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    fieldnames = ["volume_id", "tissue", "voxels", "pct"]
    mode = "a" if append else "w"
    write_header = not append or not os.path.exists(path)

    with open(path, mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        for tissue, stats in tissue_volumes.items():
            writer.writerow({
                "volume_id": volume_id,
                "tissue":    tissue,
                "voxels":    stats["voxels"],
                "pct":       stats["pct"],
            })

    return path


def export_summary_csv(summaries: list[dict], path: str = None) -> str:
    """
    Write per-volume HU summary statistics to CSV.

    Args:
        summaries: List of dicts from processing.reconstruction.volume_summary(),
                   each optionally augmented with a "volume_id" key.
        path:      Output path. Defaults to outputs/volume_summaries.csv.

    Returns:
        str: Path to the written CSV file.
    """
    if path is None:
        path = os.path.join(OUTPUT_DIR, "volume_summaries.csv")

    if not summaries:
        log("No summaries to write.", level="WARN")
        return path

    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    fieldnames = list(summaries[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summaries)

    log(f"Summary CSV → {path}")
    return path
