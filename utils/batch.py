"""
utils/batch.py
--------------
Large-scale batch processing for multiple CT volumes.

Uses concurrent.futures.ProcessPoolExecutor for CPU-bound parallelism,
processing volumes in configurable batches to avoid OOM on large datasets.

Usage:
    from utils.batch import run_batch
    run_batch(n_volumes=100)
"""

import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from config import BATCH_SIZE, MAX_WORKERS, OUTPUT_DIR
from data.generator import volume_generator
from processing.segmentation import compute_tissue_volumes
from processing.reconstruction import volume_summary
from utils.io import log, export_tissue_csv, export_summary_csv


def _process_single_volume(args: tuple) -> dict:
    """
    Worker function — runs in a subprocess.
    Processes one volume and returns its stats (no plots, pure analysis).

    Args:
        args: (volume_id, volume_np_array)

    Returns:
        dict with volume_id, tissue_volumes, summary
    """
    volume_id, volume = args
    tissues = compute_tissue_volumes(volume)
    summary = volume_summary(volume)
    summary["volume_id"] = volume_id
    return {"volume_id": volume_id, "tissues": tissues, "summary": summary}


def run_batch(n_volumes: int = 10) -> None:
    """
    Process n_volumes CT volumes in parallel batches.

    Results are written to CSV incrementally — safe to interrupt and resume
    (re-run will overwrite, not corrupt, the output files).

    Args:
        n_volumes: Total number of volumes to process.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    log(f"Starting batch: {n_volumes} volumes, batch_size={BATCH_SIZE}, workers={MAX_WORKERS}")

    summaries     = []
    volumes_done  = 0
    gen           = volume_generator(n_volumes)

    while volumes_done < n_volumes:
        # Pull one batch from the generator
        batch = []
        for _ in range(BATCH_SIZE):
            try:
                batch.append(next(gen))
            except StopIteration:
                break
        if not batch:
            break

        log(f"Processing batch [{volumes_done + 1}–{volumes_done + len(batch)}] ...")

        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = {executor.submit(_process_single_volume, item): item[0]
                       for item in batch}
            for future in as_completed(futures):
                result = future.result()
                vid    = result["volume_id"]

                # Append tissue CSV immediately (safe for large runs)
                export_tissue_csv(
                    result["tissues"], vid,
                    append=(vid > 0)    # overwrite only on first volume
                )
                summaries.append(result["summary"])
                log(f"  Volume {vid:04d} done")

        volumes_done += len(batch)

    export_summary_csv(summaries)
    log(f"Batch complete. {volumes_done} volumes processed → {OUTPUT_DIR}/")


if __name__ == "__main__":
    run_batch(n_volumes=10)
