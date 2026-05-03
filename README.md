# 🏥 Medical Imaging Analysis Pipeline

A production-structured Python pipeline replicating core **3D Slicer** workflows — HU windowing, threshold-based tissue segmentation, multi-slice viewing, and 3D volume reconstruction via Maximum Intensity Projection (MIP).

Built as part of applied ML research involving 100,000+ clinical records at Rutgers University. Designed to scale from single-volume analysis to large parallel batch jobs.

![Python](https://img.shields.io/badge/Python-3.8+-blue) ![License](https://img.shields.io/badge/License-MIT-green)

---

## Project Structure

```
medical-imaging-pipeline/
├── config.py                  # Central settings (windows, thresholds, paths)
├── main.py                    # Entrypoint — single volume or batch mode
├── data/
│   └── generator.py           # Synthetic CT generation + real DICOM loader
├── processing/
│   ├── windowing.py           # HU windowing (Lung, Bone, Soft Tissue, Brain)
│   ├── segmentation.py        # Tissue segmentation + quantitative analysis
│   └── reconstruction.py      # MIP / AIP / MinIP 3D reconstruction
├── visualization/
│   └── plots.py               # All figure rendering (5 output plots)
├── utils/
│   ├── io.py                  # CSV export + timestamped logging
│   └── batch.py               # Parallel batch processor (ProcessPoolExecutor)
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/Jamesdequina72/medical-imaging-pipeline.git
cd medical-imaging-pipeline
pip install -r requirements.txt

# Single volume (generates all 5 visualizations)
python main.py

# Batch mode — process 50 volumes in parallel
python main.py --batch --n 50
```

---

## Outputs

| # | File | Description |
|---|------|-------------|
| 1 | `outputs/01_window_presets.png` | Lung / Soft Tissue / Bone / Brain HU windows |
| 2 | `outputs/02_segmentation.png` | Raw → lung mask → full tissue classification |
| 3 | `outputs/03_slice_viewer.png` | 9-slice axial viewer |
| 4 | `outputs/04_tissue_analysis.png` | Volume % bar chart + HU histogram |
| 5 | `outputs/05_3d_reconstruction.png` | Axial / Coronal / Sagittal MIP |
| 6 | `outputs/tissue_results.csv` | Per-tissue voxel counts + percentages |
| 7 | `outputs/volume_summaries.csv` | Per-volume HU statistics |

---

## Scale & Architecture

The pipeline is designed to handle large datasets without memory issues:

- **Batch processing** via `utils/batch.py` — splits N volumes into configurable chunks
- **Parallel execution** using `ProcessPoolExecutor` (tune `MAX_WORKERS` in `config.py`)
- **Streaming CSV writes** — results are written per-volume in append mode, safe to interrupt
- **Generator-based data loading** — volumes yielded one at a time, never all in memory

```python
# config.py
BATCH_SIZE  = 8    # volumes per batch
MAX_WORKERS = 4    # parallel CPU workers
```

---

## Loading Real DICOM Data

```python
from data.generator import load_dicom_series

volume = load_dicom_series("path/to/dicom/series/")
# Returns float32 numpy array in Hounsfield Units
# Pass into any processing or visualization function
```

---

## Hounsfield Unit Reference

| Tissue | HU Range |
|--------|----------|
| Air | -1000 to -500 |
| Lung | -500 to -100 |
| Fat | -100 to 0 |
| Soft Tissue | 0 to 150 |
| Bone | 400 to 1000 |

---

## Author

**James Dequina** · [linkedin.com/in/james-dequina](https://linkedin.com/in/james-dequina) · [github.com/Jamesdequina72](https://github.com/Jamesdequina72)

Data Science Research Assistant @ Rutgers University | CS '26
