"""
config.py
---------
Central configuration for the medical imaging pipeline.
Modify these values to change pipeline behavior without touching core logic.
"""

# ── Volume settings ───────────────────────────────────────────────────────────
VOLUME_SLICES   = 32       # Number of axial slices per volume
VOLUME_SIZE     = 256      # Height & width of each slice (pixels)
RANDOM_SEED     = 42

# ── Large-scale batch settings ────────────────────────────────────────────────
BATCH_SIZE      = 8        # Volumes processed per batch (tune to available RAM)
MAX_WORKERS     = 4        # Parallel workers for batch processing

# ── HU window presets (center, width) — matches 3D Slicer defaults ───────────
HU_WINDOWS = {
    "Lung":        (-600, 1500),
    "Soft Tissue": (  40,  400),
    "Bone":        ( 400, 1800),
    "Brain":       (  40,   80),
}

# ── Tissue segmentation thresholds (HU low, HU high, hex color) ──────────────
TISSUE_SEGMENTS = {
    "Air / Background": (-1000, -500, "#1a1a2e"),
    "Lung":             ( -500, -100, "#4fc3f7"),
    "Fat":              ( -100,    0, "#ffe082"),
    "Soft Tissue":      (    0,  150, "#ef9a9a"),
    "Bone":             (  400, 1000, "#f5f5f5"),
}

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_DIR      = "outputs"
FIGURE_DPI      = 150
FIGURE_BG       = "#0d0f14"
ACCENT_COLOR    = "#4fffb0"
