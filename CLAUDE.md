# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Capillary-flow is a Python pipeline for analyzing blood flow through capillaries above the fingernail. It processes microscopy video data through image preprocessing, segmentation, centerline detection, kymograph generation, velocity extraction, and statistical analysis across 48+ participants with various health conditions.

## Environment Setup

```bash
conda env create -f environment.yml       # Full environment (Python 3.9.13)
conda env create -f environment_slim.yml   # Minimal environment
python setup.py install                    # Install src package for cross-module imports
```

There is no formal test suite or test runner. Validation is done by running pipeline scripts and checking outputs.

## Manuscript Calculation Guardrails

The current draft in `docs/current_draft` is in manuscript-polishing mode. Do not change core manuscript calculations, labels, or statistical definitions without explicit user approval.

Core calculations include cohort assignment, participant inclusion/exclusion, age-bin definitions, pressure ranges, pressure weighting, velocity transforms, hysteresis, absolute hysteresis, age-score, classifier feature sets, statistical tests, model formulas, covariates, and multiple-comparison handling.

If exploring an alternative calculation, label it explicitly as exploratory, write outputs to a separate clearly named file, and do not update manuscript replacement text until the user approves that definition. Before producing final manuscript-facing numbers, state the exact definition being used, including cohort, pressure range, weighting, transform, and test.

## Pipeline Order

Scripts are run in this order (see `docs/pipeline_explanation.md` for details):

1. **Contrast enhancement**: `src/capillary_contrast.py` - histogram-based contrast adjustment
2. **Background generation**: `src/write_background_file.py` - median/mean of stabilized frames
3. **Segmentation**: External step using hasty.ai on background images
4. **Capillary naming**: `scripts/cap_name_pipeline2.py` -> `src/name_capillaries.py` - connected component labeling
5. **Manual review**: Researcher updates naming CSV files to assign consistent IDs across videos
6. **Capillary renaming**: `scripts/cap_rename_pipeline2.py` -> `src/rename_capillaries.py`
7. **Centerline detection**: `scripts/centerline_pipeline.py` -> `src/find_centerline.py` - skeleton extraction via FilFinder
8. **Kymograph generation**: `src/make_kymograph.py` - space-time plots along centerlines
9. **Velocity calculation**: `src/make_velocities_tyler.py` or `src/metha_velocities.py` - Hough transform line detection on kymographs
10. **Velocity validation**: `scripts/gui_kymos.py` - manual GUI-based velocity correction
11. **DataFrame compilation**: `src/analysis/df_pipeline.py` -> `src/analysis/make_big_df.py`
12. **Statistical analysis and plotting**: Various scripts in `src/analysis/`

Pipeline scripts in `scripts/` typically take a participant ID as a command-line argument (e.g., `python scripts/cap_name_pipeline2.py part09`).

## Key Constants

```python
PIX_UM = 2.44           # Pixels per micrometer (1.74 for old camera)
standard_fps = 227.8    # Frames per second (113.9 for old camera)
```

## Architecture

### Path Management

All paths are resolved through `src/config.py` using hostname-based lookup. Import paths via:
```python
from src.config import PATHS
cap_flow_path = PATHS['cap_flow']
```
Do NOT use `platform.node()` hostname checks in individual files.

### Source Structure

- **`src/`** - Core pipeline modules (contrast, segmentation, centerlines, kymographs, velocities)
- **`src/analysis/`** - Statistical analysis and visualization (86+ files). Core files:
  - `make_big_df.py` - Assembles the main DataFrame from all participants (~4700 lines)
  - `df_pipeline.py` - Orchestrates DataFrame compilation
  - `plot_big.py` - Main visualization module (~5100 lines)
  - `hysteresis.py` / `hysteresis_stats.py` - Pressure-dependent flow analysis
  - `health_classifier.py` - ML-based health condition classification
  - `anova.py` - ANOVA statistical tests
  - `figs_ci.py` - Confidence interval figures
  - `shear_analysis.py` - Shear stress/rate analysis (supplement)
  - `cdf_figures.py` - CDF visualizations
  - `create_ks_tables.py` - Kolmogorov-Smirnov test tables
- **`src/tools/`** - Utility functions (parsing, plotting helpers, data loading, frog analysis)
- **`src/simulation/`** - Flow simulation code
- **`scripts/`** - Pipeline orchestration scripts (70+ files), run in defined order above
- **`frog/`** - Frog capillary study data and analysis (comparative model)

### Data Layout

```
data/part{XX}/{YYMMDD}/loc{XX}/
  ├── vids/vid{XX}/
  │   ├── moco/          # Stabilized image frames
  │   ├── mocoslice/     # Subset stabilization (some videos)
  │   └── metadata/Results.csv
  ├── segmented/hasty/   # Segmentation masks
  └── centerlines/coords/
```

Results go to `results/` with subdirectories for kymographs, velocities, stats, size, Hysteresis, etc.

### DataFrame Schema

The main DataFrame (`make_big_df.py`) uses these key columns:
- **Participant info**: `Participant` (part##), `Age`, `Sex`, `Birthday`
- **Health flags** (boolean): `Hypertension`, `Diabetes`, `Raynauds`, `SickleCell`, `HeartDisease`
- **Vitals**: `SYS_BP`, `DIA_BP`, `Pulse`, `BP` (string "137/70")
- **Video metadata**: `Date` (YYMMDD), `Location` (loc##), `Video` (vid##), `Pressure` (psi), `FPS`, `Finger`
- **Measurements**: `Centerline Length`, `Area`, `Diameter`, `Velocity`, `Corrected Velocity`
- **Quality flags**: `Correct` (t/f), `Zero`, `Max`, `Drop`

## Coding Standards

Detailed standards are in `docs/coding_standards.md`. Key points:

### Plot Styling
- Figure size: `figsize=(2.4, 2.0)`
- Font: Source Sans 3 Regular (loaded via `src.config.load_source_sans()`, with fallback)
- Font sizes: 7pt base, 6pt tick labels, 5pt legend
- Output as PDF with `pdf.fonttype: 42` for editable text
- Use `sns.set_style("whitegrid")`
- Line width: 0.5

### Import Order
1. Standard library (`os`, `platform`, `typing`)
2. Third-party (`numpy`, `pandas`, `matplotlib`, `scipy`)
3. Local (`from src.config import PATHS`, `from src.tools...`)

### Docstrings
Google-style with type hints. See `docs/coding_standards.md` for templates.

## Important Files Outside src/

- `thesis.tex` - Thesis document
- Various CSVs at root level are loaded by analysis scripts
- `metadata/` - Experiment metadata files
- `docs/pipeline_explanation.md` - Detailed pipeline documentation
- `docs/coding_standards.md` - Full coding standards reference

## Basler Camera Pipeline

### Overview

Separate from the main fingernail capillary pipeline, the Basler pipeline processes higher-resolution microscopy video (1080x1440) captured with a Basler camera. Data lives in `C:\Users\gt8ma\Basler\` with subdirectories `vid01`–`vid08`, each containing TIFF frame stacks.

### Scripts

| Script | Purpose |
|--------|---------|
| `scripts/preprocess_basler.py` | Main preprocessing: load TIFF stacks, register frames with moco-py, save stabilized output |
| `scripts/diagnose_basler.py` | Diagnostic: inspect frame quality, shifts, RMS errors |
| `scripts/annotate_shifts.py` | GUI for creating ground truth frame-pair shift annotations |
| `scripts/benchmark_registration.py` | Benchmark 8 registration algorithms against ground truth |

### Registration Benchmark (as of 2026-02-11)

Ground truth for vid08 (16 pairs, typical shifts 9–15px). **All 8 algorithms fail** — mean errors 10–16px:

- **Global methods** (phaseCorrelate, ECC, moco-py): capillaries are too sparse in the full frame; signal diluted by background
- **CLAHE-enhanced variants**: marginal improvement (~0.03px)
- **ORB+RANSAC**: features land on noise/texture, not capillary edges
- **Open problem**: need ROI cropping, template matching, or segmentation-guided masking to focus on capillary regions
