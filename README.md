# MSCA-EviNet

**Multi-Scale Cross-Attention Evidential Network** for explainable and
uncertainty-aware Sentinel-1 SAR flood mapping.

The implementation follows the supplied paper's framework: Sentinel-1 VV/VH,
JRC historical-water information, HAND terrain features, multi-scale feature
extraction, spatial and cross-channel attention, a differentiable dynamic rule
graph, and Dirichlet evidential learning.

## Project page

[Explore the MSCA-EviNet research project](https://msca-evinet-flood-mapping.reasoningsatelite.chatgpt.site) — architecture, reported results, figures, explainability, and source-code access.

## Repository structure

```text
sar-flood-mapping/
├── README.md
├── requirements.txt
├── pyproject.toml
├── configs/
│   └── README.md
├── tests/
│   └── test_local_model.py
└── src/
    └── flood_mapping/
        ├── __init__.py
        ├── common.py
        ├── data.py
        ├── models.py
        ├── losses.py
        ├── graph.py
        ├── engine.py
        └── train.py
```

No Jupyter notebook is required or included. The code is split into ordinary
importable Python modules by responsibility.

## Module responsibilities

- `common.py`: shared configuration, imports, random-seed setup, and safe
  checkpoint/JSON writing helpers.
- `data.py`: raster-grid checks, aligned raster reading, dataset manifests,
  feature caching, class construction, normalization, augmentation, and
  PyTorch datasets.
- `models.py`: local MSMCFE encoder, spatial and cross-channel attention, decoder,
  MSCA-EviNet architecture, model construction, and checkpoint loading.
- `losses.py`: segmentation metrics and objectives, feature-fidelity losses,
  and evidential learning losses.
- `graph.py`: differentiable rule graph, rule conditions, graph export,
  evidential inference, and explanation evaluation.
- `engine.py`: Phase 1 CNN training, Phase 2 graph/evidential training,
  validation, testing, checkpointing, and experiment orchestration.
- `train.py`: command-line entry point only.

## Environment

Python 3.10 or 3.11 is recommended. Install a PyTorch build suitable for your
CUDA/CPU environment first, using the official PyTorch installation selector.
Then install the remaining dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\\Scripts\\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

Check PyTorch and GPU availability:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Data inputs

The training pipeline expects raster inputs and CSV manifests as described by
the data-loading code. Keep the dataset outside Git and configure its location
with `FLOOD_TERRAIN_ROOT`. Do not commit Sen1Floods11 data, derived rasters,
credentials, or private data.

Example:

```bash
export FLOOD_TERRAIN_ROOT=/path/to/your/terrain
export FLOOD_OUTPUT_DIR=/path/to/experiment_outputs
```

The repository intentionally does not contain datasets or generated model
outputs.

## Run synthetic checks

After installing dependencies, run:

```bash
python -m unittest discover -s tests
````

These tests exercise the local model, loss, rule graph, and checkpoint format
using synthetic tensors, without accessing a dataset or another repository.

## Train

From the repository root:

```bash
python src/flood_mapping/train.py
```

After installing the package in editable mode, this also works:

```bash
python -m flood_mapping.train
```

The script uses CUDA when available and otherwise falls back to CPU. Experiment
hyperparameters and paths are currently defined in `src/flood_mapping/common.py`.
Training phases and orchestration are implemented in `engine.py`.

## Model outputs

The run produces model checkpoints, metrics, confusion matrices, per-tile
prediction/evidence arrays, uncertainty maps, and rule-graph explanations in
the configured output directory.

Large outputs are excluded from Git. Store checkpoints and generated maps in
external storage; commit only lightweight, shareable results when permitted.

## Research notes

The model predicts three classes:

- `0`: background
- `1`: permanent water (reference water inside the JRC historical-water mask)
- `2`: floodwater (reference water outside the JRC historical-water mask)

The permanent-water and floodwater classes are JRC-guided subdivisions of the
original binary water reference labels, not independently annotated classes.

The supplied manuscript reports 57.11% floodwater IoU, 72.70% floodwater F1,
76.48% macro IoU, and 85.62% macro F1 for the full graph-integrated model.
These are reported manuscript results for the previous implementation, not
validated results of the local backbone.

## Local implementation

The segmentation architecture of MSCA-EviNet is inspired by
[MCSDNet](https://github.com/Jiatoka/MCSDNet) and
[MCSeg](https://doi.org/10.5281/zenodo.17078318). All components are implemented
locally in PyTorch, without importing or downloading source code from either
external project.

All model source is implemented directly in `src/flood_mapping/`. The local
backbone uses the MSMCFE encoder with depthwise multi-scale convolution and five feature levels, spatial
self-attention and cross-channel attention on a bounded grid, and a skip-connected
decoder. Training does not clone repositories, download source archives, or
modify Python's import path to load external model implementations. Standard
Python packages (including PyTorch and torchvision) must be installed beforehand.

The local backbone is a self-contained PyTorch implementation. Retrain both
phases from scratch and report newly measured results. Old backbone checkpoints are rejected
explicitly, and local-backbone outputs use a separate run directory.

## Reproducibility and limitations
- The implementation uses float32 computation.
- Confirm raster alignment, manifest paths, and GPU memory availability before
  launching a long training run.
- Keep training, validation, and test splits separate. Use validation for
  model selection and test only for final reporting.
- This repository has passed Python syntax compilation, but has not been
  validated end-to-end against a clean machine and the full source dataset.

## Citation

Pasan Gunasekara and Dulani Meedeniya, “Explainable and Uncertainty-Aware
Sentinel-1 SAR Flood Mapping with Attention and Evidential Deep Learning.”

Use the final publication details and DOI if assigned.

## Licence

No project licence was specified in the supplied materials. Choose and add a
licence before public redistribution. Dataset and installed dependency licences remain separate.
