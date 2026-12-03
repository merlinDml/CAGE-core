# CAGE core implementation

This repository contains the model-level implementation associated with the
paper *APT Attack Detection Method Based on a Causality-Enhanced Graph
Autoencoder*.

## Scope

The release is intentionally limited to the core model components:

- type-aware node masking;
- multi-view latent re-masking and reconstruction;
- upstream dependency context target construction and auxiliary BCE loss;
- the GAT encoder and reconstruction loss.

It does **not** include raw datasets, checkpoints, complete preprocessing, or
the evaluation scripts used to produce the paper tables. It should therefore
be cited as a core implementation release, not as a complete reproduction
artifact.

## Code map

- `model/autoencoder.py`
  - `encoding_mask_noise`: type-aware node masking
  - `_apply_latent_remask`: latent re-masking
  - `_build_root_context_targets`: upstream dependency pattern labels
  - `_compute_root_context_loss`: weighted multi-label BCE objective
  - `forward`: joint reconstruction and auxiliary objectives
- `model/gat.py`: GAT encoder/decoder building block
- `model/loss_func.py`: scaled cosine reconstruction error
- `configs/paper_hyperparameters.json`: hyperparameters reported in the paper

The internal name `root_context` in the source code corresponds to the
paper's upstream dependency context prediction task.

## Environment

The original implementation was developed with Python, PyTorch, DGL,
scikit-learn, and xxhash. Install the dependencies with:

```bash
pip install -r requirements.txt
```

CUDA and PyTorch builds must be selected for the user's local driver and GPU.
The pinned versions in `requirements.txt` record the original environment and
may need to be adapted for newer systems.

## Smoke test

From the repository root:

```bash
python -m tests.test_import
```

This checks that the released model modules can be imported. It does not train
the model or reproduce paper metrics.

## Data

The paper uses the public StreamSpot, Unicorn Wget, and DARPA E3 CADETS
datasets. Raw and processed data are not redistributed in this repository.
Dataset splits and the model hyperparameters are reported in the manuscript.

## Attribution

The implementation extends the MAGIC masked graph representation learning
codebase. The original license is preserved in `LICENSE`.

