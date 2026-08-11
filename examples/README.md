# Nano JEPA Examples

This directory contains example notebooks and scripts demonstrating how to use Nano JEPA.

## Notebooks

### [getting_started.ipynb](notebooks/getting_started.ipynb)

A comprehensive introduction to Nano JEPA that covers:

1. **Model Setup** - Initialize a Nano JEPA model with custom configuration
2. **Data Loading** - Use synthetic data for quick experimentation
3. **Training Loop** - Complete training workflow with loss computation
4. **Visualization** - Plot training loss curves
5. **Embedding Extraction** - Extract features from the context encoder
6. **t-SNE Visualization** - Visualize learned representations in 2D
7. **Checkpoint Management** - Save and load model checkpoints
8. **Inference** - Use pretrained models for feature extraction

**Requirements:**
```bash
pip install matplotlib scikit-learn jupyter
```

**Run the notebook:**
```bash
jupyter notebook examples/notebooks/getting_started.ipynb
```

## Scripts

Coming soon:
- `examples/scripts/train_custom_dataset.py` - Train on your own ImageFolder dataset
- `examples/scripts/extract_features.py` - Extract features from pretrained models
- `examples/scripts/knn_evaluation.py` - Evaluate representation quality with k-NN

## Quick Start

For the fastest way to get started, run the training script directly:

```bash
# Train on synthetic data (no dataset needed)
python train.py --synthetic --benchmark-steps 20

# Train on real data
python train.py --data-path /path/to/dataset --epochs 20
```

See the main [README.md](../README.md) for complete documentation.
