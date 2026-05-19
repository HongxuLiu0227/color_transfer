# ColorItUp Colormap Recovery

[中文说明](README-zh.md)

This repository contains code and experiment artifacts for recovering a continuous colormap and underlying scalar data from a single 2D scalar field visualization without a legend.

The method follows a decoupling-and-reconstruction strategy:

1. Encode the input visualization.
2. Decode the latent representation into scalar data and colormap control points.
3. Generate a smooth continuous colormap from the control points.
4. Reconstruct the visualization with a differentiable colormapping step.
5. Optimize using data, color, reconstruction, and color-order losses.

## Main Files

- `network.py`: PyTorch model architecture for the encoder, data decoder, and color decoder.
- `utils.py`: data loading, color-space conversion, colormap interpolation, color-order loss, and image saving helpers.
- `train.py`: main PyTorch training script.
- `train_v2.py`: cleaned training script with device-safe tensors, differentiable colormap sampling, automatic output directories, shuffled data loading, and CSV logging.
- `test.py`: earlier evaluation/fine-tuning entry script.
- `test_best.py`: best-model inference and self-supervised fine-tuning script.
- `test_v2.py`: cleaned inference script based on `test_best.py`, with configurable paths, safer parameter freezing, differentiable reconstruction, CSV metrics, and automatic output saving.
- `config.yaml`: training and path configuration.

## Repository Layout

- `dataset/`: synthetic training data used by the training scripts.
- `input/`: real-world visualization inputs for testing.
- `input_sy/`: synthetic visualization inputs for testing.
- `gt_colormap/`: ground-truth colormap images for evaluation.
- `models/`: model checkpoints and ablation checkpoints.
- `model_best/`: selected best-model checkpoints.
- `experiments/`: preserved ablation, evaluation-variant, and framework-port scripts.
- `legacy_scripts/`: one-off preprocessing, visualization, and debugging utilities.
- `result_others/`: miscellaneous generated results; not part of the current cleanup pass.

## Experiments

Experiment scripts are preserved under `experiments/` rather than deleted:

- `experiments/ablations/`: training and testing variants for ablation studies.
- `experiments/evaluation_variants/`: older inference and evaluation variants.
- `experiments/jittor/`: experimental Jittor port.

Run experimental scripts from the repository root so existing relative paths keep working.

## Cleanup Status

The root directory has been reduced to the current main workflow files. Legacy and experimental scripts are retained for review before final deletion or consolidation.
