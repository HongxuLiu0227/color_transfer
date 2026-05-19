# ColorItUp Colormap Recovery

[中文说明](README-zh.md)

This repository contains code for recovering a continuous colormap and the underlying scalar data from a single 2D scalar field visualization without a legend.

The method follows a decoupling-and-reconstruction strategy:

1. Encode the input visualization.
2. Decode the latent representation into scalar data and colormap control points.
3. Generate a smooth continuous colormap from the control points.
4. Reconstruct the visualization with differentiable colormapping.
5. Optimize with data, color, reconstruction, and color-order losses.

## Main Files

- `network.py`: PyTorch model architecture, including the image encoder, scalar-data decoder, and color decoder.
- `utils.py`: legacy data loading, color conversion, colormap interpolation, color-order loss, and image saving utilities.
- `train.py`: original training script, kept for reference and reproduction of earlier experiments.
- `train_v2.py`: cleaned training script with device-safe tensors, differentiable colormap sampling, automatic output directories, shuffled data loading, and CSV logging.
- `test.py`: earlier evaluation and self-supervised fine-tuning entry script.
- `test_best.py`: original best-model inference and self-supervised fine-tuning script.
- `test_v2.py`: cleaned inference script based on `test_best.py`, with configurable paths, clearer parameter-freezing behavior, differentiable reconstruction, CSV metrics, and automatic output saving.
- `config.yaml`: training and path configuration.
- `requirements.txt`: Python dependency list.

## Repository Layout

- `input/`: real-world visualization inputs for testing.
- `input_sy/`: synthetic visualization inputs for testing.
- `gt_colormap/`: ground-truth colormap images for evaluation.
- `experiments/`: ablation, evaluation-variant, and framework-port scripts.
- `legacy_scripts/`: preprocessing, visualization, and debugging utilities from earlier development.
- `dataset/`: expected location for the synthetic training dataset. The full dataset is not tracked in Git because of its size.
- `models/`: expected location for training checkpoints and ablation checkpoints. Checkpoints are not tracked in Git.
- `model_best/`: expected location for selected best-model checkpoints. Checkpoints are not tracked in Git.

## Installation

Create and activate a Python environment, then install dependencies:

```powershell
pip install -r requirements.txt
```

The code is written for PyTorch. Use a PyTorch build that matches your CUDA version if GPU acceleration is needed.

## Training

The recommended training entry point is `train_v2.py`:

```powershell
python train_v2.py --config config.yaml
```

Common options:

```powershell
python train_v2.py --data-path dataset --output-path output_v2 --model-path models --batch-size 4 --device auto
```

Compared with the original `train.py`, `train_v2.py` provides:

- automatic CPU/CUDA device selection;
- device-safe tensor creation;
- differentiable colormap sampling for reconstruction;
- automatic creation of output and checkpoint directories;
- shuffled training data loading;
- CSV training logs.

## Inference

The recommended inference and self-supervised fine-tuning entry point is `test_v2.py`:

```powershell
python test_v2.py --input-dir input --output-dir output_v2 --fine-tune-steps 1000 --device auto
```

For a quick smoke test, run only one image and one fine-tuning step:

```powershell
python test_v2.py --input-dir input --output-dir output_v2_debug --fine-tune-steps 1 --limit 1 --device cpu
```

By default, `test_v2.py` fine-tunes only `linearModel`, the colormap prediction head. This follows the main behavior of `test_best.py`, where the backbone and scalar-data decoder are frozen during per-image self-supervised refinement.

Inference outputs include:

- `*_data.png`: predicted scalar data image;
- `*_colormap.png`: predicted continuous colormap;
- `*_recon.png`: reconstructed visualization;
- `*_control_points.txt`: predicted colormap control points;
- `metrics.csv`: per-image loss, MSE, and PSNR during fine-tuning.

## Data And Checkpoints

Large training data and model checkpoints are excluded from Git. To train or run full inference, place the required files in these locations or pass custom paths with command-line arguments:

- training dataset: `dataset/`
- training checkpoints: `models/`
- best checkpoint: `model_best/AutoEncoder_00050000.pt`

For inference, the default checkpoint path is:

```powershell
model_best/AutoEncoder_00050000.pt
```

You can override it with:

```powershell
python test_v2.py --checkpoint path/to/checkpoint.pt
```

## Experiments

Additional experiment scripts are organized under `experiments/`:

- `experiments/ablations/`: training and testing variants for ablation studies.
- `experiments/evaluation_variants/`: earlier inference and evaluation variants.
- `experiments/jittor/`: experimental Jittor implementation.

Run experiment scripts from the repository root so their relative paths resolve correctly.

## Recommended Workflow

1. Prepare the dataset and checkpoints in the expected directories.
2. Train with `train_v2.py`.
3. Run inference and self-supervised refinement with `test_v2.py`.
4. Use scripts under `experiments/` for ablation and evaluation variants.
