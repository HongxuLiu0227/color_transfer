# Ablation Scripts

These scripts preserve training and testing variants used to compare design choices in the paper.

## Training Variants

- `train_cubic.py`: cubic interpolation / spline-related training variant.
- `train_line.py`: linear colormap representation variant.
- `train-without-rec.py`: training variant without reconstruction loss.
- `train_11.py`: older or alternate full-loss training variant.

## Testing Variants

- `test_cubic.py`: evaluates the cubic interpolation model variant.
- `test_line.py`: evaluates the linear representation variant.
- `test_best_lab.py`: evaluates the LAB/B-spline model variant.

These are kept for reproducibility and comparison. They still contain historical hard-coded paths and should be cleaned before being exposed as official commands.
