import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from network import AntoEncoder
from train_v2 import (
    bspline_colormap,
    color_order_loss,
    differentiable_colormap_sample,
    image_to_tensor,
    load_config,
    normalize_data,
    save_tensor_image,
    select_device,
)


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def parse_args():
    parser = argparse.ArgumentParser(description="Self-supervised inference for colormap recovery.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--input-dir", default="input")
    parser.add_argument("--output-dir", default="output_v2")
    parser.add_argument("--checkpoint", default="model_best/AutoEncoder_00050000.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--fine-tune-steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--step-size", type=int, default=1000)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N images.")
    parser.add_argument(
        "--fine-tune-scope",
        choices=["colormap", "all"],
        default="colormap",
        help="Use 'colormap' to match test_best.py: freeze the backbone and data decoder.",
    )
    parser.add_argument("--save-steps", action="store_true", help="Save intermediate outputs at log intervals.")
    return parser.parse_args()


def list_images(input_dir):
    input_dir = Path(input_dir)
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    image_paths = sorted(path for path in input_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_paths:
        raise RuntimeError(f"No images found in {input_dir}")
    return image_paths


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in checkpoint:
                checkpoint = checkpoint[key]
                break
    model.load_state_dict(checkpoint)


def freeze_all_except_colormap_head(model):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.linearModel.parameters():
        param.requires_grad = True


def count_trainable_parameters(model):
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


class SimpleAdam:
    def __init__(self, params, lr=1e-4, betas=(0.5, 0.999), eps=1e-8):
        self.params = [param for param in params if param.requires_grad]
        if not self.params:
            raise RuntimeError("No trainable parameters are enabled.")
        self.lr = lr
        self.beta1, self.beta2 = betas
        self.eps = eps
        self.step_count = 0
        self.state = {
            param: {
                "exp_avg": torch.zeros_like(param),
                "exp_avg_sq": torch.zeros_like(param),
            }
            for param in self.params
        }

    def zero_grad(self):
        for param in self.params:
            param.grad = None

    @torch.no_grad()
    def step(self):
        self.step_count += 1
        bias_correction1 = 1.0 - self.beta1**self.step_count
        bias_correction2 = 1.0 - self.beta2**self.step_count
        step_size = self.lr / bias_correction1

        for param in self.params:
            if param.grad is None:
                continue
            grad = param.grad
            state = self.state[param]
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]

            exp_avg.mul_(self.beta1).add_(grad, alpha=1.0 - self.beta1)
            exp_avg_sq.mul_(self.beta2).addcmul_(grad, grad, value=1.0 - self.beta2)
            denom = exp_avg_sq.sqrt().div_(math.sqrt(bias_correction2)).add_(self.eps)
            param.addcdiv_(exp_avg, denom, value=-step_size)


def make_optimizer(model, lr):
    trainable_params = [param for param in model.parameters() if param.requires_grad]
    if not trainable_params:
        raise RuntimeError("No trainable parameters are enabled.")
    return SimpleAdam(trainable_params, lr=lr, betas=(0.5, 0.999))


def psnr_from_mse(mse, max_value=1.0):
    if mse <= 0:
        return math.inf
    return 10.0 * math.log10((max_value * max_value) / mse)


def compute_reconstruction(model, image, colormap_length=256):
    predicted_data, control_points = model(image)
    predicted_colormap = bspline_colormap(control_points, colormap_length)
    predicted_data = normalize_data(predicted_data)
    reconstructed = differentiable_colormap_sample(predicted_data, predicted_colormap)
    return predicted_data, predicted_colormap, reconstructed, control_points


def save_outputs(output_dir, image_stem, predicted_data, predicted_colormap, reconstructed, control_points):
    color_strip = predicted_colormap.unsqueeze(2).repeat(1, 1, 30, 1)
    save_tensor_image(predicted_data, output_dir / f"{image_stem}_data.png")
    save_tensor_image(color_strip, output_dir / f"{image_stem}_colormap.png")
    save_tensor_image(reconstructed, output_dir / f"{image_stem}_recon.png")

    control_path = output_dir / f"{image_stem}_control_points.txt"
    control = control_points.detach().cpu()[0].t().numpy()
    np.savetxt(control_path, control, fmt="%.8f")


def ensure_metrics_header(metrics_path):
    if metrics_path.exists():
        return
    with metrics_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "step", "total_loss", "recon_loss", "order_loss", "mse", "psnr"])


def append_metrics(metrics_path, row):
    with metrics_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def prepare_model(config, checkpoint_path, device, fine_tune_scope):
    model = AntoEncoder(config)
    load_checkpoint(model, checkpoint_path, device)
    model.to(device)

    if fine_tune_scope == "colormap":
        freeze_all_except_colormap_head(model)
        model.eval()
    else:
        for param in model.parameters():
            param.requires_grad = True
        model.train()
        # Keep BatchNorm stable for one-image self-supervised optimization.
        for module in model.modules():
            if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                module.eval()

    return model


def fine_tune_one_image(args, config, image_path, output_dir, metrics_path, device):
    model = prepare_model(config, args.checkpoint, device, args.fine_tune_scope)
    optimizer = None
    if args.fine_tune_steps > 0:
        optimizer = make_optimizer(model, args.lr)
    mse_loss = nn.MSELoss()

    image = Image.open(image_path).convert("RGB")
    image_tensor = image_to_tensor(image, args.image_size).unsqueeze(0).to(device)
    image_stem = image_path.stem
    final_outputs = None

    steps = max(args.fine_tune_steps, 0)
    for step in range(steps + 1):
        predicted_data, predicted_colormap, reconstructed, control_points = compute_reconstruction(
            model, image_tensor, colormap_length=256
        )
        recon_loss = mse_loss(reconstructed, image_tensor)
        order_loss = color_order_loss(predicted_colormap)
        total_loss = recon_loss + order_loss

        mse = recon_loss.item()
        psnr = psnr_from_mse(mse)

        should_log = step == 0 or step == steps or (args.log_interval > 0 and step % args.log_interval == 0)
        if should_log:
            print(
                f"{image_path.name} | step {step:04d}/{steps:04d} | "
                f"total {total_loss.item():.6f} | recon {mse:.6f} | "
                f"order {order_loss.item():.6f} | psnr {psnr:.3f}"
            )
            append_metrics(
                metrics_path,
                [image_path.name, step, total_loss.item(), mse, order_loss.item(), mse, psnr],
            )

        if args.save_steps and should_log:
            step_dir = output_dir / "steps" / image_stem
            save_outputs(step_dir, f"step_{step:04d}", predicted_data, predicted_colormap, reconstructed, control_points)

        final_outputs = (predicted_data, predicted_colormap, reconstructed, control_points, mse, psnr)
        if step == steps:
            break

        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        if args.step_size > 0 and optimizer.step_count % args.step_size == 0:
            optimizer.lr *= args.gamma

    predicted_data, predicted_colormap, reconstructed, control_points, mse, psnr = final_outputs
    save_outputs(output_dir, image_stem, predicted_data, predicted_colormap, reconstructed, control_points)
    return mse, psnr


def main():
    args = parse_args()
    config = load_config(args.config)
    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.backends.cudnn.benchmark = True

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.csv"
    ensure_metrics_header(metrics_path)

    image_paths = list_images(args.input_dir)
    if args.limit is not None:
        image_paths = image_paths[: args.limit]
    print(f"Infer started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Input images: {len(image_paths)}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Fine-tune scope: {args.fine_tune_scope}")

    sample_model = prepare_model(config, args.checkpoint, device, args.fine_tune_scope)
    trainable, total = count_trainable_parameters(sample_model)
    print(f"Trainable parameters: {trainable:,}/{total:,}")
    del sample_model

    mses = []
    psnrs = []
    for image_path in image_paths:
        mse, psnr = fine_tune_one_image(args, config, image_path, output_dir, metrics_path, device)
        mses.append(mse)
        psnrs.append(psnr)

    print(f"Infer finished at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Average MSE: {float(np.mean(mses)):.6f}")
    print(f"Average PSNR: {float(np.mean(psnrs)):.3f}")
    print(f"Saved outputs to: {output_dir}")


if __name__ == "__main__":
    main()
