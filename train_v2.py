import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from network import AntoEncoder


def load_config(config_path):
    config = {}
    with open(config_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            value = value.strip()
            if value == "":
                parsed_value = ""
            else:
                try:
                    parsed_value = int(value)
                except ValueError:
                    try:
                        parsed_value = float(value)
                    except ValueError:
                        parsed_value = value
            config[key.strip()] = parsed_value
    return config


def image_to_tensor(image, image_size):
    image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = array[:, :, None]
    return torch.from_numpy(array).permute(2, 0, 1).contiguous()


def save_tensor_image(tensor, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = tensor.detach().cpu().clamp(0.0, 1.0)
    if image.dim() == 4:
        image = image[0]
    if image.size(0) == 1:
        array = (image[0].numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(array, mode="L").save(path)
    elif image.size(0) == 3:
        array = (image.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
        Image.fromarray(array, mode="RGB").save(path)
    else:
        raise ValueError(f"Cannot save tensor with shape {tuple(image.shape)} as an image")


class ColormapRecoveryDataset(Dataset):
    def __init__(self, data_root, image_size=256):
        self.data_root = Path(data_root)
        self.color_image_dir = self.data_root / "train" / "colorimages"
        self.gray_image_dir = self.data_root / "train" / "grayimagedata"
        self.colormap_dir = self.data_root / "train" / "colormaps"

        self.image_size = image_size

        self.gray_images = self._load_gray_images()
        self.colormaps = self._load_colormaps()
        self.samples = self._build_samples()

    def _load_gray_images(self):
        gray_images = {}
        for path in sorted(self.gray_image_dir.glob("*.png")):
            image = Image.open(path).convert("L")
            gray_images[path.stem] = image_to_tensor(image, self.image_size)
        if not gray_images:
            raise RuntimeError(f"No gray images found in {self.gray_image_dir}")
        return gray_images

    def _load_colormaps(self):
        colormaps = {}
        for path in sorted(self.colormap_dir.glob("*.txt")):
            values = np.loadtxt(path).astype(np.float32)
            if values.ndim != 2 or values.shape[1] != 3:
                raise ValueError(f"Expected Nx3 colormap in {path}, got {values.shape}")
            colormaps[path.stem] = torch.from_numpy(values).t().contiguous()
        if not colormaps:
            raise RuntimeError(f"No colormaps found in {self.colormap_dir}")
        return colormaps

    def _parse_color_image_name(self, stem):
        for colormap_key in sorted(self.colormaps.keys(), key=len, reverse=True):
            suffix = f"_{colormap_key}"
            if stem.endswith(suffix):
                data_key = stem[: -len(suffix)]
                if data_key in self.gray_images:
                    return data_key, colormap_key
        raise ValueError(f"Cannot match color image name to data/colormap keys: {stem}")

    def _build_samples(self):
        samples = []
        for path in sorted(self.color_image_dir.glob("*.png")):
            data_key, colormap_key = self._parse_color_image_name(path.stem)
            samples.append((path, data_key, colormap_key))
        if not samples:
            raise RuntimeError(f"No color images found in {self.color_image_dir}")
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, data_key, colormap_key = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        return (
            image_to_tensor(image, self.image_size),
            self.gray_images[data_key],
            self.colormaps[colormap_key],
            str(image_path),
        )


def select_device(device_name):
    if device_name == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"Requested {device_name}, but CUDA is not available")
    return device


def bspline_colormap(control_points, colormap_length=256):
    batch_size, channels, control_count = control_points.shape
    if channels != 3 or control_count < 4:
        raise ValueError(f"Expected control points with shape [B, 3, >=4], got {control_points.shape}")

    device = control_points.device
    dtype = control_points.dtype
    curve_count = control_count - 3
    base_segment_length = int(colormap_length / curve_count + 1)
    basis = torch.tensor(
        [[1, 4, 1, 0], [-3, 0, 3, 0], [3, -6, 3, 0], [-1, 3, -3, 1]],
        dtype=dtype,
        device=device,
    ) / 6.0

    segments = []
    for curve_idx in range(curve_count):
        if curve_idx == curve_count - 1:
            segment_length = colormap_length - base_segment_length * curve_idx
            t = torch.linspace(0.0, 1.0, segment_length, dtype=dtype, device=device)
        else:
            segment_length = base_segment_length
            t = torch.arange(segment_length, dtype=dtype, device=device) / segment_length

        t_matrix = torch.stack([torch.ones_like(t), t, t * t, t * t * t], dim=1)
        points = control_points[:, :, curve_idx : curve_idx + 4]
        coeff = torch.einsum("ij,bcj->bci", basis, points)
        segment = torch.einsum("ni,bci->bcn", t_matrix, coeff)
        segments.append(segment)

    return torch.cat(segments, dim=2).clamp(0.0, 1.0)


def normalize_data(data, eps=1e-6):
    batch_size = data.size(0)
    flat = data.view(batch_size, 1, -1)
    min_value = flat.min(dim=2).values.view(batch_size, 1, 1, 1)
    max_value = flat.max(dim=2).values.view(batch_size, 1, 1, 1)
    return (data - min_value) / (max_value - min_value).clamp_min(eps)


def differentiable_colormap_sample(data, colormap):
    batch_size, _, height, width = data.shape
    colormap_length = colormap.size(2)
    flat_data = data.clamp(0.0, 1.0).view(batch_size, -1)
    position = flat_data * (colormap_length - 1)

    lower = torch.floor(position).long()
    upper = (lower + 1).clamp(max=colormap_length - 1)
    weight = (position - lower.float()).unsqueeze(1)

    lower_colors = torch.gather(colormap, 2, lower.unsqueeze(1).expand(-1, 3, -1))
    upper_colors = torch.gather(colormap, 2, upper.unsqueeze(1).expand(-1, 3, -1))
    sampled = lower_colors * (1.0 - weight) + upper_colors * weight
    return sampled.view(batch_size, 3, height, width)


def color_order_loss(colormap):
    batch_size, _, color_count = colormap.shape
    device = colormap.device
    total = colormap.new_zeros(batch_size)
    index = torch.arange(color_count, device=device, dtype=colormap.dtype)

    for color_idx in range(color_count):
        color = colormap[:, :, color_idx].unsqueeze(2)
        color_distance = ((color - colormap) ** 2).sum(dim=1)
        index_distance = (index - color_idx) ** 2
        index_distance[color_idx] = 1.0
        ratio = color_distance / index_distance.unsqueeze(0)
        self_mask = torch.zeros(color_count, dtype=torch.bool, device=device)
        self_mask[color_idx] = True
        ratio = ratio.masked_fill(self_mask.unsqueeze(0), torch.inf)
        total += ratio.min(dim=1).values

    return -(total / color_count).mean()


def write_log_header(log_path):
    if log_path.exists():
        return
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "total_loss", "recon_loss", "data_loss", "color_loss", "order_loss", "lr"])


def append_log(log_path, row):
    with log_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description="Train the colormap recovery model.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--data-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-image-interval", type=int, default=None)
    parser.add_argument("--save-model-interval", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = select_device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device.index or 0)
        torch.backends.cudnn.benchmark = True

    data_path = args.data_path or config["data_path"]
    output_path = Path(args.output_path or config["output_path"])
    model_path = Path(args.model_path or config["model_path"])
    max_iter = args.max_iter or int(config["max_iter"])
    batch_size = args.batch_size or int(config["batch_size"])
    if batch_size < 2:
        raise ValueError("batch_size must be at least 2 because the model uses BatchNorm1d during training")
    save_image_interval = args.save_image_interval
    if save_image_interval is None:
        save_image_interval = int(config.get("save_iter", 0))
    save_model_interval = args.save_model_interval
    if save_model_interval is None:
        save_model_interval = int(config.get("save_model", 0))

    output_path.mkdir(parents=True, exist_ok=True)
    model_path.mkdir(parents=True, exist_ok=True)
    log_path = output_path / "training_log.csv"
    write_log_header(log_path)

    dataset = ColormapRecoveryDataset(data_path, image_size=args.image_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = AntoEncoder(config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(config["beta1"], config["beta2"]))
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=int(config.get("recon_step_size", 20000)),
        gamma=0.1,
    )
    mse_loss = nn.MSELoss()

    print(f"Training started at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Device: {device}")
    print(f"Dataset size: {len(dataset)}")
    print(f"Batch size: {batch_size}")
    print(f"Max iterations: {max_iter}")

    iteration = 0
    model.train()
    while iteration < max_iter:
        for image, target_data, target_colormap, _ in loader:
            iteration += 1
            image = image.to(device, non_blocking=True)
            target_data = target_data.to(device, non_blocking=True)
            target_colormap = target_colormap.to(device, non_blocking=True)

            predicted_data, control_points = model(image)
            predicted_colormap = bspline_colormap(control_points, target_colormap.size(2))
            predicted_data = normalize_data(predicted_data)
            reconstructed = differentiable_colormap_sample(predicted_data, predicted_colormap)

            data_loss = mse_loss(predicted_data, target_data)
            color_loss = mse_loss(predicted_colormap, target_colormap)
            recon_loss = mse_loss(reconstructed, image)
            order_loss = color_order_loss(predicted_colormap)
            total_loss = recon_loss + data_loss + color_loss + order_loss

            optimizer.zero_grad(set_to_none=True)
            total_loss.backward()
            optimizer.step()
            scheduler.step()

            lr = optimizer.param_groups[0]["lr"]
            if iteration == 1 or iteration % args.log_interval == 0:
                print(
                    f"iter {iteration:06d} | total {total_loss.item():.6f} | "
                    f"data {data_loss.item():.6f} | color {color_loss.item():.6f} | "
                    f"recon {recon_loss.item():.6f} | order {order_loss.item():.6f} | lr {lr:.6g}"
                )
                append_log(
                    log_path,
                    [
                        iteration,
                        total_loss.item(),
                        recon_loss.item(),
                        data_loss.item(),
                        color_loss.item(),
                        order_loss.item(),
                        lr,
                    ],
                )

            if save_image_interval and iteration % save_image_interval == 0:
                color_image = predicted_colormap.unsqueeze(2).repeat(1, 1, 30, 1)
                save_tensor_image(predicted_data, output_path / f"data_image-{iteration}.png")
                save_tensor_image(color_image, output_path / f"color_image-{iteration}.png")
                save_tensor_image(reconstructed, output_path / f"recon_image-{iteration}.png")

            if save_model_interval and iteration % save_model_interval == 0:
                checkpoint_path = model_path / f"AutoEncoder_{iteration:08d}.pt"
                torch.save(model.state_dict(), checkpoint_path)

            if iteration >= max_iter:
                break

    final_checkpoint = model_path / f"AutoEncoder_{iteration:08d}_final.pt"
    torch.save(model.state_dict(), final_checkpoint)
    print(f"Training finished at: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Saved final checkpoint: {final_checkpoint}")


if __name__ == "__main__":
    main()
