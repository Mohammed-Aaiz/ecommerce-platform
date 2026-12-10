"""Fine-tune a small ImageNet-initialized residual try-on renderer on prepared pairs."""

import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from src.commerce.tryon_refiner import MODEL_PATH, MODEL_SIZE, crop_box, crop_inputs


def conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.ReLU())


def resize_like(tensor: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.interpolate(tensor, size=target.shape[-2:], mode="bilinear", align_corners=False)


class TryOnRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
        self.encoder = mobilenet_v3_small(weights=weights).features[:3]
        self.up_quarter = conv(24 + 16 + 1, 24)
        self.up_half = conv(24 + 16 + 1, 16)
        self.head = nn.Sequential(conv(16 + 4, 16), nn.Conv2d(16, 3, 3, padding=1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).reshape(1, 3, 1, 1))

    def forward(self, preview: torch.Tensor) -> torch.Tensor:
        mask = preview[:, 3:4]
        half = self.encoder[0]((preview[:, :3] - self.mean) / self.std)
        quarter = self.encoder[1](half)
        eighth = self.encoder[2](quarter)
        up = self.up_quarter(torch.cat((resize_like(eighth, quarter), quarter, resize_like(mask, quarter)), dim=1))
        up = self.up_half(torch.cat((resize_like(up, half), half, resize_like(mask, half)), dim=1))
        residual = self.head(torch.cat((resize_like(up, preview), preview), dim=1))
        return torch.tanh(residual) * .24


def unique_indices(data, seen: set[str]) -> list[int]:
    indices = []
    for index, (name, person, garment) in enumerate(zip(data["ids"], data["person_hash"], data["garment_hash"], strict=True)):
        keys = {f"id:{Path(name).stem}", f"person:{person}", f"garment:{garment}"}
        if keys.isdisjoint(seen):
            indices.append(index)
            seen.update(keys)
    return indices


def load_split(path: Path, seen: set[str], batch_size: int, train: bool) -> tuple[DataLoader, int]:
    with np.load(path, allow_pickle=False) as data:
        indices = unique_indices(data, seen)
        arrays = [data[name][indices] for name in ("baseline", "target", "alpha", "region")]
    inputs, targets, masks = [], [], []
    for baseline, target, alpha_u8, region in zip(*arrays, strict=True):
        alpha = alpha_u8.astype(np.float32) / 255
        box = crop_box(alpha)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        shape = (MODEL_SIZE, MODEL_SIZE)
        inputs.append(crop_inputs(baseline, alpha, box))
        target_rgb = cv2.resize(target[y1:y2, x1:x2], shape, interpolation=cv2.INTER_AREA)[:, :, ::-1]
        targets.append(target_rgb.transpose(2, 0, 1).astype(np.float32) / 255)
        masks.append(cv2.resize(region[y1:y2, x1:x2].astype(np.float32), shape, interpolation=cv2.INTER_AREA)[None, :, :])
    dataset = TensorDataset(*(torch.from_numpy(np.stack(values)) for values in (inputs, targets, masks)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=train), len(dataset)


def rendering_error(inputs: torch.Tensor, target: torch.Tensor, region: torch.Tensor, residual: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    alpha = inputs[:, 3:4]
    prediction = (inputs[:, :3] + residual * alpha).clamp(0, 1)
    return ((prediction - target).abs() * region).sum(), region.sum() * 3


def validation_error(model: TryOnRefiner, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    current, refined, pixels = 0.0, 0.0, 0.0
    with torch.inference_mode():
        for inputs, target, mask in loader:
            inputs, target, mask = (tensor.to(device) for tensor in (inputs, target, mask))
            comparison, count = rendering_error(inputs, target, mask, model(inputs))
            original, _ = rendering_error(inputs, target, mask, torch.zeros_like(target))
            current += float(original)
            refined += float(comparison)
            pixels += float(count)
    return current / pixels, refined / pixels


def train(data: Path, output: Path, epochs: int, batch_size: int, threads: int) -> None:
    torch.manual_seed(462)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seen: set[str] = set()
    training, train_count = load_split(data / "train.npz", seen, batch_size, train=True)
    validation, validation_count = load_split(data / "validation.npz", seen, batch_size, train=False)
    model = TryOnRefiner().to(device)
    pretrained = model.encoder[0][0].weight.detach().clone()
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": .00035},
        {"params": list(model.up_quarter.parameters()) + list(model.up_half.parameters()) + list(model.head.parameters()),
         "lr": .0014},
    ], weight_decay=.0001)
    history = []
    best, best_epoch, best_state = float("inf"), 0, None
    print(f"Fine-tuning on {device}: {train_count} train, {validation_count} validation pairs", flush=True)

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        for layer in model.encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        loss_sum, count_sum = 0.0, 0.0
        for inputs, target, mask in training:
            inputs, target, mask = (tensor.to(device) for tensor in (inputs, target, mask))
            optimizer.zero_grad(set_to_none=True)
            residual = model(inputs)
            error, count = rendering_error(inputs, target, mask, residual)
            prediction_loss = error / count.clamp_min(1)
            texture_penalty = .035 * (residual.abs() * inputs[:, 3:4]).mean()
            (prediction_loss + texture_penalty).backward()
            optimizer.step()
            loss_sum += float(error.detach())
            count_sum += float(count)
        current_mae, refined_mae = validation_error(model, validation, device)
        entry = {
            "epoch": epoch, "train_mae": round(loss_sum / count_sum, 7),
            "validation_current_mae": round(current_mae, 7), "validation_refined_mae": round(refined_mae, 7),
            "seconds": round(time.perf_counter() - started, 2),
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if refined_mae < best:
            best, best_epoch, best_state = refined_mae, epoch, copy.deepcopy(model.state_dict())

    assert best_state is not None
    model.load_state_dict(best_state)
    change = float((model.encoder[0][0].weight.detach() - pretrained).abs().max())
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".pending.onnx")
    torch.onnx.export(model.eval().cpu(), (torch.zeros(1, 4, MODEL_SIZE, MODEL_SIZE),), temporary,
                      input_names=["preview"], output_names=["residual"], opset_version=17, dynamo=False)
    exported = onnx.load(temporary)
    for key, value in {
        "dataset": "VITON-HD, Choi et al., CVPR 2021",
        "license": "CC BY-NC 4.0, non-commercial research",
        "initialization": "ImageNet-1K MobileNetV3-small, TorchVision",
        "change": "Fine-tuned early encoder and trained a residual decoder for the VirtualWear overlay",
    }.items():
        prop = exported.metadata_props.add()
        prop.key, prop.value = key, value
    onnx.checker.check_model(exported)
    onnx.save(exported, temporary)
    temporary.replace(output)
    result = {
        "pretraining": "TorchVision MobileNetV3-small IMAGENET1K_V1, first three feature blocks",
        "architecture": "Fine-tuned encoder with a bounded garment RGB residual decoder",
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "input_resolution": [MODEL_SIZE, MODEL_SIZE],
        "device": str(device),
        "seed": 462,
        "train_pairs": train_count,
        "validation_pairs": validation_count,
        "best_epoch": best_epoch,
        "encoder_max_weight_change": change,
        "history": history,
    }
    data.joinpath("training.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "history"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("instance/tryon-training"))
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=6, choices=range(1, 51))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    train(args.data, args.output, args.epochs, args.batch_size, args.threads)
