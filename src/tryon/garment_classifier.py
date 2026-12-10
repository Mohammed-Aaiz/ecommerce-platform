"""Garment category classifier using pretrained MobileNet when available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


GARMENT_CLASSES = ["Top", "Bottom", "Full Length", "Headwear", "Accessory"]
IMAGENET_TO_GARMENT = {
    "jersey": "Top",
    "sweatshirt": "Top",
    "cardigan": "Top",
    "suit": "Top",
    "trench coat": "Top",
    "jean": "Bottom",
    "miniskirt": "Bottom",
    "overskirt": "Bottom",
    "gown": "Full Length",
    "abaya": "Full Length",
    "bonnet": "Headwear",
    "cowboy hat": "Headwear",
    "sombrero": "Headwear",
    "necklace": "Accessory",
    "purse": "Accessory",
    "backpack": "Accessory",
    "sunglasses": "Accessory",
}


def classify_garment(image_path: str | Path) -> dict:
    """Return garment class and confidence.

    MobileNet is used as the pretrained visual encoder/classifier. If pretrained
    weights are unavailable in the local environment, a small shape heuristic
    keeps the command usable offline and marks the method clearly.
    """

    try:
        return _classify_with_mobilenet(image_path)
    except Exception as exc:
        fallback = _classify_by_shape(image_path)
        fallback["method"] = f"shape fallback ({exc.__class__.__name__})"
        return fallback


def _classify_with_mobilenet(image_path: str | Path) -> dict:
    import torch
    from PIL import Image
    from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.eval()

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    batch = weights.transforms()(image).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.nn.functional.softmax(model(batch)[0], dim=0)

    top_prob, top_idx = probabilities.topk(8)
    categories = weights.meta["categories"]
    votes = {label: 0.0 for label in GARMENT_CLASSES}
    raw_labels = []
    for probability, index in zip(top_prob.tolist(), top_idx.tolist()):
        imagenet_label = categories[index].lower()
        raw_labels.append(imagenet_label)
        for keyword, garment_label in IMAGENET_TO_GARMENT.items():
            if keyword in imagenet_label:
                votes[garment_label] += probability
                break

    if max(votes.values()) == 0:
        heuristic = _classify_by_shape(image_path)
        heuristic["method"] = "mobilenet + shape fallback"
        heuristic["raw_labels"] = raw_labels
        return heuristic

    label = max(votes, key=votes.get)
    return {
        "label": label,
        "confidence": round(float(votes[label]), 3),
        "method": "mobilenet_v3_small_imagenet",
        "raw_labels": raw_labels,
    }


def _classify_by_shape(image_path: str | Path) -> dict:
    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    if image.ndim == 2:
        mask = image < 245
    elif image.shape[2] == 4:
        mask = image[:, :, 3] > 10
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask = gray < 245

    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return {"label": "Accessory", "confidence": 0.35, "method": "shape fallback"}

    width = xs.max() - xs.min() + 1
    height = ys.max() - ys.min() + 1
    aspect = height / max(width, 1)

    if aspect > 1.8:
        label = "Full Length"
    elif aspect < 0.55:
        label = "Accessory"
    elif aspect > 1.15:
        label = "Top"
    else:
        label = "Bottom"
    return {"label": label, "confidence": 0.55, "method": "shape fallback"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify a garment product image.")
    parser.add_argument("--image", required=True, help="Path to garment image.")
    args = parser.parse_args()

    print(json.dumps(classify_garment(args.image), indent=2))


if __name__ == "__main__":
    main()
