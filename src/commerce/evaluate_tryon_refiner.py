"""Compare the exported try-on model with the existing renderer on held-out pairs."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

from src.commerce.train_tryon_refiner import unique_indices
from src.commerce.tryon_refiner import MODEL_PATH, refine, session_for


def scores(prediction: np.ndarray, target: np.ndarray, region: np.ndarray) -> tuple[float, float, float]:
    error = (prediction[region].astype(np.float32) - target[region]) / 255
    mae = float(np.mean(np.abs(error)))
    mse = max(float(np.mean(error ** 2)), 1e-12)
    _, ssim_map = structural_similarity(target, prediction, data_range=255, channel_axis=2, full=True)
    return mae, -10 * math.log10(mse), float(ssim_map[region].mean())


def comparison_image(examples, deltas: np.ndarray, output: Path) -> None:
    font = ImageFont.load_default(size=15)
    title_font = ImageFont.load_default(size=21)
    sorted_indices = np.argsort(deltas)
    quantiles = (0, .33, .67, 1)
    picked = [sorted_indices[round((len(examples) - 1) * q)] for q in quantiles]
    cell_w, cell_h = 145, 193
    sheet = Image.new("RGB", (4 * (cell_w + 14) + 28, 90 + 4 * (cell_h + 43) + 36), "#f8f4ec")
    draw = ImageDraw.Draw(sheet)
    draw.text((14, 12), "VITON-HD · Held-out paired try-on", fill="#252324", font=title_font)
    draw.text((14, 44), "Rows span the worst, lower-third, upper-third and best MAE changes.", fill="#49434b", font=font)
    for column, heading in enumerate(("Ground truth", "Current preview", "Fine-tuned", "Evaluation mask")):
        draw.text((14 + column * (cell_w + 14), 69), heading, fill="#663145", font=font)
    for line, index in enumerate(picked):
        name, target, baseline, predicted, region, before, after = examples[index]
        dark = np.full_like(target, 42)
        dark[region] = (173, 116, 188)
        y = 94 + line * (cell_h + 43)
        for column, frame in enumerate((target, baseline, predicted, dark)):
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            sheet.paste(Image.fromarray(rgb).resize((cell_w, cell_h), Image.Resampling.LANCZOS),
                        (14 + column * (cell_w + 14), y))
        draw.text((14, y + cell_h + 7), f"{name}    Garment-region MAE  {before:.4f} to {after:.4f}",
                  fill="#49434b", font=font)
    draw.text((14, sheet.height - 27), "Source: Choi et al., VITON-HD (CVPR 2021), CC BY-NC 4.0. Research comparison.",
              fill="#49434b", font=ImageFont.load_default(size=12))
    sheet.save(output)


def evaluate(data: Path, model: Path, report: Path) -> None:
    seen: set[str] = set()
    for split in ("train", "validation"):
        with np.load(data / f"{split}.npz", allow_pickle=False) as pairs:
            unique_indices(pairs, seen)
    session = session_for(model)
    examples = []
    baseline_scores, refined_scores, latencies = [], [], []
    with np.load(data / "test.npz", allow_pickle=False) as pairs:
        indices = unique_indices(pairs, seen)
        arrays = [pairs[key][indices] for key in ("ids", "baseline", "target", "alpha", "region")]
    if not indices:
        raise RuntimeError("No distinct held-out pairs")
    for name, baseline, target, alpha, region in zip(*arrays, strict=True):
        mask = region.astype(bool)
        started = time.perf_counter()
        predicted = refine(baseline, alpha.astype(np.float32) / 255, session)
        latencies.append((time.perf_counter() - started) * 1000)
        if np.any((predicted != baseline)[alpha == 0]):
            raise RuntimeError("The learned model modified pixels outside the existing garment alpha")
        before = scores(baseline, target, mask)
        after = scores(predicted, target, mask)
        baseline_scores.append(before)
        refined_scores.append(after)
        examples.append((name, target, baseline, predicted, mask, before[0], after[0]))

    names = ("mae", "psnr_db", "masked_ssim")
    current = dict(zip(names, np.mean(baseline_scores, axis=0).round(6).tolist(), strict=True))
    tuned = dict(zip(names, np.mean(refined_scores, axis=0).round(6).tolist(), strict=True))
    deltas = np.array(baseline_scores)[:, 0] - np.array(refined_scores)[:, 0]
    bootstrap = np.random.default_rng(416).choice(deltas, size=(2000, len(deltas)), replace=True).mean(axis=1)
    preparation = {split: json.loads(data.joinpath(f"{split}.json").read_text(encoding="utf-8"))
                   for split in ("train", "validation", "test")}
    training_parsing = (
        "arelsulistyo/viton_hd_full@62274f6b14621d4dbef563991bf3340f90693f3a"
        if preparation["train"]["mask_source"] == "VITON-HD train image-parse-v3" else None
    )
    evaluation = {
        "dataset": "VITON-HD",
        "training_source": "forgeml/viton_hd@4c5319bd57a39c6f94ccd4dad0c665d65a2a4011",
        "training_parsing_source": training_parsing,
        "test_source": "SaffalPoosh/VITON-HD-test@7712fa5e0d822120c21e6b47496138505d38b082",
        "license": "CC BY-NC 4.0, non-commercial research",
        "protocol": "Original official test pairs, with a test-only sample from one shard. Identical clothing-agnostic inputs and garment masks for both renderers. Indexed upper-clothing pixels were replaced with neutral gray before rendering. Metrics use the actual erased garment label region.",
        "held_out_pairs": len(examples),
        "resolution_width_height": [192, 256],
        "current_preview": current,
        "fine_tuned_preview": tuned,
        "relative_mae_reduction_percent": round(100 * deltas.mean() / current["mae"], 3),
        "paired_mae_improvement_ci95": np.quantile(bootstrap, [.025, .975]).round(6).tolist(),
        "pairs_with_lower_mae": int((deltas > 1e-6).sum()),
        "pairs_with_higher_mae": int((deltas < -1e-6).sum()),
        "pairs_with_tied_mae": int((np.abs(deltas) <= 1e-6).sum()),
        "raw_pixels_changed_outside_baseline_alpha": 0,
        "cpu_refinement_only_ms_p50": round(float(np.median(latencies)), 2),
        "onnx_sha256": hashlib.sha256(model.read_bytes()).hexdigest(),
        "onnx_bytes": model.stat().st_size,
        "training": json.loads(data.joinpath("training.json").read_text(encoding="utf-8")),
        "preparation": preparation,
        "test_pairs": [{"id": row[0], "current_mae": round(row[-2], 7), "fine_tuned_mae": round(row[-1], 7)}
                       for row in examples],
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(evaluation, indent=2) + "\n", encoding="utf-8")
    comparison_image(examples, deltas, data / "comparison.png")
    print(json.dumps({key: value for key, value in evaluation.items()
                      if key not in {"training", "preparation", "test_pairs"}}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("instance/tryon-training"))
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--report", type=Path, default=Path("models/tryon_refiner_evaluation.json"))
    args = parser.parse_args()
    evaluate(args.data, args.model, args.report)
