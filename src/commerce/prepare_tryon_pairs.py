"""Prepare real VITON-HD paired rows for local try-on fine-tuning."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from src.commerce.try_on import composite_garment, pose_api
from src.commerce.tryon_refiner import crop_box
from src.measurement.body_measure import PhotoPoseError


FRAME_SIZE = (192, 256)
POSE_SIZE = (384, 512)


def decode(cell: dict, mode: int) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(cell["bytes"], dtype=np.uint8), mode)
    if image is None:
        raise ValueError("Undecodable dataset image")
    return image


def hash_image(cell: dict) -> str:
    return hashlib.sha256(cell["bytes"]).hexdigest()


def mask_and_context(row: dict, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if "parse" in row:
        with Image.open(BytesIO(row["parse"]["bytes"])) as source:
            parse = np.asarray(source)
        if parse.ndim == 3 and np.all(parse[:, :, :3] == parse[:, :, :1]):
            parse = parse[:, :, 0]
        if parse.ndim != 2:
            raise ValueError("Expected indexed VITON-HD parsing labels")
        region = np.isin(parse, [5, 6, 7]).astype(np.uint8)
        region = cv2.resize(region, FRAME_SIZE, interpolation=cv2.INTER_NEAREST)
        erased = cv2.dilate(region, np.ones((3, 3), dtype=np.uint8)) > 0
    else:
        agnostic = cv2.resize(decode(row["agnostic"], cv2.IMREAD_COLOR), FRAME_SIZE, interpolation=cv2.INTER_AREA)
        near_gray = np.max(np.abs(agnostic.astype(np.int16) - 128), axis=2) < 12
        changed = np.max(cv2.absdiff(agnostic, target), axis=2) > 14
        erased = cv2.morphologyEx((near_gray & changed).astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((5, 5), dtype=np.uint8)) > 0
        # Include the surrounding neutral pixels to remove JPEG remnants of the original outfit.
        erased |= (cv2.dilate(erased.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0) & near_gray
        region = erased.astype(np.uint8)
    context = target.copy()
    context[erased] = 128
    return region, context


def prepare_row(row: dict, pose) -> tuple[np.ndarray, ...]:
    if Path(row["image"]["path"]).stem != Path(row["cloth"]["path"]).stem:
        raise ValueError("Catalog garment and person IDs are not paired")
    target_original = decode(row["image"], cv2.IMREAD_COLOR)
    target = cv2.resize(target_original, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    region, context = mask_and_context(row, target)
    if region.mean() < .025:
        raise ValueError("Garment region too small")
    pose_input = cv2.resize(target_original, POSE_SIZE, interpolation=cv2.INTER_AREA)
    landmarks = pose.process(cv2.cvtColor(pose_input, cv2.COLOR_BGR2RGB)).pose_landmarks
    if landmarks is None:
        raise PhotoPoseError("No pose")

    cloth = decode(row["cloth"], cv2.IMREAD_COLOR)
    mask = decode(row["cloth_mask"], cv2.IMREAD_GRAYSCALE)
    if cloth.shape[:2] != mask.shape:
        raise ValueError("Flat garment and mask dimensions do not match")
    x, y, width, height = cv2.boundingRect((mask > 127).astype(np.uint8))
    if min(width, height) < 8:
        raise ValueError("Flat garment mask is empty")
    cutout = np.dstack((cloth[y:y + height, x:x + width], mask[y:y + height, x:x + width]))
    baseline, alpha = composite_garment(context, landmarks.landmark, cutout)
    if crop_box(alpha) is None or (region * alpha).sum() < 200:
        raise ValueError("Current preview does not cover enough of the target region")
    return baseline, target, np.rint(alpha * 255).astype(np.uint8), region


def prepare(source: Path, output: Path, count: int, seed: int, parse_archive: Path | None) -> None:
    parquet = pq.ParquetFile(source)
    context_column = "parse" if "parse" in parquet.schema_arrow.names else "agnostic"
    columns = ["image", "cloth", "cloth_mask"]
    if parse_archive is None:
        columns.append(context_column)
    rng = np.random.default_rng(seed)
    # Sample indices up front, then traverse the parquet in batches.
    candidates = rng.choice(parquet.metadata.num_rows, size=min(parquet.metadata.num_rows, int(count * 1.44)),
                            replace=False)
    chosen = set(map(int, candidates))
    ids, samples, person_hashes, garment_hashes = [], [], [], []
    rejected: dict[str, int] = {}
    index = 0
    with ExitStack() as resources:
        pose = resources.enter_context(pose_api.Pose(static_image_mode=True, model_complexity=1))
        labels = resources.enter_context(ZipFile(parse_archive)) if parse_archive else None
        for batch in parquet.iter_batches(batch_size=24, columns=columns):
            for row in batch.to_pylist():
                row_index, index = index, index + 1
                if row_index not in chosen:
                    continue
                try:
                    if labels is not None:
                        name = Path(row["image"]["path"]).with_suffix(".png").name
                        row["parse"] = {"bytes": labels.read(name)}
                    sample = prepare_row(row, pose)
                except (PhotoPoseError, ValueError, KeyError) as exc:
                    reason = "Missing matching garment labels" if isinstance(exc, KeyError) else str(exc)
                    rejected[reason] = rejected.get(reason, 0) + 1
                    continue
                ids.append(row["image"]["path"] or f"row-{row_index}")
                samples.append(sample)
                person_hashes.append(hash_image(row["image"]))
                garment_hashes.append(hash_image(row["cloth"]))
                if len(samples) % 100 == 0:
                    print(f"{output.stem}: {len(samples)} usable pairs", flush=True)

    if len(samples) < count:
        raise RuntimeError(f"Only {len(samples)} of {count} requested pairs usable. {rejected}")
    indices = rng.choice(len(samples), size=count, replace=False)
    base, gt, alpha, region = (np.stack(col) for col in zip(*(samples[i] for i in indices), strict=True))
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, baseline=base, target=gt, alpha=alpha, region=region,
             ids=np.array(ids)[indices], person_hash=np.array(person_hashes)[indices],
             garment_hash=np.array(garment_hashes)[indices])
    stats = {"shard": source.name, "parquet_rows": parquet.metadata.num_rows, "candidate_rows": len(chosen),
             "eligible_rows": len(samples), "prepared_pairs": count, "seed": seed, "rejected": rejected,
             "mask_source": "VITON-HD train image-parse-v3" if parse_archive else context_column}
    output.with_suffix(".json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--parse-archive", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output, args.count, args.seed, args.parse_archive)
