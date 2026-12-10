"""Pose-guided virtual try-on proof of concept.

This module intentionally stays lightweight: rembg extracts foreground masks,
MediaPipe estimates the wearer's torso landmarks, and OpenCV warps the garment
into a quadrilateral built from shoulders and hips.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from rembg import new_session, remove

from src.measurement.body_measure import PhotoPoseError


mp_pose = mp.solutions.pose


@dataclass(frozen=True)
class BodyLandmarks:
    left_shoulder: tuple[int, int]
    right_shoulder: tuple[int, int]
    left_hip: tuple[int, int]
    right_hip: tuple[int, int]


def _read_bgra(path: str | os.PathLike[str]) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
    if image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
    return image


@lru_cache(maxsize=1)
def _background_session():
    return new_session("u2net")


def _foreground(image: np.ndarray) -> np.ndarray:
    rgba = cv2.cvtColor(image, cv2.COLOR_BGRA2RGBA)
    cutout = remove(rgba, session=_background_session())
    return cv2.cvtColor(np.array(cutout), cv2.COLOR_RGBA2BGRA)


def remove_background(path: str | os.PathLike[str]) -> np.ndarray:
    """Return image with alpha channel after rembg foreground extraction."""
    return _foreground(_read_bgra(path))


def detect_body_landmarks(person_image: np.ndarray) -> BodyLandmarks:
    """Detect shoulder and hip landmarks in pixel coordinates."""

    rgb = cv2.cvtColor(person_image[:, :, :3], cv2.COLOR_BGR2RGB)
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        result = pose.process(rgb)

    if not result.pose_landmarks:
        raise PhotoPoseError("Use a clear, front-facing photo with your shoulders and hips visible.")

    h, w = person_image.shape[:2]
    lm = result.pose_landmarks.landmark

    def point(name: mp_pose.PoseLandmark) -> tuple[int, int]:
        landmark = lm[name.value]
        if landmark.visibility < 0.35 or not (0 <= landmark.x <= 1 and 0 <= landmark.y <= 1):
            raise PhotoPoseError("Keep both shoulders and hips visible and face the camera.")
        return int(landmark.x * w), int(landmark.y * h)

    return BodyLandmarks(
        left_shoulder=point(mp_pose.PoseLandmark.LEFT_SHOULDER),
        right_shoulder=point(mp_pose.PoseLandmark.RIGHT_SHOULDER),
        left_hip=point(mp_pose.PoseLandmark.LEFT_HIP),
        right_hip=point(mp_pose.PoseLandmark.RIGHT_HIP),
    )


def _garment_bounds(garment: np.ndarray) -> tuple[int, int, int, int]:
    alpha = garment[:, :, 3]
    ys, xs = np.where(alpha > 10)
    if len(xs) == 0 or len(ys) == 0:
        raise RuntimeError("Garment foreground is empty after background removal.")
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _destination_quad(landmarks: BodyLandmarks, garment_type: str) -> np.ndarray:
    # Sort anatomical landmarks in image order so the garment is never mirrored.
    left_shoulder, right_shoulder = np.array(
        sorted((landmarks.left_shoulder, landmarks.right_shoulder)), dtype=np.float32
    )
    left_hip, right_hip = np.array(sorted((landmarks.left_hip, landmarks.right_hip)), dtype=np.float32)

    shoulder_vec = right_shoulder - left_shoulder
    shoulder_width = float(np.linalg.norm(shoulder_vec))
    torso_height = float(np.linalg.norm(((left_hip + right_hip) / 2) - ((left_shoulder + right_shoulder) / 2)))
    unit_x = shoulder_vec / max(shoulder_width, 1.0)

    shoulder_pad = shoulder_width * 0.06
    hip_pad = shoulder_width * (0.21 if garment_type == "top" else 0.24)
    drop = torso_height * 0.75

    top_left = left_shoulder - unit_x * shoulder_pad
    top_right = right_shoulder + unit_x * shoulder_pad
    bottom_left = left_hip - unit_x * hip_pad
    bottom_right = right_hip + unit_x * hip_pad
    if garment_type in {"dress", "abaya", "kurta", "full_length"}:
        bottom_left[1] += drop
        bottom_right[1] += drop

    return np.array([top_left, top_right, bottom_right, bottom_left], dtype=np.float32)


def _alpha_composite(base_bgra: np.ndarray, premultiplied_overlay: np.ndarray) -> np.ndarray:
    base = base_bgra.astype(np.float32) / 255
    overlay_alpha = premultiplied_overlay[:, :, 3:4]
    retained_base_alpha = base[:, :, 3:4] * (1 - overlay_alpha)
    alpha = overlay_alpha + retained_base_alpha
    premultiplied = premultiplied_overlay[:, :, :3] + base[:, :, :3] * retained_base_alpha
    color = np.divide(premultiplied, alpha, out=np.zeros_like(premultiplied), where=alpha > 0)
    return np.rint(np.concatenate((color, alpha), axis=2) * 255).clip(0, 255).astype(np.uint8)


def render_try_on(
    person_image: np.ndarray,
    garment_path: str | os.PathLike[str],
    garment_type: str = "kurta",
) -> np.ndarray:
    """Render a BGRA preview without writing the person's photo or result to disk."""

    person = _foreground(person_image)
    garment = remove_background(garment_path)
    landmarks = detect_body_landmarks(person)

    x1, y1, x2, y2 = _garment_bounds(garment)
    cropped_garment = garment[y1 : y2 + 1, x1 : x2 + 1]
    gh, gw = cropped_garment.shape[:2]
    if min(gw, gh) < 2:
        raise RuntimeError("Garment foreground is too small to render.")

    # Leave sleeve material outside the shoulder anchors.
    shoulder_inset = 0.20 if garment_type == "top" else 0.16
    source_quad = np.float32([
        [gw * shoulder_inset, gh * .12], [gw * (1 - shoulder_inset), gh * .12],
        [gw * .77, gh * .94], [gw * .23, gh * .94],
    ])
    destination_quad = _destination_quad(landmarks, garment_type)
    matrix = cv2.getPerspectiveTransform(source_quad, destination_quad)
    overlay = cropped_garment.astype(np.float32) / 255
    overlay[:, :, :3] *= overlay[:, :, 3:4]
    warped = cv2.warpPerspective(
        overlay,
        matrix,
        (person.shape[1], person.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    return _alpha_composite(person, warped)


def try_on(
    person_path: str | os.PathLike[str],
    garment_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] = "outputs/tryon_result.png",
    garment_type: str = "kurta",
) -> str:
    """Create and save a virtual try-on image for CLI and file-based callers."""
    output = render_try_on(_read_bgra(person_path), garment_path, garment_type)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output_path), output):
        raise OSError(f"Could not write try-on image: {output_path}")
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pose-guided garment try-on proof of concept.")
    parser.add_argument("--person", required=True, help="Path to a full-body person photo.")
    parser.add_argument("--garment", required=True, help="Path to a garment product image.")
    parser.add_argument("--output", default="outputs/tryon_result.png", help="Where to save the final image.")
    parser.add_argument("--garment-type", default="kurta", choices=["top", "dress", "abaya", "kurta", "full_length"])
    args = parser.parse_args()

    result = try_on(args.person, args.garment, args.output, args.garment_type)
    print(f"Saved try-on image to {result}")


if __name__ == "__main__":
    main()
