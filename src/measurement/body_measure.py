"""Approximate body measurements from a full-body image and reference height."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


mp_pose = mp.solutions.pose


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class PhotoPoseError(ValueError):
    """The photo does not show a pose suitable for this operation."""


@dataclass(frozen=True)
class BodyProportions:
    shoulder: float
    torso: float
    hip: float

    def in_centimeters(self, height_cm: float) -> tuple[float, float, float]:
        if not math.isfinite(height_cm) or height_cm <= 0:
            raise ValueError("Height must be a positive, finite number.")
        return self.shoulder * height_cm, self.torso * height_cm, self.hip * height_cm


def _landmarks(image: np.ndarray) -> dict[str, tuple[float, float]]:

    h, w = image.shape[:2]
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    with mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
        result = pose.process(rgb)

    if not result.pose_landmarks:
        raise PhotoPoseError("Use a clear, front-facing photo that shows your head and feet.")

    lm = result.pose_landmarks.landmark

    def point(name: mp_pose.PoseLandmark) -> tuple[float, float]:
        item = lm[name.value]
        if item.visibility < 0.5 or not (0 <= item.x <= 1 and 0 <= item.y <= 1):
            raise PhotoPoseError("Keep your head, shoulders, hips, and both feet visible in the frame.")
        return item.x * w, item.y * h

    points = {
        "left_shoulder": point(mp_pose.PoseLandmark.LEFT_SHOULDER),
        "right_shoulder": point(mp_pose.PoseLandmark.RIGHT_SHOULDER),
        "left_hip": point(mp_pose.PoseLandmark.LEFT_HIP),
        "right_hip": point(mp_pose.PoseLandmark.RIGHT_HIP),
        "nose": point(mp_pose.PoseLandmark.NOSE),
        "left_heel": point(mp_pose.PoseLandmark.LEFT_HEEL),
        "right_heel": point(mp_pose.PoseLandmark.RIGHT_HEEL),
    }
    return points


def estimate_proportions(image: np.ndarray) -> BodyProportions:
    """Estimate body widths and torso length as fractions of standing height.

    The reference height calibrates pixels to centimeters using the vertical
    distance between the nose and heels, with a small head-top correction.
    """

    points = _landmarks(image)
    shoulder_px = _distance(points["left_shoulder"], points["right_shoulder"])
    hip_px = _distance(points["left_hip"], points["right_hip"])

    shoulder_mid = (
        (points["left_shoulder"][0] + points["right_shoulder"][0]) / 2,
        (points["left_shoulder"][1] + points["right_shoulder"][1]) / 2,
    )
    hip_mid = (
        (points["left_hip"][0] + points["right_hip"][0]) / 2,
        (points["left_hip"][1] + points["right_hip"][1]) / 2,
    )
    torso_px = _distance(shoulder_mid, hip_mid)
    heel_y = max(points["left_heel"][1], points["right_heel"][1])
    nose_y = points["nose"][1]
    if not nose_y < shoulder_mid[1] < hip_mid[1] < heel_y or min(shoulder_px, hip_px) <= 1:
        raise PhotoPoseError("Stand upright and face the camera with your whole body in the frame.")
    body_px = (heel_y - nose_y) * 1.08
    return BodyProportions(shoulder_px / body_px, torso_px / body_px, hip_px / body_px)


def estimate_measurements(image_path: str | Path, reference_height_cm: float) -> dict[str, str]:
    """Return formatted measurements and a generic size for the standalone CLI."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    shoulder_cm, torso_cm, hip_cm = estimate_proportions(image).in_centimeters(reference_height_cm)
    return {
        "shoulder_width": f"{shoulder_cm:.1f} cm",
        "torso_length": f"{torso_cm:.1f} cm",
        "hip_width": f"{hip_cm:.1f} cm",
        "recommended_size": _size_from_measurements(shoulder_cm, hip_cm),
    }


def _size_from_measurements(shoulder_cm: float, hip_cm: float) -> str:
    fit_width = max(shoulder_cm, hip_cm * 0.82)
    if fit_width < 37:
        return "S"
    if fit_width < 41:
        return "M"
    if fit_width < 45:
        return "L"
    return "XL"


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate body measurements from a full-body photo.")
    parser.add_argument("--image", required=True, help="Path to full-body image.")
    parser.add_argument("--height-cm", required=True, type=float, help="Reference height in centimeters.")
    args = parser.parse_args()

    print(json.dumps(estimate_measurements(args.image, args.height_cm), indent=2))


if __name__ == "__main__":
    main()
