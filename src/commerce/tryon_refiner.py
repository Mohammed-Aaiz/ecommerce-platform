"""Runtime of the opt-in VITON-HD try-on research model."""

import logging
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from src.commerce.catalog import ROOT


MODEL_SIZE = 128
MODEL_PATH = ROOT / "models" / "tryon_refiner_viton_hd.onnx"
logger = logging.getLogger(__name__)


def crop_box(alpha: np.ndarray) -> tuple[int, int, int, int] | None:
    x, y, width, height = cv2.boundingRect((alpha > .08).astype(np.uint8))
    if min(width, height) < 8:
        return None
    padding = max(3, round(max(width, height) * .10))
    return (
        max(0, x - padding), max(0, y - padding),
        min(alpha.shape[1], x + width + padding), min(alpha.shape[0], y + height + padding),
    )


def crop_inputs(baseline: np.ndarray, alpha: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = box
    size = (MODEL_SIZE, MODEL_SIZE)
    rgb = cv2.resize(baseline[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)[:, :, ::-1]
    mask = cv2.resize(alpha[y1:y2, x1:x2], size, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(np.dstack((rgb.astype(np.float32) / 255, mask)).transpose(2, 0, 1))


@lru_cache(maxsize=2)
def session_for(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def refine(baseline: np.ndarray, alpha: np.ndarray, session: ort.InferenceSession) -> np.ndarray:
    box = crop_box(alpha)
    if box is None:
        return baseline
    x1, y1, x2, y2 = box
    inputs = crop_inputs(baseline, alpha, box)
    residual = session.run(["residual"], {"preview": inputs[None]})[0][0]
    delta_bgr = residual[::-1].transpose(1, 2, 0)
    delta_bgr = cv2.resize(delta_bgr, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
    mask = alpha[y1:y2, x1:x2, None]
    roi = baseline[y1:y2, x1:x2].astype(np.float32) + 255 * mask * delta_bgr
    result = baseline.copy()
    result[y1:y2, x1:x2] = np.rint(roi).clip(0, 255).astype(np.uint8)
    return result


def research_preview(baseline: np.ndarray, alpha: np.ndarray) -> np.ndarray | None:
    if os.getenv("VIRTUALWEAR_RESEARCH_TRYON") != "1":
        return None
    path = Path(os.getenv("VIRTUALWEAR_TRYON_MODEL", str(MODEL_PATH)))
    if not path.is_file():
        return None
    try:
        return refine(baseline, alpha, session_for(path))
    except Exception:
        logger.exception("Research try-on renderer failed")
        return None
