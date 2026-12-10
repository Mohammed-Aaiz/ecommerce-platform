"""Compatibility entry point for callers of the original try-on module."""

from src.measurement.body_measure import PhotoPoseError
from src.tryon.engine import try_on as render


def try_on(person_path, garment_path, output_path="outputs/result.png"):
    try:
        return render(person_path, garment_path, output_path, garment_type="top")
    except PhotoPoseError:
        return None
