"""Validate and decode shopper photo bytes without writing files."""

from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError


class InvalidPhoto(ValueError):
    pass


def decode_photo(upload: bytes) -> np.ndarray:
    try:
        with Image.open(BytesIO(upload), formats=["JPEG", "PNG"]) as image:
            if image.width * image.height > 20_000_000:
                raise InvalidPhoto("Choose a photo with no more than 20 megapixels.")
            image = ImageOps.exif_transpose(image)
            image.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
            return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidPhoto("Choose a readable JPEG or PNG photo.") from exc
