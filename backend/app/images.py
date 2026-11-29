"""Turns whatever a visitor uploads into a modest JPEG the endpoint can take."""

from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError

# Refuse absurdly large images before decoding them (a "decompression bomb").
Image.MAX_IMAGE_PIXELS = 50_000_000


class BadImage(ValueError):
    """The upload is not an image this app can read."""


def prepare(data: bytes, max_side: int) -> bytes:
    """Returns the image as an upright RGB JPEG, at most max_side pixels long."""
    if not data:
        raise BadImage("Choose a photo to check.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image)  # respect phone camera rotation
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            out = io.BytesIO()
            image.save(out, format="JPEG", quality=90)
            return out.getvalue()
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        raise BadImage("That file isn't a photo this app can read. Use a JPEG, PNG or WebP.") from error


def tiny_image() -> bytes:
    """A small grey square, used to wake the endpoint."""
    out = io.BytesIO()
    Image.new("RGB", (32, 32), (128, 128, 128)).save(out, format="JPEG")
    return out.getvalue()
