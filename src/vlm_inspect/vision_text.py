"""Locate text with macOS Vision: fast, local, and reliable on dense screens.

It merges or trims text that collides, so its boxes cannot be used to find overlaps.
"""

from __future__ import annotations

from io import BytesIO

import objc
import Vision
from Foundation import NSData
from PIL import Image

from vlm_inspect.layout import Element


def locate_text(image: Image.Image) -> list[Element]:
    """Return each line of text with its box in image pixels. Raises RuntimeError on failure."""
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    png = buffer.getvalue()
    with objc.autorelease_pool():
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        request.setUsesLanguageCorrection_(False)  # keep file names and versions as written
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(
            NSData.dataWithBytes_length_(png, len(png)), None
        )
        ok, error = handler.performRequests_error_([request], None)
        if not ok:
            raise RuntimeError(f"text recognition failed: {error}")
        elements = []
        for observation in request.results() or []:
            candidates = observation.topCandidates_(1)
            if not candidates:
                continue
            box = observation.boundingBox()  # fractions, measured from the bottom left
            left, top = box.origin.x, 1 - box.origin.y - box.size.height
            elements.append(Element(str(candidates[0].string()), (
                max(0, left * image.width),
                max(0, top * image.height),
                min(image.width, (left + box.size.width) * image.width),
                min(image.height, (top + box.size.height) * image.height),
            )))
        return elements
