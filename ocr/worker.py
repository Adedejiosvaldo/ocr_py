"""
Process-pool worker helpers.

Each worker lazily loads its own :class:`OCRRunner` on first use - ONNX
Runtime and the detection/recognition models are not safe to share
across processes, so the pool is effectively "one RapidOCR per worker".

The entry points return ``dict`` (pydantic ``model_dump()``) because
:class:`VehicleLicenseResult` pickles fine but returning dicts keeps
the cross-process boundary small and schema-compatible.
"""

from __future__ import annotations

import io
import logging
import os
from typing import Any, Optional

from PIL import Image


logger = logging.getLogger("ocr.worker")


_runner: Optional[Any] = None  # lazy per-process OCRRunner


def _get_runner():
    """Lazy-init the per-worker RapidOCR engine."""
    global _runner
    if _runner is None:
        from ocr.engine import OCRRunner
        _runner = OCRRunner()
        _runner.load()
        logger.info("OCR worker %s ready", os.getpid())
    return _runner


def _blank(page: int) -> dict:
    return {
        "page": page,
        "rawText": "[Blank page]",
        "confidence": 0.0,
        "fieldConfidence": {},
        "warnings": [],
    }


def _parse(layout, page: int, reconcile: bool) -> dict:
    if reconcile:
        from ocr.reconcile import parse_reconciled
        result = parse_reconciled(layout, page=page)
    else:
        from ocr.extractors import parse_vehicle_license
        result = parse_vehicle_license(layout, page=page)
    return result.model_dump()


# ---------------------------------------------------------------------------
# Public entry points (must be top-level / picklable)
# ---------------------------------------------------------------------------


def process_pdf_page(pdf_bytes: bytes, page_idx: int, reconcile: bool = True) -> dict:
    """
    Rasterise PDF page ``page_idx`` (0-based) and extract fields.
    Returns a ``dict`` matching :class:`VehicleLicenseResult`.
    """
    from ocr.engine import render_pdf_page

    page_num = page_idx + 1
    try:
        img = render_pdf_page(pdf_bytes, page_idx)
    except Exception as err:  # noqa: BLE001
        logger.exception("render_pdf_page(%d) failed", page_idx)
        return {
            "page": page_num,
            "rawText": f"[Error rendering page: {err}]",
            "confidence": 0.0,
            "fieldConfidence": {},
            "warnings": [f"render_error:{err!s}"],
        }

    try:
        runner = _get_runner()
        layout = runner.run(img, page=page_num)
        if not layout.words:
            return _blank(page_num)
        return _parse(layout, page_num, reconcile)
    except Exception as err:  # noqa: BLE001
        logger.exception("OCR on page %d failed", page_num)
        return {
            "page": page_num,
            "rawText": f"[Error processing page: {err}]",
            "confidence": 0.0,
            "fieldConfidence": {},
            "warnings": [f"ocr_error:{err!s}"],
        }


def process_image_bytes(image_bytes: bytes, reconcile: bool = True) -> dict:
    """Decode an image from bytes and extract fields."""
    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as err:  # noqa: BLE001
        logger.exception("Image decode failed")
        return {
            "page": 1,
            "rawText": f"[Error decoding image: {err}]",
            "confidence": 0.0,
            "fieldConfidence": {},
            "warnings": [f"decode_error:{err!s}"],
        }

    try:
        runner = _get_runner()
        layout = runner.run(img, page=1)
        if not layout.words:
            return _blank(1)
        return _parse(layout, 1, reconcile)
    except Exception as err:  # noqa: BLE001
        logger.exception("OCR on image failed")
        return {
            "page": 1,
            "rawText": f"[Error processing image: {err}]",
            "confidence": 0.0,
            "fieldConfidence": {},
            "warnings": [f"ocr_error:{err!s}"],
        }
