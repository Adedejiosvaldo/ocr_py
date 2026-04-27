"""
OpenCV-based preprocessing for vehicle-license scans.

Public surface:
    prepare_for_ocr(pil_image) -> PIL.Image.Image
    clamp_pdf_size(pil_image, max_side) -> PIL.Image.Image

Each step is gated so clean scans are not degraded.  The pipeline
operates on a numpy array internally and returns a PIL RGB image that
RapidOCR can consume directly.
"""

from __future__ import annotations

import logging
import math
import os

import cv2
import numpy as np
from PIL import Image


logger = logging.getLogger(__name__)


MAX_IMAGE_SIDE = int(os.getenv("OCR_MAX_IMAGE_SIDE", "3500"))
MIN_TEXT_HEIGHT = int(os.getenv("OCR_MIN_TEXT_HEIGHT", "18"))
ENABLE_DESKEW = os.getenv("OCR_ENABLE_DESKEW", "1") != "0"
ENABLE_DENOISE = os.getenv("OCR_ENABLE_DENOISE", "1") != "0"
ENABLE_THRESHOLD = os.getenv("OCR_ENABLE_THRESHOLD", "0") != "0"
ENABLE_UPSCALE = os.getenv("OCR_ENABLE_UPSCALE", "1") != "0"
# CLAHE (Contrast Limited Adaptive Histogram Equalisation) improves local
# contrast on scanned vehicle-license stickers where an emblem is printed
# over the chassis/VIN text.  Applied before deskew on low-contrast images.
ENABLE_CLAHE = os.getenv("OCR_ENABLE_CLAHE", "1") != "0"
_CLAHE_STD_THRESHOLD = float(os.getenv("OCR_CLAHE_STD_THRESHOLD", "60.0"))
_CLAHE_CLIP = float(os.getenv("OCR_CLAHE_CLIP", "2.0"))
_CLAHE_TILE = int(os.getenv("OCR_CLAHE_TILE", "8"))


# ---------------------------------------------------------------------------
# Size clamping
# ---------------------------------------------------------------------------


def clamp_image_side(image: Image.Image, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    """Downscale so the longest side is <= ``max_side`` px."""
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / longest
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


# ---------------------------------------------------------------------------
# Individual steps
# ---------------------------------------------------------------------------


def _to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _denoise(gray: np.ndarray) -> np.ndarray:
    try:
        return cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
    except cv2.error as exc:  # pragma: no cover - defensive
        logger.debug("denoise failed: %s", exc)
        return gray


def _estimate_skew_angle(gray: np.ndarray) -> float:
    """
    Estimate skew via the minAreaRect of the largest dark-pixel cluster.
    Returns an angle in degrees in (-45, 45].  0 indicates no skew.
    """
    # Invert so text is white on black (text pixels are the 'foreground').
    inv = cv2.bitwise_not(gray)
    _, thresh = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 500:
        return 0.0
    try:
        rect = cv2.minAreaRect(coords.astype(np.float32))
    except cv2.error:  # pragma: no cover - defensive
        return 0.0
    angle = rect[-1]
    # minAreaRect returns angle in [-90, 0); convert to (-45, 45].
    if angle < -45:
        angle = 90 + angle
    return float(angle)


def _deskew(gray: np.ndarray) -> tuple[np.ndarray, float]:
    if not ENABLE_DESKEW:
        return gray, 0.0
    angle = _estimate_skew_angle(gray)
    if abs(angle) < 0.5 or math.isnan(angle):
        return gray, angle
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        gray,
        m,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return rotated, angle


def _clahe_enhance(gray: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE to boost local contrast in low-contrast scans.

    Particularly effective on Nigerian vehicle-license stickers where the
    coat-of-arms emblem is printed directly over the chassis/VIN text,
    making the underlying characters nearly invisible at normal contrast.
    Only applied when the image standard deviation is below the configured
    threshold (default 60) — high-contrast scans are left unchanged.
    """
    if not ENABLE_CLAHE:
        return gray
    stddev = float(gray.std())
    if stddev >= _CLAHE_STD_THRESHOLD:
        return gray
    try:
        clahe = cv2.createCLAHE(
            clipLimit=_CLAHE_CLIP,
            tileGridSize=(_CLAHE_TILE, _CLAHE_TILE),
        )
        return clahe.apply(gray)
    except cv2.error as exc:  # pragma: no cover - defensive
        logger.debug("CLAHE failed: %s", exc)
        return gray


def _adaptive_threshold(gray: np.ndarray) -> np.ndarray:
    # Only binarise if contrast is low (stddev small).  Printed documents
    # usually benefit; phone photos of glossy stock can be hurt.
    stddev = float(gray.std())
    if stddev > 70:
        return gray
    try:
        return cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            15,
        )
    except cv2.error as exc:  # pragma: no cover - defensive
        logger.debug("adaptiveThreshold failed: %s", exc)
        return gray


def _estimate_median_text_height(gray: np.ndarray) -> float:
    """
    Rough median height of text-like connected components.  Used only
    to decide whether to 2x-upscale before OCR.
    """
    inv = cv2.bitwise_not(gray)
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    num, _, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    heights: list[int] = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < 20 or h < 5 or h > gray.shape[0] * 0.2:
            continue
        if w > gray.shape[1] * 0.5:
            continue
        heights.append(int(h))
    if not heights:
        return 0.0
    heights.sort()
    return float(heights[len(heights) // 2])


def _maybe_upscale(gray: np.ndarray) -> np.ndarray:
    if not ENABLE_UPSCALE:
        return gray
    median_h = _estimate_median_text_height(gray)
    if median_h == 0 or median_h >= MIN_TEXT_HEIGHT:
        return gray
    h, w = gray.shape[:2]
    # Make sure 2x does not push us past MAX_IMAGE_SIDE.
    if max(h, w) * 2 > MAX_IMAGE_SIDE:
        return gray
    return cv2.resize(gray, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def prepare_for_ocr(image: Image.Image) -> Image.Image:
    """
    Apply the full preprocessing pipeline.  Returns an RGB PIL image.

    Steps (each individually gated):
        1. Clamp longest side to MAX_IMAGE_SIDE.
        2. Convert to grayscale.
        3. Denoise (fastNlMeansDenoising).
        4. CLAHE contrast enhancement if stddev < OCR_CLAHE_STD_THRESHOLD.
        5. Deskew if estimated angle > 0.5 deg.
        6. Adaptive threshold if stddev < 70 (low-contrast only).
        7. 2x upscale if median text height < MIN_TEXT_HEIGHT.
    """
    image = image.convert("RGB")
    image = clamp_image_side(image, MAX_IMAGE_SIDE)

    arr = np.array(image)  # RGB
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    gray = _to_gray(bgr)

    if ENABLE_DENOISE:
        gray = _denoise(gray)

    # CLAHE before deskew: improved local contrast helps the skew estimator
    # find text edges more reliably as well as benefiting OCR directly.
    gray = _clahe_enhance(gray)

    gray, _angle = _deskew(gray)

    if ENABLE_THRESHOLD:
        gray = _adaptive_threshold(gray)

    gray = _maybe_upscale(gray)

    # RapidOCR accepts grayscale via 3-channel stacking.
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return Image.fromarray(rgb)
