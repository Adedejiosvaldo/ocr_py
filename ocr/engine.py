"""
RapidOCR wrapper that preserves word-level bounding boxes.

Supports both the legacy ``rapidocr-onnxruntime`` (1.x) and the newer
unified ``rapidocr`` (>=3.x) packages.  The unified package is required
to use PP-OCRv5 weights.

Public surface:
    OCRRunner.load() / .run(pil_image) -> PageLayout
    images_from_pdf(bytes)              -> list[PIL.Image.Image]
    render_pdf_page(bytes, idx)         -> PIL.Image.Image (single page)
    parse_rapidocr_output(raw)          -> list[Word]

Configuration (env vars):

    OCR_PDF_DPI              PDF render DPI (default 300).
    OCR_PDF_MAX_SIDE         Clamp any rendered page's longest side.

    -- Model overrides (optional) --
    OCR_DET_MODEL_PATH       Override detection model (.onnx).
    OCR_REC_MODEL_PATH       Override recognition model (.onnx).
    OCR_CLS_MODEL_PATH       Override angle-cls model (.onnx).
    OCR_REC_KEYS_PATH        Charset .txt (ppocrv5_dict.txt).  If you use
                             Paddle-exported v5 rec ONNX and omit this, the
                             engine downloads the dict once (see below).
    OCR_REC_KEYS_URL         Override URL for that download (air-gapped:
                             download manually and set OCR_REC_KEYS_PATH).
    OCR_MODEL_CACHE_DIR      Where to store ppocrv5_dict.txt (default
                             ~/.cache/python_ocr).
    OCR_OCR_VERSION          PP-OCRv5 / v5 / PP-OCRv4 / v4.  Passed to
                             RapidOCR as enums (Det/Rec/Cls aligned).
    OCR_MODEL_TYPE           server or mobile (affects downloaded defaults
                             and Cls branch for v5 text-line models).
    OCR_RAPIDOCR_CONFIG_PATH
                             Optional full RapidOCR ``config.yaml``; env
                             params are merged on top via ``params=``.

    -- Runtime --
    OCR_TEXT_SCORE           Minimum recognition score (default 0.5).
    OCR_USE_ANGLE_CLS        Enable angle-cls branch (default 1).
    OCR_THREADS_PER_WORKER   Maps to EngineConfig.onnxruntime intra/
                             inter op threads (default 1; set in main.py
                             before ORT import).
    OCR_TWO_SCALE            'auto' (default), 'on', or 'off'.
    OCR_TWO_SCALE_FACTOR     Upscale factor for 2nd pass (default 1.5).
    OCR_TWO_SCALE_MIN_SCORE  Below this avg score the 2nd pass runs in
                             auto mode (default 0.80).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from ocr.layout import PageLayout, Word
from ocr.preprocess import prepare_for_ocr, clamp_image_side, MAX_IMAGE_SIDE


logger = logging.getLogger(__name__)


PDF_DPI = int(os.getenv("OCR_PDF_DPI", "300"))
PDF_MAX_SIDE = int(os.getenv("OCR_PDF_MAX_SIDE", str(MAX_IMAGE_SIDE)))

TWO_SCALE_MODE = os.getenv("OCR_TWO_SCALE", "auto").lower()
TWO_SCALE_FACTOR = float(os.getenv("OCR_TWO_SCALE_FACTOR", "1.5"))
TWO_SCALE_MIN_SCORE = float(os.getenv("OCR_TWO_SCALE_MIN_SCORE", "0.80"))


# ---------------------------------------------------------------------------
# RapidOCR output parsing
# ---------------------------------------------------------------------------


def _bbox_from_points(points: Any) -> Optional[tuple[float, float, float, float]]:
    """
    Convert a RapidOCR polygon (list of 4 [x, y] pairs, or a flat
    [x1, y1, x2, y2, x3, y3, x4, y4]) into an axis-aligned bbox.
    """
    if points is None:
        return None
    try:
        arr = np.asarray(points, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim == 1 and arr.size == 8:
        arr = arr.reshape(4, 2)
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 2:
        return None
    x1 = float(arr[:, 0].min())
    y1 = float(arr[:, 1].min())
    x2 = float(arr[:, 0].max())
    y2 = float(arr[:, 1].max())
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def parse_rapidocr_output(output: Any) -> list[Word]:
    """
    Normalise the shape-variable RapidOCR output into ``list[Word]``.
    Handles:
      * ``(ocr_results, elapsed)`` tuple wrappers
      * standard ``[[box, text, score], ...]`` lists
      * dict outputs with ``txts``/``boxes``/``scores``
      * object outputs with ``boxes``/``txts``/``scores`` attrs
    """
    if isinstance(output, tuple) and len(output) >= 1:
        output = output[0]

    words: list[Word] = []

    if output is None:
        return words

    # Object style (both legacy wrappers and the unified RapidOCROutput
    # fall here).  Note: boxes/scores can be numpy arrays, so we must
    # avoid ``arr or []`` (numpy raises on bool of multi-element array).
    if hasattr(output, "txts") and hasattr(output, "boxes"):
        raw_boxes = getattr(output, "boxes", None)
        raw_txts = getattr(output, "txts", None)
        raw_scores = getattr(output, "scores", None)
        boxes = list(raw_boxes) if raw_boxes is not None else []
        txts = list(raw_txts) if raw_txts is not None else []
        scores = list(raw_scores) if raw_scores is not None else []
        for i, txt in enumerate(txts):
            text = str(txt).strip()
            if not text:
                continue
            bbox = _bbox_from_points(boxes[i]) if i < len(boxes) else None
            if bbox is None:
                continue
            try:
                score = float(scores[i]) if i < len(scores) else 0.0
            except (TypeError, ValueError):
                score = 0.0
            x1, y1, x2, y2 = bbox
            words.append(Word(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=score))
        return words

    # Standard list style.
    if isinstance(output, list):
        for item in output:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                box, text, score = item[0], item[1], item[2]
                text = str(text).strip()
                if not text:
                    continue
                bbox = _bbox_from_points(box)
                if bbox is None:
                    continue
                x1, y1, x2, y2 = bbox
                try:
                    s = float(score)
                except (TypeError, ValueError):
                    s = 0.0
                words.append(Word(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=s))
            elif isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                bbox = _bbox_from_points(item.get("box") or item.get("bbox"))
                if bbox is None:
                    continue
                x1, y1, x2, y2 = bbox
                try:
                    s = float(item.get("score") or 0.0)
                except (TypeError, ValueError):
                    s = 0.0
                words.append(Word(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=s))
        return words

    # Dict style.
    if isinstance(output, dict):
        boxes = output.get("boxes") or []
        txts = output.get("txts") or output.get("texts") or []
        scores = output.get("scores") or []
        for i, txt in enumerate(txts):
            text = str(txt).strip()
            if not text:
                continue
            bbox = _bbox_from_points(boxes[i]) if i < len(boxes) else None
            if bbox is None:
                continue
            x1, y1, x2, y2 = bbox
            try:
                s = float(scores[i]) if i < len(scores) else 0.0
            except (TypeError, ValueError):
                s = 0.0
            words.append(Word(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=s))
        return words

    return words


# ---------------------------------------------------------------------------
# Word-level merging across two OCR passes (IoU-based)
# ---------------------------------------------------------------------------


def _iou(a: Word, b: Word) -> float:
    inter_x1 = max(a.x1, b.x1)
    inter_y1 = max(a.y1, b.y1)
    inter_x2 = min(a.x2, b.x2)
    inter_y2 = min(a.y2, b.y2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def _scale_word(w: Word, factor: float) -> Word:
    """Divide bbox coords by ``factor`` to map back to 1x coordinate space."""
    if factor == 1.0:
        return w
    return Word(
        text=w.text,
        x1=w.x1 / factor,
        y1=w.y1 / factor,
        x2=w.x2 / factor,
        y2=w.y2 / factor,
        score=w.score,
    )


def merge_word_lists(
    base: list[Word],
    extra: list[Word],
    iou_threshold: float = 0.5,
) -> list[Word]:
    """
    Merge two passes of OCR over the same image.

    * For every pair of words with ``IoU >= iou_threshold`` we keep the
      one with the higher recognition score and drop the other.
    * Tokens in ``extra`` without a base match are appended (they
      represent text only the higher-scale pass could read).
    """
    if not extra:
        return base
    if not base:
        return extra

    used_extra: set[int] = set()
    merged: list[Word] = []
    for bw in base:
        best_j = -1
        best_iou = 0.0
        for j, ew in enumerate(extra):
            if j in used_extra:
                continue
            iou = _iou(bw, ew)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_j >= 0 and best_iou >= iou_threshold:
            used_extra.add(best_j)
            ew = extra[best_j]
            merged.append(bw if bw.score >= ew.score else ew)
        else:
            merged.append(bw)
    for j, ew in enumerate(extra):
        if j not in used_extra:
            merged.append(ew)
    return merged


# ---------------------------------------------------------------------------
# Engine wrapper
# ---------------------------------------------------------------------------


def _legacy_kwargs() -> dict[str, Any]:
    """Build ``RapidOCR(**kwargs)`` for legacy rapidocr-onnxruntime 1.x."""
    kw: dict[str, Any] = {}
    det = os.getenv("OCR_DET_MODEL_PATH")
    rec = os.getenv("OCR_REC_MODEL_PATH")
    cls = os.getenv("OCR_CLS_MODEL_PATH")
    if det:
        kw["det_model_path"] = det
    if rec:
        kw["rec_model_path"] = rec
    if cls:
        kw["cls_model_path"] = cls
    score = os.getenv("OCR_TEXT_SCORE")
    if score:
        try:
            kw["text_score"] = float(score)
        except ValueError:
            pass
    use_cls = os.getenv("OCR_USE_ANGLE_CLS")
    if use_cls is not None:
        kw["use_angle_cls"] = use_cls != "0"
    return kw


def _parse_ocr_version_str(raw: Optional[str]) -> Any:
    """Map env text to :class:`rapidocr.utils.typings.OCRVersion`."""
    from rapidocr.utils.typings import OCRVersion  # type: ignore

    if not raw or not str(raw).strip():
        return None
    s = str(raw).strip().lower().replace("-", "").replace(" ", "")
    if s in ("ppocrv5", "v5", "5", "ocrv5"):
        return OCRVersion.PPOCRV5
    if s in ("ppocrv4", "v4", "4", "ocrv4"):
        return OCRVersion.PPOCRV4
    logger.warning("Unknown OCR_OCR_VERSION=%r; ignoring", raw)
    return None


def _parse_model_type_str(raw: Optional[str]) -> Any:
    from rapidocr.utils.typings import ModelType  # type: ignore

    if not raw or not str(raw).strip():
        return None
    s = str(raw).strip().lower()
    if s == "server":
        return ModelType.SERVER
    if s == "mobile":
        return ModelType.MOBILE
    logger.warning("Unknown OCR_MODEL_TYPE=%r; ignoring", raw)
    return None


def _infer_ocr_version_from_paths() -> Any:
    """Detect PP-OCRv5 vs v4 from custom ``*_MODEL_PATH`` file names."""
    from rapidocr.utils.typings import OCRVersion  # type: ignore

    for key in ("OCR_DET_MODEL_PATH", "OCR_REC_MODEL_PATH", "OCR_CLS_MODEL_PATH"):
        p = (os.getenv(key) or "").lower()
        if "ocrv5" in p or "_v5_" in p or "pp-ocrv5" in p:
            return OCRVersion.PPOCRV5
        if "ocrv4" in p or "_v4_" in p or "pp-ocrv4" in p:
            return OCRVersion.PPOCRV4
    return None


def _infer_model_type_from_paths() -> Any:
    from rapidocr.utils.typings import ModelType  # type: ignore

    for key in ("OCR_DET_MODEL_PATH", "OCR_REC_MODEL_PATH", "OCR_CLS_MODEL_PATH"):
        p = (os.getenv(key) or "").lower()
        if "server" in p:
            return ModelType.SERVER
        if "mobile" in p:
            return ModelType.MOBILE
    return None


# RapidOCR's ONNX manifest omits ``dict_url`` for ``ch_PP-OCRv5_rec_server``,
# and Paddle-exported v5 rec ONNX often has no ``character`` metadata — so
# TextRecognizer must load an external ``ppocrv5_dict.txt``.
_DEFAULT_V5_REC_DICT_URL = (
    "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.8.0/"
    "paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_server/ppocrv5_dict.txt"
)


def _ensure_ppocrv5_charset_file() -> str:
    """
    Download the PP-OCRv5 Chinese charset once into a cache directory and
    return its path.  Override URL with ``OCR_REC_KEYS_URL``; override
    cache root with ``OCR_MODEL_CACHE_DIR``.
    """
    cache_root = Path(
        os.getenv("OCR_MODEL_CACHE_DIR", str(Path.home() / ".cache" / "python_ocr"))
    ).expanduser()
    cache_root.mkdir(parents=True, exist_ok=True)
    dest = cache_root / "ppocrv5_dict.txt"
    if dest.is_file() and dest.stat().st_size > 100:
        return str(dest.resolve())

    url = os.getenv("OCR_REC_KEYS_URL", _DEFAULT_V5_REC_DICT_URL)
    logger.info("Downloading PP-OCRv5 charset for custom rec ONNX: %s -> %s", url, dest)
    import requests

    resp = requests.get(url, timeout=180)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return str(dest.resolve())


def _unified_params() -> dict[str, Any]:
    """
    Build the ``params={...}`` dict accepted by the unified ``rapidocr``
    package (>=3.x).  ``ocr_version`` and ``model_type`` must be proper
    Enum instances — plain strings raise ``TypeError`` inside RapidOCR.
    """
    from rapidocr.utils.typings import OCRVersion, ModelType  # type: ignore

    params: dict[str, Any] = {}

    det = os.getenv("OCR_DET_MODEL_PATH")
    rec = os.getenv("OCR_REC_MODEL_PATH")
    cls = os.getenv("OCR_CLS_MODEL_PATH")
    rec_keys = os.getenv("OCR_REC_KEYS_PATH")

    if det:
        params["Det.model_path"] = det
    if rec:
        params["Rec.model_path"] = rec
    if cls:
        params["Cls.model_path"] = cls
    if rec_keys:
        params["Rec.rec_keys_path"] = rec_keys

    ocr_ver = _parse_ocr_version_str(os.getenv("OCR_OCR_VERSION"))
    if ocr_ver is None:
        ocr_ver = _infer_ocr_version_from_paths()

    model_type = _parse_model_type_str(os.getenv("OCR_MODEL_TYPE"))
    if model_type is None:
        model_type = _infer_model_type_from_paths()

    if ocr_ver is not None:
        params["Det.ocr_version"] = ocr_ver
        params["Rec.ocr_version"] = ocr_ver
        # v5 uses text-line orientation cls; keep Cls in the same family
        # so RapidOCR pulls the LCNet ori model instead of v4 angle cls.
        if ocr_ver == OCRVersion.PPOCRV5:
            params["Cls.ocr_version"] = ocr_ver
            if model_type is not None:
                params["Cls.model_type"] = model_type
    if model_type is not None:
        params["Det.model_type"] = model_type
        params["Rec.model_type"] = model_type

    try:
        thr = int(os.getenv("OCR_THREADS_PER_WORKER", "1"))
    except ValueError:
        thr = 1
    if thr >= 1:
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = thr
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1

    score = os.getenv("OCR_TEXT_SCORE")
    if score:
        try:
            params["Global.text_score"] = float(score)
        except ValueError:
            pass

    # Custom Paddle v5 rec ONNX: no embedded charset + RapidOCR cannot look up
    # dict_url for onnxruntime.PP-OCRv5.rec.ch_PP-OCRv5_rec_server.
    if (
        ocr_ver == OCRVersion.PPOCRV5
        and rec
        and "Rec.rec_keys_path" not in params
    ):
        params["Rec.rec_keys_path"] = _ensure_ppocrv5_charset_file()

    return params


class OCRRunner:
    """Lazily-loaded RapidOCR wrapper with optional two-scale fusion.

    Prefers the unified ``rapidocr`` (>=3.x) package; falls back to the
    legacy ``rapidocr_onnxruntime`` only if the new one is not
    installed.  The unified package is required for PP-OCRv5 weights.
    """

    def __init__(self) -> None:
        self._engine: Any = None
        self._use_cls: bool = os.getenv("OCR_USE_ANGLE_CLS", "1") != "0"
        self._flavor: str = ""  # "unified" | "legacy"

    def _load_unified(self) -> bool:
        try:
            from rapidocr import RapidOCR  # type: ignore
        except ImportError:
            return False
        cfg_env = os.getenv("OCR_RAPIDOCR_CONFIG_PATH")
        config_path: Optional[str] = None
        if cfg_env:
            p = Path(cfg_env).expanduser()
            if p.is_file():
                config_path = str(p.resolve())
            else:
                logger.warning("OCR_RAPIDOCR_CONFIG_PATH not found: %s", cfg_env)

        params = _unified_params()
        log_keys = {k: v for k, v in params.items() if "model" in k or "ocr_version" in k or "EngineConfig" in k}
        logger.info(
            "Loading RapidOCR (unified); config_path=%s; overrides=%s",
            config_path or "(default)",
            log_keys or params or "(none)",
        )
        try:
            if config_path:
                self._engine = RapidOCR(config_path=config_path, params=params or None)
            elif params:
                self._engine = RapidOCR(params=params)
            else:
                self._engine = RapidOCR()
        except Exception:
            if params:
                logger.exception(
                    "Unified RapidOCR init failed (config_path=%s, params=%s)",
                    config_path,
                    list(params),
                )
                raise
            logger.exception("Unified RapidOCR init failed with empty params; retrying defaults")
            self._engine = RapidOCR()
        self._flavor = "unified"
        logger.info("RapidOCR (unified) loaded.")
        return True

    def _load_legacy(self) -> bool:
        try:
            from rapidocr_onnxruntime import RapidOCR  # type: ignore
        except ImportError:
            return False
        kw = _legacy_kwargs()
        logger.info(
            "Loading rapidocr-onnxruntime (legacy); overrides=%s",
            {k: v for k, v in kw.items() if "model" in k},
        )
        try:
            self._engine = RapidOCR(**kw)
        except TypeError:
            logger.warning("Legacy RapidOCR rejected kwargs %s; falling back to defaults", list(kw))
            self._engine = RapidOCR()
        self._flavor = "legacy"
        logger.info("RapidOCR (legacy) loaded.")
        return True

    def load(self) -> None:
        if self._engine is not None:
            return
        if self._load_unified():
            return
        if self._load_legacy():
            return
        raise RuntimeError(
            "Neither 'rapidocr' nor 'rapidocr_onnxruntime' is installed. "
            "Run: pip install rapidocr onnxruntime"
        )

    def unload(self) -> None:
        self._engine = None

    @property
    def loaded(self) -> bool:
        return self._engine is not None

    # ------------------------------------------------------------------
    # Internal OCR at a specific scale
    # ------------------------------------------------------------------

    def _ocr_array(self, arr: np.ndarray) -> list[Word]:
        if self._engine is None:
            raise RuntimeError("OCR engine not loaded; call load() first")
        if self._flavor == "unified":
            raw_output = self._engine(
                arr,
                use_det=True,
                use_cls=self._use_cls,
                use_rec=True,
            )
        else:
            raw_output = self._engine(arr)
        return parse_rapidocr_output(raw_output)

    def _should_rerun_higher_scale(self, first_pass: list[Word]) -> bool:
        """Decide whether a second, higher-scale pass is warranted."""
        mode = TWO_SCALE_MODE
        if mode == "off":
            return False
        if mode == "on":
            return True
        # auto
        if not first_pass:
            return True
        avg = sum(w.score for w in first_pass) / len(first_pass)
        if avg < TWO_SCALE_MIN_SCORE:
            return True
        heights = [w.h for w in first_pass if w.h > 0]
        if heights:
            heights.sort()
            median_h = heights[len(heights) // 2]
            # Text runs below ~18 px tend to benefit from 1.5x upscaling.
            if median_h < 18.0:
                return True
        return False

    # ------------------------------------------------------------------
    # Public run: preprocess + OCR (+ optional 2nd pass) + layout build
    # ------------------------------------------------------------------

    def run(self, image: Image.Image, page: int = 1) -> PageLayout:
        if self._engine is None:
            raise RuntimeError("OCR engine not loaded; call load() first")

        prepped = prepare_for_ocr(image)
        base_arr = np.array(prepped)
        first_words = self._ocr_array(base_arr)

        if self._should_rerun_higher_scale(first_words) and TWO_SCALE_FACTOR > 1.0:
            logger.info(
                "Two-scale OCR: running second pass at %.2fx "
                "(first-pass words=%d, avg_score=%.3f)",
                TWO_SCALE_FACTOR,
                len(first_words),
                (sum(w.score for w in first_words) / len(first_words)) if first_words else 0.0,
            )
            try:
                scaled = prepped.resize(
                    (
                        max(1, int(prepped.size[0] * TWO_SCALE_FACTOR)),
                        max(1, int(prepped.size[1] * TWO_SCALE_FACTOR)),
                    ),
                    Image.BICUBIC,
                )
                scaled_arr = np.array(scaled)
                scaled_words = self._ocr_array(scaled_arr)
                # Map 2x/1.5x words back to 1x coords before merging.
                scaled_back = [_scale_word(w, TWO_SCALE_FACTOR) for w in scaled_words]
                merged = merge_word_lists(first_words, scaled_back)
            except Exception:
                logger.exception("Two-scale second pass failed; using first pass only")
                merged = first_words
        else:
            merged = first_words

        width, height = prepped.size
        return PageLayout.build(page=page, width=width, height=height, words=merged)


# ---------------------------------------------------------------------------
# PDF rendering
# ---------------------------------------------------------------------------


def images_from_pdf(data: bytes) -> list[Image.Image]:
    """
    Render every PDF page to a PIL Image at ``OCR_PDF_DPI``, clamping any
    page that ends up larger than ``OCR_PDF_MAX_SIDE`` on its longest
    side (keeps CPU OCR predictable on huge pages).
    """
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    out: list[Image.Image] = []
    scale = PDF_DPI / 72.0
    for i in range(len(pdf)):
        page = pdf[i]
        bitmap = page.render(scale=scale)
        img = bitmap.to_pil()
        out.append(clamp_image_side(img, PDF_MAX_SIDE))
    return out


def pdf_page_count(data: bytes) -> int:
    """Return the number of pages in a PDF without rendering them."""
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    return len(pdf)


def render_pdf_page(data: bytes, page_idx: int) -> Image.Image:
    """
    Render a single PDF page (0-indexed) to a PIL Image.

    Used by worker processes so each page can be rasterised
    independently instead of streaming the whole rendered PDF through
    ``pickle``.
    """
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument(data)
    if page_idx < 0 or page_idx >= len(pdf):
        raise IndexError(f"page_idx {page_idx} out of range (pages={len(pdf)})")
    scale = PDF_DPI / 72.0
    page = pdf[page_idx]
    bitmap = page.render(scale=scale)
    img = bitmap.to_pil()
    return clamp_image_side(img, PDF_MAX_SIDE)
