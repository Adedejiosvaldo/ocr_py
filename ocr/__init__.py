"""
Layout-aware OCR pipeline for Nigerian vehicle licenses.

Public surface:

    from ocr.engine     import OCRRunner, images_from_pdf, render_pdf_page
    from ocr.layout     import PageLayout, Word
    from ocr.extractors import (
        parse_vehicle_license, extract_all_fields,
        build_result_from_fields, FieldResult, VehicleLicenseResult,
    )
    from ocr.reconcile  import parse_reconciled, split_into_halves, merge_field
    from ocr.worker     import process_pdf_page, process_image_bytes
"""

from ocr.layout import PageLayout, Word
from ocr.extractors import (
    FieldResult,
    VehicleLicenseResult,
    build_result_from_fields,
    extract_all_fields,
    parse_vehicle_license,
)
from ocr.reconcile import merge_field, parse_reconciled, split_into_halves

__all__ = [
    "PageLayout",
    "Word",
    "FieldResult",
    "VehicleLicenseResult",
    "parse_vehicle_license",
    "extract_all_fields",
    "build_result_from_fields",
    "parse_reconciled",
    "split_into_halves",
    "merge_field",
]
