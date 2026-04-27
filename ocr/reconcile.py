"""
Cross-receipt reconciliation.

Nigerian vehicle licenses are printed so that the same fields appear
twice on one scanned page: an upper ``Vehicle License`` block and a
lower ``Hackney Permit`` block (or left/right halves on older layouts).

We exploit that redundancy by:

1.  Locating every ``Owner's Name`` label on the page.
2.  If two or more are found, splitting the layout at the y-coordinate
    that sits between them.
3.  Running the full field extractor on each half independently.
4.  Merging the two ``FieldResult`` maps token-by-token:
    * agreement -> bump confidence;
    * disagreement -> pick the higher-confidence candidate and emit a
      ``disagreement_between_halves`` warning;
    * only-one-populated -> take it.

This alone resolves a large fraction of the errors observed on real
scans (wrong date, wrong colour, missed plate) because the correct
value is almost always present in at least one of the two halves.
"""

from __future__ import annotations

import re
from typing import Iterable, Optional

from ocr.dictionaries import LABEL_ALIASES
from ocr.extractors import (
    FieldResult,
    VehicleLicenseResult,
    build_result_from_fields,
    extract_all_fields,
)
from ocr.layout import PageLayout, Word, _merge_span


# ---------------------------------------------------------------------------
# Locate ALL instances of a label on the page
# ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def find_all_labels(layout: PageLayout, aliases: Iterable[str]) -> list[Word]:
    """
    Like :meth:`PageLayout.find_label` but returns *every* match on the
    page (deduplicated by row).  Used to detect multiple receipt halves.
    """
    norm_aliases = [_norm(a) for a in aliases]
    norm_aliases = [a for a in norm_aliases if a]
    if not norm_aliases:
        return []

    found: list[Word] = []
    for row in layout.rows:
        n = len(row)
        for start in range(n):
            for span in range(1, min(4, n - start) + 1):
                slice_ = row[start:start + span]
                combined = "".join(_norm(w.text) for w in slice_)
                if not combined:
                    continue
                for alias in norm_aliases:
                    if combined == alias or combined.startswith(alias):
                        merged = _merge_span(slice_)
                        found.append(merged)
                        break
                else:
                    continue
                break  # stop scanning this row once we've matched

    # Deduplicate by row proximity (< 0.5 line heights apart).
    tol = max(4.0, 0.5 * layout.median_line_h)
    dedup: list[Word] = []
    for w in found:
        if any(abs(w.cy - d.cy) < tol for d in dedup):
            continue
        dedup.append(w)
    return dedup


# ---------------------------------------------------------------------------
# Split a layout into receipt halves
# ---------------------------------------------------------------------------


def split_into_halves(layout: PageLayout) -> list[PageLayout]:
    """
    If the page has >=2 ``Owner's Name`` labels, split the word list at
    the midpoint between the 1st and 2nd occurrence and rebuild two
    :class:`PageLayout` objects.  Otherwise return ``[layout]``
    unchanged.
    """
    owners = find_all_labels(layout, LABEL_ALIASES["owner_name"])
    if len(owners) < 2:
        return [layout]
    owners.sort(key=lambda w: w.cy)

    # Prefer splitting vertically.  Use the top of the second owner
    # label minus half a line height as the cut-line.
    split_y = owners[1].y1 - 0.5 * layout.median_line_h

    top_words = [w for w in layout.words if w.cy < split_y]
    bot_words = [w for w in layout.words if w.cy >= split_y]

    # Sanity: both halves must have enough content.
    if len(top_words) < 5 or len(bot_words) < 5:
        return [layout]

    top = PageLayout.build(
        page=layout.page,
        width=layout.width,
        height=layout.height,
        words=top_words,
    )
    bot = PageLayout.build(
        page=layout.page,
        width=layout.width,
        height=layout.height,
        words=bot_words,
    )
    return [top, bot]


# ---------------------------------------------------------------------------
# Field-level voting
# ---------------------------------------------------------------------------


# Fields where semantic equality isn't plain string equality.  e.g.
# "Mr. Fouani Nig Ltd" vs "FOUANI NIG LTD" should count as agreement.
_SOFT_COMPARE_FIELDS = {"ownerName", "address"}


def _soft_equal(a: str, b: str) -> bool:
    """Loose equality for fields where punctuation/title prefixes vary."""
    norm_a = re.sub(r"[^A-Z0-9]+", "", a.upper())
    norm_b = re.sub(r"[^A-Z0-9]+", "", b.upper())
    if not norm_a or not norm_b:
        return False
    # Strip common title prefixes.
    for prefix in ("MR", "MRS", "MISS", "DR", "MS"):
        if norm_a.startswith(prefix):
            norm_a = norm_a[len(prefix):]
        if norm_b.startswith(prefix):
            norm_b = norm_b[len(prefix):]
    if norm_a == norm_b:
        return True
    # One being a prefix of the other (OCR clipped one copy) counts as
    # agreement if the shorter is at least 6 chars.
    shorter, longer = sorted([norm_a, norm_b], key=len)
    if len(shorter) >= 6 and longer.startswith(shorter):
        return True
    return False


def _is_agreement(field_name: str, a: str, b: str) -> bool:
    if field_name in _SOFT_COMPARE_FIELDS:
        return _soft_equal(a, b)
    return a.strip().upper() == b.strip().upper()


# Chassis numbers on Nigerian DAF truck licenses always start with XLR.
# Use this as a definitive tiebreaker when halves disagree on the chassis.
_XL_CHASSIS_RE = re.compile(r"^XL[A-HJ-NPR-Z0-9]{15}$")


def _is_xl_chassis(value: Optional[str]) -> bool:
    return bool(value and _XL_CHASSIS_RE.match(value))


def merge_field(name: str, a: FieldResult, b: FieldResult) -> FieldResult:
    """
    Vote between two candidates for the same field across receipt halves.

    Rules:
    * neither populated -> empty
    * only one populated -> take it
    * both agree -> take the higher-confidence value, boost by 0.10
    * both disagree -> take the higher-confidence value, penalise by 5%
      and attach a ``disagreement_between_halves`` warning

    Special case for chassisNumber: when one half has an XL-prefix VIN
    (definitive Nigerian DAF truck chassis format) and the other does not,
    always prefer the XL-prefix value regardless of confidence scores.
    """
    if not a.value and not b.value:
        return FieldResult.empty()
    if a.value and not b.value:
        return a
    if b.value and not a.value:
        return b

    # Both populated.
    assert a.value is not None and b.value is not None

    # XL-chassis tiebreaker: one structured VIN beats arbitrary confidence.
    if name == "chassisNumber" and not _is_agreement(name, a.value, b.value):
        a_xl = _is_xl_chassis(a.value)
        b_xl = _is_xl_chassis(b.value)
        if a_xl and not b_xl:
            return FieldResult(
                value=a.value,
                confidence=round(max(a.confidence, 0.70), 4),
                warnings=a.warnings + ["disagreement_between_halves"],
            )
        if b_xl and not a_xl:
            return FieldResult(
                value=b.value,
                confidence=round(max(b.confidence, 0.70), 4),
                warnings=b.warnings + ["disagreement_between_halves"],
            )

    if _is_agreement(name, a.value, b.value):
        # Prefer the longer, more-structured value (often the one with
        # punctuation retained) when both agree.
        winner = a if len(a.value) >= len(b.value) else b
        loser = b if winner is a else a
        boosted = min(1.0, max(a.confidence, b.confidence) + 0.10)
        merged_warnings = list(dict.fromkeys(winner.warnings + loser.warnings))
        return FieldResult(
            value=winner.value,
            confidence=round(boosted, 4),
            warnings=merged_warnings,
        )

    # Disagreement - pick by confidence, mild penalty, add a warning.
    winner = a if a.confidence >= b.confidence else b
    merged_warnings = list(winner.warnings) + ["disagreement_between_halves"]
    return FieldResult(
        value=winner.value,
        confidence=round(winner.confidence * 0.95, 4),
        warnings=merged_warnings,
    )


# ---------------------------------------------------------------------------
# Top-level reconciled parser
# ---------------------------------------------------------------------------


def parse_reconciled(layout: PageLayout, page: Optional[int] = None) -> VehicleLicenseResult:
    """
    Extract fields from each receipt half and merge.

    Falls back to single-pass extraction when the page only contains one
    receipt block.
    """
    target_page = page if page is not None else layout.page
    halves = split_into_halves(layout)

    if len(halves) == 1:
        field_map = extract_all_fields(halves[0])
        return build_result_from_fields(field_map, page=target_page, raw_text=layout.raw_text)

    per_half_maps = [extract_all_fields(h) for h in halves]
    field_names = list(per_half_maps[0].keys())

    merged: dict[str, FieldResult] = {}
    for name in field_names:
        acc = per_half_maps[0][name]
        for other in per_half_maps[1:]:
            acc = merge_field(name, acc, other[name])
        merged[name] = acc

    return build_result_from_fields(merged, page=target_page, raw_text=layout.raw_text)
