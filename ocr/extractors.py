"""
Field extractors.

Every ``extract_*`` function takes a :class:`PageLayout` and returns a
:class:`FieldResult`.  The layout-aware path (label -> spatial
neighbour -> validator) runs first; regex over the reconstructed text
runs only as a last-resort fallback.

Confidence model (max 1.0):
    +0.40 label matched nearby (spatial)
    +0.30 value format/shape valid (regex/length/charset)
    +0.20 dictionary hit OR checksum passes
    +0.10 OCR word score > 0.9
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from pydantic import BaseModel

from ocr.dictionaries import (
    KNOWN_COLORS,
    KNOWN_MAKES,
    KNOWN_VEHICLE_TYPES,
    LABEL_ALIASES,
    MAKE_TO_MODELS,
)
from ocr.layout import PageLayout, Word, join_words
from ocr.validators import (
    DATE_RE,
    capacity_in_range,
    clean_token,
    clean_trailing,
    fee_in_range,
    fix_date_pair,
    fuzzy_match,
    is_likely_calendar_year,
    match_known_color,
    match_known_make,
    match_known_model,
    match_known_type,
    normalize_phone,
    normalize_plate,
    normalize_vin,
    plate_prefix_is_known,
    vin_checksum_enforced,
    vin_checksum_ok,
    vin_checksum_rescue,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Field result + response schema
# ---------------------------------------------------------------------------


@dataclass
class FieldResult:
    value: Optional[str] = None
    confidence: float = 0.0
    warnings: list[str] = field(default_factory=list)

    @classmethod
    def empty(cls) -> "FieldResult":
        return cls(value=None, confidence=0.0, warnings=[])

    def with_warning(self, w: str) -> "FieldResult":
        return FieldResult(
            value=self.value,
            confidence=self.confidence,
            warnings=list(self.warnings) + [w],
        )


class VehicleLicenseResult(BaseModel):
    page: int
    ownerName: Optional[str] = None
    address: Optional[str] = None
    fileNumber: Optional[str] = None
    registrationNumber: Optional[str] = None
    engineNumber: Optional[str] = None
    chassisNumber: Optional[str] = None
    vehicleMake: Optional[str] = None
    vehicleType: Optional[str] = None
    vehicleModel: Optional[str] = None
    colour: Optional[str] = None
    contact: Optional[str] = None
    engineCapacity: Optional[str] = None
    licenseFee: Optional[str] = None
    smsRenewalFee: Optional[str] = None
    netWeight: Optional[str] = None
    weightOfLoadToCarry: Optional[str] = None
    numberOfPersonsToCarry: Optional[str] = None
    eVregNumber: Optional[str] = None
    dateIssued: Optional[str] = None
    expiryDate: Optional[str] = None
    oldRegNumber: Optional[str] = None
    rawText: Optional[str] = None
    confidence: float = 0.0
    fieldConfidence: dict[str, float] = {}
    warnings: list[str] = []


# ---------------------------------------------------------------------------
# Confidence helpers
# ---------------------------------------------------------------------------


def _score(
    *,
    label_matched: bool = False,
    format_valid: bool = False,
    dict_or_checksum: bool = False,
    ocr_high: bool = False,
) -> float:
    c = 0.0
    if label_matched:
        c += 0.40
    if format_valid:
        c += 0.30
    if dict_or_checksum:
        c += 0.20
    if ocr_high:
        c += 0.10
    return min(c, 1.0)


def _anchor_ocr_high(anchor: Optional[Word], candidate: Optional[Word]) -> bool:
    for w in (anchor, candidate):
        if w is not None and w.score >= 0.9:
            return True
    return False


# ---------------------------------------------------------------------------
# Generic spatial value locator
# ---------------------------------------------------------------------------


def _value_neighbours(layout: PageLayout, label: Word, limit: int = 6) -> list[Word]:
    """
    Candidate value tokens for a label: tokens to the right on the same
    row, then tokens in up to 2 rows below with x-overlap.  Preserves
    the spatial order so callers can join them to reconstruct multi-
    word values.
    """
    out = layout.right_of(label, max_count=limit)
    if not out:
        out = layout.below(label, max_rows=2)
    else:
        remaining = limit - len(out)
        if remaining > 0:
            out = out + layout.below(label, max_rows=1)[:remaining]
    return out[:limit]


def _join_value(words: list[Word]) -> str:
    return " ".join(w.text for w in words).strip()


# ---------------------------------------------------------------------------
# Owner name
# ---------------------------------------------------------------------------


_OWNER_REJECT = re.compile(
    r"(?i)(date|issued|expiry|licen[cs]e|remove|colour|color|hackney|state|"
    r"chassis|engine|registrat|vehicle|address|file\s*num|pin|evreg)"
)


def _is_plausible_owner(val: str) -> bool:
    if not val:
        return False
    cleaned = val.strip().strip(".:-")
    if len(cleaned) < 3 or cleaned.isdigit():
        return False
    if re.match(r"^\d{1,2}/\d{1,2}/\d{2,4}", cleaned):
        return False
    if _OWNER_REJECT.search(cleaned):
        return False
    # Must contain at least one alpha run of length >= 2.
    return bool(re.search(r"[A-Za-z]{2,}", cleaned))


# Document-type words that OCR occasionally glues onto the owner name when
# the sticker header sits spatially adjacent to the left stub.
_OWNER_DOC_NOISE = frozenset({
    "TRUCK", "LICENSE", "LICENCE", "HACKNEY", "PERMIT",
    "STATE", "VEHICLE", "REMOVE", "PORTION", "THIS",
    "OCT", "NOV", "DEC", "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "GOS", "AGOS", "LAGOS",
})


def _polish_owner(val: str) -> str:
    """Strip trailing single characters, digits, CJK/symbols that OCR
    frequently appends (e.g. 'Mr. Fouani Nig Ltd 1' or '... 公').
    Also removes leading/trailing document-type noise tokens from the
    sticker header that bleed into the owner-name spatial neighbourhood."""
    val = val.strip(" .:-'`")
    # Strip trailing non-latin tokens.
    val = re.sub(r"\s+[^A-Za-z]+$", "", val).strip()
    # Strip trailing single chars / 1-char tokens.
    while True:
        m = re.search(r"\s+([A-Za-z0-9])$", val)
        if not m:
            break
        val = val[: m.start()].rstrip()
    # Remove leading/trailing doc-type noise tokens injected from the sticker.
    tokens = val.split()
    while tokens and tokens[0].upper() in _OWNER_DOC_NOISE:
        tokens = tokens[1:]
    while tokens and tokens[-1].upper() in _OWNER_DOC_NOISE:
        tokens = tokens[:-1]
    return " ".join(tokens).strip()


def extract_owner_name(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["owner_name"])
    if label:
        for cands in (_value_neighbours(layout, label, limit=8),):
            if not cands:
                break
            value = _polish_owner(_join_value(cands).strip(".:- "))
            if _is_plausible_owner(value):
                return FieldResult(
                    value=value,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        ocr_high=_anchor_ocr_high(label, cands[0]),
                    ),
                )
        below = layout.below(label, max_rows=2)
        if below:
            value = _polish_owner(_join_value(below[:5]).strip(".:- "))
            if _is_plausible_owner(value):
                return FieldResult(
                    value=value,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        ocr_high=_anchor_ocr_high(label, below[0]),
                    ),
                )
    return regex_fallback_owner(layout.raw_text)


def regex_fallback_owner(text: str) -> FieldResult:
    for pattern in (
        r"(?im)owner'?s?\s*(?:name|mame)\s*[:\.\-;,]?\s*\n\s*(.+?)(?:\n|$)",
        r"(?im)owner'?s?\s*(?:name|mame)\s*[:\.\-;,]?\s*(.+?)(?:\n|$)",
    ):
        m = re.search(pattern, text)
        if m:
            cand = _polish_owner(m.group(1).strip().strip(".:- "))
            if _is_plausible_owner(cand):
                return FieldResult(value=cand, confidence=_score(format_valid=True))
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Address
# ---------------------------------------------------------------------------


_ADDRESS_JUNK = re.compile(
    r"(?i)(state\s*vehicle\s*licen[sc]e|hackney|ehicle\s*licen[sc]e|"
    r"remove\s*this\s*portion|statevehicle|stateha|stateyehicle|"
    r"f[il]le\s*numb|filenumber|^\s*truck\s*$|^\s*agos\s*$|"
    r"^\s*lagos\s*state\s*$|^\s*lagos\s*$|^\s*lagos\s*s\s*$|"
    r"^\s*nov\s*\d*\s*$|^\s*oct\s*\d*\s*$)"
)

_ADDRESS_STOP = re.compile(
    r"(?i)^(engine|eV?reg|chassis|registrat|vehicle|date|licen[cs]e|"
    r"file\s*num|pin|remove|phone|contact|oct\d|nov\d)"
)

# Header / footer phrases that OCR often glues into the address line.
# Stripped as a substring anywhere in the raw value before splitting.
_ADDRESS_HEADER_STRIP = re.compile(
    r"(?i)(LAGOS['`]?\s*STATE\s*VEHICLE\s*LICEN[SC]E|"
    r"LAGOS\s*STATE\s*HACKNEY\s*(?:PERM(?:IT)?)?|"
    r"STATE\s*VEHICLE\s*LICEN[SC]E|"
    r"STATEVEHICLELICEN[SC]E|STATEHACKNEY|STATEVEHICLE|"
    r"LAGOSSTATEVEHICLE\w*|LAGOS['`]?STATEVEHICLE\w*|"
    r"LAGOS['`]?STATEHACKNEY\w*|LAGOSSTATEHACKNEY\w*|"
    r"VEHICLE\s*LICEN[SC]E|HACKNEY\s*PERM(?:IT)?|"
    r"GOS\s*STATE\s*VEHICLE\s*LICEN\w*|GOSSTATEVEHICLELICEN\w*|"
    r"GPS\s*STATE\s*HACKNEY\w*)"
)


def _clean_address(addr: str) -> Optional[str]:
    if not addr:
        return None
    addr = _ADDRESS_HEADER_STRIP.sub(" ", addr)
    addr = re.sub(r"^[\s.,:\-'`]+", "", addr)
    addr = re.sub(r"(?i)\s+TRUCK\s*$", "", addr)
    addr = re.sub(r"(?i)\s+AGOS\s*$", "", addr)
    addr = re.sub(r"(?i)\bLAGOS\s*S\b", "LAGOS", addr)
    addr = re.sub(r"(?i)\s*F[il]le\s*Numb\w*\s*[\d:]*\s*$", "", addr)
    addr = re.sub(r"(?i)\s*FileNumber\s*[\d]*\s*$", "", addr)
    addr = re.sub(r"^\s*LAGOS\s+(?=\d)", "", addr)
    addr = re.sub(r"\s+\d{6,}\s*$", "", addr)
    addr = re.sub(r"(?i)\s+Registrat\w*\s*$", "", addr)
    # Strip URL fragments (autoreglive.com, Vreg.autoreglive…) that the OCR
    # sometimes picks up from the receipt header printed above the address.
    addr = re.sub(r"(?i)https?://\S+", "", addr)
    addr = re.sub(r"(?i)\S*autoreglive\S*", "", addr)
    addr = re.sub(r"(?i)\S*vreg\.\S*", "", addr)
    # Strip trailing PIN / file-number leakage (e.g. "Lagos FileNun 485 Reg...")
    addr = re.sub(r"(?i)\s*(?:FileNun|PIN|Reg\.?\s*Number)[^,\n]{0,60}$", "", addr)
    # Strip contact and engine no leaking from the right side of the document
    addr = re.sub(r"(?i)\bCONTACT:?\s*\d{8,15}\s*", "", addr)
    addr = re.sub(r"(?i)\bENGINE\s*NO:?\s*(?:NA)?\s*", "", addr)
    # Collapse extra whitespace and stray punctuation left behind by the
    # header strip.
    addr = re.sub(r"\s{2,}", " ", addr).strip(" .,:-'`")
    # If the remaining value is shorter than 4 chars, discard it.
    if len(addr) < 4:
        return None
    return addr or None


def extract_address(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["address"])
    if label:
        parts: list[str] = []
        same_row = _join_value(layout.right_of(label, max_count=10))
        if same_row:
            parts.append(same_row)
        # Walk down up to 3 rows until we hit a stop-label or junk.
        label_row = layout.row_index_of(label)
        if label_row is not None:
            for r in range(label_row + 1, min(len(layout.rows), label_row + 4)):
                row_text = layout.row_text(r).strip()
                if not row_text:
                    continue
                if _ADDRESS_STOP.match(row_text):
                    break
                if _ADDRESS_JUNK.search(row_text):
                    continue
                if re.fullmatch(r"\+?\d[\d\-\s]{7,}", row_text):
                    continue
                parts.append(row_text)
                if len(parts) >= 3:
                    break
        joined = " ".join(parts).strip()
        cleaned = _clean_address(joined)
        if cleaned:
            return FieldResult(
                value=cleaned,
                confidence=_score(
                    label_matched=True,
                    format_valid=bool(re.search(r"[A-Za-z]", cleaned)),
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_address(layout.raw_text)


def regex_fallback_address(text: str) -> FieldResult:
    block = re.search(
        r"(?is)address\s*[:\.\-]?\s*(.+?)(?:\n(?:engine|eV?reg|chassis|"
        r"registrat|vehicle|date|licen[cs]e|file|pin|remove)\b|$)",
        text,
    )
    if not block:
        return FieldResult.empty()
    lines = [ln.strip() for ln in block.group(1).splitlines() if ln.strip()]
    filtered: list[str] = []
    for ln in lines:
        low = ln.lower()
        if low in {"contact", "contact:", "phone", "phone:"}:
            continue
        if re.fullmatch(r"\+?\d[\d\-\s]{7,}", ln):
            continue
        if _ADDRESS_JUNK.search(ln):
            continue
        if _ADDRESS_STOP.match(ln):
            break
        if re.fullmatch(r"\d{5,}", ln):
            continue
        filtered.append(ln)
    joined = " ".join(filtered[:3])
    cleaned = _clean_address(joined)
    if cleaned:
        return FieldResult(value=cleaned, confidence=_score(format_valid=True))
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# File number
# ---------------------------------------------------------------------------


def extract_file_number(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["file_number"])
    if label:
        # Gather candidates right-of and below the label, prefer the one
        # whose digit-only form is 6-8 chars (real file numbers) and
        # whose token does NOT contain a letter (reject PIN-like blobs).
        candidates = list(_value_neighbours(layout, label, limit=6))
        candidates.extend(layout.below(label, max_rows=2))
        for cand in candidates:
            token_up = cand.text.strip().upper()
            digits = re.sub(r"\D", "", cand.text)
            if not (6 <= len(digits) <= 8):
                continue
            # Reject glued PINs ("PIN8516...") and chassis-adjacent tokens.
            if re.search(r"(?i)pin", cand.text):
                continue
            # Reject tokens that look like the tail of a chassis number
            # (e.g. "539088" extracted from "XLRTE47XS0E539088").
            if re.search(r"(?i)chassis|chasis|xlr|frame|vin", token_up):
                continue
            # A pure-digit token that is exactly 6 chars with no letters is
            # a plausible file number.  If it has mixed letters/digits it's
            # more likely a partial VIN — skip it.
            alpha_count = sum(c.isalpha() for c in cand.text.strip())
            if alpha_count > 0 and len(digits) < 7:
                continue
            return FieldResult(
                value=digits,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=_anchor_ocr_high(label, cand),
                ),
            )
        # Loosen to 5-digit as a last label-adjacent attempt.
        for cand in candidates:
            digits = re.sub(r"\D", "", cand.text)
            if 5 <= len(digits) <= 8 and not re.search(r"(?i)pin", cand.text):
                return FieldResult(
                    value=digits,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ) * 0.85,
                )
    return regex_fallback_file_number(layout.raw_text)


def regex_fallback_file_number(text: str) -> FieldResult:
    m = re.search(r"(?i)file\s*(?:no|number|#)?\s*[:\-]?\s*(\d{5,8})", text)
    if m:
        return FieldResult(value=m.group(1), confidence=_score(format_valid=True))
    m = re.search(r"(?<!\d)(\d{5,8})(?!\d)", text)
    if m:
        return FieldResult(value=m.group(1), confidence=_score(format_valid=True) * 0.5)
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Registration number (plate)
# ---------------------------------------------------------------------------


def extract_registration_number(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["registration_number"])
    if label:
        for cand in _value_neighbours(layout, label, limit=6):
            plate = normalize_plate(cand.text)
            if not plate:
                # Try joining this token with the next to catch "ABC 123 XY".
                row_idx = layout.row_index_of(label)
                if row_idx is not None:
                    tokens_after = layout.right_of(label, max_count=6)
                    combined = clean_token(_join_value(tokens_after))
                    plate = normalize_plate(combined)
            if plate:
                dict_hit = plate_prefix_is_known(plate)
                return FieldResult(
                    value=plate,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=dict_hit,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )
    return regex_fallback_plate(layout.raw_text)


def regex_fallback_plate(text: str) -> FieldResult:
    m = re.search(
        r"(?is)(?:registration|reg(?:istration)?)\s*(?:no|number)?\.?\s*"
        r"[:\-]?\s*([A-Z0-9\-\s]{5,20})",
        text,
    )
    if m:
        plate = normalize_plate(m.group(1))
        if plate:
            return FieldResult(
                value=plate,
                confidence=_score(
                    format_valid=True,
                    dict_or_checksum=plate_prefix_is_known(plate),
                ),
            )
    for match in re.finditer(r"\b([A-Z]{3}[\s\-]?[A-Z0-9]{2,3}[\s\-]?[A-Z]{2})\b", text, re.I):
        raw_group = match.group(1)
        # Reject substrings of chassis/frame label text garbled into plate shape
        # e.g. "CHASISNO" → "CHA515NO" (SIS OCR'd as 515), "FRAMENO" etc.
        if re.search(r"(?i)^CHA[SI5]|^CHASS|^FRAME|^ENGIN|^VEHIC", raw_group):
            continue
        plate = normalize_plate(raw_group)
        if plate:
            return FieldResult(
                value=plate,
                confidence=_score(
                    format_valid=True,
                    dict_or_checksum=plate_prefix_is_known(plate),
                ) * 0.7,
            )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Engine number
# ---------------------------------------------------------------------------


_ENGINE_REJECT = {
    "NIL", "NA", "NONE", "ENGINE", "NGINE", "ENGINENUMBER",
    "VEHICLEMAKE", "REMOVE", "ENUMDERNIL",
}

# Token prefixes that identify chassis numbers, not engine numbers.
# Any engine-number candidate starting with these is a mis-routed chassis read.
_CHASSIS_WMI_PREFIXES = ("XL", "JT", "JA", "JN", "SA", "SB", "SC", "SD", "WA", "WB", "WV")


def _looks_like_chassis(token: str) -> bool:
    """Return True if the token is almost certainly a chassis VIN, not an engine#."""
    if normalize_vin(token):
        return True
    # 17-char alphanumeric strings starting with a known chassis WMI prefix
    t = token.upper()
    if len(t) >= 10 and any(t.startswith(p) for p in _CHASSIS_WMI_PREFIXES):
        return True
    return False


def extract_engine_number(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["engine_number"])
    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            token = clean_token(cand.text)
            if not token or token in _ENGINE_REJECT:
                continue
            if len(token) < 5:
                continue
            if not re.search(r"\d", token):
                continue
            if _looks_like_chassis(token):
                # Chassis text bled into the engine-number field — skip.
                continue
            return FieldResult(
                value=token,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=_anchor_ocr_high(label, cand),
                ),
            )
    return regex_fallback_engine(layout.raw_text)


def regex_fallback_engine(text: str) -> FieldResult:
    m = re.search(r"(?i)engine\s*(?:no|number)?\.?\s*[:\-]?\s*([A-Z0-9\-]{5,})", text)
    if m:
        token = clean_token(m.group(1).split()[0])
        if token and token not in _ENGINE_REJECT and re.search(r"\d", token) and not _looks_like_chassis(token):
            return FieldResult(value=token, confidence=_score(format_valid=True))
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Chassis / VIN
# ---------------------------------------------------------------------------


def _vin_warnings(vin: str, checksum: bool) -> list[str]:
    """Only emit a checksum warning when the VIN is from a region that
    actually enforces ISO 3779 (North America).  European VINs fail
    routinely; warning on them is noise."""
    if checksum:
        return []
    if vin_checksum_enforced(vin):
        return ["chassis_checksum_failed"]
    return []


def _maybe_rescue_vin(vin: str) -> tuple[str, bool]:
    """Try a single OCR-confusion sub when the VIN's enforced checksum
    fails.  Returns (vin, True) if a unique rescue exists, otherwise
    (original_vin, False).  Non-enforcing regions are passed through
    unchanged because their checksum failures are not informative."""
    fixed = vin_checksum_rescue(vin)
    if fixed and fixed != vin:
        return fixed, True
    return vin, False


def extract_chassis_number(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["chassis_number"])
    raw = layout.raw_text or ""
    if label:
        candidates: list[Word] = []
        candidates.extend(layout.right_of(label, max_count=8))
        candidates.extend(layout.below(label, max_rows=2))
        # OCR sometimes merges the label and value into one token,
        # e.g. "CHASISNo:4T3BK3BBoFU117357".  Try to extract a VIN
        # from the label token itself as the highest-priority candidate.
        label_embedded = re.search(r"[A-HJ-NPR-Z0-9OIQ]{17}", label.text, re.I)
        if label_embedded:
            vin = normalize_vin(label_embedded.group(0))
            if vin:
                checksum = vin_checksum_ok(vin)
                return FieldResult(
                    value=vin,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=checksum or not vin_checksum_enforced(vin),
                        ocr_high=label.score >= 0.85,
                    ),
                    warnings=_vin_warnings(vin, checksum),
                )
        best: Optional[tuple[FieldResult, int]] = None
        for cand in candidates:
            vin = normalize_vin(cand.text)
            if not vin:
                m = re.search(r"[A-HJ-NPR-Z0-9OIQ]{17}", cand.text, re.I)
                if m:
                    vin = normalize_vin(m.group(0))
            if not vin:
                continue
            char_start = 0
            if len(cand.text) >= 6:
                pos = raw.upper().find(cand.text[: min(8, len(cand.text))].upper())
                if pos >= 0:
                    char_start = pos
            scr = _score_chassis_candidate(raw, char_start, vin)
            if cand.score >= 0.85:
                scr += 5
            checksum = vin_checksum_ok(vin)
            fr = FieldResult(
                value=vin,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    dict_or_checksum=checksum or not vin_checksum_enforced(vin),
                    ocr_high=_anchor_ocr_high(label, cand),
                ),
                warnings=_vin_warnings(vin, checksum),
            )
            if best is None or scr > best[1]:
                best = (fr, scr)
        if best:
            return best[0]
    return regex_fallback_chassis(raw)


def _score_chassis_candidate(text: str, char_start: int, vin: str) -> int:
    """
    Pick the VIN that belongs to the chassis field, not a glued eVreg id
    (both can be 17 alphanumerics on Nigerian licences).
    """
    head = text[max(0, char_start - 180) : char_start + 1].upper()
    score = 0
    if re.search(
        r"(?i)CHASSIS|CHASIS|CHAS(?:IS)?\s*NO|FRAME\s*NO|VIN|FRAME",
        head,
    ):
        score += 120
    if re.search(r"(?i)E[- ]?VREG|EVREG\s*NO", head):
        score -= 100
    if len(vin) == 17 and vin[:2] == "VL" and sum(c.isdigit() for c in vin[:3]) >= 1:
        score -= 80
    wmi2 = vin[:2]
    if wmi2 in {
        "4T", "JT", "JA", "JF", "JM", "JN", "JS", "KD", "KL", "KM",
        "LJ", "MA", "MB", "MH", "MMB", "SA", "SB", "SC", "SD", "SH",
        "TR", "WA", "WB", "WV", "WF", "1H", "1J", "1N", "2P", "3N",
        # European / African manufacturers common on Nigerian roads
        "XL",  # DAF (Netherlands) — all XLRTE* chassis on Lagos truck licenses
        "XF",  # DAF XF series
        "YV",  # Volvo
        "AA", "AB", "AJ",  # Nigerian local assembly
    }:
        score += 25
    # Extra bonus for the XLR VDS start used by DAF trucks imported to Nigeria.
    # This prefix is highly distinctive and almost never appears in garbage text.
    if vin[:3] == "XLR":
        score += 30
    if vin_checksum_ok(vin) and vin_checksum_enforced(vin):
        score += 15
    return score


# Nigerian DAF truck chassis pattern.  All Lagos-issued DAF licenses in this
# system carry an XLR* VIN (XL = Netherlands WMI, R = DAF range code).
# Matching this directly before the generic sliding window avoids the window
# picking up fee/date text that also happens to be 17 alphanumeric chars.
_NG_DAF_CHASSIS_RE = re.compile(r"XL[A-HJ-NPR-Z0-9]{15}", re.IGNORECASE)


def regex_fallback_chassis(text: str) -> FieldResult:
    if not text:
        return FieldResult.empty()

    # ------------------------------------------------------------------ #
    # Priority 1: dedicated Nigerian DAF pattern (XL WMI, DAF trucks).    #
    # Scans word-boundaries AND raw substrings so partial OCR reads still  #
    # get a chance.  Returns on the first valid hit with high confidence.  #
    # ------------------------------------------------------------------ #
    for m in _NG_DAF_CHASSIS_RE.finditer(text):
        vin = normalize_vin(m.group(0))
        if vin:
            checksum = vin_checksum_ok(vin)
            char_start = m.start()
            scr = _score_chassis_candidate(text, char_start, vin)
            conf = _score(
                format_valid=True,
                dict_or_checksum=True,  # XL is a confirmed valid WMI
            ) * (0.75 + 0.003 * min(max(scr, 0), 90))
            return FieldResult(
                value=vin,
                confidence=min(conf, 1.0),
                warnings=_vin_warnings(vin, checksum),
            )

    # ------------------------------------------------------------------ #
    # Priority 2: generic 17-char sliding window over the condensed alnum #
    # string.  Confidence is kept low so a label-adjacent hit always wins. #
    # ------------------------------------------------------------------ #
    alnum = "".join(
        c.upper() if c.isalpha() else c
        for c in text
        if c.isalnum()
    )
    starts: list[int] = [i for i, c in enumerate(text) if c.isalnum()]

    ranked: list[tuple[int, str, int, int, bool]] = []
    for i in range(0, max(0, len(alnum) - 16)):
        chunk = alnum[i : i + 17]
        vin = normalize_vin(chunk)
        if not vin or vin[:2] == "LA":
            continue
        char_start = starts[i] if i < len(starts) else 0
        scr = _score_chassis_candidate(text, char_start, vin)
        chk = vin_checksum_ok(vin)
        ranked.append((scr, vin, i, char_start, chk))
    if ranked:
        scr, vin, i, _char, chk = max(
            ranked,
            key=lambda t: (t[0], t[4], t[1]),
        )
        # Multiplier kept deliberately low (max ~0.52) so this never beats
        # a label-adjacent result (min ~0.70) or the DAF direct hit (~0.75+).
        conf = _score(
            format_valid=True,
            dict_or_checksum=bool(chk) or not vin_checksum_enforced(vin),
        ) * (0.30 + 0.003 * min(max(scr, 0), 90))
        return FieldResult(
            value=vin,
            confidence=min(conf, 1.0),
            warnings=_vin_warnings(vin, chk),
        )

    # ------------------------------------------------------------------ #
    # Priority 3: word-boundary regex as last resort.                     #
    # ------------------------------------------------------------------ #
    for m in re.finditer(r"\b([A-Z0-9]{17})\b", text, re.I):
        vin = normalize_vin(m.group(1))
        if not vin or vin[:2] == "LA":
            continue
        checksum = vin_checksum_ok(vin)
        return FieldResult(
            value=vin,
            confidence=_score(
                format_valid=True,
                dict_or_checksum=checksum or not vin_checksum_enforced(vin),
            ) * 0.35,
            warnings=_vin_warnings(vin, checksum),
        )
    for m in re.finditer(r"[A-Za-z]*([A-HJ-NPR-Z0-9]{17})", text):
        vin = normalize_vin(m.group(1))
        if vin:
            checksum = vin_checksum_ok(vin)
            return FieldResult(
                value=vin,
                confidence=_score(
                    format_valid=True,
                    dict_or_checksum=checksum or not vin_checksum_enforced(vin),
                ) * 0.28,
                warnings=_vin_warnings(vin, checksum),
            )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Make / type (raw-text anchoring: beats watermark / duplicate-field noise)
# ---------------------------------------------------------------------------


# Tokens OCR often places beside "vehicle make" that are other fields, not
# manufacturer names (engine/carrying capacity, plate class, body style).
_MAKE_NEIGHBOUR_REJECT: frozenset[str] = frozenset({
    "CAPACITY", "CC", "LITRE", "LITER", "TON", "TONS", "WEIGHT", "LOAD",
    "PERSON", "PERSONS", "ENGINE", "CHASSIS", "CHASIS", "REGISTRATION",
    "REG", "LICENCE", "LICENSE", "PRIVATE", "COMMERCIAL", "SALOON", "TRUCK",
    "CUSTOM",  # almost always the colour "CUSTOM", not a make
    "NIL", "NA", "NPR", "POS",
})


def _best_make_from_anchored_chunk(chunk: str) -> Optional[tuple[str, float]]:
    """Return (canonical_make, conf) for the first known make in a label chunk."""
    chunk = chunk.strip(" .:-'\"")
    best: Optional[tuple[str, float]] = None
    for part in re.split(r"[\s/]+", chunk):
        if len(part) < 3:
            continue
        hit = match_known_make(part)
        if not hit and len(part) >= 4:
            hit = match_known_make(re.sub(r"[^A-Za-z]", "", part))
        if hit:
            conf = _score(
                label_matched=False,
                format_valid=True,
                dict_or_checksum=True,
            ) * 0.86
            if best is None or conf > best[1]:
                best = (hit, conf)
    return best


def regex_anchored_vehicle_make(text: str) -> FieldResult:
    """
    Read make from explicit ``VEHICLE MAKE`` (or similar) lines.

    This runs before the whole-page dictionary vote so a watermark
    like ``AUDI`` cannot override ``Toyota`` printed on the form.

    Also handles glued OCR (no space), e.g. ``VEHICLEMAKEToyota`` on
    FCT and other Nigerian licence layouts.
    """
    if not text:
        return FieldResult.empty()
    best: Optional[tuple[str, float]] = None
    # 1) Normal spaced layout. 2) Glued: VEHICLEMAKE + make value (no space).
    anchored_res = [
        r"(?i)vehicle['\s]*make\s*[:.\s'\"-]*\s*([A-Za-z][A-Za-z\-\s]{1,24})",
        r"(?i)vehiclemak[e]?\s*([A-Za-z][A-Za-z\-]{1,18})",
    ]
    for pat in anchored_res:
        for m in re.finditer(pat, text):
            got = _best_make_from_anchored_chunk(m.group(1))
            if got and (best is None or got[1] > best[1]):
                best = got
    if best:
        return FieldResult(value=best[0], confidence=best[1])
    return FieldResult.empty()


def regex_anchored_vehicle_type(text: str) -> FieldResult:
    if not text:
        return FieldResult.empty()
    for m in re.finditer(
        r"(?i)vehicle['\s]*type\s*[:.\s'\"-]+([^\n]{2,80})",
        text,
    ):
        chunk = m.group(1)
        # Strip at common following labels the OCR glued on the same line.
        for stop in re.finditer(
            r"(?i)(vehicle\s*colour|colour|color|chassis|engin[ee]|npr-?pos|"
            r"date\s*issued|net\s*weight|capacity)",
            chunk,
        ):
            chunk = chunk[: stop.start()]
            break
        chunk = chunk.strip(" .:-'\"")
        for part in re.findall(r"[A-Za-z]{2,20}", chunk) or [chunk]:
            p = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", part)
            if len(p) < 3:
                continue
            hit = match_known_type(p)
            if not hit and len(p) >= 4:
                hit = match_known_type(p[:12])
            if hit:
                return FieldResult(
                    value=hit,
                    confidence=_score(
                        format_valid=True,
                        dict_or_checksum=True,
                    )
                    * 0.84,
                )
    # FCT / Nigerian licences often use "Saloon car …" (OCR: Salcon, Salon).
    if re.search(
        r"(?i)Sal+on|Salcon|Salconcar|salo+on|saloon|sedan(?!t)",
        text,
    ):
        return FieldResult(
            value="SALOON",
            confidence=_score(format_valid=True, dict_or_checksum=True) * 0.78,
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Make
# ---------------------------------------------------------------------------


def _looks_like_make_token(raw: str) -> bool:
    """A plausible make candidate is pure letters (possibly with hyphen),
    length 3-20.  Rejects tokens with digits or punctuation."""
    if not raw:
        return False
    cleaned = raw.strip(" .:-")
    if len(cleaned) < 3 or len(cleaned) > 20:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z\- ]*", cleaned))


def _count_known_hits(
    layout: PageLayout,
    matcher,
    token_filter,
    exact_only: bool = False,
) -> tuple[Optional[str], Optional[Word], int]:
    """
    Count how many distinct words map to each dictionary entry via
    ``matcher`` and return the (winner, representative_word, count) with
    the highest count.  ``token_filter`` pre-filters words; only tokens
    that already look like the category are considered.
    """
    counts: dict[str, int] = {}
    best_word: dict[str, Word] = {}
    for word in layout.words:
        if not token_filter(word.text):
            continue
        if exact_only:
            # Accept the word only if its canonicalised form already
            # matches a dictionary entry exactly.
            hit = matcher(word.text)
            if hit and word.text.strip().upper() == hit.strip().upper():
                pass
            else:
                continue
        else:
            hit = matcher(word.text)
        if not hit:
            continue
        counts[hit] = counts.get(hit, 0) + 1
        if hit not in best_word or word.score > best_word[hit].score:
            best_word[hit] = word
    if not counts:
        return None, None, 0
    winner, count = max(counts.items(), key=lambda kv: (kv[1], best_word[kv[0]].score))
    return winner, best_word[winner], count


def extract_vehicle_make(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["vehicle_make"])
    label_found = label is not None
    # Unknown make from spatial path only (rare brand).  Kept separate so we
    # can prefer regex-anchored dictionary hits (e.g. Toyota) over "Capacity"
    # sitting beside a misdetected label from the engine-capacity line.
    weak_spatial: Optional[FieldResult] = None

    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            if not _looks_like_make_token(cand.text):
                continue
            hit = match_known_make(cand.text)
            if hit:
                return FieldResult(
                    value=hit,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )
            cleaned = cand.text.strip(" .:-")
            if not _looks_like_make_token(cleaned) or len(cleaned) < 3:
                continue
            if cleaned.upper() in _MAKE_NEIGHBOUR_REJECT:
                continue
            fr = FieldResult(
                value=cleaned.upper(),
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=_anchor_ocr_high(label, cand),
                ) * 0.7,
            )
            if weak_spatial is None or fr.confidence > weak_spatial.confidence:
                weak_spatial = fr

    anchored = regex_anchored_vehicle_make(layout.raw_text)
    if anchored.value:
        return anchored

    if weak_spatial is not None:
        return weak_spatial

    # When the label was found but no adjacent token matched, do NOT fall
    # through to the whole-document fuzzy scan — it has no spatial context
    # and can produce spurious hits (e.g. "LEXUS" from a document fragment
    # near the sticker header on a DAF truck page).
    if label_found:
        return FieldResult.empty()

    # Whole-document scan: exact matches first (they are far more reliable).
    winner, word, count = _count_known_hits(
        layout, match_known_make, _looks_like_make_token, exact_only=True,
    )
    if winner:
        return FieldResult(
            value=winner,
            confidence=_score(
                format_valid=True,
                dict_or_checksum=True,
                ocr_high=bool(word and word.score >= 0.9),
            ) * (0.9 if count >= 2 else 0.7),
        )
    # Fuzzy fallback only if no exact hits anywhere and label was not found.
    # Require count >= 3 to avoid single-occurrence false positives.
    winner, word, count = _count_known_hits(
        layout, match_known_make, _looks_like_make_token, exact_only=False,
    )
    if winner and count >= 3:
        return FieldResult(
            value=winner,
            confidence=_score(
                format_valid=True,
                dict_or_checksum=True,
                ocr_high=bool(word and word.score >= 0.9),
            ) * 0.6,
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Type
# ---------------------------------------------------------------------------


def _looks_like_type_token(raw: str) -> bool:
    if not raw:
        return False
    cleaned = raw.strip(" .:-")
    if len(cleaned) < 3 or len(cleaned) > 15:
        return False
    return bool(re.fullmatch(r"[A-Za-z][A-Za-z]*", cleaned))


def extract_vehicle_type(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["vehicle_type"])
    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            if not _looks_like_type_token(cand.text):
                continue
            hit = match_known_type(cand.text)
            if hit:
                return FieldResult(
                    value=hit,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )

    anchored = regex_anchored_vehicle_type(layout.raw_text)
    if anchored.value:
        return anchored

    # Whole-document scan: exact matches win, most-frequent token wins.
    winner, word, count = _count_known_hits(
        layout, match_known_type, _looks_like_type_token, exact_only=True,
    )
    if winner:
        return FieldResult(
            value=winner,
            confidence=_score(
                format_valid=True,
                dict_or_checksum=True,
                ocr_high=bool(word and word.score >= 0.9),
            ) * (0.9 if count >= 2 else 0.7),
        )
    winner, word, count = _count_known_hits(
        layout, match_known_type, _looks_like_type_token, exact_only=False,
    )
    if winner and count >= 2:
        return FieldResult(
            value=winner,
            confidence=_score(format_valid=True, dict_or_checksum=True) * 0.6,
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


def extract_vehicle_model(layout: PageLayout, make_hint: Optional[str] = None) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["vehicle_model"])
    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            cleaned = clean_trailing(cand.text)
            if not cleaned:
                continue
            cleaned = cleaned.strip(" ./:-").lstrip(".")
            if len(cleaned) < 4:
                continue
            upper = cleaned.upper()
            if upper in KNOWN_COLORS:
                continue
            if any(k in upper for k in ("REMOVE", "PORTION", "LICENSE", "HACKNEY",
                                        "NUMBER", "DATE", "MAKE")):
                continue
            if re.fullmatch(r"[A-Z0-9]{10,}", upper):
                continue
            if re.match(r"^XL[A-Z0-9]", upper):
                continue

            dict_hit = match_known_model(make_hint, cleaned)
            value = dict_hit or cleaned
            return FieldResult(
                value=value,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    dict_or_checksum=bool(dict_hit),
                    ocr_high=_anchor_ocr_high(label, cand),
                ),
            )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------


_COLOUR_REJECT_UPPER = {
    "CAPACITY", "NPR-POS", "NAME", "ENGINE", "CUSTOM", "DATE", "ISSUED",
    "EXPIRY", "TRANSACTION", "LICENSE", "LICENCE", "TRUCK", "VEHICLE",
}


def _looks_like_colour_token(raw: str) -> bool:
    """A real colour value is alpha-only (maybe with hyphen), 3-15 chars,
    and doesn't contain slashes/colons/digits/dots (those are dates)."""
    if not raw:
        return False
    cleaned = raw.strip(" .:-")
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 15:
        return False
    if re.search(r"[\d/:.]", cleaned):
        return False
    if not re.fullmatch(r"[A-Za-z][A-Za-z\-]*", cleaned):
        return False
    if cleaned.upper() in _COLOUR_REJECT_UPPER:
        return False
    return True


def extract_colour(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["colour"])
    if label:
        # Collect candidates to the right AND below.
        candidates: list[Word] = []
        candidates.extend(layout.right_of(label, max_count=6))
        candidates.extend(layout.below(label, max_rows=3))

        # Pass 1: exact dictionary match.
        for cand in candidates:
            hit = match_known_color(cand.text)
            if hit and cand.text.strip().upper() == hit:
                return FieldResult(
                    value=hit,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )

        # Pass 2: fuzzy dictionary match, but only on tokens that actually
        # look like colour words (no digits/slashes).
        for cand in candidates:
            if not _looks_like_colour_token(cand.text):
                continue
            hit = match_known_color(cand.text)
            if hit:
                return FieldResult(
                    value=hit,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ) * 0.9,
                )

    # No Pass-3 fallback: if we can't match a known colour, return empty
    # rather than emit a garbage value like "CUSTOM" or "ENGINE".

    # Whole-document scan, most-frequent dictionary hit wins, but require
    # EXACT match (the source word must equal a known colour after
    # strip/upper) to avoid fuzzy false positives from distant tokens.
    counts: dict[str, int] = {}
    best_word: dict[str, Word] = {}
    for word in layout.words:
        if not _looks_like_colour_token(word.text):
            continue
        cleaned = word.text.strip(" .:-").upper()
        if cleaned in KNOWN_COLORS:
            counts[cleaned] = counts.get(cleaned, 0) + 1
            if cleaned not in best_word or word.score > best_word[cleaned].score:
                best_word[cleaned] = word
    if counts:
        winner = max(counts.items(), key=lambda kv: (kv[1], best_word[kv[0]].score))[0]
        w = best_word[winner]
        return FieldResult(
            value=winner,
            confidence=_score(
                format_valid=True,
                dict_or_checksum=True,
                ocr_high=w.score >= 0.9,
            ) * (0.85 if counts[winner] >= 2 else 0.65),
        )
    t = layout.raw_text or ""
    m = re.search(
        # "COLOUP" is a common OCR variant of "COLOUR" (P/R confusion).
        r"(?i)vehicle\s*colou?[rp]?\s*[:.\s]*([A-Za-z]{3,16})",
        t,
    )
    if m:
        hit = match_known_color(m.group(1))
        if hit:
            return FieldResult(
                value=hit,
                confidence=_score(format_valid=True, dict_or_checksum=True) * 0.72,
            )
    m2 = re.search(r"(?i)COLO(?:U?[RP]?)\s*[:.\s]*(CUSTOM|WHITE|BLACK|RED|GREEN|BLUE|SILVER|GREY|GRAY|BEIGE|GOLD|MAROON|YELLOW|ORANGE|BROWN|CREAM)", t)
    if m2:
        return FieldResult(
            value=m2.group(1).upper(),
            confidence=_score(format_valid=True, dict_or_checksum=True) * 0.7,
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Contact / phone
# ---------------------------------------------------------------------------


def extract_contact(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["contact"])
    if label:
        joined = _join_value(_value_neighbours(layout, label, limit=4))
        phone = normalize_phone(joined)
        if phone:
            return FieldResult(
                value=phone,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_contact(layout.raw_text)


def regex_fallback_contact(text: str) -> FieldResult:
    phone = normalize_phone(text)
    if phone:
        return FieldResult(value=phone, confidence=_score(format_valid=True))
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Engine capacity
# ---------------------------------------------------------------------------


def extract_engine_capacity(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["engine_capacity"])
    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            cleaned = clean_trailing(cand.text)
            if not cleaned or not re.search(r"\d", cleaned):
                continue
            result = capacity_in_range(cleaned)
            if result:
                return FieldResult(
                    value=result,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )
    return regex_fallback_capacity(layout.raw_text)


def regex_fallback_capacity(text: str) -> FieldResult:
    m = re.search(r"(?i)(?:capacity|cap)[:\s.]*(\d[\d.\-:]+)", text)
    if m:
        result = capacity_in_range(m.group(1).replace(":", "."))
        if result:
            return FieldResult(value=result, confidence=_score(format_valid=True))
    m = re.search(r"\b(\d{3,5}\s*cc)\b", text, re.I)
    if m:
        return FieldResult(
            value=m.group(1).upper().replace(" ", ""),
            confidence=_score(format_valid=True),
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Fees
# ---------------------------------------------------------------------------


def extract_license_fee(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["license_fee"])
    if label:
        joined = _join_value(_value_neighbours(layout, label, limit=6))
        amount = fee_in_range(joined, 1000, 50000)
        if amount:
            return FieldResult(
                value=amount,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_license_fee(layout.raw_text)


def regex_fallback_license_fee(text: str) -> FieldResult:
    m = re.search(
        r"(?i)licen[cs]e\s*fee[^=\n]{0,40}=N=\s*([\d,]+(?:\.\d+)?)",
        text,
    )
    if m:
        amount = m.group(1).replace(",", "")
        try:
            f = float(amount)
        except ValueError:
            f = 0.0
        if 100 <= f <= 500000 and not is_likely_calendar_year(f):
            return FieldResult(
                value=amount,
                confidence=_score(format_valid=True) * 0.9,
            )
    for pattern in (
        r"(?i)licen[cs]e\s*fee\S*\s*\n\s*(\d{4,5})\b",
        r"(?i)licen[cs]e\s*fee[^\d]{0,10}([\d,]+(?:\.\d+)?)",
    ):
        for m in re.finditer(pattern, text):
            amount = m.group(1).replace(",", "")
            try:
                f = float(amount)
            except ValueError:
                continue
            if is_likely_calendar_year(f) and 1000 <= f <= 9999:
                continue
            if 1000 <= f <= 50000:
                return FieldResult(value=amount, confidence=_score(format_valid=True))
    return FieldResult.empty()


def extract_sms_renewal_fee(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["sms_renewal_fee"])
    if label:
        joined = _join_value(_value_neighbours(layout, label, limit=6))
        amount = fee_in_range(joined, 50, 5000)
        if amount:
            return FieldResult(
                value=amount,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_sms_fee(layout.raw_text)


def regex_fallback_sms_fee(text: str) -> FieldResult:
    m = re.search(
        r"(?i)sms[^=\n]{0,25}=N=\s*([\d,]+(?:\.\d+)?)",
        text,
    )
    if m:
        amount = m.group(1).replace(",", "")
        try:
            f = float(amount)
        except ValueError:
            f = 0.0
        if 50 <= f <= 5000 and not is_likely_calendar_year(f):
            return FieldResult(
                value=amount,
                confidence=_score(format_valid=True) * 0.88,
            )
    for pattern in (
        r"(?i)sms\s*\.?\s*fee\s*[:\-]?\s*(\d+)",
        r"(?i)sms\s*f\S*\s*[:\-]?\s*(\d+)",
    ):
        m = re.search(pattern, text)
        if m:
            amount = m.group(1)
            try:
                f = float(amount)
            except ValueError:
                continue
            if 50 <= f <= 5000:
                return FieldResult(value=amount, confidence=_score(format_valid=True))
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Weights, persons
# ---------------------------------------------------------------------------


def _first_number(val: str) -> Optional[str]:
    m = re.search(r"[\d,]+(?:\.\d+)?", val or "")
    return m.group(0).replace(",", "") if m else None


def extract_net_weight(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["net_weight"])
    if label:
        joined = _join_value(_value_neighbours(layout, label, limit=4))
        n = _first_number(joined)
        if n:
            return FieldResult(
                value=n,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    t = layout.raw_text or ""
    # OCR may glue ".NET" (dot-URL noise) in front of NET WEIGHT, or "NET.WEIGHT".
    m = re.search(
        r"(?i)\.?\s*net\.?\s*we[1i@]g?h?t\s*[:.\s,]+([\d,]+(?:\.\d+)?)",
        t,
    )
    if m:
        return FieldResult(
            value=m.group(1).replace(",", ""),
            confidence=_score(format_valid=True) * 0.7,
        )
    return FieldResult.empty()


def extract_load_weight(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["load_weight"])
    if label:
        joined = _join_value(_value_neighbours(layout, label, limit=4))
        n = _first_number(joined)
        if n:
            return FieldResult(
                value=n,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    t = layout.raw_text or ""
    m = re.search(
        r"(?i)weight\s*of\s*load\s*to\s*carry\s*[:.\s]+([\d,]+(?:\.\d+)?)",
        t,
    )
    if m:
        return FieldResult(
            value=m.group(1).replace(",", ""),
            confidence=_score(format_valid=True) * 0.7,
        )
    return FieldResult.empty()


def extract_persons(layout: PageLayout) -> FieldResult:
    """
    Only trust a seating count when it appears right after the field
    label in full text.  Layout-adjacent digits are often years (``2026``)
    or fragments from ``1.6-2.0`` / line noise.
    """
    t = (layout.raw_text or "").replace("\n", " ")
    m = re.search(
        r"(?i)no\.?\s*of\s*persons?\s*to\s*carry\s*:\s*(\d{1,2})\b",
        t,
    )
    if m:
        n = int(m.group(1))
        if 1 <= n <= 20:
            return FieldResult(
                value=str(n),
                confidence=_score(format_valid=True) * 0.75,
            )
    if re.search(
        r"(?i)no\.?\s*of\s*persons?\s*to\s*carry\s*:\s*(?:$|date|expiry|issued|"
        r"[-–\s]*20[\d]{2})",
        t,
    ) or re.search(
        r"(?i)persons?\s*to\s*carry[^:]{0,30}:\s*DATE",
        t,
    ):
        return FieldResult.empty()
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# eVreg
# ---------------------------------------------------------------------------


def extract_evreg(layout: PageLayout) -> FieldResult:
    """
    Prefer a ``VL…`` eVREG id from the line ``eVREG No.`` before spatial
    tokens, which are often the chassis + label glued (``CHASISNO4T3…``).
    """
    t = (layout.raw_text or "").replace("\n", " ")
    m = re.search(
        r"(?i)evreg\s*no\.?\s*[:.\s_\-]*\s*(VL[0-9A-Za-z]{5,20})",
        t,
    )
    if m:
        token = clean_token(m.group(1))
        if len(token) >= 8 and "CHASIS" not in token:
            return FieldResult(
                value=token,
                confidence=_score(
                    format_valid=True,
                    dict_or_checksum=True,
                )
                * 0.9,
            )

    label = layout.find_label(LABEL_ALIASES["evreg"])
    if label:
        for cand in _value_neighbours(layout, label, limit=6):
            token = clean_token(cand.text)
            if token.startswith("NO"):
                token = token[2:]
            if not token:
                continue
            if re.match(r"^(PIN|IN)\d", token):
                continue
            u = token.upper()
            if "CHASIS" in u or "CHASS" in u or (len(token) == 17 and u.startswith("4T")):
                continue
            if u.startswith("VL") and len(token) >= 6:
                return FieldResult(
                    value=token,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )
    return regex_fallback_evreg(t)


def regex_fallback_evreg(text: str) -> FieldResult:
    m = re.search(
        r"(?i)evreg\s*no\.?\s*[:.\s_\-]*\s*([A-Za-z0-9]{6,24})",
        text,
    )
    if m:
        raw = m.group(1)
        token = clean_token(raw)
        if not token or len(token) < 6:
            return FieldResult.empty()
        if re.match(r"^(PIN|IN)\d", token):
            return FieldResult.empty()
        if "CHASIS" in token.upper() or "CHASS" in token.upper():
            return FieldResult.empty()
        if len(token) == 17 and not token.upper().startswith("VL"):
            vin = normalize_vin(raw) or normalize_vin(token)
            if vin and vin.startswith("4T"):
                return FieldResult.empty()
        return FieldResult(
            value=token,
            confidence=_score(format_valid=True) * 0.85,
        )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


def _find_date_in_words(words: Iterable[Word]) -> Optional[str]:
    for w in words:
        m = DATE_RE.search(w.text)
        if m:
            return m.group(1)
    return None


def extract_date_issued(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["date_issued"])
    if label:
        cands = _value_neighbours(layout, label, limit=6)
        ds = _find_date_in_words(cands)
        if ds:
            return FieldResult(
                value=ds,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_date_issued(layout.raw_text)


def regex_fallback_date_issued(text: str) -> FieldResult:
    for pattern in (
        r"(?i)(?:d|c)a[lt]e\s*[il1]ssued\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)issued\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)ued\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
    ):
        m = re.search(pattern, text)
        if m:
            return FieldResult(value=m.group(1), confidence=_score(format_valid=True))
    m = DATE_RE.search(text)
    if m:
        return FieldResult(value=m.group(1), confidence=_score(format_valid=True) * 0.5)
    return FieldResult.empty()


def extract_expiry_date(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["expiry_date"])
    if label:
        cands = _value_neighbours(layout, label, limit=6)
        ds = _find_date_in_words(cands)
        if ds:
            return FieldResult(
                value=ds,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=label.score >= 0.9,
                ),
            )
    return regex_fallback_expiry(layout.raw_text)


def regex_fallback_expiry(text: str) -> FieldResult:
    for pattern in (
        r"(?i)(?:x|e)piry\s*(?:date|da[lt]e)?\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)ry\s*date\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)piry\s*date\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        # OCR drops the 'i' or merges tokens on older single-license pages
        r"(?i)expry\s*date\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)exp(?:iry|ry|\.)\s*(?:dt\.?|date)?\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        r"(?i)e\s*x\s*p\s*[:\-]?\s*(\d{1,2}/\d{1,2}/\d{4})",
        # "ExtD3e15/10/2025" style OCR corruption
        r"(?i)ext\S{0,4}[:\s](\d{1,2}/\d{1,2}/\d{4})",
    ):
        m = re.search(pattern, text)
        if m:
            return FieldResult(value=m.group(1), confidence=_score(format_valid=True))
    dates = DATE_RE.findall(text)
    if len(dates) >= 2:
        return FieldResult(value=dates[1], confidence=_score(format_valid=True) * 0.5)
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Old reg
# ---------------------------------------------------------------------------


def extract_old_reg(layout: PageLayout) -> FieldResult:
    label = layout.find_label(LABEL_ALIASES["old_reg"])
    if label:
        for cand in _value_neighbours(layout, label, limit=4):
            cleaned = clean_trailing(cand.text)
            if not cleaned:
                continue
            low = cleaned.lower().strip(".: ")
            if low in {"no", "n0", "none", "nil", "na", "n/a"}:
                continue
            if re.fullmatch(r"[.:/\- ]*no[.:/\- ]*", cleaned, re.I):
                continue
            plate = normalize_plate(cleaned)
            if plate:
                return FieldResult(
                    value=plate,
                    confidence=_score(
                        label_matched=True,
                        format_valid=True,
                        dict_or_checksum=plate_prefix_is_known(plate),
                        ocr_high=_anchor_ocr_high(label, cand),
                    ),
                )
            return FieldResult(
                value=cleaned,
                confidence=_score(
                    label_matched=True,
                    format_valid=True,
                    ocr_high=_anchor_ocr_high(label, cand),
                ) * 0.7,
            )
    return FieldResult.empty()


# ---------------------------------------------------------------------------
# Top-level parser
# ---------------------------------------------------------------------------


def _pick_non_empty(*results: FieldResult) -> FieldResult:
    for r in results:
        if r.value:
            return r
    return results[-1] if results else FieldResult.empty()


def extract_all_fields(layout: PageLayout) -> dict[str, FieldResult]:
    """
    Run every field extractor on ``layout`` and return a
    ``{api_field_name -> FieldResult}`` map.  Date-pair correction is
    applied so the returned map is immediately usable by reconcilers and
    result builders.

    Separated from :func:`parse_vehicle_license` so the reconciliation
    layer can call it per receipt-half and vote at the field level.
    """
    make = extract_vehicle_make(layout)
    model = extract_vehicle_model(layout, make_hint=make.value)

    owner = extract_owner_name(layout)
    address = extract_address(layout)
    file_num = extract_file_number(layout)
    reg = extract_registration_number(layout)
    engine = extract_engine_number(layout)
    chassis = extract_chassis_number(layout)
    vtype = extract_vehicle_type(layout)
    colour = extract_colour(layout)
    contact = extract_contact(layout)
    capacity = extract_engine_capacity(layout)
    lic_fee = extract_license_fee(layout)
    sms_fee = extract_sms_renewal_fee(layout)
    net_w = extract_net_weight(layout)
    load_w = extract_load_weight(layout)
    persons = extract_persons(layout)
    evreg = extract_evreg(layout)
    issued = extract_date_issued(layout)
    expiry = extract_expiry_date(layout)
    old_reg = extract_old_reg(layout)

    fixed_issued, fixed_expiry = fix_date_pair(issued.value, expiry.value, layout.raw_text)
    if fixed_issued != issued.value:
        issued = FieldResult(value=fixed_issued, confidence=issued.confidence, warnings=issued.warnings)
    if fixed_expiry != expiry.value:
        expiry = FieldResult(value=fixed_expiry, confidence=expiry.confidence, warnings=expiry.warnings)

    return {
        "ownerName": owner,
        "address": address,
        "fileNumber": file_num,
        "registrationNumber": reg,
        "engineNumber": engine,
        "chassisNumber": chassis,
        "vehicleMake": make,
        "vehicleType": vtype,
        "vehicleModel": model,
        "colour": colour,
        "contact": contact,
        "engineCapacity": capacity,
        "licenseFee": lic_fee,
        "smsRenewalFee": sms_fee,
        "netWeight": net_w,
        "weightOfLoadToCarry": load_w,
        "numberOfPersonsToCarry": persons,
        "eVregNumber": evreg,
        "dateIssued": issued,
        "expiryDate": expiry,
        "oldRegNumber": old_reg,
    }


def build_result_from_fields(
    field_map: dict[str, FieldResult],
    page: int,
    raw_text: str,
) -> VehicleLicenseResult:
    """Turn a field_map into the public ``VehicleLicenseResult``."""
    field_conf = {k: round(v.confidence, 4) for k, v in field_map.items() if v.value}
    populated = [v.confidence for v in field_map.values() if v.value]
    overall = round(sum(populated) / len(populated), 4) if populated else 0.0

    warnings: list[str] = []
    for name, res in field_map.items():
        for w in res.warnings:
            warnings.append(f"{name}:{w}")

    return VehicleLicenseResult(
        page=page,
        ownerName=field_map["ownerName"].value,
        address=field_map["address"].value,
        fileNumber=field_map["fileNumber"].value,
        registrationNumber=field_map["registrationNumber"].value,
        engineNumber=field_map["engineNumber"].value,
        chassisNumber=field_map["chassisNumber"].value,
        vehicleMake=field_map["vehicleMake"].value,
        vehicleType=field_map["vehicleType"].value,
        vehicleModel=field_map["vehicleModel"].value,
        colour=field_map["colour"].value,
        contact=field_map["contact"].value,
        engineCapacity=field_map["engineCapacity"].value,
        licenseFee=field_map["licenseFee"].value,
        smsRenewalFee=field_map["smsRenewalFee"].value,
        netWeight=field_map["netWeight"].value,
        weightOfLoadToCarry=field_map["weightOfLoadToCarry"].value,
        numberOfPersonsToCarry=field_map["numberOfPersonsToCarry"].value,
        eVregNumber=field_map["eVregNumber"].value,
        dateIssued=field_map["dateIssued"].value,
        expiryDate=field_map["expiryDate"].value,
        oldRegNumber=field_map["oldRegNumber"].value,
        rawText=raw_text,
        confidence=overall,
        fieldConfidence=field_conf,
        warnings=warnings,
    )


def parse_vehicle_license(layout: PageLayout, page: int) -> VehicleLicenseResult:
    """Single-pass extraction (no receipt-half reconciliation)."""
    field_map = extract_all_fields(layout)
    return build_result_from_fields(field_map, page=page, raw_text=layout.raw_text)
