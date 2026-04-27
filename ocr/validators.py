"""
Value-level validators and normalisers.

Each function takes a raw OCR string and returns either a normalised
value or ``None``.  Nothing here is file-/layout-aware - the goal is to
centralise all string-level sanity checks.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Iterable, Optional

try:
    from rapidfuzz import fuzz, process
    _HAVE_RAPIDFUZZ = True
except Exception:  # pragma: no cover - defensive, dep is required
    _HAVE_RAPIDFUZZ = False


from ocr.dictionaries import (
    KNOWN_COLORS,
    KNOWN_MAKES,
    KNOWN_VEHICLE_TYPES,
    MAKE_TO_MODELS,
    NG_PLATE_STATE_PREFIXES,
)


# ---------------------------------------------------------------------------
# Basic cleaners
# ---------------------------------------------------------------------------


def clean_token(value: str) -> str:
    """Strip everything except [A-Z0-9] after upper-casing."""
    return re.sub(r"[^A-Z0-9]", "", (value or "").upper())


def clean_trailing(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    v = value.strip().strip(":-.").strip()
    return v or None


# ---------------------------------------------------------------------------
# Plate normalisation
# ---------------------------------------------------------------------------


_PLATE_DIGIT_MAP = str.maketrans({
    "O": "0", "Q": "0", "D": "0", "I": "1", "L": "1",
    "Z": "2", "S": "5", "B": "8", "G": "6",
})

# Reverse map: when a position that *should* be alphabetic comes back with a
# digit (OCR misread a letter as a digit), try mapping back.  Only the most
# common confusions are listed; ambiguous cases (1 -> I or L) prefer I.
_PLATE_ALPHA_MAP = str.maketrans({
    "0": "O", "1": "I", "2": "Z", "5": "S", "6": "G", "8": "B",
})


# Common OCR-read form words that happen to fit the plate shape
# (e.g. "CHA55IS" = CHASSIS with S->5, "ENG1NE", etc).  We reject any
# normalised plate whose letters-only projection matches one of these.
_PLATE_WORD_BLACKLIST = frozenset({
    "CHASSIS", "CHASIS", "ENGINE", "VEHICLE", "LICENSE", "LICENCE",
    "NUMBER", "ADDRESS", "CAPACITY", "EXPIRY", "ISSUED", "REGIST",
    "COLOUR", "COLOR", "HACKNEY", "PORTION", "REMOVE", "TRUCK",
    "CONTACT", "OWNERS", "OWNER",
})


def normalize_plate(value: str) -> Optional[str]:
    """
    Normalise a Nigerian plate.  Accepts 3 letters + 2 or 3 digits + 2
    letters.  Returns the normalised uppercase plate or ``None`` if the
    shape cannot be rescued via standard OCR substitutions, or the
    letters spell out a common form word.
    """
    token = clean_token(value)
    if not (7 <= len(token) <= 8):
        return None

    for digit_len in (2, 3):
        expected_len = 3 + digit_len + 2
        if len(token) != expected_len:
            continue
        prefix = token[:3]
        middle = token[3:3 + digit_len]
        suffix = token[3 + digit_len:]
        # If a digit landed in an alpha-only position, try the reverse OCR
        # map (0 -> O, 8 -> B, 5 -> S, ...).  Only accept the rescue when
        # the resulting prefix is in the known Nigerian state-prefix list,
        # so we never invent letters that produce an unverifiable plate.
        if not prefix.isalpha():
            alt_prefix = prefix.translate(_PLATE_ALPHA_MAP)
            if alt_prefix.isalpha() and plate_prefix_is_known(alt_prefix):
                prefix = alt_prefix
        if not suffix.isalpha():
            alt_suffix = suffix.translate(_PLATE_ALPHA_MAP)
            if alt_suffix.isalpha():
                suffix = alt_suffix
        if not (prefix.isalpha() and suffix.isalpha()):
            continue
        middle_fixed = middle.translate(_PLATE_DIGIT_MAP)
        if not middle_fixed.isdigit():
            continue
        # Reject if the letter-only projection spells a common form word.
        letters_only = prefix + suffix
        if letters_only in _PLATE_WORD_BLACKLIST:
            return None
        # Undo digit->letter OCR substitutions in the WHOLE token and
        # check if the result is a common form word ("CHA55IS" -> CHASSIS).
        digit_to_letter = str.maketrans({"0": "O", "1": "I", "5": "S", "8": "B", "6": "G", "2": "Z"})
        as_letters = token.translate(digit_to_letter)
        if as_letters in _PLATE_WORD_BLACKLIST:
            return None
        plate = f"{prefix}{middle_fixed}{suffix}"
        # If the prefix is unknown, try common OCR confusions (T↔L, 1↔I)
        # before giving up.  Handles "TSD682YK" → "LSD682YK" (Lagos state).
        if not plate_prefix_is_known(plate):
            for swap_from, swap_to in (("T", "L"), ("L", "T"), ("1", "I"), ("I", "1")):
                alt = prefix.replace(swap_from, swap_to)
                if alt != prefix and plate_prefix_is_known(f"{alt}{middle_fixed}{suffix}"):
                    return f"{alt}{middle_fixed}{suffix}"
        return plate
    return None


def plate_prefix_is_known(plate: str) -> bool:
    if not plate or len(plate) < 3:
        return False
    prefix = plate[:3].upper()
    return (
        prefix in NG_PLATE_STATE_PREFIXES
        or prefix[:2] in NG_PLATE_STATE_PREFIXES
    )


# ---------------------------------------------------------------------------
# VIN (ISO 3779 + checksum)
# ---------------------------------------------------------------------------


_VIN_CHARS_RE = re.compile(r"^[A-HJ-NPR-Z0-9]{17}$")

# ISO 3779 transliteration table.
_VIN_TRANSLIT = {
    "A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7, "H": 8,
    "J": 1, "K": 2, "L": 3, "M": 4, "N": 5, "P": 7, "R": 9,
    "S": 2, "T": 3, "U": 4, "V": 5, "W": 6, "X": 7, "Y": 8, "Z": 9,
}
_VIN_WEIGHTS = [8, 7, 6, 5, 4, 3, 2, 10, 0, 9, 8, 7, 6, 5, 4, 3, 2]


_VIN_LABEL_FRAGMENTS = {
    "NUMBER", "NUMBE", "NUMB", "CHASSI", "CHASSIS", "FRAME",
    "VEHICLE", "MODEL", "TRUCK", "MAKE", "ENGINE",
    # Common form words OCR'd as VIN-shaped tokens
    "TRANSACT", "TRANSAC", "ANSACT", "FANSAC", "ANSACTION",
    "DATEISSUED", "EXPIRY",
    # Fee / payment text that concatenates into 17-char sliding windows
    "SMSFEE", "MSFEE", "YOUHAV", "YOUHAVE", "FEEPAID", "RADIOL",
    # Header / watermark text fragments
    "HACKNEY", "HACKNE", "LAGOSS", "PERMIT", "LICENS",
    # Date fragments stitched across tokens
    "DATE04", "DATE15", "DATE11", "DATE03", "DATEIS",
    # W-series receipt numbers at bottom of sticker (W1390XXXXXX)
    "W1390", "W1391", "W1392", "W1393", "W1394",
    # PIN / eVreg prefix leakage
    "PIN851", "PIN852", "PIN853",
}

_VIN_NOISE = {
    "REMOVE", "PORTION", "REMOVETHISPORTION", "VEHICLELICENSE",
    "STATEVEHICLELICENSE", "HACKNEYPERMIT", "TRANSACTIONFEE",
    "VEHICLEMODELTRUCK", "VEHICLEMAKE", "VEHICLEMODEL",
}


def _vin_looks_like_form_word_soup(token: str) -> bool:
    """
    Reject 17-char blobs that are glued form words (NET WEIGHT, ENGINE,
    CHASIS NO…), not ISO VINs.  E.g. ``TWE1GHT96400ENG1N``.
    Also rejects date/fee text that slides into 17-char windows such as
    ``MSFEE2006250Y0UHA`` or ``YDATE04112025L1CE``.
    """
    u = (token or "").upper()
    if re.search(
        r"(WE1GHT|WEIGHT|W(E|3)E(1|I)GHT|ENG(1|I)N|ENGINE|"
        r"NETWE(1|I)G?HT|CHASISNO?|REGISTR|CAPACIT|PERSONN|REMOV|"
        r"STATEDATE|SMSFEE|MSFEE|YOUHAVE|YOUHAV|HACKNEY|HACKNE|"
        r"DATEIS|DATE04|DATE15|DATE11|DATE03|FEEPAID|RADIOL|"
        r"LICENS|PERMIT|LAGOSS|W1390|W1391|W1392|PIN851|PIN852)",
        u,
    ):
        return True
    if re.search(
        r"(?i)TWE1|1GHT9|E1GHT|GHT96|NG1N$|96400E",
        u,
    ):
        return True
    # 7+ consecutive digits strongly suggests a date or fee concatenation
    # (e.g. "04112025xxxx", "2006250yyyy").  Real VINs can end with 6
    # consecutive digits (e.g. "XLRTE85XC0E730871") so 6 is not safe to
    # reject; 7 catches the common date/fee patterns without false-positives.
    if re.search(r"\d{7,}", u):
        return True
    return False


def normalize_vin(value: str) -> Optional[str]:
    """
    Normalise a raw OCR token into a VIN candidate.  Applies the usual
    OCR-confusion substitutions (O->0, I->1, Q->0) and sanity-checks the
    charset, alpha/digit balance, and label-fragment leakage.
    Does NOT enforce the ISO 3779 checksum - use :func:`vin_checksum_ok`
    separately so callers can keep low-confidence VINs with a warning.
    """
    token = clean_token(value)
    if len(token) != 17:
        return None
    if any(noise in token for noise in _VIN_NOISE):
        return None
    alpha_only = re.sub(r"[0-9]", "", token)
    if any(noise in alpha_only for noise in _VIN_NOISE):
        return None
    if any(frag in alpha_only for frag in _VIN_LABEL_FRAGMENTS):
        return None
    if sum(c.isalpha() for c in token) < 3:
        return None
    if _vin_looks_like_form_word_soup(token):
        return None
    # Reject word-like candidates: a real VIN rarely has more than 6
    # consecutive letters (WMI 3 + a few VDS letters).  Tokens like
    # "TRANSACT0NB104NAV" and "FANSAC10NDATU04N0" are OCR'd words, not
    # VINs.
    max_run = 0
    run = 0
    for c in token:
        if c.isalpha():
            run += 1
            if run > max_run:
                max_run = run
        else:
            run = 0
    if max_run > 6:
        return None
    token = token.translate(str.maketrans({"O": "0", "Q": "0", "I": "1"}))
    if not _VIN_CHARS_RE.match(token):
        return None
    if sum(c.isdigit() for c in token) < 3:
        return None
    return token


# North-American WMI prefixes (first char) where ISO 3779 check digit is
# enforced in practice.  European/Asian makers often ignore it, so we
# should NOT warn on those checksum failures.
_VIN_CHECKSUM_ENFORCING_PREFIXES = frozenset({"1", "2", "3", "4", "5"})


def vin_checksum_enforced(vin: str) -> bool:
    """Return True if the ISO 3779 check digit is reliably enforced for
    this VIN's region (North America).  For European/Asian VINs the
    check digit is optional, so a failure is not meaningful."""
    if not vin:
        return False
    return vin[0] in _VIN_CHECKSUM_ENFORCING_PREFIXES


def vin_checksum_ok(vin: str) -> bool:
    """
    Verify the ISO 3779 VIN check digit (position 9).  North American
    manufacturers enforce this; many imports do not.  Treat as a soft
    signal only.
    """
    if not vin or len(vin) != 17:
        return False
    if not _VIN_CHARS_RE.match(vin):
        return False
    total = 0
    for ch, weight in zip(vin, _VIN_WEIGHTS):
        if ch.isdigit():
            v = int(ch)
        else:
            v = _VIN_TRANSLIT.get(ch, -1)
            if v < 0:
                return False
        total += v * weight
    remainder = total % 11
    expected = "X" if remainder == 10 else str(remainder)
    return vin[8] == expected


# Single-character OCR confusions.  Used by :func:`vin_checksum_rescue` to
# repair a 17-char VIN whose shape is correct but whose ISO 3779 checksum
# fails by exactly one character.  Only chars in the VIN charset (no I/O/Q)
# are listed - subbing TO an excluded char would never produce a valid VIN.
_VIN_OCR_CONFUSIONS: dict[str, tuple[str, ...]] = {
    "0": ("8", "9", "6", "D", "C"),
    "1": ("7",),
    "2": ("7", "Z"),
    "3": ("8",),
    "5": ("S", "6", "8", "3"),
    "6": ("G", "8", "5", "0", "C"),
    "7": ("1", "2"),
    "8": ("B", "0", "5", "6", "3"),
    "9": ("0",),
    "B": ("8", "R", "P"),
    "C": ("G", "0", "6"),
    "D": ("0",),
    "G": ("6", "C"),
    "P": ("R", "B"),
    "R": ("B", "P"),
    "S": ("5",),
    "Z": ("2",),
}


def vin_checksum_rescue(vin: str) -> Optional[str]:
    """
    When a VIN passes shape but fails the ISO 3779 checksum, try a single
    OCR-confusion substitution at each non-check position; return the
    repaired VIN only if exactly one substitution makes the checksum pass.

    Restricted to checksum-enforcing regions (North American WMI), because
    European/Asian VINs fail the checksum routinely without being wrong -
    "rescuing" them would actively corrupt correct values.
    """
    if not vin or len(vin) != 17 or not _VIN_CHARS_RE.match(vin):
        return None
    if not vin_checksum_enforced(vin):
        return None
    if vin_checksum_ok(vin):
        return vin

    rescued: set[str] = set()
    chars = list(vin)
    for i in range(17):
        if i == 8:
            # Subbing the check digit itself is what the checksum verifies
            # against - skip, it would be circular.
            continue
        original = chars[i]
        for sub in _VIN_OCR_CONFUSIONS.get(original, ()):
            if sub == original:
                continue
            chars[i] = sub
            candidate = "".join(chars)
            if _VIN_CHARS_RE.match(candidate) and vin_checksum_ok(candidate):
                rescued.add(candidate)
                if len(rescued) > 1:
                    chars[i] = original
                    return None  # ambiguous - refuse to guess
        chars[i] = original
    if len(rescued) == 1:
        return next(iter(rescued))
    return None


# ---------------------------------------------------------------------------
# Fuzzy dictionary matching
# ---------------------------------------------------------------------------


def fuzzy_match(
    token: str,
    choices: Iterable[str],
    max_distance: int = 2,
    min_ratio: int = 85,
) -> Optional[str]:
    """
    Return the best fuzzy match from ``choices`` for ``token`` provided
    it is within ``max_distance`` edits OR scores at least ``min_ratio``
    on the rapidfuzz WRatio scale.  Returns ``None`` otherwise.
    """
    if not token:
        return None
    choices_list = [c for c in choices if c]
    if not choices_list:
        return None

    token_up = token.strip().upper()
    if token_up in {c.upper() for c in choices_list}:
        for c in choices_list:
            if c.upper() == token_up:
                return c

    if not _HAVE_RAPIDFUZZ:
        return None

    # Only allow candidates whose length is within max_distance of the
    # token length.  This kills the rapidfuzz WRatio/partial_ratio
    # substring bug where "TRANSFERRED" scores ~90 against "RED".
    length_filtered = [
        c for c in choices_list if abs(len(c) - len(token_up)) <= max_distance
    ]
    if not length_filtered:
        return None

    # Use plain fuzz.ratio (whole-string Levenshtein-like) to avoid
    # substring false positives.
    best = process.extractOne(
        token_up,
        length_filtered,
        scorer=fuzz.ratio,
    )
    if not best:
        return None
    match, score, _ = best
    if score >= min_ratio:
        return match

    # Length-normalised edit-distance check as a secondary safety net.
    if score >= 100 - (100 * 2 * max_distance / max(len(token_up), 1)):
        return match
    return None


def match_known_make(token: str) -> Optional[str]:
    if not token:
        return None
    t = token.strip().upper()
    if t in KNOWN_MAKES:
        return t
    # Prevent short words (like 'DAF', 'KIA', 'BMW') from fuzzy matching into
    # other short makes. Require exact match for tokens <= 3 characters.
    if len(t) <= 3:
        return None
    return fuzzy_match(t, KNOWN_MAKES, max_distance=2, min_ratio=88)


def match_known_color(token: str) -> Optional[str]:
    if not token:
        return None
    t = clean_token(token)
    if t in KNOWN_COLORS:
        return t
    return fuzzy_match(t, KNOWN_COLORS, max_distance=1, min_ratio=90)


def match_known_type(token: str) -> Optional[str]:
    if not token:
        return None
    t = clean_token(token)
    if t in KNOWN_VEHICLE_TYPES:
        return t
    return fuzzy_match(t, KNOWN_VEHICLE_TYPES, max_distance=1, min_ratio=88)


def match_known_model(make: Optional[str], token: str) -> Optional[str]:
    if not token:
        return None
    t = clean_token(token)
    if not t:
        return None
    if make:
        models = MAKE_TO_MODELS.get(make.upper())
        if models:
            if t in {clean_token(m) for m in models}:
                # Return the canonical form (keep hyphens if present).
                for m in models:
                    if clean_token(m) == t:
                        return m
            hit = fuzzy_match(t, [clean_token(m) for m in models], max_distance=1, min_ratio=90)
            if hit:
                for m in models:
                    if clean_token(m) == hit:
                        return m
    return None


# ---------------------------------------------------------------------------
# Numeric sanity
# ---------------------------------------------------------------------------


def is_likely_calendar_year(f: float) -> bool:
    """
    4-digit amounts like 2026 are common on form dates and must not
    be treated as licence / SMS fee amounts.
    """
    if abs(f - int(f)) > 1e-9:
        return False
    y = int(f)
    return 2000 <= y <= 2039


def fee_in_range(value: str, lo: float, hi: float) -> Optional[str]:
    cleaned = re.sub(r"\d{1,2}/\d{1,2}/\d{4}", "", value or "")
    for n in re.findall(r"[\d,]+(?:\.\d+)?", cleaned):
        amount = n.replace(",", "")
        try:
            f = float(amount)
        except ValueError:
            continue
        if is_likely_calendar_year(f):
            continue
        if lo <= f <= hi:
            return amount
    return None


def capacity_in_range(value: str) -> Optional[str]:
    """
    Coerce an engine-capacity string into a canonical form.
    Accepts things like '2.5', '2.500', '2500', '2500CC', '2-5'.
    Returns a normalised string or ``None``.
    """
    if not value:
        return None
    raw = value.strip().lstrip(".")
    raw = raw.replace(":", ".")
    if re.fullmatch(r"\d\.\d{3}", raw):
        return raw[:3] + "-" + raw[3:]
    if re.fullmatch(r"\d\.\d{1,2}", raw):
        idx = raw.index(".") + 2
        if idx < len(raw):
            return raw[:idx] + "-" + raw[idx:]
        return raw
    if re.fullmatch(r"\d{3,5}", raw):
        return raw + "CC"
    if re.fullmatch(r"\d{3,5}\s*CC", raw, re.I):
        return raw.upper().replace(" ", "")
    if re.fullmatch(r"\d\.\d\s*-\s*\d{1,2}", raw):
        return re.sub(r"\s+", "", raw)
    if len(raw) <= 2 and raw.isdigit():
        return None
    return raw


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------


DATE_RE = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b")


def parse_date(value: str) -> Optional[datetime]:
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(value, fmt)
        except (ValueError, TypeError):
            continue
    return None


def fix_date_pair(
    issued: Optional[str],
    expiry: Optional[str],
    raw_text: str = "",
) -> tuple[Optional[str], Optional[str]]:
    if not issued or not expiry:
        return issued, expiry
    d1 = parse_date(issued)
    d2 = parse_date(expiry)
    if not d1 or not d2:
        return issued, expiry
    # Vehicle licenses are normally valid for ~1 year; if the two dates
    # are < 30 days apart, one of them was misdetected - try to rescue
    # by scanning the raw text for a date ~1 year apart.
    if abs((d2 - d1).days) < 30 and raw_text:
        all_dates = list(dict.fromkeys(DATE_RE.findall(raw_text)))
        parsed_pairs = [(ds, parse_date(ds)) for ds in all_dates]
        parsed_pairs = [(s, d) for s, d in parsed_pairs if d]
        # Prefer a date that's 330-400 days after d1.
        for s, d in parsed_pairs:
            delta = (d - d1).days
            if 330 <= delta <= 400:
                return issued, s
        # Or a date that's 330-400 days BEFORE d2 (so d2 is expiry, d1 wrong).
        for s, d in parsed_pairs:
            delta = (d2 - d).days
            if 330 <= delta <= 400:
                return s, expiry
        # Nothing sensible found - drop the suspicious expiry rather than
        # emit a wrong value.
        return issued, None
    if d2 < d1:
        return expiry, issued
    if d1 == d2 and raw_text:
        all_dates = DATE_RE.findall(raw_text)
        for ds in dict.fromkeys(all_dates):
            dp = parse_date(ds)
            if dp and dp > d1:
                return issued, ds
    return issued, expiry


# ---------------------------------------------------------------------------
# Phone
# ---------------------------------------------------------------------------


_NG_PHONE_RE = re.compile(r"\b((?:\+?234|0)[789]\d{9})\b")


def normalize_phone(value: str) -> Optional[str]:
    if not value:
        return None
    digits = re.sub(r"[\s\-()]", "", value)
    if re.fullmatch(r"\+?\d{7,15}", digits):
        return digits
    m = _NG_PHONE_RE.search(value)
    if m:
        return re.sub(r"\D", "", m.group(1))
    return None
