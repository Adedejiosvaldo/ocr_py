"""
Bounding-box layout model.

`Word` captures a single OCR token with its axis-aligned bbox.
`PageLayout` holds all words of a page plus a row clustering for fast
spatial queries used by the field extractors.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional


BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class Word:
    """A single OCR-recognised token with its axis-aligned bbox."""

    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    def norm_text(self) -> str:
        return re.sub(r"\s+", " ", self.text).strip()


# ---------------------------------------------------------------------------
# Row clustering
# ---------------------------------------------------------------------------


def _median(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2.0
    return s[mid]


def cluster_rows(words: list[Word], tolerance_ratio: float = 0.6) -> list[list[Word]]:
    """
    Greedy row clustering.  Words are sorted by vertical centre, then
    each is appended to the current row if its cy is within
    ``tolerance_ratio * median_word_height`` of the running row centroid.
    Rows are x-sorted on exit.
    """
    if not words:
        return []

    median_h = _median([w.h for w in words if w.h > 0]) or 1.0
    tol = max(1.0, tolerance_ratio * median_h)

    sorted_words = sorted(words, key=lambda w: (w.cy, w.x1))
    rows: list[list[Word]] = []
    current: list[Word] = []
    current_cy_sum = 0.0

    for w in sorted_words:
        if not current:
            current = [w]
            current_cy_sum = w.cy
            continue
        row_cy = current_cy_sum / len(current)
        if abs(w.cy - row_cy) <= tol:
            current.append(w)
            current_cy_sum += w.cy
        else:
            current.sort(key=lambda x: x.x1)
            rows.append(current)
            current = [w]
            current_cy_sum = w.cy

    if current:
        current.sort(key=lambda x: x.x1)
        rows.append(current)

    return rows


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------


@dataclass
class PageLayout:
    """Full per-page OCR output with spatial structure."""

    page: int
    width: int
    height: int
    words: list[Word]
    rows: list[list[Word]] = field(default_factory=list)
    median_line_h: float = 0.0
    raw_text: str = ""

    @classmethod
    def build(cls, page: int, width: int, height: int, words: list[Word]) -> "PageLayout":
        rows = cluster_rows(words)
        heights = [w.h for w in words if w.h > 0]
        median_h = _median(heights) or 1.0
        raw_text = "\n".join(
            " ".join(w.text for w in row) for row in rows
        )
        return cls(
            page=page,
            width=width,
            height=height,
            words=list(words),
            rows=rows,
            median_line_h=median_h,
            raw_text=raw_text,
        )

    def avg_word_score(self) -> float:
        if not self.words:
            return 0.0
        return sum(w.score for w in self.words) / len(self.words)

    # ------------------------------------------------------------------
    # Row helpers
    # ------------------------------------------------------------------

    def row_index_of(self, word: Word) -> Optional[int]:
        for i, row in enumerate(self.rows):
            if word in row:
                return i
        for i, row in enumerate(self.rows):
            for w in row:
                if w is word:
                    return i
        return None

    def row_text(self, row_idx: int) -> str:
        if 0 <= row_idx < len(self.rows):
            return " ".join(w.text for w in self.rows[row_idx])
        return ""

    # ------------------------------------------------------------------
    # Spatial queries
    # ------------------------------------------------------------------

    def right_of(
        self,
        anchor: Word,
        max_gap_ratio: float = 30.0,
        max_count: int = 5,
    ) -> list[Word]:
        """
        Words on the same row as ``anchor`` with ``x1 > anchor.x2``,
        sorted left-to-right, limited to at most ``max_count``.
        ``max_gap_ratio`` is expressed in anchor heights; default is
        large because same-row siblings are already row-clustered.
        """
        row_idx = self.row_index_of(anchor)
        if row_idx is None:
            return []
        max_gap = max(40.0, max_gap_ratio * max(anchor.h, self.median_line_h))
        results: list[Word] = []
        for w in self.rows[row_idx]:
            if w is anchor:
                continue
            if w.x1 < anchor.x2:
                continue
            if w.x1 - anchor.x2 > max_gap:
                break
            results.append(w)
            if len(results) >= max_count:
                break
        return results

    def below(
        self,
        anchor: Word,
        max_rows: int = 2,
        min_x_overlap: float = 0.25,
    ) -> list[Word]:
        """
        Words in the next ``max_rows`` rows below ``anchor`` whose
        x-extent overlaps the anchor by at least ``min_x_overlap`` of
        the anchor width.
        """
        row_idx = self.row_index_of(anchor)
        if row_idx is None:
            return []
        results: list[Word] = []
        anchor_w = max(1.0, anchor.w)
        for r in range(row_idx + 1, min(len(self.rows), row_idx + 1 + max_rows)):
            for w in self.rows[r]:
                overlap = min(anchor.x2, w.x2) - max(anchor.x1, w.x1)
                if overlap <= 0:
                    continue
                if overlap / anchor_w >= min_x_overlap:
                    results.append(w)
        return results

    def neighbours(self, anchor: Word, include_below: bool = True) -> list[Word]:
        """Right-of first, then below, concatenated and de-duplicated."""
        out: list[Word] = []
        seen: set[int] = set()
        for w in self.right_of(anchor):
            if id(w) not in seen:
                out.append(w)
                seen.add(id(w))
        if include_below:
            for w in self.below(anchor):
                if id(w) not in seen:
                    out.append(w)
                    seen.add(id(w))
        return out

    # ------------------------------------------------------------------
    # Label search
    # ------------------------------------------------------------------

    def find_label(
        self,
        aliases: Iterable[str],
        predicate: Optional[Callable[[Word], bool]] = None,
    ) -> Optional[Word]:
        """
        Locate the first word (or contiguous run of words in one row) whose
        text matches any alias (case-insensitive, normalised).  Returns a
        synthetic merged ``Word`` covering the full label span.  The bbox
        of the returned Word spans all matched tokens so callers can look
        to its right/below.
        """
        normalised_aliases = [
            re.sub(r"[^a-z0-9]+", "", a.lower()) for a in aliases
        ]
        normalised_aliases = [a for a in normalised_aliases if a]
        if not normalised_aliases:
            return None

        for row in self.rows:
            row_words = row
            n = len(row_words)
            for start in range(n):
                # Try progressively longer spans (up to 4 words) to catch
                # multi-token labels like "Engine No" / "Chassis Number".
                for span in range(1, min(4, n - start) + 1):
                    slice_ = row_words[start:start + span]
                    combined = "".join(
                        re.sub(r"[^a-z0-9]+", "", w.text.lower()) for w in slice_
                    )
                    if not combined:
                        continue
                    for alias in normalised_aliases:
                        if combined == alias or combined.startswith(alias) or alias in combined:
                            merged = _merge_span(slice_)
                            if predicate is None or predicate(merged):
                                return merged
        return None


def _merge_span(words: list[Word]) -> Word:
    """Return a synthetic Word covering the union bbox of ``words``."""
    if not words:
        raise ValueError("cannot merge empty span")
    if len(words) == 1:
        return words[0]
    x1 = min(w.x1 for w in words)
    y1 = min(w.y1 for w in words)
    x2 = max(w.x2 for w in words)
    y2 = max(w.y2 for w in words)
    text = " ".join(w.text for w in words)
    score = sum(w.score for w in words) / len(words)
    return Word(text=text, x1=x1, y1=y1, x2=x2, y2=y2, score=score)


def join_words(words: Iterable[Word], sep: str = " ") -> str:
    """Concatenate the text of a word iterable."""
    return sep.join(w.text for w in words).strip()
