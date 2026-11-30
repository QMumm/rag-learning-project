"""Paragraph-aware chunking with a simple, visible overlap strategy."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .models import TextPage


def _split_long_paragraph(text: str, max_chars: int) -> list[str]:
    pieces: list[str] = []
    remaining = text.strip()
    while len(remaining) > max_chars:
        cut = remaining.rfind("。", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = remaining.rfind(" ", 0, max_chars + 1)
        if cut < max_chars // 2:
            cut = max_chars
        else:
            cut += 1
        pieces.append(remaining[:cut].strip())
        remaining = remaining[cut:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def chunk_pages(
    pages: Iterable[TextPage], *, max_chars: int = 800, overlap: int = 120
) -> list[tuple[str, int | None]]:
    """Return text chunks with their source page; pages are never merged together."""
    if max_chars < 1 or not 0 <= overlap < max_chars:
        raise ValueError("max_chars must be positive and overlap must be smaller than max_chars")

    result: list[tuple[str, int | None]] = []
    for page in pages:
        paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", page.text)]
        paragraphs = [p for p in paragraphs if p]
        expanded = [part for paragraph in paragraphs for part in _split_long_paragraph(paragraph, max_chars)]
        current = ""
        for paragraph in expanded:
            candidate = f"{current}\n\n{paragraph}" if current else paragraph
            if len(candidate) <= max_chars:
                current = candidate
                continue
            if current:
                result.append((current, page.page_number))
            prefix = current[-overlap:] if overlap and current else ""
            current = f"{prefix}{paragraph}".strip()
            while len(current) > max_chars:
                result.append((current[:max_chars], page.page_number))
                current = current[max_chars - overlap :] if overlap else current[max_chars:]
        if current:
            result.append((current, page.page_number))
    return result
