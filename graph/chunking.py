"""PDF -> cleaned page text -> page-aware chunks, shared by the graph and RAG pipelines.

Document-agnostic on purpose: no rule depends on the PDF being slides or prose, or on
any particular document. Both pipelines read the same extracted text and differ only
in chunk size.
"""

import re
from collections import Counter
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

# A short line found on at least this share of the pages (and on 3+ pages) is treated as
# a running header/footer and removed. Longer lines are content even when repeated.
REPEATED_LINE_MIN_SHARE = 0.5
REPEATED_LINE_MAX_CHARS = 100
# Page-number lines ("12", "12 / 40", "Page 12 of 40", "Página 12") are only removed
# from the first/last lines of a page, so numbers inside the content are kept.
EDGE_LINES = 2
_PAGE_NUMBER = re.compile(
    r"^(?:(?:page|p[aá]gina|p[aá]g\.?)\s*)?\d{1,4}(?:\s*(?:/|of|de)\s*\d{1,4})?$",
    re.IGNORECASE,
)


def extract_pages(pdf_path: str | Path) -> list[str]:
    return [page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages]


def clean_pages(pages: list[str]) -> list[str]:
    """Drop running headers/footers, page-number lines and lines with no letter or digit."""
    split = [[line.strip() for line in page.splitlines()] for page in pages]
    counts = Counter(
        line for lines in split for line in set(lines) if line and len(line) <= REPEATED_LINE_MAX_CHARS
    )
    min_pages = max(3, REPEATED_LINE_MIN_SHARE * len(pages))
    repeated = {line for line, n in counts.items() if n >= min_pages}

    cleaned = []
    for lines in split:
        kept = []
        for i, line in enumerate(lines):
            at_edge = i < EDGE_LINES or i >= len(lines) - EDGE_LINES
            if (
                not any(ch.isalnum() for ch in line)
                or line in repeated
                or (at_edge and _PAGE_NUMBER.match(line))
            ):
                continue
            kept.append(line)
        cleaned.append("\n".join(kept))
    return cleaned


def chunk_pages(pages: list[str], source: str, max_chars: int, min_chars: int, overlap: int) -> list[Document]:
    """Page-aware chunking. Each page is a starting unit; a page longer than max_chars is
    split into overlapping pieces, and a chunk shorter than min_chars absorbs the
    following units while it stays within max_chars.

    min_chars == max_chars packs pages greedily up to max_chars (large chunks for graph
    extraction); a small min_chars keeps roughly one page per chunk (RAG on slides)."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=overlap)
    units = []
    for number, text in enumerate(pages, 1):
        if not text.strip():
            continue
        parts = splitter.split_text(text) if len(text) > max_chars else [text]
        units.extend((part, number) for part in parts)

    chunks: list[tuple[str, list[int]]] = []
    text, page_numbers = "", []
    for part, number in units:
        if text and (len(text) >= min_chars or len(text) + 2 + len(part) > max_chars):
            chunks.append((text, page_numbers))
            text, page_numbers = "", []
        text = f"{text}\n\n{part}" if text else part
        if number not in page_numbers:
            page_numbers.append(number)
    if text:
        chunks.append((text, page_numbers))

    return [
        Document(
            page_content=chunk_text,
            metadata={"source": source, "chunk": i, "page_start": numbers[0], "page_end": numbers[-1]},
        )
        for i, (chunk_text, numbers) in enumerate(chunks)
    ]


def load_chunks(pdf_path: str | Path, max_chars: int, min_chars: int, overlap: int) -> list[Document]:
    pages = clean_pages(extract_pages(pdf_path))
    return chunk_pages(pages, str(pdf_path), max_chars, min_chars, overlap)
