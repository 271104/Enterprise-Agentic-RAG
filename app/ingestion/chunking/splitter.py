"""Paragraph-aware text chunking with a strict character limit and optional overlap."""

import logfire

_PARAGRAPH_SEPARATOR = "\n\n"


def _split_oversized_paragraph(paragraph: str, chunk_size: int) -> list[str]:
    """Split long paragraphs at whitespace while keeping every piece bounded."""
    pieces: list[str] = []
    remaining = paragraph
    while len(remaining) > chunk_size:
        boundary = remaining.rfind(" ", 0, chunk_size + 1)
        if boundary <= 0:
            boundary = chunk_size
        pieces.append(remaining[:boundary].strip())
        remaining = remaining[boundary:].strip()
    if remaining:
        pieces.append(remaining)
    return pieces


def _overlap_tail(chunk: str, overlap: int) -> str:
    """Return at most ``overlap`` trailing characters of ``chunk``, starting at a word."""
    if overlap <= 0 or not chunk:
        return ""
    if len(chunk) <= overlap:
        return chunk
    tail = chunk[-overlap:]
    space = tail.find(" ")
    return tail[space + 1 :].strip() if space != -1 else tail.strip()


def chunk_text(text: str, chunk_size: int = 1500, overlap: int = 0) -> list[str]:
    """
    Split text into non-empty chunks no longer than ``chunk_size`` characters.

    Paragraphs (separated by blank lines) are packed together until the limit is reached.
    With ``overlap`` > 0 each chunk after the first starts with up to ``overlap`` characters
    from the end of the previous chunk, so content at a boundary appears in both chunks.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap * 2 >= chunk_size:
        raise ValueError("overlap must be non-negative and less than half of chunk_size")
    if not text or not text.strip():
        return []

    with logfire.span("Text chunking", text_length=len(text), chunk_size=chunk_size):
        # Leave room for the overlap so a carried-over tail never pushes a piece past the limit.
        piece_size = chunk_size - overlap - len(_PARAGRAPH_SEPARATOR) if overlap else chunk_size
        paragraphs = [part.strip() for part in text.split(_PARAGRAPH_SEPARATOR) if part.strip()]
        chunks: list[str] = []
        current = ""

        for paragraph in paragraphs:
            for part in _split_oversized_paragraph(paragraph, piece_size):
                candidate = f"{current}{_PARAGRAPH_SEPARATOR}{part}" if current else part
                if len(candidate) <= chunk_size:
                    current = candidate
                    continue
                if current:
                    chunks.append(current)
                tail = _overlap_tail(current, overlap)
                with_tail = f"{tail}{_PARAGRAPH_SEPARATOR}{part}" if tail else part
                current = with_tail if len(with_tail) <= chunk_size else part

        if current:
            chunks.append(current)
        logfire.info("Text chunks generated", count=len(chunks))
        return chunks
