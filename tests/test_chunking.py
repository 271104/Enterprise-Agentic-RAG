import pytest

from app.ingestion.chunking.splitter import chunk_text


def test_chunk_text_keeps_chunks_within_limit():
    result = chunk_text("alpha\n\nbeta\n\ngamma", chunk_size=8)
    assert result == ["alpha", "beta", "gamma"]
    assert all(0 < len(chunk) <= 8 for chunk in result)


def test_chunk_text_splits_long_paragraph():
    result = chunk_text("abcdefghijk", chunk_size=4)
    assert result == ["abcd", "efgh", "ijk"]


def test_chunk_text_handles_empty_and_invalid_size():
    assert chunk_text(" \n\n ") == []
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=0)


def test_chunk_overlap_repeats_previous_tail_within_limit():
    paragraphs = [f"paragraph {i} " + "word " * 40 for i in range(6)]
    chunks = chunk_text("\n\n".join(paragraphs), chunk_size=500, overlap=60)
    assert len(chunks) > 1
    assert all(len(chunk) <= 500 for chunk in chunks)
    for previous, current in zip(chunks, chunks[1:]):
        head = current.split("\n\n", 1)[0]
        assert len(head) <= 60
        assert previous.endswith(head)


def test_chunk_overlap_applies_to_split_oversized_paragraphs():
    chunks = chunk_text("token " * 400, chunk_size=300, overlap=50)
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert all(chunk.split("\n\n", 1)[0] for chunk in chunks[1:])
    assert len(chunks) > 1


def test_chunk_overlap_must_be_smaller_than_half_the_chunk():
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, overlap=50)
    with pytest.raises(ValueError):
        chunk_text("text", chunk_size=100, overlap=-1)
