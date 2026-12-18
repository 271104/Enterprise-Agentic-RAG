import pytest

from app.ingestion import processor


def test_processed_filename_cannot_escape_output_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(processor, "PROCESSED_DATA_DIR", str(tmp_path))
    with pytest.raises(ValueError):
        processor.save_processed_locally({}, "../escape", "doc.txt")


def test_ingestion_detects_embedding_count_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(processor, "PROCESSED_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(processor, "parse_text", lambda _: "some source text")
    monkeypatch.setattr(processor, "chunk_text", lambda _text, overlap=0: ["one", "two"])
    monkeypatch.setattr(processor, "embed_texts", lambda _: [[0.1]])
    result = processor.process_file("source.txt", "source.txt", "true")
    assert result is False


class FakeQdrant:
    def __init__(self):
        self.upserts = []
        self.deletes = []

    def upsert(self, collection_name, points):
        self.upserts.append(points)

    def delete(self, collection_name, points_selector):
        self.deletes.append(points_selector)


def _ingest(monkeypatch, tmp_path, chunks, index=True):
    client = FakeQdrant()
    embedded = []
    monkeypatch.setattr(processor, "PROCESSED_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(processor, "parse_text", lambda _: "source text")
    monkeypatch.setattr(processor, "chunk_text", lambda _text, overlap=0: chunks)
    monkeypatch.setattr(
        processor, "embed_texts", lambda texts: embedded.append(texts) or [[0.1]] * len(texts)
    )
    monkeypatch.setattr(processor, "get_qdrant_client", lambda: client)
    assert processor.process_file("doc.txt", "doc.txt", "true", index=index) is True
    return client, embedded


def test_reingesting_a_file_reuses_point_ids(monkeypatch, tmp_path):
    first, _ = _ingest(monkeypatch, tmp_path, ["a", "b"])
    second, _ = _ingest(monkeypatch, tmp_path, ["a", "b"])
    ids = [p.id for p in first.upserts[0]]
    assert ids == [p.id for p in second.upserts[0]]
    assert len(set(ids)) == 2
    assert [p.payload["chunk_index"] for p in first.upserts[0]] == [0, 1]


def test_ingestion_deletes_chunks_left_from_a_longer_previous_version(monkeypatch, tmp_path):
    client, _ = _ingest(monkeypatch, tmp_path, ["only chunk"])
    conditions = {c.key: c for c in client.deletes[0].filter.must}
    assert conditions["source"].match.value == "doc.txt"
    assert conditions["source_type"].match.value == "true"
    assert conditions["chunk_index"].range.gte == 1


def test_point_ids_differ_by_source_type_file_and_chunk():
    ids = {
        processor.point_id("true", "a.txt", 0),
        processor.point_id("true", "a.txt", 1),
        processor.point_id("true", "b.txt", 0),
        processor.point_id("noisy", "a.txt", 0),
    }
    assert len(ids) == 4
    assert processor.point_id("true", "a.txt", 0) == processor.point_id("true", "a.txt", 0)


def test_parse_only_writes_chunks_without_embedding_or_indexing(monkeypatch, tmp_path):
    client, embedded = _ingest(monkeypatch, tmp_path, ["a"], index=False)
    assert embedded == [] and client.upserts == [] and client.deletes == []
    assert (tmp_path / "true" / "doc.txt.json").exists()


def test_wipe_cannot_be_combined_with_parse_only(tmp_path):
    with pytest.raises(ValueError):
        processor.run_universal_ingestion(str(tmp_path), wipe=True, index=False)
