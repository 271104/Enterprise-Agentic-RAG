import os
import sys
import uuid
import json
import logfire
from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings
from app.services.retrieval.embedding import embed_texts, get_embedding_dim
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.html import parse_html
from app.ingestion.loaders.text import parse_text
from app.ingestion.chunking.splitter import chunk_text

# Local folder where parsed + chunked JSON metadata is saved (replaces GCS processed bucket)
PROCESSED_DATA_DIR = "processed_data"

# Characters of the previous chunk repeated at the start of the next one, so an answer that
# spans a chunk boundary is still retrievable from a single chunk.
CHUNK_OVERLAP = 200

# Namespace for deterministic point IDs: re-ingesting a file overwrites its points.
_POINT_NAMESPACE = uuid.UUID("6f1c3b52-9a4e-4d8a-9b7e-3c2f1a0d5e47")


def point_id(source_type: str, filename: str, chunk_index: int) -> str:
    """Stable Qdrant point ID for one chunk of one source file."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"{source_type}/{filename}#{chunk_index}"))


def _file_filter(source_type: str, filename: str, min_chunk_index: int) -> models.Filter:
    return models.Filter(
        must=[
            models.FieldCondition(key="source", match=models.MatchValue(value=filename)),
            models.FieldCondition(key="source_type", match=models.MatchValue(value=source_type)),
            models.FieldCondition(key="chunk_index", range=models.Range(gte=min_chunk_index)),
        ]
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    if not settings.qdrant_url:
        raise RuntimeError("QDRANT_CLUSTER_ENDPOINT is required for ingestion")
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)


def save_processed_locally(data: dict, source_type: str, filename: str) -> str:
    """Save parsed chunk metadata as JSON in processed_data/<source_type>/."""
    if (
        source_type in {".", ".."}
        or not source_type
        or os.path.basename(source_type) != source_type
    ):
        raise ValueError("source_type must be a single path component")
    filename = os.path.basename(filename)
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    dest = os.path.join(folder, f"{filename}.json")
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return dest


def process_file(file_path: str, filename: str, source_type: str, index: bool = True) -> bool:
    """Parse → chunk → save locally → embed → index in Qdrant (skipped when index=False)."""
    with logfire.span("Processing File", file=filename, source=source_type):
        try:
            # 1. Extract text based on file extension
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                full_text = parse_pdf(file_path)
            elif ext in ("html", "htm"):
                full_text = parse_html(file_path)
            elif ext == "txt":
                full_text = parse_text(file_path)
            elif ext in ("docx", "pptx"):
                from app.ingestion.loaders.office import parse_office

                full_text = parse_office(file_path)
            else:
                logfire.warning(f"Skipping unsupported file type: {filename}")
                return False

            if not full_text or not full_text.strip():
                logfire.warning(f"No text extracted from {filename} — skipping.")
                return False

            # 2. Chunk text
            chunks = chunk_text(full_text, overlap=CHUNK_OVERLAP)
            if not chunks:
                return False

            # 3. Save processed metadata locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data → {local_path}")
            if not index:
                return True

            # 4. Embed and index in Qdrant
            with logfire.span("Vectorizing & Indexing"):
                embeddings = embed_texts(chunks)
                if len(embeddings) != len(chunks):
                    raise RuntimeError("Embedding count does not match document chunk count")
                points = [
                    models.PointStruct(
                        id=point_id(source_type, filename, i),
                        vector=vector,
                        payload={
                            "text": chunk,
                            "source": filename,
                            "source_type": source_type,
                            "chunk_index": i,
                        },
                    )
                    for i, (chunk, vector) in enumerate(zip(chunks, embeddings))
                ]

                client = get_qdrant_client()
                client.upsert(collection_name=settings.qdrant_collection, points=points)
                # Remove chunks left over from an earlier, longer version of this file.
                client.delete(
                    collection_name=settings.qdrant_collection,
                    points_selector=models.FilterSelector(
                        filter=_file_filter(source_type, filename, len(points))
                    ),
                )
                logfire.info(f"Indexed {len(points)} points to Qdrant from {filename}.")
                return True

        except Exception as e:
            logfire.error("File processing failed", filename=filename, error_type=type(e).__name__)
            return False


def process_directory(dir_path: str, source_type: str, index: bool = True) -> None:
    """Process every file in a directory."""
    with logfire.span("Scanning Directory", path=dir_path, source=source_type):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}.")
        failures = 0
        for filename in files:
            if not process_file(os.path.join(dir_path, filename), filename, source_type, index):
                failures += 1
        if failures:
            raise RuntimeError(f"{failures} of {len(files)} files failed or were skipped")


def ensure_collection() -> None:
    """Create the collection and the payload indexes used for per-file cleanup if missing."""
    client = get_qdrant_client()
    if not client.collection_exists(settings.qdrant_collection):
        dim = get_embedding_dim()
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        logfire.info(f"Created collection '{settings.qdrant_collection}' ({dim}-dim, Cosine).")
    for field, schema in (
        ("source", models.PayloadSchemaType.KEYWORD),
        ("source_type", models.PayloadSchemaType.KEYWORD),
        ("chunk_index", models.PayloadSchemaType.INTEGER),
    ):
        client.create_payload_index(
            collection_name=settings.qdrant_collection, field_name=field, field_schema=schema
        )


def run_universal_ingestion(
    base_dir: str, explicit_source_type: str = None, wipe: bool = False, index: bool = True
):
    """
    Scan base_dir, map sub-folders to source types, and ingest all documents.
    Re-running is idempotent: each chunk has a stable point ID, so files are overwritten.
    Pass --wipe to drop and recreate the Qdrant collection before ingestion, or index=False
    (--parse-only) to write processed_data/ without embedding or touching Qdrant.
    """
    with logfire.span("Universal Ingestion Started", base_directory=base_dir):
        if wipe and not index:
            raise ValueError("--wipe cannot be combined with --parse-only")
        # Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                client = get_qdrant_client()
                if client.collection_exists(settings.qdrant_collection):
                    client.delete_collection(settings.qdrant_collection)
                    logfire.info("Qdrant collection deleted", collection=settings.qdrant_collection)

        if index:
            ensure_collection()

        # Route to sub-folders or treat the whole dir as one source
        subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true"
                    if "true" in base_name
                    else "noisy"
                    if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No sub-folders found — processing '{base_dir}' as '{source_type}'.")
            process_directory(base_dir, source_type, index)
        else:
            for subdir in subdirs:
                source_type = (
                    "true"
                    if "true" in subdir.lower()
                    else "noisy"
                    if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type, index)


if __name__ == "__main__":
    # Usage:
    #   python -m app.ingestion.processor DATA --wipe
    #   python -m app.ingestion.processor DATA/true_data true
    #   python -m app.ingestion.processor DATA/true_data true --parse-only
    wipe_requested = "--wipe" in sys.argv
    parse_only = "--parse-only" in sys.argv
    clean_args = [a for a in sys.argv if a not in ("--wipe", "--parse-only")]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        print(f"Error: path '{target_dir}' does not exist.")
        sys.exit(1)

    logfire.configure(token=settings.logfire_token, service_name="enterprise-ingestion-service")
    run_universal_ingestion(
        target_dir, explicit_source_type=explicit_type, wipe=wipe_requested, index=not parse_only
    )
    logfire.info("Ingestion job completed.")
