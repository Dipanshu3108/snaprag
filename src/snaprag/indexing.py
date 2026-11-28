"""Indexing: choose files, then index, skip or replace each one."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import config, embedding, ids, parsing
from .errors import FileIdConflictError, ParsingError
from .results import FailedFile, IndexedFile, IndexResult, SkippedFile
from .store import Collection


def iter_files(folder: Path, recursive: bool, exclude: Path) -> Iterator[Path]:
    """Files in a folder, skipping hidden entries, Office lock files and the database folder."""
    for root, directories, names in os.walk(folder):
        directories[:] = sorted(
            d for d in directories if recursive and not d.startswith(".") and Path(root, d).resolve() != exclude
        )
        for name in sorted(names):
            path = Path(root, name)
            if not name.startswith((".", "~$")) and path.is_file():
                yield path


def _index_settings(ocr_images: bool, is_pdf: bool) -> dict[str, Any]:
    settings = {
        "version": config.INDEX_VERSION,
        "chunk_tokens": config.CHUNK_TOKENS,
        "chunk_overlap": config.CHUNK_OVERLAP,
    }
    if ocr_images:  # added only when on, so files indexed without it are not indexed again
        settings["ocr_images"] = True
    if is_pdf:  # PDFs indexed before page ranges are indexed again. Other files are not affected.
        settings["page_ranges"] = True
    return settings


def index_file(
    collection: Collection,
    path: Path,
    file_id: str | None,
    metadata: dict[str, Any],
    header: str,
    ocr_images: bool,
) -> IndexedFile | SkippedFile:
    source = str(path)
    content_hash = ids.file_hash(path)
    file_fingerprint = ids.fingerprint(content_hash, metadata, _index_settings(ocr_images, parsing.is_pdf(path)))

    # A file is identified by its path. One path has one file_id within a collection.
    previous = collection.find({"source_path": source})
    if file_id is None:
        file_id = previous[0][1]["file_id"] if previous else ids.generate_file_id(path)
    else:
        owned = collection.find({"file_id": file_id})
        other = next((m["source_path"] for _, m in owned if m["source_path"] != source), None)
        if other is not None:
            raise FileIdConflictError(
                f"file_id {file_id!r} already belongs to {other}. Delete it first or choose another file_id."
            )

    # Skip only a complete, identical copy, so an interrupted run is repaired by the next one.
    if previous and all(
        m["fingerprint"] == file_fingerprint and m["file_id"] == file_id and m["chunk_count"] == len(previous)
        for _, m in previous
    ):
        return SkippedFile(source, file_id, "unchanged")

    document = parsing.parse(path, ocr_images)
    chunks = [piece for chunk in document.chunks for piece in parsing.fit_to_limit(chunk, header)]
    if not chunks:
        raise ParsingError("No chunks were produced.")
    # The file may have changed while it was being read.
    if ids.file_hash(path) != content_hash:
        raise ParsingError("The file changed while it was being indexed. Index it again.")

    vectors = embedding.embed_documents(
        [embedding.embedding_text(header, chunk.heading, chunk.text) for chunk in chunks]
    )
    new_ids = [ids.chunk_id(file_id, file_fingerprint, number) for number in range(len(chunks))]
    records = []
    for number, chunk in enumerate(chunks):
        record = {
            **metadata,
            "file_id": file_id,
            "file_name": path.name,
            "source_path": source,
            "chunk_index": number,
            "chunk_count": len(chunks),
            "fingerprint": file_fingerprint,
        }
        if chunk.heading:
            record["heading"] = chunk.heading
        if chunk.page is not None:
            record["page"] = chunk.page
        if chunk.page_end is not None:
            record["page_end"] = chunk.page_end
        records.append(record)

    # Write the new chunks before deleting the old ones, so a failure never loses the old version.
    old_ids = {chunk_id for chunk_id, _ in previous}
    try:
        collection.upsert(new_ids, vectors, [chunk.text for chunk in chunks], records)
    except BaseException:
        collection.delete([i for i in new_ids if i not in old_ids])
        raise
    stale = sorted(old_ids - set(new_ids))
    if stale:
        collection.delete(stale)
    return IndexedFile(source, file_id, len(chunks), replaced=bool(previous), warnings=document.warnings)


def index_files(
    collection: Collection,
    paths: list[Path],
    file_id: str | None,
    metadata: dict[str, Any],
    header: str,
    ocr_images: bool,
) -> IndexResult:
    result = IndexResult()
    for path in paths:
        try:
            outcome = index_file(collection, path, file_id, metadata, header, ocr_images)
        except Exception as exc:  # one bad file must not stop the others
            result.failed.append(FailedFile(str(path), str(exc) or type(exc).__name__))
            continue
        if isinstance(outcome, IndexedFile):
            result.indexed.append(outcome)
        else:
            result.skipped.append(outcome)
    return result
