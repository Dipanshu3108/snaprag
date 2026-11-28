"""Local, CPU-only RAG with two core calls: index() and retrieve().

    from snaprag import index, retrieve

    index("handbook.pdf")
    for hit in retrieve("How many leave days carry over?"):
        print(hit.score, hit.text)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from . import config
from .client import PathLike, SnapRAG
from .errors import (
    CollectionMismatchError,
    CollectionNotFoundError,
    DatabaseNotFoundError,
    FileIdConflictError,
    InvalidArgumentError,
    MetadataError,
    ParsingError,
    SnapRAGError,
)
from .results import FailedFile, FileInfo, IndexedFile, IndexResult, SearchResult, SkippedFile

__version__ = "0.1.0"


def index(
    file_path: PathLike | None = None,
    *,
    folder_path: PathLike | None = None,
    file_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    collection_name: str | None = None,
    recursive: bool = True,
    ocr_images: bool = False,
    db_path: PathLike | None = None,
) -> IndexResult:
    """Index one file or a folder. See SnapRAG.index."""
    return SnapRAG(db_path).index(
        file_path,
        folder_path=folder_path,
        file_id=file_id,
        metadata=metadata,
        collection_name=collection_name,
        recursive=recursive,
        ocr_images=ocr_images,
    )


def retrieve(
    query: str,
    *,
    file_id: str | Iterable[str] | None = None,
    collection_name: str | None = None,
    top_k: int = config.DEFAULT_TOP_K,
    metadata_filter: Mapping[str, Any] | None = None,
    mode: str = config.DEFAULT_SEARCH_MODE,
    db_path: PathLike | None = None,
) -> list[SearchResult]:
    """Search indexed files. See SnapRAG.retrieve."""
    return SnapRAG(db_path).retrieve(
        query,
        file_id=file_id,
        collection_name=collection_name,
        top_k=top_k,
        metadata_filter=metadata_filter,
        mode=mode,
    )


def delete(file_id: str, *, collection_name: str | None = None, db_path: PathLike | None = None) -> int:
    """Remove a file. See SnapRAG.delete."""
    return SnapRAG(db_path).delete(file_id, collection_name=collection_name)


def list_files(*, collection_name: str | None = None, db_path: PathLike | None = None) -> list[FileInfo]:
    """List indexed files. See SnapRAG.list_files."""
    return SnapRAG(db_path).list_files(collection_name=collection_name)


__all__ = [
    "CollectionMismatchError",
    "CollectionNotFoundError",
    "DatabaseNotFoundError",
    "FailedFile",
    "FileIdConflictError",
    "FileInfo",
    "IndexResult",
    "IndexedFile",
    "InvalidArgumentError",
    "MetadataError",
    "ParsingError",
    "SnapRAG",
    "SnapRAGError",
    "SearchResult",
    "SkippedFile",
    "delete",
    "index",
    "list_files",
    "retrieve",
]
