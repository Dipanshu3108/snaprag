"""The public client."""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from . import config, embedding, indexing, retrieval
from .errors import InvalidArgumentError
from .metadata import (
    build_where,
    normalize_file_ids,
    user_metadata,
    validate_collection_name,
    validate_file_id,
    validate_metadata,
)
from .results import FileInfo, IndexResult, SearchResult
from .store import Store

PathLike = str | os.PathLike[str]


def _collection_name(name: str | None) -> str:
    return validate_collection_name(config.DEFAULT_COLLECTION if name is None else name)


class SnapRAG:
    """A snaprag database. Creating the object does not create anything on disk."""

    def __init__(self, db_path: PathLike | None = None) -> None:
        # Resolved now, so changing directory later does not switch databases.
        self.db_path = Path(config.DEFAULT_DB_DIR if db_path is None else db_path).expanduser().resolve()
        self._store = Store(self.db_path)

    def index(
        self,
        file_path: PathLike | None = None,
        *,
        folder_path: PathLike | None = None,
        file_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        collection_name: str | None = None,
        recursive: bool = True,
        ocr_images: bool = False,
    ) -> IndexResult:
        """Index one file or every file in a folder.

        ocr_images also reads the text in pictures inside documents, which is much slower.
        Scanned pages and image files are read with OCR either way.
        Unchanged files are skipped. Changed files keep their file_id and their chunks are replaced.
        Invalid arguments raise. A file that cannot be indexed is listed in the result's `failed`.
        """
        if (file_path is None) == (folder_path is None):
            raise InvalidArgumentError("Pass exactly one of file_path or folder_path.")
        if file_id is not None:
            if folder_path is not None:
                raise InvalidArgumentError("file_id identifies a single file, so it cannot be used with folder_path.")
            validate_file_id(file_id)
        if type(ocr_images) is not bool:
            raise InvalidArgumentError("ocr_images must be True or False.")
        name = _collection_name(collection_name)
        clean = validate_metadata(metadata)

        if file_path is not None:
            path = Path(file_path).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(f"file_path is not a file: {path}")
            paths = [path]
        else:
            folder = Path(folder_path).expanduser().resolve()
            if not folder.is_dir():
                raise NotADirectoryError(f"folder_path is not a folder: {folder}")
            found = indexing.iter_files(folder, recursive, exclude=self.db_path)
            paths = list(dict.fromkeys(p.resolve() for p in found))  # links can repeat a file

        header = embedding.metadata_header(clean)
        if not paths:
            return IndexResult()
        collection = self._store.collection(name, create=True)
        return indexing.index_files(collection, paths, file_id, clean, header, ocr_images)

    def retrieve(
        self,
        query: str,
        *,
        file_id: str | Iterable[str] | None = None,
        collection_name: str | None = None,
        top_k: int = config.DEFAULT_TOP_K,
        metadata_filter: Mapping[str, Any] | None = None,
        mode: str = config.DEFAULT_SEARCH_MODE,
    ) -> list[SearchResult]:
        """Return the top_k chunks that best match the query, best first.

        file_id limits the search to one file or a list of files. None searches every file.
        mode "hybrid" combines search by meaning with keyword search. "vector" searches by meaning only.
        """
        if not isinstance(query, str) or not query.strip():
            raise InvalidArgumentError("query must be a non-empty string.")
        if type(top_k) is not int or top_k < 1:
            raise InvalidArgumentError("top_k must be a positive integer.")
        if mode not in config.SEARCH_MODES:
            raise InvalidArgumentError(f"mode must be one of {', '.join(config.SEARCH_MODES)}, not {mode!r}.")
        where = build_where(normalize_file_ids(file_id), metadata_filter)
        collection = self._store.collection(_collection_name(collection_name))
        return retrieval.search(collection, query, top_k, where, mode)

    def delete(self, file_id: str, *, collection_name: str | None = None) -> int:
        """Remove a file from a collection. Returns the number of chunks removed (0 if unknown)."""
        validate_file_id(file_id)
        collection = self._store.collection(_collection_name(collection_name))
        found = [chunk_id for chunk_id, _ in collection.find({"file_id": file_id})]
        if found:
            collection.delete(found)
        return len(found)

    def list_files(self, *, collection_name: str | None = None) -> list[FileInfo]:
        """The files in a collection, ordered by path."""
        collection = self._store.collection(_collection_name(collection_name))
        files = {
            record["file_id"]: FileInfo(
                file_id=record["file_id"],
                file_name=record["file_name"],
                source_path=record["source_path"],
                chunks=record["chunk_count"],
                metadata=user_metadata(record),
            )
            for _, record in collection.find({"chunk_index": 0})
        }
        return sorted(files.values(), key=lambda info: info.source_path)
