"""ChromaDB storage."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import snaprag_model

from . import config
from .errors import CollectionMismatchError, CollectionNotFoundError, DatabaseNotFoundError
from .keyword import FILE_NAME as _KEYWORD_FILE
from .keyword import KeywordIndex
from .metadata import metadata_text, user_metadata

_CHROMA_DIR = "chroma"
_CHROMA_FILE = "chroma.sqlite3"


def _expected_settings() -> dict[str, Any]:
    return {
        "snaprag_model": f"{snaprag_model.MODEL_NAME}@{snaprag_model.REVISION}",
        "snaprag_dimension": snaprag_model.DIMENSION,
        "snaprag_chunk_tokens": config.CHUNK_TOKENS,
        "snaprag_chunk_overlap": config.CHUNK_OVERLAP,
    }


def _keyword_text(document: str, record: dict[str, Any]) -> str:
    """What keyword search looks at: the same metadata, heading and content that are embedded."""
    parts = (metadata_text(user_metadata(record)), record.get("heading"), document)
    return "\n\n".join(part for part in parts if part)


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._client: Any = None

    def exists(self) -> bool:
        return (self.path / _CHROMA_DIR / _CHROMA_FILE).is_file()

    def _connect(self, create: bool) -> Any:
        # Creating a Chroma client creates folders, so check first when only reading.
        if not self.exists():
            if not create:
                raise DatabaseNotFoundError(f"No snaprag database at {self.path}. Index a file first.")
            self._prepare_directory()
            self._client = None
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            self._client = chromadb.PersistentClient(
                path=str(self.path / _CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
            )
        return self._client

    def _prepare_directory(self) -> None:
        was_empty = not self.path.exists() or not any(self.path.iterdir())
        self.path.mkdir(parents=True, exist_ok=True)
        # Only ignore everything in a folder that is ours. A user may point at a folder with other files.
        if was_empty:
            (self.path / ".gitignore").write_text("*\n", encoding="utf-8")

    def collection(self, name: str, create: bool = False) -> Collection:
        from chromadb.errors import NotFoundError

        client = self._connect(create)
        try:
            raw = client.get_collection(name, embedding_function=None)
        except NotFoundError:
            if not create:
                raise CollectionNotFoundError(f"No collection {name!r} in the database at {self.path}.") from None
            raw = client.get_or_create_collection(
                name,
                embedding_function=None,  # embeddings are always passed in
                configuration={"hnsw": {"space": "cosine"}},  # cannot be changed later
                metadata=_expected_settings(),
            )
        stored = raw.metadata or {}
        for key, expected in _expected_settings().items():
            if stored.get(key) != expected:
                raise CollectionMismatchError(
                    f"Collection {name!r} has {key}={stored.get(key)!r}, but this version uses {expected!r}. "
                    "Use a different collection name, or index into a new database."
                )
        return Collection(raw, client.get_max_batch_size(), KeywordIndex(self.path / _KEYWORD_FILE, name))


class Collection:
    """A Chroma collection, with a keyword index that follows every write and delete."""

    def __init__(self, raw: Any, batch_size: int, keywords: KeywordIndex) -> None:
        self._raw = raw
        self._batch_size = batch_size
        self._keywords = keywords

    def _batches(self, size: int) -> Iterator[slice]:
        for start in range(0, size, self._batch_size):
            yield slice(start, start + self._batch_size)

    def find(self, where: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
        found = self._raw.get(where=where, include=["metadatas"])
        return list(zip(found["ids"], found["metadatas"]))

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        # upsert, because Chroma's add() silently ignores IDs that already exist.
        for part in self._batches(len(ids)):
            self._raw.upsert(
                ids=ids[part], embeddings=embeddings[part], documents=documents[part], metadatas=metadatas[part]
            )
        self._keywords.add([(i, _keyword_text(d, m)) for i, d, m in zip(ids, documents, metadatas)])

    def delete(self, ids: list[str]) -> None:
        for part in self._batches(len(ids)):
            self._raw.delete(ids=ids[part])
        self._keywords.remove(ids)

    def query(
        self, vector: list[float], top_k: int, where: dict[str, Any] | None
    ) -> list[tuple[str, str, dict[str, Any], float]]:
        """(id, text, metadata, cosine distance) of the chunks closest in meaning, best first."""
        found = self._raw.query(
            query_embeddings=[vector],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return list(zip(found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0]))

    def get(self, ids: list[str]) -> dict[str, tuple[str, dict[str, Any], Any]]:
        """(text, metadata, embedding) by ID. Unknown IDs are left out."""
        records: dict[str, tuple[str, dict[str, Any], Any]] = {}
        for part in self._batches(len(ids)):
            found = self._raw.get(ids=ids[part], include=["documents", "metadatas", "embeddings"])
            rows = zip(found["ids"], found["documents"], found["metadatas"], found["embeddings"])
            records.update({i: (text, record, vector) for i, text, record, vector in rows})
        return records

    def keyword_search(self, query: str, limit: int, where: dict[str, Any] | None) -> list[str]:
        """IDs of the chunks that best match the query's words, best first."""
        self._sync_keywords()
        # Chroma applies the filter, so it means the same here as in a search by meaning.
        allowed = None if where is None else set(self._raw.get(where=where, include=[])["ids"])
        return self._keywords.search(query, limit, allowed)

    def _sync_keywords(self) -> None:
        """Repair the keyword index if it is behind, for example after an interrupted write
        or for a database indexed before keyword search existed."""
        if self._keywords.count() == self._raw.count():
            return
        stored = set(self._raw.get(include=[])["ids"])
        indexed = self._keywords.chunk_ids()
        missing = sorted(stored - indexed)
        for part in self._batches(len(missing)):
            found = self._raw.get(ids=missing[part], include=["documents", "metadatas"])
            rows = zip(found["ids"], found["documents"], found["metadatas"])
            self._keywords.add([(i, _keyword_text(d, m)) for i, d, m in rows])
        self._keywords.remove(sorted(indexed - stored))
