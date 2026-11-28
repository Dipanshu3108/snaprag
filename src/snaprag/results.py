"""Objects returned to users."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class IndexedFile:
    path: str
    file_id: str
    chunks: int
    replaced: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkippedFile:
    path: str
    file_id: str
    reason: str


@dataclass(frozen=True)
class FailedFile:
    path: str
    error: str


@dataclass
class IndexResult:
    indexed: list[IndexedFile] = field(default_factory=list)
    skipped: list[SkippedFile] = field(default_factory=list)
    failed: list[FailedFile] = field(default_factory=list)

    @property
    def file_ids(self) -> list[str]:
        """IDs of every file now searchable from this call, both indexed and skipped."""
        return [f.file_id for f in (*self.indexed, *self.skipped)]

    @property
    def ok(self) -> bool:
        return not self.failed


@dataclass(frozen=True)
class SearchResult:
    text: str
    score: float  # what results are ordered by, higher first. Its scale depends on the search mode.
    similarity: float  # cosine similarity of meaning, the same scale in every mode
    file_id: str
    file_name: str
    source_path: str
    chunk_index: int
    heading: str | None = None
    page: int | None = None  # PDF files only: the page the chunk starts on
    page_end: int | None = None  # the page it ends on. None for PDFs indexed before this field existed.
    metadata: dict[str, Any] = field(default_factory=dict)  # the user's metadata


@dataclass(frozen=True)
class FileInfo:
    file_id: str
    file_name: str
    source_path: str
    chunks: int
    metadata: dict[str, Any] = field(default_factory=dict)
