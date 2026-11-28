"""Keyword search over chunks, kept in a SQLite full-text index beside the Chroma database.

Chroma holds the real data. This index is a copy of its text that can always be rebuilt from it.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

from .errors import SnapRAGError

FILE_NAME = "keyword.sqlite3"
_WORD = re.compile(r"\w+")
# These are in nearly every chunk, so they say little, yet matching them means scoring nearly every chunk.
_COMMON_WORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have how i if in into is it its "
    "may me might much my no not of on or our shall should so such than that the their them then there these "
    "they this those to was we were what when where which who whom why will with would you your".split()
)


class KeywordIndex:
    """The keyword index of one collection. Each call opens and closes its own connection."""

    def __init__(self, path: Path, collection: str) -> None:
        self.path = path
        # Hex, because SQLite ignores case in table names and collection names do not.
        key = collection.encode().hex()
        self._ids = f"ids_{key}"
        self._text = f"text_{key}"

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=30)
        try:
            with connection:  # one transaction: commit on success, roll back on error
                connection.execute(
                    f"CREATE TABLE IF NOT EXISTS {self._ids} "
                    "(number INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE)"
                )
                try:
                    connection.execute(
                        f"CREATE VIRTUAL TABLE IF NOT EXISTS {self._text} "
                        "USING fts5(body, tokenize = 'unicode61 remove_diacritics 2')"
                    )
                except sqlite3.OperationalError as exc:
                    if "fts5" not in str(exc):
                        raise
                    raise SnapRAGError("This Python's SQLite was built without FTS5, which snaprag needs.") from exc
                yield connection
        finally:
            connection.close()  # an open handle would lock the file on Windows

    def _delete(self, connection: sqlite3.Connection, chunk_ids: Iterable[str]) -> None:
        for chunk_id in chunk_ids:
            row = connection.execute(f"SELECT number FROM {self._ids} WHERE chunk_id = ?", (chunk_id,)).fetchone()
            if row:
                connection.execute(f"DELETE FROM {self._text} WHERE rowid = ?", row)
                connection.execute(f"DELETE FROM {self._ids} WHERE number = ?", row)

    def add(self, entries: list[tuple[str, str]]) -> None:
        """Insert or replace (chunk_id, text) pairs."""
        with self._connect() as connection:
            self._delete(connection, [chunk_id for chunk_id, _ in entries])
            for chunk_id, body in entries:
                number = connection.execute(f"INSERT INTO {self._ids} (chunk_id) VALUES (?)", (chunk_id,)).lastrowid
                connection.execute(f"INSERT INTO {self._text} (rowid, body) VALUES (?, ?)", (number, body))

    def remove(self, chunk_ids: list[str]) -> None:
        with self._connect() as connection:
            self._delete(connection, chunk_ids)

    def count(self) -> int:
        with self._connect() as connection:
            return connection.execute(f"SELECT count(*) FROM {self._ids}").fetchone()[0]

    def chunk_ids(self) -> set[str]:
        with self._connect() as connection:
            return {row[0] for row in connection.execute(f"SELECT chunk_id FROM {self._ids}")}

    def search(self, query: str, limit: int, allowed: set[str] | None = None) -> list[str]:
        """IDs of the chunks that best match the query's words, best first.

        allowed restricts the results to those IDs. None allows every chunk.
        """
        words = list(dict.fromkeys(_WORD.findall(query.lower())))
        words = [word for word in words if word not in _COMMON_WORDS] or words  # unless there is nothing else
        if not words or allowed == set():
            return []
        # Quoted, so that words such as AND or NEAR are not read as search operators.
        expression = " OR ".join(f'"{word}"' for word in words)
        found: list[str] = []
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT i.chunk_id FROM {self._text} AS t JOIN {self._ids} AS i ON i.number = t.rowid "
                f"WHERE {self._text} MATCH ? ORDER BY bm25({self._text}), t.rowid",
                (expression,),
            )
            for (chunk_id,) in rows:
                if allowed is None or chunk_id in allowed:
                    found.append(chunk_id)
                    if len(found) == limit:
                        break
            rows.close()
        return found
