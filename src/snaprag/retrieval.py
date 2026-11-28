"""Search."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from . import config, embedding
from .metadata import user_metadata
from .results import SearchResult
from .store import Collection


def fuse(rankings: Sequence[Sequence[str]]) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: combine ranked ID lists using positions only. Best first.

    Ties keep the order in which IDs first appear, so the first ranking wins them.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, key in enumerate(ranking, 1):
            scores[key] = scores.get(key, 0.0) + 1 / (config.RRF_K + position)
    return sorted(scores.items(), key=lambda item: -item[1])


def _cosine(first: Sequence[float], second: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(first, second))
    return dot / (math.hypot(*first) * math.hypot(*second))


def _result(text: str, record: dict[str, Any], score: float, similarity: float) -> SearchResult:
    return SearchResult(
        text=text,
        score=score,
        similarity=similarity,
        file_id=record["file_id"],
        file_name=record["file_name"],
        source_path=record["source_path"],
        chunk_index=record["chunk_index"],
        heading=record.get("heading"),
        page=record.get("page"),
        page_end=record.get("page_end"),
        metadata=user_metadata(record),
    )


def search(
    collection: Collection, query: str, top_k: int, where: dict[str, Any] | None, mode: str
) -> list[SearchResult]:
    vector = embedding.embed_query(query)
    if mode == "vector":
        return [
            _result(text, record, 1.0 - distance, 1.0 - distance)
            for _, text, record, distance in collection.query(vector, top_k, where)
        ]

    candidates = max(top_k, config.HYBRID_CANDIDATES)
    by_meaning = {
        chunk_id: (text, record, 1.0 - distance)
        for chunk_id, text, record, distance in collection.query(vector, candidates, where)
    }
    by_words = collection.keyword_search(query, candidates, where)
    ranked = fuse([list(by_meaning), by_words])[:top_k]

    # Chunks found only by their words still need their text and similarity.
    others = collection.get([chunk_id for chunk_id, _ in ranked if chunk_id not in by_meaning])
    results = []
    for chunk_id, score in ranked:
        if chunk_id in by_meaning:
            text, record, similarity = by_meaning[chunk_id]
        elif chunk_id in others:
            text, record, stored = others[chunk_id]
            similarity = _cosine(vector, [float(value) for value in stored])
        else:
            continue
        results.append(_result(text, record, score, similarity))
    return results
