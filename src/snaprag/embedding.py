"""The bundled model: embeddings, token counting and fitting text into the model's limit."""

from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any

import snaprag_model

from . import config
from .errors import MetadataError, SnapRAGError
from .metadata import metadata_text

_lock = threading.Lock()


def _require_model_files() -> None:
    if not snaprag_model.TOKENIZER_PATH.is_file():
        raise SnapRAGError(
            f"Model files are missing from {snaprag_model.MODEL_DIR}. Reinstall the snaprag-model package."
        )


@lru_cache(maxsize=1)
def _tokenizer() -> Any:
    from tokenizers import Tokenizer

    _require_model_files()
    tokenizer = Tokenizer.from_file(str(snaprag_model.TOKENIZER_PATH))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def count_tokens(text: str) -> int:
    """Number of model tokens in text, without the special tokens."""
    return len(_tokenizer().encode(text, add_special_tokens=False).ids)


@lru_cache(maxsize=1)
def _model() -> Any:
    from fastembed import TextEmbedding

    _require_model_files()
    # specific_model_path makes fastembed load the bundled files without any download.
    return TextEmbedding(snaprag_model.MODEL_NAME, specific_model_path=str(snaprag_model.MODEL_DIR))


def _embed(texts: list[str]) -> list[list[float]]:
    with _lock:
        model = _model()
    return [vector.tolist() for vector in model.embed(texts)]


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed(texts)


def embed_query(query: str) -> list[float]:
    return _embed([query])[0]


def truncate_to_tokens(text: str, limit: int) -> str:
    encoding = _tokenizer().encode(text, add_special_tokens=False)
    if len(encoding.ids) <= limit:
        return text
    return text[: encoding.offsets[limit - 1][1]].rstrip()


def metadata_header(metadata: dict[str, Any]) -> str:
    """User metadata as text. Raises if it would leave too little room for the chunk."""
    header = metadata_text(metadata)
    tokens = count_tokens(header)
    if tokens > config.MAX_METADATA_TOKENS:
        raise MetadataError(
            f"metadata is {tokens} tokens when embedded; the limit is {config.MAX_METADATA_TOKENS}. "
            "Shorten or remove some values."
        )
    return header


def embedding_text(header: str, heading: str | None, content: str) -> str:
    """The text that gets embedded. The database stores only the content."""
    parts = []
    if header:
        parts.append(header)
    if heading:
        parts.append(f"Section: {truncate_to_tokens(heading, config.MAX_HEADING_TOKENS)}")
    parts.append(content)
    return "\n\n".join(parts)
